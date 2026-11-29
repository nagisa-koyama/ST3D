"""The share of empty BEV cells, and AdaBN whose BEV statistics mix empty and occupied cells at a chosen share.

Why (experiments_md T05 §5 item 75; user 2026-11-29 「(a)と(b)を実施して」): the user's hypothesis is that the far residual AdaBN
leaves on nuScenes -> KITTI comes from the share of EMPTY cells in the dense BEV maps differing between source and target.
Every BatchNorm2d (the 2D backbone and the head) averages over the whole map, so its statistics are a mixture of empty and
occupied cells with the frame's empty share as the weight. A cell is EMPTY when the map-to-BEV output (`spatial_features`,
the input of the 2D backbone) is zero in every channel there, i.e. no active site of the 3D backbone's last layer lies in
its column. Maps at other strides take that occupancy resized (nearest up, any-occupied down).
(a) `measure_shares`: per frame, the empty share of every BEV resolution the BatchNorm2d layers see, and per range ring at
    the input resolution.
(b) `reestimate_bn_share`: AdaBN in which each BatchNorm2d's batch statistics are the mixture
        mean = e mu_E + (1 - e) mu_O,   var = e E_E[(x - mean)^2] + (1 - e) E_O[(x - mean)^2]
    of the batch's empty (E) and occupied (O) cells at a share e per map size; `share='own'` uses the batch's own share,
    which IS the plain batch moment, so it reproduces `adabn_utils.reestimate_bn` (the identity, tests/test_adabn_share.py).
    The accumulation is item 45's: running_mean the mean of the batch means, running_var the mean of the unbiased batch
    variances, each batch normalised with its own statistics on the way through. Every other BatchNorm is re-estimated as
    `adabn_utils.reestimate_bn` does.
Label-free: occupancy comes from the clouds; the statistics from unlabelled TRAIN clouds.
"""
import torch

from pcdet.utils import adabn_utils


class _Stop(Exception):
    pass


class Occupancy:
    """Records the current batch's BEV-input occupancy, (B, H, W) bool, from a forward pre-hook on the 2D backbone."""

    def __init__(self):
        self.occ = None

    def pre_hook(self, module, args):
        sf = args[0]['spatial_features']
        self.occ = sf.abs().amax(1) > 0

    def at(self, h, w):
        o = self.occ
        if o is None:
            raise RuntimeError('no BEV occupancy recorded for this batch')
        return resize(o, h, w)


def resize(occ, h, w):
    """(B, H, W) occupancy at (h, w): nearest when upsampled by an integer factor, occupied-if-any-child when downsampled."""
    H, W = occ.shape[-2:]
    if (h, w) == (H, W):
        return occ
    if h % H == 0 and w % W == 0 and h // H == w // W:
        f = h // H
        return occ.repeat_interleave(f, 1).repeat_interleave(f, 2)
    if H % h == 0 and W % w == 0 and H // h == W // w:
        return torch.nn.functional.max_pool2d(occ[:, None].float(), H // h)[:, 0] > 0
    raise ValueError(f'a {h}x{w} map is not an integer rescale of the {H}x{W} BEV input')


def _backbone_2d(model):
    m = getattr(model, 'backbone_2d', None)
    if m is None:
        raise ValueError('the model has no backbone_2d: no BEV input to take occupancy from')
    return m


def ring_masks(h, w, pc_range, rings, device=None):
    """{(r0, r1): (h, w) bool} over cell centres, rows = y and columns = x as spconv's dense() lays the map out."""
    x0, y0, _, x1, y1, _ = [float(v) for v in pc_range]
    xs = x0 + (torch.arange(w, dtype=torch.float64) + 0.5) * (x1 - x0) / w
    ys = y0 + (torch.arange(h, dtype=torch.float64) + 0.5) * (y1 - y0) / h
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    r = torch.sqrt(xx * xx + yy * yy)
    return {(a, b): ((r >= a) & (r < b)).to(device) for a, b in rings}


@torch.no_grad()
def bn2d_resolutions(model, batch, to_gpu=True):
    """The (h, w) map sizes the model's BatchNorm2d layers see, from one eval-mode forward (no statistic changes)."""
    if to_gpu:
        from pcdet.models import load_data_to_gpu
        load_data_to_gpu(batch)
    sizes, hooks = {}, []
    for n, m in adabn_utils.bn_layers(model):
        if isinstance(m, torch.nn.BatchNorm2d):
            hooks.append(m.register_forward_pre_hook(lambda mod, a, n=n: sizes.__setitem__(n, tuple(a[0].shape[-2:]))))
    was = model.training
    model.eval()
    try:
        model(batch)
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    return sizes


@torch.no_grad()
def measure_shares(model, loader, resolutions, pc_range, rings, logger=None, to_gpu=True):
    """Per frame: the empty share at every (h, w) in `resolutions`, and per ring at the BEV input resolution. Only the 3D
    backbone runs (a pre-hook on the 2D backbone records the occupancy and stops the forward). Returns means and spreads."""
    if to_gpu:
        from pcdet.models import load_data_to_gpu
    occ = Occupancy()

    def stop(module, args):
        occ.pre_hook(module, args)
        raise _Stop

    h = _backbone_2d(model).register_forward_pre_hook(stop)
    was = model.training
    model.eval()
    per_res = {r: [] for r in resolutions}
    per_ring, masks, in_hw = {tuple(r): [] for r in rings}, None, None
    try:
        for i, batch in enumerate(loader):
            if to_gpu:
                load_data_to_gpu(batch)
            try:
                model(batch)
            except _Stop:
                pass
            o = occ.occ
            for r in resolutions:
                per_res[r] += (1.0 - resize(o, *r).float().mean((1, 2))).tolist()
            if masks is None:
                in_hw = [int(o.shape[-2]), int(o.shape[-1])]
                masks = ring_masks(in_hw[0], in_hw[1], pc_range, rings, o.device)
            for k, m in masks.items():
                per_ring[k] += (1.0 - o[:, m].float().mean(1)).tolist()
            if logger is not None and i % 50 == 0:
                logger.info('[share] occupancy pass %d/%d' % (i + 1, len(loader)))
    finally:
        h.remove()
        model.train(was)

    def summ(v):
        t = torch.tensor(v, dtype=torch.float64)
        return dict(mean=float(t.mean()), std=float(t.std()) if len(v) > 1 else 0.0, frames=len(v))
    return dict(resolutions={'%dx%d' % r: summ(v) for r, v in per_res.items()},
                rings={'%g-%g' % k: summ(v) for k, v in per_ring.items()},
                input_resolution=in_hw)


@torch.no_grad()
def reestimate_bn_share(model, loader, share, logger=None, to_gpu=True):
    """AdaBN with every BatchNorm2d's batch statistics mixed at `share`: 'own' (the batch's own empty share, = plain AdaBN)
    or {(h, w): e}. Returns (saved statistics, diagnostics per BatchNorm2d: map, the mean own share, the share used)."""
    if to_gpu:
        from pcdet.models import load_data_to_gpu
    layers = adabn_utils.bn_layers(model)
    if any(adabn_utils._is_ds(m) for _, m in layers):
        raise NotImplementedError('per-domain BN is not supported by the share-mixed re-estimation')
    saved = {n: tuple(t.clone() for t in adabn_utils._stats(m)) for n, m in layers}
    momenta = {n: m.momentum for n, m in layers}
    tracked = {n: m.num_batches_tracked.clone() for n, m in layers}
    was_training = model.training
    model.eval()
    occ = Occupancy()
    hook = _backbone_2d(model).register_forward_pre_hook(occ.pre_hook)
    count, own, used, maps = {}, {}, {}, {}

    def mixed_forward(name, bn):
        def forward(x):
            h, w = x.shape[-2], x.shape[-1]
            o = occ.at(h, w).reshape(-1)                                   # (B * h * w,)
            c = x.shape[1]
            xt = x.transpose(0, 1).reshape(c, -1)                          # (C, B * h * w)
            n_o, n_e = int(o.sum()), int((~o).sum())
            if n_o == 0 or n_e == 0:
                raise ValueError(f'{name}: a {h}x{w} batch with {n_e} empty and {n_o} occupied cells')
            e_own = n_e / (n_e + n_o)
            e = e_own if share == 'own' else float(share[(h, w)])
            mu_e, mu_o = xt[:, ~o].mean(1), xt[:, o].mean(1)
            mean = e * mu_e + (1.0 - e) * mu_o
            d = xt - mean[:, None]
            var = e * (d[:, ~o] ** 2).mean(1) + (1.0 - e) * (d[:, o] ** 2).mean(1)
            k = xt.shape[1]
            count[name] += 1
            own[name] += (e_own - own[name]) / count[name]
            used[name], maps[name] = e, [int(h), int(w)]
            bn.running_mean += (mean - bn.running_mean) / count[name]
            bn.running_var += (var * k / max(k - 1, 1) - bn.running_var) / count[name]
            y = (x - mean[None, :, None, None]) / torch.sqrt(var[None, :, None, None] + bn.eps)
            if bn.affine:
                y = y * bn.weight[None, :, None, None] + bn.bias[None, :, None, None]
            return y
        return forward

    for n, m in layers:
        m.running_mean.zero_()
        m.running_var.fill_(1)
        m.num_batches_tracked.zero_()
        m.momentum = None
        if isinstance(m, torch.nn.BatchNorm2d):
            count[n], own[n] = 0, 0.0
            m.forward = mixed_forward(n, m)
        else:
            m.train()
    try:
        for i, batch in enumerate(loader):
            if to_gpu:
                load_data_to_gpu(batch)
            model(batch)
            if logger is not None and i % 50 == 0:
                logger.info('[share] statistics pass %d/%d (share %s)' % (i + 1, len(loader),
                                                                          share if share == 'own' else 'fixed'))
    finally:
        hook.remove()
        for n, m in layers:
            if 'forward' in m.__dict__:
                del m.forward
            m.momentum = momenta[n]
            m.num_batches_tracked.copy_(tracked[n])
        model.train(was_training)
    diag = {n: dict(map=maps[n], own_share=own[n], share_used=used[n]) for n in count}
    if logger is not None:
        for n, d in diag.items():
            logger.info('[share] %-40s map %s own empty share %.4f, used %.4f' % (n, d['map'], d['own_share'],
                                                                                 d['share_used']))
    return saved, diag
