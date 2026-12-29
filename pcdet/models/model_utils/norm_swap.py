"""LayerNorm / GroupNorm in place of every BatchNorm (`MODEL.NORM_SWAP`; absent = unchanged).

Why (experiments_md 20261003_05 §5 item 68, design fixed 2026-11-28 16:42 JST, before any number): items 57-60r located the
forward pair's far residual in the normalization layers. LN and GN keep no running statistics, so there is no train / test
mismatch and nothing for AdaBN to fix; item 68 asks whether either transfers better than BN on nuScenes -> KITTI.

    MODEL:
        NORM_SWAP: {TYPE: layer}            # or {TYPE: group, MAX_GROUPS: 32}

Every BatchNorm1d / BatchNorm2d is replaced at build time (pcdet/models/__init__.build_network), keeping its eps:
- `layer`: per-element LayerNorm over channels. A sparse layer's (N, C) voxel features and a BEV map's (B, C, H, W) cells are
  each normalized by their own C values; per-channel gamma / beta.
- `group`: GroupNorm with G = min(MAX_GROUPS, C) groups (C must divide). Statistics per frame: in the sparse 3D backbone over
  the frame's active voxels (the frame of each row is the batch index of the last sparse convolution's output, recorded by a
  forward hook, as range_bn's positions), on BEV maps over every cell (torch.nn.GroupNorm). Per-channel gamma / beta.
gamma = 1, beta = 0 at initialization (a fresh model). Single GPU or DDP alike: nothing is synchronised, nothing is running.
UDA-legal: an architecture fixed a priori. Tests: tests/test_norm_swap.py.

`CONE_STATS: True` (`group` only; experiments_md 20261003_05 §5 item 74b, user decision 2026-11-29 ~11:10 JST, absent =
unchanged): the BEV GroupNorms become ConeGroupNorm. A frame whose batch_dict carries `norm_cone` (a dataset with
NORM_STATS_CONE: pcdet/datasets/norm_cone.py; flash) takes its statistics over the BEV cells whose centre lies in its cone, then
normalizes every cell with them; a frame without one is plain GroupNorm. The sparse layers are unchanged (a flash frame's
active voxels lie in its field of view). In TRAINING a batch without `norm_cone` raises (a source config missing
NORM_STATS_CONE would otherwise train plain GN unnoticed); in evaluation it falls back to plain GN (a 360 deg target). The first
forward with cones prints each map's per-frame headings and masked-cell shares (the smoke's check). Tests:
tests/test_norm_swap_cone.py.
"""
import math

import torch
import torch.nn.functional as F


class _Rows:
    """The indices of the last sparse convolution's output (shared by every sparse norm layer of a model)."""

    def __init__(self):
        self.last = None

    def hook(self, module, inputs, output):
        self.last = output.indices

    def batch_index(self, n):
        if self.last is None or self.last.shape[0] != n:
            raise RuntimeError('sparse norm input of %d rows does not follow a recorded sparse convolution output (%s)'
                               % (n, None if self.last is None else self.last.shape[0]))
        return self.last[:, 0].long()


class ElementLayerNorm(torch.nn.Module):
    """LayerNorm over the channel axis of (N, C) or (B, C, H, W) input, per element."""

    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.num_features, self.eps = int(num_features), float(eps)
        self.weight = torch.nn.Parameter(torch.ones(self.num_features))
        self.bias = torch.nn.Parameter(torch.zeros(self.num_features))

    def extra_repr(self):
        return '%d, eps=%g' % (self.num_features, self.eps)

    def forward(self, x):
        if x.dim() == 2:
            return F.layer_norm(x, (self.num_features,), self.weight, self.bias, self.eps)
        if x.dim() == 4:
            y = F.layer_norm(x.permute(0, 2, 3, 1), (self.num_features,), self.weight, self.bias, self.eps)
            return y.permute(0, 3, 1, 2)
        raise ValueError('ElementLayerNorm input of shape %s' % (tuple(x.shape),))


class SparseGroupNorm(torch.nn.Module):
    """GroupNorm over (N, C) sparse-voxel features, statistics per frame (the batch index of each row)."""

    def __init__(self, num_groups, num_features, rows, eps=1e-5):
        super().__init__()
        assert num_features % num_groups == 0, (num_features, num_groups)
        self.num_groups, self.num_features, self.eps = int(num_groups), int(num_features), float(eps)
        self.weight = torch.nn.Parameter(torch.ones(self.num_features))
        self.bias = torch.nn.Parameter(torch.zeros(self.num_features))
        self._rows = [rows]                                   # shared, not a submodule

    def extra_repr(self):
        return '%d, %d, eps=%g' % (self.num_groups, self.num_features, self.eps)

    def forward(self, x):
        assert x.dim() == 2 and x.shape[1] == self.num_features, tuple(x.shape)
        n, C, G = x.shape[0], self.num_features, self.num_groups
        b = self._rows[0].batch_index(n)
        B = int(b.max()) + 1 if n else 0
        xg = x.view(n, G, C // G)
        cnt = torch.zeros(B, device=x.device, dtype=x.dtype).index_add(0, b, torch.ones_like(b, dtype=x.dtype))
        cnt = (cnt * (C // G)).clamp_min(1.0)[:, None]                                         # (B, 1)
        mean = torch.zeros(B, G, device=x.device, dtype=x.dtype).index_add(0, b, xg.sum(-1)) / cnt
        xc = xg - mean[b][:, :, None]
        var = torch.zeros(B, G, device=x.device, dtype=x.dtype).index_add(0, b, (xc * xc).sum(-1)) / cnt
        y = (xc / torch.sqrt(var[b][:, :, None] + self.eps)).reshape(n, C)
        return y * self.weight + self.bias


def cone_mask(h, w, pc_range, fov_degree, heading_degree, device=None):
    """(h, w) bool over a BEV map laid out as spconv's dense() lays it out (rows y, columns x, spanning pc_range): True where
    the cell centre lies in the cone of full angle `fov_degree` about the axis at `heading_degree` (counter-clockwise from +x),
    apex at the origin, forward half. The same test as pcdet/utils/adabn_masked.bev_cone_mask (and extract_fov_gt), computed
    on `device`."""
    x0, y0, _, x1, y1, _ = [float(v) for v in pc_range]
    xs = x0 + (torch.arange(w, dtype=torch.float64, device=device) + 0.5) * (x1 - x0) / w
    ys = y0 + (torch.arange(h, dtype=torch.float64, device=device) + 0.5) * (y1 - y0) / h
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    a = -math.radians(heading_degree)
    xr = xx * math.cos(a) - yy * math.sin(a)
    yr = xx * math.sin(a) + yy * math.cos(a)
    return (torch.atan2(yr, xr).abs() < math.radians(fov_degree) / 2.0) & (xr > 0)


class _Cone:
    """Each frame's cone for one forward pass (batch_dict['norm_cone'], (B, 8): fov, heading, point-cloud range; fov 0 = no
    cone), set by a forward pre-hook on the detector. The BEV masks are built once per map size within a forward."""

    REPORTS = 2                                               # map sizes printed on the first forward with cones

    def __init__(self):
        self.params, self.cache, self.reported = None, {}, 0

    def pre_hook(self, module, args):
        bd = args[0] if args else None
        p = bd.get('norm_cone', None) if isinstance(bd, dict) else None
        if p is not None and not torch.is_tensor(p):
            p = torch.as_tensor(p)
        self.params, self.cache = p, {}

    def weights(self, b, h, w, device):
        """(B, h * w, 1) float64 weights (1 inside the frame's cone, or everywhere for a frame without one), or None if no
        frame of the batch has a cone."""
        p = self.params
        if p is None:
            return None
        if p.dim() != 2 or p.shape[0] != b or p.shape[1] != 8:
            raise RuntimeError('norm_cone of shape %s for a batch of %d frames' % (tuple(p.shape), b))
        key = (h, w, str(device))
        if key not in self.cache:
            m = torch.ones(b, h, w, dtype=torch.bool, device=device)
            for i in range(b):
                fov = float(p[i, 0])
                if fov > 0:
                    m[i] = cone_mask(h, w, p[i, 2:8].tolist(), fov, float(p[i, 1]), device)
                    if not bool(m[i].any()):
                        raise ValueError('norm_cone: the cone selects no cell of a %dx%d map (frame %d)' % (h, w, i))
            if self.reported < self.REPORTS:
                self.reported += 1
                print('norm_cone: %dx%d map, %d frames, headings %s, masked-cell shares %s'
                      % (h, w, b, [round(float(v), 1) for v in p[:, 1]],
                         [round(float(v), 4) for v in m.reshape(b, -1).float().mean(1)]), flush=True)
            self.cache[key] = m.reshape(b, h * w, 1).to(torch.float64)
        return self.cache[key]


class ConeGroupNorm(torch.nn.GroupNorm):
    """torch.nn.GroupNorm on (B, C, H, W) whose statistics, for a frame with a cone, are taken over that cone's cells only;
    every cell is normalized with them. Same parameters and state-dict keys as torch.nn.GroupNorm."""

    def __init__(self, num_groups, num_channels, cone, eps=1e-5):
        super().__init__(num_groups, num_channels, eps=eps, affine=True)
        self._cone = [cone]                                   # shared, not a submodule

    def forward(self, x):
        if x.dim() != 4:
            return super().forward(x)
        B, C, H, W = x.shape
        wts = self._cone[0].weights(B, H, W, x.device)
        if wts is None:
            if self.training:
                raise RuntimeError('ConeGroupNorm (NORM_SWAP.CONE_STATS) in training on a batch without norm_cone: the '
                                   'training dataset config needs NORM_STATS_CONE: True')
            return super().forward(x)
        G = self.num_groups
        wts = wts.to(x.dtype)
        cnt = wts.sum(1) * (C // G)                                                           # (B, 1)
        mean = torch.bmm(x.reshape(B, C, H * W), wts).view(B, G, C // G).sum(-1) / cnt        # (B, G)
        xc = x.reshape(B, G, C // G, H * W) - mean[:, :, None, None]
        var = torch.bmm((xc * xc).reshape(B, C, H * W), wts).view(B, G, C // G).sum(-1) / cnt
        y = (xc / torch.sqrt(var[:, :, None, None] + self.eps)).reshape(B, C, H, W)
        return y * self.weight[:, None, None] + self.bias[:, None, None]


def norm_swap_layers(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (ElementLayerNorm, SparseGroupNorm,
                                                                        torch.nn.GroupNorm))]


def install_norm_swap(model, cfg):
    """Replace every BatchNorm1d / BatchNorm2d of `model` in place (at build time); returns the number replaced."""
    kind = cfg['TYPE']
    assert kind in ('layer', 'group'), kind
    max_groups = int(cfg.get('MAX_GROUPS', 32))
    cone = None
    if cfg.get('CONE_STATS', False):
        if kind != 'group':
            raise ValueError('NORM_SWAP.CONE_STATS needs TYPE group (LayerNorm is per element: no element set to choose)')
        cone = _Cone()
        model._norm_cone_hook = model.register_forward_pre_hook(cone.pre_hook)
    rows = _Rows()
    if kind == 'group':
        import spconv.pytorch as spconv
        model._norm_swap_hooks = [m.register_forward_hook(rows.hook) for m in model.modules()
                                  if isinstance(m, spconv.conv.SparseConvolution)]
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    for name, bn in targets:
        C, eps = bn.num_features, bn.eps
        if kind == 'layer':
            new = ElementLayerNorm(C, eps)
        elif isinstance(bn, torch.nn.BatchNorm1d):
            new = SparseGroupNorm(min(max_groups, C), C, rows, eps)
        elif cone is not None:
            new = ConeGroupNorm(min(max_groups, C), C, cone, eps=eps)
        else:
            new = torch.nn.GroupNorm(min(max_groups, C), C, eps=eps, affine=True)
        new.to(bn.weight.device)
        parent = model
        *path, leaf = name.split('.')
        for p in path:
            parent = getattr(parent, p)
        setattr(parent, leaf, new)
    return len(targets)
