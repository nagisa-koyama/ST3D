"""BatchNorm whose dense layers take their TRAINING statistics in the source sensor's cone (`MODEL.BN_CONE: True`; absent =
unchanged).

Why (experiments_md 20261003_05 §5 item 80; user 2026-11-30 「GN-cone は学習のときから視野内の統計で正規化している ->これを
AdaBNですることはできないだろうか」, then 2 seeds approved): on P_f->P_s, GN-cone takes each PandarGT frame's dense statistics over
its cone's cells in training, but a BN control's statistics come from whole BEV maps that are 86 % empty, so AdaBN in the cone
at test time (item 79's mask arm) swaps in statistics the weights never saw. Here every BatchNorm2d becomes ConeBatchNorm2d:

- training, on a batch that carries `norm_cone` (a dataset config with NORM_STATS_CONE: True; pcdet/datasets/norm_cone.py,
  the cone tracked through the augmentor): the batch statistics are taken over the cone's cells of every frame of the batch
  (norm_swap._Cone's weights, the GN-cone cell set), every cell is normalized with them, and the running statistics are
  updated from them as torch's BatchNorm updates its own (momentum, or the cumulative average when momentum is None;
  unbiased variance);
- training on a batch without `norm_cone`, and evaluation: plain BatchNorm2d. A training dataset without NORM_STATS_CONE is
  refused at build time (install_bn_cone), so plain statistics cannot reach training unnoticed; plain AdaBN (adabn_utils)
  then re-estimates over every cell, and item 45's masked AdaBN (adabn_masked, which overrides BatchNorm2d.forward) over the
  cone's cells, both unchanged.
The sparse BatchNorm1d layers are unchanged (a PandarGT frame's active voxels lie in its field of view). State-dict keys and
parameters are BatchNorm2d's. UDA-legal: the cone is the sensor's published field of view. Tests: tests/test_bn_cone.py.
"""
import torch

from .norm_swap import _Cone


class ConeBatchNorm2d(torch.nn.BatchNorm2d):
    def __init__(self, num_features, cone, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__(num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats)
        self._cone = [cone]                                   # shared, not a submodule

    def forward(self, x):
        if not self.training or x.dim() != 4:
            return super().forward(x)
        B, C, H, W = x.shape
        wts = self._cone[0].weights(B, H, W, x.device)
        if wts is None:
            return super().forward(x)
        w = wts.to(x.dtype).reshape(B, 1, H * W)                                  # 1 inside a frame's cone
        n = w.sum()
        xf = x.reshape(B, C, H * W)
        mean = (xf * w).sum((0, 2)) / n                                           # (C,)
        xc = xf - mean[None, :, None]
        var = (xc * xc * w).sum((0, 2)) / n                                       # biased, as BN normalizes
        if self.track_running_stats:
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
                f = 1.0 / float(self.num_batches_tracked) if self.momentum is None else self.momentum
                self.running_mean.mul_(1 - f).add_(mean.detach() * f)
                self.running_var.mul_(1 - f).add_(var.detach() * (n / torch.clamp(n - 1, min=1)) * f)
        y = (xc / torch.sqrt(var[None, :, None] + self.eps)).reshape(B, C, H, W)
        if self.affine:
            y = y * self.weight[None, :, None, None] + self.bias[None, :, None, None]
        return y


def install_bn_cone(model, dataset=None):
    """Replace every plain BatchNorm2d of `model` in place (at build time) by ConeBatchNorm2d; returns the number replaced.
    A training dataset (dataset.training) without NORM_STATS_CONE is refused."""
    if dataset is not None and getattr(dataset, 'training', False) and \
            not dataset.dataset_cfg.get('NORM_STATS_CONE', False):
        raise ValueError('MODEL.BN_CONE: the training dataset config needs NORM_STATS_CONE: True (the source cone)')
    cone = _Cone()
    model._bn_cone_hook = model.register_forward_pre_hook(cone.pre_hook)
    targets = [(n, m) for n, m in model.named_modules() if type(m) is torch.nn.BatchNorm2d]
    for name, bn in targets:
        new = ConeBatchNorm2d(bn.num_features, cone, eps=bn.eps, momentum=bn.momentum, affine=bn.affine,
                              track_running_stats=bn.track_running_stats)
        new.load_state_dict(bn.state_dict())
        new.to(bn.weight.device if bn.affine else bn.running_mean.device)
        parent = model
        *path, leaf = name.split('.')
        for p in path:
            parent = getattr(parent, p)
        setattr(parent, leaf, new)
    return len(targets)
