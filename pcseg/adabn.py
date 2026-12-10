"""AdaBN for pcseg (experiments_md episodes/20261210_01): every BatchNorm layer's running mean and variance re-estimated
on unlabelled clouds, every weight unchanged. The procedure is detection's (pcdet/utils/adabn_utils.reestimate_bn):
a reset, then a cumulative average over the batches (momentum None), the rest of the model in eval mode, in fp32.

Kept apart from pcdet.utils.adabn_utils because that one feeds a detector's batch dict and converts DSNorm layers.
The labels are removed from each batch before the forward pass, so no label can reach the statistics.
"""
import torch

BN = torch.nn.modules.batchnorm._BatchNorm
LABEL_KEYS = ('segment', 'origin_segment')


def bn_layers(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, BN)]


def strided(n, frames):
    """`frames` indices spread over range(n) by a fixed stride, as detection's train_split_stats_loader."""
    return list(range(0, n, max(1, n // max(frames, 1))))[:frames]


@torch.no_grad()
def reestimate_bn(model, loader, device):
    """Returns ({layer: (saved mean, saved var)}, [frame keys read]). The model ends in eval mode."""
    layers = bn_layers(model)
    if not layers:
        raise ValueError('no BatchNorm layer')
    saved = {n: (m.running_mean.clone(), m.running_var.clone()) for n, m in layers}
    momentum = {n: m.momentum for n, m in layers}
    model.eval()
    for _, m in layers:
        m.reset_running_stats()
        m.momentum = None                              # cumulative average over the batches
        m.train()
    seen = []
    for batch in loader:
        seen += list(batch['frame_key'])
        model({k: batch[k].to(device) for k in ('grid_coord', 'feat', 'offset')})       # never LABEL_KEYS
    for n, m in layers:
        m.momentum = momentum[n]
        if int(m.num_batches_tracked) == 0 or not (torch.isfinite(m.running_mean).all()
                                                   and torch.isfinite(m.running_var).all()):
            raise RuntimeError('%s: no finite statistics after re-estimation' % n)
    model.eval()
    return saved, seen


def bn_gap(model, saved):
    """Per layer, over channels, as detection's bn_gap: the shift of the mean in units of the saved SD, and
    |log(new SD / saved SD)|, both SDs with the layer's eps."""
    out = []
    for n, m in bn_layers(model):
        mu0, var0 = saved[n]
        out.append({'layer': n,
                    'mean_shift': float(((m.running_mean - mu0).abs() / (var0 + m.eps).sqrt()).mean()),
                    'abs_log_sd_ratio': float((0.5 * torch.log((m.running_var + m.eps) / (var0 + m.eps))).abs().mean())})
    return out
