"""The backward pass of a two-task row: plain sum or PCGrad (Yu et al., NeurIPS 2020) on the SHARED trunk.

PCGrad here projects only the trunk's gradients. Each head keeps its own task's gradient. (torchjd.backward over all
parameters, the form of ST3D's self-training loop, puts the heads into the projection: the heads have one zero row, so
their norms dilute the trunk's projection and the heads' own gradients are rescaled.) With two tasks PCGrad has the
closed form below; tests/test_pcseg_mtl_grads.py checks it against torchjd's PCGrad and mtl_backward.

Under DDP each task's gradient is averaged over the ranks BEFORE the projection, so the result is the one-GPU result on
the global batch and does not depend on the GPU count.
"""
import torch
import torch.distributed as dist

MODES = ('sum', 'pcgrad')


def pcgrad_two(a, b):
    """PCGrad of two flat gradients, summed: each loses its component along the other where they conflict."""
    dot = torch.dot(a, b)
    if dot >= 0:
        return a + b
    return a - dot / torch.dot(b, b) * b + b - dot / torch.dot(a, a) * a


def _flat(grads, params):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(grads, params)])


def _average(x):
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(x)
        x /= dist.get_world_size()
    return x


def _assign(flat, params):
    i = 0
    for p in params:
        p.grad = flat[i:i + p.numel()].view_as(p).clone()
        i += p.numel()


def two_task_backward(loss_a, loss_b, shared, own_a, own_b, mode, groups=None, names=('det', 'seg')):
    """Fill .grad of every parameter; returns the conflict statistics. It writes .grad itself, so under DDP the caller
    turns DDP's own synchronisation off before the forward pass.

    groups: {name: parameters}, in the order of `shared`, for a cosine per trunk stage. names: the tasks' names
    in the statistics."""
    if mode not in MODES:
        raise ValueError('unknown gradient mode %r (known %s)' % (mode, MODES))
    flat, n = [], len(shared)
    for loss, own, keep in ((loss_a, own_a, True), (loss_b, own_b, False)):
        g = torch.autograd.grad(loss, list(shared) + list(own), retain_graph=keep, allow_unused=True)
        flat.append(_average(_flat(g[:n], shared)))
        _assign(_average(_flat(g[n:], own)), own)
    a, b = flat
    _assign(pcgrad_two(a, b) if mode == 'pcgrad' else a + b, shared)
    na, nb = a.norm(), b.norm()
    cos = lambda x, y: float(torch.dot(x, y) / (x.norm() * y.norm()).clamp_min(1e-30))  # noqa: E731
    stats = {'cos': cos(a, b), 'norm_' + names[0]: float(na), 'norm_' + names[1]: float(nb),
             'conflict': float(torch.dot(a, b) < 0)}
    i = 0
    for name, params in (groups or {}).items():
        m = sum(p.numel() for p in params)
        stats['cos_' + name] = cos(a[i:i + m], b[i:i + m])
        i += m
    return stats
