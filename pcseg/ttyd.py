"""TTYD (Michele et al., "Train Till You Drop", ECCV 2024, arXiv 2409.04409) for pcseg: source-free adaptation of a trained SpUNet to
unlabelled target clouds (experiments_md episodes/20270101_09 §4). Written from the paper; the authors' code (github.com/valeoai/TTYD at
0aa8126, no licence) was read for the settings the paper leaves out, and none of it is copied.

Stage 1 learns a scale and a shift per channel in front of every BatchNorm layer and nothing else. The BatchNorm layers keep the SOURCE
statistics throughout (evaluation mode), so no number here depends on a batch's statistics except the reference of the stopping rule.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from . import IGNORE
from .adabn import bn_layers
from .grid_sample import grid_sample
from .pandaset_seg import augment, key_seed


# --- 1. the learned scale and shift ---------------------------------------------------------------------------------

def _affine(module, args):
    return (args[0] * module.ttyd_scale + module.ttyd_shift,)


def add_affine(model):
    """Put x -> x * scale + shift in front of every BatchNorm layer, the identity at first. The layers stay BatchNorm layers and every
    earlier key of the state_dict keeps its name. Returns the new parameters, in the order of the layers."""
    layers = bn_layers(model)
    if not layers:
        raise ValueError('no BatchNorm layer')
    out = []
    for n, m in layers:
        if hasattr(m, 'ttyd_scale'):
            raise ValueError('%s has a scale and a shift already' % n)
        m.register_parameter('ttyd_scale', nn.Parameter(torch.ones_like(m.running_mean)))
        m.register_parameter('ttyd_shift', nn.Parameter(torch.zeros_like(m.running_mean)))
        m.register_forward_pre_hook(_affine)
        out += [m.ttyd_scale, m.ttyd_shift]
    return out


def freeze_but(model, params):
    """Only `params` receive gradients."""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)


def adapting(model):
    """The mode of both stages: BatchNorm on its stored source statistics, the rest in training mode, because spconv's convolutions pass
    gradients only there. SpUNet has no dropout, so nothing else depends on the mode."""
    model.train()
    for _, m in bn_layers(model):
        m.eval()
    return model


def per_batch_bn(model):
    """The reference of the stopping rule: every BatchNorm layer normalises with the batch's own statistics. The stored ones are not
    touched (momentum 0; use under torch.no_grad). A scale and a shift in front of such a layer cancel, so the reference is the SOURCE
    model with per-batch statistics at every checkpoint, as the paper describes it."""
    model.eval()
    for _, m in bn_layers(model):
        m.train()
        m.momentum = 0.0
    return model


# --- 2. the losses of stage 1 ---------------------------------------------------------------------------------------

def entropy(logits):
    """Mean over the points of the entropy of the predicted class distribution, over all the model's classes, as a share of the largest
    possible one (0 to 1)."""
    logp = torch.log_softmax(logits, 1)
    return -(logp.exp() * logp).sum(1).mean() / float(torch.log(torch.tensor(float(logits.shape[1]))))


def class_share_gap(logits, merge, prior):
    """How far the predicted class shares are from the source's. merge: [model classes, K] 0 / 1, the classes that stand for each of the K
    evaluation classes (a model class outside them has a row of zeros). The LOGITS of merged classes are summed, then a softmax over the K.
    KL(prior || predicted share) / K, as the released code computes it (KLDivLoss 'batchmean' on a vector divides by its length); the
    paper's Eq. 2 has the other direction and no division."""
    share = torch.softmax(logits @ merge, 1).mean(0)
    return (prior * (prior.log() - share.log())).sum() / len(prior)


def stage1_loss(logits, merge, prior, margin=0.02):
    """Both terms count only what exceeds the margin (the paper's Eq. 4, 0.02 for every pair). Returns (loss, entropy, share gap)."""
    h, g = entropy(logits), class_share_gap(logits, merge, prior)
    return torch.relu(h - margin) + torch.relu(g - margin), h.detach(), g.detach()


# --- 3. the ten classes of nuScenes -> Waymo ------------------------------------------------------------------------

NAMES10 = ['car', 'bicycle', 'motorcycle', 'truck', 'other_vehicle', 'pedestrian', 'driveable', 'sidewalk', 'walkable', 'vegetation']
# nuScenes' 16 lidarseg classes -> the ten (the paper's nuScenes -> Waymo table); None: no counterpart.
NUSCENES16_TO_10 = {'car': 'car', 'bicycle': 'bicycle', 'motorcycle': 'motorcycle', 'truck': 'truck', 'bus': 'other_vehicle',
                    'construction_vehicle': 'other_vehicle', 'trailer': 'other_vehicle', 'pedestrian': 'pedestrian',
                    'driveable_surface': 'driveable', 'sidewalk': 'sidewalk', 'terrain': 'walkable', 'vegetation': 'vegetation',
                    'barrier': None, 'traffic_cone': None, 'other_flat': None, 'manmade': None}
# Waymo's raw Segmentation.Type -> the ten, for SCORING only. None: the points leave the score (riders, sign, light, pole, cone, building).
WAYMO_RAW23_TO_10 = {**{r: None for r in range(23)}, 1: 'car', 2: 'truck', 3: 'other_vehicle', 4: 'other_vehicle', 7: 'pedestrian',
                     12: 'bicycle', 13: 'motorcycle', 15: 'vegetation', 16: 'vegetation', 17: 'sidewalk', 18: 'driveable', 19: 'driveable',
                     20: 'driveable', 21: 'walkable', 22: 'sidewalk'}


def merge_matrix(model_names):
    """[model classes, 10] 0 / 1 (class_share_gap's `merge`) for a model trained on nuScenes' 16 classes."""
    if sorted(model_names) != sorted(NUSCENES16_TO_10):
        raise ValueError('not the 16 lidarseg classes: %s' % list(model_names))
    m = torch.zeros(len(model_names), len(NAMES10))
    for i, n in enumerate(model_names):
        if NUSCENES16_TO_10[n] is not None:
            m[i, NAMES10.index(NUSCENES16_TO_10[n])] = 1
    return m


def prior_of(counts, model_names):
    """The ten class shares from the SOURCE's point counts per model class."""
    c = torch.as_tensor([float(counts[n]) for n in model_names], dtype=torch.float64) @ merge_matrix(model_names).double()
    if not bool((c > 0).all()):
        raise ValueError('a class without a source point: %s' % c.tolist())
    return (c / c.sum()).float()


# --- 4. the target's clouds, without labels -------------------------------------------------------------------------

# The released configuration: any angle about z, and x mirrored half the time. augment() mirrors x and y each half the time, which after a
# turn by any angle is the same distribution (mirroring both is a turn by 180 degrees).
AUG = {'ROTATE_Z_PROB': 1.0, 'FLIP_PROB': 0.5}


class TargetViews(torch.utils.data.Dataset):
    """A target cloud twice, its points in the same order: 'plain' as recorded, 'aug' turned and flipped. No label enters a sample.

    ds: a pcseg reader (load(index) -> coord, strength, label, key); of its label nothing is used. views: which of the two to make.
    Each view: grid_coord, feat [voxels], inverse [points -> voxels]. The plain view's voxel draw is fixed by the frame's key."""

    def __init__(self, ds, views=('plain', 'aug'), aug=AUG):
        if not views or set(views) - {'plain', 'aug'}:
            raise ValueError('views %s' % (views,))
        self.ds, self.views, self.aug = ds, tuple(views), dict(aug)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        coord, strength, _, key = self.ds.load(index)
        out = {'frame_key': key}
        for v in self.views:
            if v == 'plain':
                xyz, rng = coord, np.random.default_rng(key_seed(key))
            else:
                rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))         # torch reseeds numpy in every worker
                xyz = augment(coord, rng, self.aug)
            idx, grid, inverse = grid_sample(xyz, self.ds.grid_size, rng)
            out[v] = {'grid_coord': grid, 'feat': np.concatenate([xyz[idx], strength[idx]], 1).astype(np.float32), 'inverse': inverse}
        return out


def collate_views(samples):
    """{'frame_key': [..], view: {'grid_coord', 'feat', 'offset' (cumulative voxels), 'inverse' (into the batch's voxels)}}."""
    out = {'frame_key': [s['frame_key'] for s in samples]}
    for v in samples[0]:
        if v == 'frame_key':
            continue
        n = np.cumsum([len(s[v]['feat']) for s in samples])
        start = np.concatenate([[0], n[:-1]])
        out[v] = {'grid_coord': torch.as_tensor(np.concatenate([s[v]['grid_coord'] for s in samples]), dtype=torch.int32),
                  'feat': torch.as_tensor(np.concatenate([s[v]['feat'] for s in samples])),
                  'offset': torch.as_tensor(n, dtype=torch.long),
                  'inverse': torch.as_tensor(np.concatenate([s[v]['inverse'] + o for s, o in zip(samples, start)]), dtype=torch.long)}
    return out


def point_logits(model, view, device):
    """Class scores per POINT of a collated view, in fp32."""
    b = {k: view[k].to(device, non_blocking=True) for k in ('grid_coord', 'feat', 'offset')}
    return model(b).float()[view['inverse'].to(device, non_blocking=True)]


def student_logits(model, view, device):
    """Class scores per VOXEL of the model in `adapting` mode, under autocast on a GPU: the precision the source model was trained in, and a
    third of the time of fp32 (episode §4). The teacher, the agreement and the score run in fp32, as every evaluation here."""
    b = {k: view[k].to(device, non_blocking=True) for k in ('grid_coord', 'feat', 'offset')}
    with torch.autocast('cuda', enabled=torch.device(device).type == 'cuda'):
        return model(b).float()


STAGE2_SCALE = 1024


class Step:
    """One optimiser step, with autocast's loss scaling on a GPU. `skipped` counts the steps the scaler left out because a gradient overflowed.

    fixed_scale: a constant scale instead of torch's (65,536 at first, doubled every 2,000 steps). Stage 2 starts at its highest learning rate,
    and torch's first scale made it lose step 5: after 250 iterations the weights were 0.33 of their own change away from fp32's, against 0.08
    between two fp32 runs and 0.12 with a scale of 1,024, which lost no step (job 46009, episode §4)."""

    def __init__(self, opt, device, fixed_scale=None):
        how = {} if fixed_scale is None else {'init_scale': float(fixed_scale), 'growth_interval': 10 ** 9}
        self.opt, self.scaler = opt, torch.amp.GradScaler('cuda', enabled=torch.device(device).type == 'cuda', **how)
        self.skipped = 0

    def __call__(self, loss):
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        before = self.scaler.get_scale()
        self.scaler.update()
        self.skipped += self.scaler.get_scale() < before


# --- 5. when to stop ------------------------------------------------------------------------------------------------

@torch.no_grad()
def predictions(model, loader, device):
    """[per batch: uint8 argmax over all the model's classes, per point]. The model's mode is the caller's."""
    return [point_logits(model, b['plain'], device).argmax(1).to(torch.uint8).cpu() for b in loader]


def agreement(a, b):
    """The share of points on which two lists of predictions agree, averaged over the batches as in the released code."""
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        raise ValueError('predictions of different points')
    return float(np.mean([float((x == y).float().mean()) for x, y in zip(a, b)]))


def first_fall(values):
    """Index of the last checkpoint before the agreement falls for the first time (the paper's Eq. 7), or None while it has not fallen."""
    for i in range(len(values) - 1):
        if values[i + 1] < values[i]:
            return i
    return None


# --- 6. pseudo-labels of stage 2 ------------------------------------------------------------------------------------
# DT-ST's (Zhao et al., CVPR 2023, its thresholds after da-sac), the image recipe TTYD takes over with its defaults. Classes are the
# model's own 16 (the released command's pl_no_mapping), not the ten.

BETA, MOMENTUM, UPPER, LOWER = 0.001, 0.9, 0.80, 0.20


def start_shares(num_classes, device='cpu'):
    return torch.full((num_classes,), BETA, device=device)


def update_shares(shares, probs):
    """The moving mean probability of every class. A class still at its starting value takes the batch's mean at once."""
    now = probs.mean(0)
    shares = torch.where((now > 1e-8) & (shares == BETA), now, shares)
    return shares * MOMENTUM + (1 - MOMENTUM) * now


def pseudo_labels(probs, shares):
    """[points] the predicted class where its probability exceeds the class's threshold, else IGNORE. Threshold: 0.8 of the batch's highest
    probability among the points of that class, lowered for a class whose moving share is near 0.001 or below, never under 0.2."""
    conf, label = probs.max(1)
    peak = torch.zeros_like(shares).scatter_reduce_(0, label, conf, 'amax')
    cut = (peak * UPPER * (1 - torch.exp(-shares / BETA))).clamp_min(LOWER)
    return torch.where(conf > cut[label], label, torch.full_like(label, IGNORE))


def stage2_loss(logits, labels):
    """Entropy, without a margin, plus cross-entropy on the kept points, both with weight 1. Returns (loss, entropy, cross-entropy)."""
    h, kept = entropy(logits), labels != IGNORE
    ce = nn.functional.cross_entropy(logits[kept], labels[kept]) if bool(kept.any()) else logits.sum() * 0.0
    return h + ce, h.detach(), ce.detach()


# --- 7. the teacher of stage 2 --------------------------------------------------------------------------------------

def snd(probs):
    """Soft neighbourhood density of a few points' class probabilities (Saito et al., ICCV 2021): the entropy of each point's softmax
    similarity to all of them, averaged. Higher: the predictions form denser groups."""
    f = nn.functional.normalize(probs)
    p = torch.softmax(f @ f.t() * 20, 1)
    return float(-(p * torch.log(p + 1e-5)).sum(1).mean())


class Teacher:
    """DT-ST's dynamic teacher. It takes one step towards the student (EMA, 0.99) once the student's density score has risen on more than
    half of the batches it trained on since the last step; asked after 9 batches, then after every third, and done anyway after more than 30."""

    def __init__(self, model, student, alpha=0.99, points=100):
        self.model, self.student, self.alpha, self.points = model.eval(), student, alpha, points
        for p in model.parameters():
            p.requires_grad_(False)
        self.views, self.scores, self.steps, self.passes = [], [], 0, 0

    @torch.no_grad()
    def step(self):
        for p, q in zip(self.model.parameters(), self.student.parameters()):
            p.mul_(self.alpha).add_(q.detach(), alpha=1 - self.alpha)
        self.steps += 1
        self.views, self.scores = [], []

    def remember(self, view, logits, inverse, generator=None):
        """The batch the student just trained on (its augmented view, on the CPU) and the density of its voxel `logits`, at the voxels of a
        few random points."""
        pick = inverse[torch.randperm(len(inverse), generator=generator)[:self.points]].cpu()
        self.views.append(({k: view[k] for k in ('grid_coord', 'feat', 'offset')}, pick))
        self.scores.append(snd(torch.softmax(logits.detach().float()[pick.to(logits.device)], 1)))

    @torch.no_grad()
    def maybe_step(self, device):
        """After the student's update. Returns whether the teacher moved."""
        n = len(self.scores)
        if n < 9 or (n - 9) % 3:
            return False
        now = []
        for view, pick in self.views:
            logits = student_logits(self.student, view, device)     # the same mode and precision as the score it is held against
            now.append(snd(torch.softmax(logits[pick.to(device)], 1)))
        self.passes += n
        if np.mean(np.array(now) > np.array(self.scores)) > 0.5 or n > 30:
            self.step()
            return True
        return False


def stage2_optimizer(model, iterations=20010, lr=0.0025):
    """AdamW, the last layer at lr and everything else at a tenth; the rate falls to zero with power 0.9."""
    head = [p for n, p in model.named_parameters() if n.startswith('final.')]
    rest = [p for n, p in model.named_parameters() if not n.startswith('final.')]
    if not head or not rest:
        raise ValueError('%d parameters in the last layer, %d elsewhere' % (len(head), len(rest)))
    opt = torch.optim.AdamW([{'params': head, 'lr': lr}, {'params': rest, 'lr': lr / 10}])
    return opt, torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=iterations, power=0.9)


# --- 8. the two stages ----------------------------------------------------------------------------------------------

def endless(loader):
    while True:
        yield from loader


def class_shares(preds, num_classes):
    """Predicted class shares of a list of predictions: what shows a collapse into one class, without a label."""
    c = sum(torch.bincount(p.long(), minlength=num_classes) for p in preds).double()
    return (c / c.sum()).tolist()


def run_stage1(model, loader, stop_loader, merge, prior, device, iterations=20000, every=1000, lr=1e-5, log=None, save=None):
    """Learns the scales and shifts on the augmented clouds of `loader` and stops by the agreement on the clouds of `stop_loader`. The model
    leaves with the values of the checkpoint the rule picks. Returns {'agreement': [..], 'picked': iteration, 'fell': bool}."""
    if iterations % every:
        raise ValueError('%d iterations, a checkpoint every %d' % (iterations, every))
    params = add_affine(model)
    freeze_but(model, params)
    merge, prior = merge.to(device), prior.to(device)
    opt = torch.optim.AdamW(params, lr=lr)                         # its default weight decay, 0.01, is the paper's
    step = Step(opt, device)
    reference = predictions(per_batch_bn(model), stop_loader, device)
    states, agree, fall = [], [], None
    batches = endless(loader)
    for it in range(iterations + 1):
        if it % every == 0:
            now = predictions(model.eval(), stop_loader, device)
            states.append([p.detach().clone() for p in params])
            agree.append(agreement(now, reference))
            if save is not None:
                save(it, params)
            if log is not None:
                log({'iteration': it, 'agreement': agree[-1], 'shares': class_shares(now, len(merge))})
            fall = first_fall(agree)
            if fall is not None or it == iterations:
                break
            adapting(model)
        view = next(batches)['aug']
        loss, h, g = stage1_loss(student_logits(model, view, device)[view['inverse'].to(device)], merge, prior)
        if not torch.isfinite(loss):
            raise FloatingPointError('stage 1, iteration %d: loss %s' % (it, float(loss)))
        step(loss)
        if log is not None and it % 50 == 0:
            log({'iteration': it, 'loss': float(loss), 'entropy': float(h), 'share_gap': float(g)})
    pick = len(agree) - 1 if fall is None else fall
    with torch.no_grad():
        for p, s in zip(params, states[pick]):
            p.copy_(s)
    return {'agreement': agree, 'picked': pick * every, 'fell': fall is not None, 'skipped_steps': step.skipped}


def run_stage2(model, loader, device, iterations=20010, lr=0.0025, log=None, save=None, save_every=5000):
    """Self-training from stage 1's model: the student sees the augmented cloud, the teacher the same cloud as recorded. Everything is
    trained but the BatchNorm statistics. The last student is the result. Returns {'teacher_steps', 'student_passes', 'skipped_steps'}."""
    for p in model.parameters():
        p.requires_grad_(True)
    teacher = Teacher(copy.deepcopy(model), model)
    opt, sch = stage2_optimizer(model, iterations, lr)
    adapting(model)
    step, shares, batches = Step(opt, device, fixed_scale=STAGE2_SCALE), None, endless(loader)
    for it in range(iterations):
        b = next(batches)
        view = b['aug']
        logits = student_logits(model, view, device)
        teacher.remember(view, logits, view['inverse'])
        with torch.no_grad():
            probs = torch.softmax(point_logits(teacher.model, b['plain'], device), 1)
            shares = update_shares(start_shares(probs.shape[1], probs.device) if shares is None else shares, probs)
            labels = pseudo_labels(probs, shares)
        loss, h, ce = stage2_loss(logits[view['inverse'].to(logits.device)], labels)
        if not torch.isfinite(loss):
            raise FloatingPointError('stage 2, iteration %d: loss %s' % (it, float(loss)))
        step(loss)
        sch.step()
        teacher.maybe_step(device)
        if log is not None and it % 50 == 0:
            kept = labels != IGNORE
            log({'iteration': it, 'loss': float(loss), 'entropy': float(h), 'cross_entropy': float(ce), 'kept': float(kept.float().mean()),
                 'teacher_steps': teacher.steps, 'student_passes': teacher.passes, 'lr': opt.param_groups[0]['lr'],
                 'shares': class_shares([labels[kept].cpu()], probs.shape[1]) if bool(kept.any()) else None})
        if save is not None and ((it + 1) % save_every == 0 or it + 1 == iterations):
            save(it + 1, model)
    model.eval()
    return {'teacher_steps': teacher.steps, 'student_passes': teacher.passes, 'skipped_steps': step.skipped}
