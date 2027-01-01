"""pcseg/ttyd.py, piece by piece (experiments_md episodes/20270101_09 §4)."""
import copy
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pcseg import ttyd  # noqa: E402
from pcseg.adabn import bn_layers  # noqa: E402


class Small(nn.Module):
    """A stand-in for SpUNet that runs on a CPU: rows = voxels, two BatchNorm layers."""

    def __init__(self, c_in=4, n=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c_in, 8, bias=False), nn.BatchNorm1d(8, eps=1e-3, momentum=0.01), nn.ReLU(),
                                 nn.Linear(8, 8, bias=False), nn.BatchNorm1d(8, eps=1e-3, momentum=0.01), nn.ReLU())
        self.final = nn.Linear(8, n)

    def forward(self, batch):
        return self.final(self.net(batch['feat']))


def source_model(seed=0):
    torch.manual_seed(seed)
    m = Small()
    for _ in range(50):                                            # source statistics that differ from the target's
        m.train()(dict(feat=torch.randn(64, 4) * 2 + 1))
    return m.eval()


TARGET = dict(feat=torch.randn(200, 4, generator=torch.Generator().manual_seed(1)) * 0.7 - 0.5)


# --- 1. scale and shift ---

def test_the_scale_and_shift_start_as_the_identity():
    m = source_model()
    before, keys = m(TARGET), list(m.state_dict())
    params = ttyd.add_affine(m)
    assert torch.equal(before, m(TARGET)) and torch.equal(before, ttyd.adapting(m)(TARGET))
    assert len(params) == 4 and sum(p.numel() for p in params) == 32
    assert [k for k in m.state_dict() if 'ttyd' not in k] == keys
    with pytest.raises(ValueError):
        ttyd.add_affine(m)


def test_they_act_before_the_normalisation():
    m = source_model()
    ttyd.add_affine(m)
    bn = bn_layers(m)[0][1]
    x = torch.randn(30, 8)
    with torch.no_grad():
        bn.ttyd_scale.copy_(torch.arange(1., 9.))
        bn.ttyd_shift.copy_(torch.arange(8.) - 3)
    y = bn(x)
    want = ((x * bn.ttyd_scale + bn.ttyd_shift) - bn.running_mean) / (bn.running_var + bn.eps).sqrt() * bn.weight + bn.bias
    assert torch.allclose(y, want, atol=1e-5)


def test_an_update_moves_only_the_scale_and_shift():
    m = source_model()
    params = ttyd.add_affine(m)
    ttyd.freeze_but(m, params)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    opt = torch.optim.AdamW(params, lr=1e-2)
    ttyd.adapting(m)(TARGET).square().mean().backward()
    assert all((p.grad is not None) == any(p is q for q in params) for p in m.parameters())
    opt.step()
    moved = {k for k, v in m.state_dict().items() if not torch.equal(v, before[k])}
    assert moved == {k for k in before if 'ttyd' in k}              # no weight and no BatchNorm buffer


def test_adapting_fixes_the_statistics_and_leaves_the_rest_in_training_mode():
    m = source_model()
    ttyd.adapting(m)
    assert not any(b.training for _, b in bn_layers(m)) and m.training and m.net[0].training


def test_the_reference_of_the_stopping_rule_is_the_source_model_whatever_was_learned():
    """A scale and a shift cancel when the layer normalises by the batch: the released code (the checkpoint itself with per-batch
    statistics) and the paper (PTBN of the source model) name the same model."""
    src, m = source_model(), source_model()
    for p in ttyd.add_affine(m):
        with torch.no_grad():
            p.add_(0.3 * torch.rand_like(p))
    before = {k: v.clone() for k, v in m.state_dict().items()}
    for _, bn in bn_layers(src) + bn_layers(m):
        bn.eps = 1e-12                                              # eps is added to the variance, the one term that does not cancel
    with torch.no_grad():
        a, b = ttyd.per_batch_bn(src)(TARGET), ttyd.per_batch_bn(m)(TARGET)
        assert not torch.allclose(a, src.eval()(TARGET), atol=0.1)
    assert torch.allclose(a, b, atol=1e-5)
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items() if 'num_batches' not in k)


# --- 2. the losses of stage 1 ---

MERGE = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])        # five classes to three, the last to none
PRIOR = torch.tensor([0.7, 0.2, 0.1])


def test_the_entropy_is_one_for_a_uniform_prediction_and_zero_for_a_certain_one():
    assert ttyd.entropy(torch.zeros(7, 16)).item() == pytest.approx(1)
    assert ttyd.entropy(1e3 * torch.eye(16)).item() == pytest.approx(0, abs=1e-6)
    half = torch.full((3, 16), -1e3)
    half[:, :4] = 0                                                # four equal classes of sixteen: log 4 / log 16
    assert ttyd.entropy(half).item() == pytest.approx(0.5)


def test_the_share_gap_by_hand():
    logits = torch.tensor([[2., 1., 0.5, 0., 9.], [0., 0., 0., 3., 9.]])
    merged = np.array([[2, 1.5, 0], [0, 0, 3]])                    # the last class leaves, the second and third add up
    p = np.exp(merged) / np.exp(merged).sum(1, keepdims=True)
    share, prior = p.mean(0), PRIOR.numpy()
    want = (prior * np.log(prior / share)).sum() / 3
    assert ttyd.class_share_gap(logits, MERGE, PRIOR).item() == pytest.approx(want, rel=1e-5)
    kl = torch.nn.KLDivLoss(reduction='batchmean')(torch.tensor(np.log(share)), PRIOR.double())
    assert want == pytest.approx(kl.item(), rel=1e-5)              # torch's own, the released code's call


def test_the_share_gap_is_zero_at_the_source_shares():
    logits = torch.tensor([[0., 0., 0., 0., 5.]]).repeat(4, 1)
    logits[:, 0], logits[:, 1], logits[:, 3] = PRIOR.log()
    assert ttyd.class_share_gap(logits, MERGE, PRIOR).item() == pytest.approx(0, abs=1e-7)


def test_nothing_is_learned_inside_the_margin_and_both_terms_count_outside_it():
    flat = torch.zeros(4, 5, requires_grad=True)
    loss, h, g = ttyd.stage1_loss(flat, MERGE, PRIOR)
    assert loss.item() == pytest.approx((h - 0.02 + max(g - 0.02, 0)).item()) and h.item() == pytest.approx(1)
    sure = torch.full((10, 5), -60.)
    for i, c in enumerate([0] * 7 + [1] * 2 + [3]):                # certain, in the source's shares
        sure[i, c] = 60.
    sure.requires_grad_(True)
    loss, h, g = ttyd.stage1_loss(sure, MERGE, PRIOR)
    loss.backward()
    assert loss.item() == 0 and not sure.grad.any() and h < 0.02 and g < 0.02


def test_one_class_for_everything_is_punished():
    """The failure of an entropy loss alone (detection's item 65): certain and wrong in its shares."""
    one = torch.zeros(10, 5)
    one[:, 0] = 60.
    loss, h, g = ttyd.stage1_loss(one, MERGE, PRIOR)
    assert h < 1e-6 and loss.item() > 1


# --- 3. the ten classes and the source's shares ---

COUNTS = '/home/koyama/data/pcseg/ttyd/nuscenes_train_counts.json'
# class_prior of the released code for nuScenes -> Waymo (utils_source_free/learn_mapping_utils.py), in the order of NAMES10
PUBLISHED = [0.059987716, 0.000225618, 0.000649914, 0.024919322, 0.018033373, 0.003561290, 0.489500864, 0.108002309, 0.106319672, 0.188799922]


def test_every_class_has_an_entry_in_the_tables():
    from pcseg.class_map import WAYMO_RAW23_NAMES, build_class_map
    names = build_class_map('nuscenes_lidarseg16').names
    m = ttyd.merge_matrix(names)
    assert m.shape == (16, 10) and set(m.unique().tolist()) == {0., 1.} and (m.sum(0) >= 1).all()
    assert [n for i, n in enumerate(names) if m[i].sum() == 0] == [n for n in names if n in ('barrier', 'traffic_cone', 'other_flat', 'manmade')]
    assert m[:, 4].sum() == 3 and m.sum() == 12
    raw = ttyd.WAYMO_RAW23_TO_10
    assert sorted(raw) == list(range(23)) and {v for v in raw.values() if v} == set(ttyd.NAMES10)
    pairs = {WAYMO_RAW23_NAMES[r]: v for r, v in raw.items() if v}
    print(pairs)
    for word, ten in (('ped', 'pedestrian'), ('truck', 'truck'), ('sidewalk', 'sidewalk'), ('walkable', 'walkable'), ('trunk', 'vegetation'),
                      ('curb', 'sidewalk'), ('road', 'driveable'), ('bus', 'other_vehicle')):
        hit = {v for n, v in pairs.items() if word in n.lower()}
        assert hit == {ten}, (word, hit)
    with pytest.raises(ValueError):
        ttyd.merge_matrix(names[:-1])


def test_the_shares_by_hand():
    names = list(ttyd.NUSCENES16_TO_10)
    counts = dict.fromkeys(names, 1)
    counts['manmade'] = 10 ** 9                                    # has no counterpart: must not count
    p = ttyd.prior_of(counts, names)
    assert p.sum().item() == pytest.approx(1) and p[4].item() == pytest.approx(3 / 12) and p[0].item() == pytest.approx(1 / 12)
    with pytest.raises(ValueError):
        ttyd.prior_of(dict(counts, car=0), names)


@pytest.mark.skipif(not os.path.isfile(COUNTS), reason='nuScenes class counts absent')
def test_the_shares_counted_from_the_source_labels_are_the_published_ones():
    import json
    from pcseg.class_map import build_class_map
    d = json.load(open(COUNTS))
    assert d['split'] == 'train' and d['frames'] == 28130
    p = ttyd.prior_of(d['counts'], build_class_map('nuscenes_lidarseg16').names).numpy()
    assert np.abs(p / (np.array(PUBLISHED) / sum(PUBLISHED)) - 1).max() < 0.03, (p / PUBLISHED).tolist()


# --- 4. the target's clouds ---

class Reader:
    """A pcseg reader on made-up clouds; `label` is what a leak would carry."""
    grid_size = 0.05

    def __init__(self, label=0, n=6):
        self.label, self.n = label, n

    def __len__(self):
        return self.n

    def load(self, i):
        rng = np.random.default_rng(i)
        c = (rng.random((500 + 40 * i, 3)) * [4, 4, 1] + [3, -2, -1]).astype(np.float32)
        return c, rng.random((len(c), 1), dtype=np.float32), np.full(len(c), self.label), 'frame%d' % i


def test_no_label_reaches_a_batch():
    def batch(label):
        np.random.seed(3)
        return ttyd.collate_views([ttyd.TargetViews(Reader(label))[i] for i in range(3)])
    a, b = batch(1), batch(7)
    assert set(a) == {'frame_key', 'plain', 'aug'} and set(a['aug']) == set(a['plain']) == {'grid_coord', 'feat', 'offset', 'inverse'}
    assert all(torch.equal(a[v][k], b[v][k]) for v in ('plain', 'aug') for k in a[v])


def test_both_views_hold_the_same_points_in_the_same_order():
    np.random.seed(0)
    ds, r = ttyd.TargetViews(Reader()), Reader()
    b = ttyd.collate_views([ds[i] for i in range(4)])
    coord = torch.as_tensor(np.concatenate([r.load(i)[0] for i in range(4)]))
    for v in ('plain', 'aug'):
        near = b[v]['feat'][b[v]['inverse']][:, :3]                # the representative of every point's voxel
        assert len(near) == len(coord)
        # a turn about z and a flip keep the distance to the z axis and the height
        assert (near[:, :2].norm(dim=1) - coord[:, :2].norm(dim=1)).abs().max() < 0.05 * 2 ** 0.5 + 1e-3
        assert (near[:, 2] - coord[:, 2]).abs().max() < 0.05 + 1e-3
        cloud = torch.bucketize(torch.arange(len(b[v]['feat'])), b[v]['offset'], right=True)[b[v]['inverse']]
        assert cloud.bincount().tolist() == [500, 540, 580, 620]   # no point looks into another cloud
    assert (b['plain']['feat'][b['plain']['inverse']][:, :3] - coord).abs().max() < 0.05 + 1e-3
    assert (b['aug']['feat'][b['aug']['inverse']][:, :2] - coord[:, :2]).abs().max() > 1


def test_the_plain_view_is_fixed_and_the_other_is_drawn_anew():
    np.random.seed(0)
    ds = ttyd.TargetViews(Reader())
    a, b = ds[2], ds[2]
    assert np.array_equal(a['plain']['feat'], b['plain']['feat']) and not np.array_equal(a['aug']['feat'][:50], b['aug']['feat'][:50])
    assert set(ttyd.TargetViews(Reader(), views=('plain',))[0]) == {'frame_key', 'plain'}
    with pytest.raises(ValueError):
        ttyd.TargetViews(Reader(), views=('label',))


def test_the_plain_view_is_the_evaluation_sample_of_the_reader():
    """The clouds the agreement and the teacher see are those AdaBN and the scoring see."""
    from pcseg.pandaset_seg import sample_of
    r = Reader()
    r.training, r.aug = False, None
    a, b = ttyd.TargetViews(r)[1]['plain'], sample_of(r, 1)
    assert all(np.array_equal(a[k], b[k]) for k in ('grid_coord', 'feat', 'inverse'))


# --- 5. when to stop ---

def test_the_rule_takes_the_checkpoint_before_the_first_fall():
    assert ttyd.first_fall([0.80, 0.85, 0.86, 0.855, 0.90]) == 2    # the first fall, although a later value is higher
    assert ttyd.first_fall([0.80, 0.79]) == 0
    assert ttyd.first_fall([0.80, 0.80, 0.81]) is None and ttyd.first_fall([0.8]) is None       # level is no fall


def test_the_agreement_is_the_mean_over_batches():
    a = [torch.tensor([1, 2, 3, 4], dtype=torch.uint8), torch.tensor([5, 5], dtype=torch.uint8)]
    b = [torch.tensor([1, 2, 0, 0], dtype=torch.uint8), torch.tensor([5, 5], dtype=torch.uint8)]
    assert ttyd.agreement(a, b) == pytest.approx(0.75) and ttyd.agreement(a, a) == 1
    with pytest.raises(ValueError):
        ttyd.agreement(a, b[:1])


def test_measuring_the_agreement_changes_nothing_in_the_model():
    m = source_model()
    ttyd.add_affine(m)
    ld = torch.utils.data.DataLoader(ttyd.TargetViews(Reader(), views=('plain',)), batch_size=2, collate_fn=ttyd.collate_views)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    ref = ttyd.predictions(ttyd.per_batch_bn(m), ld, 'cpu')
    now = ttyd.predictions(m.eval(), ld, 'cpu')
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items() if 'num_batches' not in k)
    assert [len(x) for x in ref] == [1040, 1200, 1360] == [len(x) for x in now] and 0 <= ttyd.agreement(ref, now) < 1


# --- 6. pseudo-labels ---

def test_the_moving_shares():
    s = ttyd.start_shares(3)
    p = torch.tensor([[0.8, 0.2, 0.], [0.6, 0.4, 0.]])
    s = ttyd.update_shares(s, p)
    assert s.tolist() == pytest.approx([0.7, 0.3, 0.0009])         # a class never predicted keeps falling from its start
    s = ttyd.update_shares(s, torch.tensor([[0., 1., 0.]]))
    assert s.tolist() == pytest.approx([0.63, 0.37, 0.00081])


def test_the_thresholds_by_hand():
    from pcseg import IGNORE
    probs = torch.tensor([[0.90, 0.05, 0.05], [0.73, 0.20, 0.07], [0.71, 0.20, 0.09],       # class 0: cut 0.9 * 0.8 = 0.72
                          [0.25, 0.40, 0.35], [0.33, 0.33, 0.34]])                           # class 1: 0.32; class 2, a rare one: the floor
    shares = torch.tensor([0.5, 0.3, 0.0001])
    assert ttyd.pseudo_labels(probs, shares).tolist() == [0, 0, IGNORE, 1, 2]
    even = torch.tensor([0.5, 0.3, 0.3])
    low = torch.tensor([[0.34, 0.33, 0.33], [0.05, 0.05, 0.90], [0.30, 0.30, 0.40]])
    assert ttyd.pseudo_labels(low, even).tolist() == [0, 2, IGNORE]                          # the same class under a full threshold
    sixteen = torch.full((1, 16), 0.054)
    sixteen[0, 3] = 0.19
    assert ttyd.pseudo_labels(sixteen, torch.full((16,), 0.5)).tolist() == [IGNORE]          # never under 0.2


def test_the_thresholds_agree_with_a_plain_loop():
    from pcseg import IGNORE
    g = torch.Generator().manual_seed(0)
    probs = torch.softmax(torch.randn(400, 16, generator=g) * 3, 1)
    shares = torch.rand(16, generator=g) * 0.004
    want = []
    for p in probs.tolist():
        c = int(np.argmax(p))
        top = max(q[c] for q in probs.tolist() if int(np.argmax(q)) == c)
        want.append(c if p[c] > max(top * 0.8 * (1 - np.exp(-shares[c].item() / 0.001)), 0.2) else IGNORE)
    got = ttyd.pseudo_labels(probs, shares).tolist()
    assert got == want and 0 < got.count(IGNORE) < 400


def test_the_second_loss():
    from pcseg import IGNORE
    logits = torch.tensor([[2., 0., 0.], [0., 3., 0.], [1., 1., 1.]], requires_grad=True)
    loss, h, ce = ttyd.stage2_loss(logits, torch.tensor([0, IGNORE, 2]))
    want = -(torch.log_softmax(logits, 1)[0, 0] + torch.log_softmax(logits, 1)[2, 2]) / 2
    assert ce.item() == pytest.approx(want.item()) and loss.item() == pytest.approx((h + ce).item())
    loss, h, ce = ttyd.stage2_loss(logits, torch.full((3,), IGNORE))
    loss.backward()
    assert ce.item() == 0 and torch.isfinite(loss) and torch.isfinite(logits.grad).all()    # no kept point: the entropy alone


# --- 7. the teacher ---

def test_the_density_score():
    alike, apart = torch.ones(5, 4) / 4, torch.eye(4)
    assert ttyd.snd(alike) == pytest.approx(np.log(5), abs=1e-3) and ttyd.snd(apart) == pytest.approx(0, abs=1e-3)


def teacher_case():
    student = source_model()
    teacher = ttyd.Teacher(copy.deepcopy(student), student, points=20)
    view = dict(TARGET, grid_coord=torch.zeros(200, 3), offset=torch.tensor([200]))
    return student, teacher, view


@pytest.mark.parametrize('now, moves_after', [(1.0, 9), (-1.0, 33)])
def test_the_teacher_moves_when_the_students_density_rose(now, moves_after, monkeypatch):
    student, t, view = teacher_case()
    with torch.no_grad():
        for p in student.parameters():
            p.add_(1)
    before = [p.clone() for p in t.model.parameters()]
    for i in range(1, 40):
        monkeypatch.setattr(ttyd, 'snd', lambda p: 0.0)
        t.remember(view, student(view), torch.arange(200))
        monkeypatch.setattr(ttyd, 'snd', lambda p: now)
        if t.maybe_step('cpu'):
            break
        assert all(torch.equal(a, b) for a, b in zip(before, t.model.parameters()))
    assert i == moves_after and t.steps == 1 and not t.views and not t.scores
    assert t.passes == sum(range(9, moves_after + 1, 3))
    for a, b in zip(before, t.model.parameters()):
        assert torch.allclose(b, a + 0.01, atol=1e-5)              # 0.99 teacher + 0.01 student


def test_the_score_is_taken_again_on_the_same_points():
    student, t, view = teacher_case()
    for _ in range(9):
        t.remember(view, student(view), torch.arange(200).flip(0))
    first = list(t.scores)
    got = []
    real = ttyd.snd
    try:
        ttyd.snd = lambda p: got.append(real(p)) or got[-1]
        t.maybe_step('cpu')
    finally:
        ttyd.snd = real
    assert got == pytest.approx(first, abs=1e-6)                    # an unchanged student scores the same, so the teacher stays
    assert t.steps == 0


def test_the_second_stage_trains_everything_and_the_last_layer_ten_times_faster():
    m = source_model()
    ttyd.add_affine(m)
    for p in m.parameters():
        p.requires_grad_(True)
    opt, sch = ttyd.stage2_optimizer(m, iterations=10)
    assert [g['lr'] for g in opt.param_groups] == pytest.approx([0.0025, 0.00025])
    assert sum(len(g['params']) for g in opt.param_groups) == len(list(m.parameters())) and len(opt.param_groups[0]['params']) == 2
    for _ in range(5):
        opt.step()
        sch.step()
    assert opt.param_groups[0]['lr'] == pytest.approx(0.0025 * 0.5 ** 0.9)


# --- 8. the reader without labels, and the two stages ---

TOOLS = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'tools'))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)


def waymo_data():
    import _init_path  # noqa: F401
    import train_seg
    cwd = os.getcwd()
    os.chdir(TOOLS)                                                # _BASE_CONFIG_ paths are relative to tools/
    try:
        d = train_seg.load_cfg('cfgs/pcseg/spunet-waymo-top.yaml').DATA
    finally:
        os.chdir(cwd)
    if not os.path.isdir(d.ROOT) or not os.path.isfile(d.INDEX):
        pytest.skip('Waymo absent')
    return d


def test_the_targets_reader_never_opens_the_labels(monkeypatch):
    from pcseg import waymo_as_nuscenes as w, waymo_seg
    d = waymo_data()
    seg = sorted(waymo_seg.load_index(d['INDEX'], 'train'))[::400]
    with_, without = w.WaymoAsNuScenes(d, 'train', True, seg), w.WaymoAsNuScenes(d, 'train', False, seg)
    pick = range(0, len(with_), max(1, len(with_) // 5))
    a = [with_.load(i) for i in pick]
    monkeypatch.setattr(waymo_seg, 'read_labels', lambda *_: pytest.fail('a label file was read'))
    b = [without.load(i) for i in pick]
    for x, y in zip(a, b):
        assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[3] == y[3]
        assert y[2] is None and x[2].min() >= 0 and len(x[2]) == len(x[0])
        assert 0 <= y[1].min() and y[1].max() <= 1


def test_waymo_is_turned_into_the_axes_of_nuscenes():
    """Forward is +y there. The TOP LiDAR stands 1.43 m ahead of the vehicle frame's origin, so its clouds are centred ahead of it."""
    from pcseg.waymo_as_nuscenes import turn
    got = turn(np.array([[10., 2., 1.], [0., -3., 0.]], dtype=np.float32))
    assert got.tolist() == [[-2., 10., 1.], [3., 0., 0.]] and got.dtype == np.float32


class SmallSet(torch.utils.data.Dataset):
    """Voxel views for the stand-in model: `feat` from the target's distribution, two points per voxel."""

    def __init__(self, n=32):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        f = torch.randn(60, 4, generator=torch.Generator().manual_seed(i)).numpy() * 0.7 - 0.5
        v = {'grid_coord': np.zeros((60, 3), np.int64), 'feat': f.astype(np.float32), 'inverse': np.arange(120) % 60}
        return {'frame_key': str(i), 'plain': v, 'aug': dict(v, feat=(f * 1.02).astype(np.float32))}


def small_loader(batch=4):
    return torch.utils.data.DataLoader(SmallSet(), batch_size=batch, collate_fn=ttyd.collate_views)


def test_the_first_stage_ends_at_the_checkpoint_the_rule_picks(monkeypatch):
    names = list(ttyd.NUSCENES16_TO_10)
    merge, prior = ttyd.merge_matrix(names), ttyd.prior_of(dict.fromkeys(names, 1), names)
    fake, kept, log = iter([0.5, 0.6, 0.7, 0.65, 0.9]), {}, []
    monkeypatch.setattr(ttyd, 'agreement', lambda a, b: next(fake))
    m = source_model()
    weights = {k: v.clone() for k, v in m.state_dict().items()}
    r = ttyd.run_stage1(m, small_loader(), small_loader(8), merge, prior, 'cpu', iterations=40, every=10, lr=1e-2, log=log.append,
                        save=lambda it, ps: kept.update({it: [p.detach().clone() for p in ps]}))
    assert r == {'agreement': [0.5, 0.6, 0.7, 0.65], 'picked': 20, 'fell': True, 'skipped_steps': 0} and sorted(kept) == [0, 10, 20, 30]
    now = [p for n, p in m.named_parameters() if 'ttyd' in n]
    assert all(torch.equal(a, b) for a, b in zip(now, kept[20])) and not torch.equal(now[0], kept[30][0])
    assert all(torch.equal(v, weights[k]) for k, v in m.state_dict().items() if 'ttyd' not in k and 'num_batches' not in k)
    shares = [e['shares'] for e in log if 'shares' in e]
    assert len(shares) == 4 and all(sum(s) == pytest.approx(1) for s in shares)


def test_the_first_stage_lowers_its_loss_and_takes_the_last_checkpoint_without_a_fall(monkeypatch):
    names = list(ttyd.NUSCENES16_TO_10)
    merge, prior = ttyd.merge_matrix(names), ttyd.prior_of(dict.fromkeys(names, 1), names)
    monkeypatch.setattr(ttyd, 'agreement', lambda a, b: 0.5)
    log = []
    r = ttyd.run_stage1(source_model(), small_loader(), small_loader(8), merge, prior, 'cpu', iterations=200, every=100, lr=1e-2, log=log.append)
    loss = [e['loss'] for e in log if 'loss' in e]
    assert r['picked'] == 200 and not r['fell'] and loss[-1] < loss[0]


def test_the_second_stage_runs_and_keeps_the_source_statistics():
    m = source_model()
    ttyd.add_affine(m)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    log, kept = [], []
    r = ttyd.run_stage2(m, small_loader(), 'cpu', iterations=60, log=log.append, save=lambda it, _: kept.append(it), save_every=25)
    assert kept == [25, 50, 60] and r['student_passes'] >= 9 and len(log) == 2 and 0 <= log[0]['kept'] <= 1
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k]) == ('running' in k or 'num_batches' in k), k


# --- 9. the score ---

def test_the_second_table_takes_the_largest_output_among_the_allowed_classes():
    from pcseg.cross_score import evaluate_cross

    class Fixed(nn.Module):
        def forward(self, b):
            return b['feat']
    feat = torch.tensor([[0., 5., 1.], [3., 2., 1.], [0., 9., 2.], [0., 1., 0.5]])
    raw = np.array([1, 0, 1, 1, -1])
    batch = {'feat': feat, 'inverse': torch.tensor([0, 1, 2, 2, 3]), 'origin_segment': torch.tensor(raw), 'frame_key': ['a', 'b'],
             'origin_offset': torch.tensor([2, 5])}
    keys, t, t2 = evaluate_cross(Fixed(), [batch], 2, 3, 'cpu', unlabelled=True, allowed=[0, 2])
    assert keys == ['a', 'b'] and t.tolist() == [[[1, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, 2, 0]]]
    assert t2.tolist() == [[[1, 0, 0], [0, 0, 1]], [[0, 0, 0], [0, 0, 2]]]                  # class 1 never wins, the points stay
    plain = evaluate_cross(Fixed(), [batch], 2, 3, 'cpu', unlabelled=True)
    assert len(plain) == 2 and np.array_equal(plain[1], t)
    with pytest.raises(ValueError):
        evaluate_cross(Fixed(), [batch], 2, 3, 'cpu', allowed=[0, 2])                       # an undeclared negative label still raises


# --- on a GPU, the real network ---

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='spconv needs CUDA')


@needs_gpu
def test_spunet_starts_unchanged_learns_only_its_scales_and_can_be_copied():
    from pcseg.spunet import SpUNet
    dev = torch.device('cuda')
    torch.manual_seed(0)
    m = SpUNet(in_channels=4, num_classes=16).to(dev)
    b = ttyd.collate_views([ttyd.TargetViews(Reader(n=3))[i] for i in range(3)])
    view = {k: b['plain'][k].to(dev) for k in ('grid_coord', 'feat', 'offset')}
    for _ in range(3):
        m.train()(view)
    with torch.no_grad():
        plain = m.eval()(view)
        params = ttyd.add_affine(m)
        same, trained_mode = m(view), ttyd.adapting(m)(view)
    assert torch.equal(plain, same) and torch.allclose(plain, trained_mode, atol=1e-3) and len(params) == 2 * 59
    ttyd.freeze_but(m, params)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    opt = torch.optim.AdamW(params, lr=1e-3)
    m(view).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params) and m.final.weight.grad is None
    assert sum(bool(p.grad.any()) for p in params) == len(params)                           # every layer is reached
    opt.step()
    assert {k for k, v in m.state_dict().items() if not torch.equal(v, before[k])} == {k for k in before if 'ttyd' in k}
    twin = copy.deepcopy(m).eval()
    with torch.no_grad():
        assert torch.equal(twin(view), m.eval()(view))
        next(twin.parameters()).add_(1)
    assert not torch.equal(next(twin.parameters()), next(m.parameters()))


@needs_gpu
def test_the_gradients_under_autocast_are_those_of_fp32():
    """On real target clouds and a trained model where they exist; the scales and shifts are all stage 1 learns."""
    import train_seg
    from pcseg import engine
    from pcseg.waymo_as_nuscenes import WaymoAsNuScenes
    ckpt = '/home/koyama/data/wandb/run-20261116_160222-dhuzl3zm/files/ckpt/checkpoint_epoch_50.pth'
    if not os.path.isfile(ckpt):
        pytest.skip('source model absent')
    ds, dev = ttyd.TargetViews(WaymoAsNuScenes(waymo_data(), 'train', False), ('plain',)), torch.device('cuda')
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        cfg = train_seg.load_cfg('cfgs/pcseg/spunet-nuscenes.yaml')
    finally:
        os.chdir(cwd)
    m = train_seg.build_model(cfg, 16).to(dev)
    engine.load_checkpoint(ckpt, m)
    names = list(ttyd.NUSCENES16_TO_10)
    params = ttyd.add_affine(m)
    ttyd.freeze_but(m, params)
    ttyd.adapting(m)
    view = ttyd.collate_views([ds[i] for i in (0, 9000)])['plain']
    grads, logits = [], []
    for amp in (False, True):
        x = ttyd.student_logits(m, view, dev) if amp else m({k: view[k].to(dev) for k in ('grid_coord', 'feat', 'offset')})
        loss = ttyd.stage1_loss(x, ttyd.merge_matrix(names).to(dev), torch.full((10,), 0.1, device=dev))[0]
        g = torch.autograd.grad(loss * 2. ** 16, params)
        grads.append(torch.cat([v.flatten().double() for v in g]) / 2. ** 16)
        logits.append(x.detach())
    same = (logits[0].argmax(1) == logits[1].argmax(1)).float().mean().item()
    cos = torch.nn.functional.cosine_similarity(*grads, dim=0).item()
    ratio = (grads[1].norm() / grads[0].norm()).item()
    print('same class %.5f, cosine %.6f, length %.5f' % (same, cos, ratio))
    assert same > 0.995 and cos > 0.99 and abs(ratio - 1) < 0.02


def test_stage_2_keeps_a_constant_loss_scale_and_reports_lost_steps(monkeypatch):
    """Torch's default first scale (65,536) lost step 5 of stage 2, at its highest learning rate (job 46009, 20270101_09 §4)."""
    made = []

    class Scaler:
        """Loses the second step, as an overflow does."""

        def __init__(self, device, init_scale=65536., growth_interval=2000, enabled=True):
            made.append((init_scale, growth_interval))
            self.s, self.n = init_scale, 0

        def scale(self, loss):
            return loss

        def step(self, opt):
            self.n += 1
            if self.n != 2:
                opt.step()

        def update(self):
            self.s /= 2 if self.n == 2 else 1

        def get_scale(self):
            return self.s
    monkeypatch.setattr(torch.amp, 'GradScaler', Scaler)
    m = source_model()
    ttyd.add_affine(m)
    r = ttyd.run_stage2(m, small_loader(), 'cpu', iterations=4)
    assert made == [(ttyd.STAGE2_SCALE, 10 ** 9)] and ttyd.STAGE2_SCALE == 1024 and r['skipped_steps'] == 1
    made.clear()
    ttyd.Step(torch.optim.SGD(m.parameters(), lr=0.1), 'cpu')
    assert made == [(65536., 2000)]                                # stage 1 keeps torch's own
