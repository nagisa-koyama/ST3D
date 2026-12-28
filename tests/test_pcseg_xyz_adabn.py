"""The intensity-free input, AdaBN and the detection-complementarity counts (experiments_md episodes/20261210_01)."""
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

from pcseg import adabn
from pcseg.spunet import SpUNet

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')


def _load_cfg(name, monkeypatch):
    monkeypatch.chdir(TOOLS)
    monkeypatch.syspath_prepend(TOOLS)
    import train_seg
    return train_seg, train_seg.load_cfg('cfgs/pcseg/%s.yaml' % name)


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TOOLS, 'analysis', name + '.py'))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# --- the input columns ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize('sensor', ['64', 'gt'])
def test_xyz_config_is_the_oracle_but_the_input(sensor, monkeypatch):
    t, a = _load_cfg('spunet-pandaset%s' % sensor, monkeypatch)
    b = t.load_cfg('cfgs/pcseg/spunet-pandaset%s-xyz.yaml' % sensor)
    assert a.DATA == b.DATA and a.OPTIMIZATION == b.OPTIMIZATION and a.EVAL == b.EVAL
    diff = {k for k in set(a.MODEL) | set(b.MODEL) if a.MODEL.get(k) != b.MODEL.get(k)}
    assert diff == {'IN_CHANNELS', 'FEATURE_COLUMNS'}
    assert b.MODEL.IN_CHANNELS == 3 and list(b.MODEL.FEATURE_COLUMNS) == [0, 1, 2]


def test_xyz_smoke_is_the_row_but_the_smoke_overrides(monkeypatch):
    t, row = _load_cfg('spunet-pandaset64-xyz', monkeypatch)
    smoke, ref = (t.load_cfg('cfgs/pcseg/%s.yaml' % n) for n in ('spunet-pandaset64-xyz-smoke', 'spunet-p1-a4-intensity-smoke'))
    assert smoke.MODEL == row.MODEL and smoke.OPTIMIZATION == ref.OPTIMIZATION and smoke.EVAL == ref.EVAL
    assert smoke.DATA.SPLITS == ref.DATA.SPLITS and smoke.DATA.AUG == row.DATA.AUG


def _capture(model):
    """The features the network builds its sparse tensor from, without running spconv kernels."""
    import pcseg.spunet as mod
    seen = {}

    class Stop(Exception):
        pass

    class Fake:
        def __init__(self, features, **kw):
            seen['features'] = features
            raise Stop

    return mod, Fake, seen, Stop


@pytest.mark.parametrize('columns', [None, [0, 1, 2]])
def test_the_network_sees_only_the_named_columns(columns, monkeypatch):
    model = SpUNet(4 if columns is None else 3, 5, channels=(8, 8), layers=(1, 1), base_channels=8, feature_columns=columns)
    mod, Fake, seen, Stop = _capture(model)
    monkeypatch.setattr(mod.spconv, 'SparseConvTensor', Fake)
    feat = torch.arange(24.).reshape(6, 4)
    batch = {'grid_coord': torch.zeros(6, 3, dtype=torch.int32), 'feat': feat, 'offset': torch.tensor([6])}
    with pytest.raises(Stop):
        model(batch)
    want = feat if columns is None else feat[:, :3]
    assert torch.equal(seen['features'], want)
    if columns is None:
        assert seen['features'] is feat                                  # the path of every earlier row
    changed = dict(batch, feat=torch.cat([feat[:, :3], feat[:, 3:] + 7], 1))
    with pytest.raises(Stop):
        model(changed)
    assert torch.equal(seen['features'], want) == (columns is not None)     # intensity reaches only the 4-column net


@pytest.mark.parametrize('columns', [[0, 1], [0, 1, 1], [-1, 0, 1]])
def test_bad_feature_columns_raise(columns):
    with pytest.raises(ValueError):
        SpUNet(3, 5, channels=(8, 8), layers=(1, 1), base_channels=8, feature_columns=columns)


# --- AdaBN ------------------------------------------------------------------------------------------------------------

class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 6)
        self.bn = nn.BatchNorm1d(6, eps=1e-3, momentum=0.01)
        self.out = nn.Linear(6, 3)
        self.keys = []

    def forward(self, batch):
        self.keys.append(sorted(batch))
        return self.out(self.bn(self.lin(batch['feat'])))


def _batches(scale=1.0, n=5):
    g = torch.Generator().manual_seed(0)
    return [{'feat': scale * torch.randn(50, 4, generator=g) + 2, 'grid_coord': torch.zeros(50, 3), 'offset': torch.tensor([50]),
             'segment': torch.zeros(50), 'origin_segment': np.zeros(50), 'frame_key': ['f%d' % i]} for i in range(n)]


def test_reestimate_is_the_mean_over_batches_and_leaves_the_weights():
    m, data = _Toy(), _batches(3.0)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    saved, seen = adabn.reestimate_bn(m, data, torch.device('cpu'))
    with torch.no_grad():
        h = [m.lin(b['feat']) for b in data]
    assert torch.allclose(m.bn.running_mean, torch.stack([x.mean(0) for x in h]).mean(0), atol=1e-5)
    assert torch.allclose(m.bn.running_var, torch.stack([x.var(0) for x in h]).mean(0), rtol=1e-4)
    assert seen == ['f%d' % i for i in range(5)] and not m.training and not m.bn.training and m.bn.momentum == 0.01
    after = m.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if 'running' not in k and 'tracked' not in k)
    assert torch.equal(saved['bn'][0], before['bn.running_mean'])
    gap = adabn.bn_gap(m, saved)
    assert len(gap) == 1 and gap[0]['mean_shift'] > 0
    assert adabn.bn_gap(m, {'bn': (m.bn.running_mean.clone(), m.bn.running_var.clone())})[0]['abs_log_sd_ratio'] == 0


def test_no_label_reaches_the_statistics_pass():
    m = _Toy()
    adabn.reestimate_bn(m, _batches(), torch.device('cpu'))
    assert all(k == ['feat', 'grid_coord', 'offset'] for k in m.keys)


def test_strided_matches_detection():
    sys.path.insert(0, REPO)
    from pcdet.utils import adabn_utils
    for n, f in ((3600, 1000), (7, 1000), (1000, 1000), (61, 10)):
        assert adabn.strided(n, f) == adabn_utils.strided(n, f)


def test_stats_set_is_the_train_split_without_augmentation(monkeypatch):
    t, cfg = _load_cfg('spunet-pandasetgt', monkeypatch)
    if not os.path.isdir(cfg.DATA.ROOT):
        pytest.skip('no PandaSet on this machine')
    ds = t.build_stats_dataset(cfg)
    assert not ds.training and ds.aug is None and ds.device == 1 and len(ds) == 3600
    assert set(ds.sequences) <= set(cfg.DATA.SPLITS.train) and not set(ds.sequences) & set(cfg.DATA.SPLITS.val)
    arm = t.load_cfg('cfgs/pcseg/spunet-p1-a2-intensity.yaml')
    with pytest.raises(ValueError):
        t.build_stats_dataset(arm)


def _with(cfg, **data):
    import copy
    c = copy.deepcopy(cfg)
    for k, v in data.items():
        c.DATA[k] = v
    return c


A2_TABLE = '/home/koyama/data/pcseg/factor_stats/a2_intensity_pandargt_to_pandar64_rings.npz'


def test_mapped_stats_are_opt_in_and_intensity_only(monkeypatch):
    """STATS_PERTURBED (experiments_md 20261229_01 §7): the same EVAL_PERTURB block reaches the statistics set, and only
    with the flag, only for an INTENSITY map, never for a training swap."""
    import pcseg.pandaset_seg as mod
    t, cfg = _load_cfg('spunet-pandasetgt', monkeypatch)
    seen = []
    monkeypatch.setattr(mod, 'PandasetSeg', lambda c, training, logger=None: seen.append((c, training)) or seen[-1])
    ops = {'INTENSITY': {'TABLE': A2_TABLE}}
    t.build_stats_dataset(cfg)
    t.build_stats_dataset(_with(cfg, EVAL_PERTURB=ops, STATS_PERTURBED=True))
    (plain, tr0), (mapped, tr1) = seen
    assert not tr0 and not tr1 and 'FACTOR_OPS' not in plain
    assert mapped.pop('FACTOR_OPS') == ops and mapped == plain and plain['SEQUENCES'] == cfg.DATA.SPLITS.train
    bad = [dict(EVAL_PERTURB=ops), dict(EVAL_PERTURB=ops, STATS_PERTURBED=False), dict(STATS_PERTURBED=True),
           dict(EVAL_PERTURB={'CONE': {'FOV_DEG': 60}}, STATS_PERTURBED=True),
           dict(EVAL_PERTURB=dict(ops, CONE={'FOV_DEG': 60}), STATS_PERTURBED=True),
           dict(EVAL_PERTURB=ops, FACTOR_SWAP=ops, STATS_PERTURBED=True)]
    for b in bad:
        with pytest.raises(ValueError):
            t.build_stats_dataset(_with(cfg, **b))
    assert len(seen) == 2


def test_mapped_stats_clouds_change_only_the_intensity(monkeypatch):
    t, cfg = _load_cfg('spunet-pandasetgt', monkeypatch)
    if not os.path.isdir(cfg.DATA.ROOT) or not os.path.isfile(A2_TABLE):
        pytest.skip('no PandaSet on this machine')
    raw = t.build_stats_dataset(cfg)
    ds = t.build_stats_dataset(_with(cfg, EVAL_PERTURB={'INTENSITY': {'TABLE': A2_TABLE}}, STATS_PERTURBED=True))
    assert len(ds) == len(raw) == 3600 and not ds.training and ds.aug is None
    assert list(ds.sequences) == list(raw.sequences)
    for i in range(0, 3600, 900):
        a, b = raw[i], ds[i]
        assert set(a) == set(b)
        fa, fb = np.asarray(a['feat']), np.asarray(b['feat'])
        assert fa.shape == fb.shape and np.array_equal(fa[:, :3], fb[:, :3]) and not np.array_equal(fa[:, 3], fb[:, 3])
        assert np.median(fb[:, 3]) < np.median(fa[:, 3])                  # Pandar64's response is the darker one
        for k in set(a) - {'feat'}:
            x, y = a[k], b[k]
            assert np.array_equal(np.asarray(x), np.asarray(y)) if not isinstance(x, str) else x == y


# --- complementarity ----------------------------------------------------------------------------------------------------

def test_box_counts_filter_and_bins():
    c = _tool('pcseg_det_complementarity')
    inside = np.array([[1, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0]])
    labels = np.array([9, 9, 11, -1])                                     # car, car, truck, ignored
    n, car, veh = c.box_shares(inside, labels, 9, [9, 11])
    assert n.tolist() == [3, 2, 0] and car.tolist() == [2, 0, 0] and veh.tolist() == [3, 1, 0]
    assert c.keep_after_filter(n, car).tolist() == [True, False, True]   # a box without points stays
    assert c.keep_after_filter(n, veh).tolist() == [True, True, True]
    assert [c.miss_bin(x, c.CLASSES['Car'][2]) for x in (0.0, 0.0999, 0.1, 0.5, 0.7, 1.0)] == \
        ['not_found', 'not_found', 'poorly_placed', 'loose', 'found', 'found']
    assert c.miss_bin(0.5, c.CLASSES['Pedestrian'][2]) == 'found'


def test_adabn_readings_pair_by_seed_and_judge_by_the_declared_rule():
    r = _tool('pcseg_adabn_readings')
    s = {('as_trained', 'o64', 'gt'): [.23, .24, .25], ('as_trained', 'a4', 'gt'): [.46, .45, .43],
         ('adabn', 'o64', 'gt'): [.40, .41, .42], ('adabn', 'a4', 'gt'): [.46, .40, .44]}
    g = r.gains(s, 'o64', 'a4', 'gt')
    assert np.allclose(g['map']['values'], [23, 21, 18]) and g['map']['readable']
    assert np.allclose(g['adabn']['values'], [17, 17, 17]) and g['adabn']['readable']
    assert np.allclose(g['map_after_adabn']['values'], [6, -1, 2]) and not g['map_after_adabn']['readable']
    s[('adabn', 'a4', 'gt')][1] = None                                    # a missing score is never filled in
    assert g['map']['complete'] and not r.gains(s, 'o64', 'a4', 'gt')['map_after_adabn']['complete']
