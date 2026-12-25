"""The S3 configs added for the approved plan (experiments_md episodes/20261116_01 §8.10) and the arm-smoke checker
(tools/analysis/pcseg_arm_smoke_check.py; bug_prevention_checklist rules 4 and 9).

- b0 / b1 / b1-reliance: the block reaches only its split, the config differs from the PandarGT oracle's only in that
  block, and the cache it names is the declared kind (source device, depth, both splits, all 4,800 frames).
- The six smoke configs: each equals its arm config except the smoke overrides of spunet-pandaset64-smoke.yaml, so the
  smoke runs the arm's block.
- The checker's comparisons flag a changed dump, a leak into the untouched split, a density arm that does not thin or
  grows a class, and a config with no block, both blocks or an unknown operator.
"""
import importlib.util
import json
import os
import sys

import pytest

from pcseg import pandaset_seg as ps_mod

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
CACHE = '/home/koyama/data/pcseg/render_cache/v1'
B_ARMS = {  # config: (block, cache kind)
    'spunet-p1-b0-identity': ('FACTOR_SWAP', 'gt_on_gtrays'),
    'spunet-p1-b1-lines': ('FACTOR_SWAP', 'gt_on_p64ring'),
    'spunet-p1-b1-lines-reliance': ('EVAL_PERTURB', 'gt_on_p64ring'),
    'spunet-p1-v1-viewpoint': ('FACTOR_SWAP', 'gt_on_gtrays_p64pos'),                  # §8.11
    'spunet-p1-v1-viewpoint-reliance': ('EVAL_PERTURB', 'gt_on_gtrays_p64pos'),
}
SMOKES = ['spunet-p1-a1-density', 'spunet-p1-a2-intensity', 'spunet-p1-a3-cone', 'spunet-p1-a4-intensity',
          'spunet-p1-b0-identity', 'spunet-p1-b1-lines', 'spunet-p1-v1-viewpoint', 'spunet-p1-b0d-identity-density']
SMOKE_OPT = {'BATCH_SIZE': 4, 'NUM_EPOCHS': 2, 'SAVE_EVERY': 1, 'MAX_CKPT': 2, 'LOG_EVERY': 5}


def _load_cfg(name):
    sys.path.insert(0, TOOLS)
    import train_seg
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return train_seg.load_cfg('cfgs/pcseg/%s.yaml' % name)
    finally:
        os.chdir(cwd)


class _Recorder:
    """As in test_pcseg_factor_ops.py: records the dataset config; 45 / 15 sequences pass EXPECT_SEQUENCES."""

    def __init__(self, cfg, training, logger=None):
        self.cfg, self.training = cfg, training
        self.sequences = list(cfg['SEQUENCES'])[:45 if training else 15]


def _routed(monkeypatch, cfg):
    sys.path.insert(0, TOOLS)
    import train_seg
    monkeypatch.setattr(ps_mod, 'PandasetSeg', _Recorder)
    sets = train_seg.build_datasets(cfg)
    return sets['train'].cfg, sets['val'].cfg


def _checker():
    spec = importlib.util.spec_from_file_location('pcseg_arm_smoke_check',
                                                  os.path.join(TOOLS, 'analysis', 'pcseg_arm_smoke_check.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strip(cfg):
    for x in (cfg,):
        x.pop('TAG', None)
        x.pop('_BASE_CONFIG_', None)
    return cfg


# --- b0 / b1 / b1-reliance ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', sorted(B_ARMS))
def test_b_block_reaches_only_its_split(monkeypatch, name):
    block, kind = B_ARMS[name]
    cfg = _load_cfg(name)
    tr, va = _routed(monkeypatch, cfg)
    on, off = (tr, va) if block == 'FACTOR_SWAP' else (va, tr)
    assert 'FACTOR_OPS' not in off
    assert dict(on['FACTOR_OPS']) == {'RENDER': {'CACHE': os.path.join(CACHE, kind)}}


@pytest.mark.parametrize('name', sorted(B_ARMS))
def test_b_config_differs_from_the_pandargt_oracle_only_in_its_block(name):
    block, kind = B_ARMS[name]
    a, b = _strip(_load_cfg(name)), _strip(_load_cfg('spunet-pandasetgt'))
    assert a.DATA.LIDAR_DEVICE == 1
    other = 'EVAL_PERTURB' if block == 'FACTOR_SWAP' else 'FACTOR_SWAP'
    assert other not in a.DATA
    da, db = dict(a.DATA), dict(b.DATA)
    da.pop(block)
    assert da == db
    ra, rb = dict(a), dict(b)
    ra.pop('DATA'), rb.pop('DATA')
    assert ra == rb


@pytest.mark.parametrize('name', sorted(B_ARMS))
def test_b_cache_is_the_declared_kind(name):
    block, kind = B_ARMS[name]
    path = _load_cfg(name).DATA[block].RENDER.CACHE
    if not os.path.isfile(os.path.join(path, 'manifest.json')):
        pytest.skip('render cache absent')
    m = json.load(open(os.path.join(path, 'manifest.json')))
    assert m['kind'] == kind and int(m['source_device']) == 1 and int(m['depth']) == 3
    assert sorted(m['splits']) == ['train', 'val'] and m['n_frames'] == 4800 and m['frames'] is None
    from pcseg.render_cache import RenderCache
    RenderCache({'CACHE': path}, 1)                                    # loads; the device is checked


# --- smoke configs ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('arm', SMOKES)
def test_smoke_equals_its_arm_but_the_smoke_overrides(arm):
    s, a = _strip(_load_cfg(arm + '-smoke')), _strip(_load_cfg(arm))
    assert s.DATA.SPLITS == {'train': ['035', '041'], 'val': ['097']}
    assert s.DATA.EXPECT_SEQUENCES == {'train': 2, 'val': 1}
    for k, v in SMOKE_OPT.items():
        assert s.OPTIMIZATION[k] == v
    assert s.EVAL.EVERY == 1
    for blk in ('FACTOR_SWAP', 'EVAL_PERTURB'):
        assert s.DATA.get(blk, None) == a.DATA.get(blk, None)
    ds, da = dict(s.DATA), dict(a.DATA)
    for k in ('SPLITS', 'EXPECT_SEQUENCES'):
        ds.pop(k, None), da.pop(k, None)
    assert ds == da
    os_, oa = dict(s.OPTIMIZATION), dict(a.OPTIMIZATION)
    for k in SMOKE_OPT:
        os_.pop(k, None), oa.pop(k, None)
    assert os_ == oa
    es, ea = dict(s.EVAL), dict(a.EVAL)
    es.pop('EVERY', None), ea.pop('EVERY', None)
    assert es == ea
    assert s.MODEL == a.MODEL


# --- b0d, the same-density control of b1 (episodes/20261225_01 §2.1, 20261226_02) ---------------------------------------------

B0D = 'spunet-p1-b0d-identity-density'
B0D_RATES = '/home/koyama/data/pcseg/factor_stats/b0d_density_rate_gtrays_to_p64ring.json'


def test_b0d_is_b0_plus_the_density_thinning_on_the_train_split_only(monkeypatch):
    cfg = _load_cfg(B0D)
    tr, va = _routed(monkeypatch, cfg)
    assert 'FACTOR_OPS' not in va
    assert dict(tr['FACTOR_OPS']) == {'RENDER': {'CACHE': os.path.join(CACHE, 'gt_on_gtrays')},
                                      'DENSITY': {'RATES': B0D_RATES}}
    a, b0 = _strip(_load_cfg(B0D)), _strip(_load_cfg('spunet-p1-b0-identity'))
    a.DATA.FACTOR_SWAP.pop('DENSITY')
    assert a == b0


def test_b0d_rates_are_the_declared_file():
    if not os.path.isfile(B0D_RATES):
        pytest.skip('rate file absent')
    from pcseg.factor_ops import sha256_file
    d = json.load(open(B0D_RATES))
    assert sha256_file(B0D_RATES).startswith('9a5543c2')                    # the file whose counts passed (job 43229)
    assert d['apply_to_cache'] == 'gt_on_gtrays' and d['reference_cache'] == 'gt_on_p64ring'
    assert int(d['apply_to_device']) == 1 and d['arm'] == 'b0d'


def _thinned(n=20000, seed=3):
    import numpy as np
    ck = _checker()
    rng = np.random.default_rng(seed)
    r, az = rng.uniform(1, 120, n), rng.uniform(-0.5, 0.5, n)
    xyz = np.stack([r * np.cos(az), r * np.sin(az), rng.uniform(-2, 2, n)], 1).astype(np.float32)
    seg, inten = rng.integers(0, 5, n), rng.random(n).astype(np.float32)
    shift = np.array([0.3, -0.2, 1.6], dtype=np.float32)
    rates = {'kind': 'pcseg_density_rate', 'apply_to_device': 1, 'max_dist': 300.0, 'num_bins': 200,
             'rate': list(np.linspace(0.1, 0.9, 200))}
    return ck, xyz, seg, inten, shift, rates


def test_thinned_render_check_accepts_the_operator_and_flags_shifted_labels_and_a_wrong_rate(tmp_path):
    import numpy as np
    from pcseg.factor_ops import FactorOps
    ck, xyz, seg, inten, shift, rates = _thinned()
    path = tmp_path / 'r.json'
    path.write_text(json.dumps(rates))
    coord = xyz + shift
    idx, kept = FactorOps({'DENSITY': {'RATES': str(path)}}, 1, shift)(coord, inten, '035/00')
    good = (coord[idx], kept[:, None], seg[idx], '035/00')
    assert ck.check_thinned_render(good, xyz, seg, inten, shift, rates, '035/00') == []
    labels = (coord[idx], kept[:, None], np.roll(seg[idx], 1), '035/00')
    assert ck.check_thinned_render(labels, xyz, seg, inten, shift, rates, '035/00')
    other = dict(rates, rate=list(np.linspace(0.2, 0.9, 200)))
    assert ck.check_thinned_render(good, xyz, seg, inten, shift, other, '035/00')
    whole = (coord, inten[:, None], seg, '035/00')
    assert ck.check_thinned_render(whole, xyz, seg, inten, shift, rates, '035/00')          # nothing thinned
    assert ck.check_thinned_render(good, xyz, seg, inten, shift, rates, '035/01')           # another frame's draw


def test_identity_check_passes_on_b0ds_smoke_and_flags_a_block_that_moves_points(tmp_path, monkeypatch):
    """Rates of one leave the render alone, point for point (bug_prevention_checklist rule 8), on real frames."""
    if not os.path.isfile(os.path.join(CACHE, 'gt_on_gtrays', 'manifest.json')) or not os.path.isfile(B0D_RATES):
        pytest.skip('render cache or rate file absent')
    ck = _checker()
    cfg = _load_cfg(B0D + '-smoke')
    assert ck.arm_block(cfg) == ('train', ['DENSITY', 'RENDER'])
    n, errs = ck.check_identity(cfg, 'train', 3, str(tmp_path))
    assert (n, errs) == (3, [])
    from pcseg import factor_ops
    keep = factor_ops.density_keep
    monkeypatch.setattr(factor_ops, 'density_keep', lambda r, m, rate, u: keep(r, m, rate, u) & (u > 0.001))
    assert len(ck.check_identity(cfg, 'train', 3, str(tmp_path))[1]) == 3


# --- the checker --------------------------------------------------------------------------------------------------------

def _row(frame, points, cnt, inv=None):
    r = {'frame': frame, 'points': points, 'voxels': points, 'ignored_points': 0, 'ignored_voxels': 0,
         'point_counts': dict(cnt), 'voxel_counts': dict(cnt)}
    if inv is not None:
        r['inverse_agreement'] = inv
    return r


def test_dump_diff_finds_a_changed_count_a_leak_and_a_missing_split():
    ck = _checker()
    a = {'train': [_row('035/00', 10, {'road': 10})], 'val': [_row('097/00', 5, {'car': 5}, 1.0)]}
    assert ck.dump_diff(a, json.loads(json.dumps(a))) == []
    b = json.loads(json.dumps(a))
    b['val'][0]['point_counts']['car'] = 4
    assert ck.dump_diff(a, b) and 'val' in ck.dump_diff(a, b)[0]
    b = json.loads(json.dumps(a))
    b['val'][0]['inverse_agreement'] = 0.999
    assert ck.dump_diff(a, b)
    assert ck.dump_diff(a, {'train': a['train']})


def test_train_rows_compare_pre_augmentation_fields_only_eval_rows_everything():
    """The 2026-11-22 smokes 35531-35541: every check A failed on the train rows' voxel counts, which follow the random
    training augmentation, while points and class counts matched. Fails on 4e88229, which compared every field."""
    ck = _checker()
    a = {'train': [_row('035/00', 10, {'road': 10})], 'val': [_row('097/00', 5, {'car': 5}, 1.0)]}
    b = json.loads(json.dumps(a))
    b['train'][0]['voxels'] = 9
    b['train'][0]['ignored_voxels'] = 1
    b['train'][0]['voxel_counts'] = {'road': 8}
    assert ck.dump_diff(a, b) == []                                          # augmentation-dependent: not compared
    b['train'][0]['point_counts'] = {'road': 9, 'car': 1}
    assert ck.dump_diff(a, b)                                                # a label change is still caught
    c = json.loads(json.dumps(a))
    c['val'][0]['voxels'] = 4
    assert ck.dump_diff(a, c)                                                # eval rows: every field
    assert ck.split_fields('train') == ck.DETERMINISTIC and ck.split_fields('val') is None
    assert ck.dump_diff(a['train'], b['train'], ck.split_fields('train'))   # row lists, restricted


def test_check_subset_flags_no_thinning_and_a_grown_class():
    ck = _checker()
    base = _row('035/00', 10, {'road': 6, 'car': 4})
    assert ck.check_subset(_row('035/00', 5, {'road': 3, 'car': 2}), base) == []
    assert ck.check_subset(_row('035/00', 10, {'road': 6, 'car': 4}), base)           # nothing thinned
    assert ck.check_subset(_row('035/00', 6, {'road': 1, 'car': 5}), base)            # car grew
    assert ck.check_subset(_row('035/00', 3, {'road': 1, 'bus': 2}), base)            # a class the base lacks


def test_check_equal_counts():
    ck = _checker()
    r = _row('035/00', 4, {'road': 3, 'car': 1})
    assert ck.check_equal_counts(r, 4, {'road': 3, 'car': 1}, 'x') == []
    assert ck.check_equal_counts(r, 5, {'road': 3, 'car': 1}, 'x')
    assert ck.check_equal_counts(r, 4, {'road': 4}, 'x')


def test_arm_block_and_strip_blocks():
    ck = _checker()
    cfg = _load_cfg('spunet-p1-a1-density')
    assert ck.arm_block(cfg) == ('train', ['DENSITY'])
    assert ck.arm_block(_load_cfg('spunet-p1-b1-lines-reliance')) == ('val', ['RENDER'])
    base = ck.strip_blocks(cfg)
    assert 'FACTOR_SWAP' not in base.DATA and 'FACTOR_SWAP' in cfg.DATA            # a copy, the input untouched
    with pytest.raises(ValueError):
        ck.arm_block(base)
    both = ck.strip_blocks(cfg)
    both.DATA.FACTOR_SWAP = {'CONE': {'FOV_DEG': 60.0}}
    both.DATA.EVAL_PERTURB = {'CONE': {'FOV_DEG': 60.0}}
    with pytest.raises(ValueError):
        ck.arm_block(both)
    odd = ck.strip_blocks(cfg)
    odd.DATA.FACTOR_SWAP = {'JITTER': {}}
    with pytest.raises(ValueError):
        ck.arm_block(odd)
