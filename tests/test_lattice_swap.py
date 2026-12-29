"""Item 73's PandarGT point arms (pcdet/datasets/lattice_swap.py, wired in loader_factor_swap; experiments_md 20261003_05 §5
item 73, design fixed 2026-11-29 01:52 JST): RANGE_KEEP (density), LATTICE_THIN (P, nuScenes' lattice by geometry about
the sensor origin) and LATTICE_COUNT (L, P's count at random). Each must keep whole rows (no column touched), be fixed
per frame, have an identity form that keeps every point, and refuse to mix with another arm or to run on Lyft. CPU only;
run from the repo root."""
import sys
from pathlib import Path

import numpy as np
import pytest
from easydict import EasyDict

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'tools'))
from pcdet.datasets import lattice_swap as ls  # noqa: E402
from pcdet.datasets import loader_factor_swap as lfs  # noqa: E402
from pcdet.datasets.waymo import waymo_factor_swap as wfs  # noqa: E402

ORIGIN = [1.22, 0.0, 1.873]
LAT = dict(ORIGIN=ORIGIN, EL0=-30.67, EL_STEP=1.33, N_LINES=32, AZ_RES=0.332, TOL=0.15)
EDGES = [0, 10, 20, 30, 40, 50, 60, 70, 1000]


def raster(r=20.0, el_step=0.05, az_step=0.05, el=(-13.6, 7.4), az=(-30.0, 30.0), cols=4, origin=ORIGIN):
    """A dense synthetic raster of returns at horizontal range r about `origin`, plus a column of ids."""
    e, a = np.meshgrid(np.arange(el[0], el[1], el_step), np.arange(az[0], az[1], az_step), indexing='ij')
    e, a = np.radians(e.ravel()), np.radians(a.ravel())
    pts = np.zeros((e.size, cols), dtype=np.float32)
    pts[:, 0] = origin[0] + r * np.cos(a)
    pts[:, 1] = origin[1] + r * np.sin(a)
    pts[:, 2] = origin[2] + r * np.tan(e)
    pts[:, 3] = np.arange(e.size)
    return pts


def test_lattice_thin_keeps_one_point_per_cell_nearest_its_line():
    pts = raster()
    m = ls.lattice_keep_mask(pts, LAT)
    k, azb, dev = ls.lattice_geometry(pts, LAT)
    kept_cells = set(zip(k[m], azb[m]))
    assert len(kept_cells) == m.sum()                                       # one point per cell
    assert np.all(dev[m] <= LAT['TOL'] + 1e-9) and np.all(k[m] >= 0)
    lines = {int(x) for x in k[m]}
    want = {j for j in range(32) if -13.6 <= -30.67 + 1.33 * j < 7.4}       # HDL-32E lines inside the raster's FOV
    assert lines == want and len(want) == 16
    for cell in list(kept_cells)[:50]:                                      # the kept point is the nearest in its cell
        c = (k == cell[0]) & (azb == cell[1]) & (dev <= LAT['TOL'])
        assert dev[m & c].min() == dev[c].min()
    full = (60.0 / 0.332)
    assert 0.95 * 16 * full <= m.sum() <= 16 * (full + 2)                    # every cell of the 16 lines is filled


def test_lattice_uses_the_given_origin():
    pts = raster(r=8.0)
    good = ls.lattice_keep_mask(pts, LAT)
    k, _, dev = ls.lattice_geometry(pts[good], LAT)
    assert dev.max() <= 0.15
    wrong = dict(LAT, ORIGIN=[0.0, 0.0, 1.873])                             # Pandar64's x: elevations shift with range
    k2, _, dev2 = ls.lattice_geometry(pts, wrong)
    k1, _, dev1 = ls.lattice_geometry(pts, LAT)
    assert not np.array_equal(dev1, dev2)


def test_lattice_identity_and_count_forms_keep_everything():
    pts = raster(r=30.0)
    assert ls.lattice_keep_mask(pts, dict(LAT, KEEP_ALL=True)).all()
    assert ls.lattice_count_mask(pts, dict(LAT, EDGES=EDGES, FULL=True), 'seq/01').all()
    assert ls.range_keep_mask(pts, dict(EDGES=EDGES, RATE=[1.0] * 8), 'seq/01').all()
    assert not ls.range_keep_mask(pts, dict(EDGES=EDGES, RATE=[0.0] * 8), 'seq/01').any()


def test_lattice_count_matches_p_per_bin_at_random_and_is_frame_seeded():
    pts = np.concatenate([raster(r=r) for r in (5.0, 15.0, 35.0)])
    sub = dict(LAT, EDGES=EDGES)
    p = ls.lattice_keep_mask(pts, LAT)
    lm = ls.lattice_count_mask(pts, sub, '014/03')
    b = ls._bins(pts, EDGES)
    for bb in np.unique(b):
        assert lm[b == bb].sum() == p[b == bb].sum()
    assert not np.array_equal(lm, p)                                        # random, not the lattice
    assert np.array_equal(lm, ls.lattice_count_mask(pts, sub, '014/03'))    # the same frame, the same draw
    assert not np.array_equal(lm, ls.lattice_count_mask(pts, sub, '014/04'))


def test_range_keep_rates_and_seed():
    pts = np.concatenate([raster(r=r, el_step=0.2) for r in (5.0, 25.0)])
    sub = dict(EDGES=EDGES, RATE=[0.2, 1, 0.5, 1, 1, 1, 1, 1])
    m = ls.range_keep_mask(pts, sub, 'a/00')
    b = ls._bins(pts, EDGES)
    assert abs(m[b == 0].mean() - 0.2) < 0.03 and abs(m[b == 2].mean() - 0.5) < 0.03
    assert np.array_equal(m, ls.range_keep_mask(pts, sub, 'a/00'))


def test_rows_are_kept_whole_through_the_loader_path():
    pts = raster(r=20.0, cols=5)
    pts[:, 4] = np.random.RandomState(0).rand(len(pts))
    boxes = np.array([[21.2, 0.0, 1.0, 4.0, 2.0, 1.5, 0.0, 1.0]], dtype=np.float32)
    names = np.array(['Car'])
    for arm, sub in (('RANGE_KEEP', dict(EDGES=EDGES, RATE=[0.5] * 8)), ('LATTICE_THIN', LAT),
                     ('LATTICE_COUNT', dict(LAT, EDGES=EDGES))):
        cfg = EasyDict({arm: sub})
        d = lfs.apply({'points': pts.copy(), 'gt_boxes': boxes.copy(), 'gt_names': names.copy()}, cfg, ['Car'], {},
                      'seq/05', 'pandaset')
        ids = d['points'][:, 3].astype(int)
        assert np.array_equal(d['points'], pts[ids])                       # whole rows, original order
        assert np.all(np.diff(ids) > 0)
        assert np.array_equal(d['gt_boxes'], boxes) and np.array_equal(d['gt_names'], names)   # labels untouched
        assert np.array_equal(lfs.apply({'points': pts.copy()}, cfg, ['Car'], {}, 'seq/05', 'pandaset')['points'],
                              d['points'])                                  # with or without boxes


def test_refused_where_it_does_not_belong():
    with pytest.raises(AssertionError):
        lfs.arm_of(EasyDict(LATTICE_THIN=LAT), 'lyft')
    with pytest.raises(AssertionError):
        lfs.arm_of(EasyDict(LATTICE_THIN=LAT, PITCH_DEG=1.0, PIVOT=[0, 0, 1]), 'pandaset')
    with pytest.raises(AssertionError):
        lfs.arm_of(EasyDict(RANGE_KEEP=dict(EDGES=[0, 10], RATE=[0.5, 0.5])), 'pandaset')   # len(EDGES) = len(RATE) + 1
    with pytest.raises(AssertionError):
        lfs.arm_of(EasyDict(LATTICE_THIN=dict(LAT, TOL=1.0)), 'pandaset')                  # TOL <= EL_STEP / 2
    with pytest.raises(AssertionError):
        wfs.arm_of(EasyDict(LATTICE_THIN=LAT))                                            # not a Waymo arm
    assert lfs.arm_of(EasyDict(LATTICE_COUNT=dict(LAT, EDGES=EDGES)), 'pandaset') == 'LATTICE_COUNT'


def _flat(d, pre=''):
    import json
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, pre + k + '.'))
        elif not k.endswith('_BASE_CONFIG_'):
            out[pre + k] = json.dumps(v, sort_keys=True, default=str)
    return out


def _diff(a, b):
    fa, fb = _flat(a), _flat(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


def test_item73_oracle_config_trains_as_r1():
    """The swap rows' base (flash2flash: R1's training block, flash val in the cone) must train exactly as R1 29328 /
    29603 (flash2spin-115ep), or the reused oracle is not their oracle."""
    import os
    from pcdet.config import cfg_from_yaml_file
    os.chdir(REPO / 'tools')
    o = cfg_from_yaml_file('cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml', EasyDict())
    r1 = cfg_from_yaml_file('cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml', EasyDict())
    for blk in ('DATA_CONFIG', 'MODEL', 'OPTIMIZATION'):
        assert _diff(o[blk], r1[blk]) == [], blk
    assert o.DATA_CONFIG.LIDAR_DEVICE == 1 and o.DATA_CONFIG_TAR.LIDAR_DEVICE == 1 and o.DATA_CONFIG_TAR.EVAL_FOV_FILTER


def test_item73_generated_configs_differ_by_the_swap_only():
    import os
    from pcdet.config import cfg_from_yaml_file
    d = REPO / 'tools/cfgs/da-ieee-access-analysis/item73'
    rows = sorted(d.glob('centerpoint-item73-*.yaml')) if d.exists() else []
    rows = [p for p in rows if 'evalbg' not in p.name]
    if not rows:
        pytest.skip('item 73 configs are generated from stats.json by item73_flash_stats.py configs')
    os.chdir(REPO / 'tools')
    for p in rows:
        c = cfg_from_yaml_file(str(p.relative_to(REPO / 'tools')), EasyDict())
        base = 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash%s.yaml' % ('-xyzi' if 'imap' in p.name else '')
        b = cfg_from_yaml_file(base, EasyDict())
        dd = _diff(c, b)
        assert dd and all(k.startswith('DATA_CONFIG.TRAIN_FACTOR_SWAP.') for k in dd), p.name
        assert lfs.arm_of(c.DATA_CONFIG.TRAIN_FACTOR_SWAP, 'pandaset')


def test_item73_prelaunch_script_counts_failures_and_binds_the_repo():
    """Found before its first run: a `{ ...; } | tee` group runs in a subshell, so the script's failure count was lost."""
    src = (REPO / 'tools/scripts/_item73_prelaunch_20261129.sh').read_text()
    assert '} 2>&1 | tee' not in src and 'exec > >(tee' in src
    run = [l for l in src.splitlines() if l.startswith('run() {')]
    assert len(run) == 1 and '--bind /home/koyama/code/ST3D:/root/ST3D' in run[0]


def test_item73_lattice_fill_on_a_dense_raster():
    """item73_flash_stats.lattice_fill: on a raster denser than the lattice every covered cell is filled (a line beyond
    the raster's FOV edge is not covered: it has returns on one side only); with returns on both sides of every line
    but none within TOL (rows at line +- 0.3 deg) the cells are covered but not filled."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('item73_flash_stats', REPO / 'tools/analysis/item73_flash_stats.py')
    cwd = Path.cwd()
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    finally:
        import os
        os.chdir(cwd)
    sub = dict(LAT)
    cov, fil, keep = m.lattice_fill(raster(r=20.0), sub)
    assert cov > 0 and fil == cov and keep.sum() == fil
    lines = -30.67 + 1.33 * np.arange(32)
    rows = [L + o for L in lines[13:28] for o in (-0.3, 0.3)]
    sparse = np.concatenate([raster(r=20.0, el_step=1.0, el=(e, e + 0.01)) for e in rows])
    cov2, fil2, _ = m.lattice_fill(sparse, sub)
    assert cov2 > 0 and fil2 == 0
