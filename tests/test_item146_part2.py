"""Item 146 part 2 (experiments_md T05 §5 item 146), W->L_40: the lattice row, its equal-density control, the Lyft-40
lattice measurement and the scoring rows. The configs must be W->N's two rows on O2's recipe with only the target's
lattice (and the control's count reference) changed."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
os.chdir(TOOLS)
import make_factorswap_pl_configs as fs  # noqa: E402
import make_item146_configs as m146  # noqa: E402
import item146_lyft40_lattice as LL  # noqa: E402


@pytest.fixture(scope='module')
def twin():
    return m146.build()[1]


@pytest.fixture(scope='module')
def lat():
    return m146.build_part2(m146.LAT)[1]


@pytest.fixture(scope='module')
def eq():
    return m146.build_part2(m146.EQ)[1]


def test_lattice_measurement_file():
    d = json.load(open(m146.LATTICE_JSON))
    assert d['cache_sha256'] == LL.CACHE_SHA256 and d['frames_table'] == 15498 and d['frames_azimuth'] == 200
    assert all(d['gate_v2_40'][g] for g in ('G1', 'G2', 'G3'))
    elev, az = m146.lyft40_lattice()
    assert elev == [round(x, 3) for x in d['elevations_deg']] and az == round(d['azimuth_step_deg_median'], 3) == 0.202


def test_w2n_lattice_is_o2_plus_ring_pattern(twin):
    w = fs.plain(fs.load(m146.W2N_LAT).DATA_CONFIG)
    w.pop('RING_PATTERN')
    assert w == twin['DATA_CONFIG']                      # O2 = centerpoint-sourceonly-waymo, W->N's base


def test_lattice_row(twin, lat):
    assert {k: v for k, v in lat.items() if k != 'DATA_CONFIG'} == {k: v for k, v in twin.items() if k != 'DATA_CONFIG'}
    dc = dict(lat['DATA_CONFIG'])
    rp = dc.pop('RING_PATTERN')
    assert dc == twin['DATA_CONFIG']
    w = fs.plain(fs.load(m146.W2N_LAT).DATA_CONFIG)['RING_PATTERN']
    elev, az = m146.lyft40_lattice()
    assert list(rp) == ['TOP_CALIB', 'ELEVATIONS_DEG', 'AZ_RES_DEG', 'TOP_ONLY', 'RECOUNT_GT_POINTS']
    assert rp['ELEVATIONS_DEG'] == elev and len(elev) == 40 and rp['AZ_RES_DEG'] == az
    for k in ('TOP_CALIB', 'TOP_ONLY', 'RECOUNT_GT_POINTS'):
        assert rp[k] == w[k]
    assert rp['TOP_ONLY'] is True and rp['RECOUNT_GT_POINTS'] is True
    assert lat['DATA_CONFIG_TAR']['SHIFT_COOR'] == [0.0, 0.0, 1.68]


def test_eq_row(twin, eq):
    assert {k: v for k, v in eq.items() if k != 'DATA_CONFIG'} == {k: v for k, v in twin.items() if k != 'DATA_CONFIG'}
    w = fs.plain(fs.load(m146.W2N_EQ).DATA_CONFIG)
    dc = dict(eq['DATA_CONFIG'])
    assert dc.pop('HIST_DIST_REFERENCE_CFG') == m146.path_of(m146.LAT)
    assert w.pop('HIST_DIST_REFERENCE_CFG') == m146.W2N_LAT
    assert dc == w
    assert dc['LIDAR_INDICES'] == [0] and dc['HIST_DIST_IN_GRID'] is True and 'RING_PATTERN' not in dc
    names = [p['NAME'] for p in dc['DATA_PROCESSOR']]
    assert names == ['mask_points_and_boxes_outside_range', 'shuffle_points', 'sample_points_hist_based',
                     'drop_empty_gt_boxes', 'transform_points_to_voxels']


def test_written_files_are_current():
    for p, text in m146.outputs():
        assert open(p).read() == text, p


def test_configs_load_and_name_exactly_one_lattice_form():
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    c = cfg_from_yaml_file(m146.path_of(m146.LAT), EasyDict())
    rp = c.DATA_CONFIG.RING_PATTERN
    assert (rp.get('SPACING_DEG', None) is None) != (rp.get('ELEVATIONS_DEG', None) is None)
    from pcdet.datasets.waymo.waymo_rings import check_elevation_table
    check_elevation_table(rp.ELEVATIONS_DEG)
    e = cfg_from_yaml_file(m146.path_of(m146.EQ), EasyDict())
    assert e.DATA_CONFIG.HIST_DIST_REFERENCE_CFG == m146.path_of(m146.LAT)


def test_rows2():
    r = m146.rows2([101, 102], [201, 202])
    assert [x[0] for x in r[:3]] == [c[0] for c in m146.CHECKS]
    assert len(r) == 11 and len({x[0] for x in r}) == 11
    assert [(x[2], x[4]) for x in r[3:]] == [(101, 'none'), (101, 'target'), (102, 'none'), (102, 'target'),
                                            (201, 'none'), (201, 'target'), (202, 'none'), (202, 'target')]
    assert all(x[1] == m146.path_of() and x[3] == 7 for x in r[3:])
    assert r[3][0] == 'i146p2_w2lyft40-lattice_none_s666_101' and r[10][0] == 'i146p2_w2lyft40-eqdensity_target_s667_202'


def test_ring_step_on_a_synthetic_scan():
    rng = np.random.default_rng(0)
    xyz, counts = [], []
    for el in np.radians([2.0, 0.0, -2.0]):
        az = np.radians(np.arange(-180.0, 180.0, 0.2))
        az = az[rng.random(len(az)) < 0.8]                   # 20 % of firings return nothing
        xyz.append(np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.full(len(az), np.sin(el))], 1) * 20)
        counts.append(len(az))
    assert LL.ring_step_deg(np.concatenate(xyz), counts) == pytest.approx(0.2, abs=1e-6)


def test_line_table_refuses_unordered_rings():
    L = np.tile(np.linspace(7, -15, 40), (5, 1))
    med = LL.line_table(L)[0]
    assert np.allclose(med, np.linspace(7, -15, 40))
    with pytest.raises(AssertionError):
        LL.line_table(L[:, ::-1])


def test_identity_table_construction():
    import item146_part2_checks as C
    t = C.uniform_table(0.37)
    assert np.allclose(np.diff(t), 1.33) and min(t) < -17.8 and max(t) > 2.5
    assert t[20] == pytest.approx(0.37 * 1.33)


def test_reader_words_are_item145s():
    import item146_read_part2 as RP
    import item145_read as I145
    for d in ([1.0, 2.5], [2.5, 3.0], [5.0, 6.0], [1.0, 6.0], [-3.0, -2.5], [-1.0, 3.5], [3.0, -0.5], [4.5, 4.0]):
        assert RP.word118(d) == I145.word118(d), d
    assert RP.word118([2.5, 3.0]) == 'above, provisional' and RP.word118([1.0, 8.0]) == 'above, sign only'
    assert RP.said([None, 3.0]).startswith('not read')


def test_reader_r3_arithmetic():
    import item146_read_part2 as RP
    jobs = {(m146.LAT, 666): 11, (m146.LAT, 667): 12, (m146.EQ, 666): 21, (m146.EQ, 667): 22}
    val = {(m146.LAT, 'none'): [50.0, 52.0], (m146.LAT, 'target'): [60.0, 61.0],
           (m146.EQ, 'none'): [45.0, 46.0], (m146.EQ, 'target'): [57.0, 57.5]}
    rows = {}
    for (k, st), vs in val.items():
        for s, x in zip((666, 667), vs):
            rows['i146p2_%s_%s_s%d_%d' % (k, st, s, jobs[(k, s)])] = dict(bev07=x, d307=x - 20, wandb='w')
    p1 = dict(as_trained=[40.0, 42.0], adabn=[55.0, 56.0])
    r = RP.r3(rows, jobs, p1)
    assert r['method_minus_source_only_adabn']['d'] == [5.0, 5.0]
    assert r['method_minus_source_only_adabn']['word'] == 'above'
    assert r['lattice_minus_control_adabn']['d'] == [3.0, 3.5] and r['lattice_minus_control_adabn']['word'] == 'above, provisional'
    assert r['lattice_minus_control_as_trained']['d'] == [5.0, 6.0]
    assert r['gap_share_adabn'][0] == pytest.approx((60.0 - 55.0) / (76.6002 - 55.0))
    assert r['gap_share_as_trained'][1] == pytest.approx((52.0 - 42.0) / (76.6579 - 42.0))


def test_row_recovery_accepts_missing_top_beams_and_refuses_a_bad_map():
    """41844 failed on frames whose highest beams return nothing (51 / 54 rows, correctly mapped): the old exact-64 rule
    refused them. rows_ok accepts a strict map within half the beam spacing and still refuses a wrong one."""
    sys.path.insert(0, str(TOOLS.parent / 'tests'))
    from test_waymo_ring_pattern import INC, _extrinsic, _scan
    from pcdet.datasets.waymo.waymo_rings import top_beam_ids
    import item146_part2_checks as C
    E = _extrinsic()
    xyz, true = _scan(E, valid_frac=0.8, empty_rows=tuple(range(10)), seed=41)
    beam, _, el, inc_desc, diag = top_beam_ids(xyz, E, INC)
    assert diag['rows'] == 54 and diag['strict'] and np.array_equal(beam, true)
    assert diag['rows'] != 64                                   # the pre-fix rule (exactly 64) refused this frame
    assert C.rows_ok(beam, el, inc_desc, diag)
    full, ftrue = _scan(E, valid_frac=0.8, seed=42)
    b2, _, el2, inc2, d2 = top_beam_ids(full, E, INC)
    assert d2['rows'] == 64 and C.rows_ok(b2, el2, inc2, d2)
    shifted = beam.copy(); shifted[beam == 30] = 31                # a row given its neighbour's beam
    assert not C.rows_ok(shifted, el, inc_desc, dict(diag, rows=53))
    assert not C.rows_ok(beam, el, inc_desc, dict(diag, strict=False))
