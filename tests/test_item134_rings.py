"""tools/analysis/item134_rings.py (experiments_md 20261003_05 §5 item 134): the fixed reading words, the gate's effect on them,
and the PandaSet-64 band scorer against pandaset_eval_protocols.score under rule A. CPU only, no dataset files.

The band tests fail on the bugs that would move a box between bands or change the pooled score: a band taken as (lo, hi]
instead of [lo, hi), the range taken in 3D instead of x-y, rule A's 75-m or zero-point removal skipped or applied after the
band, or an out-of-band GT removed instead of ignored.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item134_rings as m  # noqa: E402

INF = float('inf')


# ---------------------------------------------------------------- words


@pytest.mark.parametrize('mm, ma, word', [
    (1.99, 1.0, 'no cost'),
    (-5.0, -5.0, 'no cost'),
    (10.0, 5.0, 'mostly statistics'),        # exactly half
    (10.0, -1.0, 'mostly statistics'),
    (10.0, 6.6, 'partly'),                   # under 2/3
    (10.0, 20 / 3, 'mostly weights'),        # exactly 2/3
    (10.0, 9.0, 'mostly weights'),
    (2.5, 1.9, 'partly'),                    # above 2/3 of m but mA under 2
    (None, 3.0, None),
])
def test_seed_word(mm, ma, word):
    assert m.seed_word(mm, ma) == word


def far_is_weights():
    """m and mA per seed over the five bands: near mostly removed, 20-40 m mostly kept."""
    mm = {666: [20.0, 10.0, 12.0, 10.0, 5.0], 667: [18.0, 9.0, 11.0, 9.0, 4.0]}
    ma = {666: [8.0, 6.0, 10.0, 9.0, 4.0], 667: [9.0, 5.0, 9.0, 7.0, 3.0]}
    return mm, ma, [501, 2309, 2051, 1794, 1219]


def test_reading_a_far_is_weights():
    mm, ma, n = far_is_weights()
    assert m.reading_a(mm, ma, n) == 'far is weights'


def test_reading_a_needs_both_seeds_far():
    mm, ma, n = far_is_weights()
    ma[667][3] = 5.0                      # 30-40 m at seed 667: 5 / 9 -> partly
    assert m.reading_a(mm, ma, n) == 'not by range'


def test_reading_a_near_mostly_weights_is_not_far():
    mm, ma, n = far_is_weights()
    ma[666][0] = 18.0                     # 0-10 m keeps 90 % at seed 666
    assert m.reading_a(mm, ma, n) == 'not by range'


def test_reading_a_thresholds_at_the_category_bounds():
    mm, ma, n = far_is_weights()
    mm[667][0], ma[667][0] = 9.0, 5.9     # 0-10 m: 0.656 of m -> "partly", share 0.344
    mm[667][2], ma[667][2] = 11.0, 7.4    # 20-30 m: 0.673 of m -> "mostly weights", share 0.327
    assert m.reading_a(mm, ma, n) == 'far is weights'
    mm[667][3], ma[667][3] = 9.0, 6.0     # 30-40 m: exactly 2/3 of m -> "mostly weights", share 0.333 (< 0.344)
    assert m.reading_a(mm, ma, n) == 'far is weights'
    mm[667][2], ma[667][2] = 11.0, 7.3    # 20-30 m: 0.664 of m -> "partly"
    assert m.reading_a(mm, ma, n) == 'not by range'


def test_reading_a_share_must_exceed_far_share():
    mm, ma, n = far_is_weights()
    # 0-10 m "partly" at both seeds but its share below 20-30 m's at seed 666 cannot happen when 20-30 m is "mostly weights"
    # (share <= 1/3) and 0-10 m is "partly" with mA >= 2 (share > 1/3) -- except when 0-10 m is "partly" through mA < 2.
    mm[666][0], ma[666][0] = 2.4, 1.9     # share 0.208, "partly" because mA < 2
    mm[666][2], ma[666][2] = 12.0, 9.0    # share 0.25, mostly weights
    assert m.seed_word(2.4, 1.9) == 'partly'
    assert m.reading_a(mm, ma, n) == 'not by range'


def test_reading_a_not_testable():
    mm, ma, n = far_is_weights()
    assert m.reading_a(mm, ma, [501, 2309, 99, 1794, 1219]) == 'not testable'      # 20-30 m under 100 GT
    assert m.reading_a(mm, ma, [501, 50, 2051, 1794, 1219]) == 'far is weights'    # 10-20 m is not needed
    mm2 = {k: list(v) for k, v in mm.items()}
    mm2[667][0] = 1.5                                                                # 0-10 m "no cost" at a seed
    assert m.reading_a(mm2, ma, n) == 'not testable'
    ma2 = {k: list(v) for k, v in ma.items()}
    ma2[666] = [None] * 5                                                            # a needed row failed the gate
    assert m.reading_a(mm, ma2, n) == 'not testable'


def test_reading_a_far_no_cost_is_not_by_range():
    mm, ma, n = far_is_weights()
    mm[666][3], ma[666][3] = 1.0, 1.0     # no lattice cost at 30-40 m: not "mostly weights", a result, not untestable
    assert m.reading_a(mm, ma, n) == 'not by range'


def test_group_a():
    assert m.group_a({'kitti': 'far is weights', 'waymo': 'far is weights', 'pandaset': 'not by range'})[0] == 2
    assert '20-40 m' in m.group_a({'kitti': 'far is weights', 'waymo': 'far is weights', 'pandaset': 'x'})[1]
    assert 'pooled' in m.group_a({'kitti': 'far is weights', 'waymo': 'not testable', 'pandaset': 'not by range'})[1]


@pytest.mark.parametrize('d666, d667, word', [
    ([5, 1, 1, 1, 0], [4, 0, -1, 1.9, 0], 'near'),
    ([5, 1, 3, 3, 0], [4, 0, 2, 2, 0], 'both'),
    ([1, 1, 3, 3, 0], [4, 0, 2, 2, 0], 'far'),          # near needs both seeds
    ([5, 1, 3, 1, 0], [4, 0, 2, 1, 0], 'neither'),      # one far band only
    ([5, 1, 3, 1, 0], [4, 0, 1, 2, 0], 'near'),         # neither far band at both seeds
    ([-5, 1, -3, -3, 0], [-4, 0, -2, -2, 0], 'neither'),
    ([1, 1, 1, 1, 0], [1, 0, 1, 1, 0], 'neither'),
])
def test_reading_b(d666, d667, word):
    assert m.reading_b({666: d666, 667: d667}, [501, 2309, 2051, 1794, 1219]) == word


def test_reading_b_not_testable():
    d = {666: [5, 1, 1, 1, 0], 667: [4, 0, 1, 1, 0]}
    assert m.reading_b(d, [99, 2309, 2051, 1794, 1219]) == 'not testable'
    assert m.reading_b({666: [None] * 5, 667: d[667]}, [501] * 5) == 'not testable'
    assert m.reading_b(d, [501, 2309, 2051, 1794, 50]) == 'near'      # 40+ m is not needed


def test_bands_are_the_earlier_items_bands():
    import item110_iassd_rings as m110
    assert m.BANDS['kitti'] == m110.BANDS['kitti']
    assert m.BANDS['waymo'] == m110.BANDS['waymo'] == m.BANDS['pandaset']


# ---------------------------------------------------------------- PandaSet-64 band scorer


def frames():
    """Two frames: GT at 5, 10 (edge), 39.9, 74, 76 m (removed by rule A) and one with no point; a 3D range that differs
    from the x-y range (z = 30 at 5 m x-y); detections at 9.99, 10, 50, 80 m."""
    def box(x, y, z=0.0):
        return [x, y, z, 4.5, 1.9, 1.7, 0.3]
    gt = [dict(frame_idx=0, gt_boxes=np.array([box(5, 0, 30.0), box(0, 10), box(39.9, 0), box(0, 74), box(76, 0),
                                               box(20, 0)], np.float64),
               gt_names=np.array(['Car'] * 6), n_pts=np.array([5, 3, 9, 2, 7, 0])),
          dict(frame_idx=1, gt_boxes=np.array([box(30, 30), box(-15, 0)], np.float64),
               gt_names=np.array(['Car', 'Pedestrian']), n_pts=np.array([4, 6]))]
    dets = [dict(frame_id=0, boxes_lidar=np.array([box(9.99, 0), box(10, 0), box(50, 0), box(80, 0)], np.float64),
                 name=np.array(['Car'] * 4), score=np.array([0.9, 0.8, 0.7, 0.6])),
            dict(frame_id=1, boxes_lidar=np.array([box(30, 30.5)], np.float64), name=np.array(['Car']),
                 score=np.array([0.5]))]
    return gt, dets


class Capture:
    def __init__(self):
        self.args = None

    def get_official_eval_result(self, g, d, classes):
        self.args = (g, d)
        return '', {'Car_bev/moderate_R40': 0.0, 'Car_3d/moderate_R40': 0.0}


def assert_same_annos(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert sorted(x) == sorted(y)
        for k in x:
            np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]), err_msg=k)


def test_pandaset_band_zero_to_inf_equals_rule_a():
    pep = pytest.importorskip('pandaset_eval_protocols', reason='needs pcdet (run inside the container)')
    gt, dets = frames()
    cap = Capture()
    pep.score(gt, dets, False, 'rule_A', cap)
    g, d = m.pandaset_band_annos(gt, dets, 0.0, INF)
    assert_same_annos(g, cap.args[0])
    assert_same_annos(d, cap.args[1])


def test_pandaset_bands_partition_rule_a():
    pytest.importorskip('pandaset_eval_protocols', reason='needs pcdet (run inside the container)')
    gt, dets = frames()
    g0, d0 = m.pandaset_band_annos(gt, dets, 0.0, INF)
    n_gt0 = [int((a['occluded'] == 0).sum()) for a in g0]
    n_dt0 = [len(b['name']) for b in d0]
    n_gt, n_dt = [0, 0], [0, 0]
    for lo, hi in m.BANDS['pandaset']:
        g, d = m.pandaset_band_annos(gt, dets, lo, hi)
        for i in range(2):
            assert len(g[i]['name']) == len(g0[i]['name'])        # out-of-band GT ignored, never removed
            n_gt[i] += int((g[i]['occluded'] == 0).sum())
            n_dt[i] += len(d[i]['name'])
    assert n_gt == n_gt0 and n_dt == n_dt0
    assert n_gt0 == [4, 2] and n_dt0 == [3, 1]                     # 76 m and the zero-point GT removed; the 80-m detection


def test_pandaset_band_edges_and_xy_range():
    pytest.importorskip('pandaset_eval_protocols', reason='needs pcdet (run inside the container)')
    gt, dets = frames()
    g, d = m.pandaset_band_annos(gt, dets, 0.0, 10.0)
    assert int((g[0]['occluded'] == 0).sum()) == 1        # the 5-m box (z = 30 does not move it); 10 m is not in [0, 10)
    assert len(d[0]['name']) == 1                         # 9.99 m in, 10 m out
    g, d = m.pandaset_band_annos(gt, dets, 10.0, 20.0)
    assert int((g[0]['occluded'] == 0).sum()) == 1 and len(d[0]['name']) == 1
    assert int((g[1]['occluded'] == 0).sum()) == 1        # the Pedestrian at 15 m keeps its own class in the band


# ---------------------------------------------------------------- manifests and the read step end to end


def test_manifest_b_maps_and_refuses_duplicates(tmp_path):
    pkl = tmp_path / 'result.pkl'
    pkl.write_bytes(b'x')
    src = [dict(pair='NK', row='ACC', seed=666, train_job=29354, score_job=38531, result=str(pkl), logged_bev=73.1383),
           dict(pair='NW', row='S_A', seed='667', train_job=31818, score_job=38003, result=str(tmp_path / 'no.pkl'),
                logged_bev=44.6854)]
    p = tmp_path / 'src.json'
    p.write_text(__import__('json').dumps(src))
    out = m.manifest_b(str(p))
    assert [(x['target'], x['part'], x['seed'], x['status']) for x in out] == [('kitti', 'B', 666, 'ok'),
                                                                               ('waymo', 'B', 667, 'no result.pkl')]
    p.write_text(__import__('json').dumps(src + src[:1]))
    with pytest.raises(AssertionError):
        m.manifest_b(str(p))


def scored(part, target, row, seed, bands, reproduced=True, **kw):
    n = [501, 2309, 2051, 1794, 1219]
    return dict(part=part, target=target, row=row, seed=seed, reproduced=reproduced,
                bands_ap=[dict(n_gt=g, bev=b, **{'3d': b / 2}) for g, b in zip(n, bands)], **kw)


def a_rows(fail=None):
    mm, ma, _ = far_is_weights()
    rows = []
    for s in (666, 667):
        p_none, p_tgt = [50.0] * 5, [60.0] * 5
        rows += [scored('A', 'kitti', 'P', s, p_none, stats='none'), scored('A', 'kitti', 'P', s, p_tgt, stats='target'),
                 scored('A', 'kitti', 'L', s, [a + b for a, b in zip(p_none, mm[s])], stats='none',
                        reproduced=(fail != ('L', s, 'none'))),
                 scored('A', 'kitti', 'L', s, [a + b for a, b in zip(p_tgt, ma[s])], stats='target')]
        rows += [scored('A', 'kitti', r, s, [70.0] * 5, stats=st) for r in ('O', 'C1') for st in ('none', 'target')]
    return rows


def test_read_a_end_to_end():
    lines = []
    out = m.read_a(a_rows(), lines)
    assert out['kitti']['reading'] == 'far is weights'
    assert out['kitti']['n_gt'] == [501, 2309, 2051, 1794, 1219]
    assert 'READING (kitti): far is weights' in '\n'.join(lines)
    out = m.read_a(a_rows(fail=('L', 667, 'none')), [])
    assert out['kitti']['reading'] == 'not testable'          # a needed row failed the gate


def test_read_b_end_to_end():
    rows = []
    for s in (666, 667):
        rows += [scored('B', 'kitti', 'S_A', s, [60.0, 80, 75, 50, 20], pair='NK'),
                 scored('B', 'kitti', 'ACC', s, [85.0, 90, 76, 51, 22], pair='NK'),
                 scored('B', 'kitti', 'S', s, [85.0, 80, 30, 2, 1], pair='NK')]
    rows.append(scored('B', 'kitti', 'S', 668, [84.0, 80, 30, 2, 1], pair='NK'))
    lines = []
    out = m.read_b(rows, lines)
    assert out['NK']['reading'] == 'near'
    assert out['NK']['beside']['S_A-S s666'][0] == -25.0 and 'S_A-S s668' not in out['NK']['beside']


def test_read_b_reads_item143_eq_rows_with_b_words_and_leaves_the_acc_reading(tmp_path):
    """Item 143 analysis 2, R6: EQ (as trained) gets B's words on d = EQ - S_A, EQ - ACC beside; ACC's reading unchanged."""
    pkl = tmp_path / 'result.pkl'
    pkl.write_bytes(b'x')
    p = tmp_path / 'src.json'
    p.write_text(__import__('json').dumps([dict(pair='NK', row='EQ', seed=666, train_job=41648, score_job=41650,
                                                 result=str(pkl), logged_bev=68.4001)]))
    assert m.manifest_b(str(p))[0]['row'] == 'EQ'          # the pre-R6 row list refused EQ
    rows = []
    for s in (666, 667):
        rows += [scored('B', 'kitti', 'S_A', s, [60.0, 80, 75, 50, 20], pair='NK'),
                 scored('B', 'kitti', 'ACC', s, [85.0, 90, 76, 51, 22], pair='NK'),
                 scored('B', 'kitti', 'EQ', s, [61.0, 85, 79, 53, 21], pair='NK')]
    lines = []
    out = m.read_b(rows, lines)
    assert out['NK']['reading'] == 'near'                   # ACC - S_A as before
    assert out['NK']['reading_eq'] == 'far'                 # EQ - S_A: +1 near, +4 / +3 far at both seeds
    assert out['NK']['eq_acc'][666] == [-24.0, -5.0, 3.0, 2.0, -1.0]
    text = '\n'.join(lines)
    assert 'READING EQ (NK, d = EQ - S_A): far' in text and 'EQ-ACC s667' in text
    out = m.read_b([r for r in rows if not (r['row'] == 'EQ' and r['seed'] == 667)], [])
    assert out['NK']['reading_eq'] == 'not testable'        # one EQ seed missing


def test_read_b_without_eq_rows_prints_no_eq_lines():
    rows = [scored('B', 'waymo', r, s, [50.0] * 5, pair='NW') for r in ('S_A', 'ACC') for s in (666, 667)]
    lines = []
    out = m.read_b(rows, lines)
    assert 'reading_eq' not in out['NW'] and not any('EQ' in x for x in lines)
