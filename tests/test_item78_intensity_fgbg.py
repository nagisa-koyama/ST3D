"""Item 78's measures and words (tools/analysis/item78_intensity_fgbg.py; experiments_md 20261003_05 §5 item 78), on
synthetic clouds. Run from the repo root."""
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item78_intensity_fgbg as m  # noqa: E402

EDGES = [0, 10, 20]


def cloud(rng, n, ped_fn, bg_fn, car_fn=None):
    """rows (range, intensity, label, half): Car 0, Pedestrian 1, background 3, two rings, two halves."""
    out = []
    for lab, fn in ((1, ped_fn), (3, bg_fn), (0, car_fn or bg_fn)):
        r = rng.uniform(0, 20, n)
        out.append(np.stack([r, fn(rng, n), np.full(n, lab), rng.randint(0, 2, n)], 1))
    return np.concatenate(out)


def test_w1_word_and_class_map():
    rng = np.random.RandomState(0)
    a = rng.rand(5000)
    assert m.w1(a, a) == 0.0
    assert abs(m.w1(a, a + 0.1) - 0.1) < 1e-9
    f = m.class_map(a, a, 0.0, rng)
    assert m.w1(a, f(a)) < 0.01                       # a map of a sample onto itself is near the identity
    assert m.word(0.8) == 'pooling is not the main cause' and m.word(0.67) == 'pooling is not the main cause'
    assert m.word(0.2) == 'pooling makes most of the shift' and m.word(0.33) == 'pooling makes most of the shift'
    assert m.word(0.5) == 'partly' and m.word(None) == 'not read' and m.word(float('nan')) == 'not read'


def test_auc():
    rng = np.random.RandomState(1)
    assert abs(m.auc(rng.rand(2000) + 1.0, rng.rand(2000)) - 1.0) < 1e-9
    assert abs(m.auc(np.zeros(100), np.zeros(100)) - 0.5) < 1e-9   # ties count one half
    assert np.isnan(m.auc(np.zeros(10), np.zeros(100)))


def test_rho_near_one_when_the_target_class_is_where_the_pooled_map_sends_it():
    # nuScenes' pedestrians lie exactly where G sends KITTI's: a class-aware map moves them as far as G does
    rng = np.random.RandomState(2)
    G = lambda v, r: v * 0.25
    K = cloud(rng, 20000, lambda g, n: g.uniform(0.4, 0.8, n), lambda g, n: g.uniform(0.0, 0.4, n))
    N = cloud(rng, 20000, lambda g, n: g.uniform(0.1, 0.2, n), lambda g, n: g.uniform(0.0, 0.1, n))
    rows = m.measure(K, N, G, EDGES, rng, step=0.0)
    p = m.pooled(rows, 'Pedestrian')
    assert p['rings'] == 2 and abs(p['rho'] - 1.0) < 0.05 and p['word'] == 'pooling is not the main cause'
    assert p['err_G'] < 0.01                           # G's pedestrians match nuScenes' here


def test_rho_near_zero_when_the_target_class_did_not_move():
    # nuScenes' pedestrians look like KITTI's while its background is darker: the pooled map moves pedestrians, the
    # class-aware map does not
    rng = np.random.RandomState(3)
    G = lambda v, r: v * 0.25
    K = cloud(rng, 20000, lambda g, n: g.uniform(0.4, 0.8, n), lambda g, n: g.uniform(0.0, 0.4, n))
    N = cloud(rng, 20000, lambda g, n: g.uniform(0.4, 0.8, n), lambda g, n: g.uniform(0.0, 0.1, n))
    rows = m.measure(K, N, G, EDGES, rng, step=0.0)
    p = m.pooled(rows, 'Pedestrian')
    assert p['rho'] < 0.05 and p['word'] == 'pooling makes most of the shift'
    assert p['err_G'] > 0.4 and p['err_M'] < 0.02 and p['floor'] < 0.02
    ped = [r for r in rows if r['label'] == 'Pedestrian']
    # G is monotone: the native contrast survives it; the class-aware map gives nuScenes' contrast
    assert all(abs(r['auc_G'] - r['auc_K']) < 1e-9 and r['auc_K'] > 0.99 and r['auc_M'] > 0.99 for r in ped)


def test_rings_below_the_point_floor_are_not_read():
    rng = np.random.RandomState(4)
    K = cloud(rng, 600, lambda g, n: g.rand(n), lambda g, n: g.rand(n))   # ~150 points per label, ring and half
    N = cloud(rng, 20000, lambda g, n: g.rand(n), lambda g, n: g.rand(n))
    rows = m.measure(K, N, lambda v, r: v, EDGES, rng, step=0.0)
    assert not any(r['read'] for r in rows)
    assert m.pooled(rows, 'Pedestrian')['word'] == 'not read'


def test_checks_flag_a_non_monotone_map_and_a_reader_off_the_table():
    rng = np.random.RandomState(5)
    K = cloud(rng, 20000, lambda g, n: g.uniform(0.4, 0.8, n), lambda g, n: g.uniform(0.0, 0.4, n))
    N = cloud(rng, 20000, lambda g, n: g.uniform(0.1, 0.2, n), lambda g, n: g.uniform(0.0, 0.1, n))
    flip = lambda v, r: 1.0 - v                       # decreasing: inverts the contrast
    rows = m.measure(K, N, flip, EDGES, rng, step=0.0)
    med = [m.pooled_median(N, lo, hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    t = dict(edges=np.array(EDGES, float), to_q=np.tile(np.array(med)[:, None], (1, 201)))
    fails = m.checks(rows, K, N, t)
    assert fails and all('AUC' in f for f in fails)
    t['to_q'] = t['to_q'] + 0.05
    assert any('nuScenes pooled median' in f for f in m.checks(rows, K, N, t))
