"""Item 82's bootstrap (tools/analysis/item82_bootstrap.py; experiments_md 20261003_05 §5 item 82). Run from the repo root
in the container (the CPU IoU op is compiled)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item82_bootstrap as m  # noqa: E402


def _official():
    from kitti_eval_cpu import load_official_eval
    return load_official_eval()


def _frame(rng):
    """KITTI-format GT and detections with what moderate ignores: small boxes, a Van, DontCare, other classes."""
    g = {k: [] for k in ('name', 'bbox', 'truncated', 'occluded', 'alpha', 'location', 'dimensions', 'rotation_y')}
    d = {k: [] for k in ('name', 'bbox', 'alpha', 'location', 'dimensions', 'rotation_y', 'score')}

    def gt(name, h, x, z, ry, oc=0, tr=0.0, l=4.0, w=1.7):
        g['name'].append(name); g['bbox'].append([100.0, 100.0, 160.0, 100.0 + h]); g['truncated'].append(tr)
        g['occluded'].append(oc); g['alpha'].append(0.0); g['location'].append([x, 1.6, z])
        g['dimensions'].append([l, 1.5, w]); g['rotation_y'].append(ry)

    def det(name, h, x, z, ry, s):
        d['name'].append(name); d['bbox'].append([100.0, 100.0, 160.0, 100.0 + h]); d['alpha'].append(0.0)
        d['location'].append([x, 1.6, z]); d['dimensions'].append([4.0, 1.5, 1.7]); d['rotation_y'].append(ry)
        d['score'].append(s)

    objs = []
    for _ in range(int(rng.integers(2, 6))):
        objs.append(('Car', 45.0 if rng.random() > 0.25 else 15.0, rng.uniform(-25, 25), rng.uniform(5, 70),
                     rng.uniform(-3, 3), int(rng.choice([0, 0, 0, 1, 2]))))
    if rng.random() > 0.4:
        objs.append(('Van', 45.0, rng.uniform(-25, 25), rng.uniform(5, 70), rng.uniform(-3, 3), 0))
    for name, h, x, z, ry, oc in objs:
        gt(name, h, x, z, ry, oc=oc, tr=0.6 if rng.random() > 0.85 else 0.0)
        if rng.random() > 0.2:      # a detection near it, sometimes off by enough to miss 0.7
            sig = 0.15 if rng.random() > 0.3 else 0.9
            det('Car', h if rng.random() > 0.2 else 15.0, x + rng.normal(0, sig), z + rng.normal(0, sig),
                ry + rng.normal(0, 0.05), float(rng.uniform(0.1, 1.0)))
        if rng.random() > 0.8:      # a duplicate
            det('Car', h, x + rng.normal(0, 0.1), z + rng.normal(0, 0.1), ry, float(rng.uniform(0.1, 1.0)))
    if rng.random() > 0.5:
        g['name'].append('DontCare'); g['bbox'].append([300.0, 120.0, 340.0, 160.0]); g['truncated'].append(-1.0)
        g['occluded'].append(-1); g['alpha'].append(-10.0); g['location'].append([-1000.0, -1000.0, -1000.0])
        g['dimensions'].append([-1.0, -1.0, -1.0]); g['rotation_y'].append(-10.0)
    for _ in range(int(rng.integers(0, 4))):  # false positives, a pedestrian, a small one
        det('Car', 45.0 if rng.random() > 0.3 else 12.0, rng.uniform(-25, 25), rng.uniform(5, 70), rng.uniform(-3, 3),
            float(rng.uniform(0.1, 1.0)))
    det('Pedestrian', 15.0, rng.uniform(-25, 25), rng.uniform(5, 70), 0.0, float(rng.uniform(0.1, 1.0)))
    G = {k: np.array(v, dtype=object if k == 'name' else np.float64) for k, v in g.items()}
    G['name'] = np.array(g['name']); G['occluded'] = np.array(g['occluded'], np.int64)
    G['bbox'] = np.array(g['bbox']).reshape(-1, 4); G['location'] = np.array(g['location']).reshape(-1, 3)
    G['dimensions'] = np.array(g['dimensions']).reshape(-1, 3)
    D = {k: np.array(v, np.float64) for k, v in d.items() if k != 'name'}
    D['name'] = np.array(d['name'])
    D['bbox'] = D['bbox'].reshape(-1, 4); D['location'] = D['location'].reshape(-1, 3)
    D['dimensions'] = D['dimensions'].reshape(-1, 3)
    return G, D


def _annos(n=24, seed=0):
    rng = np.random.default_rng(seed)
    pairs = [_frame(rng) for _ in range(n)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


@pytest.mark.parametrize('difficulty', [0, 1, 2])
def test_frame_steps_equals_eval_class_with_ignored_boxes(difficulty):
    off = _official()
    g, d = _annos()
    prep = off._prepare_data(g, d, 0, difficulty)
    ig_gt, ig_dt = np.concatenate(prep[2]), np.concatenate(prep[3])
    assert (ig_gt == 1).any() and (ig_dt == 1).any(), 'the fixture must contain ignored (=1) GT and detections'
    fs = m.FrameSteps(g, d, off, difficulty=difficulty)
    ref = m.official_ap(g, d, off, difficulty=difficulty)
    assert 5 < ref < 100
    assert abs(fs.ap() - ref) < 1e-6, (fs.ap(), ref)


def test_a_frame_drawn_twice_counts_twice():
    off = _official()
    g, d = _annos(seed=1)
    fs = m.FrameSteps(g, d, off)
    rng = np.random.default_rng(5)
    for _ in range(4):
        idx = rng.integers(0, len(g), len(g))
        w = np.bincount(idx, minlength=len(g))
        ref = m.official_ap([g[i] for i in idx], [d[i] for i in idx], off)
        assert abs(fs.ap(w) - ref) < 1e-6, (fs.ap(w), ref)


def test_words_at_their_boundaries():
    assert m.words(2.0, 5.0) == ('excludes 0', 'beyond 2')
    assert m.words(-5.0, -2.0) == ('excludes 0', 'beyond 2')
    assert m.words(1.0, 3.0) == ('excludes 0', 'straddles 2')
    assert m.words(-1.0, 1.99) == ('includes 0', 'inside ±2')
    assert m.words(0.0, 1.0) == ('includes 0', 'inside ±2')       # 0 inside the closed interval
    assert m.words(-2.0, 1.0) == ('includes 0', 'straddles 2')


def test_table_rule():
    assert m.table_word({666: 3.0, 667: 2.0}) == 'detected'
    assert m.table_word({666: 5.0, 667: 1.5}) == 'detected, sign only'      # mean 3.25, seeds 3.5 apart
    assert m.table_word({666: 1.9, 667: 2.0}) == 'n.d.'
    assert m.table_word({666: 4.0, 667: -0.5}) == 'n.d.'
    assert m.table_word({666: 3.0}) == 'detected' and m.table_word({666: 2.99}) == 'n.d.'


def test_draws_depend_only_on_the_set():
    a, b = m.frame_weights(10, b=6), m.frame_weights(10, b=6)
    assert (a == b).all() and (a.sum(1) == 10).all()
    seq = ['s1', 's1', 's2', 's3', 's3', 's3']
    w = m.sequence_weights(seq, b=50)
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 4]).all() and (w[:, 4] == w[:, 5]).all()
    assert (w[:, [0, 2, 3]].sum(1) == 3).all()          # three sequences drawn per resample
    assert m.sequence_weights(None) is None


def test_cfg_for_reads_eval_only_output_dirs():
    e = {'result_pkl': '/home/koyama/code/ST3D/output/da-ieee-access-analysis/factorswap-lyft40/'
                       'centerpoint-factorswap-lyft40-oracle/i42a_L_O_s666_31978/eval/epoch_30/i42a_L_O_s666_31978/result.pkl'}
    assert m.cfg_for(e) == 'cfgs/da-ieee-access-analysis/factorswap-lyft40/centerpoint-factorswap-lyft40-oracle.yaml'
    e = {'result_pkl': '/home/koyama/code/ST3D/output/da-ieee-access/centerpoint-sourceonly-waymo2waymo/20260922_sourceonly/'
                       'eval/epoch_7/val/item26_P_27807/result.pkl'}
    assert m.cfg_for(e) == 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo2waymo.yaml'


def test_row_keys():
    assert m.row_key({'row': 'O2 (oracle retrained at 2 x 3)', 'group': 'oracle'}) == 'O'
    assert m.row_key({'row': 'O_L64', 'group': 'oracle'}) == 'O'
    assert m.row_key({'row': 'P', 'group': 'adabn'}) == 'A:P'
    assert m.row_key({'row': 'O2', 'group': 'adabn'}) == 'A:O'
    assert m.row_key({'row': 'Oi (intensity oracle)', 'group': 'intensity'}) == 'Oi'
    assert m.row_key({'key': 'R6', 'row': 'whatever', 'group': 'scale'}) == 'R6'


def test_gate_amended_to_option_a():
    assert m.gate_status(68.1053, 68.1053, 68.09) == ('ok', 0.0153)          # flagged, read
    assert m.gate_status(80.33, 80.33, 80.33) == ('ok', None)
    assert m.gate_status(80.34, 80.34, 80.33)[1] is None                     # 0.01: not flagged
    assert m.gate_status(59.38, 59.38, 59.48)[0] == 'ok'                     # 0.10 is inside
    assert m.gate_status(59.37, 59.37, 59.48)[0].startswith('GATE FAILED')   # beyond 0.10
    assert m.gate_status(70.0, 70.1, 70.0)[0].startswith('FrameSteps')
    assert m.gate_status(70.0, 70.0, None)[0].startswith('GATE FAILED')


def test_kitti_background_is_marked_dropped():
    """Item 81a-K: the matched cut drops KITTI's background row (R9_cut - O_cut +6.59 / +5.56), as on Lyft-64 and Lyft-40."""
    assert ('background O - R9', 'KITTI') in m.DROPPED
    assert {t for lab, t in m.DROPPED if lab == 'background O - R9'} == {'KITTI', 'Lyft-64', 'Lyft-40'}


def test_rows_not_read_follows_each_rows_own_file(tmp_path, monkeypatch):
    """After a `rows` rerun, a row rescored to 'ok' must not be listed as not read because the first pass's per-target
    status file (rows_status_KITTI.json, sorted after rows_status.json) still holds its old gate failure (37977 / 37978)."""
    import json
    monkeypatch.setattr(m, 'CELLS', [])
    (tmp_path / 'rows').mkdir()
    k_ok, k_bad = ('KITTI', 'L', 666), ('KITTI', 'R5', 666)
    np.savez(m.row_file(tmp_path, k_ok), ap_f=np.zeros(1), ap_s=np.zeros(1), meta=json.dumps(dict(status='ok')))
    np.savez(m.row_file(tmp_path, k_bad), ap_f=np.zeros(0), ap_s=np.zeros(0),
             meta=json.dumps(dict(status='GATE FAILED: 80.9 vs recorded 80.7')))
    (tmp_path / 'rows_status.json').write_text(json.dumps(dict(status={'KITTI|L|666': 'ok'})))
    (tmp_path / 'rows_status_KITTI.json').write_text(json.dumps(dict(status={
        'KITTI|L|666': 'GATE FAILED: 68.1053 vs recorded 68.09', 'KITTI|R5|666': 'GATE FAILED: 80.9 vs recorded 80.7'})))
    m.cmd_cells(tmp_path)
    text = (tmp_path / 'item82_read.txt').read_text()
    assert 'KITTI|L|666' not in text and 'KITTI|R5|666: GATE FAILED' in text


def test_seeds_mean_extends_the_two_seed_cell(tmp_path):
    """Three-seed extension (T05 item 82, KITTI intensity at 668): on seeds 666 / 667 it equals cell(); on three seeds the
    interval is the percentile interval of the per-draw mean of the three paired terms."""
    import json
    rng = np.random.default_rng(0)
    (tmp_path / 'rows').mkdir()
    arr = {}
    for key in ('Oi', 'IM'):
        for s in (666, 667, 668):
            ap_f = rng.normal(80 if key == 'Oi' else 65, 1, 50)
            arr[(key, s)] = ap_f
            meta = dict(status='ok', full=float(ap_f.mean()), recorded=float(ap_f.mean()), key=key, flag=None)
            np.savez(m.row_file(tmp_path, ('KITTI', key, s)), ap_f=ap_f, ap_s=np.zeros(0), meta=json.dumps(meta))
    two = m.seeds_mean(tmp_path, 'KITTI', 'Oi', 'IM', (666, 667))
    c = m.cell(tmp_path, 'KITTI', 'Oi', 'IM')
    assert two['mean'] == pytest.approx(c['mean']) and two['mean_frame'] == pytest.approx(c['mean_frame'])
    three = m.seeds_mean(tmp_path, 'KITTI', 'Oi', 'IM', (666, 667, 668))
    d = sum(arr[('Oi', s)] - arr[('IM', s)] for s in (666, 667, 668)) / 3
    assert three['mean_frame'] == pytest.approx(tuple(np.percentile(d, [2.5, 97.5])))
    assert 'mean' not in m.seeds_mean(tmp_path, 'KITTI', 'Oi', 'IM', (666, 667, 669))


def test_pandargt_r7r_cells_need_its_rows():
    """Item 96 (item 88's PandarGT split): the count part O - R7r and the selectivity R7r - R7 are cells on PandarGT, so
    `rows` scores R7r there (needed() lists a row only if some cell names its target)."""
    cells = {lab: tg for _, lab, tg, _, _ in m.CELLS}
    assert 'PandarGT' in cells['range twin O - R7r'] and 'PandarGT' in cells['range selectivity R7r - R7']
    E = {(t, k, s): {} for t in ('PandarGT',) for k in ('O', 'R7', 'R7r', 'R6') for s in (666, 667)}
    assert ('PandarGT', 'R7r', 666) in m.needed(E) and ('PandarGT', 'R7r', 667) in m.needed(E)
