"""Item 99 (b, c): Table S1's terms at IoU 0.5 (tools/analysis/iou05_table_s1.py; experiments_md 20261003_05 §5 item 99).
Run from the repo root in the container (the CPU IoU op is compiled)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import iou05_table_s1 as m  # noqa: E402
import item82_bootstrap as b  # noqa: E402


def _official():
    from kitti_eval_cpu import load_official_eval
    return load_official_eval()


def _annos(n=40, shift=1.0):
    """n frames, one moderate Car each (4 x 1.8 m, height 1.5 m); the detection is shifted `shift` m along the box: at 1 m
    its BEV and 3D IoU are 3 * 1.8 / (2 * 7.2 - 5.4) = 0.6. Distinct scores, so AP_R40 at a passing IoU is near 100."""
    G, D = [], []
    for i in range(n):
        x, z = -10.0 + 0.5 * i, 15.0 + 0.3 * i
        g = dict(name=np.array(['Car']), bbox=np.array([[100.0, 100.0, 160.0, 145.0]]), truncated=np.array([0.0]),
                 occluded=np.array([0]), alpha=np.array([0.0]), location=np.array([[x, 1.6, z]]),
                 dimensions=np.array([[4.0, 1.5, 1.8]]), rotation_y=np.array([0.0]))
        d = dict(name=np.array(['Car']), bbox=np.array([[100.0, 100.0, 160.0, 145.0]]), alpha=np.array([0.0]),
                 location=np.array([[x + shift, 1.6, z]]), dimensions=np.array([[4.0, 1.5, 1.8]]),
                 rotation_y=np.array([0.0]), score=np.array([0.9 - 0.01 * i]))
        G.append(g)
        D.append(d)
    return G, D


def test_ap_at_iou_05_counts_a_box_at_iou_06_and_07_does_not():
    off = _official()
    g, d = _annos()
    for metric in (1, 2):
        assert m.ap(g, d, off, metric, 0.7) < 1
        assert m.ap(g, d, off, metric, 0.5) > 95
    g, d = _annos(shift=0.0)
    assert m.ap(g, d, off, 1, 0.7) > 95 and m.ap(g, d, off, 1, 0.5) > 95
    assert abs(m.ap(g, d, off, 1, 0.7) - b.official_ap(g, d, off)) < 1e-9   # item 82's own function at 0.7


def _row(outdir, t, k, s, bev7, bev5, d7=0.0, d5=0.0):
    f = m.out_file(outdir, (t, k, s))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({'target': t, 'key': k, 'seed': s, 'status': 'ok', 'bev_0.7': bev7, 'bev_0.5': bev5,
                             '3d_0.7': d7, '3d_0.5': d5}))


def test_read_flags_a_word_that_changes_and_keeps_dropped_cells_apart(tmp_path):
    for s in (666, 667):
        _row(tmp_path, 'KITTI', 'O', s, 80.0, 90.0, 70.0, 88.0)
        _row(tmp_path, 'KITTI', 'C1', s, 77.0, 89.0, 60.0, 80.0)     # density: BEV +3 -> +1 (detected -> n.d.)
        _row(tmp_path, 'KITTI', 'R9', s, 70.0, 80.0)                 # background, dropped on KITTI
        _row(tmp_path, 'Waymo', 'O', s, 60.0, 75.0)
        _row(tmp_path, 'Waymo', 'C1', s, 55.0, 70.0 - (s - 666) * 10)   # +5 at both seeds -> +5 / +15: sign only
    _row(tmp_path, 'KITTI', 'O', 668, 81.0, 91.0)
    _row(tmp_path, 'KITTI', 'C1', 668, 70.0, 80.0)
    assert m.cmd_read(str(tmp_path)) == 0
    res = json.loads((tmp_path / 'iou05_table_s1.json').read_text())
    k = [r for r in res if r['label'] == 'density O - C1' and r['target'] == 'KITTI'][0]
    assert (k['word_bev_07'], k['word_bev_05'], k['holds']) == ('detected', 'n.d.', False)
    assert k['word_3d_07'] == 'detected' and k['word_3d_05'] == 'detected'
    assert '668' in k['per'] and abs(k['mean']['bev_0.7'] - 3) < 1e-9      # s668 printed, not in the mean or the word
    w = [r for r in res if r['label'] == 'density O - C1' and r['target'] == 'Waymo'][0]
    assert (w['word_bev_07'], w['word_bev_05']) == ('detected', 'detected, sign only')
    bg = [r for r in res if r['label'] == 'background O - R9' and r['target'] == 'KITTI'][0]
    assert bg['dropped']
    text = (tmp_path / 'iou05_table_s1.txt').read_text()
    assert 'change at IoU 0.5 (cells not dropped): 2 of 2' in text


def test_source_rows_take_ok_rows_and_the_first_directory(tmp_path):
    a, c = tmp_path / 'a', tmp_path / 'c'
    for d, full, st in ((a, 1.0, 'ok'), (c, 2.0, 'ok')):
        (d / 'rows').mkdir(parents=True)
        np.savez(d / 'rows' / 'KITTI__O__666.npz', ap_f=np.zeros(0), ap_s=np.zeros(0),
                 meta=json.dumps(dict(target='KITTI', key='O', seed=666, full=full, status=st)))
    np.savez(c / 'rows' / 'KITTI__P__666.npz', ap_f=np.zeros(0), ap_s=np.zeros(0),
             meta=json.dumps(dict(target='KITTI', key='P', seed=666, full=3.0, status='GATE FAILED: x')))
    r = m.source_rows([str(a), str(c)])
    assert list(r) == [('KITTI', 'O', 666)] and r[('KITTI', 'O', 666)][1]['full'] == 1.0


def test_a_row_whose_iou07_value_differs_from_item_82_is_not_read(tmp_path, monkeypatch):
    src = tmp_path / 'src'
    (src / 'rows').mkdir(parents=True)
    g, d = _annos(shift=0.0)
    full = b.official_ap(g, d, _official())
    for key, val in (('O', full), ('P', full - 1.0)):
        np.savez(src / 'rows' / ('KITTI__%s__666.npz' % key), ap_f=np.zeros(0), ap_s=np.zeros(0), meta=json.dumps(dict(
            target='KITTI', key=key, seed=666, full=val, status='ok', how='cfgs/x.yaml', result_pkl='/x.pkl')))
    monkeypatch.setattr(b, 'capture_dataset_row', lambda e, cache: (g, d, None, None, e['eval_cfg']))
    out = tmp_path / 'out'
    assert m.cmd_rows(str(out), [str(src)]) == 1
    assert json.loads(m.out_file(out, ('KITTI', 'O', 666)).read_text())['status'] == 'ok'
    assert json.loads(m.out_file(out, ('KITTI', 'P', 666)).read_text())['status'].startswith('GATE FAILED')
