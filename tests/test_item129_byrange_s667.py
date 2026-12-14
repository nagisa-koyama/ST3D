"""Item 129 (b): the seed-667 manifest of the lattice term by range and the two-seed reading (experiments_md T05 §5 item 129).
These tests fail without tools/analysis/item129_byrange_s667.py."""
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item110_iassd_rings as I  # noqa: E402
import item129_byrange_s667 as M  # noqa: E402

SEED667_JOBS = {39299, 39300, 39306, 39307, 39302, 39303, 27840, 31824, 32284, 32290, 30363, 32274}


def test_rows_are_the_seed667_lattice_rows_only():
    assert len(M.ROWS) == 18
    assert {r[2] for r in M.ROWS} == {'P', 'L'}
    assert {r[3] for r in M.ROWS} == SEED667_JOBS
    assert not {r[3] for r in M.ROWS} & {r[3] for r in I.ROWS}      # no seed-666 training job is reused
    for target, det, row, job, scoring, log_job, suffix in M.ROWS:
        if det == 'iassd' and scoring != I.INRUN:
            assert '_s667_%d_' % job in suffix
        if det == 'centerpoint' and scoring != I.INRUN:
            assert str(job) in suffix or suffix.endswith('_s667')
    per = {}
    for r in M.ROWS:
        per[(r[0], r[1], r[2])] = per.get((r[0], r[1], r[2]), 0) + 1
    assert all(n == (2 if k[1] == 'iassd' else 1) for k, n in per.items())


def _manifest(vals):
    return [dict(target=t, det=d, row=r, logged_bev=v) for (t, d, r), vs in vals.items() for v in vs]


R118 = {'rows': {
    'W_P': {'car': [46.70845, 0], 'spread': 0.0383, 'scorings': [{'name': 'r1'}, {'name': 'r2'}]},
    'W_L': {'car': [58.6211, 0], 'spread': 0.0072, 'scorings': [{'name': 'r1'}, {'name': 'r2'}]},
    'K_P': {'scorings': [{'car': [70.2306, 0]}, {'car': [70.4901, 0]}]},
    'K_L': {'scorings': [{'car': [71.2623, 0]}, {'car': [71.6133, 0]}]},
    'L40_P': {'scorings': [{'car': [65.5877, 0]}, {'car': [65.5234, 0]}]},
    'L40_L': {'scorings': [{'car': [68.594, 0]}, {'car': [68.5022, 0]}]}}}
GOOD = {('waymo', 'iassd', 'P'): [46.6893, 46.7276], ('waymo', 'iassd', 'L'): [58.6247, 58.6175],
        ('kitti', 'iassd', 'P'): [70.2306, 70.4901], ('kitti', 'iassd', 'L'): [71.2623, 71.6133],
        ('lyft40', 'iassd', 'P'): [65.5877, 65.5234], ('lyft40', 'iassd', 'L'): [68.594, 68.5022],
        ('waymo', 'centerpoint', 'P'): [10.284], ('waymo', 'centerpoint', 'L'): [54.3141],
        ('kitti', 'centerpoint', 'P'): [22.7305], ('kitti', 'centerpoint', 'L'): [51.8571],
        ('lyft40', 'centerpoint', 'P'): [37.9395], ('lyft40', 'centerpoint', 'L'): [66.0605]}


def test_check_recorded_passes_on_the_records_and_flags_each_kind_of_miss():
    assert M.check_recorded(_manifest(GOOD), R118) == []
    for key, bad in ((('kitti', 'iassd', 'P'), [70.2316, 70.4901]),       # one per-scoring value 0.001 off
                     (('waymo', 'iassd', 'P'), [46.6793, 46.7376]),       # same mean, other spread
                     (('waymo', 'iassd', 'L'), [58.6347, 58.6275]),       # same spread, other mean
                     (('lyft40', 'centerpoint', 'L'), [66.0705]),         # 0.01 off item 42a
                     (('lyft40', 'iassd', 'L'), [68.594])):               # a scoring missing
        vals = dict(GOOD)
        vals[key] = bad
        probs = M.check_recorded(_manifest(vals), R118)
        assert len(probs) == 1 and key[0] in probs[0] and key[1] in probs[0], (key, probs)


def _score(target, s_by_det, verdict='pass'):
    """A score file in item 110's format whose L - P per band equals s (P flat at 50, L = 50 + s)."""
    rows, gate = [], {}
    for det, s in s_by_det.items():
        for row, vals in (('P', [50.0] * 5), ('L', [50.0 + x for x in s])):
            rows.append(dict(det=det, row=row, scoring='r1', pooled=dict(bev=sum(vals) / 5),
                             bands_ap=[{'bev': v, '3d': v - 10, 'n_gt': 100} for v in vals]))
            gate['%s %s' % (det, row)] = dict(verdict=verdict)
    return dict(target=target, kernel='cpu', bands=I.BANDS[target], rows=rows, gate=gate)


def test_two_seed_word_is_the_common_word_or_differs():
    far = [0.2, 0.9, 2.9, 6.0, 13.1]
    whole = [5.0, 6.0, 7.0, 6.0, 5.0]
    t_far = M.seed_term(_score('lyft40', {'iassd': far}), 'iassd')
    t_far2 = M.seed_term(_score('lyft40', {'iassd': [x - 0.5 for x in far]}), 'iassd')
    t_whole = M.seed_term(_score('lyft40', {'iassd': whole}), 'iassd')
    assert t_far['word'] == 'far' and t_whole['word'] == 'whole range'
    both = M.two_seed(t_far, t_far2)
    assert both['word'] == 'far' and both['near_half'] == 'holds at both seeds'
    assert both['spread'] == pytest.approx([0.5] * 5) and both['mean'][4] == pytest.approx(12.85)
    mixed = M.two_seed(t_far, t_whole)
    assert mixed['word'].startswith('differs between seeds') and 'far' in mixed['word'] and 'whole range' in mixed['word']
    assert mixed['near_half'].startswith('does not hold at both seeds')


def test_near_half_is_strict_at_three_ap():
    assert M.near_half([2.99, 2.99, 2.99, 30, 30])
    assert not M.near_half([0, 0, 3.0, 0, 0])
    assert M.near_half([0, 0, 0, 3.0, 9.0])          # the far bands do not count


def test_a_row_the_gate_fails_is_not_read(tmp_path):
    t = M.seed_term(_score('lyft40', {'iassd': [1] * 5}, verdict='fail'), 'iassd')
    assert t is None and M.two_seed(t, t) == dict(read=False)
    p6, p7 = tmp_path / 's6.json', tmp_path / 's7.json'
    p6.write_text(json.dumps(_score('lyft40', {'iassd': [0.2, 0.9, 2.9, 6.0, 13.1], 'centerpoint': [5] * 5})))
    p7.write_text(json.dumps(_score('lyft40', {'iassd': [0.5, 1.0, 3.5, 7.0, 15.0], 'centerpoint': [6] * 5})))
    out = tmp_path / 'r.txt'
    M.cmd_read2(type('A', (), dict(score666=str(p6), score667=str(p7), txt=str(out)))())
    res = json.loads(out.with_suffix('.json').read_text())
    iassd = res['detectors']['iassd']['two_seed']
    assert iassd['word'] == 'differs between seeds (far / whole range)'
    assert iassd['near_half'].startswith('does not hold')                 # 20-30 m reaches 3.5 at seed 667
    assert res['detectors']['centerpoint']['two_seed']['word'] == 'whole range'


@pytest.mark.skipif(not (TOOLS / 'logs').is_dir() or not M.R118.exists(), reason='cluster logs and records not mounted')
def test_manifest_on_record_finds_every_scoring_and_matches_the_records():
    m = M.build_manifest()
    assert [r['status'] for r in m] == ['ok'] * 18
    assert M.check_recorded(m, json.load(open(M.R118))) == []
