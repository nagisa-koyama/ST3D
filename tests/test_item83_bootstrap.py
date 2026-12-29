"""Item 83's frame bootstrap (tools/analysis/item83_bootstrap.py; experiments_md 20261003_05 §5 item 83). Run from the repo
root in the container."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item83_bootstrap as m  # noqa: E402
import item82_bootstrap as b  # noqa: E402


def _save(outdir, k, full, ap_f, ap_s=None, n=50):
    f = b.row_file(outdir, k)
    f.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(target=k[0], key=k[1], seed=k[2], full=full, recorded=full, status='ok', flag=0.0, n_frames=n)
    np.savez(f, ap_f=np.asarray(ap_f, float), ap_s=np.zeros(0) if ap_s is None else np.asarray(ap_s, float),
             meta=json.dumps(meta))


def _fill(ln_dir, bn_dir, skip=()):
    """Rows whose draws are full + i * slope (draw index i), so a term's draws are its full value + i * slope difference."""
    rng = np.arange(b.B, dtype=float)
    base = {'O': 80.0, 'P': 60.0, 'L': 70.0, 'C1': 75.0}
    for t in m.TARGETS:
        for k, v in base.items():
            for s in m.SEEDS:
                for pre, d, off, slope in (('LN:', ln_dir, 5.0 if k == 'P' else 0.0, 0.002),
                                           ('', bn_dir, -20.0 if k == 'P' else 0.0, 0.001),
                                           ('A:', bn_dir, -3.0 if k == 'P' else 0.0, 0.0)):
                    if (t, pre + k, s) in skip:
                        continue
                    full = v + off + (s - 666)
                    _save(d, (t, pre + k, s), full, full + slope * rng * (1 if k in ('L', 'O') else -1))


def test_term_and_difference_are_paired_draw_by_draw(tmp_path):
    ln, bn = tmp_path / 'ln', tmp_path / 'bn'
    _fill(ln, bn)
    rows = {}
    for k in m.KEYS:
        for s in m.SEEDS:
            rows[('LN:' + k, s)] = b.load_row(ln, ('KITTI', 'LN:' + k, s))
            rows[(k, s)] = b.load_row(bn, ('KITTI', k, s))
    t_ln, t_bn = m.term(rows, 'LN:L', 'LN:P'), m.term(rows, 'L', 'P')
    # LN: L 70 (+0.002 i), P 65 (-0.002 i) -> term 5 + 0.004 i; BN: L 70 (+0.001 i), P 40 (-0.001 i) -> 30 + 0.002 i
    i = np.arange(b.B)
    assert np.allclose(t_ln[666]['f'], 5 + 0.004 * i) and t_ln[666]['full'] == 5
    d = m.diff(t_bn, t_ln)
    assert np.allclose(d[667]['f'], 25 - 0.002 * i) and d[667]['full'] == 25
    s = m.summary(d)
    assert s['mean'] == 25 and np.allclose(s['mean_frame'], b.interval(25 - 0.002 * i))


def test_read_writes_declared_and_beside_blocks(tmp_path):
    ln, bn = tmp_path / 'ln', tmp_path / 'bn'
    _fill(ln, bn)
    assert m.cmd_read(str(ln), str(bn)) == 0
    out = json.loads((ln / 'item83_bootstrap.json').read_text())
    assert out['problems'] == []
    lat = [x for x in out['blocks'] if x['target'] == 'Pandar64' and x['term'] == 'lattice L - P'][0]
    assert abs(lat['LN']['mean'] - 5) < 1e-9 and abs(lat['BN']['mean'] - 30) < 1e-9 and abs(lat['AdaBN']['mean'] - 13) < 1e-9
    assert abs(lat['BN_minus_LN']['mean'] - 25) < 1e-9 and abs(lat['AdaBN_minus_LN']['mean'] - 8) < 1e-9
    den = [x for x in out['blocks'] if x['target'] == 'KITTI' and x['term'] == 'density O - C1'][0]
    assert abs(den['LN']['mean'] - 5) < 1e-9          # O 80 - C1 75 at both seeds
    text = (ln / 'item83_bootstrap.txt').read_text()
    assert 't_BN - t_LN (declared)' in text and 'beside, not in the design' in text


def test_a_missing_row_is_a_problem_not_a_number(tmp_path):
    ln, bn = tmp_path / 'ln', tmp_path / 'bn'
    _fill(ln, bn, skip={('KITTI', 'LN:C1', 667)})
    assert m.cmd_read(str(ln), str(bn)) == 1
    out = json.loads((ln / 'item83_bootstrap.json').read_text())
    assert any('LN:C1 s667 not read' in p for p in out['problems'])
    assert not any(x['target'] == 'KITTI' and x['term'] == 'density O - C1' for x in out['blocks'])


def test_entries_name_every_row_and_its_recorded_value(tmp_path):
    data, out = tmp_path / 'data', tmp_path / 'out'
    rec = {'%s_s%d' % (k, s): {'bev': 70.0 + i} for i, (k, s) in enumerate((k, s) for k in m.KEYS for s in m.SEEDS)}
    for sub in ('kitti', 'pandar64'):
        (data / sub).mkdir(parents=True)
        (data / sub / 'item83_readings.json').write_text(json.dumps({'rows': rec}))
    (data / 'pandar64' / 'rows.json').write_text(json.dumps([[lab, '/x/%s/result.pkl' % lab, 0, False] for lab in rec]))
    E = m.entries(data, out)
    assert len(E) == 16
    e = E[('KITTI', 'LN:C1', 667)]
    assert e['result_pkl'].endswith('centerpoint-item83-kitti-c1-ln/20261202_item83/eval/epoch_152/val/i83_kitti_C1_s667/result.pkl')
    assert e['recorded_car_bev'] == rec['C1_s667']['bev']
    assert E[('Pandar64', 'LN:O', 666)]['result_pkl'] == '/x/O_s666/result.pkl'


def test_a_flagged_row_is_a_note_not_a_problem(tmp_path):
    """38408 exited 1 on item 82's flags (rows read within the 0.10 gate, CPU value > 0.01 off): a flag is a note."""
    ln, bn = tmp_path / 'ln', tmp_path / 'bn'
    _fill(ln, bn)
    f = b.row_file(bn, ('KITTI', 'L', 666))
    z = np.load(f)
    meta = json.loads(str(z['meta']))
    meta['flag'] = 0.02
    np.savez(f, ap_f=z['ap_f'], ap_s=z['ap_s'], meta=json.dumps(meta))
    assert m.cmd_read(str(ln), str(bn)) == 0
    out = json.loads((ln / 'item83_bootstrap.json').read_text())
    assert out['problems'] == [] and any('KITTI L s666' in n for n in out['notes'])
