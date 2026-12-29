"""Item 81a-K's reader (tools/analysis/item81a_kitti_read.py; experiments_md 20261003_05 §5 item 81). Run from the repo root."""
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item81a_kitti_read as m  # noqa: E402


def log(car_bev, ped_bev):
    """A test.py evaluation as eval_checkpoint.sh prints it (KITTI, moderate is the 2nd column)."""
    return '\n'.join([
        '*************** Performance of EPOCH 152 *****************',
        'Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:90.0, 90.0, 90.0', f'bev  AP:95.0, {car_bev}, 70.0',
        '3d   AP:85.0, 66.0, 60.0', 'aos  AP:89.0, 89.0, 89.0',
        'Pedestrian AP_R40@0.50, 0.50, 0.50:', 'bbox AP:60.0, 60.0, 60.0', f'bev  AP:50.0, {ped_bev}, 40.0',
        '3d   AP:45.0, 41.0, 38.0', 'aos  AP:40.0, 40.0, 40.0',
        'Result is save to /storage/x/eval/epoch_152/val/tag', '****************Evaluation done.*****************'])


def specs(tmp_path, vals):
    out = []
    for (label, key, seed), (c, p) in vals.items():
        f = tmp_path / f'{label}.log'
        f.write_text(log(c, p))
        out.append([label, key, seed, str(f)])
    return out


BASE = {('O_plain_s666', 'O_plain', 666): (80.33, 43.56),
        ('O_cut_s666', 'O_cut', 666): (79.0, 40.0), ('R9_cut_s666', 'R9_cut', 666): (79.5, 41.99),   # +0.5 / +1.99: kept
        ('O_cut_s667', 'O_cut', 667): (78.0, 41.0), ('R9_cut_s667', 'R9_cut', 667): (78.2, 43.0)}    # +0.2 / +2.00: dropped


def test_both_classes_both_seeds(tmp_path):
    rows = m.rows_from_logs(specs(tmp_path, BASE))
    assert all(r['status'] == 'ok' for r in rows) and rows[0]['car'] == (80.33, 66.0) and rows[0]['ped'] == (43.56, 41.0)
    res = m.read(rows)
    assert res['proc'].startswith('procedure check passed')
    assert res['car'][666][3] == 'kept' and res['car'][667][3] == 'kept'
    assert res['ped'][666][3] == 'kept' and res['ped'][667][3] == 'dropped'              # 2.00 is dropped (>= 2)
    assert m.verdict(res['car']).startswith('kept at both seeds')
    assert m.verdict(res['ped']) == 'dropped at s667: the background row is dropped'
    assert m.verdict({666: res['ped'][666]}).startswith('not read')


def test_procedure_check_blocks_the_reading(tmp_path):
    v = dict(BASE); v[('O_plain_s666', 'O_plain', 666)] = (80.39, 43.56)                  # 0.06 off
    res = m.read(m.rows_from_logs(specs(tmp_path, v)))
    assert res['proc'].startswith('procedure check FAILED') and res['car'] is None and res['ped'] is None
    v = dict(BASE); v[('O_plain_s666', 'O_plain', 666)] = (80.38, 43.56)                  # 0.05 inside
    assert m.read(m.rows_from_logs(specs(tmp_path, v)))['proc'].startswith('procedure check passed')
    sp = specs(tmp_path, BASE); Path(sp[0][3]).write_text('crashed')
    assert m.read(m.rows_from_logs(sp))['proc'] == 'procedure check NOT READ'


def test_main_writes_and_exits(tmp_path):
    sp = tmp_path / 'specs.json'
    sp.write_text(json.dumps(specs(tmp_path, BASE)))
    assert m.main(['x', str(sp), str(tmp_path)]) == 0
    txt = (tmp_path / 'item81a_kitti_read.txt').read_text()
    assert 'KITTI: dropped at s667' in txt and 'KITTI: kept at both seeds' in txt
    assert m.main(['x']) == 2
