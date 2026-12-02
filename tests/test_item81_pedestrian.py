"""Item 81's reader (tools/analysis/item81_pedestrian.py; experiments_md 20261003_05 §5 item 81). Run from the repo root."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item81_pedestrian as m  # noqa: E402


def row(target, key, seed, ped, status='ok', ped_scale=None):
    return dict(target=target, key=key, seed=seed, ped=(ped, ped / 2), status=status, ped_scale=ped_scale,
                car=(80.0, 60.0), recorded_car_bev=80.0, row='%s_s%d' % (key, seed))


def test_matched_cut_rule_is_cars():
    rows = [row('Lyft-64', 'O_cut', 666, 30.0), row('Lyft-64', 'R9_cut', 666, 32.0),   # +2.00: dropped (>= 2)
            row('Lyft-40', 'O_cut', 666, 40.0), row('Lyft-40', 'R9_cut', 666, 41.99),  # +1.99: kept
            row('Waymo', 'O_cut', 666, 50.0), row('Waymo', 'R9_cut', 666, 60.0, status='GATE FAILED')]
    c = m.matched_cut(rows)
    assert c['Lyft-64'][666][3] == 'dropped' and abs(c['Lyft-64'][666][2] - 2.0) < 1e-9
    assert c['Lyft-40'][666][3] == 'kept'
    assert 'Waymo' not in c                                     # a row that failed the gate is never read


def test_box_scale_words_and_car_only():
    rows = [row('KITTI', 'O', 666, 44.0), row('KITTI', 'O', 667, 45.0),
            row('KITTI', 'R6', 666, 40.0, ped_scale=0.9778), row('KITTI', 'R6', 667, 41.5, ped_scale=0.9778),
            row('Waymo', 'O', 666, 60.0), row('Waymo', 'R6', 666, 59.0, ped_scale=None)]
    b = m.box_scale(rows)
    assert b['KITTI']['per'] == {666: 4.0, 667: 3.5} and b['KITTI']['word'] == 'detected'   # mean 3.75 >= max(2, 2.02)
    assert b['Waymo']['word'].startswith('car-only scale')
    rows[3] = row('KITTI', 'R6', 667, 46.0, ped_scale=0.9778)                               # signs differ
    assert m.box_scale(rows)['KITTI']['word'] == 'n.d.'


def _gt_rows(r9_cut_667):
    rows = []
    for s, o in ((666, 46.0), (667, 45.0)):
        rows += [row('PandarGT', 'O', s, o), row('PandarGT', 'C1', s, o - 20), row('PandarGT', 'P', s, o - 30),
                 row('PandarGT', 'L', s, o - 25), row('PandarGT', 'R9', s, o - 5),
                 row('PandarGT', 'Oi', s, o + (0.5 if s == 666 else -3.0)), row('PandarGT', 'IM', s, o - 4),
                 row('PandarGT', 'O_cut', s, 40.0), row('PandarGT', 'R9_cut', s, 40.0 if s == 666 else r9_cut_667)]
    rows.append(row('PandarGT', 'R6', 666, 45.0, ped_scale=0.8833))
    return rows


def test_terms_73_floors_and_background():
    rows = _gt_rows(r9_cut_667=41.0)                       # cut kept at both seeds
    t = {lab: (per, w, f) for lab, per, w, f in m.terms_73(rows, m.matched_cut(rows)['PandarGT'])}
    assert t['density O - C1'][0] == {666: 20.0, 667: 20.0} and t['density O - C1'][1] == 'detected'
    assert t['C1 - L'][0] == {666: 5.0, 667: 5.0}
    assert t['box scale O - R6'][0] == {666: 1.0} and t['box scale O - R6'][1] == 'n.d.'   # one seed: needs >= 3
    per, w, f = t['intensity O^i - im']
    assert abs(f - 4.5) < 1e-9                              # |46.5 - 42.0|, O^i's own spread
    assert per == {666: 4.5, 667: 1.0} and w == 'n.d.'      # mean 2.75 < floor 4.5
    assert t['background O - R9'][1] == 'detected' and t['background O - R9'][2] == 0.95
    rows = _gt_rows(r9_cut_667=42.5)                       # seed 667 dropped (+2.5)
    t = {lab: (per, w) for lab, per, w, f in m.terms_73(rows, m.matched_cut(rows)['PandarGT'])}
    assert t['background O - R9'][1].startswith('not read (matched cut drops s667')
    assert t['background O - R9'][0] == {666: 5.0}
    t = {lab: w for lab, per, w, f in m.terms_73(rows, None)}
    assert t['background O - R9'].startswith('not read (no matched cut')


def test_entries_73_from_item73_files(tmp_path, monkeypatch):
    (tmp_path / 'proccheck').mkdir()
    (tmp_path / 'rulea').mkdir()
    (tmp_path / 'proccheck/rows.json').write_text(json.dumps([['R1_s666', '/x/r1.pkl', 1, True]]))
    (tmp_path / 'proccheck/protocols_Car.txt').write_text('R1_s666                 24.70 /  20.73   81.75 /  67.76\n')
    (tmp_path / 'rulea/rulea_s667_r7_r9.json').write_text(json.dumps(
        [['r7_s667 (job 37865)', '/x/r7.pkl', 1, True], ['r9_s667 (job 37866)', '/x/r9.pkl', 1, True]]))
    (tmp_path / 'rulea/rulea_s667_r7_r9.txt').write_text(
        'r7_s667 (job 37865)     19.00 /  16.00   66.00 /  52.00\nr9_s667 (job 37866)     24.00 /  20.00   81.00 /  67.00\n')
    monkeypatch.setattr(m, 'I73', tmp_path)
    E = m.entries_73()
    got = {(e['key'], e['seed']): e['recorded_car_bev'] for e in E}
    assert got == {('O', 666): 81.75, ('R7', 667): 66.0, ('R9', 667): 81.0}
    assert all(e['target'] == 'PandarGT' and 'rule_A' in e['regime'] for e in E)


def test_every_item73_launcher_row_has_a_row_key():
    """entries_73 globs every rule-A file of item 73's directory and looks each row up in ROW_KEYS, so a row added to the
    launcher (item 88's r7r, 2026-12-02) must be there too, or re-running 81b raises KeyError on that row's file."""
    import re as _re
    sh = (Path(__file__).resolve().parents[1] / 'tools' / 'scripts' / '_item73_launch_20261129.sh').read_text()
    body = sh.split('cfg_of() {', 1)[1].split('\n}', 1)[0]
    rows = _re.findall(r'^\s+([a-z0-9]+)\)\s+echo', body, flags=_re.M)
    assert 'r7r' in rows and 'r6' in rows
    assert set(rows) <= set(m.ROW_KEYS), set(rows) - set(m.ROW_KEYS)
