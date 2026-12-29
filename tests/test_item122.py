"""Item 122's rows and reader (tools/analysis/item122_rows.py, item122_read.py; experiments_md 20261003_05 §5 item 122). CPU
only, no dataset files. Run from the repo root.

The detectors are written here independently of the row table, from T05 (item 41a: 32373 / 32411 / 32434, seeds 666 / 667
/ 668, one GPU x 6, epoch 20, centerpoint-sourceonly-nuscenes.yaml), so a wrong row fails. Every evaluation config builds
the model the detectors were trained with (item 113's check), and the reader gates each target on its rows and on both
KITTI procedure checks."""
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import item113_read as rd113  # noqa: E402
import item122_read as rd  # noqa: E402
import item122_rows as m  # noqa: E402
from test_item113 import fake_log, plain, resolved, _voxel  # noqa: E402

DETECTORS = {666: 32373, 667: 32411, 668: 32434}


def test_rows_cover_the_design():
    assert m.BN1_JOBS == DETECTORS and m.EPOCH == 20
    b = [r for r in m.ROWS if r[0] == 'B']
    assert len(b) == 24
    assert {(r[1], r[2], r[3], r[7]) for r in b} == {('bn1_' + t, s, j, st) for s, j in DETECTORS.items()
                                                    for t in ('p64', 'l64', 'l40', 'pgt') for st in ('none', 'target')}
    assert all(r[4] == 20 and r[6] == 'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes.yaml' for r in m.ROWS)
    k = [r for r in m.ROWS if r[0] == 'K']
    assert [(r[3], r[5], r[7]) for r in k] == [(32373, 'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2kitti.yaml', st)
                                               for st in ('none', 'target')]
    assert m.RECORDED[('K', 'bn1_kitti', 666, 'none')][0] == 35.4755
    assert m.RECORDED[('K', 'bn1_kitti', 666, 'target')][0] == 63.0041
    for r in b:                                                  # item 113's control twins, unchanged
        assert r[5] == m.R13.CTL[r[1][4:]]


def test_tags_and_output_dirs_are_unique_and_apart_from_item_113():
    tags = [m.tag(r[0], r[1], r[2], r[3], r[7]) for r in m.ROWS]
    assert len(set(tags)) == len(tags) and all(t.startswith('i122_') for t in tags)
    pk = [m.result_pkl(*r[:6], r[7]) for r in m.ROWS]
    assert len(set(pk)) == len(pk)
    pk113 = {m.R13.result_pkl(*r[:6], r[7]) for r in m.R13.ROWS}
    assert not set(pk) & pk113


def test_rule_a_rows_are_the_pandaset_rows():
    ra = m.rule_a_rows(['B'])
    assert len(ra) == 12
    assert {(x[0].split('_')[3], x[2], x[3]) for x in ra} == {('p64', 0, False), ('pgt', 1, True)}
    assert m.rule_a_rows(['K']) == []


@pytest.mark.parametrize('row', m.ROWS, ids=lambda r: m.tag(r[0], r[1], r[2], r[3], r[7]))
def test_eval_config_builds_the_trained_model(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    ev, tr = resolved(row[5]), resolved(row[6])
    assert plain(ev.MODEL) == plain(tr.MODEL) and 'NORM_SWAP' not in plain(ev.MODEL)
    assert list(ev.CLASS_NAMES) == list(tr.CLASS_NAMES)
    e, t = plain(ev.DATA_CONFIG_TAR), plain(tr.DATA_CONFIG)
    assert e['POINT_FEATURE_ENCODING']['used_feature_list'] == t['POINT_FEATURE_ENCODING']['used_feature_list']
    assert e['POINT_CLOUD_RANGE'] == t['POINT_CLOUD_RANGE'] and _voxel(e) == _voxel(t)
    if row[0] == 'K':
        assert e['TEST']['BOX_FILTER']['FOV_FILTER'] is True and e['FOV_POINTS_ONLY'] is False


def test_parse_rule_a_prefix_keeps_item_113s_default():
    line = 'i122_B_bn1_p64_s666_32373_ada   1.00 /   0.50      57.20 /  40.00   IoU 0.5:   2.0 / 1.0   70.00 /  60.00'
    assert rd113.parse_rule_a(line, 'Car') == {}
    assert rd113.parse_rule_a(line, 'Car', prefix='i122_') == {
        'i122_B_bn1_p64_s666_32373_ada': {'car': (57.2, 40.0), 'car05': (70.0, 60.0)}}


def test_word_at_its_boundaries():
    assert rd.word_e([2.0, 2.0, 2.0]) == 'LN above BN + AdaBN'
    assert rd.word_e([-2.5, -2.0, -1.5]) == 'LN below BN + AdaBN'
    assert rd.word_e([1.99, 1.99, 1.99]).startswith('within')
    assert rd.word_e([5.0, -0.5, 4.0]).startswith('within')             # one seed of the other sign
    assert rd.word_e([1.0, 4.1, 3.0]) == 'LN above BN + AdaBN, sign only (seeds 3.10 apart)'


# ------------------------------------------------------------------------------------------------- reader, end to end
def _write(tmp, value, ped=lambda t, s, st: 10.0, skip=(), spoil=None):
    (tmp / 'logs').mkdir(exist_ok=True)
    status, car, pedl = [], [], []
    for r in m.ROWS:
        part, row, seed, job, _, _, _, st = r
        t = m.tag(part, row, seed, job, st)
        if t in skip:
            continue
        v = value(row, seed, st)
        kw = dict(stats=(1000, 3712, 'train') if st == 'target' else None)
        if spoil and spoil[0] == t:
            kw.update(spoil[1])
        (tmp / 'logs' / (t + '.log')).write_text(fake_log(bev=(v + 5, v, v - 5), ped=(9.0, 8.0, 7.0), **kw))
        status.append('%s 0 /x.pth' % t)
        if m.pandaset_target(part, row):
            car.append('%s   1.00 /   0.50   %.4f /  %.4f   IoU 0.5:   2.0 / 1.0   %.4f /  %.4f' % (t, v, v / 2, v + 10, v))
            pedl.append('%s   1.00 /   0.50   %.4f /  %.4f' % (t, ped(row, seed, st), ped(row, seed, st) / 2))
    (tmp / 'status.txt').write_text('\n'.join(status) + '\n')
    (tmp / 'rulea_Car_B.txt').write_text('\n'.join(car) + '\n')
    (tmp / 'rulea_Pedestrian_B.txt').write_text('\n'.join(pedl) + '\n')


def _item113(tmp, ln=50.0, two_none=6.0, two_ada=48.0):
    units = {'C': {}}
    for t in m.TARGETS:
        units['N_' + t] = {'car': [[ln + i, ln / 2] for i in range(3)], 'ped': [[5.0, 3.0]] * 3}
        units['C'][t] = {'none': {str(s): [two_none, 1.0] for s in DETECTORS},
                         'ada': {str(s): [two_ada, 20.0] for s in DETECTORS}}
    p = tmp / 'item113_readings.json'
    p.write_text(json.dumps({'units': units}))
    return p


def _value(row, seed, st):
    if row == 'bn1_kitti':
        return 35.4755 if st == 'none' else 63.0041
    return (5.0 if st == 'none' else 47.0) + (seed - 666)


def test_reader_reads_every_target_when_every_check_passes(tmp_path):
    _write(tmp_path, _value)
    res = rd.readings(tmp_path, _item113(tmp_path))
    assert res['not_read'] == {} and res['problems'] == {}
    u = res['units']['l64']
    assert [x[0] for x in u['bn_ada']] == [47.0, 48.0, 49.0] and [x[0] for x in u['ln']] == [50.0, 51.0, 52.0]
    assert u['e'] == [3.0, 3.0, 3.0] and u['word'] == 'LN above BN + AdaBN'
    assert u['d_ada'] == [42.0, 42.0, 42.0]
    assert u['layout_ada'] == pytest.approx(48.0 - 48.0) and u['layout_none'] == pytest.approx(6.0 - 6.0)
    assert u['mean_bn_ada'] == pytest.approx(48.0)
    assert res['units']['p64']['bn_ada'][0] == (47.0, 23.5)          # the PandaSet value is rule A's, not the log's
    assert res['units']['procedure_check']['none'][0] == 35.4755


def test_a_failed_procedure_check_stops_every_target(tmp_path):
    _write(tmp_path, lambda r, s, st: 35.6 if (r == 'bn1_kitti' and st == 'none') else _value(r, s, st))
    res = rd.readings(tmp_path, _item113(tmp_path))
    assert res['units'] == {} and set(res['not_read']) == set(m.TARGETS)
    assert any('procedure check' in b for bad in res['problems'].values() for b in bad)


@pytest.mark.parametrize('spoil', [dict(loaded='200/237'), dict(stats=(500, 3712, 'train')), dict(swapped=34)])
def test_a_spoiled_row_stops_its_target_only(tmp_path, spoil):
    bad_tag = m.tag('B', 'bn1_l40', 667, 32411, 'target')
    _write(tmp_path, _value, spoil=(bad_tag, spoil))
    res = rd.readings(tmp_path, _item113(tmp_path))
    assert set(res['not_read']) == {'l40'} and set(res['units']) == {'p64', 'l64', 'pgt', 'procedure_check'}
    assert bad_tag in res['problems']


def test_a_missing_rule_a_row_stops_its_target(tmp_path):
    t = m.tag('B', 'bn1_pgt', 668, 32434, 'none')
    _write(tmp_path, _value)
    car = [ln for ln in (tmp_path / 'rulea_Car_B.txt').read_text().splitlines() if not ln.startswith(t)]
    (tmp_path / 'rulea_Car_B.txt').write_text('\n'.join(car) + '\n')
    res = rd.readings(tmp_path, _item113(tmp_path))
    assert set(res['not_read']) == {'pgt'}
