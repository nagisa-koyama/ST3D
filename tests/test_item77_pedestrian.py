"""Item 77's log reader and words (tools/analysis/item77_pedestrian.py; experiments_md 20261003_05 §5 item 77). Run from
the repo root."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item77_pedestrian as m  # noqa: E402


def block(header, bev, d3):
    return [header, 'bbox AP:1.0, 2.0, 3.0', 'bev  AP:%s' % bev, '3d   AP:%s' % d3, 'aos  AP:0, 0, 0']


def evaluation(epoch, rdir, car, ped, ped25=None):
    out = ['[INFO]  *************** Performance of EPOCH %s *****************' % epoch]
    out += block('Car AP@0.70, 0.70, 0.70:', '9.0, 9.0, 9.0', '9.0, 9.0, 9.0')
    out += block(m.CAR, '%s, %s, %s' % (car[0] + 1, car[0], car[0] - 1), '%s, %s, %s' % (car[1] + 1, car[1], car[1] - 1))
    out += block('Pedestrian AP@0.50, 0.50, 0.50:', '7.0, 7.0, 7.0', '7.0, 7.0, 7.0')
    out += block(m.PED, '%s, %s, %s' % (ped[0] + 1, ped[0], ped[0] - 1), '%s, %s, %s' % (ped[1] + 1, ped[1], ped[1] - 1))
    if ped25:
        out += block(m.PED25, '0, %s, 0' % ped25[0], '0, %s, 0' % ped25[1])
    out.append('[INFO]  Result is save to /storage/wandb/run-x/files/eval/%s' % rdir)
    return out


def test_evaluations_read_the_moderate_column_of_each_span():
    lines = evaluation(19, 'e19', (70.0, 50.0), (40.0, 35.0)) + ['noise'] + evaluation(20, 'e20', (71.5, 51.25), (41.0, 36.0), (60.0, 55.0))
    ev = m.evaluations(lines)
    assert [e['epoch'] for e in ev] == ['19', '20']
    assert ev[1]['car'] == (71.5, 51.25) and ev[1]['ped'] == (41.0, 36.0) and ev[1]['ped25'] == (60.0, 55.0)
    assert ev[0]['ped25'] is None
    assert ev[1]['result_dir'] == '/home/koyama/data/wandb/run-x/files/eval/e20'


def test_a_span_without_its_result_line_is_not_an_evaluation():
    lines = evaluation(20, 'e20', (71.5, 51.25), (41.0, 36.0))[:-1]
    assert m.evaluations(lines) == []


def test_pick_by_name_then_by_car_value():
    ev = m.evaluations(evaluation(20, 'a', (70.0, 50.0), (40.0, 35.0)) + evaluation(20, 'b', (72.0, 52.0), (42.0, 36.0)))
    e, how = m.pick(ev, epoch=20, result_dir='/storage/wandb/run-x/files/eval/a')
    assert e['car'][0] == 70.0 and how == 'named'
    e, how = m.pick(ev, epoch=20)
    assert e['car'][0] == 72.0 and how == 'named'  # the last evaluation at that epoch
    e, how = m.pick(ev, epoch=7, recorded=70.004)
    assert e['car'][0] == 70.0 and how == 'by Car value'
    assert m.pick(ev, epoch=7, recorded=10.0) == (None, 'not found')


def test_words_two_seeds_one_seed_and_the_floor():
    assert m.word([2.5, 1.6]) == 'detected'
    assert m.word([2.5, -0.5]) == 'n.d.'                # signs differ
    assert m.word([2.5, 1.6], floor=2.4) == 'n.d.'      # under the oracle's seed spread
    assert m.word([-3.0, -2.2]) == 'detected'
    assert m.word([2.9]) == 'n.d.' and m.word([3.1]) == 'detected' and m.word([3.1], floor=4.0) == 'n.d.'
    assert m.word([None, None]) == 'not read'


def test_the_gate_withholds_pedestrian_when_car_does_not_reproduce(tmp_path):
    log = tmp_path / 'error_1_x.txt'
    log.write_text('\n'.join(evaluation(20, 'e', (71.5, 51.25), (41.0, 36.0))))
    entry = dict(target='KITTI', group='lattice', row='P', seed=666, log_files=[str(log)], eval_id={'epoch': 20})
    ok = m.read_entry(dict(entry, recorded_car_bev=71.505), {})
    assert ok['status'] == 'ok' and ok['ped'] == (41.0, 36.0)
    bad = m.read_entry(dict(entry, recorded_car_bev=71.6), {})
    assert bad['status'] == 'GATE FAILED' and bad['ped'] is None


def test_keys_and_terms_pair_by_seed_with_the_oracle_floor():
    E = [dict(target='KITTI', group='oracle', row='O', seed=666), dict(target='KITTI', group='oracle', row='O', seed=667),
         dict(target='KITTI', group='lattice', row='C1 (= R3, density per range bin)', seed=666),
         dict(target='KITTI', group='lattice', row='C1 (= R3, density per range bin)', seed=667),
         dict(target='KITTI', group='lattice', row='P', seed=666), dict(target='KITTI', group='lattice', row='P', seed=667),
         dict(target='Waymo', group='oracle', row='O2 (oracle retrained at 2 x 3)', seed=666),
         dict(target='Waymo', group='oracle', row='Waymo oracle 26398 (1 x 6; beside N->W)', seed=666),
         dict(target='KITTI', group='method', row='N->K source-only control (25743 scored on KITTI)', seed=666)]
    assert [m.key(e) for e in E] == ['O', 'O', 'C1', 'C1', 'P', 'P', 'O', 'O_1x6', 'NK_ctrl']
    ped = [(50.0, 40.0), (47.0, 38.0), (45.0, 35.0), (41.0, 33.0), (20.0, 10.0), (30.0, 20.0), None, None, None]
    rows = [dict(e, key=m.key(e), status='ok', ped=p) for e, p in zip(E, ped) if p]
    t = {lab: (per, w, f) for lab, per, w, f in m.terms(rows)['KITTI']}
    per, w, f = t['density O - C1']
    assert per == {666: (5.0, 5.0), 667: (6.0, 5.0)} and f == 3.0 and w == 'detected'
    per, w, f = t['lattice thinning C1 - P']
    assert per == {666: (25.0, 25.0), 667: (11.0, 13.0)} and w == 'detected'
    assert 'lattice L - P' not in t  # no L row


def test_rule_a_regimes_are_recognised():
    for regime in ('rule_A', 'AdaBN + rule_A', 'rule_A (cone)'):
        e = dict(target='Pandar64', regime=regime, result_pkl='/nonexistent/result.pkl')
        assert m.read_entry(e, {})['status'] == 'no result.pkl'


def test_result_dirs_match_across_container_prefixes():
    ev = m.evaluations(evaluation(115, 'a/b/c/d/epoch_115/val/fs34_OP', (81.0, 69.0), (40.0, 35.0)))
    ev[0]['result_dir'] = '/root/ST3D/output/x/a/b/c/d/epoch_115/val/fs34_OP'
    e, how = m.pick(ev, epoch='115', result_dir='/home/koyama/code/ST3D/output/x/a/b/c/d/epoch_115/val/fs34_OP')
    assert e is not None and how == 'named'


def test_gt_capture_accepts_positional_and_keyword_calls():
    import types

    def official(gt_annos, dt_annos, current_classes, PR_detail_dict=None):
        return 'scored', {}
    ke = types.SimpleNamespace(get_official_eval_result=official)
    assert m.capture_official_gt(ke, lambda: ke.get_official_eval_result(['g'], ['d'], ['Car'])) == ['g']  # KITTI
    # Lyft / nuScenes / PandaSet / Waymo call by keyword; the first version's capture raised TypeError here (job 37677)
    assert m.capture_official_gt(ke, lambda: ke.get_official_eval_result(
        gt_annos=['g2'], dt_annos=['d'], current_classes=['Car'])) == ['g2']
    assert ke.get_official_eval_result is official


def test_one_failed_capture_is_recorded_not_raised(tmp_path, monkeypatch):
    log = tmp_path / 'error_1_x.txt'
    log.write_text('[INFO]  cfg_file                 cfgs/x.yaml\n')

    def boom(*a):
        raise TypeError('missing classes')
    monkeypatch.setattr(m, 'capture_gt', boom)
    e = dict(target='Lyft-40', group='oracle', row='O', seed=666, log_files=[str(log)], result_pkl='r.pkl')
    out = m.gt_counts([e], [], official=None)
    assert out['Lyft-40']['how'].startswith('capture failed')
