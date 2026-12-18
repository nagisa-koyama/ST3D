import json
import math
import os
import sys

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import pcseg_xtask_joint_read as J  # noqa: E402


def test_a_change_is_read_from_two_points_either_way():
    assert J.change(2.0) == 'larger under joint training'
    assert J.change(-2.0) == 'smaller under joint training'
    assert J.change(1.99) == J.change(-1.99) == 'no change shown'


def _vals(classes, **over):
    """Score per row and class; every arm equal to its reference unless overridden."""
    base = {'R_gt': 80.0, 'a1': 80.0, 'a2': 80.0, 'b0': 79.0, 'b1': 79.0, 'R_64': 85.0, 'a3': 85.0, 'a4': 85.0,
            'R_64_cross': 70.0, 'R_gt_cross': 78.0}
    base.update(over)
    return {k: {c: v for c in classes} for k, v in base.items()}


def test_terms_changes_categories_and_own_effects():
    det = {'D': _vals(J.READ, a1=77.0, b1=76.0), 'J': _vals(J.READ, a1=72.0, b1=76.5, a3=84.0)}
    seg = {'S': _vals(J.SEG, a2=75.0), 'J': _vals(J.SEG, a2=79.0, R_64=86.0)}
    out = J.read(det, seg)
    t = out['terms']
    a1 = t['a1']['Car']['detection']
    assert (a1['single'], a1['joint'], a1['delta'], a1['change']) == (3.0, 8.0, 5.0, 'larger under joint training')
    assert a1['joint_share'] == 8.0 / 10.0                         # J's gap: R_gt - R_64 on PandarGT
    b1 = t['b1']['Car']['detection']                                 # against b0, not R_gt
    assert (b1['single'], b1['joint'], b1['change']) == (3.0, 2.5, 'no change shown')
    a2 = t['a2']['Pedestrian']['segmentation']
    assert (a2['single'], a2['joint'], a2['change']) == (5.0, 1.0, 'smaller under joint training')
    a3 = t['a3']['Car']
    assert a3['segmentation']['joint'] == 1.0 and a3['detection']['joint'] == 1.0    # J's R_64 seg moved, a3's did not
    assert t['a1']['Car']['categories'] == {'single (D, S)': 'detection only (costs)',
                                             'joint (J)': 'detection only (costs)'}
    assert t['a2']['Car']['categories'] == {'single (D, S)': 'segmentation only (costs)',
                                             'joint (J)': 'neither readable'}
    assert 'detection' not in t['a1']['mean'] and 'categories' not in t['a1']['mean']
    assert out['own_effect']['a1']['detection']['Car'] == -5.0 and out['own_effect']['R_64']['segmentation']['mean'] == 1.0
    assert out['gaps']['detection']['D']['P_f->P_s']['Car'] == 7.0 and set(out['gaps']['segmentation']) == {'S', 'J'}


def _metrics(path, points=100, car=0.5):
    m = {'seg_cone/points': points, 'seg_cone/miou': 0.4, 'seg_cone/iou/car': car, 'seg_cone/iou/pedestrian': 0.3}
    path.write_text(json.dumps(m))
    return str(path)


def test_segmentation_scores_are_points_and_an_empty_score_is_refused(tmp_path):
    s = J.seg_scores(_metrics(tmp_path / 'm.json'))
    assert s == {'Car': 50.0, 'Pedestrian': 30.0, 'mean': 40.0}
    with pytest.raises(RuntimeError):
        J.seg_scores(_metrics(tmp_path / 'm.json', points=0))       # the DDP defect of 20261211_01 §8
    with pytest.raises(RuntimeError):
        J.seg_scores(_metrics(tmp_path / 'm.json', car=math.nan))


def _row(tmp_path, cfg, epochs=J.EPOCHS, evals=(J.EPOCHS,), pkl=True):
    files = tmp_path / 'files'
    files.mkdir()
    (files / (cfg + '.yaml')).write_text('')
    for e in evals:
        d = files / 'eval' / ('epoch_%d' % e)
        d.mkdir(parents=True)
        _metrics(d / 'metrics.json')
        if pkl:
            (d / 'result.pkl').write_text('')
    (files / 'train_summary.json').write_text(json.dumps({'epochs': [{}] * epochs, 'train_s': 3600, 'gpus': 1}))
    return str(files)


def test_a_row_must_be_its_own_config_of_its_own_group(tmp_path):
    files = _row(tmp_path, 'p1x-gt-b1-lines-joint')
    assert J.check_row('J', 'b1', files)[0].endswith('epoch_115')
    for g, r in (('S', 'b1'), ('J', 'b0')):
        with pytest.raises(RuntimeError):
            J.check_row(g, r, files)


def test_a_segmentation_only_row_needs_no_boxes_but_a_joint_row_does(tmp_path):
    (tmp_path / 's').mkdir()
    (tmp_path / 'j').mkdir()
    assert J.check_row('S', 'a3', _row(tmp_path / 's', 'p1x-64-a3-cone-segonly', pkl=False))
    with pytest.raises(RuntimeError):
        J.check_row('J', 'a3', _row(tmp_path / 'j', 'p1x-64-a3-cone-joint', pkl=False))


@pytest.mark.parametrize('kw', [{'epochs': 114}, {'evals': (110,)}, {'evals': (110, 115)}])
def test_an_unfinished_row_is_refused(tmp_path, kw):
    with pytest.raises(RuntimeError):
        J.check_row('S', 'R_gt', _row(tmp_path, 'p1x-gt-segonly', **kw))


def test_a_cross_evaluation_must_be_the_reference_checkpoint_on_the_other_val(tmp_path):
    info = {'arm': 'target', 'cfg': 'p1x-gt-segonly-on-64', 'device': 0, 'epoch': 115, 'subset': False,
            'ckpt': '/storage/wandb/run-x/files/ckpt/checkpoint_epoch_115.pth'}
    files = '/home/koyama/data/wandb/run-x/files'

    def arm(**over):
        (tmp_path / 'target').mkdir(exist_ok=True)
        (tmp_path / 'target' / 'arm.json').write_text(json.dumps(dict(info, **over)))
        return str(tmp_path)
    assert J.check_eval(arm(), J.CROSS[('S', 'R_gt')], 0, files).endswith('target')
    for bad in ({'device': 1}, {'cfg': 'p1x-gt-joint-on-64'}, {'epoch': 1},
                {'ckpt': '/storage/wandb/run-y/files/ckpt/checkpoint_epoch_115.pth'}):
        with pytest.raises(RuntimeError):
            J.check_eval(arm(**bad), J.CROSS[('S', 'R_gt')], 0, files)


def test_every_config_the_reading_names_exists():
    for g in J.GROUPS:
        for r in J.X.ROWS:
            assert os.path.exists(os.path.join(TOOLS, 'cfgs/pcseg/xtask/%s.yaml' % J.cfg_name(g, r)))
    for name in J.CROSS.values():
        assert os.path.exists(os.path.join(TOOLS, 'cfgs/pcseg/xtask/%s.yaml' % name))


def _job(tmp_path, job, runs, trained, finished=True):
    """A job's logs naming W&B `runs`; only the runs in `trained` wrote a training summary."""
    logs, root = tmp_path / 'logs', tmp_path / 'wandb'
    logs.mkdir(exist_ok=True)
    text = ''.join('wandb: Run data is saved locally in /storage/wandb/%s\n' % r for r in runs)
    (logs / ('output_%s_xj.txt' % job)).write_text(text)
    (logs / ('error_%s_xj.txt' % job)).write_text('pcseg multi-task finished\n' if finished else '')
    for r in runs:
        (root / r / 'files').mkdir(parents=True, exist_ok=True)
        if r in trained:
            (root / r / 'files' / 'train_summary.json').write_text('{}')
    return str(logs), str(root)


def test_a_reference_rows_job_resolves_to_its_training_run(tmp_path):
    # The submitter evaluates a reference row in its own job, so its log names three W&B runs (40360). X.run_dir,
    # which the reader used, refused such a job: the reading job would have stopped at the first reference row.
    runs = ['run-20261217_132514-rp6optmt', 'run-20261217_224542-3psiohm5', 'run-20261217_224653-o20ikbbh']
    logs, root = _job(tmp_path, 40360, runs, trained=runs[:1])
    with pytest.raises(RuntimeError):
        J.X.run_dir(40360, logs)
    assert J.train_run_dir(40360, logs, root) == os.path.join(root, runs[0], 'files')
    logs, root = _job(tmp_path, 40361, ['run-20261217_132515-yzujkox3'], trained=['run-20261217_132515-yzujkox3'])
    assert J.train_run_dir(40361, logs, root).endswith('yzujkox3/files')


@pytest.mark.parametrize('trained,finished', [((), True), (('run-1-a', 'run-1-b'), True), (('run-1-a',), False)])
def test_a_job_without_exactly_one_finished_training_run_is_refused(tmp_path, trained, finished):
    logs, root = _job(tmp_path, 1, ['run-1-a', 'run-1-b'], trained, finished)
    with pytest.raises(RuntimeError):
        J.train_run_dir(1, logs, root)


def _all_rows():
    return [(g, r) for g in J.GROUPS for r in J.X.ROWS]


def test_only_a_lost_reference_may_go_without_its_evaluations():
    every = sorted(J.CROSS)
    J.check_args(_all_rows(), every, [])
    J.check_args(_all_rows(), [x for x in every if x != ('J', 'R_64')], [('J', 'R_64')])
    for evals, lost in ((every[1:], []),                                       # an evaluation pair missing
                        (every, [('J', 'R_64')]),                              # lost but evaluated
                        ([x for x in every if x != ('J', 'a4')], [('J', 'a4')]),   # not a reference
                        ([x for x in every if x != ('J', 'R_64')], [('J', 'R_64')] * 2)):
        with pytest.raises(SystemExit):
            J.check_args(_all_rows(), evals, lost)
    with pytest.raises(SystemExit):
        J.check_args(_all_rows()[1:], every, [])


def test_a_lost_reference_empties_only_the_gap_it_measures():
    det = {'D': _vals(J.READ, a1=77.0, a4=83.0), 'J': _vals(J.READ, a1=72.0, a4=82.0)}
    seg = {'S': _vals(J.SEG), 'J': _vals(J.SEG, a4=84.0)}
    for m in (det['J'], seg['J']):
        del m['R_64_cross']                                            # J R_64's checkpoint was lost
    out = J.read(det, seg)
    for task in ('detection', 'segmentation'):
        assert set(out['gaps'][task]['J']['P_s->P_f'].values()) == {None}     # R_gt - R_64 on PandarGT
        assert None not in out['gaps'][task]['J']['P_f->P_s'].values()
    assert out['gaps']['detection']['D']['P_s->P_f']['Car'] == 10.0
    a1 = out['terms']['a1']['Car']['detection']
    assert (a1['joint'], a1['delta'], a1['joint_share']) == (8.0, 5.0, None)
    a4 = out['terms']['a4']['Car']
    assert (a4['detection']['single'], a4['detection']['joint']) == (2.0, 3.0)        # R_64's in-run score is read
    assert a4['detection']['joint_share'] == 3.0 / 7.0 and a4['segmentation']['joint'] == 1.0
