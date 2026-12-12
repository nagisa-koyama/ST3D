import json
import os
import sys

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import pcseg_xtask_read as X  # noqa: E402


def test_each_pair_of_directions_has_its_declared_category():
    assert X.category('unreadable', 'unreadable') == 'neither readable'
    assert X.category('cost', 'unreadable') == 'detection only (costs)'
    assert X.category('gain', 'unreadable') == 'detection only (helps)'
    assert X.category('unreadable', 'cost') == 'segmentation only (costs)'
    assert X.category('cost', 'cost') == 'both (costs)'
    assert X.category('gain', 'gain') == 'both (helps)'
    assert X.category('cost', 'gain').startswith('both, opposite directions')


def test_a_detection_term_is_read_from_two_ap_either_way():
    assert X.direction(2.0, abs(2.0) >= X.BAR) == 'cost'
    assert X.direction(-2.0, abs(-2.0) >= X.BAR) == 'gain'
    assert X.direction(1.99, abs(1.99) >= X.BAR) == 'unreadable'
    assert X.direction(5.0, False) == 'unreadable'      # a segmentation term the S3 rule does not read


def _seg(mean, readable):
    one = {'values': [mean] * 3, 'mean': mean, 'share': 0.1, 'summary': {'readable': readable}}
    return {'terms': {'term_' + t: {'car': dict(one), 'pedestrian': dict(one)} for t in X.TERMS}}


def _ap(**over):
    """BEV AP per row (Car, Pedestrian); every arm equal to its reference unless overridden."""
    base = {'R_gt': 80.0, 'a1': 80.0, 'a2': 80.0, 'b0': 79.0, 'b1': 79.0, 'R_64': 85.0, 'a3': 85.0, 'a4': 85.0,
            'R_64_cross': 70.0, 'R_gt_cross': 78.0}
    base.update(over)
    return {k: {'Car': v, 'Pedestrian': v - 30} for k, v in base.items()}


def test_terms_use_their_own_reference_and_the_gap_of_their_direction():
    out = X.read_terms(_ap(a1=75.0, b1=76.0, a3=82.0), _seg(3.0, True))
    assert out['gaps']['P_s->P_f']['Car'] == 10.0      # R_gt on PandarGT minus R_64 on PandarGT
    assert out['gaps']['P_f->P_s']['Car'] == 7.0       # R_64 on Pandar64 minus R_gt on Pandar64
    assert out['render_loss']['Car'] == 1.0            # R_gt - b0
    t = out['terms']
    assert t['a1']['Car']['detection']['term'] == 5.0 and t['a1']['Car']['detection']['share'] == 0.5
    assert t['b1']['Car']['detection']['term'] == 3.0  # against b0, not R_gt
    assert t['a3']['Car']['detection']['term'] == 3.0 and abs(t['a3']['Car']['detection']['share'] - 3 / 7) < 1e-12
    assert t['a2']['Car']['category'] == 'segmentation only (costs)'
    assert t['a1']['Car']['category'] == 'both (costs)'


def test_an_unreadable_segmentation_term_is_never_called_no_effect():
    out = X.read_terms(_ap(a4=88.0), _seg(1.0, False))
    assert out['terms']['a4']['Car']['category'] == 'detection only (helps)'
    assert out['terms']['a1']['Car']['category'] == 'neither readable'


def test_the_labelled_frames_are_a_subset_in_order():
    s = X.frame_subsets(['001', '002', '001', '003'], {'001', '003'})
    assert s == {'labelled': [0, 2, 3], 'all': [0, 1, 2, 3]}


def test_predictions_out_of_order_are_refused():
    gts = [{'frame_idx': 0}, {'frame_idx': 1}]
    X.check_order([{'frame_id': 0}, {'frame_id': 1}], gts, 'ok')
    with pytest.raises(ValueError):
        X.check_order([{'frame_id': 1}, {'frame_id': 0}], gts, 'swapped')
    with pytest.raises(ValueError):
        X.check_order([{'frame_id': 0}], gts, 'short')


def _row(tmp_path, cfg, epochs=X.EPOCHS, evals=(X.EPOCHS,)):
    files = tmp_path / 'files'
    files.mkdir()
    (files / (cfg + '.yaml')).write_text('')
    for e in evals:
        (files / 'eval' / ('epoch_%d' % e)).mkdir(parents=True)
        (files / 'eval' / ('epoch_%d' % e) / 'result.pkl').write_text('')
    (files / 'train_summary.json').write_text(json.dumps({'epochs': [{}] * epochs, 'train_s': 3600, 'gpus': 1}))
    return str(files)


def test_a_row_must_be_its_own_config_at_epoch_115(tmp_path):
    files = _row(tmp_path, 'p1x-gt-a1-density')
    assert X.check_row('a1', files)[0].endswith('epoch_115/result.pkl')
    with pytest.raises(RuntimeError):
        X.check_row('a2', files)                        # another row's run directory


@pytest.mark.parametrize('kw', [{'epochs': 114}, {'evals': (110,)}, {'evals': (110, 115)}])
def test_an_unfinished_row_is_refused(tmp_path, kw):
    with pytest.raises(RuntimeError):
        X.check_row('R_gt', _row(tmp_path, 'p1x-gt', **kw))


def _arm(tmp_path, **over):
    info = {'arm': 'target', 'cfg': 'p1x-gt-on-64', 'device': 0, 'epoch': 115, 'subset': False,
            'ckpt': '/storage/wandb/run-x/files/ckpt/checkpoint_epoch_115.pth'}
    info.update(over)
    (tmp_path / 'target').mkdir(exist_ok=True)
    (tmp_path / 'target' / 'arm.json').write_text(json.dumps(info))
    return str(tmp_path)


def test_a_cross_evaluation_must_be_the_reference_checkpoint_on_the_other_val(tmp_path):
    files = '/home/koyama/data/wandb/run-x/files'
    assert X.check_eval(_arm(tmp_path), 'p1x-gt-on-64', 0, files).endswith('target/result.pkl')
    for bad in ({'device': 1}, {'subset': True}, {'epoch': 110}, {'cfg': 'p1x-gt'},
                {'ckpt': '/storage/wandb/run-y/files/ckpt/checkpoint_epoch_115.pth'}):
        with pytest.raises(RuntimeError):
            X.check_eval(_arm(tmp_path, **bad), 'p1x-gt-on-64', 0, files)


def test_every_term_has_a_segmentation_twin_in_the_step_1_output():
    path = '/home/koyama/data/pcseg/xtask/seg_class_terms_v1.json'
    if not os.path.exists(path):
        pytest.skip('step 1 output not on this machine')
    seg = json.load(open(path))
    for t in X.TERMS:
        for c in X.CLASSES.values():
            assert 'readable' in seg['terms']['term_' + t][c]['summary']
