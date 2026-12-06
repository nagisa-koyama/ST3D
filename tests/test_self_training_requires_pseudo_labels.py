"""A SELF_TRAIN config must set USE_PSEUDO_LABEL on its target, or it dies minutes in.

Job 25933 (the Lyft foreground row) reached the training loop and raised:

    train_st_utils.py:138  pos_pseudo_bbox = target_batch['pos_ps_bbox'].mean(dim=0)
    KeyError: 'pos_ps_bbox'

`pos_ps_bbox` and `ign_ps_bbox` are set only by `DatasetTemplate.fill_pseudo_labels`, which each
dataset's `__getitem__` calls only when `USE_PSEUDO_LABEL` is set AND self.training. Without the
key the target yields its REAL labels (which self-training must not use) and no counters, and
`train_one_epoch_st` reads those counters every iteration.

All FOUR da-ieee-access foreground rows declared SELF_TRAIN and none declared USE_PSEUDO_LABEL, so
none of them could ever have run - including the single-source PandaSet one that earlier looked
fine because it passed an unrelated arity check. The MIRU2025 self-training configs, which did run,
all carry it.

This test is static: reaching fill_pseudo_labels for real needs saved pseudo-labels on disk, which
only exist after a generation pass on a GPU.
"""
import os
import re
from pathlib import Path

import pytest

FAMILY = Path(__file__).resolve().parent.parent / 'tools' / 'cfgs' / 'da-ieee-access'
TOOLS = FAMILY.parent.parent


def _resolved(path):
    """The config as train.py sees it: `_BASE_CONFIG_` chains expanded. A child that inherits its
    DATA_CONFIG_TAR from a base (centerpoint-foreground-v2-lyft2nuscenes, 2026-09-27) has no such
    key in its raw text, and testing the text instead of the resolved config failed on it.

    Loaded FROM tools/, whatever directory pytest was started in. `_BASE_CONFIG_` paths are
    relative to tools/ (train.py is always run there), and this helper used to hand the loader a
    tools/-relative path without changing directory - so the file passed from `tools/` and failed
    27 of its 35 cases with FileNotFoundError from the repo root, which is the invocation AGENTS.md
    documents. Same fixture logic as test_config_real_configs.in_tools_dir, inlined because the
    parametrize lists are built at import time."""
    from easydict import EasyDict            # the repo import path is set up further down
    from pcdet.config import cfg_from_yaml_file
    prev = os.getcwd()
    os.chdir(TOOLS)
    try:
        return cfg_from_yaml_file(str(path.relative_to(TOOLS)), EasyDict())
    finally:
        os.chdir(prev)


def _self_training_configs():
    out = []
    for path in sorted(FAMILY.glob('centerpoint-*.yaml')):
        text = path.read_text(encoding='utf-8')
        if re.search(r'^SELF_TRAIN:', text, re.M):
            out.append(path)
    return out


def test_the_family_has_self_training_rows_to_check():
    """Guard against the glob silently matching nothing and the suite passing vacuously."""
    assert _self_training_configs(), 'no SELF_TRAIN configs found - has the family moved?'


@pytest.mark.parametrize('path', _self_training_configs(), ids=lambda p: p.stem)
def test_target_declares_use_pseudo_label(path):
    cfg = _resolved(path)
    tar = cfg.get('DATA_CONFIG_TAR')
    assert tar is not None, f'{path.name}: SELF_TRAIN with no DATA_CONFIG_TAR'
    assert tar.get('USE_PSEUDO_LABEL') is True, (
        f'{path.name}: SELF_TRAIN is set but DATA_CONFIG_TAR lacks USE_PSEUDO_LABEL: True, so '
        f'fill_pseudo_labels never runs and train_one_epoch_st raises KeyError on pos_ps_bbox'
    )


@pytest.mark.parametrize('path', _self_training_configs(), ids=lambda p: p.stem)
def test_target_does_not_also_ask_for_motion_compensation(path):
    """The two are mutually exclusive, and the loader raises rather than silently choosing.

    GT_BOXES_MOTION_COMPENSATION consumes gt_boxes. On a USE_PSEUDO_LABEL dataset those are the
    target's REAL labels - the ones the method may not see - so motion_compensation.py refuses the
    combination. Adding USE_PSEUDO_LABEL to a target that already asked for compensation would turn
    a silent problem into a hard failure at startup, so pin that it does not happen.
    """
    cfg = _resolved(path)
    tar = cfg['DATA_CONFIG_TAR']
    assert not tar.get('GT_BOXES_MOTION_COMPENSATION', False), (
        f'{path.name}: target asks for both USE_PSEUDO_LABEL and GT_BOXES_MOTION_COMPENSATION; '
        f'the loader raises on that combination - compensation belongs on the labelled source'
    )


# --- the runtime guard ---------------------------------------------------------------------

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from easydict import EasyDict  # noqa: E402
from pcdet.datasets import assert_target_labels_are_not_used  # noqa: E402


def _cfg(self_train=False, pseudo=False, unsupervised=False, has_target=True):
    c = {}
    if has_target:
        tar = {}
        if pseudo:
            tar['USE_PSEUDO_LABEL'] = True
        if unsupervised:
            tar['UNSUPERVISED'] = True
        c['DATA_CONFIG_TAR'] = tar
    if self_train:
        c['SELF_TRAIN'] = {'TAR': {'LOSS_WEIGHT': 1.0}}
    return EasyDict(c)


def test_self_training_without_pseudo_labels_is_refused():
    """The exact shape of job 25933 - and the dangerous part is what it would have done if the
    missing counter had been optional: trained on the target's real labels and reported it as UDA."""
    with pytest.raises(AssertionError, match='USE_PSEUDO_LABEL'):
        assert_target_labels_are_not_used(_cfg(self_train=True), True)


def test_self_training_with_pseudo_labels_is_allowed():
    assert_target_labels_are_not_used(_cfg(self_train=True, pseudo=True), True)


def test_trained_target_with_neither_flag_is_refused():
    """A DANN/UADA3D target with no flag: its GT reaches the augmentor and the optimiser."""
    with pytest.raises(AssertionError, match='UNSUPERVISED'):
        assert_target_labels_are_not_used(_cfg(), True)


def test_unsupervised_target_is_allowed():
    assert_target_labels_are_not_used(_cfg(unsupervised=True), True)


def test_both_flags_together_are_refused():
    """They are different mechanisms and UNSUPERVISED would suppress the pseudo-label path."""
    with pytest.raises(ValueError, match='both'):
        assert_target_labels_are_not_used(_cfg(self_train=True, pseudo=True, unsupervised=True), True)


def test_source_only_config_with_no_target_is_untouched():
    """DATA_CONFIG_TAR is eval-only for the source-only family; it is never trained on."""
    assert_target_labels_are_not_used(_cfg(has_target=False), True)


@pytest.mark.parametrize('path', _self_training_configs(), ids=lambda p: p.stem)
def test_every_real_self_training_config_passes_the_guard(path):
    cfg = _resolved(path)
    assert_target_labels_are_not_used(cfg, True)


def test_source_only_eval_target_is_not_refused():
    """A source-only row declares DATA_CONFIG_TAR as an EVALUATION target only. Reading its real
    labels there is the point, so the guard must not fire when nothing trains on it."""
    assert_target_labels_are_not_used(_cfg(), False)


# --- PL-GT: the one sanctioned analysis bypass (experiments_md 20261027_05) ----------------------------------------
# DATA_CONFIG_TAR.ANALYSIS_TARGET_GT_AS_PSEUDO_LABELS names a frozen file of the TARGET's ground truth written as
# pseudo-labels. The guard accepts it with an "ANALYSIS ROW" line; it must not weaken the guard for any config
# without the key, and the key itself must not switch the pseudo-label checks off.

from pcdet.utils import common_utils  # noqa: E402

PLGT = FAMILY / 'centerpoint-gblobs-accum-legaldepth-plgt-nuscenes2waymo.yaml'
PLGT_BASE = FAMILY / 'centerpoint-gblobs-accum-legaldepth-st3d-nuscenes2waymo.yaml'


def _with_key(c, value='/home/koyama/data/plgt/x.pkl'):
    c.DATA_CONFIG_TAR[common_utils.ANALYSIS_TARGET_GT_KEY] = value
    return c


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg, *a):
        self.lines.append(('info', msg % a if a else msg))

    def warning(self, msg, *a):
        self.lines.append(('warning', msg % a if a else msg))


def test_plgt_key_is_accepted_and_says_analysis_row():
    log = _Log()
    assert_target_labels_are_not_used(_with_key(_cfg(self_train=True, pseudo=True)), True, log)
    assert any(lvl == 'warning' and 'ANALYSIS ROW: target labels used as training targets' in m for lvl, m in log.lines)


def test_without_the_key_no_analysis_line_and_the_old_policy_line():
    log = _Log()
    assert_target_labels_are_not_used(_cfg(self_train=True, pseudo=True), True, log)
    assert log.lines == [('info', 'target label policy: pseudo-labels')]


@pytest.mark.parametrize('kwargs, err', [
    (dict(self_train=True), 'USE_PSEUDO_LABEL'),                                  # job 25933's shape
    (dict(), 'UNSUPERVISED'),                                                     # a trained target with no flag
])
def test_without_the_key_the_guard_still_refuses(kwargs, err):
    c = _cfg(**kwargs)
    assert common_utils.ANALYSIS_TARGET_GT_KEY not in c.DATA_CONFIG_TAR
    with pytest.raises(AssertionError, match=err):
        assert_target_labels_are_not_used(c, True)


def test_the_key_does_not_switch_off_the_pseudo_label_check():
    with pytest.raises(AssertionError, match='USE_PSEUDO_LABEL'):
        assert_target_labels_are_not_used(_with_key(_cfg(self_train=True)), True)


def test_the_key_needs_a_self_training_row():
    with pytest.raises(AssertionError, match='SELF_TRAIN'):
        assert_target_labels_are_not_used(_with_key(_cfg(pseudo=True)), True)


def test_the_key_refuses_unsupervised():
    with pytest.raises(AssertionError, match='UNSUPERVISED'):
        assert_target_labels_are_not_used(_with_key(_cfg(self_train=True, pseudo=True, unsupervised=True)), True)


def test_an_empty_key_is_absent():
    """An empty value must not count as the analysis bypass: the normal checks run."""
    with pytest.raises(AssertionError, match='USE_PSEUDO_LABEL'):
        assert_target_labels_are_not_used(_with_key(_cfg(self_train=True), value=''), True)


def test_only_the_plgt_config_carries_the_key_raw_text():
    """No other config in the repo names the key (raw text, every family)."""
    hits = sorted(p.relative_to(TOOLS / 'cfgs').as_posix() for p in (TOOLS / 'cfgs').rglob('*.yaml')
                  if common_utils.ANALYSIS_TARGET_GT_KEY in p.read_text(encoding='utf-8', errors='ignore'))
    # item 106's X (PL-GT) analysis leaf on the A4 run (experiments_md 20261003_05 §5 item 106; tests/test_item106_prep.py);
    # the seed-667 leaf joins this list when it is written
    item106 = ['da-ieee-access-analysis/item106/centerpoint-item106-plgt-s%d.yaml' % s for s in (666,)]
    assert hits == sorted(['da-ieee-access/' + PLGT.name] + item106), hits


@pytest.mark.parametrize('path', _self_training_configs(), ids=lambda p: p.stem)
def test_only_the_plgt_config_carries_the_key_resolved(path):
    """Also through _BASE_CONFIG_: a config built on the PL-GT one would inherit the key silently."""
    has = bool(_resolved(path).DATA_CONFIG_TAR.get(common_utils.ANALYSIS_TARGET_GT_KEY, None))
    assert has == (path.name == PLGT.name), path.name


def _plain(d):
    if isinstance(d, dict):
        return {k: _plain(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_plain(v) for v in d]
    return d


def test_plgt_config_is_27704s_config_plus_the_key():
    """The design's ONE change: the resolved PL-GT config equals 27704's resolved config except the key."""
    a, b = _plain(_resolved(PLGT)), _plain(_resolved(PLGT_BASE))
    a.pop('_BASE_CONFIG_', None)
    b.pop('_BASE_CONFIG_', None)
    key = a['DATA_CONFIG_TAR'].pop(common_utils.ANALYSIS_TARGET_GT_KEY)
    assert key.startswith('/home/koyama/data/') and key.endswith('.pkl')
    assert a == b
