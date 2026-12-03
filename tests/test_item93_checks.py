"""Item 93's config checks (tools/analysis/item93_checks.py; experiments_md 20261003_05 §5 item 93): the parts that need no
config file. Run from the repo root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item93_checks as m  # noqa: E402


def test_swap_and_bookkeeping_are_allowed_everything_else_fails():
    old = ['cfg.A.B: 1', 'cfg.TAG: x', 'cfg._BASE_CONFIG_: a.yaml', 'cfg.DATA_CONFIG.X: 3']
    new = ['cfg.A.B: 1', 'cfg.TAG: y', 'cfg._BASE_CONFIG_: b.yaml', 'cfg.DATA_CONFIG.X: 3',
           'cfg.MODEL.NORM_SWAP.TYPE: layer', 'cfg.DATA_CONFIG_TAR._BASE_CONFIG_: k.yaml']
    ok, bad = m.classify(new, old, ())
    assert bad == [] and len(ok) == 6                    # 4 new-only, 2 old-only lines
    ok, bad = m.classify(new + ['cfg.OPTIMIZATION.NUM_EPOCHS: 21'], old + ['cfg.OPTIMIZATION.NUM_EPOCHS: 20'], ())
    assert [x for _, x in bad] == ['cfg.OPTIMIZATION.NUM_EPOCHS: 21', 'cfg.OPTIMIZATION.NUM_EPOCHS: 20']


def test_row_exceptions_apply_only_to_their_keys():
    old = ['cfg.MODEL.VFE.NAME: GBlobsVFE', 'cfg.SELF_TRAIN.SCORE_THRESH: [0.1]', 'cfg.SELF_TRAIN.DSNORM: True']
    new = ['cfg.MODEL.VFE.NAME: MeanVFE', 'cfg.SELF_TRAIN.SCORE_THRESH: [0.2]']
    _, bad = m.classify(new, old, m.CUTS + ('cfg.MODEL.VFE.',))
    assert [x for _, x in bad] == ['cfg.SELF_TRAIN.DSNORM: True']           # DSNorm is the L->N row's exception only
    _, bad = m.classify(new, old, m.ROWS['s_l2n'][2])
    assert [x for _, x in bad] == ['cfg.MODEL.VFE.NAME: MeanVFE', 'cfg.MODEL.VFE.NAME: GBlobsVFE']
    # a key that merely starts like an allowed prefix's parent is not allowed
    _, bad = m.classify(['cfg.SELF_TRAIN.SCORE_THRESHOLD_X: 1'], [], m.CUTS)
    assert len(bad) == 1


def test_swap_must_be_layer_in_student_and_teacher():
    t = ['cfg.MODEL.NORM_SWAP.TYPE: layer']
    assert m.swap_problems(t, student=False) == []
    assert m.swap_problems(t, student=True) == ['SELF_TRAIN.MODEL_TEACHER.NORM_SWAP.TYPE is not layer']
    assert m.swap_problems(['cfg.MODEL.NORM_SWAP.TYPE: group'], student=False)[0] == 'MODEL.NORM_SWAP.TYPE is not layer'
    extra = t + ['cfg.SELF_TRAIN.MODEL_TEACHER.NORM_SWAP.TYPE: layer', 'cfg.MODEL.NORM_SWAP.MAX_GROUPS: 32']
    assert m.swap_problems(extra, student=True) == ['NORM_SWAP carries keys other than TYPE: layer']


def test_every_student_declares_the_cut_lines_and_every_row_a_config():
    for name, (path, job, extra, student) in m.ROWS.items():
        assert path.startswith(m.D) and isinstance(job, int)
        assert student == name.startswith('s_')
        assert (set(m.CUTS) <= set(extra)) == student
