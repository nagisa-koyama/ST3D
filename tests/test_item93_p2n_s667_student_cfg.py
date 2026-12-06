"""Item 93, P_s->N seed 667: the student-config helper (tools/analysis/item93_p2n_s667_student_cfg.py; experiments_md
20261003_05 §5 item 93). Run from the repo root inside the container."""
import sys
from pathlib import Path

import pytest
import yaml
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item93_p2n_s667_student_cfg as m  # noqa: E402

APPLY_666 = """rule B SCORE_THRESH (after rule A step 6): [0.201, 0.33, 0.48] | raised to NEG: ['Car']
rule A NEG_THRESH: [0.201, 0.218, 0.224]
config lines:  SCORE_THRESH: [0.201, 0.33, 0.48]   NEG_THRESH: [0.201, 0.218, 0.224]
teacher pass: 28130 frames, 170.2 boxes per frame at the floor; frames at the rank cap (500): 0
"""


def test_parse_apply_reads_the_config_lines_and_the_raised_classes():
    score, neg, raised = m.parse_apply(APPLY_666)
    assert score == [0.201, 0.33, 0.48] and neg == [0.201, 0.218, 0.224] and raised == ['Car']
    with pytest.raises(ValueError):
        m.parse_apply(APPLY_666.replace('config lines:', 'lines:'))
    with pytest.raises(ValueError):
        m.parse_apply(APPLY_666.replace('[0.201, 0.33, 0.48]   NEG', '[0.201, 0.33]   NEG'))


def test_rendered_config_equals_the_seed_666_file_but_the_cut_lines():
    """The template, filled with seed 666's cuts, is the seed-666 student file key for key (comments aside)."""
    old = yaml.safe_load(open(TOOLS / m.SEED666))
    new = yaml.safe_load(m.render([0.201, 0.33, 0.48], [0.201, 0.218, 0.224]))
    assert new == old
    other = yaml.safe_load(m.render([0.25, 0.3, 0.5], [0.2, 0.21, 0.22]))
    assert other['SELF_TRAIN']['SCORE_THRESH'] == [0.25, 0.3, 0.5] and other['SELF_TRAIN']['NEG_THRESH'] == [0.2, 0.21, 0.22]
    other['SELF_TRAIN']['SCORE_THRESH'] = old['SELF_TRAIN']['SCORE_THRESH']
    other['SELF_TRAIN']['NEG_THRESH'] = old['SELF_TRAIN']['NEG_THRESH']
    assert other == old
    assert 'CUTS PENDING' not in m.render([0.2] * 3, [0.1] * 3)


def test_only_tag_and_the_two_cut_lines_may_differ():
    old = ['cfg.TAG: a', 'cfg.SELF_TRAIN.SCORE_THRESH: [0.1]', 'cfg.SELF_TRAIN.NEG_THRESH: [0.1]',
           'cfg.MODEL.NORM_SWAP.TYPE: layer', 'cfg._BASE_CONFIG_: x.yaml', 'cfg.EXP_GROUP_PATH: g']
    new = ['cfg.TAG: b', 'cfg.SELF_TRAIN.SCORE_THRESH: [0.2]', 'cfg.SELF_TRAIN.NEG_THRESH: [0.2]',
           'cfg.MODEL.NORM_SWAP.TYPE: layer', 'cfg._BASE_CONFIG_: x.yaml', 'cfg.EXP_GROUP_PATH: g']
    ok, bad = m.classify(new, old)
    assert bad == [] and len(ok) == 6
    # stricter than item93_checks: the swap, the base and the group path must be the seed-666 row's
    for k in ('cfg.MODEL.NORM_SWAP.TYPE: group', 'cfg._BASE_CONFIG_: y.yaml', 'cfg.EXP_GROUP_PATH: h',
              'cfg.SELF_TRAIN.TAR.LOSS_WEIGHT: 0.0', 'cfg.SELF_TRAIN.SCORE_THRESHOLD_X: 1'):
        _, bad = m.classify(new + [k], old)
        assert [x for _, x in bad] == [k], k


def test_view_problems_catch_wrong_cuts_order_and_loss_weight():
    lines = ['cfg.MODEL.NORM_SWAP.TYPE: layer', 'cfg.SELF_TRAIN.MODEL_TEACHER.NORM_SWAP.TYPE: layer']
    cfg = EasyDict(SELF_TRAIN=dict(SCORE_THRESH=[0.201, 0.33, 0.48], NEG_THRESH=[0.201, 0.218, 0.224], TAR=dict(LOSS_WEIGHT=1.0)))
    assert m.view_problems(cfg, lines, [0.201, 0.33, 0.48], [0.201, 0.218, 0.224], 1.0) == []
    assert len(m.view_problems(cfg, lines, [0.201, 0.33, 0.48], [0.201, 0.218, 0.224], 0.0)) == 1     # 3a needs 0.0
    assert len(m.view_problems(cfg, lines, [0.2, 0.33, 0.48], [0.201, 0.218, 0.224], 1.0)) == 2       # not the file; below NEG
    assert len(m.view_problems(cfg, lines[:1], [0.201, 0.33, 0.48], [0.201, 0.218, 0.224], 1.0)) == 1  # teacher not swapped


def test_checks_job_must_read_zero_failed_steps(tmp_path):
    (tmp_path / 'output_11_i93chkp2n7.txt').write_text('=== item 93 cut checks p2n SEED 667 done: 0 step(s) failed (x) ===\n')
    (tmp_path / 'output_12_i93chkp2n7.txt').write_text('=== item 93 cut checks p2n SEED 667 done: 1 step(s) failed (x) ===\n')
    (tmp_path / 'output_13_i93chkp2n.txt').write_text('=== item 93 cut checks p2n done: 0 step(s) failed (x) ===\n')
    assert m.checks_job_ok(11, tmp_path)
    assert not m.checks_job_ok(12, tmp_path)
    assert not m.checks_job_ok(13, tmp_path)          # the seed-666 script's line does not count
    assert not m.checks_job_ok(14, tmp_path)          # no log


@pytest.mark.skipif(not list((TOOLS / 'logs').glob('error_38403_*.txt')) or not list((TOOLS / 'logs').glob('error_38404_*.txt'))
                    or not Path(m.CUTS_666, 'apply_n2n.txt').exists(), reason='needs the seed-666 logs and cuts')
def test_against_the_logged_seed_666_configs(tmp_path, monkeypatch):
    """Seed 666's cuts pass against 38403 / 38404 with TAG the only difference; a changed cut passes only as a cut line,
    and a changed swap or base fails."""
    monkeypatch.chdir(TOOLS)
    cuts = tmp_path / 'cuts'; cuts.mkdir()
    (cuts / 'apply_n2n.txt').write_text(open(Path(m.CUTS_666, 'apply_n2n.txt')).read())
    cfg = tmp_path / Path(m.OUT).name
    m.write(str(cfg), str(cuts))
    assert m.check(str(cfg), str(cuts), as_path=m.OUT) == 0
    (cuts / 'apply_n2n.txt').write_text(APPLY_666.replace('[0.201, 0.33, 0.48]', '[0.25, 0.33, 0.48]'))
    cfg2 = tmp_path / 'b' / Path(m.OUT).name; cfg2.parent.mkdir()
    m.write(str(cfg2), str(cuts))
    assert m.check(str(cfg2), str(cuts), as_path=m.OUT) == 0
    with pytest.raises(SystemExit):                    # an existing file with other content is never overwritten
        m.write(str(cfg), str(cuts))
    bad = cfg2.read_text().replace('    MODEL_TEACHER:\n        NORM_SWAP: {TYPE: layer}\n', '')
    cfg3 = tmp_path / 'c' / Path(m.OUT).name; cfg3.parent.mkdir(); cfg3.write_text(bad)
    assert m.check(str(cfg3), str(cuts), as_path=m.OUT) > 0
    cfg4 = tmp_path / 'd' / Path(m.OUT).name; cfg4.parent.mkdir()
    cfg4.write_text(cfg2.read_text().replace(m.BASE, 'cfgs/da-ieee-access/centerpoint-ringpattern-st3d-waymo2nuscenes.yaml'))
    assert m.check(str(cfg4), str(cuts), as_path=m.OUT) > 0
