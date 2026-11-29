"""Item 74a's readings (tools/analysis/item74_read.py; experiments_md 20261003_05 §5 item 74, design fixed 2026-11-29 10:31
JST) and its Waymo twin configs. Run from the repo root."""
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item74_read as m  # noqa: E402


def summary(ln=(38.0, 39.0, 40.0), gn=(50.0, 51.0, 52.0), none=(2.0, 3.0, 4.0), ada=(44.0, 45.0, 46.0), pc=2.2001,
            swapped='34'):
    lines = ['# comment', f'pc_ctrl25743 {pc} 0.84 0 wfdcq75s NA']
    for name, vals in (('LN', ln), ('GN', gn), ('BN_none', none), ('BN_ada', ada)):
        for s, v in zip(m.SEEDS, vals):
            sw = swapped if name in ('LN', 'GN') else 'NA'
            lines.append(f'{name}_s{s} {v} {v / 2} 0 abc{s} {sw}')
    return m.parse(lines)


def test_parse_reads_every_field_and_na():
    rows = m.parse(['LN_s666 71.5 NA 1 NA 34'])
    assert rows['LN_s666'] == dict(bev=71.5, d3=None, rc=1, wandb='NA', swapped='34')
    with pytest.raises(ValueError):
        m.parse(['LN_s666 71.5'])


def test_readings_use_item68_words_against_these_bn_means():
    r = m.readings(summary())
    assert r['problems'] == []
    assert r['refs'] == {'BN_none': pytest.approx(3.0), 'BN_ada': pytest.approx(45.0)}
    assert r['arms']['GN']['H_ada'] == 'GN beats BN' and r['arms']['GN']['d_ada'] == pytest.approx(6.0)
    assert r['arms']['LN']['H_ada'] == 'LN is below BN' and r['arms']['LN']['d_ada'] == pytest.approx(-6.0)
    assert r['arms']['LN']['H_none'] == 'LN beats BN'
    r = m.readings(summary(gn=(46.0, 47.0, 44.5)))                                   # d +0.83: level
    assert r['arms']['GN']['H_ada'] == 'level'
    r = m.readings(summary(gn=(52.0, 52.0, 44.9)))                                   # d +4.63 and one seed below
    assert r['arms']['GN']['H_ada'] == 'no verdict'


def test_nothing_is_read_when_the_procedure_check_is_off():
    r = m.readings(summary(pc=2.30))
    assert r['problems'] and r['arms']['GN']['H_ada'] == 'not read' and r['arms']['LN']['H_none'] == 'not read'
    assert m.readings(summary(pc=2.24))['problems'] == []                              # inside 0.05


def test_nothing_is_read_when_a_row_is_missing_unscored_or_unswapped():
    rows = summary(); del rows['BN_ada_s668']
    assert 'BN_ada_s668 not scored' in m.readings(rows)['problems']
    rows = summary(); rows['GN_s667']['bev'] = None
    assert 'GN_s667 not scored' in m.readings(rows)['problems']
    assert m.readings(summary(swapped='NA'))['problems']
    assert m.readings(summary(swapped='33'))['problems']


def test_main_exit_status(tmp_path):
    good = tmp_path / 'good.txt'
    good.write_text('\n'.join(f'{k} {v["bev"]} {v["d3"]} 0 {v["wandb"]} {v["swapped"]}' for k, v in summary().items()))
    assert m.main(['x', str(good), str(tmp_path / 'r.json')]) == 0 and (tmp_path / 'r.json').exists()
    bad = tmp_path / 'bad.txt'
    bad.write_text('pc_ctrl25743 2.2001 0.8 0 w NA\n')
    assert m.main(['x', str(bad)]) == 1


def test_waymo_twins_equal_the_control_plus_the_swap():
    import _init_path  # noqa: F401  (before pcdet: the checkout's pcdet, not the image's)
    from pcdet.config import cfg_from_yaml_file
    from easydict import EasyDict
    import os
    cwd = os.getcwd(); os.chdir(TOOLS)
    try:
        base = cfg_from_yaml_file('cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2waymo.yaml', EasyDict())
        for arm, swap in (('ln', {'TYPE': 'layer'}), ('gn', {'TYPE': 'group', 'MAX_GROUPS': 32})):
            c = cfg_from_yaml_file(f'cfgs/da-ieee-access-analysis/item74/centerpoint-item74-nuscenes2waymo-{arm}.yaml',
                                   EasyDict())
            assert c.MODEL.NORM_SWAP == swap
            m_c = dict(c.MODEL); m_c.pop('NORM_SWAP')
            assert m_c == dict(base.MODEL)
            assert c.DATA_CONFIG == base.DATA_CONFIG and c.DATA_CONFIG_TAR == base.DATA_CONFIG_TAR
            assert c.DATA_CONFIG_TAR.DATASET == 'WaymoDataset'
    finally:
        os.chdir(cwd)
