"""Item 74c's readings (tools/analysis/item74c_read.py; experiments_md 20261003_05 §5 item 74c) and its frame-LN twin configs.
Run from the repo root."""
import os
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item74c_read as m  # noqa: E402


def summary(pair, v=60.0, src=44.0, pc=None, ada=(29.0, 30.0), src_bn=(62.0, 63.0), swapped='34'):
    lines = [f'{label} {want if pc is None else pc} 1.0 0 w{label} NA' for label, want in m.PAIRS[pair]['pc'].items()]
    lines += [f'fLN_s666 {v} 1.0 0 wf {swapped}', f'src_fLN_s666 {src} 1.0 0 wsf {swapped}']
    if pair == 'pf2ps':
        lines += [f'BN_ada_s666 {ada[0]} 1.0 0 wa6 NA', f'BN_ada_s667 {ada[1]} 1.0 0 wa7 NA']
    if pair == 'l2n':
        lines += [f'src_BN_s666 {src_bn[0]} 1.0 0 wb6 NA', f'src_BN_s667 {src_bn[1]} 1.0 0 wb7 NA']
    return m.parse(lines)


def test_n2k_uses_item68s_three_seed_references():
    r = m.readings('n2k', summary('n2k', v=71.0, src=42.5))
    assert r['problems'] == []
    assert r['refs']['BN_none'] == pytest.approx(38.1523, abs=1e-4)
    assert r['refs']['BN_ada'] == pytest.approx(65.8223, abs=1e-4)
    assert r['refs']['BN_source'] == pytest.approx(44.9432, abs=1e-4)
    a = r['arm']
    assert a['H_none'] == 'frame-LN beats BN' and a['H_ada'] == 'frame-LN beats BN' and a['source'] == 'no source flag'
    a = m.readings('n2k', summary('n2k', v=64.0, src=41.0))['arm']                   # d_ada -1.82; 41.0 < 41.94
    assert a['H_ada'] == 'level' and a['source'] == 'source flag'
    assert m.readings('n2k', summary('n2k', v=60.0))['arm']['H_ada'] == 'frame-LN is below BN'   # d -5.82


def test_l2n_and_pf2ps_share_item74bs_references():
    r = m.readings('l2n', summary('l2n', v=26.0))
    assert r['refs']['BN_none'] == pytest.approx((23.1743 + 25.0452) / 2) and r['arm']['H_none'] == 'level'
    assert r['refs']['BN_source'] == pytest.approx(62.5)
    r = m.readings('pf2ps', summary('pf2ps', v=82.0, src=80.0, ada=(76.0, 77.0)))
    assert r['refs']['BN_ada'] == pytest.approx(76.5) and r['arm']['H_ada'] == 'frame-LN beats BN'
    assert r['arm']['source'] == 'no source flag'                                     # 80.0 >= 81.625 - 3


def test_nothing_is_read_when_a_check_fails():
    for pair in m.PAIRS:
        r = m.readings(pair, summary(pair, pc=1.0))
        assert r['problems'] and r['arm']['H_ada'] == 'not read'
        assert m.readings(pair, summary(pair))['problems'] == []
        assert m.readings(pair, summary(pair, swapped='33'))['problems']
    rows = summary('pf2ps'); del rows['BN_ada_s666']
    assert 'BN_ada_s666 not scored' in m.readings('pf2ps', rows)['problems']
    rows = summary('n2k'); rows['src_fLN_s666']['bev'] = None
    assert 'src_fLN_s666 not scored' in m.readings('n2k', rows)['problems']


def test_main_exit_status(tmp_path):
    f = tmp_path / 's.txt'
    f.write_text('\n'.join(f'{k} {v["bev"]} {v["d3"]} 0 {v["wandb"]} {v["swapped"]}' for k, v in summary('n2k').items()))
    assert m.main(['x', 'n2k', str(f), str(tmp_path / 'r.json')]) == 0 and (tmp_path / 'r.json').exists()
    assert m.main(['x', 'pf2ps', str(f)]) == 1
    assert m.main(['x', 'w2n', str(f)]) == 2


D = 'cfgs/da-ieee-access-analysis/item74'
FLN = {'TYPE': 'group', 'MAX_GROUPS': 1}
FLNC = {'TYPE': 'group', 'MAX_GROUPS': 1, 'CONE_STATS': True}
TWINS = [
    ('nuscenes-fln', 'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes.yaml', FLN, ()),
    ('nuscenes2kitti-fln', 'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2kitti.yaml', FLN, ()),
    ('lyft2nuscenes-fln', 'cfgs/da-ieee-access/centerpoint-sourceonly-lyft.yaml', FLN, ()),
    ('lyft2lyft-fln', 'cfgs/da-ieee-access/centerpoint-sourceonly-lyft2lyft.yaml', FLN, ()),
    ('flash2spin-flncone', 'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml', FLNC, ('DATA_CONFIG',)),
    ('flash2flash-flncone', 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml', FLNC, ('DATA_CONFIG', 'DATA_CONFIG_TAR')),
]


@pytest.fixture(scope='module')
def load():
    import _init_path  # noqa: F401  (before pcdet: the checkout's pcdet, not the image's)
    from pcdet.config import cfg_from_yaml_file
    from easydict import EasyDict
    cwd = os.getcwd(); os.chdir(TOOLS)
    yield lambda p: cfg_from_yaml_file(p, EasyDict())
    os.chdir(cwd)


@pytest.mark.parametrize('twin,control,swap,cone_blocks', TWINS)
def test_frame_ln_twins_equal_the_control_plus_the_swap(load, twin, control, swap, cone_blocks):
    c, base = load(f'{D}/centerpoint-item74-{twin}.yaml'), load(control)
    assert dict(c.MODEL.NORM_SWAP) == swap
    m_c = dict(c.MODEL); m_c.pop('NORM_SWAP')
    assert m_c == dict(base.MODEL) and c.OPTIMIZATION == base.OPTIMIZATION
    for block in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        d = {k: v for k, v in c[block].items() if k != '_BASE_CONFIG_'}
        b = {k: v for k, v in base[block].items() if k != '_BASE_CONFIG_'}
        if block in cone_blocks:
            assert d.pop('NORM_STATS_CONE') is True
        assert d == b, block
