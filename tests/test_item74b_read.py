"""Item 74b's readings (tools/analysis/item74b_read.py; experiments_md 20261003_05 §5 item 74b) and its twin configs. Run from
the repo root."""
import os
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item74b_read as m  # noqa: E402


def summary(pair, ln=30.0, gn=35.0, src_ln=60.0, src_gn=61.0, pc=None, ada=(29.0, 30.0), src_bn=(62.0, 63.0), swapped='34'):
    lines = []
    for label, want in m.PAIRS[pair]['pc'].items():
        lines.append(f'{label} {want if pc is None else pc} 1.0 0 w{label} NA')
    lines += [f'LN_s666 {ln} 1.0 0 wl 34'.replace(' 34', f' {swapped}'), f'GN_s666 {gn} 1.0 0 wg {swapped}',
              f'src_LN_s666 {src_ln} 1.0 0 wsl {swapped}', f'src_GN_s666 {src_gn} 1.0 0 wsg {swapped}']
    if pair == 'pf2ps':
        lines += [f'BN_ada_s666 {ada[0]} 1.0 0 wa6 NA', f'BN_ada_s667 {ada[1]} 1.0 0 wa7 NA']
    elif pair == 'l2n':
        lines += [f'src_BN_s666 {src_bn[0]} 1.0 0 wb6 NA', f'src_BN_s667 {src_bn[1]} 1.0 0 wb7 NA']
    else:
        lines += [f'src_BN_s666 {src_bn[0]} 1.0 0 wb6 NA']
    return m.parse(lines)


def test_l2n_words_against_the_design_references():
    r = m.readings('l2n', summary('l2n', ln=23.0, gn=34.0))                         # LN: d -1.11 / -5.57
    assert r['problems'] == []
    assert r['refs']['BN_none'] == pytest.approx((23.1743 + 25.0452) / 2)
    assert r['refs']['BN_ada'] == pytest.approx((28.9313 + 28.2161) / 2)
    assert r['refs']['BN_source'] == pytest.approx(62.5)
    assert r['arms']['LN']['H_none'] == 'level' and r['arms']['LN']['H_ada'] == 'LN is below BN'
    assert r['arms']['GN']['H_none'] == 'GN beats BN' and r['arms']['GN']['H_ada'] == 'GN beats BN'
    assert r['arms']['GN']['d_ada'] == pytest.approx(34.0 - 28.5737)
    r = m.readings('l2n', summary('l2n', gn=32.6))                                   # d_ada +4.03: neither 3 nor 5
    assert r['arms']['GN']['H_ada'] == 'no verdict'


def test_pf2ps_takes_its_adabn_reference_from_this_job_and_r1_as_source():
    r = m.readings('pf2ps', summary('pf2ps', ln=80.0, gn=86.0, ada=(76.0, 77.0), src_ln=78.0, src_gn=79.0))
    assert r['problems'] == []
    assert r['refs']['BN_none'] == pytest.approx(79.505) and r['refs']['BN_ada'] == pytest.approx(76.5)
    assert r['refs']['BN_source'] == pytest.approx(81.625)
    assert r['arms']['LN']['H_none'] == 'level' and r['arms']['GN']['H_none'] == 'GN beats BN'
    assert r['arms']['LN']['source'] == 'source flag'                                # 78.0 < 81.625 - 3
    assert r['arms']['GN']['source'] == 'no source flag'                             # 79.0 >= 78.625


def test_nothing_is_read_when_the_procedure_check_is_off():
    for pair in m.PAIRS:
        assert m.readings(pair, summary(pair, pc=1.0))['problems']
        r = m.readings(pair, summary(pair, pc=1.0))
        assert r['arms']['GN']['H_ada'] == 'not read' and r['arms']['LN']['source'] == 'not read'
    want = m.PAIRS['l2n']['pc']['pc_none']
    assert m.readings('l2n', summary('l2n', pc=None))['problems'] == []
    rows = summary('l2n'); rows['pc_none']['bev'] = want + 0.04                      # inside 0.05
    assert m.readings('l2n', rows)['problems'] == []
    rows['pc_ada']['bev'] = 28.9313 + 0.06
    assert m.readings('l2n', rows)['problems']


def test_nothing_is_read_when_a_row_is_missing_unscored_or_unswapped():
    rows = summary('pf2ps'); del rows['BN_ada_s667']
    assert 'BN_ada_s667 not scored' in m.readings('pf2ps', rows)['problems']
    rows = summary('l2n'); rows['src_BN_s666']['bev'] = None
    assert 'src_BN_s666 not scored' in m.readings('l2n', rows)['problems']
    rows = summary('l2n'); del rows['src_GN_s666']
    assert m.readings('l2n', rows)['problems']
    assert m.readings('l2n', summary('l2n', swapped='NA'))['problems']
    assert m.readings('pf2ps', summary('pf2ps', swapped='33'))['problems']


def test_main_exit_status(tmp_path):
    good = tmp_path / 'good.txt'
    good.write_text('\n'.join(f'{k} {v["bev"]} {v["d3"]} 0 {v["wandb"]} {v["swapped"]}'
                              for k, v in summary('pf2ps').items()))
    assert m.main(['x', 'pf2ps', str(good), str(tmp_path / 'r.json')]) == 0 and (tmp_path / 'r.json').exists()
    assert m.main(['x', 'l2n', str(good)]) == 1                                       # pc_ada and src_BN missing
    assert m.main(['x', 'k2n', str(good)]) == 2


# ---- the twin configs -----------------------------------------------------------------------------------------------

D = 'cfgs/da-ieee-access-analysis/item74'
LN, GN = {'TYPE': 'layer'}, {'TYPE': 'group', 'MAX_GROUPS': 32}
GNC = {'TYPE': 'group', 'MAX_GROUPS': 32, 'CONE_STATS': True}
TWINS = [  # (twin, control, NORM_SWAP, the dataset blocks that gain NORM_STATS_CONE)
    ('lyft2nuscenes-ln', 'cfgs/da-ieee-access/centerpoint-sourceonly-lyft.yaml', LN, ()),
    ('lyft2nuscenes-gn', 'cfgs/da-ieee-access/centerpoint-sourceonly-lyft.yaml', GN, ()),
    ('lyft2lyft-ln', 'cfgs/da-ieee-access/centerpoint-sourceonly-lyft2lyft.yaml', LN, ()),
    ('lyft2lyft-gn', 'cfgs/da-ieee-access/centerpoint-sourceonly-lyft2lyft.yaml', GN, ()),
    ('flash2spin-ln', 'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml', LN, ()),
    ('flash2spin-gncone', 'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml', GNC, ('DATA_CONFIG',)),
    ('flash2flash-ln', 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml', LN, ()),
    ('flash2flash-gncone', 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml', GNC, ('DATA_CONFIG', 'DATA_CONFIG_TAR')),
    # item 74d
    ('waymo2nuscenes-ln', 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo.yaml', LN, ()),
    ('waymo2nuscenes-gn', 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo.yaml', GN, ()),
    ('waymo2waymo-ln', 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo2waymo.yaml', LN, ()),
    ('waymo2waymo-gn', 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo2waymo.yaml', GN, ()),
    ('spin2flash-ln', 'cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml', LN, ()),
    ('spin2flash-gn', 'cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml', GN, ()),
    ('spin2flash-gncone', 'cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml', GNC, ('DATA_CONFIG_TAR',)),
    ('pandaset2nuscenes-ln', 'cfgs/da-ieee-access/centerpoint-sourceonly-pandaset.yaml', LN, ()),
    ('pandaset2nuscenes-gn', 'cfgs/da-ieee-access/centerpoint-sourceonly-pandaset.yaml', GN, ()),
    ('spin2spin-ln', 'cfgs/da-ieee-access/centerpoint-pandaset-spin2spin.yaml', LN, ()),
    ('spin2spin-gn', 'cfgs/da-ieee-access/centerpoint-pandaset-spin2spin.yaml', GN, ()),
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
def test_twins_equal_the_control_plus_the_swap(load, twin, control, swap, cone_blocks):
    c, base = load(f'{D}/centerpoint-item74-{twin}.yaml'), load(control)
    assert dict(c.MODEL.NORM_SWAP) == swap
    m_c = dict(c.MODEL); m_c.pop('NORM_SWAP')
    assert m_c == dict(base.MODEL) and c.OPTIMIZATION == base.OPTIMIZATION
    for block in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        # a merged child block drops the `_BASE_CONFIG_` path string, which only the loader reads (pcdet/config.py)
        d = {k: v for k, v in c[block].items() if k != '_BASE_CONFIG_'}
        b = {k: v for k, v in base[block].items() if k != '_BASE_CONFIG_'}
        if block in cone_blocks:
            assert d.pop('NORM_STATS_CONE') is True
        assert d == b, block


def test_the_cone_rows_track_the_flash_cone_and_the_spin_target_has_none(load):
    from pcdet.datasets import norm_cone
    tr = load(f'{D}/centerpoint-item74-flash2spin-gncone.yaml')
    assert norm_cone.cone_of(tr.DATA_CONFIG) == (60.0, 0.0) and tr.DATA_CONFIG.LIDAR_DEVICE == 1
    assert norm_cone.cone_of(tr.DATA_CONFIG_TAR) is None and tr.DATA_CONFIG_TAR.LIDAR_DEVICE == 0
    ev = load(f'{D}/centerpoint-item74-flash2flash-gncone.yaml')
    assert norm_cone.cone_of(ev.DATA_CONFIG_TAR) == (60.0, 0.0) and ev.DATA_CONFIG_TAR.LIDAR_DEVICE == 1


# ---- item 74d -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('pair', ['w2n', 'p2n', 'ps2pf'])
def test_74d_pairs_read_one_seed_references(pair):
    p = m.PAIRS[pair]
    r = m.readings(pair, summary(pair, ln=p['none'][0] + 5.0, gn=p['ada'][0] - 1.0, src_ln=58.9, src_gn=59.0,
                                 src_bn=(62.0,)))
    assert r['problems'] == []
    assert r['refs']['BN_none'] == pytest.approx(p['none'][0]) and r['refs']['BN_ada'] == pytest.approx(p['ada'][0])
    assert r['refs']['BN_source'] == pytest.approx(62.0)
    assert r['arms']['LN']['H_none'] == 'LN beats BN' and r['arms']['GN']['H_ada'] == 'level'
    assert r['arms']['LN']['source'] == 'source flag' and r['arms']['GN']['source'] == 'no source flag'   # 58.9 < 59.0
    rows = summary(pair); rows['pc_ada']['bev'] = p['ada'][0] + 0.06
    assert m.readings(pair, rows)['problems']                                         # the AdaBN design value too
    rows = summary(pair); del rows['src_BN_s666']
    assert 'src_BN_s666 not scored' in m.readings(pair, rows)['problems']


def test_74d_eval_twins_keep_the_training_rows_model(load):
    """The eval-only twins build the training row's model (same MODEL up to CONE_STATS, so its checkpoint loads)."""
    for row, twins in (('waymo2nuscenes', ('waymo2waymo',)), ('spin2flash', ('pandaset2nuscenes', 'spin2spin'))):
        for arm in ('ln', 'gn'):
            tr = load(f'{D}/centerpoint-item74-{row}-{arm}.yaml')
            for t in twins:
                assert load(f'{D}/centerpoint-item74-{t}-{arm}.yaml').MODEL == tr.MODEL, (t, arm)
    tr, ev = load(f'{D}/centerpoint-item74-spin2flash-gn.yaml'), load(f'{D}/centerpoint-item74-spin2flash-gncone.yaml')
    m_ev = dict(ev.MODEL); m_ev['NORM_SWAP'] = {k: v for k, v in ev.MODEL.NORM_SWAP.items() if k != 'CONE_STATS'}
    assert m_ev == dict(tr.MODEL)


def test_74d_cone_only_on_the_flash_target(load):
    from pcdet.datasets import norm_cone
    tr = load(f'{D}/centerpoint-item74-spin2flash-gn.yaml')
    assert norm_cone.cone_of(tr.DATA_CONFIG) is None and tr.DATA_CONFIG.LIDAR_DEVICE == 0
    ev = load(f'{D}/centerpoint-item74-spin2flash-gncone.yaml')
    assert norm_cone.cone_of(ev.DATA_CONFIG_TAR) == (60.0, 0.0) and ev.DATA_CONFIG_TAR.LIDAR_DEVICE == 1
    assert norm_cone.cone_of(ev.DATA_CONFIG) is None
