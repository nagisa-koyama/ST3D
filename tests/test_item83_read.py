"""Item 83's reader (tools/analysis/item83_read.py; experiments_md 20261003_05 §5 item 83) and its configs. Run from the repo
root in the container."""
import os
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item83_read as m  # noqa: E402


def rows(target, ln, swapped='34'):
    """Summary rows from {key: (s666, s667)} LN values."""
    lines = []
    for k, (a, b) in ln.items():
        lines += [f'{k}_s666 {a} 1.0 0 w{k}6 {swapped}', f'{k}_s667 {b} 1.0 0 w{k}7 {swapped}']
    return m.parse(lines)


def test_references_are_the_t05_terms():
    want = {('KITTI', 'lattice L - P'): ((48.32, 29.13), (8.62, 9.26)), ('KITTI', 'density O - C1'): ((22.12, 12.63), (1.41, 1.55)),
            ('Pandar64', 'lattice L - P'): ((35.86, 35.07), (5.04, 5.08)),
            ('Pandar64', 'density O - C1'): ((19.24, 17.13), (3.31, 3.65))}
    for t in ('KITTI', 'Pandar64'):
        r = m.readings(t, {})
        for name, e in r['terms'].items():
            bn, ada = want[(t, name)]
            assert e['t_BN'] == pytest.approx(list(bn)) and e['t_A'] == pytest.approx(list(ada))
            assert e['word'] == 'not read'
    assert m.readings('KITTI', {})['terms']['lattice L - P']['g'] == pytest.approx(29.785)


def test_thirds_and_their_boundaries():
    assert m.third(1 / 3) == 'near the AdaBN term' and m.third(-0.1) == 'at or below the AdaBN term'
    assert m.third(2 / 3) == 'near the as-trained BN term' and m.third(1.2) == 'at or above the as-trained term'
    assert m.third(0.5) == 'between'


def test_pandar64_words_from_ln_rows():
    # lattice: L - P = 10 / 11 -> t 10.5, r (10.5 - 5.06) / 30.41 = 0.179 -> near AdaBN; density O - C1 = 18 / 17 -> r 0.98
    r = m.readings('Pandar64', rows('Pandar64', dict(O=(81.0, 81.0), C1=(63.0, 64.0), L=(70.0, 71.0), P=(60.0, 60.0))))
    assert r['problems'] == [] and r['oracle']['flag'] == 'no flag'
    lat, den = r['terms']['lattice L - P'], r['terms']['density O - C1']
    assert lat['per'] == {666: 10.0, 667: 11.0} and lat['r'] == pytest.approx((10.5 - 5.06) / 30.405, abs=1e-6)
    assert lat['word'] == 'near the AdaBN term' and lat['table_word'] == 'detected'
    assert den['word'] == 'near the as-trained BN term'


def test_seeds_disagree_and_weak_oracle():
    # KITTI lattice per seed 10 / 38: mean 24, r 0.506 (between); r_seed 0.036 / 0.976 -> different thirds; O_LN 75 / 75
    # against 79.56 -> weaker by 4.56
    r = m.readings('KITTI', rows('KITTI', dict(O=(75.0, 75.0), C1=(70.0, 70.0), L=(60.0, 60.0), P=(50.0, 22.0))))
    lat = r['terms']['lattice L - P']
    assert lat['word'].startswith('between, seeds disagree') and 'LN oracle weaker by 4.56' in lat['word']
    assert r['oracle']['flag'] == 'LN oracle weaker by 4.56'
    assert lat['share_LN'][666] == pytest.approx(10.0 / 75.0) and lat['share_BN'][666] == pytest.approx(48.32 / 80.33)
    r = m.readings('KITTI', rows('KITTI', dict(O=(77.0, 77.0), C1=(70.0, 70.0), L=(60.0, 60.0), P=(55.0, 55.0))))
    assert r['oracle']['flag'] == 'no flag'                                  # 2.56 under: within 3


def test_a_missing_or_unswapped_row_blocks_its_terms():
    ln = dict(O=(80.0, 80.0), C1=(70.0, 70.0), L=(60.0, 60.0), P=(55.0, 55.0))
    rr = rows('KITTI', ln); del rr['P_s667']
    r = m.readings('KITTI', rr)
    assert r['terms']['lattice L - P']['word'] == 'not read' and r['terms']['density O - C1']['word'] != 'not read'
    assert 'P_s667 not scored' in r['problems']
    r = m.readings('KITTI', rows('KITTI', ln, swapped='NA'))
    assert all(e['word'] == 'not read' for e in r['terms'].values()) and r['oracle'] is None


def test_table_word_is_item82s():
    import item82_bootstrap as b
    for per in ({666: 3.0, 667: 2.0}, {666: 5.0, 667: 1.5}, {666: 1.9, 667: 2.0}, {666: 4.0, 667: -0.5}, {666: 3.0}, {}):
        assert m.table_word(per) == b.table_word(per)


def test_main_exit(tmp_path):
    f = tmp_path / 's.txt'
    f.write_text('\n'.join(f'{k}_s{s} 70.0 1.0 0 w 34' for k in ('O', 'P', 'L', 'C1') for s in (666, 667)))
    assert m.main(['x', 'KITTI', str(f), str(tmp_path / 'r.json')]) == 0 and (tmp_path / 'r.json').exists()
    assert m.main(['x', 'Waymo', str(f)]) == 2


# ---- configs ----------------------------------------------------------------------------------------------------------

D = 'cfgs/da-ieee-access-analysis/item83'
S2 = 'cfgs/da-ieee-access-analysis/factorswap-s2'
FP = 'cfgs/da-ieee-access-analysis/factorswap-pandaset'
A = 'cfgs/da-ieee-access'
CFGS = [('kitti-o-ln', f'{A}/centerpoint-sourceonly-kitti2kitti-noros-zshift.yaml'),
        ('kitti-p-ln', f'{S2}/centerpoint-factorswap-s2-p-pattern.yaml'),
        ('kitti-l-ln', f'{S2}/centerpoint-factorswap-s2-l-latcount.yaml'),
        ('kitti-c1-ln', f'{S2}/centerpoint-factorswap-s2-r3-density.yaml'),
        ('pandar64-p-ln', f'{A}/centerpoint-ringpattern-pandaset2nuscenes.yaml'),
        ('pandar64-l-ln', f'{A}/centerpoint-global-fovcut-recount-latcount-pandaset2nuscenes.yaml'),
        ('pandar64-c1-ln', f'{A}/centerpoint-global-fovcut-recount-pandaset2nuscenes.yaml'),
        ('pandar64-p-ln-on-spin', f'{FP}/centerpoint-factorswap-pandaset-evalonly-p-on-spin.yaml'),
        ('pandar64-l-ln-on-spin', f'{FP}/centerpoint-factorswap-pandaset-evalonly-l-on-spin.yaml'),
        ('pandar64-c1-ln-on-spin', f'{FP}/centerpoint-factorswap-pandaset-evalonly-c1-on-spin.yaml')]


@pytest.fixture(scope='module')
def load():
    import _init_path  # noqa: F401  (before pcdet: the checkout's pcdet, not the image's)
    from pcdet.config import cfg_from_yaml_file
    from easydict import EasyDict
    cwd = os.getcwd(); os.chdir(TOOLS)
    yield lambda p: cfg_from_yaml_file(p, EasyDict())
    os.chdir(cwd)


@pytest.mark.parametrize('name,base', CFGS)
def test_each_config_is_its_bn_row_plus_ln(load, name, base):
    c, b = load(f'{D}/centerpoint-item83-{name}.yaml'), load(base)
    assert dict(c.MODEL.NORM_SWAP) == {'TYPE': 'layer'}
    mc = dict(c.MODEL); mc.pop('NORM_SWAP')
    assert mc == dict(b.MODEL) and c.OPTIMIZATION == b.OPTIMIZATION and c.CLASS_NAMES == b.CLASS_NAMES
    for block in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        d = {k: v for k, v in c[block].items() if k != '_BASE_CONFIG_'}
        e = {k: v for k, v in b[block].items() if k != '_BASE_CONFIG_'}
        assert d == e, block


def test_pandar64_eval_twins_build_the_training_rows_model(load):
    for k in ('p', 'l', 'c1'):
        assert load(f'{D}/centerpoint-item83-pandar64-{k}-ln-on-spin.yaml').MODEL == \
            load(f'{D}/centerpoint-item83-pandar64-{k}-ln.yaml').MODEL, k
    o_tr = load('cfgs/da-ieee-access-analysis/item74/centerpoint-item74-spin2flash-ln.yaml')
    o_ev = load('cfgs/da-ieee-access-analysis/item74/centerpoint-item74-spin2spin-ln.yaml')
    assert o_ev.MODEL == o_tr.MODEL and o_ev.DATA_CONFIG_TAR.LIDAR_DEVICE == 0
