"""Item 71b's readings, gates and Waymo twin config (tools/analysis/item71b_n2w_read.py; experiments_md 20261003_05 §5 item
71b), and the RS-BN evaluation's smoke trim on a non-KITTI dataset. Run from the repo root."""
import sys
import types
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item71b_n2w_read as m  # noqa: E402


def summary(none=None, ada=None, none_s=None, ada_s=None, pc=2.2001, xc=None, rangebn='34', smoke=True):
    """Default rows: none at BN_none, ada at BN_ada, none_s / ada_s at given offsets (per-seed lists of BEV)."""
    none = none or [m.BN_NONE[s] for s in m.SEEDS]
    ada = ada or [m.BN_ADA[s] for s in m.SEEDS]
    none_s = none_s or none
    ada_s = ada_s or ada
    lines = ['# comment']
    if smoke:
        lines.append('smoke_ada_s_s666 3.0 1.0 0 abc 34')
    lines.append('pc_ctrl25743 %s 0.84 0 pcrun NA' % pc)
    lines.append('xc_st_testpy_s666 %s 0.5 0 xcrun NA' % (none[0] if xc is None else xc))
    for arm, vals in (('none', none), ('ada', ada), ('none_s', none_s), ('ada_s', ada_s)):
        for s, v in zip(m.SEEDS, vals):
            lines.append('st_%s_s%d %s %s 0 w%s%d %s' % (arm, s, v, v / 2, arm, s, rangebn))
    return m.parse(lines)


def test_labels_parse_both_arm_names():
    rows = summary(none_s=[30.0, 31.0, 32.0])
    assert rows['st_none_s666']['bev'] == m.BN_NONE[666] and rows['st_none_s_s666']['bev'] == 30.0


def test_no_target_data_row_step_reads_most_and_beats_ada():
    r = m.readings(summary(none_s=[50.0, 49.0, 51.0]))
    assert not r['problems']
    assert r['H']['H_0_none_s']['word'] == 'most'
    assert r['H']['H_none_s_ada']['word'] == 'none_s beats BN'     # mean 50 against 41.90, every seed above
    assert r['lookup_passes'] and not r['st_passes']               # ada / ada_s at BN_ada: delta 0, "cannot"


def test_level_counts_as_passing_and_widens_blocks_st():
    r = m.readings(summary(none_s=[42.0, 43.0, 41.0], ada_s=[m.BN_ADA[s] + 8.0 for s in m.SEEDS],
                           ada=[m.BN_ADA[s] - 2.0 for s in m.SEEDS]))
    assert r['H']['H_none_s_ada']['word'] == 'level' and r['H']['H_0_none_s']['word'] == 'most' and r['lookup_passes']
    assert r['H']['H_S']['word'] == 'partly' and r['H']['H_A']['word'] == 'widens' and not r['st_passes']
    assert r['H']['D_r']['word'] == 'the row-step lookup adds'


def test_st_passes_on_partly_without_widens():
    r = m.readings(summary(ada_s=[m.BN_ADA[s] + 8.0 for s in m.SEEDS]))
    assert r['H']['H_S']['word'] == 'partly' and r['H']['H_A']['word'] == 'cannot' and r['st_passes']


def test_gates_withhold_every_reading():
    assert m.readings(summary(pc=2.40))['problems']
    assert m.readings(summary(xc=5.0))['problems']                 # test.py disagrees with item60's none row
    assert m.readings(summary(rangebn='NA'))['problems']
    assert m.readings(summary(smoke=False))['problems']
    rows = summary(); rows.pop('st_ada_s668')
    assert any('st_ada_s668' in p for p in m.readings(rows)['problems'])
    assert 'NOT READ' in m.report(rows, m.readings(rows))


def test_references_are_item74as():
    assert abs(sum(m.BN_ADA.values()) / 3 - 41.90) < 0.01 and abs(sum(m.BN_NONE.values()) / 3 - 1.50) < 0.01
    assert m.O == 65.92 and m.S == 0.239


def test_smoke_trim_reads_infos_on_waymo():
    import importlib.util
    spec = importlib.util.spec_from_file_location('item60_eval_src', TOOLS / 'analysis' / 'item60_rsbn_eval.py')
    src = (TOOLS / 'analysis' / 'item60_rsbn_eval.py').read_text()
    # the module imports torch / wandb at the top; exec only the helper
    start = src.index('def trim_infos'); end = src.index('def key_mismatch')
    ns = {}
    exec(src[start:end], ns)
    w = types.SimpleNamespace(infos=list(range(40)))              # WaymoDataset keeps `infos`
    k = types.SimpleNamespace(kitti_infos=list(range(40)))
    assert ns['trim_infos'](w, 16) == 16 and w.infos == list(range(16))
    assert ns['trim_infos'](k, 16) == 16 and k.kitti_infos == list(range(16))
    assert spec is not None


def test_waymo_twin_equals_the_control_plus_range_bn():
    import _init_path  # noqa: F401  (before pcdet: the checkout's pcdet, not the image's)
    from pcdet.config import cfg_from_yaml_file
    from easydict import EasyDict
    import os
    cwd = os.getcwd(); os.chdir(TOOLS)
    try:
        base = cfg_from_yaml_file('cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2waymo.yaml', EasyDict())
        st = cfg_from_yaml_file('cfgs/da-ieee-access-analysis/item71/centerpoint-item71-nuscenes-st.yaml', EasyDict())
        c = cfg_from_yaml_file('cfgs/da-ieee-access-analysis/item71/centerpoint-item71-nuscenes2waymo-st.yaml', EasyDict())
        assert c.MODEL == st.MODEL                                  # the trained rows' model, RANGE_BN included
        m_c = dict(c.MODEL); m_c.pop('RANGE_BN')
        assert m_c == dict(base.MODEL)
        assert c.DATA_CONFIG_TAR == base.DATA_CONFIG_TAR and c.DATA_CONFIG == st.DATA_CONFIG
    finally:
        os.chdir(cwd)
