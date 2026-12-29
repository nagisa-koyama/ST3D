"""Item 133 M and F configs and row tables (experiments_md 20261003_05 §5 item 133, design fixed 2026-12-18 13:10 JST). CPU only,
no dataset files.

M scores item 47's 24 checkpoints on S'', the target's val thinned by h^eq's own training cut, `none` and `target`. Its twins must
resolve to the row's item 42 eval config plus exactly the cut and nothing else. F trains the four KITTI rows inside the camera's
field of view: each config must resolve to the row's item 42 training config plus the crop keys in both data blocks.
"""
import json
import sys
from pathlib import Path

import pytest
import yaml
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401
import make_item42_configs as m42  # noqa: E402
import make_item133_configs as m133  # noqa: E402
from test_item42_configs import PERTURBING, plain, keys_anywhere  # noqa: E402

_CACHE = {}


def resolved(path):
    from pcdet.config import cfg_from_yaml_file
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = cfg_from_yaml_file(key, EasyDict())
    return _CACHE[key]


def fake_rates(tmp_path, part, rate=None):
    rate = rate if rate is not None else [round(0.05 + 0.01 * k, 4) for k in range(50)]
    name = {'W': 'w_L.json', 'P': 'p_L.json'}[part]
    (tmp_path / name).write_text(json.dumps({'rates': dict(rate=rate, bins=50, max_dist=75.0, in_grid=True)}))
    return rate


# ---- M ------------------------------------------------------------------------------------------------------------------
def test_m_row_table_covers_the_design():
    assert len(m133.M_ROWS) == 48
    for part in ('K', 'W', 'P'):
        for row in ('O', 'P', 'L', 'C1'):
            for stats in ('none', 'target'):
                seeds = sorted(r[2] for r in m133.M_ROWS if r[0] == part and r[1] == row and r[5] == stats)
                assert seeds == [666, 667], (part, row, stats, seeds)
    tags = [m133.m_tag(*r[:4], r[5]) for r in m133.M_ROWS]
    assert len(set(tags)) == 48
    assert m133.M_ROWS[0][:6] == ('K', 'L', 666, 32289, 152, 'none')   # procedure check 2 against 42a' first


def test_m_checkpoints_are_item_42_ones():
    m42rows = {(r[0], r[1], r[2]): (r[3], r[4], r[6]) for r in m42.ROWS}
    for r in m133.M_ROWS:
        assert m42rows[(r[0], r[1], r[2])] == (r[3], r[4], r[7]), r


def test_m_rows_of_a_part_share_one_cut_and_waymo_one_twin():
    assert len({r[6] for r in m133.M_ROWS if r[0] == 'W'}) == 1
    assert len({r[6] for r in m133.M_ROWS if r[0] == 'K'}) == 4
    assert len({r[6] for r in m133.M_ROWS if r[0] == 'P'}) == 4


def test_rates_refuse_a_wrong_binning(tmp_path):
    assert m133.rates('W', tmp_path) is None   # V not read yet: no twin is written
    (tmp_path / 'w_L.json').write_text(json.dumps({'rates': dict(rate=[0.5] * 50, bins=50, max_dist=80.0, in_grid=True)}))
    with pytest.raises(AssertionError):
        m133.rates('W', tmp_path)
    (tmp_path / 'p_L.json').write_text(json.dumps({'rates': dict(rate=[1.2] + [0.5] * 49, bins=50, max_dist=75.0,
                                                                  in_grid=True)}))
    with pytest.raises(AssertionError):
        m133.rates('P', tmp_path)


def test_edges_are_the_hist_sampler_bins():
    assert len(m133.EDGES) == 51 and m133.EDGES[0] == 0.0 and m133.EDGES[-1] == 75.0
    assert all(abs(b - a - 1.5) < 1e-9 for a, b in zip(m133.EDGES, m133.EDGES[1:]))


def _twin(tmp_path, part, row, base):
    text = m133.render_m(part, row, base, tmp_path)
    p = tmp_path / ('%s_%s.yaml' % (part, row))
    p.write_text(text)
    return p


@pytest.mark.parametrize('twin', m133.m_written_twins(), ids=lambda t: '%s_%s' % t[:2])
def test_m_twin_resolves_to_its_eval_config_plus_the_cut(monkeypatch, tmp_path, twin):
    monkeypatch.chdir(TOOLS)
    part, row, base = twin
    rate = fake_rates(tmp_path, part) if part != 'K' else None
    got = plain(resolved(_twin(tmp_path, part, row, base)))
    want = plain(resolved(base))
    tar = got['DATA_CONFIG_TAR']
    swap = tar.pop('EVAL_FACTOR_SWAP')
    assert 'EVAL_FACTOR_SWAP' not in want['DATA_CONFIG_TAR']
    if part == 'K':
        assert swap == {'RANGE_KEEP': m133.kitti_range_keep()}
        assert swap['RANGE_KEEP'] == yaml.safe_load(open(TOOLS / m133.L_K_TRAIN))['DATA_CONFIG']['TRAIN_FACTOR_SWAP']['RANGE_KEEP']
    else:
        assert swap == {'RANGE_KEEP': {'EDGES': m133.EDGES, 'RATE': rate}}
    if part == 'W':
        assert tar.pop('LIDAR_INDICES') == [0]
        assert want['DATA_CONFIG_TAR'].pop('LIDAR_INDICES', None) is None   # base: all five LiDARs
    if part == 'P':
        cut = tar.pop('RING_FOV_CUT')
        assert 'RING_FOV_CUT' not in want['DATA_CONFIG_TAR']
        l_train = plain(resolved(m133.L_P_TRAIN)).get('DATA_CONFIG')['RING_FOV_CUT']
        assert cut == dict(l_train, APPLY_AT_EVAL=True)
    assert got == want


@pytest.mark.parametrize('twin', m133.m_written_twins(), ids=lambda t: '%s_%s' % t[:2])
def test_m_twins_are_generated_not_hand_edited(twin):
    part, row, base = twin
    if part != 'K' and m133.rates(part) is None:
        pytest.skip('item 133 V has not written the rates of part %s' % part)
    assert (TOOLS / m133.m_twin_path(part, row)).read_text() == m133.render_m(part, row, base)


@pytest.mark.parametrize('part', ['W', 'P'])
def test_written_twins_carry_v_s_rates(monkeypatch, part):
    rate = m133.rates(part)
    if rate is None:
        pytest.skip('item 133 V has not written the rates of part %s' % part)
    monkeypatch.chdir(TOOLS)
    for p in sorted({r[6] for r in m133.M_ROWS if r[0] == part}):
        rk = plain(resolved(p))['DATA_CONFIG_TAR']['EVAL_FACTOR_SWAP']['RANGE_KEEP']
        assert rk == {'EDGES': m133.EDGES, 'RATE': rate}, p


@pytest.mark.parametrize('row', [r for r in m133.M_ROWS if r[5] == 'none'], ids=lambda r: m133.m_tag(*r[:4], r[5]))
def test_m_eval_config_builds_the_trained_model(monkeypatch, tmp_path, row):
    monkeypatch.chdir(TOOLS)
    part, name = row[0], row[1]
    base = [t[2] for t in m133.m_written_twins() if t[0] == part and (part == 'W' or t[1] == name)][0]
    if part != 'K':
        fake_rates(tmp_path, part)
    ev, tr = resolved(_twin(tmp_path, part, name, base)), resolved(row[7])
    assert plain(ev.MODEL) == plain(tr.MODEL)
    assert list(ev.CLASS_NAMES) == list(tr.CLASS_NAMES)


def test_rule_a_rows_point_at_the_adabn_output_dirs():
    rows = [r for r in m133.M_ROWS if r[0] == 'P']
    paths = [str(m133.m_result_pkl(*r[:7])) for r in rows]
    assert len(set(paths)) == len(rows) == 16
    for r, p in zip(rows, paths):
        t = m133.m_tag(*r[:4], r[5])
        assert p.endswith('/%s/eval/epoch_115/%s/result.pkl' % (t, t)), p


# ---- F ------------------------------------------------------------------------------------------------------------------
def test_f_row_table():
    assert [(r[0], r[1]) for r in m133.F_ROW_TABLE] == [(row, s) for s in (666, 667, 668) for row in ('O', 'P', 'L', 'C1')]
    assert len({r[3] for r in m133.F_ROW_TABLE}) == len({r[4] for r in m133.F_ROW_TABLE}) == 12


@pytest.mark.parametrize('row', m133.F_ROWS)
def test_f_config_is_generated_not_hand_edited(row):
    assert (TOOLS / m133.f_cfg_path(row)).read_text() == m133.render_f(row)


@pytest.mark.parametrize('row', m133.F_ROWS)
def test_f_config_is_the_training_config_plus_the_crop(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    got, want = plain(resolved(m133.f_cfg_path(row))), plain(resolved(m133.f_train_cfg(row)))
    for block in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        assert want[block]['FOV_POINTS_ONLY'] is False and 'ALLOW_FOV_POINTS_ONLY' not in want[block]
        assert got[block].pop('FOV_POINTS_ONLY') is True and got[block].pop('ALLOW_FOV_POINTS_ONLY') is True
        want[block].pop('FOV_POINTS_ONLY')
        assert got[block]['DATASET'] == 'KittiDataset'
    assert got == want
    # the KITTI-target rule: the camera-FOV box filter at evaluation stays on
    assert got['DATA_CONFIG_TAR']['TEST']['BOX_FILTER']['FOV_FILTER'] is True


@pytest.mark.parametrize('row', m133.F_ROWS)
def test_f_swaps_are_item42_training_swaps(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    got = plain(resolved(m133.f_cfg_path(row)))
    swap = got['DATA_CONFIG'].get('TRAIN_FACTOR_SWAP')
    want = plain(resolved(m133.f_train_cfg(row)))['DATA_CONFIG'].get('TRAIN_FACTOR_SWAP')
    assert swap == want
    assert (swap is None) == (row == 'O')
    tar = dict(got['DATA_CONFIG_TAR'])
    assert not (keys_anywhere(tar) & set(PERTURBING))


# ---- FR: R1's retraining on cropped KITTI clouds (T05 item 133 FR, design fixed 2026-12-19 14:20 JST) -------------------
def test_fr_row_table():
    rows = [(r[0], r[1]) for r in m133.FR_ROW_TABLE]
    assert len(rows) == 24 and rows[:2] == [('R6', 666), ('R6', 667)]   # box scale first (the paper session's order)
    assert {r for r, _ in rows} == {'R6', 'OI', 'I', 'R5', 'R7', 'R11', 'R9', 'R8', 'OLN', 'PLN', 'LLN', 'C1LN'}
    assert all(s in (666, 667) for _, s in rows) and len(set(rows)) == 24
    assert len({r[3] for r in m133.FR_ROW_TABLE}) == len({r[4] for r in m133.FR_ROW_TABLE}) == 24
    assert not ({r[3] for r in m133.FR_ROW_TABLE} & {r[3] for r in m133.F_ROW_TABLE})


@pytest.mark.parametrize('row', m133.FR_ROWS)
def test_fr_config_is_generated_not_hand_edited(row):
    assert (TOOLS / m133.fr_cfg_path(row)).read_text() == m133.render_fr(row)


@pytest.mark.parametrize('row', m133.FR_ROWS)
def test_fr_config_is_the_full_cloud_config_plus_the_crop(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    got, want = plain(resolved(m133.fr_cfg_path(row))), plain(resolved(m133.FR_BASE[row]))
    for block in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        assert want[block]['FOV_POINTS_ONLY'] is False and 'ALLOW_FOV_POINTS_ONLY' not in want[block]
        assert got[block].pop('FOV_POINTS_ONLY') is True and got[block].pop('ALLOW_FOV_POINTS_ONLY') is True
        want[block].pop('FOV_POINTS_ONLY')
        assert got[block]['DATASET'] == 'KittiDataset'
    assert got == want
    assert got['DATA_CONFIG_TAR']['TEST']['BOX_FILTER']['FOV_FILTER'] is True
    # the evaluation side carries no training swap (val stays unperturbed, only cropped)
    assert not (keys_anywhere(dict(got['DATA_CONFIG_TAR'])) & set(PERTURBING))


@pytest.mark.parametrize('row', ['R5', 'R6', 'R7', 'R11', 'I', 'R8', 'R9'])
def test_fr_swap_rows_carry_one_training_swap(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    swap = plain(resolved(m133.fr_cfg_path(row)))['DATA_CONFIG']['TRAIN_FACTOR_SWAP']
    want = {'R5': 'PITCH_DEG', 'R6': 'GT_DIM_SCALE', 'R7': 'GT_IGNORE_BY_RANGE', 'R11': 'REFLECTION_DROP',
            'I': 'INTENSITY_MAP', 'R8': 'REGION_THIN', 'R9': 'REGION_THIN'}[row]
    assert want in swap
    if row in m133.FR_REGION:
        assert swap['REGION_THIN'] == {'SIDE': {'R8': 'foreground', 'R9': 'background'}[row], 'KEEP': 0.5}


@pytest.mark.parametrize('row', ['OI', 'I'])
def test_fr_intensity_rows_take_intensity_in_both_blocks(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    got = plain(resolved(m133.fr_cfg_path(row)))
    for block in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        assert got[block]['POINT_FEATURE_ENCODING']['used_feature_list'] == ['x', 'y', 'z', 'intensity']
    assert ('TRAIN_FACTOR_SWAP' in got['DATA_CONFIG']) == (row == 'I')


@pytest.mark.parametrize('row', sorted(m133.FR_LN_DATA))
def test_fr_ln_rows_train_on_the_f_rows_data_with_layer_norm(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    got = plain(resolved(m133.fr_cfg_path(row)))
    f = plain(resolved(m133.f_cfg_path(m133.FR_LN_DATA[row])))
    assert got['DATA_CONFIG'] == f['DATA_CONFIG'] and got['DATA_CONFIG_TAR'] == f['DATA_CONFIG_TAR']
    assert got['MODEL'].pop('NORM_SWAP') == {'TYPE': 'layer'} and 'NORM_SWAP' not in f['MODEL']
    assert got['MODEL'] == f['MODEL']


# ---- FE: the evaluation-only items on F's cropped checkpoints (T05 item 133 FE, design fixed 2026-12-19 14:55 JST) ----------
def test_fe_rows():
    for part in ('M', 'B'):
        rows = m133.fe_rows(part)
        body = rows[1:] if part == 'M' else rows
        assert len(body) == 24 and len({r[0] for r in rows}) == len(rows)
        assert {(r[1], r[2], r[4]) for r in body} == {(m133.fe_twin_path(part, row), m133.F_JOBS[(row, s)], st)
                                                     for row in m133.F_ROWS for s in m133.F_SEEDS for st in ('none', 'target')}
        assert all(r[3] == 152 for r in rows)
    first = m133.fe_rows('M')[0]   # procedure check 2: F's O seed 666 `none` on F's own config
    assert first[1:] == (m133.f_cfg_path('O'), 40943, 152, 'none')
    assert not any(r[1] == m133.f_cfg_path('O') for r in m133.fe_rows('B'))


def test_fe_jobs_are_f_table_jobs():
    # T05 item 133 F's results table (W&B runs b6sji31y ...): seed-major, O / P / L / C1
    want = dict(zip([(row, s) for s in (666, 667, 668) for row in ('O', 'P', 'L', 'C1')],
                    [40943, 40944, 40945, 40946, 40947, 40948, 40949, 40950, 41023, 41024, 41025, 41026]))
    assert m133.F_JOBS == want


@pytest.mark.parametrize('part', ['M', 'B'])
@pytest.mark.parametrize('row', m133.F_ROWS)
def test_fe_twin_is_generated_not_hand_edited(part, row):
    assert (TOOLS / m133.fe_twin_path(part, row)).read_text() == m133.render_fe(part, row)


@pytest.mark.parametrize('part', ['M', 'B'])
@pytest.mark.parametrize('row', m133.F_ROWS)
def test_fe_twin_is_the_f_config_plus_one_eval_cut(monkeypatch, part, row):
    monkeypatch.chdir(TOOLS)
    got, want = plain(resolved(m133.fe_twin_path(part, row))), plain(resolved(m133.f_cfg_path(row)))
    assert 'EVAL_FACTOR_SWAP' not in want['DATA_CONFIG_TAR']
    cut = got['DATA_CONFIG_TAR'].pop('EVAL_FACTOR_SWAP')
    assert got == want   # the crop stays in both blocks, the training swap and the model unchanged
    if part == 'M':      # M's KITTI cut, exactly as M's full-cloud twin and L_K's training swap
        m_tw = plain(resolved(m133.m_twin_path('K', row)))['DATA_CONFIG_TAR']['EVAL_FACTOR_SWAP']
        l_k = plain(resolved(m133.L_K_TRAIN))['DATA_CONFIG']['TRAIN_FACTOR_SWAP']
        assert cut == m_tw == {'RANGE_KEEP': l_k['RANGE_KEEP']}
    else:                # item 47's KITTI cut, exactly as its full-cloud twin and P_K's training swap
        import make_item47_configs as m47
        i47 = plain(resolved(m47.twin_path('K', row)))['DATA_CONFIG_TAR']['EVAL_FACTOR_SWAP']
        p_k = plain(resolved(m47.P_K_TRAIN))['DATA_CONFIG']['TRAIN_FACTOR_SWAP']
        assert cut == i47 == p_k and list(cut) == ['RING_THIN']
    assert got['DATA_CONFIG_TAR']['FOV_POINTS_ONLY'] is True and got['DATA_CONFIG_TAR']['TEST']['BOX_FILTER']['FOV_FILTER']


# ---- FRV: the evaluations of FR's checkpoints (T05 item 133 FR: full AdaBN, Appendix A's drop rule for R8 / R9) ------------
def test_fr_jobs_are_the_submitted_ones():
    # T05 item 133 FR's submission log (/home/koyama/data/item133/FR/submit_wave1.txt and submit_rest.txt), both seeds per row
    jobs = [41197, 41198, 41199, 41200, 41201, 41202, 41203, 41204, 41205, 41206, 41209, 41211,
            41212, 41213, 41298, 41321, 41323, 41326, 41330, 41331, 41339, 41341, 41350, 41351]
    assert m133.FR_JOBS == dict(zip([(r[0], r[1]) for r in m133.FR_ROW_TABLE], jobs))


def test_frv_adabn_rows_are_the_batchnorm_rows(monkeypatch):
    monkeypatch.chdir(TOOLS)
    rows = m133.frv_rows('A')
    assert len(rows) == 16 and len({r[0] for r in rows}) == 16
    assert all(r[3] == 152 and r[4] == 'target' for r in rows)
    assert {(r[1], r[2]) for r in rows} == {(m133.fr_cfg_path(row), m133.FR_JOBS[(row, s)])
                                           for row in m133.FR_BN_ROWS for s in m133.FR_SEEDS}
    for row in m133.FR_ROWS:   # AdaBN for every row that keeps BatchNorm; the LN rows have none to re-estimate
        assert ('NORM_SWAP' in plain(resolved(m133.fr_cfg_path(row)))['MODEL']) == (row not in m133.FR_BN_ROWS), row


def test_frv_drop_check_rows():
    rows = m133.frv_rows('D')
    assert rows[0][1:] == (m133.f_cfg_path('O'), 40943, 152, 'none')   # procedure check first, on F's own config
    body = rows[1:]
    assert len(body) == 8 and len({r[0] for r in rows}) == 9 and all(r[3:] == (152, 'none') for r in body)
    want = set()
    for s in m133.FR_SEEDS:
        for cut, row in (('bg', 'R9'), ('fg', 'R8')):
            want |= {(m133.frcut_twin_path(cut), m133.F_JOBS[('O', s)]), (m133.frcut_twin_path(cut), m133.FR_JOBS[(row, s)])}
    assert {(r[1], r[2]) for r in body} == want


@pytest.mark.parametrize('cut', ['bg', 'fg'])
def test_frcut_twin_is_generated_not_hand_edited(cut):
    assert (TOOLS / m133.frcut_twin_path(cut)).read_text() == m133.render_frcut(cut)


@pytest.mark.parametrize('cut', ['bg', 'fg'])
def test_frcut_twin_is_cropped_o_plus_the_rows_own_cut(monkeypatch, cut):
    monkeypatch.chdir(TOOLS)
    got, want = plain(resolved(m133.frcut_twin_path(cut))), plain(resolved(m133.f_cfg_path('O')))
    assert 'EVAL_OSENS2' not in want['DATA_CONFIG_TAR']
    arm = got['DATA_CONFIG_TAR'].pop('EVAL_OSENS2')
    assert got == want   # the crop, the model and the evaluator unchanged
    swap = plain(resolved(m133.fr_cfg_path(m133.FRCUT[cut])))['DATA_CONFIG']['TRAIN_FACTOR_SWAP']
    assert arm == {'REGION_THIN': swap['REGION_THIN'], 'BOX_MARGIN': swap['BOX_MARGIN']}
    assert arm['REGION_THIN'] == {'SIDE': {'bg': 'background', 'fg': 'foreground'}[cut], 'KEEP': 0.5}


@pytest.mark.parametrize('row', ['R8', 'R9'])
def test_region_rows_score_as_cropped_o(monkeypatch, row):
    """R8 / R9's checkpoints are scored on cropped O's twin: the same model and the same evaluation block as their own."""
    monkeypatch.chdir(TOOLS)
    got, o = plain(resolved(m133.fr_cfg_path(row))), plain(resolved(m133.f_cfg_path('O')))
    assert got['MODEL'] == o['MODEL'] and got['CLASS_NAMES'] == o['CLASS_NAMES']
    assert got['DATA_CONFIG_TAR'] == o['DATA_CONFIG_TAR']


# ---- FRP: IV-D's pitch reliance of the cropped oracle (T05 item 133 FRP): cropped O at OSENS-2's evaluation-time pitches ------
FRP_DEG = {'m2': -2.0, 'm1': -1.0, 'p1': 1.0, 'p2': 2.0}


def test_frp_rows():
    rows = m133.frv_rows('P')
    assert rows[0][1:] == (m133.f_cfg_path('O'), 40943, 152, 'none')   # unperturbed = the procedure check, first
    assert [r[1] for r in rows[1:]] == [m133.frpitch_twin_path(p) for p in FRP_DEG]
    assert all(r[2:] == (40943, 152, 'none') for r in rows) and len({r[0] for r in rows}) == 5


@pytest.mark.parametrize('p', sorted(FRP_DEG))
def test_frpitch_twin_is_generated_not_hand_edited(p):
    assert (TOOLS / m133.frpitch_twin_path(p)).read_text() == m133.render_frpitch(p)


@pytest.mark.parametrize('p', sorted(FRP_DEG))
def test_frpitch_twin_is_cropped_o_plus_osens2s_kitti_pitch(monkeypatch, p):
    monkeypatch.chdir(TOOLS)
    got, want = plain(resolved(m133.frpitch_twin_path(p))), plain(resolved(m133.f_cfg_path('O')))
    assert 'EVAL_OSENS2' not in want['DATA_CONFIG_TAR']
    arm = got['DATA_CONFIG_TAR'].pop('EVAL_OSENS2')
    assert got == want   # the crop, the model and the evaluator unchanged
    assert want['DATA_CONFIG_TAR']['FOV_POINTS_ONLY'] is True
    full = plain(resolved(m133.OSENS2_KITTI % p))
    assert arm == full['DATA_CONFIG_TAR']['EVAL_OSENS2']   # the perturbation of the column it replaces, exactly
    assert arm == {'PITCH_DEG': FRP_DEG[p], 'SENSOR_ORIGIN': [0.0, 0.0, 1.7], 'FORWARD_AXIS': 'x'}
    # the origin is the velodyne (raw origin) in the loader frame, i.e. SHIFT_COOR, the same in the cropped config
    assert arm['SENSOR_ORIGIN'] == [float(v) for v in want['DATA_CONFIG_TAR']['SHIFT_COOR']]
