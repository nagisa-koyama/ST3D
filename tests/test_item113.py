"""Item 113's rows, configs and reader (tools/analysis/item113_rows.py, item113_read.py; experiments_md 20261003_05 §5
item 113). CPU only, no dataset files. Run from the repo root.

As tests/test_item100_adabn_rows.py for item 100: the block adabn_eval.py takes its statistics from (the eval config's
DATA_CONFIG_TAR, TRAIN split) is the target's unperturbed one, and every evaluation config builds the model each checkpoint
was trained with (MODEL, classes, input features, range and voxel size). The jobs are written here independently of the
row table, from T05 (items 34, 68, 72, 73, 89, 91, 42a'), so a wrong row fails."""
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401
import item113_read as rd  # noqa: E402
import item113_rows as m  # noqa: E402
from test_item42_configs import PERTURBING, keys_anywhere, plain  # noqa: E402

_CACHE = {}


def resolved(path):
    from pcdet.config import cfg_from_yaml_file
    if path not in _CACHE:
        _CACHE[path] = cfg_from_yaml_file(path, EasyDict())
    return _CACHE[path]


# ---------------------------------------------------------------- row table
WANT = {  # part: {(row, seed): job}, from T05
    'K': {('Oi', 666): 37530, ('IM', 666): 37532, ('Oi', 667): 37541, ('IM', 667): 37662, ('Oi', 668): 37959,
          ('IM', 668): 37960},
    'W': {('Oi', 666): 37521, ('IM', 666): 37522, ('Oi', 667): 37663, ('IM', 667): 37678},
    'P': {('Oi', 666): 37533, ('IM', 666): 37709, ('Oi', 667): 37691, ('IM', 667): 37713},
    'G': {('Oi', 666): 37841, ('IM', 666): 37848, ('Oi', 667): 37869, ('IM', 667): 37877},
}
EPOCH = {'K': 152, 'W': 7, 'P': 115, 'G': 115, 'C': 20, 'S': 20, 'N': 20}


@pytest.mark.parametrize('part', ['K', 'W', 'P', 'G'])
def test_intensity_rows_cover_the_design(part):
    rows = [r for r in m.ROWS if r[0] == part]
    ada = {(r[1], r[2]): r[3] for r in rows if r[7] == 'target'}
    assert ada == WANT[part]
    assert all(r[4] == EPOCH[part] for r in rows)
    assert (rows[0][1], rows[0][2], rows[0][7]) == ('Oi', 666, 'none')     # the procedure check goes first
    nones = {(r[1], r[2]) for r in rows if r[7] == 'none'}
    assert nones == (set(WANT[part]) if part == 'K' else {('Oi', 666)})   # KITTI: every checkpoint checked as trained
    for r in rows:
        if r[7] == 'none':
            assert (r[0], r[1], r[2], 'none') in m.RECORDED


def test_control_ln_and_thinned_rows_cover_the_design():
    c = [r for r in m.ROWS if r[0] == 'C']
    assert {(r[1], r[2], r[3], r[7]) for r in c} == {('ctl_' + t, 666, 25743, s) for t in m.TARGETS
                                                      for s in ('none', 'target')}
    assert (c[0][1], c[0][7]) == ('ctl_p64', 'none')        # the first check reproduces a non-zero value (7.28)
    s = [r for r in m.ROWS if r[0] == 'S']
    assert {(r[1], r[2], r[3], r[7]) for r in s} == {('ctl_' + t, sd, j, st) for t in m.TARGETS
                                                      for sd, j in ((667, 31818), (668, 32207))
                                                      for st in ('none', 'target')}
    n = [r for r in m.ROWS if r[0] == 'N']
    assert {(r[1], r[2], r[3], r[7]) for r in n} == {('ln_' + t, sd, j, 'none') for t in m.TARGETS
                                                      for sd, j in ((666, 37409), (667, 37411), (668, 37413))}
    t = {(r[1], r[2], r[3], r[4]) for r in m.ROWS if r[0] == 'T'}
    assert t == {('ctlP', 666, 25743, 20), ('L', 666, 32289, 152), ('L', 667, 32290, 152), ('L', 668, 38102, 152),
                 ('P', 666, 32283, 152), ('P', 667, 32284, 152), ('P', 668, 38100, 152)}
    for r in m.ROWS:
        if r[0] in EPOCH:
            assert r[4] == EPOCH[r[0]], r
    for k in [('C', 'ctl_' + t, 666, 'none') for t in m.TARGETS] + [('T', 'ctlP', 666, 'none'), ('T', 'L', 666, 'none'),
                                                                     ('T', 'L', 667, 'none')]:
        assert k in m.RECORDED, k


def test_tags_and_output_dirs_are_unique():
    tags = [m.tag(r[0], r[1], r[2], r[3], r[7]) for r in m.ROWS]
    assert len(set(tags)) == len(tags)                  # adabn_eval keys its output by config + epoch: per-row tags
    paths = {str(m.result_pkl(r[0], r[1], r[2], r[3], r[4], r[5], r[7])) for r in m.ROWS}
    assert len(paths) == len(m.ROWS)
    assert all(' ' not in t for t in tags)              # the rule-A reader splits on white space


def test_rule_a_rows_are_the_pandaset_rows_with_their_device_and_cone():
    rows = m.rule_a_rows(m.PARTS)
    by = {r[0]: (r[2], r[3]) for r in rows}
    for t, (dev, cone) in by.items():
        if t.startswith('i113_P_') or '_p64_' in t:
            assert (dev, cone) == (0, False), t
        elif t.startswith('i113_G_') or '_pgt_' in t:
            assert (dev, cone) == (1, True), t
        else:
            raise AssertionError(t)
    assert len(rows) == 5 + 5 + 4 + 8 + 6               # P, G, C, S, N
    assert m.rule_a_rows(['K', 'W', 'T']) == []
    assert all(r[1].endswith('/result.pkl') for r in rows)


# ---------------------------------------------------------------- configs
ADA_CFGS = sorted({r[5] for r in m.ROWS if r[7] == 'target'})


@pytest.mark.parametrize('cfg_path', ADA_CFGS)
def test_statistics_block_is_the_unperturbed_target_train_split(monkeypatch, cfg_path):
    monkeypatch.chdir(TOOLS)
    cfg = resolved(cfg_path)
    assert cfg.get('DATA_CONFIG_TAR', None), 'adabn_eval would read DATA_CONFIG (the training block)'
    block = plain(cfg.DATA_CONFIG_TAR)
    assert not (keys_anywhere(block) & set(PERTURBING)), keys_anywhere(block) & set(PERTURBING)
    assert not any(k.startswith('HIST') or 'DENSITY' in k or 'CALIB' in k or 'INTENSITY_MAP' in k
                   for k in keys_anywhere(block))
    assert block['DATA_SPLIT']['train'] == 'train'
    names = [p['NAME'] for p in block['DATA_PROCESSOR']]
    assert not any('sample' in n or 'drop' in n or 'thin' in n or 'map_intensity' in n for n in names), names


@pytest.mark.parametrize('part', ['K', 'W', 'P', 'G'])
def test_intensity_eval_block_is_the_swap_rows_own_and_keeps_the_targets_intensity(monkeypatch, part):
    monkeypatch.chdir(TOOLS)
    ev, im = plain(resolved(m.EVAL_I[part])), plain(resolved(m.TRAIN_IM[part]))
    assert ev['DATA_CONFIG_TAR'] == im['DATA_CONFIG_TAR']      # the block that scored the swap rows in-run
    assert 'intensity' in ev['DATA_CONFIG_TAR']['POINT_FEATURE_ENCODING']['used_feature_list']
    key = im['DATA_CONFIG'].pop('TRAIN_FACTOR_SWAP')
    assert list(key) == ['INTENSITY_MAP']
    assert im == ev                                            # IM = O^i + the training-only key, nothing else


@pytest.mark.parametrize('t', m.TARGETS)
def test_control_twin_scores_in_the_target_oracles_block(monkeypatch, t):
    monkeypatch.chdir(TOOLS)
    tw, orc = plain(resolved(m.CTL[t])['DATA_CONFIG_TAR']), plain(resolved(m.TARGET_ORACLE[t])['DATA_CONFIG_TAR'])
    if t in ('l64', 'l40'):   # the gap row's rule-G heights (label-free), not the oracle's label-derived 2.04 / 1.87
        assert tw.pop('SHIFT_COOR') == [0.0, 0.0, {'l64': 1.69, 'l40': 1.64}[t]]
        orc.pop('SHIFT_COOR')
        assert tw['LIDAR_CONFIG'] == {'l64': 64, 'l40': 40}[t]
    else:
        assert tw['LIDAR_DEVICE'] == {'p64': 0, 'pgt': 1}[t]
        assert tw['EVAL_FOV_FILTER'] is (t == 'pgt')
    assert tw == orc


def test_pandargt_statistics_block_is_item_100s(monkeypatch):
    """PandarGT: plain full AdaBN on the block item 100 used (flash2flash's DATA_CONFIG_TAR), no mask and no crop."""
    monkeypatch.chdir(TOOLS)
    import item100_adabn_rows as i100
    want = plain(resolved(i100.EVAL['G'])['DATA_CONFIG_TAR'])
    assert plain(resolved(m.CTL['pgt'])['DATA_CONFIG_TAR']) == want
    xyzi = plain(resolved(m.EVAL_I['G'])['DATA_CONFIG_TAR'])
    xyzi['POINT_FEATURE_ENCODING']['used_feature_list'] = ['x', 'y', 'z']
    assert xyzi == want                                         # the intensity rows' block differs by the feature only


def _voxel(block):
    return [p for p in block['DATA_PROCESSOR'] if p['NAME'] == 'transform_points_to_voxels'][0]['VOXEL_SIZE']


@pytest.mark.parametrize('row', m.ROWS, ids=lambda r: m.tag(r[0], r[1], r[2], r[3], r[7]))
def test_eval_config_builds_the_trained_model(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    ev, tr = resolved(row[5]), resolved(row[6])
    assert plain(ev.MODEL) == plain(tr.MODEL)
    assert list(ev.CLASS_NAMES) == list(tr.CLASS_NAMES)
    e, t = plain(ev.DATA_CONFIG_TAR), plain(tr.DATA_CONFIG)
    assert e['POINT_FEATURE_ENCODING']['used_feature_list'] == t['POINT_FEATURE_ENCODING']['used_feature_list']
    assert e['POINT_CLOUD_RANGE'] == t['POINT_CLOUD_RANGE']
    assert _voxel(e) == _voxel(t)
    if row[0] in ('K', 'T'):                                    # KITTI targets: the camera-FOV filter, 360-degree input
        assert e['TEST']['BOX_FILTER']['FOV_FILTER'] is True and e['FOV_POINTS_ONLY'] is False
    if row[0] == 'N':
        assert plain(ev.MODEL)['NORM_SWAP'] == {'TYPE': 'layer'}


@pytest.mark.parametrize('t', m.TARGETS)
def test_ln_twin_is_the_control_twin_plus_the_swap(monkeypatch, t):
    monkeypatch.chdir(TOOLS)
    ln, ctl = plain(resolved(m.LN_TWIN[t])), plain(resolved(m.CTL[t]))
    assert ln['MODEL'].pop('NORM_SWAP') == {'TYPE': 'layer'}
    assert ln == ctl


def test_p_pattern_twin_is_p_ks_training_cut_on_the_oracle_base(monkeypatch):
    monkeypatch.chdir(TOOLS)
    import yaml
    twin = yaml.safe_load(open(TOOLS / m.TWIN_P))
    pk = yaml.safe_load(open(TOOLS / m.P_K))
    assert twin['_BASE_CONFIG_'] == m.KITTI_ORACLE
    assert twin['DATA_CONFIG_TAR']['EVAL_FACTOR_SWAP'] == pk['DATA_CONFIG']['TRAIN_FACTOR_SWAP']
    base, tw = plain(resolved(m.KITTI_ORACLE)), plain(resolved(m.TWIN_P))
    cut = tw['DATA_CONFIG_TAR'].pop('EVAL_FACTOR_SWAP')
    assert tw == base                                           # the oracle base plus the key only
    pkr = plain(resolved(m.P_K))
    assert pkr['DATA_CONFIG'].pop("TRAIN_FACTOR_SWAP") == cut
    assert pkr == base                                          # P_K = the base plus its training cut only
    # the same val cut as item 39 B2 (c) (the control on nuScenes' lattice, 45.07): the two KITTI blocks are equal
    assert plain(resolved(m.TWIN_P)['DATA_CONFIG_TAR']) == plain(resolved(m.TWIN_CTL_P)['DATA_CONFIG_TAR'])


def test_l_twin_is_42a_primes_with_l_ks_cut(monkeypatch):
    monkeypatch.chdir(TOOLS)
    tw, lk = plain(resolved(m.TWIN_L)), plain(resolved(m.L_K))
    assert tw['DATA_CONFIG_TAR'].pop('EVAL_FACTOR_SWAP') == lk['DATA_CONFIG'].pop('TRAIN_FACTOR_SWAP')
    assert tw == lk


# ---------------------------------------------------------------- reader
def fake_log(bev=(90.0, 80.0, 75.0), d3=(70.0, 60.0, 55.0), ped=(50.0, 40.0, 35.0), car05=(95.0, 90.0, 85.0),
             loaded='237/237', stats=(1000, 3712, 'train'), fov=True, swapped=None, not_updated=0, bbox=12.0):
    f = lambda v: ', '.join('%.4f' % x for x in v)  # noqa: E731
    L = ['wandb: Run data is saved locally in /storage/wandb/run-20261208_010101-abcd1234',
         '[x] cfg.DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER: %s' % fov]
    if swapped:
        L.append("[norm_swap] {'TYPE': 'layer'}: %d BatchNorm layers replaced" % swapped)
    L += ['Not updated weight x: (1,)'] * not_updated
    L.append('[2026] INFO]  ==> Done (loaded %s)' % loaded)
    if stats:
        L.append('[adabn] statistics from %d of %d %s frames of KittiDataset (stride 3), eval-mode view' % stats)
    L += ['Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:%s' % f((bbox,) * 3), 'bev  AP:%s' % f(bev), '3d   AP:%s' % f(d3),
          'aos  AP:1, 1, 1', 'Car AP_R40@0.70, 0.50, 0.50:', 'bbox AP:1, 1, 1', 'bev  AP:%s' % f(car05),
          '3d   AP:%s' % f(car05), 'Pedestrian AP_R40@0.50, 0.50, 0.50:', 'bbox AP:1, 1, 1', 'bev  AP:%s' % f(ped),
          '3d   AP:%s' % f(ped)]
    return '\n'.join(L)


def test_parse_log_reads_the_moderate_column_of_the_last_block():
    text = fake_log(bev=(1.0, 2.0, 3.0)) + '\n' + fake_log(bev=(90.0, 81.1, 70.0), ped=(9.0, 8.0, 7.0))
    v = rd.parse_log(text)
    assert v['car'][0] == 81.1 and v['ped'][0] == 8.0 and v['car05'][0] == 90.0
    assert v['loaded'] == (237, 237) and v['stats'] == (1000, 3712, 'train') and v['fov_filter']
    assert v['wandb'] == 'abcd1234'
    assert rd.parse_log(fake_log(fov=False))['fov_filter'] is False


def test_parse_rule_a_takes_the_rule_a_cells():
    car = ('i113_C_ctl_p64_s666_25743_none                      1.11 /   0.50      7.28 /   3.52   IoU 0.5:'
           '     2.00 /   1.00     9.10 /   8.20\n'
           'i113_C_ctl_pgt_s666_25743_ada                       (no predictions yet: /x/result.pkl)')
    v = rd.parse_rule_a(car, 'Car')
    assert v == {'i113_C_ctl_p64_s666_25743_none': {'car': (7.28, 3.52), 'car05': (9.10, 8.20)}}
    p = rd.parse_rule_a('i113_P_Oi_s666_37533_ada   10.00 /   9.00     51.27 /  43.72', 'Pedestrian')
    assert p == {'i113_P_Oi_s666_37533_ada': {'ped': (51.27, 43.72)}}


def test_words_at_their_boundaries():
    assert rd.word_term([2.0, 2.0, 2.0]) == 'detected (+)'
    assert rd.word_term([1.99, 1.99]) == 'not detected'
    assert rd.word_term([5.0, -0.5, 4.0]) == 'not detected'                 # signs differ
    assert rd.word_term([1.0, 4.1]) == 'detected, sign only (+)'           # mean 2.55, 3.1 apart
    assert rd.word_term([-2.0, -2.0]) == 'detected (-)'
    assert rd.word_ped([3.0, 3.0, 3.0], floor=2.9) == 'detected (+)'
    assert rd.word_ped([3.0, 3.0, 3.0], floor=3.1) == 'not detected'
    assert rd.share_class(1 / 3) == 'most of the term goes under AdaBN'
    assert rd.share_class(0.34) == 'AdaBN removes part of the term'
    assert rd.share_class(2 / 3) == 'most of the term stays under AdaBN'
    assert rd.share_class(-0.1) == 'the term reverses under AdaBN'
    r, per, w = rd.share_word([1.0, 10.0], [10.0, 10.0])
    assert abs(r - 0.55) < 1e-9 and w == 'AdaBN removes part of the term, seeds disagree'
    assert rd.word_spread(3.0, 26.28).startswith('the seeds agree')
    assert rd.word_spread(13.14, 26.28) == 'the seeds already differ on their own clouds'
    assert rd.word_spread(5.0, 26.28) == 'reported as is, no verdict'


def test_the_records_behind_the_gap_row():
    rec = rd.records_kitti_waymo()
    for t in rd.PRINTED_GAP:
        om = sum(x[0] for x in rd.ORACLE[t]) / len(rd.ORACLE[t])
        cm = sum(v[0] for v in rd.CONTROL[t].values()) / len(rd.CONTROL[t])
        assert round(om - cm, 1) == rd.PRINTED_GAP[t], t     # the printed gaps: oracle seed mean - control seed mean
    assert round(rec['kitti']['control_ada_mean'], 2) == 65.77 and round(rec['waymo']['control_ada_mean'], 2) == 45.12
    assert {s: v[0] for s, v in rd.AS_TRAINED_CAR['K'].items()} == {s: m.RECORDED[('K', 'Oi', s, 'none')][0]
                                                                    for s in (666, 667, 668)}
    assert {s: v[1] for s, v in rd.AS_TRAINED_CAR['K'].items()} == {s: m.RECORDED[('K', 'IM', s, 'none')][0]
                                                                    for s in (666, 667, 668)}


def _write_part(tmp, part, value, status=0, **kw):
    """Logs for every row of a part: `value(row, seed, stats)` -> Car BEV moderate."""
    (tmp / 'logs').mkdir(exist_ok=True)
    lines = []
    for r in m.ROWS:
        if r[0] != part:
            continue
        t = m.tag(r[0], r[1], r[2], r[3], r[7])
        b = value(r[1], r[2], r[7])
        (tmp / 'logs' / (t + '.log')).write_text(fake_log(bev=(b + 5, b, b - 5), ped=(b / 2 + 1, b / 2, b / 2 - 1),
                                                          stats=(1000, 3712, 'train') if r[7] == 'target' else None,
                                                          **kw))
        lines.append('%s %d /x.pth' % (t, status))
    with open(tmp / 'status.txt', 'a') as f:
        f.write('\n'.join(lines) + '\n')


def _k_value(row, seed, stats):
    if stats == 'none':
        return m.RECORDED[('K', row, seed, 'none')][0]
    return {'Oi': 80.0, 'IM': 75.0}[row] + (seed - 666) * 0.1


def test_part_k_reads_when_every_check_passes(tmp_path):
    _write_part(tmp_path, 'K', _k_value)
    res = rd.readings(*rd.load(tmp_path))
    assert res['not_read'] == {}
    c = res['units']['K']['car']
    assert [round(x, 6) for x in c['term_ada']] == [5.0, 5.0, 5.0] and c['word_ada'] == 'detected (+)'
    assert c['term'] == pytest.approx([6.7251, 19.0436, 22.7299])
    assert c['r'] == pytest.approx(5 / 16.1662, abs=1e-4)                       # 0.309: the lowest third
    assert c['share_word'] == 'most of the term goes under AdaBN, seeds disagree'   # seed 666: 5 / 6.73 = 0.74
    assert res['units']['K']['ped']['word_ada'] == 'detected (+)'                  # Ped term 2.5 > floor 0.1
    assert rd.main is not None and 'K' in res['parts_present']


@pytest.mark.parametrize('spoil', ['check', 'loaded', 'stats', 'exit', 'fov'])
def test_part_k_is_not_read_when_a_check_fails(tmp_path, spoil):
    v = _k_value
    kw = {}
    if spoil == 'check':
        v = lambda row, seed, st: _k_value(row, seed, st) + (0.06 if (row, seed, st) == ('IM', 667, 'none') else 0)  # noqa
    elif spoil == 'loaded':
        kw = dict(loaded='236/237')
    elif spoil == 'fov':
        kw = dict(fov=False)
    _write_part(tmp_path, 'K', v, status=1 if spoil == 'exit' else 0, **kw)
    if spoil == 'stats':
        t = m.tag('K', 'IM', 668, 37960, 'target')
        p = tmp_path / 'logs' / (t + '.log')
        p.write_text(p.read_text().replace('statistics from 1000 of', 'statistics from 999 of'))
    res = rd.readings(*rd.load(tmp_path))
    assert 'K' in res['not_read'] and 'K' not in res['units']


def test_part_c_gates_each_target_and_reads_rule_a(tmp_path):
    def v(row, seed, st):
        t = row[4:]
        if st == 'none':
            return {'p64': 1.0, 'l64': 8.8222, 'l40': 12.2349, 'pgt': 0.5}[t]
        return 40.0
    _write_part(tmp_path, 'C', v)
    car, ped = [], []
    for t, ra in (('p64', 7.2801), ('pgt', 0.0356)):
        for st, val in (('none', ra), ('ada', 30.0)):
            tg = 'i113_C_ctl_%s_s666_25743_%s' % (t, st)
            car.append('%s   1.00 /  0.50   %.4f /  1.00   IoU 0.5:  2.00 /  1.00   %.2f /  1.00' % (tg, val, val + 1))
            ped.append('%s   1.00 /  0.50   0.20 /  0.10' % tg)
    (tmp_path / 'rulea_Car_C.txt').write_text('\n'.join(car))
    (tmp_path / 'rulea_Pedestrian_C.txt').write_text('\n'.join(ped))
    res = rd.readings(*rd.load(tmp_path))
    # PandarGT's as-scored bbox check (12.4904) fails with the fake log's 12.0; the other three targets are read
    assert set(res['not_read']) == {'C_pgt'}
    c = res['units']['C']
    assert set(c) == {'p64', 'l64', 'l40'}
    assert c['p64']['ada'][666][0] == 30.0 and c['l64']['ada'][666][0] == 40.0
    assert c['l40']['gap_ada_s666'] == pytest.approx((76.6002 + 76.6579) / 2 - 40.0)
    assert c['l64']['word'] == 'one seed: no word'
