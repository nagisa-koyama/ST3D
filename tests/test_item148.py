"""Item 148 (experiments_md T05 §5 item 148): the P_s->N lattice term at a third seed and against a 2.0-deg lattice. Rows and
result paths, the calibration rule, the words, the training-log gates and the reader end to end on made-up logs."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
os.chdir(TOOLS)
import item148_rows as R  # noqa: E402
import item148_read as RD  # noqa: E402
import item148_calibrate as CAL  # noqa: E402


def test_rows_tags_and_configs():
    rs = R.check_rows()
    assert len(rs) == 8 and {r[2] for r in rs} == {28034, 31539} and all(r[3] == 115 for r in rs)
    for t, cfg, job, epoch, st in rs + R.rows('S2', 668, 41999):
        chk, row, tgt, stats, seed, j = R.parse_tag(t)
        assert (j, stats) == (job, st) and cfg == R.cfg(row, tgt)
        assert os.path.exists(cfg) or row == 'S2'
    # P and S2 share PandaSet-64's twin; L has its own
    assert R.P64_CFG['S2'] == R.P64_CFG['P'] != R.P64_CFG['L']
    assert R.parse_tag('i147_w1-on-kitti_none_s666_26398') is None


def test_result_pkl_matches_the_layout_adabn_eval_wrote_for_item42a():
    old = ('/home/koyama/code/ST3D/output/da-ieee-access-analysis/factorswap-pandaset/centerpoint-factorswap-pandaset-evalonly-'
           'p-on-spin/i42a_P_P_s666_28034/eval/epoch_115/i42a_P_P_s666_28034/result.pkl')
    assert os.path.exists(old)
    t = 'i148chk_P_p64_target_s666_28034'
    assert R.result_pkl(t) == old.replace('i42a_P_P_s666_28034', t)
    old_nus = ('/home/koyama/code/ST3D/output/da-ieee-access/centerpoint-ringpattern-pandaset2nuscenes/i47BP_P_none_s666_28034/'
               'eval/epoch_115/i47BP_P_none_s666_28034')
    assert os.path.isdir(old_nus)
    assert R.result_pkl('i148_P_nus_none_s666_28034') == old_nus.replace('i47BP_P_none_s666_28034',
                                                                         'i148_P_nus_none_s666_28034') + '/result.pkl'


def test_records_equal_their_sources():
    rows = json.load(open('/home/koyama/data/item47/item47_read.json'))['rows']
    for (row, seed, tgt, st), rec in R.RECORDS.items():
        if tgt == 'nus':
            assert rows['i47BP_%s_%s_s%d_%d' % (row, st, seed, R.RECORD_JOBS[(row, seed)])]['val']['bev07'] == rec
    ra = json.load(open('/home/koyama/data/item42a/rule_a_iou_32414.json'))
    for r in ra:
        if r['row'] in ('P', 'L'):
            assert R.RECORDS[(r['row'], r['seed'], 'p64', 'target' if r['adabn'] else 'none')] == r['rule_A'][0]


def test_calibration_rule():
    assert CAL.next_step(0.25, 18000, 15377) == round(0.25 * 18000 / 15377, 3)
    assert CAL.accepted(15377 * 1.019, 15377) and not CAL.accepted(15377 * 1.021, 15377)
    assert CAL.accepted(15377 * 0.981, 15377) and not CAL.accepted(15377 * 0.979, 15377)


def test_calibration_config_merges_onto_P(tmp_path):
    sys.path.insert(0, '.')
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    p = tmp_path / 's2.yaml'
    p.write_text(CAL.cfg_text(0.263))
    a, b = EasyDict(), EasyDict()
    cfg_from_yaml_file(str(p), a)
    cfg_from_yaml_file(CAL.P_CFG, b)
    assert a.DATA_CONFIG.RING_PATTERN.SPACING_DEG == 2.0 and a.DATA_CONFIG.RING_PATTERN.AZ_RES_DEG == 0.263
    for k in ('LABEL_CACHE', 'TARGET_FOV_DEG'):
        assert a.DATA_CONFIG.RING_PATTERN[k] == b.DATA_CONFIG.RING_PATTERN[k]
    a.DATA_CONFIG.RING_PATTERN.update(SPACING_DEG=1.33, AZ_RES_DEG=0.332)
    a.pop('_BASE_CONFIG_', None); b.pop('_BASE_CONFIG_', None)
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.mark.parametrize('ds,w', [([6.0, 6.5, 5.9], '+'), ([3.8, 3.8, 0.5], '+ (sign only)'), ([1.0, 1.5, 1.2], 'not interpreted'),
                                  ([5.0, -1.0, 5.0], 'not interpreted'), ([-3.0, -2.5, -4.0], '-'), ([2.0, None, 3.0], 'missing')])
def test_word(ds, w):
    assert RD.word(ds) == w


@pytest.mark.parametrize('a,b,j', [('+', 'not interpreted', "nuScenes' spacing"), ('not interpreted', '+', 'line structure'),
                                   ('+', '+ (sign only)', 'both'), ('- (sign only)', '+', 'the coarser lattice is better'),
                                   ('not interpreted', 'not interpreted', 'n.d.'), ('not interpreted', '-', 'n.d.')])
def test_joint(a, b, j):
    assert RD.joint(a, b) == j


def _log(car, stats=None, wandb='abcdefgh', cols_equal=True):
    c = [car] * 3 if cols_equal else [car + 1, car, car - 1]
    out = ['==> Done (loaded 300/300)', 'Run data is saved locally in /x/run-20261222_000000-%s' % wandb]
    if stats:
        out.append('[adabn] statistics from 1000 of 28130 train frames')
    out += ['Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:1.0, 1.0, 1.0', 'bev  AP:%.4f, %.4f, %.4f' % tuple(c),
            '3d   AP:10.0, 10.0, 10.0']
    return '\n'.join(out) + '\n'


def _train_log(row, seed, az=0.263, sampler=None, batch=6):
    s = seed == 668 if sampler is None else sampler
    out = ['[x train.py 179  INFO]  global batch size: %d (3 per GPU x 2 GPUs)' % batch,
           '[x train.py 183  INFO]  sync_bn          False', '[x train.py 183  INFO]  seed             %d' % seed,
           '[x train.py 183  INFO]  ddp_sampler_seed %s' % s, '[x test.py 243  INFO]  Epoch 115 has been evaluated']
    if row == 'L':
        out += ['point calibration: measured pandaset over 1000 frames, 96500 pts/frame in range inside the voxel grid (z included)',
                'point calibration: measured pandaset over 1000 frames, 15380 pts/frame in range inside the voxel grid (z included)']
    if row == 'S2':
        out += ['[x config.py 13  INFO]  cfg.DATA_CONFIG.RING_PATTERN.SPACING_DEG: 2.0',
                '[x config.py 13  INFO]  cfg.DATA_CONFIG.RING_PATTERN.AZ_RES_DEG: %s' % ('%.3f' % az).rstrip('0')]
    return '\n'.join(out) + '\n'


def _setup(out, p668=(33.0, 33.0), s2=None, check_off=0.0):
    """Made-up scores: P - L as trained +6, AdaBN +4 at seed 668; S2 between P and L (nuScenes) by s2 = (none, target)."""
    (out / 'logs').mkdir(exist_ok=True)
    tl = out / 'trainlogs'
    tl.mkdir(exist_ok=True)
    status, rule_a = [], []
    for t, cfg, job, epoch, st in R.check_rows():
        _, row, tgt, _, seed, _ = R.parse_tag(t)
        v = R.RECORDS[(row, seed, tgt, st)] + 0.01 + (check_off if (row, tgt, st) == ('P', 'nus', 'none') else 0)
        (out / 'logs' / (t + '.log')).write_text(_log(1.0 if tgt == 'p64' else v, stats=st == 'target'))
        status.append('%s 0 /ckpt' % t)
        if tgt == 'p64':
            rule_a.append('%s  1.0 1.0 %.2f 50.00  IoU 0.5: 1.0 1.0 1.0 1.0' % (t, v))
    jobs = {('P', 668): 41965, ('L', 668): 41966, ('S2', 666): 42001, ('S2', 667): 42002, ('S2', 668): 42003}
    nus = {('P', 668): p668, ('L', 668): (27.0, 29.0)}
    s2 = s2 or (31.0, 31.5)
    for seed in (666, 667, 668):
        nus[('S2', seed)] = s2
    for (row, seed), job in jobs.items():
        (tl / ('error_%d_x.txt' % job)).write_text(_train_log(row, seed))
        for t, cfg, j, epoch, st in R.rows(row, seed, job):
            tgt = R.parse_tag(t)[2]
            v = nus[(row, seed)][st == 'target'] if tgt == 'nus' else 50.0
            (out / 'logs' / (t + '.log')).write_text(_log(1.0 if tgt == 'p64' else v, stats=st == 'target'))
            status.append('%s 0 /ckpt' % t)
            if tgt == 'p64':
                rule_a.append('%s  1.0 1.0 %.2f 50.00  IoU 0.5: 1.0 1.0 1.0 1.0' % (t, v))
    (out / 'status.txt').write_text('\n'.join(status) + '\n')
    (out / 'rulea_Car_1.txt').write_text('\n'.join(rule_a) + '\n')
    json.dump(dict(accepted_az=0.263, trials=[dict(az=0.263, bins_outside=[])]), open(out / 'cal.json', 'w'))


def _read(out):
    r = subprocess.run([sys.executable, str(TOOLS / 'analysis/item148_read.py'), '--out', str(out), '--train_logs',
                        str(out / 'trainlogs'), '--cal', str(out / 'cal.json')], capture_output=True, text=True)
    return r, json.load(open(out / 'read_item148.json'))


def test_reader_end_to_end(tmp_path):
    _setup(tmp_path)
    r, res = _read(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert res['checks_passed']
    # A: records +6.04 / +6.53, seed 668 33 - 27 = +6 as trained; AdaBN +3.83 / +3.78, 33 - 29 = +4
    assert res['A']['nus_none']['per_seed'] == [6.0398, 6.5258, 6.0] and res['A']['nus_none']['word'] == '+'
    assert res['A']['nus_target']['word'] == '+' and res['A']['nus_target']['seed668_vs_666_667']['inside'] is False
    # B: S2 = 31 / 31.5 at every seed: (a) P - S2 about +2.9 / +3.3 as trained, (b) S2 - L about +3.1
    b = res['B']['nus_none']
    assert b['word_a'] == '+' and b['word_b'] == '+' and b['joint'] == 'both' and b['main']
    assert res['B']['nus_target']['joint'] in ("nuScenes' spacing", 'both', 'line structure', 'n.d.')


def test_reader_words_for_s2_at_P(tmp_path):
    _setup(tmp_path, s2=(34.0, 33.3))           # S2 = P: (a) not interpreted, (b) S2 - L +6 -> line structure
    r, res = _read(tmp_path)
    assert res['B']['nus_none']['joint'] == 'line structure', r.stdout


def test_failed_check_withholds_words(tmp_path):
    _setup(tmp_path, check_off=0.2)
    r, res = _read(tmp_path)
    assert r.returncode == 1 and not res['checks_passed']
    assert res['A']['nus_none']['word'] == 'checks failed' and res['B']['nus_none']['joint'] is None


@pytest.mark.parametrize('kw,what', [(dict(sampler=False), 'ddp_sampler_seed True'), (dict(batch=12), 'global batch'),
                                     (dict(az=0.27), 'AZ_RES_DEG 0.263')])
def test_training_gates(tmp_path, kw, what):
    _setup(tmp_path)
    (tmp_path / 'trainlogs' / 'error_42003_x.txt').write_text(_train_log('S2', 668, **kw))
    r, res = _read(tmp_path)
    assert r.returncode == 1 and any(what in p for p in res['problems']), res['problems']


def test_s2_config_is_the_accepted_calibration():
    cal = json.load(open('/home/koyama/data/item148/cal/calibration.json'))
    assert cal['passed'] and cal['accepted_az'] == 0.242
    acc = [t for t in cal['trials'] if t['az'] == cal['accepted_az']][0]
    assert CAL.accepted(acc['count'], cal['p_count']) and acc['bins_outside'] == []
    text = open(CAL.S2_CFG).read()
    assert CAL.S2_CFG == R.NUS_CFG['S2']
    assert text.endswith(CAL.cfg_text(cal['accepted_az']))
    sys.path.insert(0, '.')
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    a, b = EasyDict(), EasyDict()
    cfg_from_yaml_file(CAL.S2_CFG, a)
    cfg_from_yaml_file(CAL.P_CFG, b)
    assert (a.DATA_CONFIG.RING_PATTERN.SPACING_DEG, a.DATA_CONFIG.RING_PATTERN.AZ_RES_DEG) == (2.0, 0.242)
    a.DATA_CONFIG.RING_PATTERN.update(SPACING_DEG=1.33, AZ_RES_DEG=0.332)
    a.pop('_BASE_CONFIG_', None); b.pop('_BASE_CONFIG_', None)
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
