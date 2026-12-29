"""Item 147 (experiments_md T05 §5 item 147): same-target pairs of opposite direction. Twins, rows, the direction wrapper's
pairs and the PandaSet-64 target, the reader's words and the reader end to end on made-up logs."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
os.chdir(TOOLS)
import make_factorswap_pl_configs as fs  # noqa: E402
import make_item147_configs as m147  # noqa: E402
import item147_rows as R  # noqa: E402
import item147_read as RD  # noqa: E402

# rule G by hand: g_src + S_src - g_tgt, grounds Waymo -0.021, KITTI -1.771, Lyft-40 -1.7055, Lyft-64 -1.7590,
# PandaSet-64 -0.3042; S_src W 0.0, L40 1.87, L64 2.04, P 0.30
HEIGHTS = {('W1', 'K'): 1.75, ('W1', 'P64'): 0.28, ('W1', 'L64'): 1.74, ('W1', 'L40'): 1.68,
           ('W2', 'K'): 1.75, ('W2', 'P64'): 0.28, ('W2', 'L64'): 1.74, ('W2', 'L40'): 1.68,
           ('L40', 'K'): 1.94, ('L40', 'W'): 0.19, ('L40', 'P64'): 0.47, ('L40', 'L64'): 1.92,
           ('L64', 'K'): 2.05, ('L64', 'W'): 0.30, ('L64', 'P64'): 0.59, ('L64', 'L40'): 1.99,
           ('P2', 'K'): 1.77, ('P2', 'W'): 0.02, ('P2', 'L64'): 1.75, ('P2', 'L40'): 1.70}


def test_twins_are_the_twenty_and_on_disk_as_generated():
    assert sorted(R.twins()) == sorted(HEIGHTS)
    for s, t in R.twins():
        assert open(R.twin_path(s, t)).read() == m147.render(s, t), (s, t)


@pytest.mark.parametrize('s,t', sorted(HEIGHTS))
def test_twin_is_its_source_outside_the_target_block_and_the_target_block_at_rule_g(s, t):
    body = yaml.safe_load(open(R.twin_path(s, t)))
    src = fs.plain(fs.load(R.SRC[s]['cfg']))
    for k in ('ROOT_DIR', 'LOCAL_RANK'):
        src.pop(k, None)
    assert {k: v for k, v in body.items() if k != 'DATA_CONFIG_TAR'} == \
        {k: v for k, v in src.items() if k != 'DATA_CONFIG_TAR'}
    tb = fs.plain(fs.load(R.TGT[t]['cfg']).DATA_CONFIG_TAR)
    got = dict(body['DATA_CONFIG_TAR'])
    assert got.pop('SHIFT_COOR') == [0.0, 0.0, HEIGHTS[(s, t)]]
    tb.pop('SHIFT_COOR')
    assert got == tb
    assert m147.rule_g(s, t) == pytest.approx(HEIGHTS[(s, t)])


def test_target_blocks_are_the_usual_protocols():
    k = fs.plain(fs.load(R.TGT['K']['cfg']).DATA_CONFIG_TAR)
    assert k['DATASET'] == 'KittiDataset' and k['TEST']['BOX_FILTER']['FOV_FILTER'] is True and k['FOV_POINTS_ONLY'] is False
    p = fs.plain(fs.load(R.TGT['P64']['cfg']).DATA_CONFIG_TAR)
    assert p['DATASET'] == 'PandasetDataset' and int(p['LIDAR_DEVICE']) == 0 and not p.get('EVAL_FOV_FILTER', False)
    assert fs.plain(fs.load(R.TGT['L64']['cfg']).DATA_CONFIG_TAR)['LIDAR_CONFIG'] == 64
    assert fs.plain(fs.load(R.TGT['L40']['cfg']).DATA_CONFIG_TAR)['LIDAR_CONFIG'] == 40
    assert fs.plain(fs.load(R.TGT['W']['cfg']).DATA_CONFIG_TAR)['DATASET'] == 'WaymoDataset'


def test_one_gpu_waymo_detector_differs_from_o2_only_outside_the_model():
    a, b = fs.plain(fs.load(R.SRC['W1']['cfg'])), fs.plain(fs.load(R.SRC['W2']['cfg']))
    for k in ('MODEL', 'OPTIMIZATION', 'DATA_CONFIG', 'CLASS_NAMES'):
        assert a[k] == b[k], k


def test_reused_pairs_have_item147s_twin():
    for (s, t), (path, pat, old) in R.REUSED.items():
        assert yaml.safe_load(open(old)) == yaml.safe_load(open(R.twin_path(s, t))), (s, t)
        assert Path(path).exists()


def test_rows_follow_the_plan():
    assert R.plan([]) == {'K': ['W1', 'W2'], 'L64': ['W1', 'W2']}
    tags = [r[0] for r in R.rows(['K', 'L64'], [])]
    assert len(tags) == 8 and all(t.startswith('i147_w1-on-') for t in tags)
    p = R.plan(['L64', 'P64'])
    assert p['L64'] == ['W1', 'L40', 'P2', 'W2'] and p['P64'] == ['W1', 'L40', 'L64', 'W2'] and p['K'] == ['W1', 'W2']
    rows = R.rows(list(R.TGT), list(R.TGT))
    assert len({r[0] for r in rows}) == len(rows)
    for tg, cfg, job, epoch, st in rows:
        assert Path(cfg).exists() and st in R.STATS
        s = next(k for k in R.SRC if '_%s-on-' % R.SRC[k]['short'] in '_' + tg[5:])
        t = next(k for k in R.TGT if '-on-%s_' % R.TGT[k]['short'] in tg)
        assert R.SRC[s]['dataset'] != R.TGT[t]['dataset'] and (s, t) not in R.REUSED
        assert job in R.SRC[s]['jobs'] and epoch == R.SRC[s]['epoch']
    assert R.main_source('pandaset64') == 'P2' and R.SRC['P1']['jobs'] is None
    assert [c[0] for c in R.checks([])] == [k for k, v in R.CHECKS.items() if v[7] == 'always']
    ra = R.rule_a_rows(['P64'], ['P64'])
    assert ra[0][0] == 'i147chk_OPown_none_s666_26389' and all(r[2] == 0 and r[3] is False for r in ra)
    assert all('-on-pandaset64_' in r[0] for r in ra[1:]) and len(ra) == 1 + 16


def test_kept_targets():
    c = {(d, t): 'sparser' for d, t in R.direction_pairs()}
    assert R.kept_targets(c) == []
    c[('waymo', 'L64')] = 'denser'
    assert R.kept_targets(c) == ['L64']


def test_words():
    assert RD.word([2.0, 9.0]) == 'gains'
    assert RD.word([-2.5, -2.0]) == 'hurts'
    assert RD.word([0.5, 4.0]) == 'sign only (+)'
    assert RD.word([-1.5, 1.0]) == 'does not gain'
    assert RD.word([1.5, 3.0]) == 'n.d.'
    assert RD.word([1.0, None]) == 'not read'
    assert RD.direction_reading(['gains'], ['does not gain', 'hurts']) == 'follows the direction'
    assert RD.direction_reading(['hurts'], ['gains']) == 'against the direction'
    assert RD.direction_reading(['gains'], ['gains']) == 'no direction split'
    assert RD.direction_reading(['gains'], ['n.d.']) == 'no direction split'
    assert RD.contrast('gains', 'hurts') == 'direction' and RD.contrast('does not gain', 'gains') == 'against'
    assert RD.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_direction_wrapper_pairs_and_the_pandaset_target():
    import item147_direction as D
    import item137_direction_parity as M
    p = D.pairs()
    assert len(p) == 20 and sum(v[0] == 'apply' for v in p.values()) == 16
    assert p['L_40->L_64'][1] == ('cfg', R.twin_path('L40', 'L64'), 'LYFT_40BEAM')
    b = M.block(p['W->P_s'][2])
    jobs, fov = M.target_jobs(b, 2)
    assert fov == M.FOV360 and len(jobs) == 2 and jobs[0][0] == 'pandaset' and jobs[0][1][2] == 0
    h = M.target_frame(jobs[0])
    assert h['V1'].sum() > 10000
    with pytest.raises(AssertionError):
        M.target_jobs(dict(b, LIDAR_DEVICE=1), 2)


def _log(car, cols_equal=True, stats=None, kitti=False, wandb='abcdefgh'):
    c = [car[0]] * 3 if cols_equal else [car[0] + 1, car[0], car[0] - 1]
    out = ['==> Done (loaded 300/300)', 'Run data is saved locally in /x/run-20261222_000000-%s' % wandb]
    if stats:
        out.append('[adabn] statistics from 1000 of 3402 train frames')
    if kitti:
        out.append('DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER: True')
    out += ['Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:1.0, 1.0, 1.0', 'bev  AP:%.4f, %.4f, %.4f' % tuple(c),
            '3d   AP:%.4f, %.4f, %.4f' % (car[1], car[1], car[1])]
    return '\n'.join(out) + '\n'


def test_reader_end_to_end(tmp_path):
    out = tmp_path
    cls = {R.direction_name(d, t): 'sparser' for d, t in R.direction_pairs()}
    for k in ('W->L_64', 'P_s->L_64', 'W->L_40', 'L_64->L_40', 'P_s->L_40'):
        cls[k] = 'denser'                 # Lyft-40 gets no sparser source, so only Lyft-64 is kept
    pairs = {k: dict(cls=v, rows=[dict(N=1, bins_ok=13 if v == 'denser' else 3, min_ratio=1.1, ratio=[1.0] * 13)])
             for k, v in cls.items()}
    for name, (path, key) in R.RECORDED_R1.items():
        pairs[name] = json.load(open(path))['pairs'][key]
    (out / 'direction').mkdir()
    direction = dict(procedure_check={'kitti': {'passed': True}, 'waymo': {'passed': True}}, validation={'passed': True},
                     pairs=pairs)
    json.dump(direction, open(out / 'direction' / 'item137_direction.json', 'w'))
    (out / 'logs').mkdir()
    status = []
    vals = {}
    for tag, cfg, job, epoch, st in R.checks(['K', 'L64']):
        rec = R.CHECKS[tag]
        vals[tag] = ((rec[4] + 0.01, 1.0), st, 'nuscenes2kitti' in cfg)
    # W1: as trained 50 / 51, AdaBN +0.5 / +1.0 on Lyft-64 (does not gain); +6 / +7 on KITTI (gains); P2 on Lyft-64 +3 / +4
    plan = {('w1', 'kitti'): (50, 6, 7), ('w1', 'lyft64'): (50, 0.5, 1.0), ('op2', 'lyft64'): (40, 3, 4)}
    for (s, t), (a, d6, d7) in plan.items():
        src = next(k for k in R.SRC if R.SRC[k]['short'] == s)
        for seed, dd in ((666, d6), (667, d7)):
            job = R.SRC[src]['jobs'][R.SEEDS.index(seed)]
            vals['i147_%s-on-%s_none_s%d_%d' % (s, t, seed, job)] = ((a, 20.0), 'none', t == 'kitti')
            vals['i147_%s-on-%s_target_s%d_%d' % (s, t, seed, job)] = ((a + dd, 21.0), 'target', t == 'kitti')
    for tag, (car, st, kitti) in vals.items():
        (out / 'logs' / (tag + '.log')).write_text(_log(car, cols_equal=not kitti, stats=st == 'target', kitti=kitti))
        status.append('%s 0 /ckpt' % tag)
    (out / 'status.txt').write_text('\n'.join(status) + '\n')
    (out / 'rulea_Car_1.txt').write_text('i147chk_OPown_none_s666_26389  81.60  69.00  81.68  69.30  IoU 0.5: 1.0 1.0 1.0 1.0\n')
    r = subprocess.run([sys.executable, str(TOOLS / 'analysis/item147_read.py'), '--out', str(out)], capture_output=True,
                       text=True)
    res = json.load(open(out / 'read_item147.json'))
    assert res['kept'] == ['L64'], r.stdout + r.stderr
    assert all(c['passed'] for c in res['checks']), res['checks']
    assert res['pairs']['W1->K']['word'] == 'gains'
    assert res['pairs']['W1->L64']['word'] == 'does not gain' and res['pairs']['W1->L64']['direction'] == 'denser'
    assert res['pairs']['P2->L64']['word'] == 'gains' and res['pairs']['P2->L64']['direction'] == 'denser'
    assert res['pairs']['L40->L64']['reused'] and res['pairs']['L40->L64']['word'] == 'gains'      # item 135's +12.2 / +12.0
    assert res['pairs']['W2->L64']['reused'] and res['pairs']['W2->L64']['main'] is False
    assert res['R3']['L64']['reading'] == 'no direction split'          # P2 (denser) gains
    assert res['R4']['W1/W2 on L64']['words'][0] == 'does not gain'
    assert r.returncode == 0, r.stdout + r.stderr
    # a recorded R1 pair that does not reproduce withholds R1, and with it the kept targets
    bad = json.loads(json.dumps(direction))
    bad['pairs']['W->K']['rows'][0]['ratio'][0] += 0.01
    json.dump(bad, open(out / 'direction' / 'item137_direction.json', 'w'))
    subprocess.run([sys.executable, str(TOOLS / 'analysis/item147_read.py'), '--out', str(out)], capture_output=True)
    res = json.load(open(out / 'read_item147.json'))
    assert res['R1']['read'] is False and res['kept'] == [] and res['R1']['recorded_reproduced']['W->K'] is False
    json.dump(direction, open(out / 'direction' / 'item137_direction.json', 'w'))
    # a failed procedure check withholds every word
    (out / 'logs' / 'i147chk_OL64own_none_s666_31976.log').write_text(_log((60.0, 1.0)))
    r = subprocess.run([sys.executable, str(TOOLS / 'analysis/item147_read.py'), '--out', str(out)], capture_output=True,
                       text=True)
    res = json.load(open(out / 'read_item147.json'))
    assert r.returncode == 1 and all(p['word'] == 'not read' for p in res['pairs'].values())
