"""Item 75's readings (tools/analysis/item75_read.py; experiments_md 20261003_05 §5 item 75). Run from the repo root."""
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item75_read as m  # noqa: E402


def shares(src=0.80, tgt=0.70):
    s = lambda e: dict(resolutions={'188x188': dict(mean=e, std=0.01), '376x376': dict(mean=e, std=0.01)},  # noqa: E731
                       rings={'0-10': dict(mean=e / 2, std=0.0)})
    return dict(sets=dict(src_aug=s(src), src_noaug=s(src), tgt_train=s(tgt), tgt_val=s(tgt)))


def ap(far_share=(70.0, 71.0, 72.0), far_own=(64.0, 64.0, 64.0), reproduced=True, own_logged=None):
    rows = []
    for name, far in (('own', far_own), ('share', far_share)):
        for s, f in zip(m.SEEDS, far):
            rings = [dict(bev=80.0, **{'3d': 40.0}), dict(bev=85.0, **{'3d': 40.0}), dict(bev=f, **{'3d': 30.0}),
                     dict(bev=f, **{'3d': 30.0}), dict(bev=20.0, **{'3d': 10.0})]
            logged = (own_logged or m.ADA_LOGGED)[s] if name == 'own' else 60.0
            rows.append(dict(row=name, seed=s, rings=rings, pooled={'bev': logged, '3d': 30.0}, logged_bev=logged,
                             reproduced=reproduced))
    return dict(rows=rows)


def test_premise_words():
    assert m.premise(shares(0.80, 0.70)) == (pytest.approx(-0.10), 'the shares differ')
    assert m.premise(shares(0.80, 0.77))[1] == 'the shares do not differ'


def test_reading_words():
    o_far = m.O_FAR
    assert o_far == pytest.approx((83.6975 + 70.2921 + 84.2891 + 66.8559) / 4)
    r = m.readings(shares(), ap(far_share=(70.0, 71.0, 72.0)))            # Delta +6..+8, G ~12.3: R ~0.57
    assert r['problems'] == [] and r['H'] == 'supports' and r['R'] == pytest.approx(7.0 / (o_far - 64.0))
    assert m.readings(shares(), ap(far_share=(65.0, 63.0, 64.5)))['H'] == 'against'      # mean +0.17
    assert m.readings(shares(), ap(far_share=(60.0, 61.0, 61.5)))['H'] == 'widens'
    assert m.readings(shares(), ap(far_share=(68.0, 67.5, 63.0)))['H'] == 'partly'       # mean +2.17, R 0.18
    assert m.word([2.5, 2.5, 2.5], [12.0, 12.0, 12.0])[1] == 'partly'                     # R 0.21, above 2
    assert m.word([7.0, 7.0, -0.1], [12.0, 12.0, 12.0])[1] == 'partly'                     # R 0.38 and a seed below
    assert m.word([7.0, 7.0, 6.5], [12.0, 12.0, 12.0])[1] == 'supports'


def test_nothing_is_read_when_a_check_fails():
    assert m.readings(shares(), ap(reproduced=False))['H'] == 'not read'
    bad = dict(m.ADA_LOGGED); bad[667] += 0.06
    r = m.readings(shares(), ap(own_logged=bad))
    assert r['H'] == 'not read' and any('identity' in p for p in r['problems'])
    a = ap(); a['rows'] = [x for x in a['rows'] if not (x['row'] == 'share' and x['seed'] == 668)]
    assert 'share_s668 not scored' in m.readings(shares(), a)['problems']


def test_resolve_log(tmp_path):
    log = tmp_path / 'own_s666.log'
    log.write_text('wandb: Run data is saved locally in /storage/wandb/run-20261129_170000-abcd1234\n'
                   'Car AP_R40@0.70, 0.70, 0.70:\nbbox AP:1.0, 2.0, 3.0\nbev  AP:70.1, 63.0041, 61.0\n3d   AP:30.0, 28.0, 27.0\n'
                   'Result is save to /storage/out/eval/epoch_20/i75_own_s666\n')
    r = m.resolve_log('own_s666', log)
    assert r['status'] == 'ok' and r['row'] == 'own' and r['seed'] == 666 and r['logged_bev'] == 63.0041
    assert r['logged_3d'] == 28.0 and r['wandb'] == 'abcd1234'
    assert r['result'] == '/home/koyama/data/out/eval/epoch_20/i75_own_s666/result.pkl'
    assert m.resolve_log('share_s667', tmp_path / 'missing.log')['status'] == 'no log'


def test_n2w_takes_o_from_the_ap_file_and_the_identity_from_item_74a():
    a = ap(own_logged=m.ADA_LOGGED_N2W)
    for s, far in ((666, 70.0), (667, 66.0)):
        rings = [dict(bev=90.0, **{'3d': 60.0}), dict(bev=85.0, **{'3d': 55.0}), dict(bev=far, **{'3d': 40.0}),
                 dict(bev=far, **{'3d': 40.0}), dict(bev=30.0, **{'3d': 20.0})]
        a['rows'].append(dict(row='O', seed=s, rings=rings, pooled={'bev': 65.9, '3d': 51.8}, logged_bev=65.9,
                              reproduced=True))
    r = m.readings(shares(), a, 'n2w')
    assert r['problems'] == [] and r['O_far'] == pytest.approx(68.0)
    assert r['gap_far'] == [pytest.approx(4.0)] * 3                                   # 68 - own's 64
    assert m.readings(shares(), a, 'n2k')['problems']                                 # 74a's values are not 41a's on KITTI
    a['rows'] = [x for x in a['rows'] if not (x['row'] == 'O' and x['seed'] == 667)]
    assert 'O_s667 not scored' in m.readings(shares(), a, 'n2w')['problems']
    assert m.main(['x', 'read', 'a', 'b', '--pair', 'k2w']) == 2
