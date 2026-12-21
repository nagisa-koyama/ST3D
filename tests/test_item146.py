"""Item 146 (experiments_md T05 §5 item 146), W->L_40: the eval-only twin, the direction wrapper and the reader's words."""
import json
import os
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
os.chdir(TOOLS)
import make_factorswap_pl_configs as fs  # noqa: E402
import make_item146_configs as m146  # noqa: E402
import item146_read as R  # noqa: E402


@pytest.fixture(scope='module')
def built():
    return m146.build()[1]


def test_twin_equals_the_waymo_oracle_outside_the_target_block(built):
    o = fs.plain(fs.load(m146.m136.W_ORACLE))
    for k in ('ROOT_DIR', 'LOCAL_RANK'):
        o.pop(k, None)
    assert {k: v for k, v in built.items() if k != 'DATA_CONFIG_TAR'} == {k: v for k, v in o.items() if k != 'DATA_CONFIG_TAR'}


def test_target_block_is_the_lyft40_val_block_at_rule_g(built):
    w = fs.plain(fs.load(fs.L40_ORACLE).DATA_CONFIG_TAR)
    t = dict(built['DATA_CONFIG_TAR'])
    assert t.pop('SHIFT_COOR') == [0.0, 0.0, 1.68] and w.pop('SHIFT_COOR') == [0.0, 0.0, 1.87]
    assert t == w and t['DATASET'] == 'LyftDataset' and t['LIDAR_CONFIG'] == 40 and t['DATA_SPLIT']['test'] == 'val'
    assert 'KEEP_FRAMES' not in t      # every Lyft-40 val frame, as O_L40 was scored


def test_rule_g_by_hand():
    # Waymo ground -0.021 (item 136) + O2's 0.0 - Lyft-40 -1.7055 (item 34) = 1.6845 -> 1.68
    assert m146.rule_g() == pytest.approx(1.68)
    assert m146.m136.G['waymo'] == -0.021 and m146.m136.src_shift() == 0.0
    assert m146.JOBS == (31624, 31811) and m146.EPOCH == 7


def test_written_file_is_current():
    assert open(m146.path_of()).read() == m146.render()


def test_rows():
    rows = m146.rows()
    assert [r[0] for r in rows[:3]] == [c[0] for c in m146.CHECKS]
    assert len(rows) == 7 and len({r[0] for r in rows}) == 7
    assert sorted((r[2], r[4]) for r in rows[3:]) == [(31624, 'none'), (31624, 'target'), (31811, 'none'), (31811, 'target')]
    assert all(r[1] == m146.path_of() and r[3] == 7 for r in rows[3:])
    for tag, cfg, job, epoch, stats, _ in m146.CHECKS:   # every check config exists and is resolvable
        assert os.path.exists(cfg), cfg


def test_direction_pairs():
    import item146_direction as D
    p = D.pairs()
    assert sum(v[0] == 'validate denser' for v in p.values()) == 4
    (name, (role, s, t, acc)), = [(k, v) for k, v in p.items() if v[0] == 'apply']
    assert name == 'W->L_40 at 1.68' and s == ('cfg', D.TWIN, None) and t == ('cfg', D.TWIN, 'TAR') and acc
    assert D.TWIN == m146.path_of()


def test_words():
    assert R.word([12.0, 11.0]) == 'helps'
    assert R.word([-3.0, -2.5]) == 'hurts'
    assert R.word([1.0, 2.5]) == 'does not help'
    assert R.word([0.5, 4.0]) == 'provisional'        # seeds 3.5 apart
    assert R.word([1.5, 3.0]) == 'provisional'        # mean over 2, one seed under


def rows_for(a, b, ok=True):
    rows = {}
    for i, s in enumerate(R.SEEDS):
        for st, v in (('none', a[i]), ('target', b[i])):
            rows['i146_%s_%s_s%d_%d' % (m146.NAME, st, s, m146.JOBS[i])] = dict(bev07=v, d307=v - 20, ok=ok, wandb='x')
    return rows


def test_r2_recovers_most_and_share():
    r = R.r2(rows_for([10.0, 12.0], [45.0, 46.0]), True)
    assert r['d'] == [35.0, 34.0] and r['word'].startswith('recovers most')
    assert r['share'] == pytest.approx(34.5 / ((76.6002 - 10 + 76.6579 - 12) / 2))


def test_r2_helps_below_half_and_blocked():
    assert R.r2(rows_for([40.0, 40.0], [43.0, 44.0]), True)['word'] == 'helps'
    assert R.r2(rows_for([40.0, 40.0], [43.0, 44.0]), False)['word'].startswith('NOT READ')
    assert R.r2(rows_for([40.0, 40.0], [43.0, 44.0], ok=False), True)['word'].startswith('NOT READ')


def write_dir(tmp, cls, n_star=4, n_cap=4, passed=True):
    d = tmp / 'direction'
    d.mkdir(parents=True)
    pair = dict(cls=cls, N_star=n_star, N_star20=n_star, N_cap=n_cap,
                rows=[dict(ratio=[0.5] * 13, bins_ok=0 if cls == 'sparser' else 13, min_ratio=0.5)])
    json.dump(dict(procedure_check={'kitti': {'passed': True}, 'waymo': {'passed': passed}},
                   validation={'passed': True}, pairs={'W->N (27807)': {}, 'W->L_40 at 1.68': pair}),
              open(d / 'item137_direction.json', 'w'))
    return tmp


def test_r1_words(tmp_path):
    assert R.r1(write_dir(tmp_path / 'a', 'sparser', 5, 4))['word'] == 'sparser: accumulation at min(N*, N_cap) = 4'
    assert R.r1(write_dir(tmp_path / 'b', 'denser'))['word'].startswith('denser: lattice thinning')
    assert 'goes to the user' in R.r1(write_dir(tmp_path / 'c', 'sparser', None, None))['word']
    assert R.r1(write_dir(tmp_path / 'd', 'sparser', passed=False))['word'].startswith('NOT READ')
    assert R.r1(tmp_path / 'e')['word'].startswith('NOT READ')
