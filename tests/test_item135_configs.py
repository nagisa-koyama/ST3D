"""Item 135 eval-only twins (experiments_md 20261003_05 §5 item 135): the Lyft oracles O_L40 / O_L64 scored on nuScenes and
Lyft-64 val, as trained and under AdaBN. CPU only; reads item 34's TRAIN-cloud ground heights from /home/koyama/data.

Each twin must resolve to its oracle's config with exactly the target block swapped in: P's nuScenes block (Lyft-40 P,
30312 / 30363) or O_L64's Lyft-64 block, and only SHIFT_COOR changed where rule G applies. The rule G heights are fixed
here by hand from the measured grounds, so a change of the stats files or the formula fails the test.
"""
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401
import make_item135_configs as m135  # noqa: E402

NAMES = [t[0] for t in m135.TWINS]
# expected SHIFT_COOR z per twin: P's 1.75 kept; rule G = g_src + S_src - g_tgt with g_L40 -1.7055, g_L64 -1.7590,
# g_nus -1.815 (item 34's stats jobs) and S_src 1.87 (O_L40) / 2.04 (O_L64)
SHIFT = {'ol40-on-nuscenes-p': 1.75, 'ol40-on-nuscenes-ruleg': 1.98, 'ol40-on-lyft64-ruleg': 1.92,
         'ol64-on-nuscenes-ruleg': 2.10}
_CACHE = {}


def resolved(path):
    from pcdet.config import cfg_from_yaml_file
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = cfg_from_yaml_file(key, EasyDict())
    return _CACHE[key]


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k not in ('_BASE_CONFIG_', 'ROOT_DIR', 'LOCAL_RANK')}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def test_rule_g_arithmetic(monkeypatch):
    monkeypatch.chdir(TOOLS)
    assert abs(m135.ground('lyft40') - -1.7055) < 1e-3 and abs(m135.ground('lyft64') - -1.7590) < 1e-3
    assert m135.G_NUSCENES == -1.815
    assert {n: m135.rule_g(s, t) for n, s, t, g in m135.TWINS if g} == \
        {n: v for n, v in SHIFT.items() if n.endswith('ruleg')}


@pytest.mark.parametrize('name', NAMES)
def test_twin_is_generated_not_hand_edited(monkeypatch, name):
    monkeypatch.chdir(TOOLS)
    assert (TOOLS / m135.path_of(name)).read_text() == m135.render(name)


@pytest.mark.parametrize('name', NAMES)
def test_twin_is_the_oracle_with_the_target_block(monkeypatch, name):
    monkeypatch.chdir(TOOLS)
    _, src, target, g = next(t for t in m135.TWINS if t[0] == name)
    got = plain(resolved(m135.path_of(name)))
    oracle = plain(resolved(m135.ORACLE[src]))
    block = plain(resolved(m135.P_L40 if target == 'nuscenes' else m135.fs.L64_ORACLE))['DATA_CONFIG_TAR']
    tar = got.pop('DATA_CONFIG_TAR')
    oracle.pop('DATA_CONFIG_TAR')
    assert got == oracle                 # model, training block, post-processing: the oracle's
    assert tar.pop('SHIFT_COOR') == [0.0, 0.0, SHIFT[name]]
    old = block.pop('SHIFT_COOR')
    assert tar == block                  # nothing else in the target block changes
    assert (old[2] == SHIFT[name]) == (not g)
    assert tar['DATASET'] == {'nuscenes': 'NuScenesDataset', 'lyft64': 'LyftDataset'}[target]
    if target == 'lyft64':
        assert tar['LIDAR_CONFIG'] == 64
    assert got['MODEL']['POST_PROCESSING']['EVAL_METRIC'] == 'kitti'


def test_rows():
    rows = m135.rows()
    assert [r[0] for r in rows[:3]] == [c[0] for c in m135.CHECKS] and all(r[4] == 'none' for r in rows[:3])
    main = rows[3:]
    assert len(main) == 16 and len({r[0] for r in rows}) == len(rows)
    for tag, cfg, job, epoch, stats in main:
        name = next(n for n in NAMES if '_%s_' % n in tag)
        src = next(t[1] for t in m135.TWINS if t[0] == name)
        seed = int(tag.split('_s')[-1].split('_')[0])
        assert job == m135.JOBS[src][m135.SEEDS.index(seed)] and tag.endswith('_%d' % job)
        assert cfg == m135.path_of(name) and epoch == 30 and stats in ('none', 'target')
    assert {(r[0].split('_s6')[0], r[4]) for r in main} == {('i135_%s_%s' % (n, s), s) for n in NAMES
                                                            for s in ('none', 'target')}
    assert m135.JOBS == {'lyft40': (31978, 32128), 'lyft64': (31976, 32126)}
