"""Item 137 A and B eval-only twins (experiments_md 20261003_05 §5 item 137): the Lyft method rows P / L_L40 (L_40->N) and
P_L64 / L_L64 (L_64->N) scored on nuScenes val at rule G, as trained. CPU only; reads item 34's TRAIN-cloud ground heights.

Each twin must resolve to its row's own training config with exactly Lyft-40 P's nuScenes block swapped in and only
SHIFT_COOR changed. The heights are fixed here by hand, so a change of the stats files or the formula fails the test.
"""
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401
import make_item137_configs as m137  # noqa: E402

NAMES = [t[0] for t in m137.TWINS]
# rule G = g_src + S_src - g_tgt: Lyft-40 rows -1.7055 + 1.87 + 1.815 = 1.98; Lyft-64 rows -1.7590 + 2.04 + 1.815 = 2.10
SHIFT = {'p-on-nuscenes-ruleg': 1.98, 'll40-on-nuscenes-ruleg': 1.98, 'pl64-on-nuscenes-ruleg': 2.10,
         'll64-on-nuscenes-ruleg': 2.10}
JOBS = {'p-on-nuscenes-ruleg': (30312, 30363), 'll40-on-nuscenes-ruleg': (32273, 32274),
        'pl64-on-nuscenes-ruleg': (39935, 39939), 'll64-on-nuscenes-ruleg': (39937, 39941)}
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


def test_heights_and_jobs(monkeypatch):
    monkeypatch.chdir(TOOLS)
    assert {t[0]: t[3] for t in m137.TWINS} == JOBS
    for name, cfg, src, jobs, _ in m137.TWINS:
        assert m137.row_shift(cfg, src) == {'lyft40': 1.87, 'lyft64': 2.04}[src]
        assert m137.m135.rule_g(src, 'nuscenes') == SHIFT[name]


@pytest.mark.parametrize('name', NAMES)
def test_twin_is_generated_not_hand_edited(monkeypatch, name):
    monkeypatch.chdir(TOOLS)
    assert (TOOLS / m137.path_of(name)).read_text() == m137.render(name)


@pytest.mark.parametrize('name', NAMES)
def test_twin_is_the_row_with_the_nuscenes_block(monkeypatch, name):
    monkeypatch.chdir(TOOLS)
    _, cfg, src, jobs, _ = next(t for t in m137.TWINS if t[0] == name)
    got = plain(resolved(m137.path_of(name)))
    row = plain(resolved(cfg))
    block = plain(resolved(m137.P_L40))['DATA_CONFIG_TAR']
    tar = got.pop('DATA_CONFIG_TAR')
    row.pop('DATA_CONFIG_TAR')
    assert got == row                    # model, training block, post-processing: the row's own
    assert tar.pop('SHIFT_COOR') == [0.0, 0.0, SHIFT[name]]
    assert block.pop('SHIFT_COOR') == [0.0, 0.0, 1.75]
    assert tar == block                  # nothing else in the target block changes
    assert tar['DATASET'] == 'NuScenesDataset'
    assert got['MODEL']['POST_PROCESSING']['EVAL_METRIC'] == 'kitti'


def test_rows():
    rows = m137.rows()
    assert [r[0] for r in rows[:3]] == [c[0] for c in m137.CHECKS] and all(r[4] == 'none' for r in rows)
    assert len(rows) == 11 and len({r[0] for r in rows}) == 11
    for seed_i, seed in enumerate(m137.SEEDS):
        for name in NAMES:
            job = JOBS[name][seed_i]
            assert ('i137_%s_none_s%d_%d' % (name, seed, job), m137.path_of(name), job, 30, 'none') in rows
