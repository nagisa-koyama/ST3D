"""Item 136 eval-only twins (experiments_md 20261003_05 §5 item 136): the Waymo oracle O2 (31624 / 31811) scored on KITTI and
Lyft-64 val, as trained and under AdaBN. CPU only; reads item 34's Lyft-64 ground from /home/koyama/data.

Each twin must resolve to the Waymo oracle's config with exactly the target block swapped in (the N->K control's KITTI block,
FOV box filter on; or O_L64's Lyft-64 block) and only SHIFT_COOR changed, to rule G's value fixed here by hand.
"""
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401
import make_item136_configs as m136  # noqa: E402

NAMES = [t[0] for t in m136.TWINS]
# rule G = g_waymo -0.021 + S_waymo 0.0 - g_tgt (KITTI -1.771, Lyft-64 -1.7590)
SHIFT = {'w-on-kitti-ruleg': 1.75, 'w-on-lyft64-ruleg': 1.74}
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
    assert m136.G == {'waymo': -0.021, 'kitti': -1.771} and m136.src_shift() == 0.0
    assert {n: m136.rule_g(t) for n, t in m136.TWINS} == SHIFT


@pytest.mark.parametrize('name', NAMES)
def test_twin_is_generated_not_hand_edited(monkeypatch, name):
    monkeypatch.chdir(TOOLS)
    assert (TOOLS / m136.path_of(name)).read_text() == m136.render(name)


@pytest.mark.parametrize('name', NAMES)
def test_twin_is_the_waymo_oracle_with_the_target_block(monkeypatch, name):
    monkeypatch.chdir(TOOLS)
    target = dict(m136.TWINS)[name]
    got = plain(resolved(m136.path_of(name)))
    oracle = plain(resolved(m136.W_ORACLE))
    block = plain(resolved(m136.N2K if target == 'kitti' else m136.fs.L64_ORACLE))['DATA_CONFIG_TAR']
    tar = got.pop('DATA_CONFIG_TAR')
    oracle.pop('DATA_CONFIG_TAR')
    assert got == oracle                 # model, Waymo training block, post-processing: the oracle's
    assert tar.pop('SHIFT_COOR') == [0.0, 0.0, SHIFT[name]]
    assert block.pop('SHIFT_COOR')[2] != SHIFT[name]
    assert tar == block                  # nothing else in the target block changes
    if target == 'kitti':
        assert tar['DATASET'] == 'KittiDataset' and tar['TEST']['BOX_FILTER']['FOV_FILTER'] is True
        assert tar['FOV_POINTS_ONLY'] is False
    else:
        assert tar['DATASET'] == 'LyftDataset' and tar['LIDAR_CONFIG'] == 64
    assert got['MODEL']['POST_PROCESSING']['EVAL_METRIC'] == 'kitti'


def test_n2k_check_config_block_is_the_kitti_twin_block(monkeypatch):
    """The KITTI AdaBN procedure check (25743 through the N->K config) uses the same KITTI block as W->K, except the height."""
    monkeypatch.chdir(TOOLS)
    a = plain(resolved(m136.N2K))['DATA_CONFIG_TAR']
    b = plain(resolved(m136.path_of('w-on-kitti-ruleg')))['DATA_CONFIG_TAR']
    a.pop('SHIFT_COOR'), b.pop('SHIFT_COOR')
    assert a == b


def test_rows():
    rows = m136.rows()
    assert [r[:5] for r in rows[:3]] == [c[:5] for c in m136.CHECKS]
    main = rows[3:]
    assert len(main) == 8 and len({r[0] for r in rows}) == len(rows)
    for tag, cfg, job, epoch, stats in main:
        seed = int(tag.split('_s')[-1].split('_')[0])
        assert job == m136.JOBS[m136.SEEDS.index(seed)] and tag.endswith('_%d' % job)
        assert cfg in [m136.path_of(n) for n in NAMES] and epoch == 7 and stats in ('none', 'target')
    assert m136.JOBS == (31624, 31811)
