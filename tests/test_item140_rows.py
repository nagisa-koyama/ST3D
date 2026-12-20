"""Item 140 rows (experiments_md 20261003_05 §5 item 140): the Lyft-40 / Lyft-64 lattice and equal-density runs on nuScenes val
under full AdaBN, for Fig. 5. CPU only.

Every row of a pair must re-estimate its statistics on the same block as the source-only detector's AdaBN row of item 135,
and every row must write its own output folder (adabn_eval keys the folder by config + extra_tag + epoch + eval_tag).
"""
import sys
from pathlib import Path

from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401
import make_item140_rows as m140  # noqa: E402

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


def tar(cfg):
    return plain(resolved(cfg))['DATA_CONFIG_TAR']


def test_rows_jobs_and_tags():
    rows = m140.rows()
    assert len(rows) == 12 and len({r[0] for r in rows}) == 12
    assert [r[0] for r in rows[:4]] == [c[0] for c in m140.CHECKS]
    assert [r[4] for r in rows] == ['none'] * 3 + ['target'] * 9
    assert {r[0]: r[2] for r in rows[4:]} == {
        'i140_p-own_target_s666_30312': 30312, 'i140_ll40-own_target_s666_32273': 32273,
        'i140_pl64_target_s666_39935': 39935, 'i140_ll64_target_s666_39937': 39937,
        'i140_p-own_target_s667_30363': 30363, 'i140_ll40-own_target_s667_32274': 32274,
        'i140_pl64_target_s667_39939': 39939, 'i140_ll64_target_s667_39941': 39941}
    assert all(r[3] == 30 for r in rows)
    # one output folder per row: adabn_eval writes output/<group>/<stem>/<extra_tag>/eval/epoch_30/<eval_tag>, and the
    # runner passes the row's tag as both
    assert len({(r[1], r[0]) for r in rows}) == 12


def test_configs_are_the_ones_behind_the_as_trained_values(monkeypatch):
    monkeypatch.chdir(TOOLS)
    cfg = {r[0]: r[1] for r in m140.ROWS}
    assert cfg['p-own'] == 'cfgs/da-ieee-access/centerpoint-ringpattern-lyft40-lyft2nuscenes.yaml'
    assert cfg['ll40-own'] == 'cfgs/da-ieee-access/centerpoint-global-recount-latcount-lyft40-lyft2nuscenes.yaml'
    assert cfg['pl64'] == 'cfgs/da-ieee-access-analysis/item137/centerpoint-item137-pl64-on-nuscenes-ruleg.yaml'
    assert cfg['ll64'] == 'cfgs/da-ieee-access-analysis/item137/centerpoint-item137-ll64-on-nuscenes-ruleg.yaml'
    for c in cfg.values():
        assert (TOOLS / c).is_file()


def test_each_pair_shares_the_source_only_adabn_block(monkeypatch):
    monkeypatch.chdir(TOOLS)
    cfg = {r[0]: r[1] for r in m140.ROWS}
    l40 = tar(m140.m135.path_of('ol40-on-nuscenes-p'))         # O_L40's AdaBN row at 1.75 (item 135 pair 1)
    l64 = tar(m140.m135.path_of('ol64-on-nuscenes-ruleg'))     # O_L64's AdaBN row at 2.10 (item 135 pair 3)
    assert l40['SHIFT_COOR'] == [0.0, 0.0, 1.75] and l64['SHIFT_COOR'] == [0.0, 0.0, 2.10]
    assert l40['DATASET'] == l64['DATASET'] == 'NuScenesDataset'
    assert tar(cfg['p-own']) == l40 and tar(cfg['ll40-own']) == l40
    assert tar(cfg['pl64']) == l64 and tar(cfg['ll64']) == l64
    assert tar(m140.CHECKS[3][1]) == l64


def test_checks_cover_every_row_family():
    checks = {c[0]: c for c in m140.CHECKS}
    cfgs = {c[1] for c in m140.CHECKS}
    for name, cfg, jobs, *_ in m140.ROWS:
        # the as-trained path of each config is checked, except ll64, whose twin differs from pl64's only in the model
        # and training blocks (the eval block is the same, tested above)
        assert cfg in cfgs or name == 'll64'
    assert [c[4] for c in m140.CHECKS] == ['none', 'none', 'none', 'target']
    assert checks['i140chk_P_own_none_s666_30312'][5] == m140.ROWS[0][4][0]
    assert checks['i140chk_LL40_own_none_s666_32273'][5] == m140.ROWS[1][4][0]
    assert checks['i140chk_PL64_twin_none_s666_39935'][5] == m140.ROWS[2][4][0]
