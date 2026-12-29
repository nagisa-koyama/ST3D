"""Item 121's Lyft-64 lattice rows P_L64 / L_L64 against O_L64 (experiments_md 20261003_05 §5 item 121). CPU only. Run from
the repo root.

Each row is O_L64 (centerpoint-factorswap-lyft64-oracle.yaml, 31976's recipe) plus its own keys and nothing else, on the
RESOLVED configs: P adds KEEP_FRAMES and RING_PATTERN (PLATFORM '64', the v2 cache, HDL-32E's field of view); L adds the
same KEEP_FRAMES, RING_FOV_CUT (the same cache and field of view), the on-the-fly histograms matched to P's source in the
voxel grid, and the Lyft-40 L's two processors. The pinned files hash to
the configs' SHA256 when they exist."""
import copy
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: E402,F401

D = 'cfgs/da-ieee-access-analysis/factorswap-lyft64/'
ORACLE = D + 'centerpoint-factorswap-lyft64-oracle.yaml'
P = D + 'centerpoint-factorswap-lyft64-p-ringpattern.yaml'
L = D + 'centerpoint-factorswap-lyft64-l-latcount.yaml'
L40 = 'cfgs/da-ieee-access/centerpoint-global-recount-latcount-lyft40-lyft2nuscenes.yaml'
KEPT = '/home/koyama/data/lyft_rings/v2_64beam/kept_frames_v2_64beam.txt'
CACHE = '/home/koyama/data/lyft_rings/v2_64beam/rings_v2_64beam.pkl'


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def resolved(path):
    """The resolved config without its own top-level _BASE_CONFIG_ (the one key a child names differently)."""
    from pcdet.config import cfg_from_yaml_file
    c = plain(cfg_from_yaml_file(path, EasyDict()))
    c.pop('_BASE_CONFIG_', None)
    return c


@pytest.fixture(autouse=True)
def _tools(monkeypatch):
    monkeypatch.chdir(TOOLS)


def test_p_is_the_oracle_plus_its_two_keys():
    p, o = resolved(P), resolved(ORACLE)
    rp = p['DATA_CONFIG'].pop('RING_PATTERN')
    kf = p['DATA_CONFIG'].pop('KEEP_FRAMES')
    assert p == o
    assert kf['LIST'] == KEPT and len(kf['SHA256']) == 64
    assert {k: v for k, v in rp.items() if k != 'SHA256'} == {
        'PLATFORM': '64', 'RING_CACHE': CACHE, 'N_RINGS': 64, 'SPACING_DEG': 1.33, 'AZ_RES_DEG': 0.332,
        'TARGET_FOV_DEG': [-30.67, 10.67]}
    assert len(rp['SHA256']) == 64
    assert o['DATA_CONFIG']['LIDAR_CONFIG'] == 64 and o['DATA_CONFIG']['MAX_SWEEPS'] == 1
    assert o['OPTIMIZATION']['NUM_EPOCHS'] == 30


def test_l_is_the_oracle_plus_the_count_matched_thinning_on_ps_frames():
    l, o, p = resolved(L), resolved(ORACLE), resolved(P)
    dl = l['DATA_CONFIG']
    assert dl.pop('KEEP_FRAMES') == p['DATA_CONFIG']['KEEP_FRAMES']
    cut, rp = dl.pop('RING_FOV_CUT'), p['DATA_CONFIG']['RING_PATTERN']
    assert cut == {k: rp[k] for k in ('PLATFORM', 'RING_CACHE', 'SHA256', 'N_RINGS', 'SPACING_DEG', 'TARGET_FOV_DEG')}
    assert {k: dl.pop(k) for k in ('HIST_DIST_ON_THE_FLY', 'HIST_DIST_FRAMES', 'HIST_DIST_BINS', 'HIST_DIST_MAX_DIST',
                                   'HIST_DIST_REFERENCE_CFG', 'HIST_DIST_IN_GRID')} == {
        'HIST_DIST_ON_THE_FLY': True, 'HIST_DIST_FRAMES': 1000, 'HIST_DIST_BINS': 50, 'HIST_DIST_MAX_DIST': 75.0,
        'HIST_DIST_REFERENCE_CFG': P, 'HIST_DIST_IN_GRID': True}
    proc, oproc = dl.pop('DATA_PROCESSOR'), o['DATA_CONFIG'].pop('DATA_PROCESSOR')
    assert proc[:2] + proc[4:] == oproc
    assert proc[2:4] == [{'NAME': 'sample_points_hist_based', 'MIN_HIST_BIN_FRACTION': 0.01},
                         {'NAME': 'drop_empty_gt_boxes', 'MIN_POINTS': 1}]
    assert l == o


def test_l_uses_the_lyft40_ls_operators():
    l40 = resolved(L40)['DATA_CONFIGS']['LYFT_40BEAM']
    l = resolved(L)['DATA_CONFIG']
    names = [x['NAME'] for x in l['DATA_PROCESSOR']]
    assert names == [x['NAME'] for x in l40['DATA_PROCESSOR']]
    for k in ('HIST_DIST_ON_THE_FLY', 'HIST_DIST_FRAMES', 'HIST_DIST_BINS', 'HIST_DIST_MAX_DIST', 'HIST_DIST_IN_GRID'):
        assert l[k] == l40[k], k
    assert [x for x in l['DATA_PROCESSOR'] if x['NAME'] in ('sample_points_hist_based', 'drop_empty_gt_boxes')] == \
        [x for x in l40['DATA_PROCESSOR'] if x['NAME'] in ('sample_points_hist_based', 'drop_empty_gt_boxes')]


@pytest.mark.skipif(not (Path(KEPT).exists() and Path(CACHE).exists()), reason='the v2 cache is not on this machine')
def test_pinned_files_hash_to_the_configs():
    from pcdet.datasets.lyft import lyft_ring_pattern as RP
    p = resolved(P)['DATA_CONFIG']
    assert RP.file_sha256(KEPT) == p['KEEP_FRAMES']['SHA256']
    assert RP.file_sha256(CACHE) == p['RING_PATTERN']['SHA256']
    stems = RP.read_keep_list(KEPT, p['KEEP_FRAMES']['SHA256'])
    assert all(s.split('_')[0] in ('host-a101', 'host-a102') for s in stems)
