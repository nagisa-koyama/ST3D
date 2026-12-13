"""Item 127's two-platform Lyft rows P_L (lattice) and L_L (equal density) against 25781's config
(centerpoint-global-lyft2nuscenes.yaml), on the RESOLVED configs (experiments_md 20261003_05 §5 item 127). CPU only; run
from the repo root.

P_L = 25781 with, per platform, the density keys and processor removed and KEEP_FRAMES + RING_PATTERN added (Lyft-64's
block = item 121's P_L64's). L_L = 25781 with, per platform, KEEP_FRAMES (P_L's), the count reference (P_L's same platform,
in grid), drop_empty_gt_boxes after the thinning, and on Lyft-64 RING_FOV_CUT (item 121's L's). The check-only config =
P_L without KEEP_FRAMES / RING_PATTERN. Pinned files hash to the configs' SHA256 when they exist."""
import copy
import os
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: E402,F401

D = 'cfgs/da-ieee-access/'
BASE = D + 'centerpoint-global-lyft2nuscenes.yaml'
P = D + 'centerpoint-ringpattern-v2-lyft2nuscenes.yaml'
L = D + 'centerpoint-global-recount-latcount-v2-lyft2nuscenes.yaml'
CHK = 'cfgs/da-ieee-access-analysis/item127/centerpoint-lyft-nothinning-check.yaml'
P64 = 'cfgs/da-ieee-access-analysis/factorswap-lyft64/centerpoint-factorswap-lyft64-p-ringpattern.yaml'
L64 = 'cfgs/da-ieee-access-analysis/factorswap-lyft64/centerpoint-factorswap-lyft64-l-latcount.yaml'
BLOCKS = ('LYFT_40BEAM', 'LYFT_64BEAM')
HIST = {'HIST_DIST_ON_THE_FLY', 'HIST_DIST_FRAMES', 'HIST_DIST_BINS', 'HIST_DIST_MAX_DIST'}


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def resolved(path):
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        c = plain(cfg_from_yaml_file(path, EasyDict()))
    finally:
        os.chdir(cwd)
    c.pop('_BASE_CONFIG_', None)
    return c


def names(proc):
    return [p['NAME'] for p in proc]


def test_p_l_is_25781_with_the_density_keys_replaced_by_the_lattice():
    b, p = resolved(BASE), resolved(P)
    for k in b:
        if k != 'DATA_CONFIGS':
            assert p[k] == b[k], k
    assert set(p['DATA_CONFIGS']) == set(b['DATA_CONFIGS']) == set(BLOCKS)
    for blk in BLOCKS:
        bb, pb = copy.deepcopy(b['DATA_CONFIGS'][blk]), copy.deepcopy(p['DATA_CONFIGS'][blk])
        assert HIST <= set(bb) and not HIST & set(pb), blk
        assert {'KEEP_FRAMES', 'RING_PATTERN'} <= set(pb) and not {'KEEP_FRAMES', 'RING_PATTERN'} & set(bb), blk
        assert names(pb['DATA_PROCESSOR']) == [n for n in names(bb['DATA_PROCESSOR']) if n != 'sample_points_hist_based']
        assert [x for x in bb['DATA_PROCESSOR'] if x['NAME'] != 'sample_points_hist_based'] == pb['DATA_PROCESSOR']
        for k in HIST | {'DATA_PROCESSOR'}:
            bb.pop(k, None)
        for k in ('KEEP_FRAMES', 'RING_PATTERN', 'DATA_PROCESSOR'):
            pb.pop(k)
        assert bb == pb, blk


def test_p_l_lattice_blocks():
    p = resolved(P)['DATA_CONFIGS']
    i121 = resolved(P64)['DATA_CONFIG']
    assert p['LYFT_64BEAM']['RING_PATTERN'] == i121['RING_PATTERN']
    assert p['LYFT_64BEAM']['KEEP_FRAMES'] == i121['KEEP_FRAMES']
    r40 = p['LYFT_40BEAM']['RING_PATTERN']
    assert str(r40['PLATFORM']) == '40' and r40['N_RINGS'] == 40 and 'TARGET_FOV_DEG' not in r40
    assert (r40['SPACING_DEG'], r40['AZ_RES_DEG']) == (i121['RING_PATTERN']['SPACING_DEG'], i121['RING_PATTERN']['AZ_RES_DEG'])
    assert 'v2_40beam' in r40['RING_CACHE'] and 'v2_40beam' in p['LYFT_40BEAM']['KEEP_FRAMES']['LIST']


def test_l_l_is_25781_plus_the_count_reference_and_the_recount():
    b, l, p = resolved(BASE), resolved(L), resolved(P)
    for k in b:
        if k != 'DATA_CONFIGS':
            assert l[k] == b[k], k
    for blk in BLOCKS:
        bb, lb = copy.deepcopy(b['DATA_CONFIGS'][blk]), copy.deepcopy(l['DATA_CONFIGS'][blk])
        assert lb['HIST_DIST_REFERENCE_CFG'] == P and lb['HIST_DIST_REFERENCE_BLOCK'] == blk and lb['HIST_DIST_IN_GRID']
        assert lb['KEEP_FRAMES'] == p['DATA_CONFIGS'][blk]['KEEP_FRAMES']
        n = names(lb['DATA_PROCESSOR'])
        k = n.index('sample_points_hist_based')
        assert n[k + 1] == 'drop_empty_gt_boxes' and lb['DATA_PROCESSOR'][k + 1]['MIN_POINTS'] == 1
        assert [x for x in lb['DATA_PROCESSOR'] if x['NAME'] != 'drop_empty_gt_boxes'] == bb['DATA_PROCESSOR']
        added = {'KEEP_FRAMES', 'HIST_DIST_REFERENCE_CFG', 'HIST_DIST_REFERENCE_BLOCK', 'HIST_DIST_IN_GRID'}
        if blk == 'LYFT_64BEAM':
            added.add('RING_FOV_CUT')
            assert lb['RING_FOV_CUT'] == resolved(L64)['DATA_CONFIG']['RING_FOV_CUT']
        assert set(lb) - set(bb) == added, blk
        for key in added | {'DATA_PROCESSOR'}:
            lb.pop(key, None)
        bb.pop('DATA_PROCESSOR')
        bb.pop('_BASE_CONFIG_', None)   # a block's own base key: expanded in both, kept only where the block is not merged
        lb.pop('_BASE_CONFIG_', None)
        assert bb == lb, blk


def test_check_config_is_p_l_without_the_lattice():
    p, c = resolved(P), resolved(CHK)
    for blk in BLOCKS:
        p['DATA_CONFIGS'][blk].pop('KEEP_FRAMES')
        p['DATA_CONFIGS'][blk].pop('RING_PATTERN')
    assert c == p


def test_pinned_files_hash_to_the_configs_when_they_exist():
    from pcdet.datasets.lyft.lyft_ring_pattern import file_sha256
    for path in (P, L):
        for blk, dc in resolved(path)['DATA_CONFIGS'].items():
            for key, fkey in (('KEEP_FRAMES', 'LIST'), ('RING_PATTERN', 'RING_CACHE'), ('RING_FOV_CUT', 'RING_CACHE')):
                if key in dc and os.path.exists(dc[key][fkey]) and not str(dc[key]['SHA256']).startswith('PENDING'):
                    assert file_sha256(dc[key][fkey]) == dc[key]['SHA256'], (path, blk, key)


def test_reference_block_resolves_to_the_same_platform():
    from pcdet.datasets.point_calibration import source_data_config
    p = EasyDict(resolved(P))
    for blk in BLOCKS:
        assert str(source_data_config(p, blk)['LIDAR_CONFIG']) == blk[5:7]
