"""Item 98 (experiments_md T05 §5 item 98): the config checks of the x4 Lyft rows (tools/analysis/item98_lyft_rows_checks.py).
The helpers on synthetic blocks; the whole check on the real configs when the census JSONs of CPU job 38512 are present
(run from the repo root with the container's pytest)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_lyft_rows_checks as m  # noqa: E402


def test_bookkeeping_base_config_is_not_a_difference():
    a = {'_BASE_CONFIG_': 'x.yaml', 'KEEP': 1, 'DATA_PROCESSOR': [1], 'RING_PATTERN': {'N': 40}}
    b = {'KEEP': 1, 'DATA_PROCESSOR': [2]}
    assert m.keys_but(a, b, ['DATA_PROCESSOR']) == ['RING_PATTERN']
    assert m.keys_but(a, b, []) == ['DATA_PROCESSOR', 'RING_PATTERN']
    assert m.keys_but(dict(b, KEEP=2), b, []) == ['KEEP']


def test_logged_hist_paths_reads_the_cfg_lines(tmp_path, monkeypatch):
    logs = tmp_path / 'logs'
    logs.mkdir()
    (logs / 'error_99999_x.txt').write_text(
        '[2026-11-06 14:50:02,705  config.py 13  INFO]  cfg.DATA_CONFIG.POINT_CALIB_TAR: nuscenes\n'
        '[2026-11-06 14:50:02,705  config.py 13  INFO]  cfg.DATA_CONFIG.HIST_DIST_LYFT_PATH: /a/lyft.npy\n'
        '[2026-11-06 14:50:02,705  config.py 13  INFO]  cfg.DATA_CONFIG.HIST_DIST_NUSCENES_PATH: /a/nus.npy\n')
    monkeypatch.setattr(m, 'TOOLS', tmp_path)
    assert m.logged_hist_paths(99999) == {'POINT_CALIB_TAR': 'nuscenes', 'HIST_DIST_LYFT_PATH': '/a/lyft.npy',
                                          'HIST_DIST_NUSCENES_PATH': '/a/nus.npy'}
    assert m.logged_hist_paths(99998) is None


def test_real_configs_pass_against_the_census():
    names = ['iassd-x4-global-recount-pb-lyft64__DATA_CONFIG__train', 'iassd-x4-ringpattern-pb-lyft40-lyft2nuscenes__LYFT_40BEAM__train',
             'iassd-x4-global-recount-pb-lyft40-lyft2nuscenes__LYFT_40BEAM__train',
             'iassd-x4-latcount-pb-lyft40-lyft2nuscenes__LYFT_40BEAM__train',
             'iassd-x4-ringpattern-pb-lyft40-lyft2nuscenes__DATA_CONFIG_TAR__train']
    if not all(os.path.exists(os.path.join(m.CENSUS_DIR, n + '.json')) for n in names):
        pytest.skip('census JSONs of job 38512 not present')
    cwd = os.getcwd()
    try:
        sys.argv = ['item98_lyft_rows_checks.py']
        assert m.main() == 0, m.c.FAILS
    finally:
        os.chdir(cwd)
