"""HIST_DIST_REFERENCE_BLOCK (experiments_md 20261003_05 §5 item 127): a two-platform Lyft row's count-matched control
measures each platform against the SAME platform of the lattice row. Before item 127 a two-source reference config
asserted in source_data_config, and calibration_reference ignored any block name. CPU only; run from the repo root."""
import sys
from pathlib import Path

import numpy as np
import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: E402,F401
from pcdet.datasets.point_calibration import calibration_reference, source_data_config  # noqa: E402

PCR = np.array([-75.2, -75.2, -2, 75.2, 75.2, 4], np.float32)


class _DS:
    def __init__(self, pcr=PCR):
        self.point_cloud_range = pcr


TWO = EasyDict({'DATA_CONFIGS': {'LYFT_40BEAM': {'A': 40}, 'LYFT_64BEAM': {'A': 64}}})


def test_source_data_config_takes_the_named_entry():
    assert source_data_config(TWO, 'LYFT_64BEAM').A == 64
    assert source_data_config(TWO, 'LYFT_40BEAM').A == 40


def test_source_data_config_without_a_block_is_unchanged():
    with pytest.raises(AssertionError):
        source_data_config(TWO)
    assert source_data_config(EasyDict({'DATA_CONFIGS': {'X': {'A': 1}}})).A == 1
    assert source_data_config(EasyDict({'DATA_CONFIG': {'A': 2}})).A == 2


def test_unknown_block_or_single_source_config_with_a_block_raises():
    with pytest.raises(AssertionError, match='not a DATA_CONFIGS entry'):
        source_data_config(TWO, 'LYFT_32BEAM')
    with pytest.raises(AssertionError, match='not a DATA_CONFIGS entry'):
        source_data_config(EasyDict({'DATA_CONFIG': {'A': 2}}), 'LYFT_64BEAM')


def test_calibration_reference_passes_the_block_to_the_reference_builder():
    asked = []

    def build(cfg_file, logger=None, block=None):
        asked.append((cfg_file, block))
        return _DS()
    calibration_reference(EasyDict(HIST_DIST_REFERENCE_CFG='cfgs/p.yaml', HIST_DIST_REFERENCE_BLOCK='LYFT_64BEAM'),
                          _DS(), _DS(), build_reference=build)
    assert asked == [('cfgs/p.yaml', 'LYFT_64BEAM')]


def test_calibration_reference_without_the_block_calls_the_builder_as_before():
    def build(cfg_file, logger=None):   # the pre-item-127 signature: no block keyword
        return _DS()
    calibration_reference(EasyDict(HIST_DIST_REFERENCE_CFG='cfgs/p.yaml'), _DS(), _DS(), build_reference=build)


def test_block_without_a_reference_cfg_is_refused():
    with pytest.raises(AssertionError, match='needs HIST_DIST_REFERENCE_CFG'):
        calibration_reference(EasyDict(HIST_DIST_REFERENCE_BLOCK='LYFT_64BEAM'), _DS(), _DS(),
                              build_reference=lambda *a, **k: _DS())


def test_build_reference_source_hands_the_named_block_to_the_loader(monkeypatch):
    import pcdet.datasets as D
    from pcdet.datasets import point_calibration as PC
    monkeypatch.chdir(TOOLS)
    seen = {}

    def fake(dataset_cfg, **kw):
        seen['cfg'] = dataset_cfg
        return 'dataset', None, None
    monkeypatch.setattr(D, 'build_dataloader', fake)
    assert PC.build_reference_source('cfgs/da-ieee-access/centerpoint-global-lyft2nuscenes.yaml', block='LYFT_64BEAM') \
        == 'dataset'
    assert str(seen['cfg'].get('LIDAR_CONFIG')) == '64'
