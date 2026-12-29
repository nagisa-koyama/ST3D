"""The IA-SSD analysis tools install a block's density calibration as train.py does, HIST_DIST_REFERENCE_CFG /
HIST_DIST_IN_GRID included (experiments_md 20261003_05 §5 item 98: the count-matched row L,
cfgs/da-ieee-access-analysis/item98/iassd-latcount-waymo2nuscenes.yaml).

Before the fix, iassd_pb_budget_census.py, iassd_target_dump.py and iassd_padding_check.py always matched the source to the
target view and counted every point: on a row L config the census would have read C1's density, and its rule-PB budget
with it. CPU only, no dataset.
"""
import ast
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS))
from analysis import iassd_pb_budget_census as pb  # noqa: E402

pcdet_datasets = pytest.importorskip('pcdet.datasets')
from pcdet.datasets import point_calibration as pcal  # noqa: E402


class _Proc:
    def per_bin_sample_rate(self):
        import numpy as np
        return np.array([0.5, 1.0])


class _DS:
    def __init__(self, name):
        self.name = name
        self.data_processor = _Proc()


def _cfg(extra):
    blk = EasyDict({'HIST_DIST_ON_THE_FLY': True, 'HIST_DIST_FRAMES': 7, 'HIST_DIST_BEFORE_POINT_BUDGET': True})
    blk.update(extra)
    return EasyDict({'DATA_CONFIG': blk, 'DATA_CONFIG_TAR': EasyDict({'NAME': 'target'}), 'CLASS_NAMES': ['Car']})


@pytest.fixture
def patched(monkeypatch):
    calls = {}

    def fake_build(dataset_cfg, training, **kw):
        return _DS('target' if not training else 'source'), None, None

    def fake_link(src, ref, **kw):
        calls['link'] = (src.name, ref, kw)

    monkeypatch.setattr(pcdet_datasets, 'build_dataloader', fake_build)
    monkeypatch.setattr(pcal, 'calibration_target_config', lambda blk, split='train': (blk, 'train'))
    monkeypatch.setattr(pcal, 'link_point_calibration', fake_link)
    return calls


def test_census_matches_the_reference_arm_and_counts_in_grid(patched, monkeypatch):
    seen = {}

    def fake_reference(blk, source_set, calib_target, logger=None):
        seen['args'] = (source_set.name, calib_target.name, blk.get('HIST_DIST_REFERENCE_CFG'))
        return 'REFERENCE-ARM', [-75.2, -75.2, -2, 75.2, 75.2, 4]

    monkeypatch.setattr(pcal, 'calibration_reference', fake_reference)
    cfg = _cfg({'HIST_DIST_REFERENCE_CFG': 'cfgs/lattice.yaml', 'HIST_DIST_IN_GRID': True})
    _, _, how = pb.build_block(cfg, 'DATA_CONFIG', 'train', logger=None)
    assert seen['args'] == ('source', 'target', 'cfgs/lattice.yaml')
    src, ref, kw = patched['link']
    assert (src, ref) == ('source', 'REFERENCE-ARM')
    assert kw['pc_range'] == [-75.2, -75.2, -2, 75.2, 75.2, 4]
    assert kw['skip_point_budget'] is True and kw['num_frames'] == 7
    assert 'reference cfgs/lattice.yaml, training mode, in grid' in how


def test_census_without_the_keys_is_unchanged(patched):
    # The real calibration_reference: no key, so the target view and every point, as before the fix.
    cfg = _cfg({})
    _, _, how = pb.build_block(cfg, 'DATA_CONFIG', 'train', logger=None)
    src, ref, kw = patched['link']
    assert src == 'source' and getattr(ref, 'name', None) == 'target'
    assert kw['pc_range'] is None
    assert 'target train split' in how


@pytest.mark.parametrize('tool', ['iassd_target_dump.py', 'iassd_padding_check.py', 'iassd_pb_budget_census.py'])
def test_every_tool_routes_its_calibration_through_calibration_reference(tool):
    # Static guard for the two tools whose calibration sits inside main(): every link_point_calibration call takes the
    # reference that calibration_reference returned and its pc_range.
    tree = ast.parse((TOOLS / 'analysis' / tool).read_text())
    links = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'link_point_calibration']
    refs = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'attr', None) == 'calibration_reference']
    assert links and len(refs) == len(links), tool
    for call in links:
        assert isinstance(call.args[1], ast.Name) and call.args[1].id == 'reference', tool
        assert any(k.arg == 'pc_range' for k in call.keywords), tool
