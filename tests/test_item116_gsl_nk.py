"""Item 116 (experiments_md T05 §5 item 116): item 46's G / S / L split on tab:main's N->K row at the rule's depths 22 / 17,
seed 666. The twin E is the row 38624's command plus `--set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0`; E and PL are scored with the
student config, T (dladrdz3, epoch 20) with the teacher's KITTI config, as item 46 scored 27468. G = E_src - T_src compares
`source_all` scorings across the two configs, so both must re-estimate BN on the same source block and score the same
target block. These tests hold that, and that the `--set` changes one float.
"""
import sys
from pathlib import Path

from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: E402,F401

STUDENT = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2kitti.yaml'
TEACHER = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml'
# Keys of the target block that only the self-training loop reads (pseudo-label paths and the loop's own switches).
LOOP_ONLY = {'USE_PSEUDO_LABEL', 'PSEUDO_LABEL_DIR', 'PSEUDO_LABEL_PATH'}


def _load(path):
    from pcdet.config import cfg_from_yaml_file
    return cfg_from_yaml_file(path, EasyDict())


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def test_source_block_is_the_same(monkeypatch):
    monkeypatch.chdir(TOOLS)
    s, t = _load(STUDENT), _load(TEACHER)
    assert 'DATA_CONFIG' not in s and 'DATA_CONFIG' not in t   # the source is the per-platform DATA_CONFIGS list
    assert len(t.DATA_CONFIGS) == 2   # nuScenes Boston (n008) and Singapore (n015), each at its rule depth
    assert _plain(s.DATA_CONFIGS) == _plain(t.DATA_CONFIGS)


def test_target_evaluation_block_is_the_same(monkeypatch):
    monkeypatch.chdir(TOOLS)
    s, t = _plain(_load(STUDENT).DATA_CONFIG_TAR), _plain(_load(TEACHER).DATA_CONFIG_TAR)
    diff = sorted(k for k in set(s) | set(t) if k not in LOOP_ONLY and s.get(k) != t.get(k))
    assert diff == [], diff
    for k in ('DATA_PATH', 'INFO_PATH', 'POINT_CLOUD_RANGE', 'DATA_PROCESSOR', 'POINT_FEATURE_ENCODING', 'SHIFT_COOR'):
        assert s.get(k) == t.get(k), k


def test_model_is_the_same(monkeypatch):
    monkeypatch.chdir(TOOLS)
    assert _plain(_load(STUDENT).MODEL) == _plain(_load(TEACHER).MODEL)


def test_twin_set_changes_one_float(monkeypatch):
    monkeypatch.chdir(TOOLS)
    from pcdet.config import cfg_from_list
    cfg = _load(STUDENT)
    before = _plain(cfg)
    assert isinstance(cfg.SELF_TRAIN.TAR.LOSS_WEIGHT, float) and cfg.SELF_TRAIN.TAR.LOSS_WEIGHT == 1.0
    cfg_from_list(['SELF_TRAIN.TAR.LOSS_WEIGHT', '0.0'], cfg)
    after = _plain(cfg)
    assert after['SELF_TRAIN']['TAR']['LOSS_WEIGHT'] == 0.0
    after['SELF_TRAIN']['TAR']['LOSS_WEIGHT'] = 1.0
    assert after == before
