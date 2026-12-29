"""Item 133's checks must measure with augmentation OFF (experiments_md 20261003_05 §5 item 133 FR, 2026-12-19).

point_calibration._augmentation_off is a context manager. item133_fov_subset_check.py (F, 2026-12-18), item133_loader_check.py
(M) and item133_fr_subset_check.py (FR) constructed it bare, which leaves the augmentor's queue as it is: their loaders still
flipped, rotated and scaled the world. The FR check 41177 failed on it (a 0.25-m box margin is not scale-invariant). These
tests build each check's dataset from a fake and fail on the pre-fix code, where the queue stays full. CPU only, no data.
"""
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401


class _Aug:
    def __init__(self):
        self.data_augmentor_queue = ['random_world_flip', 'random_world_rotation', 'random_world_scaling']


class _DS:
    def __init__(self, *a, **k):
        self.data_augmentor = _Aug()


class _Wrapped:   # a dataset wrapper without its own augmentor (point_calibration looks through .dataset)
    def __init__(self):
        self.dataset = _DS()


def _cfg(*a, **k):
    return EasyDict(DATA_CONFIG=EasyDict(DATASET='Fake'), CLASS_NAMES=['Car'])


def test_a_bare_context_manager_does_nothing():
    from pcdet.datasets.point_calibration import _augmentation_off
    d = _DS()
    _augmentation_off(d)
    assert d.data_augmentor.data_augmentor_queue != []


@pytest.mark.parametrize('make', [_DS, _Wrapped])
def test_augmentation_off_empties_the_queue(make):
    from item133_aug import augmentation_off
    d = make()
    augmentation_off(d)
    base = d if hasattr(d, 'data_augmentor') else d.dataset
    assert base.data_augmentor.data_augmentor_queue == []


def test_augmentation_off_refuses_a_dataset_without_augmentor():
    from item133_aug import augmentation_off
    with pytest.raises(AssertionError):
        augmentation_off(object())


def test_fr_check_measures_without_augmentation(monkeypatch):
    import item133_fr_subset_check as c
    monkeypatch.setattr(c, 'cfg_of', _cfg)
    monkeypatch.setattr(c, 'build_dataloader', lambda **k: (_DS(), None, None))
    c._DS.clear()
    assert c.ds('fake.yaml').data_augmentor.data_augmentor_queue == []
    c._DS.clear()


def test_f_check_measures_without_augmentation(monkeypatch):
    import item133_fov_subset_check as c   # pre-fix, this module ran the whole check at import
    monkeypatch.setattr(c, 'cfg_from_yaml_file', _cfg)
    monkeypatch.setattr(c, 'build_dataloader', lambda **k: (_DS(), None, None))
    assert c.ds('fake.yaml').data_augmentor.data_augmentor_queue == []


def test_m_loader_check_measures_without_augmentation(monkeypatch):
    import pcdet.datasets
    import item133_loader_check as c
    monkeypatch.setattr(pcdet.datasets, '__all__', {'Fake': _DS})
    d = c.build(EasyDict(DATASET='Fake'), EasyDict(CLASS_NAMES=['Car']), True, None)
    assert d.data_augmentor.data_augmentor_queue == []
