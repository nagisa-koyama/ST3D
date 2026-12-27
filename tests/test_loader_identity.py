"""analysis/loader_identity.py compares non-array values by repr: an object's memory address must not read as a difference (KITTI's
Calibration, 2026-12-27, job 44522), a value must."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
from loader_identity import stable_repr  # noqa: E402


class Calib:
    pass


def test_two_objects_of_one_class_read_equal():
    a, b = Calib(), Calib()
    assert repr(a) != repr(b) and stable_repr(a) == stable_repr(b)
    assert stable_repr({'c': a, 'n': 1}) == stable_repr({'c': b, 'n': 1})


def test_a_different_value_still_differs():
    assert stable_repr({'c': Calib(), 'n': 1}) != stable_repr({'c': Calib(), 'n': 2})
    assert stable_repr('000123') == "'000123'"
