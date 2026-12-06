"""Item 98 (experiments_md T05 §5 item 98): the comparison logic of tools/analysis/item98_lyft_calibration_check.py (the x4
Lyft rows' density calibration against the CenterPoint cells' logged one). Pure functions only; no data needed."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_lyft_calibration_check as m  # noqa: E402


def test_kept_share_caps_rates_above_one():
    assert m.kept_share([10, 10], [0.5, 2.0]) == 0.75          # a rate of 2 keeps every point, never more
    assert abs(m.kept_share([30, 10], [0.1, 1.0]) - 0.325) < 1e-12


def test_compare_tolerances():
    cell = m.CELLS['L40_L']                                     # 57,842 / 14,346, rate 0.15..1.00, 49 below 1
    good = dict(src=57842 * 1.009, ref=14346 * 0.991, rate=(0.165, 1.0), below=48)
    assert all(ok for ok, _ in m.compare(good, cell))
    for bad in (dict(good, src=57842 * 1.02), dict(good, ref=14346 * 0.97), dict(good, rate=(0.18, 1.0)),
                dict(good, below=46)):
        assert not all(ok for ok, _ in m.compare(bad, cell)), bad


def test_cells_are_the_logged_values():
    # error_30313_lyft40C1.txt / error_32273_l40L.txt "point calibration" lines; 31977's config header
    assert (m.CELLS['L40_C1']['src'], m.CELLS['L40_C1']['ref'], m.CELLS['L40_C1']['rate'], m.CELLS['L40_C1']['below']) == \
        (62069, 24719, (0.06, 2.63), 47)
    assert (m.CELLS['L40_L']['src'], m.CELLS['L40_L']['ref'], m.CELLS['L40_L']['rate'], m.CELLS['L40_L']['below']) == \
        (57842, 14346, (0.15, 1.00), 49)
    assert (m.CELLS['L64_C1']['share'], m.CELLS['L64_C1']['below']) == (0.232, 48)
