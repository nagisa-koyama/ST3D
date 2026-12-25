"""tools/analysis/item164_counts.py: the count verdict of IA-SSD's Lyft-64 P / L pair (experiments_md T05 §5 item 164)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item164_counts as t  # noqa: E402


def test_equal_counts_pass_and_the_last_bin_is_not_read():
    p = np.full(15, 1000.0)
    l = p.copy(); l[14] = 10.0          # 70-75 m lies outside the declared range
    bad, ratio, frame = t.verdict(p, l)
    assert bad == [] and len(ratio) == 14 and frame == 1.0


def test_one_bin_outside_the_band_fails_even_when_the_frame_agrees():
    p = np.full(15, 1000.0)
    l = p.copy(); l[3], l[4] = 1300.0, 700.0
    bad, _, frame = t.verdict(p, l)
    assert frame == 1.0 and [b.split(' m')[0] for b in bad] == ['bin 15-20', 'bin 20-25']


def test_a_frame_total_outside_the_band_fails():
    p = np.full(15, 1000.0)
    bad, _, _ = t.verdict(p, p * 1.2)
    assert bad == ['per frame: L / P 1.200']


def test_an_empty_bin_in_l_fails():
    p = np.full(15, 1000.0)
    l = p.copy(); l[13] = 0.0
    assert any('65-70' in b for b in t.verdict(p, l)[0])
