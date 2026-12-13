"""Item 121 (experiments_md T05 §5): the aggregation of the Lyft-64 ring-recovery gate (tools/analysis/lyft64_rings_v2.py).
The per-frame records are summed into v1's G1-G4 with the definitions unchanged (20261010_07 §4), on every drawn frame and
on the frames outside the development set; the verdict needs both to pass."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import lyft64_rings_v2 as T  # noqa: E402


def rec(f, dev=False, speed=10.0, rings=64, n_far=100, n_ok=100, swing=0.1, sec=0.05, tilt=None):
    return {'file': f, 'dev_overlap': dev, 'speed': speed, 'rings': rings, 'n_far': n_far, 'n_ok': n_ok,
            'swing': swing if (speed is not None and speed > 8) else None, 'sec': sec, 'kept_rings': 20,
            'kept_share': 0.3, 'kept_gap': 1.35, 'tilt_deg': tilt}


def test_metrics_use_v1s_definitions():
    recs = [rec('a', n_far=100, n_ok=90, swing=0.1, sec=0.02),
            rec('b', n_far=300, n_ok=300, swing=0.3, sec=0.04, rings=65),
            rec('c', speed=2.0, n_far=0, n_ok=0, sec=0.06, tilt=-0.4),      # not moving: no swing; no far point
            rec('d', speed=None, sec=0.08)]                                  # no ego motion
    g = T.gate_metrics(recs)
    assert g['frames'] == 4 and g['frames_without_ego_motion'] == 1
    assert g['G1_frames'] == 2 and g['G1_swing_moving_median_deg'] == pytest.approx(0.2)   # a and b; d has no speed
    assert g['G2_purity_r20'] == pytest.approx((90 + 300 + 0 + 100) / (100 + 300 + 0 + 100))  # pooled, not averaged
    assert g['G3_exact_ring_count_share'] == pytest.approx(0.75)
    assert g['G4_sec_per_frame_mean'] == pytest.approx(0.05)
    assert g['ring_count'] == {'64': 3, '65': 1}
    assert g['frame_purity_p5_p50'][1] == pytest.approx(1.0)                 # c (no far point) is left out
    assert g['standstill_frames_with_fit'] == 0                              # 2 m/s is not standstill


def test_swing_only_from_frames_above_8_mps():
    g = T.gate_metrics([rec('a', speed=8.0), rec('b', speed=8.01, swing=0.15)])
    assert g['G1_frames'] == 1 and g['G1_swing_moving_median_deg'] == pytest.approx(0.15)


def test_pass_flags_at_the_bars():
    ok = T.gate_metrics([rec('a', swing=0.2, n_far=100, n_ok=98, sec=0.1)])
    assert ok['pass'] == {'G1': True, 'G2': True, 'G3': True, 'G4': True}
    bad = T.gate_metrics([rec('a', swing=0.21, n_far=100, n_ok=97, sec=0.11, rings=63)])
    assert bad['pass'] == {'G1': False, 'G2': False, 'G3': False, 'G4': False}
    none_moving = T.gate_metrics([rec('a', speed=1.0)])
    assert none_moving['G1_frames'] == 0 and none_moving['pass']['G1'] is False
    assert T.gate_metrics([])['pass'] == {'G1': False, 'G2': False, 'G3': False, 'G4': False}


def test_verdict_needs_the_frames_outside_the_development_set_to_pass_too():
    fresh = [rec('f%d' % i) for i in range(19)] + [rec('f19', rings=63)]     # 19 / 20 exact on fresh frames: 0.95
    dev = [rec('d%d' % i, dev=True) for i in range(5)]
    every, sub, ok = T.gate_verdict(fresh + dev)
    assert every['frames'] == 25 and sub['frames'] == 20
    assert every['G3_exact_ring_count_share'] == pytest.approx(24 / 25) and sub['G3_exact_ring_count_share'] == 0.95
    assert ok
    fresh_bad = [rec('f%d' % i) for i in range(18)] + [rec('f18', rings=63), rec('f19', rings=66)]
    every, sub, ok = T.gate_verdict(fresh_bad + [rec('d%d' % i, dev=True) for i in range(20)])
    assert every['pass']['G3'] and not sub['pass']['G3'] and not ok          # the development frames cannot carry it


def test_standstill_tilt_is_reported_only():
    g = T.gate_metrics([rec('a', speed=0.1, tilt=-0.3), rec('b', speed=0.2, tilt=0.5), rec('c', speed=0.0)])
    assert g['standstill_frames_with_fit'] == 2 and g['standstill_fitted_tilt_abs_deg_median'] == pytest.approx(0.4)
    assert 'standstill' not in ''.join(g['pass'])
