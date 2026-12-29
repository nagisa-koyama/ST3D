"""RING_PATTERN.ELEVATIONS_DEG on Waymo (experiments_md 20261003_05 §5 item 146, part 2): a fixed table of the target's
line elevations in place of SPACING_DEG's uniform lattice (pcdet/datasets/waymo/waymo_rings.py).

Identity: a table equal to the uniform lattice that SPACING_DEG draws gives the same mask and, through
ring_pattern_points, the same cloud byte for byte (the azimuth phase is the second draw either way). The rest: the
source line nearest each in-view entry is kept, entries out of view are dropped, and malformed tables are refused.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from easydict import EasyDict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from pcdet.datasets.waymo.waymo_rings import (check_elevation_table, ring_pattern_mask,  # noqa: E402
                                              ring_pattern_points, top_beam_ids)
from test_waymo_ring_pattern import INC, _extrinsic, _mask_as_27807, _raw_frame, _scan  # noqa: E402

# Lyft-40-like non-uniform table (deg): 1 deg above, 0.335 in the middle band, 1 deg below
TABLE = np.concatenate([np.arange(7.2, 2.1, -1.0), np.linspace(2.19, -5.88, 25), np.arange(-6.87, -15.6, -0.97)])


def _uniform_table(inc_desc, spacing_deg, phase_v):
    """The lattice lines SPACING_DEG keeps at `phase_v`, in degrees (ring_pattern_mask's own construction)."""
    lo, hi = inc_desc.min(), inc_desc.max()
    sp = np.radians(spacing_deg)
    j = np.arange(int(np.floor((lo - phase_v * sp) / sp)) - 1, int(np.ceil((hi - phase_v * sp) / sp)) + 2)
    return np.degrees((j + phase_v) * sp)


def test_identity_table_equals_uniform_lattice_mask():
    E = _extrinsic()
    for seed, (pv, ph) in zip((21, 22, 23), ((0.0, 0.0), (0.37, 0.81), (0.999, 0.5))):
        xyz, _ = _scan(E, valid_frac=0.9, seed=seed)
        beam, col, _, inc_desc, _ = top_beam_ids(xyz, E, INC)
        tab = _uniform_table(inc_desc, 1.33, pv)
        keep, kept = ring_pattern_mask(beam, col, inc_desc, None, 0.332, 0.123, ph, elevations_deg=tab)
        ref, ref_kept = _mask_as_27807(beam, col, inc_desc, 1.33, 0.332, pv, ph)
        assert np.array_equal(keep, ref) and np.array_equal(kept, ref_kept)


def test_identity_cloud_bytes_through_ring_pattern_points():
    for seed in (24, 25, 26):
        raw, counts, calib, _ = _raw_frame(seed)
        cfg_s = EasyDict(SPACING_DEG=1.33, AZ_RES_DEG=0.332, TOP_ONLY=True)
        out_s = ring_pattern_points(raw, counts, calib, cfg_s, rng=np.random.default_rng(seed))
        pv = np.random.default_rng(seed).random()                  # the vertical phase SPACING_DEG drew
        inc_desc = np.sort(np.asarray(calib['inclinations']))[::-1]
        cfg_t = EasyDict(ELEVATIONS_DEG=[float(x) for x in _uniform_table(inc_desc, 1.33, pv)], AZ_RES_DEG=0.332,
                         TOP_ONLY=True)
        out_t = ring_pattern_points(raw, counts, calib, cfg_t, rng=np.random.default_rng(seed))
        assert out_t.dtype == out_s.dtype and out_t.tobytes() == out_s.tobytes()


def test_table_keeps_the_source_line_nearest_each_entry_in_view():
    E = _extrinsic()
    xyz, true = _scan(E, valid_frac=0.9, seed=27)
    beam, col, _, inc_desc, _ = top_beam_ids(xyz, E, INC)
    keep, kept = ring_pattern_mask(beam, col, inc_desc, None, None, 0.5, 0.5, elevations_deg=TABLE)
    lo, hi = np.degrees(inc_desc.min()), np.degrees(inc_desc.max())
    inview = TABLE[(TABLE >= lo) & (TABLE <= hi)]
    assert len(inview) < len(TABLE)                                      # the lines above +2.4 deg are dropped
    expect = np.unique([np.argmin(np.abs(np.degrees(inc_desc) - t)) for t in inview])
    assert np.array_equal(kept, expect)
    assert np.array_equal(keep, np.isin(beam, expect))                   # AZ_RES_DEG None: every point of those rows
    assert set(np.unique(true[keep])) == set(expect)


def test_table_phase_v_is_unused_and_one_point_per_bin():
    E = _extrinsic()
    xyz, _ = _scan(E, valid_frac=0.9, seed=28)
    beam, col, _, inc_desc, _ = top_beam_ids(xyz, E, INC)
    a, ka = ring_pattern_mask(beam, col, inc_desc, None, 0.2, 0.0, 0.3, elevations_deg=TABLE)
    b, kb = ring_pattern_mask(beam, col, inc_desc, None, 0.2, 0.77, 0.3, elevations_deg=TABLE)
    assert np.array_equal(a, b) and np.array_equal(ka, kb)
    n_bins = int(round(360.0 / 0.2))
    bins = np.floor((col / 2650.0 + 0.3 / n_bins) * n_bins).astype(np.int64) % n_bins
    key = beam[a].astype(np.int64) * n_bins + bins[a]
    assert len(np.unique(key)) == a.sum()                                # at most one point per (line, bin)
    vertical = np.isin(beam, ka)
    full = beam[vertical].astype(np.int64) * n_bins + bins[vertical]
    assert a.sum() == len(np.unique(full))                               # and one in every populated (line, bin)


def test_no_entry_in_view_is_refused():
    E = _extrinsic()
    xyz, _ = _scan(E, valid_frac=0.5, seed=29)
    beam, col, _, inc_desc, _ = top_beam_ids(xyz, E, INC)
    with pytest.raises(AssertionError, match='inside the source field of view'):
        ring_pattern_mask(beam, col, inc_desc, None, 0.2, 0.0, 0.0, elevations_deg=[5.0, 6.0, 7.0])


@pytest.mark.parametrize('bad,msg', [([1.0], 'at least two'), ([0.0, float('nan'), 1.5], 'non-finite'),
                                     ([0.0, 95.0], 'outside'), ([1.0, 1.0, -2.0], 'repeats'),
                                     (list(np.radians(TABLE)), 'radians')])
def test_malformed_tables_are_refused(bad, msg):
    with pytest.raises(AssertionError, match=msg):
        check_elevation_table(bad)


def test_exactly_one_of_spacing_and_table():
    raw, counts, calib, _ = _raw_frame(30)
    with pytest.raises(AssertionError, match='exactly one'):
        ring_pattern_points(raw, counts, calib, EasyDict(SPACING_DEG=1.33, ELEVATIONS_DEG=list(TABLE), AZ_RES_DEG=0.2,
                                                         TOP_ONLY=True))
    with pytest.raises(AssertionError, match='exactly one'):
        ring_pattern_points(raw, counts, calib, EasyDict(AZ_RES_DEG=0.2, TOP_ONLY=True))
    E = _extrinsic()
    xyz, _ = _scan(E, valid_frac=0.5, seed=31)
    beam, col, _, inc_desc, _ = top_beam_ids(xyz, E, INC)
    with pytest.raises(AssertionError, match='replaces SPACING_DEG'):
        ring_pattern_mask(beam, col, inc_desc, 1.33, 0.2, 0.0, 0.0, elevations_deg=list(TABLE))


def test_spacing_path_unchanged_when_the_key_is_absent():
    """The numeric path is the transcribed 27807 mask whether elevations_deg is omitted or passed as None."""
    E = _extrinsic()
    xyz, _ = _scan(E, valid_frac=0.9, seed=32)
    beam, col, _, inc_desc, _ = top_beam_ids(xyz, E, INC)
    a, ka = ring_pattern_mask(beam, col, inc_desc, 1.33, 0.332, 0.41, 0.66)
    b, kb = ring_pattern_mask(beam, col, inc_desc, 1.33, 0.332, 0.41, 0.66, elevations_deg=None)
    r, kr = _mask_as_27807(beam, col, inc_desc, 1.33, 0.332, 0.41, 0.66)
    assert np.array_equal(a, r) and np.array_equal(b, r) and np.array_equal(ka, kr) and np.array_equal(kb, kr)
