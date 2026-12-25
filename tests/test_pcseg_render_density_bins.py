"""The pieces of tools/analysis/pcseg_render_density_bins.py (experiments_md episodes/20261225_01 §2.1): the per-bin
count of a cached cloud, b0d's rate file, and that thinning by it through FactorOps brings a cloud to the reference's
in-cone density per range bin. CPU only, synthetic clouds, no dataset file."""
import json
import os
import sys

import numpy as np
import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import pcseg_render_density_bins as R  # noqa: E402

SHIFT = np.asarray([0.0, 0.0, 0.30], dtype=np.float32)
CONE = (60.0, 0.0)
STEP = R.MAX_DIST / R.NUM_BINS


def _cloud(rng, n, r_max=120.0, half_fov_deg=25.0):
    """n points inside the cone (|azimuth| < half_fov about +x), planar range uniform in [1, r_max)."""
    r = rng.uniform(1.0, r_max, n)
    az = np.deg2rad(rng.uniform(-half_fov_deg, half_fov_deg, n))
    return np.stack([r * np.cos(az), r * np.sin(az), rng.uniform(-1.0, 2.0, n)], axis=1).astype(np.float32)


def test_cloud_counts_bins_by_planar_range_and_separates_the_cone():
    xyz = np.array([[10.0, 0.0, 5.0],       # in the cone, r 10 (z does not enter the range)
                    [0.0, 10.0, 0.0],       # 90 deg to the left: outside the 60 deg cone
                    [-10.0, 0.0, 0.0],      # behind
                    [299.99, 0.0, 0.0],     # last bin
                    [400.0, 0.0, 0.0]],     # beyond MAX_DIST: counted in the last bin, as the operator bins it
                   dtype=np.float32)
    cone, allaz = R.cloud_counts(xyz, SHIFT, CONE)
    assert cone.shape == (R.NUM_BINS,) and allaz.shape == (R.NUM_BINS,)
    b10 = int(10.0 / STEP)
    assert cone[b10] == 1 and allaz[b10] == 3
    assert cone[-1] == 2 and allaz[-1] == 2
    assert cone.sum() == 3 and allaz.sum() == 5
    # `keep` counts only the indexed points
    cone_k, allaz_k = R.cloud_counts(xyz, SHIFT, CONE, keep=np.array([1, 3]))
    assert cone_k.sum() == 1 and allaz_k.sum() == 2 and cone_k[-1] == 1


def test_voxel_counts_count_occupied_voxels_not_points():
    # five points in one 5 cm voxel, one 1 m further, one outside the cone
    xyz = np.array([[10.01, 0.01, 0.01], [10.02, 0.02, 0.01], [10.03, 0.01, 0.02], [10.04, 0.03, 0.03],
                    [10.01, 0.04, 0.04], [11.01, 0.01, 0.01], [0.01, 10.01, 0.01]], dtype=np.float32)
    v = R.voxel_counts(xyz, SHIFT, CONE, 0.05, 'seq/00')
    assert v.sum() == 2 and R.cloud_counts(xyz, SHIFT, CONE)[0].sum() == 6
    assert v[int(10.0 / STEP)] == 1 and v[int(11.0 / STEP)] == 1
    # `keep` drops points before the voxel grid: without its five points the first voxel is empty
    assert R.voxel_counts(xyz, SHIFT, CONE, 0.05, 'seq/00', keep=np.array([5, 6])).sum() == 1


def test_the_shift_does_not_move_a_point_between_bins():
    rng = np.random.default_rng(0)
    xyz = _cloud(rng, 5000)
    a = R.cloud_counts(xyz, SHIFT, CONE)
    b = R.cloud_counts(xyz, np.zeros(3, dtype=np.float32), CONE)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()          # SHIFT_COOR is z only


def test_rate_is_the_ratio_capped_at_one_and_thin_bins_are_guarded():
    rho_b0 = np.zeros(R.NUM_BINS)
    rho_b1 = np.zeros(R.NUM_BINS)
    rho_b0[:40] = 1000.0
    rho_b1[:20] = 250.0          # a quarter
    rho_b1[20:40] = 2000.0       # the reference is denser: never upsampled
    rho_b0[150], rho_b1[150] = 0.5, 0.01     # far below 1 % of the mean bin: guarded, rate 1
    rate, guarded = R.rate_record(rho_b0, rho_b1)
    assert np.allclose(rate[:20], 0.25) and np.allclose(rate[20:40], 1.0)
    assert rate[150] == 1.0 and 150 in guarded.tolist()
    assert not set(range(40)) & set(guarded.tolist())
    assert ((rate >= 0) & (rate <= 1)).all()


def test_thinning_by_the_rate_file_reaches_the_reference_density_per_bin(tmp_path):
    from pcseg.factor_ops import FactorOps
    rng = np.random.default_rng(1)
    frames = 6
    dense = [_cloud(rng, 60000) for _ in range(frames)]                       # the "b0" clouds
    sparse = [_cloud(rng, 15000, r_max=80.0) for _ in range(frames)]          # the "b1" clouds: a quarter, shorter
    h0 = sum(R.cloud_counts(x, SHIFT, CONE)[0] for x in dense) / frames
    h1 = sum(R.cloud_counts(x, SHIFT, CONE)[0] for x in sparse) / frames
    record = R.rate_file_record(h0, h1, CONE, {'test': True})
    path = str(tmp_path / 'rate.json')
    with open(path, 'w') as f:
        json.dump(record, f)
    ops = FactorOps({'DENSITY': {'RATES': path}}, R.DEVICE, SHIFT)            # the file is one _Density accepts
    kept = np.zeros(R.NUM_BINS)
    for i, x in enumerate(dense):
        coord = x + SHIFT
        idx, _ = ops(coord, np.zeros(len(coord), dtype=np.float32), 'seq/%02d' % i)
        assert len(np.unique(idx)) == len(idx) and idx.max() < len(x)
        kept += R.cloud_counts(x, SHIFT, CONE, keep=idx)[0]
    kept /= frames
    guarded = np.asarray(record['guarded_bins'], dtype=np.int64)
    busy = np.setdiff1d(np.flatnonzero(h1 * frames >= 500), guarded)
    assert len(busy) > 30
    assert np.abs(kept[busy] / h1[busy] - 1.0).max() < 0.15                   # per bin, binomial noise only
    assert abs(kept[busy].sum() / h1[busy].sum() - 1.0) < 0.02                # in total
    # the same key gives the same draw (a frame-keyed fixed thinning)
    c = dense[0] + SHIFT
    i1, _ = ops(c, np.zeros(len(c), dtype=np.float32), 'seq/00')
    i2, _ = ops(c, np.zeros(len(c), dtype=np.float32), 'seq/00')
    assert (i1 == i2).all()


def test_the_rate_file_has_a1s_format():
    record = R.rate_file_record(np.full(R.NUM_BINS, 10.0), np.full(R.NUM_BINS, 5.0), CONE, {})
    assert record['kind'] == 'pcseg_density_rate' and record['apply_to_device'] == 1 and record['arm'] == 'b0d'
    assert record['num_bins'] == R.NUM_BINS == len(record['rate']) and record['max_dist'] == R.MAX_DIST
    assert len(record['bin_edges_m']) == R.NUM_BINS + 1
    assert np.allclose(record['rate'], 0.5)


def test_band_table_sums_every_bin_once():
    v = np.arange(R.NUM_BINS, dtype=np.float64)
    rows = R.band_table({'x': v}, R.BANDS)
    assert len(rows) == len(R.BANDS) - 1
    assert sum(r['x'] for r in rows) == pytest.approx(v.sum())
    assert rows[0]['band_m'] == [0.0, 10.0] and rows[-1]['band_m'][1] == 300.0


def test_the_script_refuses_to_overwrite_a_rate_file(tmp_path, monkeypatch):
    (tmp_path / R.RATE_FILE).write_text('{}')
    monkeypatch.setattr(sys, 'argv', ['x', '--cfg', 'cfgs/pcseg/spunet-pandasetgt.yaml', '--out_dir', str(tmp_path),
                                      '--workers', '1'])
    cwd = os.getcwd()
    try:
        with pytest.raises(FileExistsError):
            R.main()
    finally:
        os.chdir(cwd)
