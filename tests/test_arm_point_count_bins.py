"""tools/analysis/arm_point_count_bins.py helpers (experiments_md 20261003_05 §5 item 28).

Pins the 5-m binning (75 m and beyond not counted), the (z, y, x) voxel-index order of the voxel generator, the
0-70 m restriction of the pre-declared reading and its two bands, that a sparse bin of the target does not decide, and
the z cut: the first version counted points above the voxel grid (the processor's range mask cuts x and y only), which
on nuScenes inflated the target's far bins about threefold (item 28, 2026-11-03).
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, '..', 'tools', 'analysis', 'arm_point_count_bins.py')
spec = importlib.util.spec_from_file_location('arm_point_count_bins', TOOL)
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


def test_bins_are_5m_and_stop_before_75():
    xy = np.array([[0.0, 0.0], [4.99, 0.0], [3.0, 4.0], [0.0, -69.9], [74.99, 0.0], [75.0, 0.0], [60.0, 60.0]])
    c = ab.bin_counts(xy)
    assert len(c) == 15
    assert c[0] == 2 and c[1] == 1 and c[13] == 1 and c[14] == 1 and c.sum() == 5


def test_voxel_index_order_is_zyx():
    vs, pcr = [0.1, 0.1, 0.15], np.array([-75.2, -75.2, -2.0, 75.2, 75.2, 4.0])
    coords = np.array([[3, 752, 1252]])          # z, y, x: x index 1252 -> 50.05 m, y index 752 -> 0.05 m
    np.testing.assert_allclose(ab.voxel_xy(coords, vs, pcr), [[50.05, 0.05]], atol=1e-4)


def _s(mean):
    return dict(mean=list(mean) + [999.0])     # the 70-75 m bin must never decide


def test_reading_matched_and_differ():
    t = np.full(14, 100.0)
    assert ab.reading(_s(t), _s(t * 1.05), _s(t))['matched']
    r = ab.reading(_s(t * 0.6), _s(t * 0.95), _s(t))
    assert not r['matched'] and abs(r['frame_ratio'] - 0.6 / 0.95) < 1e-9 and len(r['bins_outside']) == 14


def test_one_bin_outside_band_differs_even_at_matched_total():
    t = np.full(14, 100.0)
    lat = t.copy(); lat[3] = 70.0; lat[4] = 130.0  # total equal, two bins off by 30%
    r = ab.reading(_s(lat), _s(t), _s(t))
    assert abs(r['frame_ratio'] - 1.0) < 1e-9 and r['bins_outside'] == [3, 4] and not r['matched']


def test_sparse_target_bin_does_not_decide():
    t = np.full(14, 100.0); t[13] = 0.5        # < 1% of the target's 0-70 m points
    lat = t.copy(); lat[13] = 5.0
    assert ab.reading(_s(lat), _s(t), _s(t))['matched']


def test_points_above_or_below_the_voxel_grid_are_not_input():
    pcr = [-75.2, -75.2, -2.0, 75.2, 75.2, 4.0]
    p = np.array([[50.0, 0, 0.0, 1], [50.0, 0, 4.0, 1], [50.0, 0, 9.0, 1], [50.0, 0, -2.0, 1], [50.0, 0, -2.5, 1],
                  [75.3, 0, 0.0, 1], [-75.1, 0, 0.0, 1]], np.float32)
    kept = ab.in_voxel_range(p, pcr)
    assert kept[:, 2].tolist() == [0.0, -2.0, 0.0] and kept[:, 0].tolist() == [50.0, 50.0, np.float32(-75.1)]


def _arm(tmp_path, name, lat_mean, den_mean, tgt_mean):
    def block(m):
        return {'points': {'mean': list(m)}}
    lat = {'cfg': 'lat.yaml', 'source': block(lat_mean)}
    den = {'cfg': 'den.yaml', 'source': block(den_mean), 'target': block(tgt_mean)}
    lp, dp = tmp_path / ('%s_lat.json' % name), tmp_path / ('%s_den.json' % name)
    import json
    lp.write_text(json.dumps(lat))
    dp.write_text(json.dumps(den))
    return str(lp), str(dp)


def test_gate_exit_code_follows_the_reading(tmp_path):
    """Item 133 F's afterok step: exit 0 only when the points read MATCHED (0-70 m, both bands)."""
    tgt = [100.0] * 15
    assert ab.gate(*_arm(tmp_path, 'same', [50.0] * 15, [50.0] * 15, tgt)) == 0
    assert ab.gate(*_arm(tmp_path, 'total', [60.0] * 15, [50.0] * 15, tgt)) == 1        # 1.2 per frame
    one_bin = [50.0] * 15
    one_bin[3] = 70.0                                                                    # 1.4 in one counted bin
    assert ab.gate(*_arm(tmp_path, 'bin', one_bin, [50.0] * 15, tgt)) == 1
    beyond = [50.0] * 15
    beyond[14] = 500.0                                                                   # 70-75 m does not decide
    assert ab.gate(*_arm(tmp_path, 'beyond', beyond, [50.0] * 15, tgt)) == 0
