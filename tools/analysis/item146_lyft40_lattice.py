"""Lyft-40's recovered lattice, the target side of W->L_40's lattice thinning (experiments_md 20261003_05 §5 item 146,
part 2). CPU, label-free: unlabelled Lyft-40 TRAIN clouds only.

Rule M5 thins a denser source to the target's lattice. Lyft publishes no line table; the user's decision (a) of
2026-12-20 (item 138 (i)) counts a lattice recovered from target TRAIN clouds that passes G1-G3 as published, and on
2026-12-22 the user chose the table consistent with that rule (「角度は一貫性が高い方で」).

- Line elevations: per ring k, the median over every frame of the v2 40-beam ring cache (gate204.json v2_40: G1-G3
  pass; 15,498 TRAIN frames, all with 40 rings) of that frame's ring-k elevation `lev` (de-skewed, degrees, about the
  sensor at firing time; pcdet/datasets/lyft/lyft_ring_pattern.py). IQR and p5 / p95 over frames are given beside.
- Azimuth step: on n strided frames of the cache, the RAW cloud (stored order, sensor frame, the loader's array) is cut
  into rings by the cached counts (a ring is a stored-order segment, firing order within it); per frame the median
  |azimuth difference| of consecutive points within a ring, wrapped to (-180, 180]; reported as the median over frames
  with p10 / p90 (the form of nuScenes' 0.332, p10-p90 0.330-0.335). A dropped return doubles one difference, so the
  median holds while more than half the firings return.

    python analysis/item146_lyft40_lattice.py <out.json> [n_frames]
"""
import hashlib
import json
import os
import pickle
import sys
import zlib

import numpy as np

ROOT = '/home/koyama/data/level5-3d-object-detection/trainval/'
CACHE = '/home/koyama/data/lyft_rings/v2_40beam/rings_v2_40beam.pkl'
CACHE_SHA256 = 'a3ea47829a5dc802de3080b62a53428fe8d80578e3cdc088ea809d8fe48a49c2'   # summary_v2_40beam.json
GATE = '/home/koyama/data/lyft_rings/v2_40beam/gate204.json'
N_RINGS = 40


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def raw_rows(path):
    """The loader's raw array: float32, truncated to a multiple of 5, (N, 5) (as analysis/lyft_ring_cache.py)."""
    a = np.fromfile(str(path), dtype=np.float32, count=-1)
    if a.shape[0] % 5 != 0:
        a = a[: a.shape[0] - (a.shape[0] % 5)]
    return a.reshape([-1, 5])


def line_table(levs):
    """(median, q25, q75, p5, p95) per ring over frames; `levs` is (frames, rings) in degrees, ring 0 highest."""
    L = np.asarray(levs, dtype=np.float64)
    assert L.ndim == 2 and L.shape[1] == N_RINGS and np.isfinite(L).all(), L.shape
    med = np.median(L, axis=0)
    assert np.all(np.diff(med) < 0), 'ring medians must fall from ring 0 (highest) to the last'
    q25, q75, p5, p95 = np.percentile(L, [25, 75, 5, 95], axis=0)
    return med, q25, q75, p5, p95


def ring_step_deg(xyz, counts):
    """Median |azimuth difference| (deg) between consecutive points of the same ring; rings are stored-order segments."""
    az = np.degrees(np.arctan2(np.asarray(xyz)[:, 1], np.asarray(xyz)[:, 0]))
    ring = np.repeat(np.arange(len(counts)), np.asarray(counts, dtype=np.int64))
    assert len(ring) == len(az), 'ring counts do not cover the cloud'
    d = np.diff(az)
    d = (d + 180.0) % 360.0 - 180.0                       # wrap to [-180, 180)
    same = ring[1:] == ring[:-1]
    return float(np.median(np.abs(d[same])))


def main(out, n_frames=200):
    got = sha256(CACHE)
    assert got == CACHE_SHA256, 'ring cache hashes to %s, expected %s' % (got, CACHE_SHA256)
    gate = json.load(open(GATE))['v2_40']
    assert all(gate['pass'][g] for g in ('G1', 'G2', 'G3')), gate['pass']
    cache = pickle.load(open(CACHE, 'rb'))
    frames = cache['frames']
    stems = sorted(frames)
    levs = np.array([frames[s]['lev'] for s in stems])
    med, q25, q75, p5, p95 = line_table(levs)

    infos = pickle.load(open(ROOT + 'lyft_infos_train.pkl', 'rb'))
    path_of = {os.path.splitext(os.path.basename(i['lidar_path']))[0]: i['lidar_path'] for i in infos}
    pick = stems[::max(1, len(stems) // n_frames)][:n_frames]
    steps = []
    for s in pick:
        raw = raw_rows(ROOT + path_of[s])
        e = frames[s]
        assert int(e['n']) == len(raw) and int(np.sum(e['counts'])) == len(raw), s
        crc = zlib.crc32(np.ascontiguousarray(raw[:, :3], dtype=np.float32).tobytes()) & 0xFFFFFFFF
        assert crc == int(e['crc32']), 'cloud of %s is not the cached one' % s
        steps.append(ring_step_deg(raw[:, :3], e['counts']))
    steps = np.asarray(steps)
    gaps = -np.diff(med)
    res = dict(
        what='Lyft-40 recovered lattice (item 146 part 2): line elevations from the v2 ring cache, azimuth step on raw '
             'TRAIN clouds; label-free',
        cache=CACHE, cache_sha256=got, gate_v2_40=gate['pass'], frames_table=len(stems),
        elevations_deg=[float(x) for x in med], elevations_deg_3dp=[round(float(x), 3) for x in med],
        iqr_deg=[float(x) for x in q75 - q25], p5_p95_deg=[float(x) for x in p95 - p5],
        gaps_deg=[float(x) for x in gaps],
        frames_azimuth=len(pick), azimuth_step_deg_median=float(np.median(steps)),
        azimuth_step_deg_p10_p90=[float(x) for x in np.percentile(steps, [10, 90])],
        azimuth_step_deg_3dp=round(float(np.median(steps)), 3))
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print('table over %d frames: %.3f .. %.3f deg; gaps %.3f-%.3f; IQR max %.3f' % (
        len(stems), med[0], med[-1], gaps.min(), gaps.max(), (q75 - q25).max()))
    print('azimuth step over %d frames: median %.4f deg, p10-p90 %.4f-%.4f' % (
        len(pick), np.median(steps), *np.percentile(steps, [10, 90])))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200))
