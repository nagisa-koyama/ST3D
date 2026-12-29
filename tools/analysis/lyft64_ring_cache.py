"""Ring cache of every Lyft 64-beam TRAIN frame for RING_PATTERN (PLATFORM '64') on Lyft, and the kept-frame list
(experiments_md 20261003_05 §5 item 121). CPU only; run as a Slurm CPU job.

Method = recovery v2 as its gate ran (ST3D b716852; gate PASS on 200 fresh frames at seed 203, job 39925), imported, not
re-implemented: `lyft_rings_v2.recover(p, lyft_rings_v2.motion_from(fr, centred=True), period, ref, Config(),
attitude=True, seam=True)` with the 64-beam period / reference of explore_20261010.json and the next sweep's pose from
Lyft's raw tables (`lyft64_rings_v2.RawTables`), exactly as `lyft64_rings_v2.gate`.

Per frame it writes the entry the loader reads (lyft_ring_pattern.check_entry), as tools/analysis/lyft_ring_cache.py does
for the 40-beam v1 cache: n (raw rows of the loader's (N, 5) float32 array), crc32 of its x, y, z columns, counts (points
per recovered ring, top laser first; the rings are stored-order segments, asserted) and lev (ring elevations, deg). A
per-frame record beside it: ring count, speed, the attitude fit (tilt, refused fits), kept rings / kept share under
RING_PATTERN with frame-seeded phases.
Kept list = frames with exactly 64 rings. The frame rule of item 121 reads `failing_share` in the summary.

Before the full pass it replays the gate's 200 frames (seed 203, lyft64_rings_v2.gate_draw, two rng.random() per frame)
and requires every frame's ring count, kept rings and kept share to equal the gate's per-frame records
(/home/koyama/data/lyft_rings/v2_gate/gate203_v2.json; discrete values equal, kept share within 1e-9 relative), so the
cache is the gated method.

    python3 analysis/lyft64_ring_cache.py --out_dir /home/koyama/data/lyft_rings/v2_64beam --workers 8
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # tools/, for _init_path
import _init_path  # noqa: F401,E402  (the live pcdet, never the image's; tests/test_pcdet_import_order.py)
import lyft_deskew_rings as ldr  # noqa: E402  (v1 gate code: ROOT, platform, speed, params_from_explore)
import lyft64_rings_v2 as G  # noqa: E402  (v2 gate code: RawTables, gate_draw)
from pcdet.datasets.lyft import lyft_rings as lr  # noqa: E402
from pcdet.datasets.lyft import lyft_rings_v2 as lr2  # noqa: E402

N_RINGS = 64
SPACING_DEG, AZ_RES_DEG = 1.33, 0.332
GATE_JSON = '/home/koyama/data/lyft_rings/v2_gate/gate203_v2.json'
GATE_SEED = 203
_STATE = {}


def raw_rows(path):
    """The loader's raw array: float32, truncated to a multiple of 5, (N, 5) (LyftDataset.get_lidar_with_sweeps)."""
    a = np.fromfile(str(path), dtype=np.float32, count=-1)
    if a.shape[0] % 5 != 0:
        a = a[: a.shape[0] - (a.shape[0] % 5)]
    return a.reshape([-1, 5])


def xyz_crc32(raw):
    return zlib.crc32(np.ascontiguousarray(raw[:, :3], dtype=np.float32).tobytes()) & 0xFFFFFFFF


def frame_phases(stem):
    """Frame-seeded RING_PATTERN phases for the per-frame diagnostic (training draws its own per sample)."""
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    return float(rng.random()), float(rng.random())


def rings_of(p, fr, prm):
    """v2 as the gate ran it (lyft64_rings_v2.gate, variant 'v2')."""
    kw = lr2.VARIANTS['v2']
    return lr2.recover(p, lr2.motion_from(fr, centred=kw['centred']), prm['period'], prm['ref'], lr2.Config(),
                       attitude=kw['attitude'], seam=kw['seam'])


def segments(ring, n_lev):
    """Points per ring, after checking the rings are stored-order segments 0..K-1."""
    ring = np.asarray(ring, dtype=np.int64)
    assert len(ring) == 0 or (ring[0] == 0 and np.all(np.diff(ring) >= 0) and ring[-1] == n_lev - 1), \
        'rings are not stored-order segments 0..K-1'
    counts = np.bincount(ring, minlength=n_lev).astype(np.int32)
    assert np.all(counts > 0) and counts.sum() == len(ring), 'a ring holds no point'
    return counts


def one_frame(k):
    fr, prm = _STATE['frames'][k], _STATE['prm']
    stem = Path(fr['lidar_path']).stem
    t0 = time.time()
    raw = raw_rows(ldr.ROOT + fr['lidar_path'])
    p = raw[:, :3].astype(np.float64)
    res = rings_of(p, fr, prm)
    sec = time.time() - t0
    assert len(res.ring) == len(raw), (stem, len(res.ring), len(raw))
    counts = segments(res.ring, len(res.lev))
    pv, ph = frame_phases(stem)
    keep, kr = lr.ring_pattern_mask(p, res.ring, res.lev, SPACING_DEG, AZ_RES_DEG, pv, ph)
    m = lr.ego_motion(fr)
    rec = {'stem': stem, 'token': fr['token'], 'host': stem.split('_')[0], 'n': int(len(raw)), 'rings': int(len(res.lev)),
           'speed_mps': None if m is None else float(np.linalg.norm(m[0][:2])), 'no_motion': m is None,
           'next_pose': fr['next_raw'] is not None, 'tilt_deg': res.info.get('tilt_deg'),
           'fit_refused_tilt_deg': res.info.get('fit_refused_tilt_deg'), 'fit_note': res.info.get('fit'),
           'monotone': bool(res.info.get('monotone')), 'kept_rings': int(len(kr)),
           'kept_share': float(keep.mean()) if len(keep) else 0.0,
           'kept_gap': float(np.median(np.abs(np.diff(np.sort(res.lev[kr]))))) if len(kr) > 1 else None,
           'lev_min': float(np.min(res.lev)) if len(res.lev) else None,
           'lev_max': float(np.max(res.lev)) if len(res.lev) else None,
           'min_ring_points': int(counts.min()) if len(counts) else 0, 'sec': sec}
    cache = {'n': int(len(raw)), 'crc32': xyz_crc32(raw), 'counts': counts, 'lev': np.asarray(res.lev, dtype=np.float64)}
    return stem, rec, cache


def strided(items, n):
    """n items at an even stride through `items`, the first included (all of them if there are no more than n): the
    reproduction sample of a --split val run (experiments_md T05 §5 item 149)."""
    items = list(items)
    if n <= 0 or len(items) <= n:
        return items
    step = len(items) / float(n)
    return [items[int(k * step)] for k in range(n)]


def reproduce(entries, train_cache, lev_tol_deg=1e-6):
    """Entries recomputed now against the stored TRAIN cache (a --split val run's check that this code is the code that
    built it): n, crc32 and the per-ring counts equal exactly, ring elevations within lev_tol_deg (floating-point sums can
    differ in the last bits across CPU types; a changed ring assignment shows in the counts)."""
    stored = pickle.load(open(train_cache, 'rb'))['frames']
    bad = []
    for stem, e in entries.items():
        s = stored.get(stem)
        if s is None:
            bad.append((stem, 'not in the train cache'))
            continue
        for k in ('n', 'crc32'):
            if e[k] != s[k]:
                bad.append((stem, k))
        if not np.array_equal(np.asarray(e['counts']), np.asarray(s['counts'])):
            bad.append((stem, 'counts'))
        el, sl = np.asarray(e['lev'], np.float64), np.asarray(s['lev'], np.float64)
        if el.shape != sl.shape or (el.size and float(np.max(np.abs(el - sl))) > lev_tol_deg):
            bad.append((stem, 'lev'))
    return {'frames': len(entries), 'n_mismatch': len(bad), 'mismatches': bad[:20], 'lev_tol_deg': lev_tol_deg,
            'match': len(entries) > 0 and not bad}


def run_frames(frames, prm, workers, t0, every=500):
    """one_frame over `frames` in a fork pool: (records, {stem: cache entry})."""
    recs, cache = [], {}
    with mp.get_context('fork').Pool(workers, initializer=init_worker, initargs=(frames, prm)) as pool:
        for j, (stem, rec, c) in enumerate(pool.imap(one_frame, range(len(frames)), chunksize=8)):
            recs.append(rec)
            cache[stem] = c
            if (j + 1) % every == 0:
                print('%d / %d frames, %.0f s' % (j + 1, len(frames), time.time() - t0), flush=True)
    assert len(cache) == len(frames), 'duplicate frame stems'
    return recs, cache


def init_worker(frames, prm):
    _STATE['frames'], _STATE['prm'] = frames, prm


def frame_of(info, raw):
    """What the recovery reads of one info: path, token, the previous sweep (infos) and the next (raw tables)."""
    f = info['lidar_path'].split('/')[-1]
    return {'lidar_path': info['lidar_path'], 'token': info['token'],
            'sweeps': [{'transform_matrix': s.get('transform_matrix', None), 'time_lag': s.get('time_lag', 0.0)}
                       for s in (info.get('sweeps', []) or [])[:1]],
            'next_raw': raw.neighbour(f, 'next')}


def replay_gate(infos, raw, prm, gate_json=GATE_JSON):
    """The gate's draw at seed 203 through this tool's per-frame code, against the gate's per-frame records."""
    pub = {r['file']: r for r in json.load(open(gate_json))['frames']}
    sel, rng = G.gate_draw(infos, GATE_SEED, 200)
    bad = []
    for inf in sel:
        f = inf['lidar_path'].split('/')[-1]
        fr = frame_of(inf, raw)
        p = raw_rows(ldr.ROOT + inf['lidar_path'])[:, :3].astype(np.float64)
        res = rings_of(p, fr, prm)
        keep, kr = lr.ring_pattern_mask(p, res.ring, res.lev, SPACING_DEG, AZ_RES_DEG, rng.random(), rng.random())
        r = pub[f]
        same = (len(res.lev) == r['rings'] and len(kr) == r['kept_rings']
                and abs(keep.mean() - r['kept_share']) <= 1e-9 * max(1.0, abs(r['kept_share'])))
        if not same:
            bad.append((f, len(res.lev), r['rings'], len(kr), r['kept_rings'], float(keep.mean()), r['kept_share']))
    return {'frames': len(sel), 'exact_64': sum(pub[i['lidar_path'].split('/')[-1]]['rings'] == N_RINGS for i in sel),
            'mismatches': bad, 'match': not bad}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def summarize(recs, rep, meta, files, seconds):
    def hist(a):
        return {str(int(k)): int(v) for k, v in zip(*np.unique(a, return_counts=True))}
    rings = np.array([r['rings'] for r in recs])
    exact = rings == N_RINGS
    sp = np.array([np.nan if r['speed_mps'] is None else r['speed_mps'] for r in recs])
    bands = [('no_motion', ~np.isfinite(sp)), ('<0.5', sp < 0.5), ('0.5-3', (sp >= 0.5) & (sp < 3)),
             ('3-8', (sp >= 3) & (sp < 8)), ('>=8', sp >= 8)]
    hosts = sorted({r['host'] for r in recs})
    ks = np.array([r['kept_share'] for r in recs])
    kr = np.array([r['kept_rings'] for r in recs])
    gaps = [r['kept_gap'] for r in recs if r['rings'] == N_RINGS and r['kept_gap'] is not None]
    return {
        'meta': meta, 'gate_replay': rep,
        'frames_64beam_train': len(recs), 'kept_exact_64': int(exact.sum()), 'failing': int((~exact).sum()),
        'failing_share': float((~exact).mean()) if len(recs) else None,
        'frame_rule': 'at most 1 % failing: O_L64 and C1 stand, failing frames left out of P and L only; '
                      'above 1 %: O and C1 trained again on the kept list (T05 item 121)',
        'frame_rule_pass': bool(len(recs) and (~exact).mean() <= 0.01),
        'ring_count_hist': hist(rings),
        'by_host': {h: {'frames': int(sum(r['host'] == h for r in recs)),
                        'kept': int(sum(r['host'] == h and r['rings'] == N_RINGS for r in recs))} for h in hosts},
        'by_speed': {b: {'frames': int(m.sum()), 'kept': int((m & exact).sum())} for b, m in bands},
        'no_next_pose': int(sum(not r['next_pose'] for r in recs)),
        'fit_refused': int(sum(r['fit_refused_tilt_deg'] is not None for r in recs)),
        'pattern_on_kept': {'kept_rings_hist': hist(kr[exact]) if exact.any() else {},
                            'kept_point_share_mean': float(ks[exact].mean()) if exact.any() else None,
                            'kept_gap_median_deg': float(np.median(gaps)) if gaps else None},
        'ring_elevation_range_on_kept_deg': [float(min(r['lev_min'] for r in recs if r['rings'] == N_RINGS)),
                                             float(max(r['lev_max'] for r in recs if r['rings'] == N_RINGS))]
        if exact.any() else None,
        'hdl32e_fov_deg': [-30.67, 10.67],
        'sec_per_frame_mean': float(np.mean([r['sec'] for r in recs])) if recs else None,
        'files': files, 'seconds': seconds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--explore', default='/home/koyama/data/lyft_rings/explore_20261010.json')
    ap.add_argument('--gate_json', default=GATE_JSON)
    ap.add_argument('--limit', type=int, default=0, help='first N frames only (smoke)')
    ap.add_argument('--split', choices=['train', 'val'], default='train',
                    help='val: the 64-beam frames of lyft_infos_val.pkl (T05 §5 item 149), after the gate replay and a '
                         'reproduction of --train_cache on --repro_frames strided TRAIN frames; absent = train, unchanged')
    ap.add_argument('--train_cache', default='/home/koyama/data/lyft_rings/v2_64beam/rings_v2_64beam.pkl')
    ap.add_argument('--repro_frames', type=int, default=200)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    infos = pickle.load(open(ldr.ROOT + 'lyft_infos_train.pkl', 'rb'))
    raw = G.RawTables()
    prm = ldr.params_from_explore(args.explore)['64']
    sha = subprocess.run(['git', '-C', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'),
                          'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    print('ST3D HEAD', sha, 'params', prm, 'v2 config', lr2.Config().__dict__, flush=True)

    rep = replay_gate(infos, raw, prm, args.gate_json)
    print('GATE REPLAY', json.dumps(rep), flush=True)
    assert rep['match'], 'the gate replay differs from the gate\'s per-frame records: not the gated method, stop'

    repro = None
    if args.split == 'val':
        pick = strided([frame_of(i, raw) for i in infos if ldr.platform(i) == '64'], args.repro_frames)
        _, again = run_frames(pick, prm, args.workers, t0)
        repro = reproduce(again, args.train_cache)
        repro['train_cache'] = args.train_cache
        print('REPRODUCE the train cache', json.dumps(repro), flush=True)
        if not repro['match']:
            print('this code does not rebuild the train cache: nothing written', flush=True)
            sys.exit(1)
        infos = pickle.load(open(ldr.ROOT + 'lyft_infos_val.pkl', 'rb'))
    frames = [frame_of(i, raw) for i in infos if ldr.platform(i) == '64']
    del infos
    if args.limit:
        frames = frames[:args.limit]
    print('64-beam %s frames: %d (next pose missing on %d)' % (args.split, len(frames),
                                                              sum(f['next_raw'] is None for f in frames)), flush=True)
    recs, cache = run_frames(frames, prm, args.workers, t0)
    kept = sorted(r['stem'] for r in recs if r['rings'] == N_RINGS)
    assert all(s.split('_')[0] in ldr.H64 for s in kept)

    meta = {'method': 'lyft_rings_v2.recover, variant v2 (seam + attitude, centred motion through the previous and next '
                      'poses) as lyft64_rings_v2.gate ran it (experiments_md T05 §5 item 121, gate job 39925)',
            'explore': args.explore, 'params_64': prm, 'v2_config': lr2.Config().__dict__, 'st3d_head': sha,
            'n_rings': N_RINGS, 'platform': '64', 'split': args.split, 'reproduce_train_cache': repro,
            'created': time.strftime('%Y-%m-%d %H:%M %Z')}
    pkl = out / 'rings_v2_64beam.pkl'
    with open(pkl, 'wb') as f:
        pickle.dump({'meta': meta, 'frames': cache}, f, protocol=4)
    kl = out / 'kept_frames_v2_64beam.txt'
    kl.write_text(''.join(s + '\n' for s in kept))
    json.dump(recs, open(out / 'frames_v2_64beam.json', 'w'))
    files = {'rings': str(pkl), 'rings_sha256': sha256(pkl), 'kept_list': str(kl), 'kept_list_sha256': sha256(kl),
             'kept_list_bytes': kl.stat().st_size}
    summ = summarize(recs, rep, meta, files, time.time() - t0)
    json.dump(summ, open(out / 'summary_v2_64beam.json', 'w'), indent=1)
    print('SUMMARY', json.dumps({k: v for k, v in summ.items() if k != 'meta'}), flush=True)


if __name__ == '__main__':
    main()
