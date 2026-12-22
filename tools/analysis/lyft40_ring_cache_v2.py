"""Ring cache of every Lyft 40-beam TRAIN frame by recovery v2-40, for RING_PATTERN (PLATFORM '40') on Lyft, and the
kept-frame list (experiments_md 20261003_05 §5 item 127). CPU only; run as a Slurm CPU job.

Method = item 124's v2-40 as its gate and its all-frames pass ran it (job 39944, PASS), imported, not re-implemented:
`lyft40_rings_v2_gate.v2_40(p, fr, prm40)` with fr = {'sweeps': the info's first sweep, 'next_raw': the next raw sweep from
Lyft's raw tables}, exactly as `lyft40_rings_v2_gate.all_frames` builds it, and the 40-beam period / reference of
explore_20261010.json.

Per frame it writes the entry the loader reads (lyft_ring_pattern.check_entry), as lyft64_ring_cache.py does: n (raw rows of
the loader's (N, 5) float32 array), crc32 of its x, y, z columns, counts (points per recovered ring; the rings are
stored-order segments, asserted) and lev (ring elevations, deg). The recovery's input is the loader's array (asserted equal to
item 124's loader, lyft_deskew_rings.load). Kept list = frames with exactly 40 rings.

Replay before anything is written (exit 1 otherwise): every frame's ring count equals item 124's per-frame count
(all_v2_40beam.json 'rings'), and the pattern under frame-seeded phases (crc32 of the stem) reproduces item 124's three
aggregates on the exact-40 frames: kept-ring histogram (equal), mean kept share and median kept gap (within 1e-9 relative).

    python3 analysis/lyft40_ring_cache_v2.py --out_dir /home/koyama/data/lyft_rings/v2_40beam --workers 8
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
import lyft40_rings_v2_gate as V  # noqa: E402  (item 124: v2_40, the gated recovery)
import lyft64_ring_cache as C64  # noqa: E402  (raw_rows, xyz_crc32, segments: the 64-beam cache's entry code)
import lyft64_rings_v2 as G  # noqa: E402  (RawTables)
from pcdet.datasets.lyft import lyft_rings as lr  # noqa: E402

N_RINGS = 40
SPACING_DEG, AZ_RES_DEG = 1.33, 0.332
ITEM124_ALL = '/home/koyama/data/lyft_rings/v2_40beam/all_v2_40beam.json'
_S = {}


def phases(stem):
    """item 124's frame-seeded phases (lyft40_rings_v2_gate._one): two rng.random() from crc32 of the stem."""
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    return rng.random(), rng.random()


def one_frame(k):
    inf, fr = _S['frames'][k]
    stem = inf['lidar_path'].split('/')[-1].replace('.bin', '')
    raw = C64.raw_rows(V.v1tool.ROOT + inf['lidar_path'])
    p = raw[:, :3].astype(np.float64)
    # A file that ends in a partial row (one Lyft val frame, host-a011_lidar1_1233090652702363606: 53,145 rows + 3 floats;
    # no train frame) is read as the loader reads it, the partial row dropped. Item 124 never read such a file, so its input
    # check applies to whole files only (T05 §5 item 149).
    whole = os.path.getsize(V.v1tool.ROOT + inf['lidar_path']) % 20 == 0
    if whole:
        assert np.array_equal(p, V.v1tool.load(inf)), '%s: the loader array is not item 124\'s input' % stem
    res = V.v2_40(p, fr, _S['prm'])
    assert len(res.ring) == len(raw), (stem, len(res.ring), len(raw))
    counts = C64.segments(res.ring, len(res.lev))
    pv, ph = phases(stem)
    keep, kr = lr.ring_pattern_mask(p, res.ring, res.lev, SPACING_DEG, AZ_RES_DEG, pv, ph)
    gap = float(np.median(np.abs(np.diff(np.sort(res.lev[kr]))))) if len(kr) > 1 else None
    rec = {'stem': stem, 'n': int(len(raw)), 'rings': int(len(res.lev)), 'kept_rings': int(len(kr)),
           'kept_share': float(keep.mean()), 'kept_gap': gap,
           'lev_min': float(np.min(res.lev)) if len(res.lev) else None,
           'lev_max': float(np.max(res.lev)) if len(res.lev) else None,
           'kept_lev_min': float(np.min(res.lev[kr])) if len(kr) else None,
           'kept_lev_max': float(np.max(res.lev[kr])) if len(kr) else None,
           'min_ring_points': int(counts.min()) if len(counts) else 0, 'tilt_deg': res.info.get('tilt_deg'),
           'partial_row': not whole}
    entry = {'n': int(len(raw)), 'crc32': C64.xyz_crc32(raw), 'counts': counts, 'lev': np.asarray(res.lev, np.float64)}
    return stem, rec, entry


def run_frames(sel, raw, prm40, workers, t0, every=2000):
    """one_frame over the infos `sel` in a fork pool: (records, {stem: cache entry})."""
    _S['frames'] = [(i, {'sweeps': (i.get('sweeps') or [])[:1], 'next_raw': raw.neighbour(i['lidar_path'].split('/')[-1],
                                                                                           'next')}) for i in sel]
    _S['prm'] = prm40
    recs, cache = [], {}
    with mp.get_context('fork').Pool(workers) as pool:
        for j, (stem, rec, entry) in enumerate(pool.imap(one_frame, range(len(sel)), chunksize=16)):
            recs.append(rec)
            cache[stem] = entry
            if (j + 1) % every == 0:
                print('%d / %d frames, %.0f s' % (j + 1, len(sel), time.time() - t0), flush=True)
    assert len(cache) == len(sel), 'duplicate frame stems'
    return recs, cache


def hist(a):
    return {str(int(k)): int(v) for k, v in zip(*np.unique(a, return_counts=True))}


def replay(recs, ref):
    """Compare this pass with item 124's all-frames output. Returns (checks, match)."""
    close = lambda a, b: a is not None and b is not None and abs(a - b) <= 1e-9 * max(1.0, abs(b))  # noqa: E731
    mine = {r['stem']: r['rings'] for r in recs}
    ex = [r for r in recs if r['rings'] == N_RINGS]
    checks = {
        'same_frames': set(mine) == set(ref['rings']),
        'ring_counts_equal': set(mine) == set(ref['rings']) and all(mine[s] == ref['rings'][s] for s in mine),
        'kept_rings_hist': hist([r['kept_rings'] for r in ex]) == ref['pattern_kept_rings_on_exact_40'],
        'kept_share_mean': close(float(np.mean([r['kept_share'] for r in ex])) if ex else None,
                                 ref['pattern_kept_share_mean_on_exact_40']),
        'kept_gap_median': close(float(np.median([r['kept_gap'] for r in ex if r['kept_gap'] is not None])) if ex else None,
                                 ref['pattern_kept_gap_median_on_exact_40'])}
    return checks, all(checks.values())


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--explore', default='/home/koyama/data/lyft_rings/explore_20261010.json')
    ap.add_argument('--item124', default=ITEM124_ALL)
    ap.add_argument('--split', choices=['train', 'val'], default='train',
                    help='val: the 40-beam frames of lyft_infos_val.pkl (T05 §5 item 149), after a reproduction of '
                         '--train_cache on --repro_frames strided TRAIN frames (item 124 covers TRAIN only, so its replay '
                         'is not run); absent = train, unchanged')
    ap.add_argument('--train_cache', default='/home/koyama/data/lyft_rings/v2_40beam/rings_v2_40beam.pkl')
    ap.add_argument('--repro_frames', type=int, default=200)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    infos = pickle.load(open(V.v1tool.ROOT + 'lyft_infos_train.pkl', 'rb'))
    prm40 = V.v1tool.params_from_explore(args.explore)['40']
    sha = subprocess.run(['git', '-C', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'),
                          'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    ref = json.load(open(args.item124))
    assert ref['mode'] == 'all' and ref['params_40'] == prm40, 'item 124\'s pass used other parameters'
    print('ST3D HEAD', sha, 'params 40', prm40, flush=True)
    raw = G.RawTables()
    repro = None
    if args.split == 'val':
        pick = C64.strided([i for i in infos if V.v1tool.platform(i) == '40'], args.repro_frames)
        _, again = run_frames(pick, raw, prm40, args.workers, t0)
        repro = C64.reproduce(again, args.train_cache)
        repro['train_cache'] = args.train_cache
        print('REPRODUCE the train cache', json.dumps(repro), flush=True)
        if not repro['match']:
            print('this code does not rebuild the train cache: nothing written', flush=True)
            sys.exit(1)
        infos = pickle.load(open(V.v1tool.ROOT + 'lyft_infos_val.pkl', 'rb'))
    sel = [i for i in infos if V.v1tool.platform(i) == '40']
    del infos
    print('40-beam %s frames: %d' % (args.split, len(sel)), flush=True)
    recs, cache = run_frames(sel, raw, prm40, args.workers, t0)
    if args.split == 'train':
        checks, match = replay(recs, ref)
        print('REPLAY against item 124', json.dumps(checks), flush=True)
        if not match:
            print('the pass differs from item 124\'s: not the gated method, nothing written', flush=True)
            sys.exit(1)
    else:
        checks = {'item124_replay': 'not run: item 124 covers TRAIN frames only; reproduce_train_cache instead'}
    kept = sorted(r['stem'] for r in recs if r['rings'] == N_RINGS)
    meta = {'method': 'lyft40_rings_v2_gate.v2_40 (recovery v2, variant v2, 40-beam sweep start = first stored point '
                      'azimuth - 0.5 deg x scan sign), as item 124 ran it (experiments_md T05 §5 items 124, 127; job 39944)',
            'explore': args.explore, 'params_40': prm40, 'st3d_head': sha, 'n_rings': N_RINGS, 'platform': '40',
            'split': args.split, 'reproduce_train_cache': repro, 'created': time.strftime('%Y-%m-%d %H:%M %Z')}
    pkl = out / 'rings_v2_40beam.pkl'
    with open(pkl, 'wb') as f:
        pickle.dump({'meta': meta, 'frames': cache}, f, protocol=4)
    kl = out / 'kept_frames_v2_40beam.txt'
    kl.write_text(''.join(s + '\n' for s in kept))
    json.dump(recs, open(out / 'frames_v2_40beam.json', 'w'))
    ex = [r for r in recs if r['rings'] == N_RINGS]
    summ = {'meta': meta, 'frames': len(recs), 'exact_40': len(kept), 'replay': checks,
            'ring_count_hist': hist([r['rings'] for r in recs]),
            'kept_rings_hist': hist([r['kept_rings'] for r in ex]),
            'kept_share_mean': float(np.mean([r['kept_share'] for r in ex])),
            'kept_gap_median': float(np.median([r['kept_gap'] for r in ex if r['kept_gap'] is not None])),
            'kept_lev_range_deg': [min(r['kept_lev_min'] for r in ex), max(r['kept_lev_max'] for r in ex)],
            'lev_range_deg': [min(r['lev_min'] for r in ex), max(r['lev_max'] for r in ex)],
            'hdl32e_fov_deg': [-30.67, 10.67],
            'rings': str(pkl), 'rings_sha256': sha256(pkl), 'kept_list': str(kl), 'kept_list_sha256': sha256(kl),
            'seconds': time.time() - t0}
    json.dump(summ, open(out / 'summary_v2_40beam.json', 'w'), indent=1)
    print('SUMMARY', json.dumps({k: v for k, v in summ.items() if k != 'meta'}), flush=True)


if __name__ == '__main__':
    main()
