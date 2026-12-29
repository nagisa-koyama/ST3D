"""CPU tests for tools/analysis/lyft40_ring_cache_v2.py (experiments_md T05 §5 item 127): the v2-40 cache is item 124's
gated recovery, refused unless it replays item 124's all-frames pass, and its entries are what the loader checks."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
sys.path.insert(0, str(ROOT / 'tests'))
import _init_path  # noqa: F401,E402
import lyft40_ring_cache_v2 as T  # noqa: E402
import test_lyft40_rings_v2_gate as G40  # noqa: E402
from pcdet.datasets.lyft import lyft_ring_pattern as RP  # noqa: E402


def recs(n=6, rings=40):
    return [{'stem': 's%d' % i, 'rings': rings, 'kept_rings': 17 + (i % 2), 'kept_share': 0.25 + 0.01 * i,
             'kept_gap': 1.34} for i in range(n)]


def ref_of(rs):
    ex = [r for r in rs if r['rings'] == 40]
    return {'rings': {r['stem']: r['rings'] for r in rs},
            'pattern_kept_rings_on_exact_40': T.hist([r['kept_rings'] for r in ex]),
            'pattern_kept_share_mean_on_exact_40': float(np.mean([r['kept_share'] for r in ex])),
            'pattern_kept_gap_median_on_exact_40': float(np.median([r['kept_gap'] for r in ex]))}


def test_replay_passes_on_item124s_own_values():
    rs = recs()
    assert T.replay(rs, ref_of(rs))[1]


def test_replay_refuses_a_different_ring_count_share_or_frame_set():
    rs = recs()
    ref = ref_of(rs)
    bad = [dict(r) for r in rs]
    bad[2]['rings'] = 39
    checks, ok = T.replay(bad, ref)
    assert not ok and not checks['ring_counts_equal']
    bad = [dict(r) for r in rs]
    bad[0]['kept_share'] += 1e-6
    checks, ok = T.replay(bad, ref)
    assert not ok and not checks['kept_share_mean']
    checks, ok = T.replay(rs[:-1], ref)
    assert not ok and not checks['same_frames']


def test_phases_are_item124s(monkeypatch):
    import zlib
    rng = np.random.default_rng(zlib.crc32(b'host-a017_lidar1_1'))
    assert T.phases('host-a017_lidar1_1') == (rng.random(), rng.random())


def test_entry_of_a_synthetic_40_beam_scan_passes_the_loaders_check(monkeypatch, tmp_path):
    xyz, ring, fr, _ = G40.scan40(monkeypatch, 40.0, 1)
    raw = np.zeros((len(xyz), 5), np.float32)
    raw[:, :3] = xyz
    f = tmp_path / 'host-x_lidar1_1.bin'
    raw.tofile(f)
    inf = {'lidar_path': 'host-x_lidar1_1.bin'}
    monkeypatch.setattr(T.V.v1tool, 'ROOT', str(tmp_path) + '/')
    T._S['frames'], T._S['prm'] = [(inf, fr)], G40.PRM40
    stem, rec, entry = T.one_frame(0)
    assert stem == 'host-x_lidar1_1' and rec['rings'] == 40
    RP.check_entry(stem, entry, raw, 40)
    keep = RP.ring_pattern_keep(stem, raw, entry, {'N_RINGS': 40, 'SPACING_DEG': 1.33, 'AZ_RES_DEG': 0.332},
                                rng=np.random.RandomState(0))
    assert 0 < keep.sum() < len(raw)


def test_a_file_ending_in_a_partial_row_is_read_as_the_loader_reads_it(monkeypatch, tmp_path):
    """Lyft val host-a011_lidar1_1233090652702363606 holds 53,145 rows + 3 floats (job 41984 died on it: item 124's reader
    reshapes the whole file). The tool must take the loader's array (partial row dropped) and flag the frame."""
    xyz, ring, fr, _ = G40.scan40(monkeypatch, 40.0, 1)
    raw = np.zeros((len(xyz), 5), np.float32)
    raw[:, :3] = xyz
    f = tmp_path / 'host-x_lidar1_2.bin'
    np.concatenate([raw.ravel(), np.float32([1.0, 2.0, 3.0])]).astype(np.float32).tofile(f)
    inf = {'lidar_path': 'host-x_lidar1_2.bin'}
    monkeypatch.setattr(T.V.v1tool, 'ROOT', str(tmp_path) + '/')
    T._S['frames'], T._S['prm'] = [(inf, fr)], G40.PRM40
    stem, rec, entry = T.one_frame(0)
    assert rec['partial_row'] and rec['n'] == len(raw) and entry['n'] == len(raw) and rec['rings'] == 40
    RP.check_entry(stem, entry, raw, 40)
    # a whole file keeps item 124's input check and is not flagged
    g = tmp_path / 'host-x_lidar1_3.bin'
    raw.tofile(g)
    T._S['frames'] = [({'lidar_path': 'host-x_lidar1_3.bin'}, fr)]
    assert not T.one_frame(0)[1]['partial_row']
