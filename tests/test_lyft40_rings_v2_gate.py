"""CPU tests for tools/analysis/lyft40_rings_v2_gate.py (experiments_md T05 §5 item 124): ring recovery v2 on Lyft's
40-beam platform needs the frame's own sweep start (v1's 40-beam rule), not the 64-beam platform constant."""
import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
sys.path.insert(0, str(ROOT / 'tests'))
import _init_path  # noqa: F401,E402
import lyft40_rings_v2_gate as T  # noqa: E402
import test_lyft_rings_v2 as S  # noqa: E402
from pcdet.datasets.lyft import lyft_rings_v2 as lr2  # noqa: E402

PRM40 = {'period': 0.1, 'ref': 1.0, 'az_start': 6.435121831221703}   # explore_20261010.json's 40-beam values


def scan40(monkeypatch, a0, seed=0):
    """A moving 40-beam scan (S.scan) whose lasers start at azimuth `a0` (Lyft-40 frames start where they start)."""
    monkeypatch.setattr(S, 'A0', a0)
    return S.scan(n_lasers=40, spacing=0.58, el_top=7.2, step=0.4, seed=seed, junk=20,
                  offsets=np.linspace(-1.5, 1.5, 40), wiggle=(0.3, -0.2))


def test_v2_40_recovers_the_true_lasers_from_the_frames_own_start(monkeypatch):
    for a0, seed in ((6.4, 0), (40.0, 1), (-120.0, 2)):
        xyz, ring, fr, _ = scan40(monkeypatch, a0, seed)
        res = T.v2_40(xyz, fr, PRM40)
        assert len(res.lev) == 40 and np.mean(res.ring == ring) > 0.999    # v2's own tests' bar (seam points)


def test_the_64_beam_platform_start_cuts_a_40_beam_scan_wrongly(monkeypatch):
    """The reason for the one 40-beam change: v2's own start constant splits lasers that start elsewhere."""
    xyz, ring, fr, _ = scan40(monkeypatch, 40.0, 1)
    cfg = dataclasses.replace(lr2.Config(), n_lasers=40)          # az_start_deg = the 64-beam constant
    kw = lr2.VARIANTS['v2']
    res = lr2.recover(xyz, lr2.motion_from(fr, centred=kw['centred']), 0.1, 1.0, cfg, attitude=kw['attitude'],
                      seam=kw['seam'])
    assert len(res.lev) != 40 or np.mean(res.ring == ring) < 0.99


def test_start_40_is_v1s_first_point_rule(monkeypatch):
    xyz, _, _, _ = scan40(monkeypatch, 40.0, 1)
    az0 = float(np.degrees(np.arctan2(xyz[0, 1], xyz[0, 0])))
    assert abs(T.start_40(xyz) - (az0 - S.SIGN * 0.5)) < 1e-9


def test_draw40_replays_v1s_40_beam_gate_stream():
    infos = [{'lidar_path': 'lidar/host-a004_lidar1_%d.bin' % k, 'n40': True} for k in range(300)] + \
            [{'lidar_path': 'lidar/host-a101_lidar1_%d.bin' % k, 'n40': False} for k in range(300)]
    orig = T.v1tool.platform
    try:
        T.v1tool.platform = lambda i: '40' if i['n40'] else '64'
        got = T.draw40(infos, 202, n=20)
        rng = np.random.default_rng(202)
        sel = infos[:300]
        pick = rng.choice(len(sel), 20, replace=False)
        want = [(sel[k], rng.random(), rng.random()) for k in pick]
        assert [(g[0]['lidar_path'], g[1], g[2]) for g in got] == [(w[0]['lidar_path'], w[1], w[2]) for w in want]
    finally:
        T.v1tool.platform = orig
