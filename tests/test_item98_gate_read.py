"""Item 98 phase 1 (experiments_md T05 §5 item 98): the gate reader of the x4 IA-SSD Waymo oracle."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import item98_gate_read as m  # noqa: E402
from test_item97_read import _block  # noqa: E402


def _log(c1, c2, job=40000):
    return _block('aaaa0001', 'i98_W_O_x4_s666_%d_r1' % job, c1, (30.0, 25.0)) + \
        _block('aaaa0002', 'i98_W_O_x4_s666_%d_r2' % job, c2, (31.0, 26.0))


def test_passes_only_when_both_bev_and_3d_clear_the_bar():
    out = m.read(_log((61.0, 47.0), (61.2, 47.2)), 40000)
    assert out['gate'] == 'passes' and abs(out['car'][0] - 61.1) < 1e-9 and abs(out['spread'] - 0.2) < 1e-9
    assert m.read(_log((65.0, 46.0), (65.0, 46.0)), 40000)['gate'] == 'below bar'      # 3D short
    assert m.read(_log((60.9, 50.0), (60.9, 50.0)), 40000)['gate'] == 'below bar'      # BEV short by 0.02
    assert m.read(_log((60.92, 46.77), (60.92, 46.77)), 40000)['gate'] == 'passes'     # at the bar


def test_missing_scoring_and_wrong_job():
    L = _log((61.0, 47.0), (61.0, 47.0))
    assert 'problem' in m.read(L[:15], 40000)
    assert 'problem' in m.read(L, 40001)
    assert 'PROBLEM' in m.report(m.read(L, 40001), 40001)
