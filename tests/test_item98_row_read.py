"""Item 98 (experiments_md T05 §5 item 98): the reader of a Waymo row of the x4 IA-SSD grid scored twice on Waymo val."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import item98_row_read as m  # noqa: E402
from test_item97_read import _block  # noqa: E402


def _log(row, c1, c2, job=40000):
    return _block('aaaa0001', 'i98_W_%s_x4_s666_%d_r1' % (row, job), c1, (30.0, 25.0)) + \
        _block('aaaa0002', 'i98_W_%s_x4_s666_%d_r2' % (row, job), c2, (31.0, 26.0))


def test_mean_spread_and_oracle_difference():
    out = m.read(_log('P', (40.0, 20.0), (40.4, 20.2)), 40000, 'P')
    assert abs(out['car'][0] - 40.2) < 1e-9 and abs(out['car'][1] - 20.1) < 1e-9 and abs(out['spread'] - 0.4) < 1e-9
    assert abs(out['o_minus_row'][0] - (64.4493 - 40.2)) < 1e-9 and abs(out['o_minus_row'][1] - (53.1148 - 20.1)) < 1e-9
    assert out['ped'] == (30.5, 25.5) and out['wandb'] == ['aaaa0001', 'aaaa0002']


def test_rows_jobs_and_missing_scorings_do_not_mix():
    L = _log('C1', (50.0, 30.0), (50.0, 30.0))
    assert 'problem' in m.read(L, 40000, 'P')           # another row's tags
    assert 'problem' in m.read(L, 40001, 'C1')          # another job's tags
    assert 'problem' in m.read(L[:15], 40000, 'C1')     # one scoring only
    assert 'PROBLEM' in m.report(m.read(L, 40001, 'C1'), 40001, 'C1')
    assert 'problem' in m.read(_log('O', (64.0, 53.0), (64.0, 53.0)), 40000, 'C1')   # the oracle's tags are not a row's
