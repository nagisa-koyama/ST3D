"""experiments_md episodes/20270102_02, item 196: half and twice as many random beams as item 194's row at its number of points.

- each configuration is R's (item 194) but for the spacing and the azimuth step, and the step is the calibrated one's rounding;
- at 0.665 deg no beam of a Waymo-like table is drawn twice, and a draw holds twice R's beams (2.66 deg: half).
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
sys.path.insert(0, TOOLS)
import _init_path  # noqa: F401,E402

D = 'cfgs/da-ieee-access-analysis/'
R = D + 'item194/centerpoint-item194-w2n-randomrows.yaml'
ARMS = {'twice': (D + 'item196/centerpoint-item196-w2n-beams-twice.yaml', 0.665), 'half': (D + 'item196/centerpoint-item196-w2n-beams-half.yaml', 2.66)}


def _load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd(); os.chdir(TOOLS)
    try:
        return cfg_from_yaml_file(path, EasyDict())
    finally:
        os.chdir(cwd)


def _plain(x):
    return {k: _plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'} if isinstance(x, dict) else [_plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def test_configs_differ_from_r_in_the_spacing_and_the_step_only():
    for path, spacing in ARMS.values():
        a, b = _plain(_load(path)), _plain(_load(R))
        pa, pb = a['DATA_CONFIG']['RING_PATTERN'], b['DATA_CONFIG']['RING_PATTERN']
        assert pa.pop('SPACING_DEG') == spacing and pb.pop('SPACING_DEG') == 1.33
        step = pa.pop('AZ_RES_DEG')
        assert pb.pop('AZ_RES_DEG') == 0.332 and abs(step * spacing / (0.332 * 1.33) - 1) < 0.15 and step > 360 / 2650
        assert pa['ROW_DRAW'] == 'random' and a == b


def test_draws_hold_half_and_twice_the_beams():
    from pcdet.datasets.waymo.waymo_rings import random_rows
    inc = np.radians(np.concatenate([np.linspace(2.4, -5, 40), np.linspace(-5.3, -17.6, 24)]))             # finer above, as Waymo's TOP
    rng = np.random.default_rng(0)
    n = {s: np.mean([len(random_rows(inc, s, rng.random(), rng)) for _ in range(400)]) for s in (0.665, 1.33, 2.66)}
    assert abs(n[0.665] / n[1.33] - 2) < 0.05 and abs(n[2.66] / n[1.33] - 0.5) < 0.03
