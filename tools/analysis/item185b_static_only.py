"""Item 185 b (experiments_md 20261003_05 §5): the resampled target on standing cars alone, after 185 was read (a diagnosis, no decision).

Car BEV AP at IoU 0.7 on the cars at 1 m/s or less. Moving cars, and cars of unknown speed, count neither as hits nor as misses, and a detection that
matches no standing car is left out if it lies near a moving one: within half its length + 2 m + the way it went during the accumulated clouds. The same
rule for the recorded (S) and the resampled cloud (R). All frames, and the frames by the sensor's own displacement.

    python3 analysis/item185b_static_only.py [DIR]
"""
import pickle
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis')); sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import item182_waymo_gap_by_car as I  # noqa: E402
import waymo_target_residual as W  # noqa: E402

SPAN = {'n2w': 0.6, 'w2n': 0.95}          # seconds covered by the accumulated clouds
MOVING = 1.0


def keep_detections(det, moving, speed, span):
    """False where a detection centre lies near a moving car (unknown speeds count as 15 m/s)."""
    if not len(det) or not len(moving):
        return np.ones(len(det), bool)
    reach = moving[:, 3] / 2 + 2.0 + np.where(np.isnan(speed), 15.0, speed) * span
    return ~(np.linalg.norm(det[:, None, :2] - moving[None, :, :2], axis=2) < reach[None]).any(1)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else '/storage/item185')
    for pair, span in SPAN.items():
        d = pickle.load(open(out / (pair + '.pkl'), 'rb')); gt = d['gt']; res = {}; n = {}
        for (k, c), v in d['rec'].items():
            rows = []
            for f, (box, speed, ego) in gt.items():
                st = speed <= MOVING; b, s = v[f]; m = W.greedy_match(box[st], b, s, 0.7)[0]; keep = (m >= 0) | keep_detections(b, box[~st], speed[~st], span)
                rows.append((s[keep], m[keep] >= 0, st.sum(), ego))
            for name, use in (('all', lambda e: True), ('ego < 1 m', lambda e: e < 1), ('ego 1-5 m', lambda e: 1 <= e < 5), ('ego >= 5 m', lambda e: e >= 5)):
                r = [x for x in rows if use(x[3])]; n[name] = (len(r), sum(x[2] for x in r)); res[k, c, name] = I.ap_r40(np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r]), n[name][1])
        dets = list(dict.fromkeys(k[0] for k in d['rec'])); names = list(dict.fromkeys(x[0] for x in dets))
        print('\n# %s, standing cars alone, Car BEV AP at IoU 0.7, seeds 666 / 667\n| detector | frames | cars | S | R | R - S |\n|---|---|---|---|---|---|' % pair)
        for x in names:
            for g in n:
                a = [res[(x, s), 'S', g] for s in (666, 667)]; b = [res[(x, s), 'R', g] for s in (666, 667)]
                print('| %s | %s (%d) | %d | %.2f / %.2f | %.2f / %.2f | %+.2f / %+.2f |' % (x, g, *n[g], *a, *b, b[0] - a[0], b[1] - a[1]))


if __name__ == '__main__':
    main()
