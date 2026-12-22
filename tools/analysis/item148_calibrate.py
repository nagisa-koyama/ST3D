"""Item 148 part B (experiments_md 20261003_05 §5 item 148, design fixed 2026-12-22 22:47 JST): the azimuth step of S2,
the P_s->N lattice at 2.0 deg, chosen so its in-grid points per frame (0-70 m) match P's, the 1.33 deg / 0.332 deg lattice
row (28034 / 28279). CPU, analysis; no label is read beyond what the training loader reads.

Rule (fixed in the design): `arm_point_count_bins.measure` over 300 strided source TRAIN frames in training mode for P and
for S2 at a trial step; the next step is the last one times S2's count over P's, rounded to 0.001 deg; up to four trials;
accept the first within 2 % of P's count; stop when none is, or when a step would go below the Pandar64's native 0.2 deg.

    python analysis/item148_calibrate.py run [--frames 300] [--out /home/koyama/data/item148/cal]
    python analysis/item148_calibrate.py cfg <az>     # print the S2 config text for an accepted step
    python analysis/item148_calibrate.py gate         # measure the committed S2 config; exit 1 unless its step is the
                                                      # accepted one and its count is within 2 % of P's
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_point_count_bins as A  # noqa: E402

P_CFG = 'cfgs/da-ieee-access/centerpoint-ringpattern-pandaset2nuscenes.yaml'
SPACING = 2.0
AZ_FIRST = 0.25          # 0.332 x 15 / 19 kept channels, rounded
AZ_MIN = 0.2             # the Pandar64's native azimuth step at 10 Hz
TOL = 0.02
TRIALS = 4
DECISION_BINS = 14       # 0-70 m


def cfg_text(az, header=''):
    return (header + '_BASE_CONFIG_: %s\nDATA_CONFIG:\n    RING_PATTERN:\n        SPACING_DEG: %.1f\n'
            '        AZ_RES_DEG: %.3f\n' % (P_CFG, SPACING, az))


def in_grid(res):
    """Mean in-grid source points per frame over 0-70 m."""
    return float(sum(res['source']['points']['mean'][:DECISION_BINS]))


def next_step(az, count, ref):
    return round(az * count / ref, 3)


def accepted(count, ref):
    return abs(count / ref - 1.0) <= TOL


def run(frames, out):
    os.makedirs(out, exist_ok=True)
    p_json = os.path.join(out, 'p_lattice.json')
    A.measure(P_CFG, frames, p_json)
    ref = in_grid(json.load(open(p_json)))
    trials, az, chosen = [], AZ_FIRST, None
    for k in range(TRIALS):
        if az < AZ_MIN:
            trials.append(dict(az=az, stopped='below the native 0.2 deg'))
            break
        c = os.path.join(out, 's200_az%.3f.yaml' % az)
        with open(c, 'w') as f:
            f.write(cfg_text(az, '# item 148 calibration trial %d (analysis/item148_calibrate.py)\n' % (k + 1)))
        j = os.path.join(out, 's200_az%.3f.json' % az)
        A.measure(c, frames, j)
        res = json.load(open(j))
        cnt = in_grid(res)
        r = A.reading(json.load(open(p_json))['source']['points'], res['source']['points'], res['target']['points'])
        trials.append(dict(az=az, count=cnt, ratio=cnt / ref, json=j, bins_outside=[f'{5 * i}-{5 * i + 5}' for i in r['bins_outside']],
                           boxes_per_frame=res['source'].get('boxes_per_frame'),
                           car_points_median=res['source'].get('car_points_median')))
        print('trial %d: az %.3f -> %.0f in-grid points per frame, S2 / P %.4f' % (k + 1, az, cnt, cnt / ref), flush=True)
        if accepted(cnt, ref):
            chosen = az
            break
        az = next_step(az, cnt, ref)
    p = json.load(open(p_json))['source']
    summary = dict(spacing=SPACING, frames=frames, p_count=ref, p_boxes_per_frame=p.get('boxes_per_frame'),
                   p_car_points_median=p.get('car_points_median'), trials=trials, accepted_az=chosen,
                   passed=chosen is not None)
    with open(os.path.join(out, 'calibration.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    return 0 if chosen is not None else 1


S2_CFG = 'cfgs/da-ieee-access-analysis/item148/centerpoint-item148-ringpattern-s200-pandaset2nuscenes.yaml'


def gate(frames, out, cfg_file=S2_CFG):
    cal = json.load(open(os.path.join(out, 'calibration.json')))
    text = open(cfg_file).read()
    step_ok = cal.get('accepted_az') is not None and ('AZ_RES_DEG: %.3f' % cal['accepted_az']) in text \
        and ('SPACING_DEG: %.1f' % SPACING) in text
    j = os.path.join(out, 'gate_s200.json')
    A.measure(cfg_file, frames, j)
    res = json.load(open(j))
    cnt = in_grid(res)
    r = A.reading(json.load(open(os.path.join(out, 'p_lattice.json')))['source']['points'], res['source']['points'],
                  res['target']['points'])
    trial = [t for t in cal['trials'] if t.get('az') == cal.get('accepted_az')]
    g = dict(cfg=cfg_file, step_in_cfg=step_ok, count=cnt, ratio=cnt / cal['p_count'], passed=step_ok and accepted(cnt, cal['p_count']),
             reproduces_trial=bool(trial) and abs(cnt - trial[0]['count']) < 1e-6,
             bins_outside=[f'{5 * i}-{5 * i + 5}' for i in r['bins_outside']])
    with open(os.path.join(out, 'gate.json'), 'w') as f:
        json.dump(g, f, indent=1)
    print(json.dumps(g, indent=1))
    return 0 if g['passed'] else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['run', 'cfg', 'gate'])
    ap.add_argument('az', nargs='?', type=float)
    ap.add_argument('--frames', type=int, default=300)
    ap.add_argument('--out', default='/home/koyama/data/item148/cal')
    a = ap.parse_args()
    if a.mode == 'cfg':
        sys.stdout.write(cfg_text(a.az))
        sys.exit(0)
    sys.exit(gate(a.frames, a.out) if a.mode == 'gate' else run(a.frames, a.out))
