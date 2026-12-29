"""Item 98 phase 1, the gate (experiments_md 20261003_05 §5 item 98; design fixed before any number): the x4 IA-SSD Waymo
oracle at seed 666 scored twice on Waymo val (eval job's error log, tags i98_W_O_x4_s666_<train job>_r<1|2>).

    python3 analysis/item98_gate_read.py EVAL_JOB TRAIN_JOB [OUT_DIR]

The oracle's value is the mean of the two scorings (Car AP_R40 at IoU 0.7, KITTI metric, all objects; Pedestrian at 0.5
beside). Gate (20261011_07 §3, unchanged): sound if Car BEV >= 60.92 AND 3D >= 46.77. Beside, never deciding: W2 (x4 at
65,536 voxel-sampled points, 28286) 64.08 / 51.07 and the x1 PB oracle 57.83 / 43.99 (item 97).
"""
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
from item97_read import blocks  # noqa: E402

BAR = (60.92, 46.77)
BESIDE = {'W2 (x4, 65,536 voxel, 28286)': (64.08, 51.07), 'x1 PB oracle (item 97, two seeds)': (57.83, 43.99)}


def read(lines, train_job):
    B = blocks(lines)
    sc = [B.get('i98_W_O_x4_s666_%s_r%d' % (train_job, r)) for r in (1, 2)]
    if any(x is None or 'car' not in x for x in sc):
        return dict(problem='a scoring is missing', scorings=sc)
    car = tuple((sc[0]['car'][m] + sc[1]['car'][m]) / 2 for m in (0, 1))
    ped = tuple((sc[0]['ped'][m] + sc[1]['ped'][m]) / 2 for m in (0, 1)) if all('ped' in x for x in sc) else None
    return dict(car=car, ped=ped, spread=abs(sc[0]['car'][0] - sc[1]['car'][0]), wandb=[x['wandb'] for x in sc],
                gate='passes' if car[0] >= BAR[0] and car[1] >= BAR[1] else 'below bar')


def report(out, train_job):
    if 'problem' in out:
        return 'item 98 gate: PROBLEM %s (train job %s)\n' % (out['problem'], train_job)
    L = ['item 98 gate: x4 IA-SSD Waymo oracle %s (seed 666), Waymo val, mean of two scorings' % train_job,
         '  Car BEV / 3D %.2f / %.2f (scorings differ by %.2f BEV)   W&B %s' % (out['car'][0], out['car'][1], out['spread'],
                                                                              ', '.join(map(str, out['wandb'])))]
    if out['ped']:
        L.append('  Pedestrian BEV / 3D %.2f / %.2f (beside)' % out['ped'])
    L.append('  bar %.2f / %.2f: %s' % (BAR[0], BAR[1], out['gate'].upper()))
    for k, v in BESIDE.items():
        L.append('  beside: %s %.2f / %.2f' % (k, v[0], v[1]))
    return '\n'.join(L) + '\n'


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    err = sorted((TOOLS / 'logs').glob('error_%s_*.txt' % argv[1]))
    assert len(err) == 1, err
    out = read(open(err[0], errors='replace').read().replace('\r', '\n').split('\n'), argv[2])
    text = report(out, argv[2])
    print(text, end='')
    if len(argv) > 3:
        d = Path(argv[3])
        d.mkdir(parents=True, exist_ok=True)
        (d / 'item98_gate.txt').write_text(text)
        (d / 'item98_gate.json').write_text(json.dumps(out, indent=1, default=str))
    return 1 if 'problem' in out else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
