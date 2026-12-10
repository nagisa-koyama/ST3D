"""Item 98, a Waymo row of the x4 IA-SSD grid scored twice on Waymo val (experiments_md 20261003_05 §5 item 98; ANALYSIS).
Reads the eval job's error log, tags i98_W_<ROW>_x4_s666_<train job>_r<1|2> (scripts/_item98_waymo_scorings_20261206.sh).

    python3 analysis/item98_row_read.py EVAL_JOB TRAIN_JOB ROW [OUT_DIR]

The row's value is the mean of the two scorings (Car AP_R40 at IoU 0.7, KITTI metric, all objects; Pedestrian beside),
printed beside the x4 Waymo oracle O (38380, gate read 2026-12-06: 64.45 / 53.11) and O - row. No bar and no decision: the
Fig. 1 cells are formed from these values as for CenterPoint's grid. Writes item98_W_<ROW>.{txt,json} into OUT_DIR.
"""
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
from item97_read import blocks  # noqa: E402

ORACLE = (64.4493, 53.1148)   # 38380, mean of 38381's two scorings (/home/koyama/data/item98/item98_gate.json)


def read(lines, train_job, row, seed=666):
    B = blocks(lines)
    sc = [B.get('i98_W_%s_x4_s%s_%s_r%d' % (row, seed, train_job, r)) for r in (1, 2)]
    if any(x is None or 'car' not in x for x in sc):
        return dict(problem='a scoring is missing', scorings=sc)
    car = tuple((sc[0]['car'][m] + sc[1]['car'][m]) / 2 for m in (0, 1))
    ped = tuple((sc[0]['ped'][m] + sc[1]['ped'][m]) / 2 for m in (0, 1)) if all('ped' in x for x in sc) else None
    return dict(row=row, car=car, ped=ped, spread=abs(sc[0]['car'][0] - sc[1]['car'][0]),
                wandb=[x['wandb'] for x in sc], o_minus_row=(ORACLE[0] - car[0], ORACLE[1] - car[1]))


def report(out, train_job, row):
    if 'problem' in out:
        return 'item 98 row %s: PROBLEM %s (train job %s)\n' % (row, out['problem'], train_job)
    L = ['item 98 row %s: x4 IA-SSD %s (seed 666), Waymo val, mean of two scorings' % (row, train_job),
         '  Car BEV / 3D %.2f / %.2f (scorings differ by %.2f BEV)   W&B %s' % (out['car'][0], out['car'][1], out['spread'],
                                                                              ', '.join(map(str, out['wandb']))),
         '  beside: O 38380 %.2f / %.2f; O - %s %+.2f / %+.2f' % (ORACLE[0], ORACLE[1], row, out['o_minus_row'][0],
                                                                 out['o_minus_row'][1])]
    if out['ped']:
        L.append('  Pedestrian BEV / 3D %.2f / %.2f (beside)' % out['ped'])
    return '\n'.join(L) + '\n'


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    err = sorted((TOOLS / 'logs').glob('error_%s_*.txt' % argv[1]))
    assert len(err) == 1, err
    out = read(open(err[0], errors='replace').read().replace('\r', '\n').split('\n'), argv[2], argv[3])
    text = report(out, argv[2], argv[3])
    print(text, end='')
    if len(argv) > 4:
        d = Path(argv[4])
        d.mkdir(parents=True, exist_ok=True)
        (d / ('item98_W_%s.txt' % argv[3])).write_text(text)
        (d / ('item98_W_%s.json' % argv[3])).write_text(json.dumps(out, indent=1, default=str))
    return 1 if 'problem' in out else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
