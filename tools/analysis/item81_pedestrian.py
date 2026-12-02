"""Item 81 (experiments_md 20261003_05 §5 item 81; the user via the paper session, 2026-12-01: 「それぞれお願いします」; design
fixed 21:22 JST before any number of it): three Pedestrian read-outs, ANALYSIS, CPU only, from stored logs and result.pkl.

    python3 analysis/item81_pedestrian.py run ac MANIFEST.json OUTDIR   # 81a matched cut + 81c box scale (in the container)
    python3 analysis/item81_pedestrian.py run b OUTDIR                  # 81b item 73 on Pedestrian (rows from item 73's files)

Rows are read with item 77's reader, unchanged (`item77_pedestrian.read_entry`: the evaluation block or rule A on result.pkl,
and the Car gate within 0.01). Words are item 77's (`item77_pedestrian.word`).
- 81a: per target and seed, d = R9_cut - O_cut on Pedestrian BEV; d >= 2 -> the background row is "dropped" there, else "kept"
  (Car's rule, unchanged).
- 81c: per target, O - R6 per seed with item 77's floor; a row whose size swap leaves Pedestrian unscaled gets no word.
- 81b: PandarGT terms paired by seed, as Car's; floor 0.95 (item 77), the intensity term's |O^i_666 - O^i_667|; the
  background term only at seeds 81a keeps, its word only if both are kept.
Tests: tests/test_item81_pedestrian.py.
"""
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item77_pedestrian as i77  # noqa: E402

CUT = 2.0
FLOORS = {'KITTI': 2.02, 'Waymo': 0.55, 'Pandar64': 1.74, 'Lyft-40': 1.81, 'Lyft-64': 2.09, 'PandarGT': 0.95}
I73 = Path('/home/koyama/data/item73')
ROW_KEYS = {'c1': 'C1', 'p': 'P', 'l': 'L', 'r5': 'R5', 'r6': 'R6', 'r7': 'R7', 'r9': 'R9', 'oi': 'Oi', 'im': 'IM',
            'r7r': 'R7r'}  # r7r: item 88's Car-only twin; no Pedestrian term reads it, but its rule-A file sits beside the others
TERMS_73 = [('density O - C1', 'O', 'C1'), ('lattice L - P', 'L', 'P'), ('lattice thinning C1 - P', 'C1', 'P'),
            ('C1 - L', 'C1', 'L'), ('pitch O - R5', 'O', 'R5'), ('box scale O - R6', 'O', 'R6'),
            ('labelled range O - R7', 'O', 'R7'), ('background O - R9', 'O', 'R9'), ('intensity O^i - im', 'Oi', 'IM')]


def ped(rows, target, key):
    """{seed: Pedestrian BEV} of the rows that passed the gate."""
    return {r['seed']: r['ped'][0] for r in rows
            if r.get('target') == target and r.get('key') == key and r.get('status') == 'ok' and r.get('ped')}


def matched_cut(rows):
    """{target: {seed: (O_cut, R9_cut, d, 'kept' | 'dropped')}} on Pedestrian BEV."""
    out = {}
    for t in sorted({r['target'] for r in rows if r.get('key') == 'O_cut'}):
        o, r9 = ped(rows, t, 'O_cut'), ped(rows, t, 'R9_cut')
        for s in sorted(set(o) & set(r9)):
            d = r9[s] - o[s]
            out.setdefault(t, {})[s] = (o[s], r9[s], d, 'dropped' if d >= CUT else 'kept')
    return out


def box_scale(rows, floors=FLOORS):
    """{target: dict(per={seed: O - R6}, word, ped_scale)}; no word where Pedestrian boxes were not scaled."""
    out = {}
    for t in sorted({r['target'] for r in rows if r.get('key') == 'R6'}):
        o, r6 = ped(rows, t, 'O'), ped(rows, t, 'R6')
        per = {s: o[s] - r6[s] for s in sorted(set(o) & set(r6))}
        scales = {r.get('ped_scale') for r in rows if r.get('target') == t and r.get('key') == 'R6'}
        scaled = all(v not in (None, 1.0) for v in scales)
        w = i77.word(list(per.values()), floors.get(t)) if scaled else 'car-only scale: not a Pedestrian swap'
        out[t] = dict(per=per, word=w if per else 'not read', ped_scale=sorted(scales, key=str))
    return out


def terms_73(rows, cut=None, floor=FLOORS['PandarGT']):
    """[(label, {seed: term}, word, floor)] for PandarGT; `cut` is matched_cut(rows).get('PandarGT')."""
    t = 'PandarGT'
    out = []
    for label, a, b in TERMS_73:
        A, B = ped(rows, t, a), ped(rows, t, b)
        per = {s: A[s] - B[s] for s in sorted(set(A) & set(B))}
        f = floor
        if a == 'Oi':
            f = abs(A[666] - A[667]) if 666 in A and 667 in A else None
        if b == 'R9' and per:
            if not cut or any(s not in cut for s in per):
                out.append((label, per, 'not read (no matched cut at every seed)', f))
                continue
            kept = {s: v for s, v in per.items() if cut[s][3] == 'kept'}
            if len(kept) < len(per):
                out.append((label, kept, 'not read (matched cut drops %s)' % ', '.join(
                    's%d' % s for s in per if s not in kept), f))
                continue
        if per:
            out.append((label, per, i77.word(list(per.values()), f), f))
    return out


def _rule_a_bev(txt, label):
    for ln in Path(txt).read_text().splitlines():
        if ln.startswith(label):
            nums = re.findall(r'-?[0-9]+\.[0-9]+', ln)
            return float(nums[-2])
    return None


def entries_73():
    """Manifest entries of 81b from item 73's own files: R1 (procedure check), every rule-A row, the matched-cut pairs."""
    E = []

    def add(label, pkl, key, seed, txt):
        E.append(dict(target='PandarGT', group='item73', row=label, key=key, seed=seed, regime='rule_A (cone)', part='81b',
                      result_pkl=pkl, recorded_car_bev=_rule_a_bev(txt, label)))
    for label, pkl, _, _ in json.load(open(I73 / 'proccheck/rows.json')):
        add(label, pkl, 'O', int(label[-3:]), I73 / 'proccheck/protocols_Car.txt')
    for js in sorted(glob.glob(str(I73 / 'rulea/rulea_s*_*.json'))):
        for label, pkl, _, _ in json.load(open(js)):
            m = re.match(r'^([a-z0-9]+)_s(\d+) ', label)
            add(label, pkl, ROW_KEYS[m.group(1)], int(m.group(2)), js[:-5] + '.txt')
    for s in (666, 667):
        rj = I73 / ('bgcut/s%d/rows.json' % s)
        if rj.exists():
            for label, pkl, _, _ in json.load(open(rj)):
                add(label, pkl, label.split('_s')[0], s, rj.parent / 'protocols_Car.txt')
    return E


def fmt(v):
    return '%+.2f' % v


def report(rows, part):
    out = ['item 81%s, Pedestrian BEV AP_R40 @0.5 (3D beside in the rows file)' % part, '']
    bad = [r for r in rows if r.get('status') != 'ok']
    out.append('rows %d, passed the Car gate %d' % (len(rows), len(rows) - len(bad)))
    out += ['  NOT READ %s %s %s: %s' % (r.get('target'), r.get('row'), r.get('seed'), r.get('status')) for r in bad]
    out.append('')
    for r in rows:
        if r.get('status') == 'ok':
            out.append('  %-9s %-8s s%s  Ped %6.2f / %6.2f   Car %6.2f (recorded %.2f)   %s' % (
                r['target'], r['key'], r['seed'], r['ped'][0], r['ped'][1], r['car'][0], r['recorded_car_bev'], r['row']))
    cut = matched_cut(rows)
    if cut:
        out += ['', 'MATCHED CUT (Pedestrian BEV; R9_cut - O_cut >= 2 -> dropped)']
        for t, per in cut.items():
            for s, (o, r9, d, w) in per.items():
                out.append('  %-9s s%d  O_cut %6.2f  R9_cut %6.2f  d %s  -> %s' % (t, s, o, r9, fmt(d), w))
    if part == 'ac':
        out += ['', 'BOX SCALE O - R6 (item 77 words and floors)']
        for t, v in box_scale(rows).items():
            out.append('  %-9s Ped scale %s  %s  -> %s (floor %s)' % (
                t, v['ped_scale'], '  '.join('s%d %s' % (s, fmt(d)) for s, d in v['per'].items()), v['word'], FLOORS.get(t)))
    else:
        out += ['', 'PANDARGT TERMS (paired by seed; floor 0.95, intensity |O^i_666 - O^i_667|)']
        for label, per, w, f in terms_73(rows, cut.get('PandarGT')):
            m = sum(per.values()) / len(per) if per else float('nan')
            out.append('  %-26s %s  mean %s  -> %s (floor %s)' % (
                label, '  '.join('s%d %s' % (s, fmt(d)) for s, d in per.items()), fmt(m), w,
                '%.2f' % f if f is not None else 'n/a'))
    return '\n'.join(out)


def main(argv):
    if len(argv) < 4 or argv[1] != 'run' or argv[2] not in ('ac', 'b'):
        print(__doc__)
        return 2
    part = argv[2]
    if part == 'ac':
        entries, outdir = json.load(open(argv[3]))['entries'], Path(argv[4])
    else:
        entries, outdir = entries_73(), Path(argv[3])
    outdir.mkdir(parents=True, exist_ok=True)
    cache, rows = {}, []
    for e in entries:
        r = i77.read_entry(e, cache)
        r.update(key=e['key'], part=e.get('part'), ped_scale=e.get('ped_scale'))
        rows.append(r)
        print('%-9s %-8s s%s %s' % (r['target'], r['key'], r['seed'], r['status']), flush=True)
    (outdir / ('item81%s_rows.json' % part)).write_text(json.dumps(rows, indent=1, default=str))
    text = report(rows, part)
    (outdir / ('item81%s_read.txt' % part)).write_text(text + '\n')
    print(text)
    return 0 if all(r.get('status') == 'ok' for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
