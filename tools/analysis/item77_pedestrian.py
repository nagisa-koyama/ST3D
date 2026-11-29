"""Item 77 (experiments_md 20261003_05 §5 item 77; request from the user via the paper session, 2026-11-30: 「載せるかは未定だが、
Pedestrian の結果は知っておきたい。箱スケールは保留でいい」; design fixed 02:38 JST before any Pedestrian number): the Pedestrian
read-out of the existing factor-swap and method rows. ANALYSIS (target labels score only). CPU only, from stored logs and
predictions; nothing is trained.

    python3 analysis/item77_pedestrian.py run MANIFEST.json OUTDIR      # in the container (PandaSet rows rescore)
    python3 analysis/item77_pedestrian.py finish MANIFEST.json OUTDIR   # GT counts, terms, report from OUTDIR's saved rows

Per manifest entry (built first, from T05 / the ledger / the supplement's comments):
- log rows (KITTI, Waymo, Lyft, nuScenes targets): the evaluation is the span of the row's error log from a
  `Performance of EPOCH N` line to the next `Result is save to <dir>` line, picked by the entry's epoch and / or result
  directory. Car BEV / 3D at 0.7 and Pedestrian BEV / 3D at 0.5 (and at 0.25 beside) are read from its moderate column
  (KITTI's moderate; the three columns are identical on the other targets).
- rule-A rows (Pandar64, PandarGT): `pandaset_eval_protocols.score` on the stored result.pkl, rule A, Car and Pedestrian
  (device 0 spin / 1 flash; the cone for flash), the 0.25 block parsed from the evaluator's text.
Gate: the Car BEV read here reproduces the entry's recorded Car BEV within 0.01, or the row is not read.
Words: `word` below (T05 item 77). Tests: tests/test_item77_pedestrian.py.
"""
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
GATE = 0.01
CAR = 'Car AP_R40@0.70, 0.70, 0.70:'
PED = 'Pedestrian AP_R40@0.50, 0.50, 0.50:'
PED25 = 'Pedestrian AP_R40@0.50, 0.25, 0.25:'
RULE_A_TARGETS = {'Pandar64': (0, False), 'PandarGT': (1, True)}


def host(path):
    return str(path).replace('/storage/', '/home/koyama/data/')


def read_lines(paths):
    lines = []
    for p in paths:
        try:
            lines += Path(p).read_bytes().decode('utf-8', 'replace').replace('\r', '\n').split('\n')
        except OSError:
            pass
    return lines


def _block(lines, i, header):
    """(bev, 3d) of the moderate column of the AP block whose header is at or after line i, before the next header of
    the same name; None if absent."""
    for k in range(i, min(i + 6, len(lines))):
        if lines[k].startswith('bev'):
            bev = float(lines[k].split(':')[1].split(',')[1])
            d3 = float(lines[k + 1].split(':')[1].split(',')[1])
            return bev, d3
    return None


def evaluations(lines):
    """Every evaluation in a log: dict(epoch, result_dir, car, ped, ped25), in log order."""
    out, cur = [], None
    for i, ln in enumerate(lines):
        m = re.search(r'Performance of EPOCH (\S+)', ln)
        if m:
            cur = dict(epoch=m.group(1), result_dir=None, car=None, ped=None, ped25=None)
            continue
        if cur is None:
            continue
        s = ln.strip()
        if s == CAR and cur['car'] is None:
            cur['car'] = _block(lines, i + 1, CAR)
        elif s == PED and cur['ped'] is None:
            cur['ped'] = _block(lines, i + 1, PED)
        elif s == PED25 and cur['ped25'] is None:
            cur['ped25'] = _block(lines, i + 1, PED25)
        elif 'Result is save to' in ln:
            cur['result_dir'] = host(ln.split('Result is save to', 1)[1].strip())
            out.append(cur)
            cur = None
    return out


def _tail(path, k=6):
    """The last k components of a result directory: the container's repo / data prefixes differ between logs."""
    return '/'.join(host(path).rstrip('/').split('/')[-k:])


def pick(evals, epoch=None, result_dir=None, recorded=None):
    """The evaluation an entry names: by result directory, else by epoch (the last one at that epoch). If neither
    resolves to exactly one, the one whose Car BEV equals the recorded value (flagged)."""
    cand = evals
    if result_dir:
        rd = _tail(result_dir)
        cand = [e for e in cand if e['result_dir'] and _tail(e['result_dir']) == rd]
    if epoch is not None:
        cand = [e for e in cand if str(e['epoch']) == str(epoch)]
    if cand:
        return cand[-1], 'named'
    if recorded is not None:
        hit = [e for e in evals if e['car'] and abs(e['car'][0] - recorded) <= GATE]
        if len(hit) >= 1:
            return hit[-1], 'by Car value'
    return None, 'not found'


def word(values, floor=None):
    """T05 item 77's words: two or more seeds, 'detected' if |mean| >= max(2, floor) with one sign at every seed; one
    seed, 'detected' if |value| >= max(3, floor); else 'n.d.'."""
    vals = [v for v in values if v is not None]
    f = floor or 0.0
    if len(vals) >= 2:
        m = sum(vals) / len(vals)
        one_sign = all(v > 0 for v in vals) or all(v < 0 for v in vals)
        return 'detected' if abs(m) >= max(2.0, f) and one_sign else 'n.d.'
    if len(vals) == 1:
        return 'detected' if abs(vals[0]) >= max(3.0, f) else 'n.d.'
    return 'not read'


def _parse_text_block(text, header):
    lines = text.split('\n')
    for i, ln in enumerate(lines):
        if ln.strip() == header:
            return _block(lines, i + 1, header)
    return None


class _Capture:
    """Wraps the official evaluator to keep its text and GT annos (for the 0.25 block and the GT count)."""

    def __init__(self, official):
        self.official, self.text, self.gt = official, None, None

    def __getattr__(self, name):
        return getattr(self.official, name)

    def get_official_eval_result(self, g, d, classes, *a, **k):
        text, ap = self.official.get_official_eval_result(g, d, classes, *a, **k)
        self.text, self.gt = text, g
        return text, ap


def n_valid(official, gt_annos, cls_index):
    import numpy as np
    empty = {'name': np.zeros(0, dtype=str), 'bbox': np.zeros((0, 4)), 'alpha': np.zeros(0)}
    return int(sum(official.clean_data(g, empty, cls_index, 1)[0] for g in gt_annos))


def rule_a(entry, cache):
    """Car and Pedestrian under rule A from the entry's result.pkl (pandaset_eval_protocols, unchanged)."""
    import pickle
    sys.path.insert(0, str(TOOLS / 'analysis'))
    import pandaset_eval_protocols as pep
    device, cone = RULE_A_TARGETS[entry['target']]
    if 'official' not in cache:
        cache['official'] = pep.load_official_eval()
    if device not in cache:
        cache[device] = pep.gt_with_counts(device)
    dets = pickle.load(open(host(entry['result_pkl']), 'rb'))
    out = {}
    for cls, idx in (('Car', 0), ('Pedestrian', 1)):
        cap = _Capture(cache['official'])
        bev, d3 = pep.score(cache[device], dets, cone, 'rule_A', cap, cls)
        out[cls] = (float(bev), float(d3))
        if cls == 'Pedestrian':
            out['ped25'] = _parse_text_block(cap.text, PED25)
            out['ped_gt'] = n_valid(cache['official'], cap.gt, idx)
    return out


def read_entry(entry, cache):
    rec = entry.get('recorded_car_bev')
    base = {k: entry.get(k) for k in ('target', 'group', 'row', 'seed', 'train_job', 'train_wandb', 'eval_job', 'regime')}
    if entry['target'] in RULE_A_TARGETS and 'rule_A' in (entry.get('regime') or 'rule_A'):
        if not entry.get('result_pkl') or not Path(host(entry['result_pkl'])).exists():
            return dict(base, status='no result.pkl')
        r = rule_a(entry, cache)
        car, ped, ped25, how = r['Car'], r['Pedestrian'], r['ped25'], 'rule A on result.pkl'
        extra = dict(ped_gt=r['ped_gt'])
    else:
        evs = evaluations(read_lines(entry.get('log_files', [])))
        eid = entry.get('eval_id') or {}
        e, how = pick(evs, eid.get('epoch'), eid.get('result_dir'), rec)
        if e is None:
            return dict(base, status='evaluation not found (%d in the log)' % len(evs))
        car, ped, ped25, extra = e['car'], e['ped'], e['ped25'], dict(epoch=e['epoch'], result_dir=e['result_dir'])
    if car is None:
        return dict(base, status='no Car block', how=how, **extra)
    ok = rec is not None and abs(car[0] - rec) <= GATE
    return dict(base, status='ok' if ok else 'GATE FAILED', how=how, car=car, recorded_car_bev=rec,
                ped=ped if ok else None, ped25=ped25 if ok else None, **extra)


METHOD_KEYS = [('W->N lattice thinning', 'WN_P'), ('W->N density-matched', 'WN_C1'), ('W->N count-matched', 'WN_L'),
               ('P_s->N lattice thinning', 'PN_P'), ('P_s->N density-matched', 'PN_C1'), ('P_s->N count-matched', 'PN_L'),
               ('nuScenes oracle', 'O'), ('N->K source-only control', 'NK_ctrl'), ('N->K accumulation teacher', 'NK_T'),
               ('N->K student', 'NK_S'), ('N->W teacher', 'NW_T'), ('N->W student', 'NW_S'),
               ('Waymo oracle 26398', 'O_1x6'), ('S3 source-only control', 'S3_ctrl'), ('S3 accumulation', 'S3_acc'),
               ('S3 GBlobs', 'S3_gblobs'), ('S3 flash oracle', 'O')]
ORACLE_NAMES = {'O', 'O2', 'O_P', 'O_L64', 'O_L40'}
# (label, group of A, key A, group of B, key B): term = A - B, paired by seed (T05 item 77's list)
TERMS = [('lattice L - P', 'lattice', 'L', 'lattice', 'P'), ('lattice thinning C1 - P', 'lattice', 'C1', 'lattice', 'P'),
         ('density O - C1', 'oracle', 'O', 'lattice', 'C1'),
         ('AdaBN: L - P', 'adabn', 'L', 'adabn', 'P'), ('AdaBN: C1 - P', 'adabn', 'C1', 'adabn', 'P'),
         ('AdaBN: O - C1', 'adabn', 'O', 'adabn', 'C1'),
         ('pitch O - R5', 'oracle', 'O', 'pitch', 'R5'), ('reflection O - R11', 'oracle', 'O', 'reflection', 'R11'),
         ('reflection twin O - R11r', 'oracle', 'O', 'twin', 'R11r'), ('range O - R7', 'oracle', 'O', 'range', 'R7'),
         ('range twin O - R7r', 'oracle', 'O', 'range_twin', 'R7r'), ('background O - R9', 'oracle', 'O', 'background', 'R9'),
         ('W->N: P - density-matched C1', 'method', 'WN_P', 'method', 'WN_C1'),
         ('W->N: P - count-matched L_W', 'method', 'WN_P', 'method', 'WN_L'),
         ('P_s->N: P - density-matched C1', 'method', 'PN_P', 'method', 'PN_C1'),
         ('P_s->N: P - count-matched L', 'method', 'PN_P', 'method', 'PN_L'),
         ('N->K: teacher - control', 'method', 'NK_T', 'method', 'NK_ctrl'),
         ('N->K: student - teacher', 'method', 'NK_S', 'method', 'NK_T'),
         ('N->W: student - teacher', 'method', 'NW_S', 'method', 'NW_T'),
         ('P_s->P_f: accumulation - control', 'method', 'S3_acc', 'method', 'S3_ctrl')]


def key(entry):
    """A canonical row key: the method rows by their name, the rest by the row's first token (oracles -> 'O')."""
    row = entry.get('row') or ''
    for prefix, k in METHOD_KEYS:
        if row.startswith(prefix):
            return k
    tok = row.split()[0] if row.split() else row
    return 'O' if tok in ORACLE_NAMES else tok


def terms(rows):
    """{target: [(label, {seed: (bev, 3d)}, word_bev, floor)]} from read rows (status ok only)."""
    by = {}
    for r in rows:
        if r.get('status') == 'ok' and r.get('ped'):
            g = 'oracle' if r['key'] == 'O' and r['group'] in ('oracle', 'method') else r['group']
            by.setdefault((r['target'], g, r['key']), {})[r['seed']] = r['ped']
    out = {}
    for t in sorted({k[0] for k in by}):
        o = by.get((t, 'oracle', 'O'), {})
        floor = abs(o[666][0] - o[667][0]) if 666 in o and 667 in o else None
        for label, ga, ka, gb, kb in TERMS:
            a, b = by.get((t, ga, ka)), by.get((t, gb, kb))
            if not a or not b:
                continue
            per = {s: (a[s][0] - b[s][0], a[s][1] - b[s][1]) for s in sorted(set(a) & set(b))}
            if per:
                out.setdefault(t, []).append((label, per, word([v[0] for v in per.values()], floor), floor))
    return out


def capture_official_gt(kitti_eval, evaluate):
    """Run evaluate() with kitti_eval.get_official_eval_result replaced by a capture that raises, and return the GT annos
    it was given. KITTI calls the evaluator positionally; Lyft, nuScenes, PandaSet and Waymo call it by keyword
    (gt_annos=, dt_annos=, current_classes=), which the first version did not accept (job 37677)."""
    got = {}

    class _Got(Exception):
        pass

    def grab(*a, **k):
        got['gt'] = k['gt_annos'] if 'gt_annos' in k else a[0]
        raise _Got()
    orig = kitti_eval.get_official_eval_result
    kitti_eval.get_official_eval_result = grab
    try:
        evaluate()
    except _Got:
        pass
    finally:
        kitti_eval.get_official_eval_result = orig
    return got.get('gt')


def capture_gt(cfg_file, result_pkl):
    """The GT annos the target's own KITTI-metric evaluation passes to the official evaluator (captured, not scored)."""
    import pickle
    import _init_path  # noqa: F401
    from pcdet.config import cfg as base_cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    from pcdet.utils import common_utils
    from easydict import EasyDict
    cfg = cfg_from_yaml_file(str(TOOLS / cfg_file), EasyDict(base_cfg.copy()))
    dcfg = cfg.get('DATA_CONFIG_TAR', None) or cfg.DATA_CONFIG
    onto = cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None)
    ds, _, _ = build_dataloader(dataset_cfg=dcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=common_utils.create_logger(), training=False, model_ontology=onto)
    dets = pickle.load(open(host(result_pkl), 'rb'))
    names = [n.split(':')[-1] for n in cfg.CLASS_NAMES]
    return capture_official_gt(kitti_eval, lambda: ds.evaluation(dets, names, eval_metric='kitti', output_path=None))


def gt_counts(entries, rows, official):
    """Pedestrian (and Car) moderate GT counted as the AP counts them, per target."""
    out = {}
    for r in rows:
        if r.get('ped_gt') is not None:
            out.setdefault(r['target'], dict(pedestrian=r['ped_gt'], how='rule A, %s' % r.get('eval_job')))
    for t in sorted({e['target'] for e in entries} - set(out)):
        cand = [e for e in entries if e['target'] == t and key(e) == 'O' and e.get('result_pkl')] or \
               [e for e in entries if e['target'] == t and e.get('result_pkl')]
        e = cand[0]
        cfgs = [ln.split('cfg_file', 1)[1].strip() for ln in read_lines(e['log_files']) if ' cfg_file ' in ln]
        if not cfgs:
            out[t] = dict(how='no cfg_file in %s' % e['log_files'])
            continue
        try:
            gt = capture_gt(cfgs[0], e['result_pkl'])
            out[t] = dict(pedestrian=n_valid(official, gt, 1), car=n_valid(official, gt, 0), frames=len(gt),
                          how='captured from %s (%s)' % (cfgs[0], e.get('eval_job')))
        except Exception as exc:  # one target's capture must not cost the other targets' counts or the report
            out[t] = dict(how='capture failed (%s): %r' % (cfgs[0], exc))
    return out


def fmt(v):
    return '-' if v is None else '%6.2f / %6.2f' % tuple(v)


def report(rows, tm, gts):
    out = ['item 77: Pedestrian AP_R40 (IoU 0.5) BEV / 3D, moderate column; KITTI / Waymo / Lyft / nuScenes as scored, '
           'Pandar64 / PandarGT rule A. Car BEV (gate) beside.', '']
    for t in sorted({r['target'] for r in rows}):
        g = gts.get(t, {})
        out.append('== %s  (Pedestrian GT: %s; %s)' % (t, g.get('pedestrian'), g.get('how')))
        for r in [r for r in rows if r['target'] == t]:
            out.append('  %-10s %-44s s%-3s %-11s ped %s  @0.25 %s  car %s' % (
                r.get('group'), (r.get('row') or '')[:44], r.get('seed'), r['status'], fmt(r.get('ped')),
                fmt(r.get('ped25')), '-' if not r.get('car') else '%.2f' % r['car'][0]))
        for label, per, w, floor in tm.get(t, []):
            vals = ' / '.join('s%d %+.2f (%+.2f)' % (s, v[0], v[1]) for s, v in per.items())
            mean = sum(v[0] for v in per.values()) / len(per)
            out.append('  TERM %-34s %s; mean %+.2f BEV: %s (floor %s)' % (
                label, vals, mean, w, '-' if floor is None else '%.2f' % floor))
        out.append('')
    return '\n'.join(out)


RAW = 'item77_rows_raw.json'


def main(argv):
    if len(argv) == 4 and argv[1] in ('run', 'finish'):
        sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
        import _init_path  # noqa: F401  (before any pcdet import)
        entries = json.load(open(argv[2]))
        entries = entries['entries'] if isinstance(entries, dict) else entries
        outdir = Path(argv[3]); outdir.mkdir(parents=True, exist_ok=True)
        cache, rows = {}, []
        if argv[1] == 'finish':  # GT counts, terms and the report from the rows a previous `run` saved
            rows = json.load(open(outdir / RAW))
        for e in (entries if argv[1] == 'run' else []):
            r = dict(read_entry(e, cache), key=key(e), in_design_list=e.get('in_item77_design_list'), notes=e.get('notes'))
            rows.append(r)
            print('%-9s %-10s %-8s s%-4s %-12s car %s ped %s' % (r['target'], r.get('group'), r['key'], r.get('seed'),
                                                                 r['status'], r.get('car'), r.get('ped')), flush=True)
        if argv[1] == 'run':  # saved before the GT step, so a failure there does not cost the reading
            (outdir / RAW).write_text(json.dumps(rows, indent=1, default=str))
        sys.path.insert(0, str(TOOLS / 'analysis'))
        import kitti_eval_cpu
        official = cache.get('official') or kitti_eval_cpu.load_official_eval()
        gts = gt_counts(entries, rows, official)
        tm = terms(rows)
        (outdir / 'item77_rows.json').write_text(json.dumps(dict(rows=rows, gt=gts, terms={
            t: [dict(label=l, per_seed={str(s): v for s, v in p.items()}, word_bev=w, floor=f) for l, p, w, f in v]
            for t, v in tm.items()}), indent=1, default=str))
        text = report(rows, tm, gts)
        (outdir / 'item77_read.txt').write_text(text + '\n')
        print(text)
        bad = [r for r in rows if r['status'] != 'ok']
        print('\n%d rows, %d not read' % (len(rows), len(bad)))
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
