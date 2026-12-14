"""Item 82 (experiments_md 20261003_05 §5 item 82; the paper session's referee pass, relaying the user, 2026-12-01 late:
「すぐ実施」; design fixed 2026-12-01 23:36 JST before any bootstrap number): paired bootstrap intervals over validation
frames for Table S1's factor-swap terms. ANALYSIS (target labels score only). CPU only, from stored result.pkl.

    python3 analysis/item82_bootstrap.py rows OUTDIR MANIFEST.json [MANIFEST.json ...] [--item73] [--only TARGET]
    python3 analysis/item82_bootstrap.py cells OUTDIR
    python3 analysis/item82_bootstrap.py rows OUTDIR MANIFEST.json --seeds 666,667,668 [--only TARGET]
    python3 analysis/item82_bootstrap.py seeds OUTDIR TARGET KEY_A KEY_B 666,667,668   (one term, the k-seed mean)

`rows` scores every row a cell needs (rows already in OUTDIR/rows are kept) and writes, per row, the full-set Car BEV
AP_R40 at IoU 0.7 and its value on B = 1,000 frame resamples and B sequence resamples. `cells` reads the terms.

- Annos: the dataset's own `evaluation(..., eval_metric='kitti')` on the row's result.pkl, captured as they enter
  `get_official_eval_result` (as `kitti_frame_decomposition.capture_eval_annos`, for any dataset class), with the row's
  own config from its log's `cfg_file` line. Rule-A rows (Pandar64, PandarGT in the cone): `pandaset_eval_protocols.score`
  captured the same way. The official evaluator is `kitti_eval_cpu.load_official_eval()` (eval.py unmodified).
- Per frame (`FrameSteps`): the official first pass gives the TP scores `get_thresholds` reads; the official second
  pass (`compute_statistics_jit`, compute_fp) is called at every distinct score of the frame's participating detections
  (ignored_det != -1), so (tp, fp) is recorded as a step function of the threshold. AP over a multiset of frames
  (weights = how often each frame is drawn) is `get_thresholds` on the repeated TP scores plus the weighted steps.
  Ignored GT and detections (KITTI's Van, DontCare, small boxes at moderate) need no special case: the official function
  handles them at every step.
- Gates: AP over all frames equals the official `eval_class` on the same annos within 1e-6, and the recorded Car BEV
  within 0.01. A failing row is not read.
- Draws: per target (one evaluation set), numpy default_rng(20261202), frame draws `integers(0, n, (B, n))`; sequence
  draws `integers(0, n_seq, (B, n_seq))` over the sequences in first-appearance order (KITTI: none, frame only).
Tests: tests/test_item82_bootstrap.py.
"""
import copy
import json
import pickle
import re
import sys
import types
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
for _p in (str(TOOLS), str(TOOLS / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import _init_path  # noqa: F401,E402  (the live repo's pcdet, not the image's stale copy)

B = 1000
SEED = 20261202
GATE = 0.10           # amended 2026-12-02 (T05 item 82, the user's option A): read within 0.10 AP of the recorded value
FLAG = 0.01           # ... and flag a row whose CPU value is more than 0.01 off (the CPU IoU op, item 38; rounding)
CAR = 0
METRIC_BEV = 1
MIN_OVERLAP = 0.7
DIFFICULTY = 1        # the moderate column: KITTI's moderate; identical to the other columns elsewhere
N_SAMPLE_PTS = 41
_EVAL_MODULE = 'pcdet.datasets.kitti.kitti_object_eval_python.eval'
RULE_A = {'Pandar64': (0, False), 'PandarGT': (1, True)}
ALL6 = ['KITTI', 'Waymo', 'Pandar64', 'Lyft-64', 'Lyft-40', 'PandarGT']
# Lyft-64 joined both lists for T05 item 128 (2026-12-14): item 121's P_L64 / L_L64 rows. A cell is computed only where a
# manifest names both of its rows, so Lyft-64's AdaBN density and C1 - P cells stay out (no A:O / A:C1 entries).
LATT = ['KITTI', 'Waymo', 'Pandar64', 'Lyft-64', 'Lyft-40', 'PandarGT']
ADA = ['KITTI', 'Waymo', 'Pandar64', 'Lyft-64', 'Lyft-40']
# (order, label, targets, key A, key B): term = AP(A) - AP(B), paired by seed. Keys: item 77's (`item77_pedestrian.key`);
# the AdaBN block's rows are prefixed 'A:'.
CELLS = [
    ('middle', 'pitch O - R5', ALL6, 'O', 'R5'),
    ('middle', 'range O - R7', ALL6, 'O', 'R7'),
    ('middle', 'range twin O - R7r', ['Waymo', 'Pandar64', 'Lyft-64', 'PandarGT'], 'O', 'R7r'),   # PandarGT: item 88 (T05 item 96)
    ('middle', 'range selectivity R7r - R7', ['Waymo', 'Pandar64', 'Lyft-64', 'PandarGT'], 'R7r', 'R7'),
    ('middle', 'background O - R9', ALL6, 'O', 'R9'),
    ('middle', 'intensity Oi - IM', ['KITTI', 'Waymo', 'Pandar64', 'PandarGT'], 'Oi', 'IM'),
    ('lattice/density', 'density O - C1', ALL6, 'O', 'C1'),
    ('lattice/density', 'lattice thinning C1 - P', LATT, 'C1', 'P'),
    ('lattice/density', 'lattice L - P', LATT, 'L', 'P'),
    ('lattice/density', 'C1 - L', LATT, 'C1', 'L'),
    ('rest', 'lines R2 - R1', ['KITTI'], 'R2', 'R1'),
    ('rest', 'half density O - R2', ['KITTI'], 'O', 'R2'),
    ('rest', 'azimuth O - AZ', ['KITTI'], 'O', 'AZ'),
    ('rest', 'side O - SIDE', ['Waymo'], 'O', 'SIDE'),
    ('rest', 'weak returns O - R11', ['KITTI', 'Waymo', 'Pandar64'], 'O', 'R11'),
    ('rest', 'random twin O - R11r', ['KITTI', 'Waymo', 'Pandar64'], 'O', 'R11r'),
    ('rest', 'box scale O - R6', ALL6, 'O', 'R6'),
    ('rest', 'AdaBN lattice L - P', ADA, 'A:L', 'A:P'),
    ('rest', 'AdaBN lattice thinning C1 - P', ADA, 'A:C1', 'A:P'),
    ('rest', 'AdaBN density O - C1', ADA, 'A:O', 'A:C1'),
    ('rest', 'AdaBN lines R2 - R1', ['KITTI'], 'A:R2', 'A:R1'),
]
DROPPED = {('background O - R9', 'Lyft-64'), ('background O - R9', 'Lyft-40'),   # by Car's matched cut (Table S1)
           ('background O - R9', 'KITTI')}   # item 81a-K (2026-12-02): +6.59 / +5.56 at both seeds; marked, never read


def host(path):
    return str(path).replace('/storage/', '/home/koyama/data/')


# ---------------------------------------------------------------------------------------------------------------------
# AP over a weighted multiset of frames
# ---------------------------------------------------------------------------------------------------------------------
class FrameSteps:
    """Per-frame records of the official evaluation of one class at one difficulty; AP for any frame weights."""

    def __init__(self, gt_annos, dt_annos, official, cls=CAR, difficulty=DIFFICULTY, metric=METRIC_BEV,
                 min_overlap=MIN_OVERLAP):
        assert len(gt_annos) == len(dt_annos)
        self.official = official
        self.n = n = len(gt_annos)
        overlaps, _, _, _ = official.calculate_iou_partly(dt_annos, gt_annos, metric, max(n, 1))
        gt_datas, dt_datas, ignored_gts, ignored_dets, dontcares, _, total_valid = official._prepare_data(
            gt_annos, dt_annos, cls, difficulty)
        n_valid = np.zeros(n, np.int64)
        tp_scores, tp_frame = [], []
        ev_score, ev_frame, ev_dtp, ev_dfp = [], [], [], []
        for f in range(n):
            ov = overlaps[f]
            ig_gt, ig_dt = np.asarray(ignored_gts[f], np.int64), np.asarray(ignored_dets[f], np.int64)
            args = (ov, gt_datas[f], dt_datas[f], ig_gt, ig_dt, dontcares[f], metric)
            *_, thr = official.compute_statistics_jit(*args, min_overlap=min_overlap, thresh=0.0, compute_fp=False)
            thr = np.asarray(thr, np.float64)
            tp_scores.append(thr)
            tp_frame.append(np.full(len(thr), f, np.int64))
            n_valid[f] = int((ig_gt == 0).sum())
            o = official.compute_statistics_jit(*args, min_overlap=min_overlap, thresh=np.inf, compute_fp=True)
            assert (o[0], o[1], o[2]) == (0, 0, n_valid[f]), (f, 'no detection participates', o[:3])
            scores = dt_datas[f][:, -1] if len(dt_datas[f]) else np.zeros(0)
            prev = (0, 0)
            for t in np.unique(scores[ig_dt != -1])[::-1]:
                o = official.compute_statistics_jit(*args, min_overlap=min_overlap, thresh=t, compute_fp=True)
                ev_score.append(t)
                ev_frame.append(f)
                ev_dtp.append(o[0] - prev[0])
                ev_dfp.append(o[1] - prev[1])
                prev = (o[0], o[1])
        assert int(n_valid.sum()) == int(total_valid), (int(n_valid.sum()), total_valid)
        self.n_valid = n_valid
        self.tp_flat = np.concatenate(tp_scores) if tp_scores else np.zeros(0)
        self.tp_frame = np.concatenate(tp_frame) if tp_frame else np.zeros(0, np.int64)
        score = np.asarray(ev_score, np.float64)
        order = np.argsort(-score, kind='stable')
        self.ev_neg = -score[order]                       # ascending
        self.ev_frame = np.asarray(ev_frame, np.int64)[order]
        self.ev_dtp = np.asarray(ev_dtp, np.int64)[order]
        self.ev_dfp = np.asarray(ev_dfp, np.int64)[order]

    def ap(self, w=None):
        """AP_R40 (x100) over frames weighted by `w` (ints, one per frame; None = every frame once)."""
        w = np.ones(self.n, np.int64) if w is None else np.asarray(w, np.int64)
        n_gt = int((w * self.n_valid).sum())
        if n_gt <= 0:
            return 0.0
        tp_scores = np.repeat(self.tp_flat, w[self.tp_frame]).astype(np.float64)
        thresholds = np.asarray(self.official.get_thresholds(tp_scores, n_gt), np.float64)
        prec = np.zeros(N_SAMPLE_PTS)
        if len(thresholds):
            ew = w[self.ev_frame]
            ctp, cfp = np.cumsum(ew * self.ev_dtp), np.cumsum(ew * self.ev_dfp)
            for i, t in enumerate(thresholds):
                k = int(np.searchsorted(self.ev_neg, -t, side='right'))   # events with score >= t
                tp, fp = (int(ctp[k - 1]), int(cfp[k - 1])) if k else (0, 0)
                prec[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            for i in range(len(thresholds)):
                prec[i] = np.max(prec[i:])
        return float(np.sum(prec[1:]) / 40 * 100)


def gate_status(full, official, recorded):
    """(status, flag): 'ok' if the per-frame AP equals eval_class within 1e-6 and the recorded value within GATE; flag =
    full - recorded when that difference exceeds FLAG, else None."""
    if abs(full - official) > 1e-6:
        return 'FrameSteps %.6f != eval_class %.6f' % (full, official), None
    if recorded is None:
        return 'GATE FAILED: no recorded value', None
    d = full - float(recorded)
    if abs(d) > GATE + 1e-9:   # the recorded values have two decimals: 80.34 - 80.33 is 0.010000000000005 in floats
        return 'GATE FAILED: %.4f vs recorded %s' % (full, recorded), None
    return 'ok', (round(d, 4) if abs(d) > FLAG + 1e-9 else None)


def official_ap(gt_annos, dt_annos, official, cls=CAR, difficulty=DIFFICULTY, metric=METRIC_BEV):
    """The official eval_class + get_mAP_R40 (one frame per IoU part: the same pair IoUs as any batching)."""
    min_overlaps = np.full((1, 3, cls + 1), MIN_OVERLAP)
    ret = official.eval_class(gt_annos, dt_annos, [cls], [difficulty], metric, min_overlaps, num_parts=len(gt_annos))
    return float(official.get_mAP_R40(ret['precision'])[0, 0, 0])


# ---------------------------------------------------------------------------------------------------------------------
# Draws
# ---------------------------------------------------------------------------------------------------------------------
def frame_weights(n, b=B, seed=SEED):
    idx = np.random.default_rng(seed).integers(0, n, (b, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx])


def sequence_weights(seq, b=B, seed=SEED):
    """Weights per frame when whole sequences are drawn; `seq` is the per-frame sequence id (None -> no draws)."""
    if seq is None:
        return None
    names = list(dict.fromkeys(seq))
    pos = {s: i for i, s in enumerate(names)}
    sid = np.array([pos[s] for s in seq])
    idx = np.random.default_rng(seed).integers(0, len(names), (b, len(names)))
    return np.stack([np.bincount(r, minlength=len(names))[sid] for r in idx])


# ---------------------------------------------------------------------------------------------------------------------
# Capture of the evaluated annos
# ---------------------------------------------------------------------------------------------------------------------
def cfg_file_of(log_files):
    """The first `cfg_file` line of a job's logs (a training job runs one config)."""
    for p in log_files:
        try:
            with open(p, 'rb') as f:
                head = f.read(2_000_000).decode('utf-8', 'replace')
        except OSError:
            continue
        m = re.search(r'\bcfg_file\s+(\S+\.yaml)', head)
        if m:
            return m.group(1)
    return None


def cfg_for(entry):
    """The config the row was EVALUATED with. An eval-only output dir names it (output/<group>/<TAG>/<extra_tag>/eval/...;
    one eval job may score several configs, so its log's first cfg_file line is not enough); an in-run evaluation (a W&B
    run dir) used the training config, the log's cfg_file line."""
    if entry.get('eval_cfg'):
        return entry['eval_cfg']
    parts = Path(host(entry.get('result_pkl') or '')).parts
    if 'output' in parts and 'eval' in parts:
        o, e = parts.index('output'), parts.index('eval')
        cfg = Path('cfgs', *parts[o + 1:e - 2]) / (parts[e - 2] + '.yaml')
        assert (TOOLS / cfg).exists(), cfg
        return str(cfg)
    return cfg_file_of(entry.get('log_files', []))


class _swapped:
    def __init__(self, shim):
        import kitti_frame_decomposition as kfd
        self.inner = kfd._module_swapped(shim)

    def __enter__(self):
        return self.inner.__enter__()

    def __exit__(self, *exc):
        return self.inner.__exit__(*exc)


def _infos(ds):
    return getattr(ds, 'kitti_infos', None) or getattr(ds, 'infos', None)


def _frame_key(info):
    if 'token' in info:
        return str(info['token'])
    if 'frame_id' in info:
        return str(info['frame_id'])
    return str(info['point_cloud']['lidar_idx'])


def _det_key(d, info):
    if 'token' in info:
        return str((d.get('metadata') or {}).get('token'))
    return str(d['frame_id'])


def _sequences(ds, infos):
    name = type(ds).__name__
    if name == 'WaymoDataset':
        return [i['point_cloud']['lidar_sequence'] for i in infos]
    if name == 'LyftDataset':
        samples = json.load(open(Path(ds.root_path) / 'data' / 'sample.json'))
        scene = {s['token']: s['scene_token'] for s in samples}
        return [scene[i['token']] for i in infos]
    return None


def capture_dataset_row(entry, cache):
    """(gt_annos, dt_annos, frame_keys, sequences) from the dataset's own KITTI-metric evaluation of the row."""
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    import kitti_frame_decomposition as kfd

    cfg_file = cfg_for(entry)
    assert cfg_file, 'no config found for the row'
    cfg = EasyDict()
    cfg_from_yaml_file(str(TOOLS / cfg_file) if not Path(cfg_file).is_absolute() else cfg_file, cfg)
    eval_cfg = kfd.eval_data_config(cfg)
    assert cfg.MODEL.POST_PROCESSING.EVAL_METRIC == 'kitti'
    class_names = list(cfg.CLASS_NAMES)
    assert ':' not in class_names[0], 'multi-dataset class names'
    ontology = cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None)
    key = json.dumps([eval_cfg, class_names, ontology], sort_keys=True, default=str)
    if cache.get('ds_key') != key:
        cache.pop('ds', None)
        cache['ds'], _, _ = build_dataloader(dataset_cfg=eval_cfg, class_names=cfg.CLASS_NAMES, batch_size=1,
                                             dist=False, workers=0, logger=common_utils.create_logger(),
                                             training=False, model_ontology=ontology)
        cache['ds_key'] = key
    ds = cache['ds']
    infos = _infos(ds)
    det = pickle.load(open(host(entry['result_pkl']), 'rb'))
    assert len(det) == len(infos), (len(det), len(infos))
    for d, info in zip(det, infos):
        assert _det_key(d, info) == _frame_key(info), 'result.pkl is not in the evaluation dataset order'
    captured = {}

    def capture(gt_annos, dt_annos, current_classes, PR_detail_dict=None):
        captured.update(gt=gt_annos, dt=dt_annos, classes=list(current_classes))
        return '', {}

    shim = types.ModuleType(_EVAL_MODULE)
    shim.get_official_eval_result = capture
    with _swapped(shim):
        ds.evaluation(copy.deepcopy(det), class_names, eval_metric='kitti')
    assert 'Car' in captured['classes'], captured['classes']
    assert len(captured['gt']) == len(infos)
    return captured['gt'], captured['dt'], [_frame_key(i) for i in infos], _sequences(ds, infos), cfg_file


class _Grab:
    def __init__(self, official):
        self.official, self.g, self.d = official, None, None

    def __getattr__(self, name):
        return getattr(self.official, name)

    def get_official_eval_result(self, g, d, classes, *a, **k):
        self.g, self.d = g, d
        return '', {'%s_bev/moderate_R40' % classes[0]: float('nan'), '%s_3d/moderate_R40' % classes[0]: float('nan')}


def capture_rule_a_row(entry, cache, official):
    import pandaset_eval_protocols as pep
    device, cone = RULE_A[entry['target']]
    if device not in cache:
        cache[device] = pep.gt_with_counts(device)
        infos = pickle.load(open(TOOLS.parent / 'data/pandaset/pandaset_infos_val.pkl', 'rb'))
        ok = len(infos) == len(cache[device]) and all(
            str(i['frame_idx']) == str(f['frame_idx']) for i, f in zip(infos, cache[device]))
        cache[('seq', device)] = [i['sequence'] for i in infos] if ok else None
    gt = cache[device]
    det = pickle.load(open(host(entry['result_pkl']), 'rb'))
    grab = _Grab(official)
    pep.score(gt, det, cone, 'rule_A', grab, 'Car')
    keys = ['%s/%s' % (s, f['frame_idx']) for s, f in zip(cache[('seq', device)] or [''] * len(gt), gt)]
    return grab.g, grab.d, keys, cache[('seq', device)], 'rule A (%s)' % ('cone' if cone else '360')


# ---------------------------------------------------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------------------------------------------------
def row_key(entry):
    import item77_pedestrian as i77
    if entry.get('key'):
        k = entry['key']
    else:
        k = i77.key(entry)
    if k in ('O_P', 'O_L64', 'O_L40', 'O2'):
        k = 'O'
    if entry.get('group') == 'adabn':
        k = 'A:' + k
    return k


def load_entries(manifests, item73=False):
    """{(target, key, seed): entry}; the first source of a duplicate wins (item 73's own files first)."""
    E = []
    if item73:
        import item81_pedestrian as i81
        E += [dict(e, source='item73') for e in i81.entries_73() if not e['key'].endswith('_cut')]
    for m in manifests:
        E += [dict(e, source=Path(m).parent.name) for e in json.load(open(m))['entries']]
    out, dup = {}, []
    for e in E:
        k = (e['target'], row_key(e), int(e['seed']))
        if k in out:
            dup.append((k, e.get('source'), out[k].get('source')))
            continue
        out[k] = e
    return out, dup


def needed(entries, seeds=(666, 667)):
    keys = set()
    for _, _, targets, a, b in CELLS:
        for t in targets:
            for s in seeds:
                if (t, a, s) in entries and (t, b, s) in entries:
                    keys |= {(t, a, s), (t, b, s)}
    return sorted(keys)


def result_pkl_of(entry):
    """The row's result.pkl: named, or in its named result dir, or in the result dir of the log's evaluation block
    that item 77's reader picks (by epoch, else by the recorded Car value), as item 81 read those rows."""
    if entry.get('result_pkl'):
        p = Path(host(entry['result_pkl']))
    else:
        eid = entry.get('eval_id') or {}
        rd = eid.get('result_dir')
        if not rd:
            import item77_pedestrian as i77
            e, _ = i77.pick(i77.evaluations(i77.read_lines(entry.get('log_files', []))), eid.get('epoch'), None,
                            entry.get('recorded_car_bev'))
            assert e is not None and e['result_dir'], 'no evaluation block in the logs'
            rd = e['result_dir']
        p = Path(host(rd)) / 'result.pkl'
    assert p.exists(), p
    return str(p)


def _cfg_or_empty(entry):
    if entry['target'] in RULE_A:
        return ''
    try:
        return cfg_for(entry) or ''
    except AssertionError:
        return ''


def row_file(outdir, k):
    return Path(outdir) / 'rows' / ('%s__%s__%d.npz' % (k[0], k[1].replace(':', '_'), k[2]))


def cmd_rows(outdir, manifests, item73, only=None, seeds=(666, 667)):
    from kitti_eval_cpu import load_official_eval
    official = load_official_eval()
    entries, dup = load_entries(manifests, item73)
    (Path(outdir) / 'rows').mkdir(parents=True, exist_ok=True)
    print('entries %d, duplicates skipped %d' % (len(entries), len(dup)), flush=True)
    todo = [k for k in needed(entries, seeds) if (only is None or k[0] == only)]
    todo.sort(key=lambda k: (k[0], _cfg_or_empty(entries[k]), k[1], k[2]))   # rows of one config share a dataset
    frames_of = {}
    cache = {}
    status = {}
    for k in todo:
        f = row_file(outdir, k)
        if f.exists():
            st = json.loads(str(np.load(f)['meta']))['status']
            if not st.startswith('GATE FAILED'):   # rows cached under the old 0.01 gate are scored again
                status[k] = st
                continue
        e = entries[k]
        try:
            e = dict(e, result_pkl=result_pkl_of(e))
        except AssertionError as exc:
            e = dict(e, result_pkl=None, _err=str(exc))
        meta = dict(target=k[0], key=k[1], seed=k[2], row=e.get('row'), result_pkl=e.get('result_pkl'),
                    recorded=e.get('recorded_car_bev'), source=e.get('source'))
        try:
            assert e.get('result_pkl'), 'no result.pkl: %s' % e.get('_err')
            if k[0] in RULE_A:
                g, d, fkeys, seq, how = capture_rule_a_row(e, cache, official)
            else:
                g, d, fkeys, seq, how = capture_dataset_row(e, cache)
            fs = FrameSteps(g, d, official)
            full = fs.ap()
            off = official_ap(g, d, official)
            meta.update(how=how, full=full, official=off, n_frames=fs.n, n_gt=int(fs.n_valid.sum()))
            meta['status'], meta['flag'] = gate_status(full, off, meta['recorded'])
            if meta['status'] == 'ok':
                ref = frames_of.setdefault(k[0], fkeys)
                if ref != fkeys:
                    meta['status'] = 'frame list differs from the first row of %s' % k[0]
            if meta['status'] == 'ok':
                wf = frame_weights(fs.n)
                ws = sequence_weights(seq)
                ap_f = np.array([fs.ap(w) for w in wf])
                ap_s = np.array([fs.ap(w) for w in ws]) if ws is not None else np.zeros(0)
                meta['n_seq'] = len(set(seq)) if seq is not None else None
                np.savez(f, ap_f=ap_f, ap_s=ap_s, meta=json.dumps(meta))
            else:
                np.savez(f, ap_f=np.zeros(0), ap_s=np.zeros(0), meta=json.dumps(meta))
        except Exception as exc:  # noqa: BLE001  (a row that cannot be captured is listed, not fatal)
            meta['status'] = 'ERROR %s: %s' % (type(exc).__name__, exc)
            np.savez(f, ap_f=np.zeros(0), ap_s=np.zeros(0), meta=json.dumps(meta))
        status[k] = meta['status']
        print('%-9s %-6s s%d %s %s%s' % (k[0], k[1], k[2], ('%.2f' % meta['full']) if 'full' in meta else '-',
                                         meta['status'], ' (flag %+.4f)' % meta['flag'] if meta.get('flag') else ''),
              flush=True)
    missing = [(c[1], t, a, b) for c in CELLS for t in c[2] for a, b in [(c[3], c[4])]
               if not any((t, a, s) in entries and (t, b, s) in entries for s in (666, 667))]
    (Path(outdir) / ('rows_status%s.json' % ('_' + only if only else ''))).write_text(json.dumps(dict(
        status={'%s|%s|%d' % k: v for k, v in status.items()}, duplicates=[list(map(str, d)) for d in dup],
        cells_without_rows=missing), indent=1))
    return 0 if all(v == 'ok' for v in status.values()) else 1


# ---------------------------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------------------------
def interval(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def words(lo, hi):
    z = 'excludes 0' if (lo > 0 or hi < 0) else 'includes 0'
    if lo >= 2 or hi <= -2:
        t = 'beyond 2'
    elif -2 < lo and hi < 2:
        t = 'inside ±2'
    else:
        t = 'straddles 2'
    return z, t


def table_word(per):
    """Table S1's rule on the full-set terms: two seeds, |mean| >= 2 with one sign (sign only if the seeds differ by
    more than 3); one seed, |value| >= 3."""
    v = list(per.values())
    if len(v) >= 2:
        m = sum(v) / len(v)
        one = all(x > 0 for x in v) or all(x < 0 for x in v)
        if abs(m) >= 2 and one:
            return 'detected, sign only' if max(v) - min(v) > 3 else 'detected'
        return 'n.d.'
    if len(v) == 1:
        return 'detected' if abs(v[0]) >= 3 else 'n.d.'
    return 'not read'


def load_row(outdir, k):
    f = row_file(outdir, k)
    if not f.exists():
        return None
    z = np.load(f)
    meta = json.loads(str(z['meta']))
    return dict(meta=meta, ap_f=z['ap_f'], ap_s=z['ap_s']) if meta['status'] == 'ok' else dict(meta=meta)


def cell(outdir, t, a, b):
    per, rec, f_iv, s_iv, tf, ts, notes = {}, {}, {}, {}, {}, {}, []
    for s in (666, 667):
        A, Bm = load_row(outdir, (t, a, s)), load_row(outdir, (t, b, s))
        if A is None or Bm is None:
            continue
        if 'ap_f' not in A or 'ap_f' not in Bm:
            notes.append('s%d not read (%s)' % (s, '; '.join(r['meta']['status'] for r in (A, Bm)
                                                              if r['meta']['status'] != 'ok')))
            continue
        per[s] = A['meta']['full'] - Bm['meta']['full']
        rec[s] = float(A['meta']['recorded']) - float(Bm['meta']['recorded'])
        for r in (A, Bm):
            if r['meta'].get('flag'):
                notes.append('flag: %s s%d CPU %.2f vs recorded %s (%+.4f)' % (
                    r['meta']['key'], s, r['meta']['full'], r['meta']['recorded'], r['meta']['flag']))
        tf[s] = A['ap_f'] - Bm['ap_f']
        f_iv[s] = interval(tf[s])
        if len(A['ap_s']) and len(Bm['ap_s']):
            ts[s] = A['ap_s'] - Bm['ap_s']
            s_iv[s] = interval(ts[s])
    out = dict(per=per, recorded=rec, frame=f_iv, seq=s_iv, notes=notes)
    if len(tf) == 2:
        out['mean'] = sum(per.values()) / 2
        out['mean_frame'] = interval((tf[666] + tf[667]) / 2)
        if len(ts) == 2:
            out['mean_seq'] = interval((ts[666] + ts[667]) / 2)
    return out


def seeds_mean(outdir, t, a, b, seeds):
    """One term over any set of seeds (T05 item 82, extended 2026-12-02 for KITTI's intensity at three seeds): per seed
    the full-set term and its frame (and sequence) interval, and the interval of the k-seed mean, each draw paired across
    rows and seeds (the draws depend only on the evaluation set, so every row of a target shares them)."""
    out = dict(per={}, frame={}, seq={}, notes=[])
    tf, ts = {}, {}
    for s in seeds:
        A, Bm = load_row(outdir, (t, a, s)), load_row(outdir, (t, b, s))
        if A is None or Bm is None or 'ap_f' not in A or 'ap_f' not in Bm:
            out['notes'].append('s%d not read' % s)
            continue
        out['per'][s] = A['meta']['full'] - Bm['meta']['full']
        for r in (A, Bm):
            if r['meta'].get('flag'):
                out['notes'].append('flag: %s s%d CPU %.2f vs recorded %s (%+.4f)' % (
                    r['meta']['key'], s, r['meta']['full'], r['meta']['recorded'], r['meta']['flag']))
        tf[s] = A['ap_f'] - Bm['ap_f']
        out['frame'][s] = interval(tf[s])
        if len(A['ap_s']) and len(Bm['ap_s']):
            ts[s] = A['ap_s'] - Bm['ap_s']
            out['seq'][s] = interval(ts[s])
    if len(tf) == len(seeds):
        out['mean'] = sum(out['per'].values()) / len(seeds)
        out['mean_frame'] = interval(sum(tf.values()) / len(seeds))
        if len(ts) == len(seeds):
            out['mean_seq'] = interval(sum(ts.values()) / len(seeds))
    return out


def fmt_iv(iv):
    return '[%+.2f, %+.2f]' % iv


def cmd_cells(outdir):
    lines, res = [], []
    lines.append('item 82: paired bootstrap of Table S1 terms, Car BEV AP_R40 @0.7 in each cell\'s protocol; '
                 'B = %d, seed %d; 95%% percentile intervals; frame | sequence' % (B, SEED))
    for order, label, targets, a, b in CELLS:
        for t in targets:
            c = cell(outdir, t, a, b)
            if not c['per'] and not c['notes']:
                continue
            tw = table_word(c['per']) + (' (dropped by the matched cut)' if (label, t) in DROPPED else '')
            parts = []
            for s, v in c['per'].items():
                fz, ft = words(*c['frame'][s])
                p = 's%d %+.2f frame %s %s, %s' % (s, v, fmt_iv(c['frame'][s]), fz, ft)
                if s in c['seq']:
                    sz, st = words(*c['seq'][s])
                    p += ' | seq %s %s, %s' % (fmt_iv(c['seq'][s]), sz, st)
                parts.append(p)
            if 'mean' in c:
                fz, ft = words(*c['mean_frame'])
                p = 'mean %+.2f frame %s %s, %s' % (c['mean'], fmt_iv(c['mean_frame']), fz, ft)
                if 'mean_seq' in c:
                    sz, st = words(*c['mean_seq'])
                    p += ' | seq %s %s, %s' % (fmt_iv(c['mean_seq']), sz, st)
                parts.append(p)
            flagged = any(n.startswith('flag:') for n in c['notes'])
            lines.append('[%s] %s | %s | table rule: %s%s' % (order, label, t, tw, (
                ' | Table S1 term (recorded) %s' % ' / '.join('s%d %+.2f' % (s, v) for s, v in c['recorded'].items()))
                if flagged else ''))
            lines += ['    ' + p for p in parts + c['notes']]
            res.append(dict(order=order, label=label, target=t, table=tw, **{
                k: ({str(s): v for s, v in c[k].items()} if isinstance(c[k], dict) else c[k]) for k in c}))
    st = {'status': {}, 'cells_without_rows': []}
    for f in sorted(Path(outdir).glob('rows_status*.json')):   # one per `rows --only TARGET` job
        x = json.loads(f.read_text())
        st['status'].update(x.get('status', {}))
        st['cells_without_rows'] += [c for c in x.get('cells_without_rows', []) if c not in st['cells_without_rows']]
    if st.get('cells_without_rows'):
        lines += ['', 'cells with no stored predictions in the manifests (a GPU evaluation would be needed):']
        lines += ['    %s | %s (%s - %s)' % tuple(x) for x in st['cells_without_rows']]
    # A row's own file holds its current status. The status files only name the rows: a `rows` rerun writes
    # rows_status.json, which sorts BEFORE the first pass's rows_status_<TARGET>.json ('.' < '_'), so merging the files
    # let stale first-pass statuses overwrite the rerun's (24 rows read as gate failures after the option-A rerun 37977).
    for key in list(st['status']):
        t, r, s = key.split('|')
        f = row_file(outdir, (t, r, int(s)))
        if f.exists():
            st['status'][key] = json.loads(str(np.load(f)['meta']))['status']
    bad = {k: v for k, v in st.get('status', {}).items() if v != 'ok'}
    if bad:
        lines += ['', 'rows not read:'] + ['    %s: %s' % kv for kv in sorted(bad.items())]
    text = '\n'.join(lines)
    (Path(outdir) / 'item82_read.txt').write_text(text + '\n')
    (Path(outdir) / 'item82_cells.json').write_text(json.dumps(res, indent=1))
    print(text)
    return 0


def main(argv):
    if len(argv) >= 3 and argv[1] == 'rows':
        args = argv[3:]
        item73 = '--item73' in args
        only = args[args.index('--only') + 1] if '--only' in args else None
        mans = [x for x in args if x.endswith('.json')]
        seeds = tuple(int(x) for x in args[args.index('--seeds') + 1].split(',')) if '--seeds' in args else (666, 667)
        return cmd_rows(argv[2], mans, item73, only, seeds)
    if len(argv) == 7 and argv[1] == 'seeds':
        seeds = tuple(int(x) for x in argv[6].split(','))
        r = seeds_mean(argv[2], argv[3], argv[4], argv[5], seeds)
        print('%s %s - %s, seeds %s; B = %d, seed %d; 95%% percentile intervals' % (argv[3], argv[4], argv[5], argv[6], B,
                                                                                  SEED))
        for s in seeds:
            if s in r['per']:
                print('  s%d %+.2f  frame %s%s' % (s, r['per'][s], fmt_iv(r['frame'][s]),
                                                  ('  sequence %s' % fmt_iv(r['seq'][s])) if s in r['seq'] else ''))
        if 'mean' in r:
            print('  mean of %d seeds %+.2f  frame %s%s' % (len(seeds), r['mean'], fmt_iv(r['mean_frame']),
                                                           ('  sequence %s' % fmt_iv(r['mean_seq'])) if 'mean_seq' in r else ''))
        for n in r['notes']:
            print('  ' + n)
        return 0 if 'mean' in r else 1
    if len(argv) == 3 and argv[1] == 'cells':
        return cmd_cells(argv[2])
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
