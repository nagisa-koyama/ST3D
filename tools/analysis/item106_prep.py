"""Item 106 (experiments_md 20261003_05 §5 item 106, Fig. 4's N->W residual path rebuilt on the A4 run; design fixed
2026-12-07 00:33 JST, before any number): the frozen label files and the pre-launch checks of the analysis rows MB, MB-FP
and X (PL-GT) on the A4 run M of one seed (seed 666: M = 29511, W&B emkcgj5y). ANALYSIS: Waymo TRAIN labels shape the
training targets of all three rows; nothing here selects or feeds a method value.

The rows reuse item 23's code UNCHANGED: analysis/plmatch_labels.py build / check (ST3D 50702a5, the code that built and
checked 30992 / 30994's files) and analysis/plgt_target_gt.py build / check (c1b292e, 30904's). This tool points them at
M's config, M's stored labels and this item's files, and adds what the design asks beyond item 23's checks:

    python analysis/item106_prep.py build_gt SEED [--force]   X's GT file, built from the seed's X config (plgt_target_gt.build),
                                                              so it is in M's loader frame (target SHIFT_COOR z -0.044)
    python analysis/item106_prep.py build SEED [--force]      MB / MB-FP / CONTROL from M's ps_label_e0.pkl and the GT file
                                                              (plmatch_labels.build), then the files' meta names item 106
    python analysis/item106_prep.py check SEED                plmatch_labels.check on this item's configs and files: sentinels,
                                                              independent recount, PATH CONTROL (M's own labels through the
                                                              PL-MATCH path against M's path, augmentation off and on),
                                                              loader equality, target dumps
    python analysis/item106_prep.py xcheck SEED               plgt_target_gt.check on X; the GT file against 30904's (same boxes,
                                                              z moved by exactly SHIFT_COOR z); X's served boxes and assigned
                                                              targets against the plain GT path of the same frames
    python analysis/item106_prep.py cfgdiff SEED              each new config, flattened as train.py logs it, against M's LOGGED
                                                              config (and M's own config at HEAD against it)
    python analysis/item106_prep.py drift_dump ROOT SEED N OUT_PREFIX
                                                              M's own target path (M's labels installed), N frames, augmentation
                                                              off and on, with the pcdet of ROOT (a code tree, e.g. M's commit
                                                              extracted, or HEAD); compare with analysis/loader_identity.py compare
    python analysis/item106_prep.py epoch0 SEED               the ps_box/pos and ps_box/ign per frame each row should log in epoch 0

Run from ST3D/tools inside the container. Outputs under /home/koyama/data/item106/ (s<SEED>/ per seed; the GT file is shared
by both seeds: it depends only on the frames and the target block). Tests: tests/test_item106_prep.py.
"""
import argparse
import copy
import json
import os
import pickle
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
for _p in (TOOLS.parent, TOOLS, TOOLS / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import _init_path  # noqa: F401,E402  (the checkout's pcdet, not the image's copy; pcdet is imported inside functions only,
#                                       so drift_dump can still put another code tree's pcdet first)

NAMES = ['Car', 'Pedestrian', 'Cyclist']
OUT = Path('/home/koyama/data/item106')
GT_FILE = str(OUT / 'plgt_a4_waymo_train_si10_shiftz-0.044.pkl')
PLGT_30904 = '/home/koyama/data/plgt_20261027/waymo_train_si10_gt_as_pseudo_labels.pkl'     # 27704's frame, z 0
CFG_DIR = 'cfgs/da-ieee-access-analysis/item106'
ROWS = ('mb', 'mbfp', 'plgt')
GT_KEY = 'ANALYSIS_TARGET_GT_AS_PSEUDO_LABELS'
PM_KEY = 'ANALYSIS_TARGET_PL_MATCH_PSEUDO_LABELS'
# Keys that differ by construction between any two configs (train.py derives TAG / EXP_GROUP_PATH from the config path; the
# top-level _BASE_CONFIG_ names the parent file). Reported, never counted as a change of the row.
BOOKKEEPING = ('cfg.TAG', 'cfg.EXP_GROUP_PATH', 'cfg._BASE_CONFIG_')
# M per seed. Seed 667 is added once the A4 seed-667 student (teacher 38469, item 101 stage 3) has stored its labels: its job,
# W&B run, commit, config (the seed-667 copy of the stage-3 config, with its own cuts), ps_label_e0.pkl, log and teacher.
SEEDS = {
    666: {'m_job': 29511, 'm_wandb': 'emkcgj5y', 'm_commit': 'fbb2803',
          'm_cfg': 'cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml',
          'm_ps': '/home/koyama/data/wandb/run-20261018_143343-emkcgj5y/files/ps_label/ps_label_e0.pkl',
          'm_log': 'logs/error_29511_a4s3.txt',
          'teacher': '/storage/wandb/run-20261017_221151-dladrdz3/files/ckpt/checkpoint_epoch_20.pth'},
}
WHAT = ('ANALYSIS item 106 (experiments_md 20261003_05 §5 item 106, design fixed 2026-12-07 00:33 JST): M = %d (seed %d)\'s '
        'stored epoch-0 pseudo-labels matched against Waymo TRAIN GT (the item-106 PL-GT file, M\'s loader frame) with item '
        '23\'s PL-MATCH rule. Target labels shape training targets; never a method.')


def spec(seed):
    """Everything the subcommands need for one seed; refuses a seed whose M is not recorded."""
    if seed not in SEEDS:
        raise SystemExit('seed %s: M is not recorded in item106_prep.SEEDS yet (fill it from the A4 seed-%s student, then add '
                         'its three configs under %s)' % (seed, seed, CFG_DIR))
    s = dict(SEEDS[seed])
    s['seed'] = seed
    s['dir'] = OUT / ('s%d' % seed)
    s['cfg'] = {row: '%s/centerpoint-item106-%s-s%d.yaml' % (CFG_DIR, row, seed) for row in ROWS}
    s['file'] = {k: 'plmatch_%s_%de0_waymo_train_si10.pkl' % (k, s['m_job']) for k in ('mb', 'mbfp', 'control')}
    return s


def load_cfg(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cfg = EasyDict()
    cfg_from_yaml_file(path, cfg)
    return cfg


def dump_json(obj, path):
    tmp = str(path) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    os.replace(tmp, path)


def point_plmatch(pm, s):
    """Point plmatch_labels' module constants (27704's config, row configs and file names) at this item's seed. Its build and
    check read them at call time; nothing else in that module changes."""
    pm.CFG_BASE = s['m_cfg']
    pm.CFG_ROW = {'mb': s['cfg']['mb'], 'mbfp': s['cfg']['mbfp']}
    pm.FILE = dict(s['file'])
    return pm


def amend_meta(path, update):
    """Add item-106 facts to a frozen file's meta (the labels are not touched); atomic."""
    with open(path, 'rb') as f:
        blob = pickle.load(f)
    assert isinstance(blob, dict) and 'meta' in blob and 'labels' in blob, path
    blob['meta'].update(update)
    tmp = str(path) + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def compare_gt_files(new, old, dz):
    """Two PL-GT label dicts of the same frames, built through the same filters with target SHIFT_COOR z differing by dz:
    every box, label, score and count must agree, x / y / sizes / heading exactly and z moved by exactly dz."""
    st = {'frames_new': len(new), 'frames_old': len(old), 'frames_equal': 0, 'boxes': 0, 'max_abs_dz_error': 0.0,
          'bad_frames': []}
    st['same_frame_set'] = set(new) == set(old)
    for fid in sorted(set(new) & set(old)):
        a, b = new[fid], old[fid]
        ga, gb = np.asarray(a['gt_boxes']), np.asarray(b['gt_boxes'])
        ok = ga.shape == gb.shape
        if ok:
            cols = [0, 1, 3, 4, 5, 6, 7, 8]
            err = np.abs(ga[:, 2] - gb[:, 2] - dz) if len(ga) else np.zeros(0)
            ok = (np.array_equal(ga[:, cols], gb[:, cols]) and bool(np.all(err < 1e-9))
                  and np.array_equal(np.asarray(a['num_points_in_gt']), np.asarray(b['num_points_in_gt']))
                  and [str(t) for t in a['teacher_classes']] == [str(t) for t in b['teacher_classes']])
            if len(err):
                st['max_abs_dz_error'] = max(st['max_abs_dz_error'], float(err.max()))
            st['boxes'] += len(ga)
        st['frames_equal'] += int(ok)
        if not ok and len(st['bad_frames']) < 5:
            st['bad_frames'].append(fid)
    st['equal'] = st['same_frame_set'] and st['frames_equal'] == len(new) == len(old)
    return st


# ------------------------------------------------------------------------------------------------- config diff (logged)
_LINE = re.compile(r'(?:INFO\]\s+)?(cfg(?:\.[A-Za-z0-9_]+)+): (.*)$')
_EDICT = re.compile(r'^(cfg(?:\.[A-Za-z0-9_]+)+) = edict\(\)$')


def parse_config_lines(lines):
    """pcdet.config.log_config_to_file output (from a train log or captured) -> {key: value text}; a nested block is
    '<edict>'. The first occurrence of a key wins; a repeated key with another value raises (two configs in one log)."""
    out = {}
    for raw in lines:
        for line in str(raw).replace('\r', '\n').split('\n'):
            line = line.rstrip()
            m = _EDICT.match(line.strip())
            key, val = (m.group(1), '<edict>') if m else (None, None)
            if key is None:
                m = _LINE.search(line)
                if not m or ('config.py' not in line and not line.startswith('cfg.')):
                    continue
                key, val = m.group(1), m.group(2)
            if key in out and out[key] != val:
                raise ValueError('%s logged twice with different values: %r / %r' % (key, out[key], val))
            out.setdefault(key, val)
    return out


def logged_config(log_path):
    with open(log_path, errors='replace') as f:
        return parse_config_lines(f.read().split('\n'))


def config_as_train_logs_it(cfg_path):
    """The resolved config of cfg_path, flattened exactly as train.py logs it (pcdet.config.cfg's ROOT_DIR / LOCAL_RANK,
    the yaml, then train.py's TAG and EXP_GROUP_PATH; log_config_to_file)."""
    from easydict import EasyDict
    from pcdet.config import cfg as global_cfg, cfg_from_yaml_file, log_config_to_file
    cfg = EasyDict()
    cfg.ROOT_DIR = global_cfg.ROOT_DIR
    cfg.LOCAL_RANK = 0
    cfg_from_yaml_file(cfg_path, cfg)
    cfg.TAG = Path(cfg_path).stem
    cfg.EXP_GROUP_PATH = '/'.join(cfg_path.split('/')[1:-1])

    class _Capture:
        def __init__(self):
            self.msgs = []

        def info(self, msg, *a):
            self.msgs.append(msg % a if a else msg)
    cap = _Capture()
    log_config_to_file(cfg, logger=cap)
    return parse_config_lines(cap.msgs)


def config_diff(logged, current):
    """{key: [logged, current]} for every key whose text differs (None = absent on that side)."""
    return {k: [logged.get(k), current.get(k)] for k in sorted(set(logged) | set(current)) if logged.get(k) != current.get(k)}


def split_diff(diff, intended):
    """(bookkeeping, intended, unexpected) parts of a config diff."""
    book = {k: v for k, v in diff.items() if k in BOOKKEEPING}
    want = {k: v for k, v in diff.items() if k in intended}
    rest = {k: v for k, v in diff.items() if k not in BOOKKEEPING and k not in intended}
    return book, want, rest


def cmd_cfgdiff(args):
    s = spec(args.seed)
    logged = logged_config(s['m_log'])
    assert logged.get('cfg.DATA_CONFIG_TAR.SHIFT_COOR'), 'no config block parsed from %s' % s['m_log']
    res = {'m_log': s['m_log'], 'logged_keys': len(logged), 'st3d_head': head_sha(), 'rows': {}}
    targets = [('M at HEAD (%s)' % s['m_cfg'], s['m_cfg'], ())]
    targets += [(row, s['cfg'][row], ('cfg.DATA_CONFIG_TAR.%s' % (GT_KEY if row == 'plgt' else PM_KEY),)) for row in ROWS]
    ok_all = True
    for name, path, intended in targets:
        cur = config_as_train_logs_it(path)
        book, want, rest = split_diff(config_diff(logged, cur), intended)
        ok = not rest and len(want) == len(intended) and all(v[0] is None for v in want.values())
        ok_all &= ok
        res['rows'][name] = {'config': path, 'keys': len(cur), 'bookkeeping': book, 'intended': want, 'unexpected': rest,
                             'PASS': ok}
    res['PASS'] = ok_all
    os.makedirs(s['dir'], exist_ok=True)
    dump_json(res, s['dir'] / 'cfgdiff.json')
    print(json.dumps(res, indent=1))
    return 0 if ok_all else 1


# ------------------------------------------------------------------------------------------------------------- builds
def head_sha():
    import subprocess
    try:
        return subprocess.check_output(['git', '-C', str(TOOLS.parent), 'rev-parse', '--short', 'HEAD'], text=True).strip()
    except Exception:  # noqa: BLE001
        return 'unknown'


def cmd_build_gt(args):
    s = spec(args.seed)
    import plgt_target_gt as pg
    cfg = load_cfg(s['cfg']['plgt'])
    assert cfg.DATA_CONFIG_TAR[GT_KEY] == GT_FILE, (cfg.DATA_CONFIG_TAR[GT_KEY], GT_FILE)
    m = load_cfg(s['m_cfg'])
    assert list(cfg.DATA_CONFIG_TAR.SHIFT_COOR) == list(m.DATA_CONFIG_TAR.SHIFT_COOR), 'X and M disagree on SHIFT_COOR'
    os.makedirs(OUT, exist_ok=True)
    pg.build(argparse.Namespace(cfg=s['cfg']['plgt'], force=args.force))
    return 0


def cmd_build(args):
    s = spec(args.seed)
    import plmatch_labels as pm
    point_plmatch(pm, s)
    with open(GT_FILE, 'rb') as f:
        gt_meta = pickle.load(f)['meta']
    m = load_cfg(s['m_cfg'])
    assert list(gt_meta['shift_coor']) == list(m.DATA_CONFIG_TAR.SHIFT_COOR), \
        'the GT file is in another frame than M: %s vs %s' % (gt_meta['shift_coor'], list(m.DATA_CONFIG_TAR.SHIFT_COOR))
    os.makedirs(s['dir'], exist_ok=True)
    pm.build(argparse.Namespace(ps=s['m_ps'], gt=GT_FILE, out_dir=str(s['dir']), force=args.force))
    update = {'what': WHAT % (s['m_job'], s['seed']), 'item': 106, 'seed': s['seed'], 'm_job': s['m_job'],
              'm_wandb': s['m_wandb'], 'built_with': 'analysis/plmatch_labels.build (unchanged since 50702a5) through '
              'analysis/item106_prep.py build; meta amended by the same command before any run read the file',
              'gt_meta': {k: gt_meta[k] for k in ('config', 'shift_coor', 'n_frames', 'counts', 'st3d_head', 'written')}}
    for k in s['file']:
        amend_meta(s['dir'] / s['file'][k], dict(update, row={'mb': 'MB', 'mbfp': 'MB-FP', 'control': 'CONTROL'}[k]))
    stats_path = s['dir'] / 'build_stats.json'
    with open(stats_path) as f:
        stats = json.load(f)
    stats.update(update)
    dump_json(stats, stats_path)
    return 0


# ------------------------------------------------------------------------------------------------------------- checks
def cmd_check(args):
    s = spec(args.seed)
    import plmatch_labels as pm
    point_plmatch(pm, s)
    out = s['dir'] / 'checks.json'
    pm.check(argparse.Namespace(ps=s['m_ps'], gt=GT_FILE, out_dir=str(s['dir']), out_json=str(out),
                                empty_frames=args.empty_frames, control_frames=args.control_frames,
                                equal_frames=args.equal_frames, dump_frames=args.dump_frames))
    with open(out) as f:
        res = json.load(f)
    res['note'] = ('plmatch_labels.check run on item 106 seed %d: every "27704" in a key name means M = %d; the path control '
                   'compares M\'s config with its ps_label_e0.pkl installed (no key) against the MB config pointed at the '
                   'CONTROL file' % (s['seed'], s['m_job']))
    res['configs'] = {'M': s['m_cfg'], 'mb': s['cfg']['mb'], 'mbfp': s['cfg']['mbfp']}
    dump_json(res, out)
    return 0


def _target_dataset(cfg):
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    ds, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                workers=0, logger=common_utils.create_logger(), training=True,
                                model_ontology=cfg.get('ONTOLOGY'))
    return ds


def seeded_item(ds, i, seed):
    """ds[i] with np.random / random / torch seeded first: two loaders that differ only in where the labels come from then
    draw the same point shuffle (data processor shuffle_points), so their points and voxels can be compared exactly."""
    import torch
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    return ds[i]


def x_against_plain_gt(cfg_x, labels, n, make_head, targets):
    """X's target path (the PL-GT file installed) against the PLAIN GT path of the same config (USE_PSEUDO_LABEL off, no
    key: the loader reads the frame's GT as an oracle reads it), augmentation off, on n strided frames: served boxes
    (centre, size, heading, class), points and voxels, and every assigned target, exactly."""
    import torch
    cfg_p = copy.deepcopy(cfg_x)
    cfg_p.DATA_CONFIG_TAR.USE_PSEUDO_LABEL = False
    cfg_p.DATA_CONFIG_TAR.pop(GT_KEY)
    ds_x, ds_p = _target_dataset(cfg_x), _target_dataset(cfg_p)
    ds_x.set_pseudo_labels(labels)
    for d in (ds_x, ds_p):
        d.data_augmentor.data_augmentor_queue = []
    head, side, _, _ = make_head(cfg_x)
    step = max(1, len(ds_x) // n)
    st = {'frames': 0, 'boxes_equal': 0, 'points_equal': 0, 'targets_equal': 0, 'served_boxes': [0, 0, 0],
          'peaks': [0, 0, 0], 'ignored_pixels': 0, 'failures': []}
    for i in list(range(step // 2, len(ds_x), step))[:n]:
        a, b = seeded_item(ds_x, i, 106000 + i), seeded_item(ds_p, i, 106000 + i)   # one shuffle draw for both
        ga, gb = a['gt_boxes'][:, :8], b['gt_boxes'][:, :8]
        beq = ga.shape == gb.shape and np.array_equal(ga, gb)
        peq = all(np.array_equal(a[k], b[k]) for k in ('points', 'voxels', 'voxel_coords', 'voxel_num_points'))
        ta, tb = targets(head, side, a['gt_boxes']), targets(head, side, b['gt_boxes'])
        teq = all((x is None) == (y is None) and (x is None or torch.equal(x, y))
                  for k in ('heatmaps', 'target_boxes', 'inds', 'masks', 'heatmap_masks') for x, y in zip(ta[k], tb[k]))
        st['frames'] += 1
        st['boxes_equal'] += int(beq)
        st['points_equal'] += int(peq)
        st['targets_equal'] += int(teq)
        lab = ga[:, 7].astype(int)
        for c in range(3):
            st['served_boxes'][c] += int((lab == c + 1).sum())
            st['peaks'][c] += int(ta['heatmaps'][0][0][c].eq(1).sum())
        if ta['heatmap_masks'][0] is not None:
            st['ignored_pixels'] += int((ta['heatmap_masks'][0][0] == 0).sum())
        if not (beq and peq and teq) and len(st['failures']) < 5:
            st['failures'].append({'frame': ds_x.infos[i]['frame_id'], 'boxes': bool(beq), 'points': bool(peq),
                                   'targets': bool(teq), 'n_x': int(len(ga)), 'n_plain': int(len(gb))})
    st['served_boxes'] = dict(zip(NAMES, st['served_boxes']))
    st['peaks'] = dict(zip(NAMES, st['peaks']))
    st['PASS'] = st['frames'] > 0 and st['boxes_equal'] == st['points_equal'] == st['targets_equal'] == st['frames'] \
        and st['ignored_pixels'] == 0
    return st


def cmd_xcheck(args):
    s = spec(args.seed)
    import plgt_target_gt as pg
    import plmatch_labels as pm
    from pcdet.utils import self_training_utils as stu
    res = {'st3d_head': head_sha(), 'config': s['cfg']['plgt'], 'file': GT_FILE}
    cfg = load_cfg(s['cfg']['plgt'])
    # (a) item 23's PL-GT checks on this config, against M's stored labels
    pg_json = s['dir'] / 'xcheck_plgt.json'
    os.makedirs(s['dir'], exist_ok=True)
    pg.check(argparse.Namespace(cfg=s['cfg']['plgt'], teacher_ps=s['m_ps'], out_json=str(pg_json),
                                empty_frames=args.empty_frames, equal_frames=args.equal_frames, dump_frames=args.dump_frames))
    with open(pg_json) as f:
        res['a_plgt_check'] = json.load(f)
    # (b) the file against 30904's: the same GT through the same filters, z moved by exactly the target SHIFT_COOR z
    labels, meta, counts = stu.load_analysis_target_gt_pseudo_labels(GT_FILE, NAMES, cfg.DATA_CONFIG_TAR.get('MIN_POINTS_OF_GT', 1))
    old, old_meta, old_counts = stu.load_analysis_target_gt_pseudo_labels(PLGT_30904, NAMES, 1)
    dz = float(cfg.DATA_CONFIG_TAR.SHIFT_COOR[2]) - float((old_meta.get('shift_coor') or [0, 0, 0])[2])
    res['b_against_30904_file'] = dict(compare_gt_files(labels, old, dz), dz=dz, counts=counts.tolist(),
                                       counts_30904=old_counts.tolist(), meta_shift_coor=meta['shift_coor'],
                                       meta_shift_coor_30904=old_meta.get('shift_coor'))
    del old
    # (c) X's served boxes and targets against the plain GT path, augmentation off
    res['c_x_against_plain_gt_path'] = x_against_plain_gt(cfg, labels, args.plain_frames, pm.make_head, pm.targets)
    a = res['a_plgt_check']
    res['PASS'] = {
        'a_sentinels': a['1_sentinels']['negative_labels'] == 0 and a['1_sentinels']['minus99'] == 0
        and a['1_sentinels']['zero_labels'] == 0 and a['1_sentinels']['scores_unique'] == [1.0],
        'a_counts_equal_independent': bool(a['1_counts']['stored_equals_independent'])
        and a['1_counts']['frames_per_class_counts_equal'] == a['1_sentinels']['n_frames'],
        'a_frames': bool(a['1_counts']['stored_frames_eq_served']) and bool(a['1_counts']['stored_frames_eq_27704']),
        'a_loader_equality': a['4_loader_equality_no_aug']['frames_equal'] == a['4_loader_equality_no_aug']['frames'],
        'a_targets': a['5_assigned_targets']['n_peak_failures'] == 0 and a['5_assigned_targets']['ignored_heatmap_pixels'] == 0
        and a['5_assigned_targets']['non_positive_labels_served'] == 0,
        'b_file_equals_30904_with_z_shift': bool(res['b_against_30904_file']['equal']),
        'c_x_equals_plain_gt_path': bool(res['c_x_against_plain_gt_path']['PASS'])}
    dump_json(res, s['dir'] / 'xcheck.json')
    print(json.dumps({k: res[k] for k in ('b_against_30904_file', 'c_x_against_plain_gt_path', 'PASS')}, indent=1))
    return 0 if all(res['PASS'].values()) else 1


def file_counts_per_frame(path, kind):
    """Per-frame positives and ignore band of a frozen file, as fill_pseudo_labels counts them (pos_ps_bbox /
    ign_ps_bbox, before the zero-point and range filters): what ps_box/pos_* and ps_box/ign_* should read in epoch 0."""
    from pcdet.utils import self_training_utils as stu
    if kind == 'plgt':
        labels, _, c = stu.load_analysis_target_gt_pseudo_labels(path, NAMES, 1)
        pos, ign = c, np.zeros(3, np.int64)
    else:
        labels, _, c = stu.load_analysis_pl_match_pseudo_labels(path, NAMES, 1)
        pos, ign = c['positive'], c['ignore']
    n = len(labels)
    return {'frames': n, 'positives': pos.tolist(), 'ignore': ign.tolist(),
            'ps_box/pos per frame': (pos / n).round(4).tolist(), 'ps_box/ign per frame': (ign / n).round(4).tolist()}


def cmd_epoch0(args):
    s = spec(args.seed)
    res = {'mb': file_counts_per_frame(str(s['dir'] / s['file']['mb']), 'pm'),
           'mbfp': file_counts_per_frame(str(s['dir'] / s['file']['mbfp']), 'pm'),
           'plgt': file_counts_per_frame(GT_FILE, 'plgt'),
           'note': 'rank 0 batch averages over epoch 0 read 0.4-1.6% above these on Car / Pedestrian (item 23: 30904, 30992)'}
    with open(s['m_ps'], 'rb') as f:
        ps = pickle.load(f)
    lab = np.concatenate([np.asarray(e['gt_boxes']).reshape(-1, 9)[:, 7] for e in ps.values()]).astype(int)
    res['M'] = {'frames': len(ps), 'positives': [int((lab == c).sum()) for c in (1, 2, 3)],
                'ignore': [int((lab == -c).sum()) for c in (1, 2, 3)]}
    res['M']['ps_box/pos per frame'] = [round(x / len(ps), 4) for x in res['M']['positives']]
    res['M']['ps_box/ign per frame'] = [round(x / len(ps), 4) for x in res['M']['ignore']]
    dump_json(res, s['dir'] / 'epoch0_expected.json')
    print(json.dumps(res, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------------- code drift
def dump_streams(ds, idx, seed_base, out):
    """Every array of every stream of ds[i] for i in idx (np.random / random / torch seeded seed_base + i before each), in
    analysis/loader_identity.py's npz layout, so its `compare` reads the files."""
    import torch
    arrays, other = {'frames': np.array(idx)}, []
    for i in idx:
        np.random.seed(seed_base + i)
        random.seed(seed_base + i)
        torch.manual_seed(seed_base + i)
        d = ds[i]
        for si, stream in enumerate(d if isinstance(d, tuple) else (d,)):
            for k, v in stream.items():
                if isinstance(v, np.ndarray):
                    arrays['%d.%d.%s' % (i, si, k)] = v
                else:
                    other.append('%d.%d.%s=%r' % (i, si, k, v))
    arrays['__other__'] = np.array(other)
    np.savez_compressed(out, **arrays)
    return len(arrays) - 2


def cmd_drift_dump(args):
    import loader_identity as li
    li.use_code(args.root)          # the pcdet of ROOT first (asserted), before anything imports pcdet
    s = spec(args.seed)
    cfg = load_cfg(s['m_cfg'])
    ds = _target_dataset(cfg)
    with open(s['m_ps'], 'rb') as f:
        ds.set_pseudo_labels(pickle.load(f))     # M's labels, installed as the trainer installs them (no key)
    queue = list(ds.data_augmentor.data_augmentor_queue)
    idx = list(range(0, len(ds), max(1, len(ds) // args.n)))[:args.n]
    for mode in ('aug_off', 'aug_on'):
        ds.data_augmentor.data_augmentor_queue = [] if mode == 'aug_off' else list(queue)
        t0 = time.time()
        n = dump_streams(ds, idx, 106000, '%s_%s.npz' % (args.out_prefix, mode))
        print('%s: %d frames, %d arrays, %.2f s per frame -> %s_%s.npz' % (mode, len(idx), n, (time.time() - t0) / len(idx),
                                                                         args.out_prefix, mode), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('build_gt', 'build', 'check', 'xcheck', 'cfgdiff', 'epoch0'):
        p = sub.add_parser(name)
        p.add_argument('seed', type=int)
        if name in ('build_gt', 'build'):
            p.add_argument('--force', action='store_true')
        if name == 'check':
            p.add_argument('--empty_frames', type=int, default=400)
            p.add_argument('--control_frames', type=int, default=150)
            p.add_argument('--equal_frames', type=int, default=150)
            p.add_argument('--dump_frames', type=int, default=60)
        if name == 'xcheck':
            p.add_argument('--empty_frames', type=int, default=400)
            p.add_argument('--equal_frames', type=int, default=300)
            p.add_argument('--dump_frames', type=int, default=60)
            p.add_argument('--plain_frames', type=int, default=150)
    p = sub.add_parser('drift_dump')
    p.add_argument('root')
    p.add_argument('seed', type=int)
    p.add_argument('n', type=int)
    p.add_argument('out_prefix')
    a = ap.parse_args(argv)
    os.chdir(TOOLS)
    return {'build_gt': cmd_build_gt, 'build': cmd_build, 'check': cmd_check, 'xcheck': cmd_xcheck, 'cfgdiff': cmd_cfgdiff,
            'epoch0': cmd_epoch0, 'drift_dump': cmd_drift_dump}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
