"""Item 149 (experiments_md 20261003_05 §5): L->N pseudo-labelling from the lattice teacher 39988 (W&B itfkc9od, epoch 30, as
trained). Configs for the cut passes, the checks after them, and the student config. Run from tools/ in the container.

  passes  --val40 DIR --val64 DIR --out_dir OUT
          three FLAT pass configs for generate_pseudo_labels.py (it overrides the cuts with its floor):
            rule_a_nuscenes_train.yaml   the student's target block (nuScenes TRAIN through the teacher config's
                                         DATA_CONFIG_TAR, USE_PSEUDO_LABEL) and the student's SELF_TRAIN
            rule_b_lyft40_val.yaml       the teacher's own platform block (resolved) on Lyft VAL, USE_PSEUDO_LABEL, KEEP_FRAMES
            rule_b_lyft64_val.yaml       and RING_PATTERN pointed at DIR's val cache and kept list (SHA256 pinned now),
                                         RING_PATTERN.APPLY_AT_EVAL True: the lattice the teacher trained with, at evaluation
  checks  --passes DIR --val40 DIR --val64 DIR
          each rule B pass holds exactly its platform's kept val frames, the rule A pass every nuScenes TRAIN frame
          (28,130), and every pass log loaded the teacher with no 'Not updated' line; exit 1 otherwise
  student --apply_log apply.txt --out FILE [--jobs TEXT]
          the student config: _BASE_CONFIG_ = the teacher config, USE_PSEUDO_LABEL on the target, SELF_TRAIN with the cut
          lines apply_pseudo_label_cuts.py printed and its predicted first-pass counts in the header

SELF_TRAIN = 30230's block (centerpoint-ringpattern-st3d-pandaset2nuscenes.yaml, resolved) with PROG_AUG.UPDATE_AUG
[5, 10, 15] of 20 rescaled to 30 epochs = [8, 15, 23], MODEL_TEACHER = this teacher's MODEL with its CLASS_NAMES and
ONTOLOGY (30230's convention), and the cut lines. No target label enters any of it.
"""
import argparse
import copy
import hashlib
import json
import os
import pickle
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # tools/, for _init_path
import _init_path  # noqa: F401,E402  (the live pcdet; tests/test_pcdet_import_order.py)
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402

TEACHER_CFG = 'cfgs/da-ieee-access/centerpoint-ringpattern-v2-lyft2nuscenes.yaml'
TEMPLATE_CFG = 'cfgs/da-ieee-access/centerpoint-ringpattern-st3d-pandaset2nuscenes.yaml'   # 30230: SELF_TRAIN's source
STUDENT_CFG = 'cfgs/da-ieee-access/centerpoint-ringpattern-v2-st3d-lyft2nuscenes.yaml'
TEACHER_CKPT = '/storage/wandb/run-20261213_223427-itfkc9od/files/ckpt/checkpoint_epoch_30.pth'   # job 39988, epoch 30
UPDATE_AUG = [8, 15, 23]
FLOOR = 0.0001
PLATFORMS = {'40': 'LYFT_40BEAM', '64': 'LYFT_64BEAM'}
NUSCENES_TRAIN_FRAMES = 28130


def load(path):
    c = EasyDict()
    cfg_from_yaml_file(path, c)
    return c


def plain(o):
    if isinstance(o, dict):
        return {k: plain(v) for k, v in o.items() if k != '_BASE_CONFIG_'}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    return o


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def val_files(d, platform):
    """(ring cache, kept list) of a --split val cache directory (lyft40_ring_cache_v2.py / lyft64_ring_cache.py)."""
    d = Path(d)
    return str(d / ('rings_v2_%sbeam.pkl' % platform)), str(d / ('kept_frames_v2_%sbeam.txt' % platform))


def self_train(teacher, score, neg):
    st = plain(load(TEMPLATE_CFG).SELF_TRAIN)
    st['SCORE_THRESH'], st['NEG_THRESH'] = [float(x) for x in score], [float(x) for x in neg]
    st['PROG_AUG']['UPDATE_AUG'] = list(UPDATE_AUG)
    st['MODEL_TEACHER'] = dict(plain(teacher.MODEL), CLASS_NAMES=list(teacher.CLASS_NAMES), ONTOLOGY=teacher.ONTOLOGY)
    return st


def rule_a_cfg(teacher):
    full = plain(teacher)
    full['DATA_CONFIG_TAR']['USE_PSEUDO_LABEL'] = True
    full['SELF_TRAIN'] = self_train(teacher, [FLOOR] * 3, [FLOOR] * 3)
    return full


def rule_b_cfg(teacher, platform, cache, kept):
    """The teacher's own platform block on Lyft val through its lattice (RING_PATTERN.APPLY_AT_EVAL)."""
    full = plain(teacher)
    ds = copy.deepcopy(full['DATA_CONFIGS'][PLATFORMS[platform]])
    infos = list(ds['INFO_PATH']['test'])
    assert infos == ['lyft_infos_val.pkl'], infos
    assert str(ds['RING_PATTERN'].get('PLATFORM', '40')) == platform
    ds['DATA_SPLIT'] = {'train': 'val', 'test': 'val'}
    ds['INFO_PATH'] = {'train': infos, 'test': infos}
    ds['USE_PSEUDO_LABEL'] = True
    ds['KEEP_FRAMES'] = {'LIST': kept, 'SHA256': sha256(kept)}
    ds['RING_PATTERN'] = dict(ds['RING_PATTERN'], RING_CACHE=cache, SHA256=sha256(cache), APPLY_AT_EVAL=True)
    full['DATA_CONFIG_TAR'] = ds
    full['SELF_TRAIN'] = self_train(teacher, [FLOOR] * 3, [FLOOR] * 3)
    return full


def write_flat(cfg, path, what):
    with open(path, 'w') as f:
        f.write('# GENERATED by tools/analysis/item149.py passes - do not edit or train with. %s\n' % what)
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def cmd_passes(a):
    teacher = load(TEACHER_CFG)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_flat(rule_a_cfg(teacher), out / 'rule_a_nuscenes_train.yaml',
               'Rule A pass: nuScenes TRAIN through %s with item 149\'s SELF_TRAIN (T05 §5 item 149).' % TEACHER_CFG)
    for p, d in (('40', a.val40), ('64', a.val64)):
        cache, kept = val_files(d, p)
        write_flat(rule_b_cfg(teacher, p, cache, kept), out / ('rule_b_lyft%s_val.yaml' % p),
                   'Rule B pass: Lyft-%s VAL through the teacher\'s lattice (APPLY_AT_EVAL), %s.' % (p, cache))
    print('wrote', sorted(str(x) for x in out.glob('*.yaml')))


def read_kept(path):
    return [s.strip() for s in open(path) if s.strip()]


def log_checks(log):
    txt = open(log).read() if os.path.exists(log) else ''
    m = re.findall(r'==> Done \(loaded (\d+)/(\d+)\)', txt)
    return {'log': log, 'exists': bool(txt), 'not_updated': txt.count('Not updated'),
            'loaded_all': bool(m) and all(x == y for x, y in m)}


def cmd_checks(a):
    res, ok = {}, True
    for name, kept in (('rule_b_lyft40', val_files(a.val40, '40')[1]), ('rule_b_lyft64', val_files(a.val64, '64')[1]),
                       ('rule_a', None)):
        d = Path(a.passes) / name
        ps = pickle.load(open(d / 'ps_label_e0.pkl', 'rb'))
        r = {'frames': len(ps), 'log': log_checks(str(d / 'generate.log'))}
        if kept is None:
            r['frames_ok'] = len(ps) == NUSCENES_TRAIN_FRAMES
        else:
            want = set(read_kept(kept))
            r.update(kept_list=len(want), missing=len(want - set(ps)), extra=len(set(ps) - want))
            r['frames_ok'] = set(ps) == want
        r['ok'] = r['frames_ok'] and r['log']['exists'] and r['log']['not_updated'] == 0 and r['log']['loaded_all']
        ok &= r['ok']
        res[name] = r
    print(json.dumps(res, indent=1))
    print('CHECKS', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


def parse_apply(path):
    txt = open(path).read()
    m = re.search(r'config lines:\s+SCORE_THRESH: (\[[^\]]*\])\s+NEG_THRESH: (\[[^\]]*\])', txt)
    assert m, '%s: no config lines' % path
    pred = re.search(r'pos_ps_box=\(([^)]*)\) ign_ps_box=\(([^)]*)\)', txt)
    assert pred, '%s: no predicted first-pass counts' % path
    return json.loads(m.group(1)), json.loads(m.group(2)), pred.group(0)


def student_text(score, neg, pred, jobs=''):
    teacher = load(TEACHER_CFG)
    st = self_train(teacher, score, neg)
    head = (
        "# L->N pseudo-labelling from the lattice teacher 39988 (experiments_md 20261003_05 §5 item 149; design fixed\n"
        "# 2026-12-22 23:47 JST before any pass). METHOD row: input matching (P_L, item 127), then pseudo-labelling.\n"
        "# This file = %s (both Lyft platforms thinned to nuScenes' HDL-32E lattice, unchanged)\n"
        "# + USE_PSEUDO_LABEL on the nuScenes target + SELF_TRAIN, written by tools/analysis/item149.py student:\n"
        "#   30230's block with PROG_AUG.UPDATE_AUG [8, 15, 23] (of 30 epochs) and MODEL_TEACHER = 39988's MODEL;\n"
        "#   SCORE_THRESH, rule B: teacher as trained on Lyft val through its lattice (RING_PATTERN.APPLY_AT_EVAL), both\n"
        "#   platforms merged, precision >= 0.50 (1.0 m match, >= 50 kept), else 1.01; NEG_THRESH, rule A: background\n"
        "#   plateau's upper half-maximum on nuScenes TRAIN (floor 0.0001); step 6, SCORE below NEG raised to it.\n"
        "# Predicted first pass per frame (the row-start check, 3 %% relative): %s\n"
        "# %s\n"
        "# Teacher and init: 39988 epoch 30 (%s), frozen, one generation pass. Layout: 1 GPU x 6, as the teacher.\n"
        "# Legal: Lyft labels (source), HDL-32E published lattice, nuScenes TRAIN clouds (unlabelled); no target label.\n"
        % (TEACHER_CFG, pred, jobs or 'cut jobs: see item 149', TEACHER_CKPT))
    body = {'_BASE_CONFIG_': TEACHER_CFG, 'DATA_CONFIG_TAR': {'USE_PSEUDO_LABEL': True}, 'SELF_TRAIN': st}
    return head + '\n' + yaml.safe_dump(body, sort_keys=False, default_flow_style=None, width=120)


def cmd_student(a):
    score, neg, pred = parse_apply(a.apply_log)
    Path(a.out).write_text(student_text(score, neg, pred, a.jobs))
    print('wrote', a.out, 'SCORE_THRESH', score, 'NEG_THRESH', neg)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('passes')
    p.add_argument('--val40', required=True)
    p.add_argument('--val64', required=True)
    p.add_argument('--out_dir', required=True)
    c = sub.add_parser('checks')
    c.add_argument('--passes', required=True)
    c.add_argument('--val40', required=True)
    c.add_argument('--val64', required=True)
    s = sub.add_parser('student')
    s.add_argument('--apply_log', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--jobs', default='')
    a = ap.parse_args()
    {'passes': cmd_passes, 'checks': cmd_checks, 'student': cmd_student}[a.cmd](a)


if __name__ == '__main__':
    main()
