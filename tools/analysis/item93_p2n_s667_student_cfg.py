"""Item 93, P_s->N seed 667 (experiments_md 20261003_05 §5 item 93; ANALYSIS; this session's user approved the second seed
2026-12-07 ~01:17 JST): write the seed-667 stage 3 student config from the seed-667 teacher's cuts, and check it against
the seed-666 students' logged configs. CPU; run from ST3D/tools inside the container.

    python analysis/item93_p2n_s667_student_cfg.py write [--checks-job K]    # after the CPU cut-check job K, then checks
    python analysis/item93_p2n_s667_student_cfg.py check                     # re-check the written config
    python analysis/item93_p2n_s667_student_cfg.py selftest                  # seed 666's cuts into a scratch copy: must
                                                                             # equal 38403's / 38404's logged configs but TAG

How seed 666 got its cuts (ST3D d54f340): after the CPU job 38289, the "config lines:" line of
/home/koyama/data/pseudo_labels/item93_p2n_cuts/apply_n2n.txt (rule B after rule A step 6, and rule A) was written by hand
into SELF_TRAIN.SCORE_THRESH / NEG_THRESH of centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes.yaml, replacing the
CUTS PENDING lines. 3b ran that file (38403); 3a ran the same file plus --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0 (38404).

Seed 667 mirrors it in a NEW file (the seed-666 file stays as 38403 / 38404 read it):
    cfgs/da-ieee-access-analysis/item93/centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes-s667.yaml
the same _BASE_CONFIG_ and NORM_SWAP blocks as the seed-666 file, with the cut lines taken from
/home/koyama/data/pseudo_labels/item93_s667_p2n_cuts/apply_n2n.txt (scripts/_item93_p2n_s667_cut_checks_20261207.sh).
3b and 3a both run this one file, 3a with the same --set as 38404.

The check resolves the file the way train.py does (cfg_from_yaml_file, TAG / EXP_GROUP_PATH from the path, then --set), logs
it the way train.py logs it (cfg.* lines), and compares:
  3b view (no --set)                              with the cfg.* lines in 38403's log;
  3a view (--set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0)  with the cfg.* lines in 38404's log.
Allowed differences: cfg.TAG (the file name) and the two cut lines, nothing else (seed and --ddp_sampler_seed are command
arguments, not config keys; they are read from the rows' logs afterwards). Also required: the resolved cut lines equal the
cuts file's config lines, SCORE_THRESH >= NEG_THRESH per class, TAR.LOSS_WEIGHT 1.0 in 3b and 0.0 in 3a, the LayerNorm swap
in student and teacher, no CUTS PENDING marker, and (write --checks-job) the CPU cut-check job's log reads 0 failed steps.
Exit 1 on any failure.
"""
import argparse
import ast
import glob
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item93_checks as C  # noqa: E402  (logged(), swap_problems(), key(), Grab, SKIP, CUTS, TOOLS)

D = 'cfgs/da-ieee-access-analysis/item93/'
SEED666 = D + 'centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes.yaml'
OUT = D + 'centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes-s667.yaml'
BASE = 'cfgs/da-ieee-access/centerpoint-ringpattern-st3d-pandaset2nuscenes.yaml'
CUTS_667 = '/home/koyama/data/pseudo_labels/item93_s667_p2n_cuts'
CUTS_666 = '/home/koyama/data/pseudo_labels/item93_p2n_cuts'
REF_3B, REF_3A = 38403, 38404
SET_3A = ['SELF_TRAIN.TAR.LOSS_WEIGHT', '0.0']
CLASSES = ('Car', 'Pedestrian', 'Cyclist')
ALLOWED = ('cfg.TAG:',) + C.CUTS


def parse_apply(text):
    """(SCORE_THRESH, NEG_THRESH, classes raised to NEG) from apply_pseudo_label_cuts.py's output."""
    m = re.search(r'^config lines:\s+SCORE_THRESH:\s*(\[[^\]]*\])\s+NEG_THRESH:\s*(\[[^\]]*\])\s*$', text, re.M)
    if not m:
        raise ValueError('no "config lines:" line in the cuts file')
    score, neg = [ast.literal_eval(m.group(i)) for i in (1, 2)]
    r = re.search(r'raised to NEG:\s*(\[[^\]]*\])', text)
    raised = ast.literal_eval(r.group(1)) if r else []
    if not (len(score) == len(neg) == len(CLASSES)):
        raise ValueError('expected %d values per cut list, got %s / %s' % (len(CLASSES), score, neg))
    return [float(x) for x in score], [float(x) for x in neg], raised


def parse_rule_b(text):
    """The rule-B cut per class (before rule A step 6): the last "cuts: {...}" line of rule_b.txt."""
    lines = [x for x in text.splitlines() if x.startswith('cuts: ')]
    if not lines:
        raise ValueError('no "cuts:" line in rule_b.txt')
    return ast.literal_eval(lines[-1][len('cuts: '):])


def parse_rule_a_modes(text):
    """Plateau mode per class from plateau_neg_thresh.py's output."""
    return {m.group(1): float(m.group(2)) for m in re.finditer(r'^(\w+)\s+boxes\s+\d+\s+plateau mode ([0-9.]+)', text, re.M)}


def fmt(xs):
    return '[' + ', '.join(repr(float(x)) for x in xs) + ']'


def render(score, neg, rule_b=None, modes=None, raised=(), source=CUTS_667, jobs=''):
    rb = ' / '.join('%g' % rule_b[c] for c in CLASSES) if rule_b else 'see rule_b.txt'
    pm = ' / '.join('%g' % modes[c] for c in CLASSES) if modes and all(c in modes for c in CLASSES) else 'see rule_a_n2n.txt'
    rs = ('; %s raised to its NEG by rule A step 6' % ', '.join(raised)) if raised else ''
    return f"""# Item 93 (experiments_md 20261003_05 §5 item 93), ANALYSIS: the per-factor remedies stacked. P_s->N, SEED 667 (this
# session's user approved 2026-12-07 ~01:17 JST: a second seed, every stage of P_s->N, the teacher included).
# STAGE 3 STUDENT (P_s->N), seed 667: the seed-666 student config centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes.yaml
# (38403 / 38404) with only the cut lines replaced, by rule B / rule A re-derived for the seed-667 LN teacher with the tools
# unchanged. Written by analysis/item93_p2n_s667_student_cfg.py from {source}/apply_n2n.txt{jobs}.
# Stage 3b as is; stage 3a is the same command plus --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0 (item 46's E twin).
# Init and teacher: the seed-667 stage 1+2 LN teacher at epoch 115; 2 GPUs x 3, --seed 667 --ddp_sampler_seed.
_BASE_CONFIG_: {BASE}
MODEL:
    NORM_SWAP: {{TYPE: layer}}
SELF_TRAIN:
    SCORE_THRESH: {fmt(score)}   # rule B on PandaSet val through RING_PATTERN: {rb}{rs}
    NEG_THRESH: {fmt(neg)}   # rule A on the teacher's nuScenes TRAIN pseudo-labels (floor 0.0001; plateau modes {pm})
    MODEL_TEACHER:
        NORM_SWAP: {{TYPE: layer}}
"""


def resolve(path, set_cfgs=None, as_path=None):
    """cfg.* lines of `path` as train.py logs them: TAG / EXP_GROUP_PATH from `as_path` (default `path`), then --set."""
    import contextlib
    import io
    import logging
    sys.path.insert(0, str(C.TOOLS)); sys.path.insert(0, str(C.TOOLS.parent))
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_list, cfg_from_yaml_file, log_config_to_file
    as_path = as_path or path
    cfg = EasyDict(ROOT_DIR='x', LOCAL_RANK=0)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg_from_yaml_file(path, cfg)
    cfg.TAG = Path(as_path).stem
    cfg.EXP_GROUP_PATH = '/'.join(as_path.split('/')[1:-1])
    if set_cfgs:
        cfg_from_list(set_cfgs, cfg)
    lg = logging.getLogger('item93_s667'); lg.setLevel(logging.INFO); lg.handlers = []; g = C.Grab(); lg.addHandler(g)
    log_config_to_file(cfg, logger=lg)
    lines = sorted(set(x.rstrip() for x in g.lines if re.match(r'cfg\.\S+: ', x) and not x.startswith(C.SKIP)))
    return lines, cfg


def classify(new, old):
    """Lines in only one of the two, split into allowed (TAG, the two cut lines) and not allowed."""
    sn, so = set(new), set(old)
    diff = [('new only', x) for x in sorted(sn - so)] + [('old only', x) for x in sorted(so - sn)]
    ok = [(w, x) for w, x in diff if C.key(x).startswith(ALLOWED)]
    bad = [(w, x) for w, x in diff if not C.key(x).startswith(ALLOWED)]
    return ok, bad


def view_problems(cfg, lines, score, neg, loss_weight):
    p = list(C.swap_problems(lines, student=True))
    st = cfg.SELF_TRAIN
    if [round(float(x), 6) for x in st.SCORE_THRESH] != [round(x, 6) for x in score]:
        p.append('SCORE_THRESH %s is not the cuts file\'s %s' % (list(st.SCORE_THRESH), score))
    if [round(float(x), 6) for x in st.NEG_THRESH] != [round(x, 6) for x in neg]:
        p.append('NEG_THRESH %s is not the cuts file\'s %s' % (list(st.NEG_THRESH), neg))
    if any(s < n for s, n in zip(score, neg)):
        p.append('a SCORE_THRESH lies below its NEG_THRESH (rule A step 6 not applied): %s / %s' % (score, neg))
    if float(st.TAR.LOSS_WEIGHT) != loss_weight:
        p.append('SELF_TRAIN.TAR.LOSS_WEIGHT is %s, expected %s' % (st.TAR.LOSS_WEIGHT, loss_weight))
    return p


def check(path, cuts_dir, as_path=None, logdir=None, ref3b=REF_3B, ref3a=REF_3A):
    score, neg, _ = parse_apply(open(Path(cuts_dir) / 'apply_n2n.txt').read())
    fails = 0
    print('== %s (as %s) against the seed-666 students\' logged configs; cuts from %s' % (path, as_path or path, cuts_dir))
    if 'CUTS PENDING' in open(path).read():
        print('  [FAIL] the file still says CUTS PENDING'); fails += 1
    for name, ref, sets, lw in (('3b', ref3b, None, 1.0), ('3a', ref3a, SET_3A, 0.0)):
        new, cfg = resolve(path, sets, as_path)
        old = C.logged(ref, logdir)
        if not old:
            print('  [FAIL] %s: no cfg lines in the log of %d' % (name, ref)); fails += 1; continue
        ok, bad = classify(new, old)
        extra = view_problems(cfg, new, score, neg, lw)
        fails += not C.report('%s view%s against %d' % (name, ' (--set %s)' % ' '.join(sets) if sets else '', ref),
                              len(new), len(old), ok, bad, extra)
    print('ITEM-93 P_s->N SEED-667 STUDENT CONFIG CHECKS PASSED' if not fails else '%d CHECK(S) FAILED' % fails)
    return fails


def checks_job_ok(job, logdir=None):
    d = Path(logdir) if logdir else C.TOOLS / 'logs'
    txt = ''.join(open(f, errors='replace').read() for f in glob.glob(str(d / f'output_{job}_*.txt')))
    return bool(re.search(r'item 93 cut checks p2n SEED 667 done: 0 step\(s\) failed', txt))


def write(out, cuts_dir, jobs=''):
    cd = Path(cuts_dir)
    score, neg, raised = parse_apply(open(cd / 'apply_n2n.txt').read())
    rule_b = parse_rule_b(open(cd / 'rule_b.txt').read()) if (cd / 'rule_b.txt').exists() else None
    modes = parse_rule_a_modes(open(cd / 'rule_a_n2n.txt').read()) if (cd / 'rule_a_n2n.txt').exists() else None
    text = render(score, neg, rule_b, modes, raised, source=str(cd), jobs=jobs)
    p = Path(out)
    if p.exists() and p.read_text() != text:
        raise SystemExit('%s exists with other content; not overwritten (move it away to rewrite)' % out)
    p.write_text(text)
    print('wrote %s: SCORE_THRESH %s, NEG_THRESH %s' % (out, fmt(score), fmt(neg)))


def main(argv):
    import os
    os.chdir(C.TOOLS)
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['write', 'check', 'selftest'])
    ap.add_argument('--cuts_dir', default=CUTS_667)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--checks-job', dest='checks_job', type=int, default=None,
                    help='the CPU cut-check job: its log must read 0 failed steps (write mode)')
    a = ap.parse_args(argv)
    if a.mode == 'write':
        if a.checks_job is not None and not checks_job_ok(a.checks_job):
            print('the cut-check job %d has no "done: 0 step(s) failed" line; nothing written' % a.checks_job)
            return 1
        write(a.out, a.cuts_dir, jobs=' (CPU job %d)' % a.checks_job if a.checks_job is not None else '')
        return 1 if check(a.out, a.cuts_dir) else 0
    if a.mode == 'check':
        return 1 if check(a.out, a.cuts_dir) else 0
    # selftest: seed 666's cuts through the same template, in a scratch file named like the seed-667 config; it must
    # resolve to 38403's / 38404's logged configs with TAG the only difference.
    with tempfile.TemporaryDirectory() as t:
        tmp = str(Path(t) / Path(OUT).name)
        write(tmp, CUTS_666, jobs=' (selftest)')
        return 1 if check(tmp, CUTS_666, as_path=OUT) else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
