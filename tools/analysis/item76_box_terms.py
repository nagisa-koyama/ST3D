"""Item 76 (experiments_md 20261003_05 §5 item 76; user 2026-11-29 「1, 2実施」, option 2: is the 3D gain a box-size effect?;
design fixed before any number): which box term carries the 3D gain of item 75's share-mixed AdaBN over plain AdaBN, and of
item 69's labelled BN-only refits (G_r, aff_all) over plain AdaBN, on nuScenes -> KITTI val. ANALYSIS (reads KITTI val
labels). CPU only, from the existing result files; nothing is retrained or rescored.

    python3 analysis/item76_box_terms.py [--json OUT.json] [--txt OUT.txt]

Item 60g''s method unchanged (analysis/item60g2_box_terms.py, item 53's matching, components and counterfactuals): GT =
the AP's moderate Car GT; bins near 0-20 m, far 20-40 m, all; confident Car predictions (score >= 0.3), greedy by score,
BEV IoU >= 0.5 within 4 m; two arms compared on the GT both matched; pass = 3D IoU >= 0.7.
Per comparison A (plain AdaBN) -> B: gain = pass(B) - pass(A); S_c = [pass(A, term c -> GT) - pass(A)] / gain.
Reading 1 per bin: item 60g''s rule with "gain" for "loss", all three seeds: "the paired boxes do not carry the gain" if
gain < 0.05 at any seed; "<c> carries the <bin> 3D gain" if one single term (height, bottom, lw, centre, heading) has the
largest S_c >= 0.5 at every seed; else "the vertical terms together carry it" / "the size together carries it" (S >= 0.5 at
every seed); else "no single term". Reading 2: item 53's direction words, A against B, where all seeds agree.
Class (fixed now): size = height / lw / lhw ("the size together"); vertical position = bottom / "the vertical terms";
placement = centre / heading.
Gate: the moderate GT counts per bin equal each item's ring n_gt sums (item 75's and item 69's AP files).
Tests: tests/test_item76_box_terms.py.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item60g2_box_terms as g2  # noqa: E402

SEEDS = (666, 667, 668)
SOURCES = {'item75': ('/home/koyama/data/item75/manifest.json', '/home/koyama/data/item75/ap.json'),
           'item69': ('/home/koyama/data/item69/item69_manifest.json', '/home/koyama/data/item69/item69_ap.json')}
COMPARISONS = [('item75', 'own', 'share'), ('item69', 'rs1', 'G_r'), ('item69', 'rs1', 'aff_all')]
CLASS = {'height': 'size', 'lw': 'size', 'the size together carries it': 'size',
         'bottom': 'vertical position', 'the vertical terms together carry it': 'vertical position',
         'centre': 'placement', 'heading': 'placement'}
OUT = Path('/home/koyama/data/item76')


def gain_word(per_seed, where):
    """Item 60g''s reading 1 on (B, A) pairs, worded for a gain."""
    return g2.reading1(per_seed, where).replace('loss', 'gain')


def word_class(word):
    for key, cls in CLASS.items():
        if word == key or word.startswith(key + ' carries'):
            return cls
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json', default=str(OUT / 'item76.json'))
    p.add_argument('--txt', default=str(OUT / 'item76_read.txt'))
    p.add_argument('--score_min', type=float, default=g2.SCORE_MIN)
    args = p.parse_args()
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=''):
        print(s, flush=True)
        lines.append(s)

    import kitti_eval_cpu
    official = kitti_eval_cpu.load_official_eval()
    infos = pickle.load(open(kitti_eval_cpu.INFOS, 'rb'))
    gts = {i['point_cloud']['lidar_idx']: g2.moderate_gt(i['annos'], official.clean_data) for i in infos}
    mine = g2.gt_counts(gts)
    ok = True
    paths = {}
    for src, (man, ap) in SOURCES.items():
        arms = {a for s_, a0, b0 in COMPARISONS if s_ == src for a in (a0, b0)}
        theirs = g2.ring_counts([r for r in json.load(open(ap))['rows'] if r['row'] in arms])
        good = mine == theirs
        ok &= good
        say('== Check (%s): moderate Car GT per bin, here %s, ring n_gt %s -> %s' % (src, mine, theirs,
                                                                                    'ok' if good else 'MISMATCH'))
        for r in json.load(open(man)):
            if r['row'] in arms and r['seed'] in SEEDS:
                paths[(src, r['row'], r['seed'])] = r['result']
    need = {(s_, a, s) for s_, a0, b0 in COMPARISONS for a in (a0, b0) for s in SEEDS}
    missing = sorted(need - set(paths))
    if missing:
        say('== MISSING result files: %s' % missing)
        ok = False
    if not ok:
        open(args.txt, 'w').write('\n'.join(lines) + '\n')
        sys.exit(1)

    pairs = {k: g2.match(pickle.load(open(v, 'rb')), gts, args.score_min) for k, v in sorted(paths.items()) if k in need}
    out = {'design': 'T05 item 76', 'score_min': args.score_min, 'gt': mine, 'arms': {}, 'paired': {}, 'readings': {}}
    say('\n-- descriptive: per arm and bin, matched share, pass 3D>=0.7 as-is / counterfactuals, BEV IoU>=0.7, medians')
    for (src, a, s), pr in sorted(pairs.items()):
        for b in g2.BINS:
            sm = g2.summary(g2.in_bin(pr, b), mine[b])
            out['arms']['%s_%s_s%d_%s' % (src, a, s, b)] = sm
            if not sm['matched']:
                say('  %s %-7s s%d %-4s matched 0' % (src, a, s, b))
                continue
            c, q = sm['components'], sm['pass_0.7']
            say('  %s %-7s s%d %-4s matched %4d (%.2f)  pass %.3f | %s | bev>=0.7 %.3f  med: bottom %+.3f centre_up %+.3f '
                'log_h %+.3f log_l %+.3f log_w %+.3f centre %.3f |dyaw| %.3f'
                % (src, a, s, b, sm['matched'], sm['matched_share'], q['as_is'],
                   ' '.join('%s %.3f' % (n, q[n]) for n in g2.m53.COUNTERFACTUALS), q['bev'],
                   c['bottom_up']['median'], c['centre_up']['median'], c['log_h']['median'], c['log_l']['median'],
                   c['log_w']['median'], c['centre']['median'], c['abs_dyaw']['median']))
    for src, a, bb in COMPARISONS:
        key = '%s:%s->%s' % (src, a, bb)
        say('\n-- paired: %s, %s -> %s (gain = pass(%s) - pass(%s); S on %s\'s boxes)' % (src, a, bb, bb, a, a))
        out['readings'][key] = {}
        for b in g2.BINS:
            per = []
            for s in SEEDS:
                r = g2.paired(g2.in_bin(pairs[(src, bb, s)], b), g2.in_bin(pairs[(src, a, s)], b))
                per.append(r)
                out['paired']['%s_s%d_%s' % (key, s, b)] = r
                if r is None:
                    say('  %-4s s%d: no shared GT' % (b, s))
                    continue
                say('  %-4s s%d: n %d  pass %s %.3f -> %s %.3f (gain %+.3f)  S: %s' % (
                    b, s, r['n'], a, r['pass_b']['as_is'], bb, r['pass_a']['as_is'], r['loss'],
                    ', '.join('%s %s' % (c, '-' if v is None else '%.2f' % v) for c, v in r['S'].items())))
            w1 = gain_word(per, b)
            w2 = g2.reading2(per) if b == 'near' or b == 'far' else None
            out['readings'][key][b] = dict(reading1=w1, cls=word_class(w1), reading2=w2)
            say('  ==> %s: %s%s' % (b, w1, '' if word_class(w1) is None else '  [%s]' % word_class(w1)))
            if w2 is not None:
                say('      directions (%s against %s): %s' % (a, bb, ', '.join('%s %s' % kv for kv in w2.items())
                                                              if isinstance(w2, dict) else w2))
    json.dump(out, open(args.json, 'w'), indent=1, default=str)
    open(args.txt, 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
