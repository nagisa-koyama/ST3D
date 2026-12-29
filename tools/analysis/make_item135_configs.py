"""experiments_md 20261003_05 §5 item 135 (the paper session, 2026-12-19 ~22:40 JST; design fixed in T05 2026-12-19 22:42 JST, before any score):
the two Lyft oracles scored on other targets, as trained and under AdaBN, for Fig. 3 (a sparse source other than nuScenes).
ANALYSIS: eval only, nothing trained; target labels only score.

Four EVAL-ONLY twins, FULLY RESOLVED (no _BASE_CONFIG_), each = the source oracle's resolved config with DATA_CONFIG_TAR
replaced by a target block (and its SHIFT_COOR z set as below). A `_BASE_CONFIG_` twin cannot swap the target block cleanly:
pcdet/config.py fills a child block from the parent's block before the child's own base is expanded (as in
make_factorswap_pl_configs.py, whose helpers this reuses).

  name                     source (jobs)                   target block                               SHIFT_COOR z
  ol40-on-nuscenes-p       O_L40 (31978 / 32128)           Lyft-40 P's (30312 / 30363) nuScenes val    1.75, as P was scored
  ol40-on-nuscenes-ruleg   O_L40                           the same                                   rule G
  ol40-on-lyft64-ruleg     O_L40                           O_L64's Lyft-64 val (LIDAR_CONFIG 64)      rule G
  ol64-on-nuscenes-ruleg   O_L64 (31976 / 32126)           Lyft-40 P's nuScenes val                   rule G

Rule G (20261007_01, the label-free height rule; analysis/ground_height_offset.py): the target's ground lands where the
source's ground sits in the trained frame, S_tgt = g_src + S_src - g_tgt, with g the median ground height under the vehicle
in the raw frame, from TRAIN clouds (item 34's stats jobs: /home/koyama/data/factorswap_lyft/stats_lyft{40,64}.json; nuScenes
-1.815 as there). S_src is the oracle's own SHIFT_COOR (O_L40 1.87, O_L64 2.04), read from its resolved config. Rounded to
2 decimals, as item 34's twins.

    python analysis/make_item135_configs.py            # inside the container, from ST3D/tools: writes the four files
    python analysis/make_item135_configs.py --check    # exit 1 if a written file differs from what this would write
    python analysis/make_item135_configs.py --rows     # print "tag cfg job epoch stats" per evaluation, in run order
"""
import argparse
import json
import os
import sys

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
import make_factorswap_pl_configs as fs  # noqa: E402

OUT_DIR = 'cfgs/da-ieee-access-analysis/item135'
P_L40 = 'cfgs/da-ieee-access/centerpoint-ringpattern-lyft40-lyft2nuscenes.yaml'
G_NUSCENES = -1.815
STATS = {'lyft40': '/home/koyama/data/factorswap_lyft/stats_lyft40.json',
         'lyft64': '/home/koyama/data/factorswap_lyft/stats_lyft64.json'}
ORACLE = {'lyft40': fs.L40_ORACLE, 'lyft64': fs.L64_ORACLE}
JOBS = {'lyft40': (31978, 32128), 'lyft64': (31976, 32126)}
SEEDS = (666, 667)
EPOCH = 30
# (name, source, target block, rule G?)
TWINS = [('ol40-on-nuscenes-p', 'lyft40', 'nuscenes', False),
         ('ol40-on-nuscenes-ruleg', 'lyft40', 'nuscenes', True),
         ('ol40-on-lyft64-ruleg', 'lyft40', 'lyft64', True),
         ('ol64-on-nuscenes-ruleg', 'lyft64', 'nuscenes', True)]
# procedure checks, run first: (tag, cfg, job, epoch, logged Car BEV R40 at IoU 0.7). Each was trained and scored in-run on
# an a6000 / a6000_ada node, as this job runs (rtx8000 reads ~0.1 AP off them): O_L40 seed 667 (node13), not seed 666
# (31978 ran on rtx8000 node61).
CHECKS = [('i135chk_OL40own_s667_32128', fs.L40_ORACLE, 32128, EPOCH, 76.6579),
          ('i135chk_OL64own_s666_31976', fs.L64_ORACLE, 31976, EPOCH, 62.3439),
          ('i135chk_PL40nus_s666_30312', P_L40, 30312, EPOCH, 31.1454)]


def ground(src):
    """g of a Lyft platform, raw frame, from item 34's TRAIN-cloud stats job."""
    return json.load(open(STATS[src]))['height_rule_g']['g_target_raw']


def ground_of(target):
    return G_NUSCENES if target == 'nuscenes' else ground(target)


def src_shift(src):
    """S_src: the SHIFT_COOR z of the oracle's TRAINING block (DATA_CONFIG for O_L64, DATA_CONFIGS.LYFT_40BEAM for O_L40)."""
    block = fs.load(ORACLE[src])
    for k in fs.TARGET[src][1]:
        block = block[k]
    return float(block.SHIFT_COOR[2])


def rule_g(src, target):
    return round(ground(src) + src_shift(src) - ground_of(target), 2)


def target_block(target):
    return fs.plain(fs.load(P_L40 if target == 'nuscenes' else fs.L64_ORACLE).DATA_CONFIG_TAR)


def path_of(name):
    return '%s/centerpoint-item135-%s.yaml' % (OUT_DIR, name)


def build(name):
    _, src, target, g = next(t for t in TWINS if t[0] == name)
    body = fs.plain(fs.load(ORACLE[src]))
    for k in ('ROOT_DIR', 'LOCAL_RANK'):
        body.pop(k, None)
    tar = target_block(target)
    if g:
        shift = rule_g(src, target)
        tar['SHIFT_COOR'] = [0.0, 0.0, shift]
        why = ('SHIFT_COOR z %.2f by rule G: g_src %.3f + S_src %.2f - g_tgt %.3f (TRAIN clouds, 20261007_01\'s estimator, '
               'item 34\'s stats jobs; the label-free height rule)'
               % (shift, ground(src), src_shift(src), ground_of(target)))
    else:
        why = ('SHIFT_COOR z %.2f, the target block of Lyft-40 P (30312 / 30363) unchanged, as P was scored (the paper '
               'session asked for P\'s height here; rule G would give %.2f, scored as ol40-on-nuscenes-ruleg)'
               % (tar['SHIFT_COOR'][2], rule_g(src, target)))
    body['DATA_CONFIG_TAR'] = tar
    header = ('# EVAL-ONLY twin, experiments_md 20261003_05 §5 item 135 (ANALYSIS, never trained on; target labels only '
              'score): %s (jobs %s / %s, epoch %d) scored on %s val. FULLY RESOLVED, generated by '
              'analysis/make_item135_configs.py: %s resolved, DATA_CONFIG_TAR replaced by the resolved DATA_CONFIG_TAR of %s, '
              'with %s. Statistics for AdaBN (adabn_eval.sh `target`) come from this block\'s TRAIN split.\n'
              % ({'lyft40': 'O_L40', 'lyft64': 'O_L64'}[src], JOBS[src][0], JOBS[src][1], EPOCH,
                 {'nuscenes': 'nuScenes', 'lyft64': 'Lyft-64'}[target], ORACLE[src],
                 P_L40 if target == 'nuscenes' else fs.L64_ORACLE, why))
    return header, body


def render(name):
    """The file text, formatted exactly as make_factorswap_pl_configs.dump writes it."""
    import textwrap
    import yaml
    header, body = build(name)
    lines = []
    for line in header.rstrip('\n').split('\n'):
        lines += textwrap.wrap(line[2:], 116, initial_indent='# ', subsequent_indent='# ', break_on_hyphens=False) \
            if len(line) > 118 else [line]
    return '\n'.join(lines) + '\n' + yaml.safe_dump(body, sort_keys=False, default_flow_style=None, width=118)


def rows():
    out = [(t, c, j, e, 'none') for t, c, j, e, _ in CHECKS]
    for seed_i, seed in enumerate(SEEDS):
        for name, src, target, g in TWINS:
            job = JOBS[src][seed_i]
            for stats in ('none', 'target'):
                out.append(('i135_%s_%s_s%d_%d' % (name, stats, seed, job), path_of(name), job, EPOCH, stats))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--rows', action='store_true')
    a = ap.parse_args()
    if a.rows:
        for r in rows():
            print('%s %s %d %d %s' % r)
        return 0
    bad = 0
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, *_ in TWINS:
        text = render(name)
        p = path_of(name)
        if a.check:
            same = os.path.exists(p) and open(p).read() == text
            print('%s %s' % ('same' if same else 'DIFFERS', p))
            bad += not same
        else:
            with open(p, 'w') as f:
                f.write(text)
            print(p)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
