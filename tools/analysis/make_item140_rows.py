"""experiments_md 20261003_05 §5 item 140 (the paper session, 2026-12-20 ~23:59 JST; design fixed in T05 2026-12-21 00:04 JST,
before any score): the Lyft-40 and Lyft-64 lattice runs h^lat and equal-density runs h^eq on nuScenes val under full AdaBN,
for Fig. 5's per-layer view (bn_gap.json). ANALYSIS: eval only, nothing trained; target labels only score.

No new config. Each row goes through the config and height that produced the as-trained value the manuscript cites:

  name      row (jobs)                                    eval config                                  height
  p-own     L_40->N h^lat P (30312 / 30363)              its own training config (in-run values)       1.75
  ll40-own  L_40->N h^eq L_L40 (32273 / 32274)           its own training config (in-run values)       1.75
  pl64      L_64->N h^lat P_L64 (39935 / 39939)          item 137 twin pl64-on-nuscenes-ruleg (41336)  2.10
  ll64      L_64->N h^eq L_L64 (39937 / 39941)           item 137 twin ll64-on-nuscenes-ruleg (41336)  2.10

    python analysis/make_item140_rows.py --rows     # print "tag cfg job epoch stats" per evaluation, in run order
"""
import argparse
import sys

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
import make_item135_configs as m135  # noqa: E402
import make_item137_configs as m137  # noqa: E402

SEEDS = (666, 667)
EPOCH = 30
# (name, eval config, jobs by seed, what it is, as-trained Car BEV R40 IoU 0.7 by seed and where it comes from)
ROWS = [('p-own', m137.P_L40, (30312, 30363), 'L_40->N h^lat P', (31.1454, 31.8331), 'in-run'),
        ('ll40-own', m137.LL40, (32273, 32274), 'L_40->N h^eq L_L40', (28.6154, 28.4571), 'in-run'),
        ('pl64', m137.path_of('pl64-on-nuscenes-ruleg'), (39935, 39939), 'L_64->N h^lat P_L64', (24.6740, 23.8403),
         '41336'),
        ('ll64', m137.path_of('ll64-on-nuscenes-ruleg'), (39937, 39941), 'L_64->N h^eq L_L64', (20.8542, 20.7787),
         '41336')]
# procedure checks, run first: (tag, cfg, job, epoch, stats, reference Car BEV R40 at IoU 0.7, where it was scored). Every
# reference was scored on a6000 / a6000_ada, as this job runs.
CHECKS = [('i140chk_P_own_none_s666_30312', m137.P_L40, 30312, EPOCH, 'none', 31.1454, 'in-run, node01'),
          ('i140chk_LL40_own_none_s666_32273', m137.LL40, 32273, EPOCH, 'none', 28.6154, 'in-run, node04'),
          ('i140chk_PL64_twin_none_s666_39935', m137.path_of('pl64-on-nuscenes-ruleg'), 39935, EPOCH, 'none', 24.6740,
           '41336, node06'),
          ('i140chk_OL64_adabn_target_s666_31976', m135.path_of('ol64-on-nuscenes-ruleg'), 31976, EPOCH, 'target', 13.7202,
           '41309, node02')]


def tag_of(name, seed, job):
    return 'i140_%s_target_s%d_%d' % (name, seed, job)


def rows():
    out = [c[:5] for c in CHECKS]
    for seed_i, seed in enumerate(SEEDS):
        for name, cfg, jobs, *_ in ROWS:
            out.append((tag_of(name, seed, jobs[seed_i]), cfg, jobs[seed_i], EPOCH, 'target'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', action='store_true')
    a = ap.parse_args()
    if a.rows:
        for r in rows():
            print('%s %s %d %d %s' % r)
    return 0


if __name__ == '__main__':
    sys.exit(main())
