"""experiments_md 20261003_05 §5 item 146: W->L_40 (Waymo -> Lyft-40), a held-out pair whose sparse sensor is not nuScenes.
This session's user chose W->L_40 on 2026-12-22 03:53 JST (「失礼、Waymo->lyft40が良いです。」), replacing the L_40->W design of
ST3D 7c56499 (its twin is in that commit; only its direction check ran). Design fixed in T05 before any score.
Part 1 is ANALYSIS: eval only, nothing trained, target labels only score.

One EVAL-ONLY twin, FULLY RESOLVED (no _BASE_CONFIG_): the Waymo oracle O2's resolved config (centerpoint-sourceonly-waymo2waymo,
31624 / 31811, 2 GPUs, epoch 7, as item 136) with DATA_CONFIG_TAR replaced by O_L40's Lyft-40 val block (all 3,150 val frames,
the block that scored O_L40's 76.60 / 76.66) and its SHIFT_COOR z set by rule G, as items 135 / 136:
  S_tgt = g_src + S_src - g_tgt = Waymo -0.021 (item 136) + O2's 0.0 - Lyft-40 -1.706 (item 34's stats job), rounded to 2 decimals.

    python analysis/make_item146_configs.py            # inside the container, from ST3D/tools: writes the file
    python analysis/make_item146_configs.py --check    # exit 1 if the written file differs from what this would write
    python analysis/make_item146_configs.py --rows     # print "tag cfg job epoch stats" per evaluation, in run order
    python analysis/make_item146_configs.py --rows2 <lat s666> <lat s667> <eq s666> <eq s667>   # part 2's scorings

Part 2 (the method rows; this session's user approved them 2026-12-22 「はい。角度は一貫性が高い方で」): rule M5 for a denser
source, lattice thinning to Lyft-40's lattice, and its equal-density control (ANALYSIS). Both are W->N's two rows (27807 /
27840 and their equal-density control, the same O2 family recipe) with only the target's lattice changed:
  - lattice: W->N's RING_PATTERN with SPACING_DEG 1.33 replaced by ELEVATIONS_DEG, Lyft-40's 40 line elevations recovered
    from its TRAIN clouds (the v2 ring cache that passed G1-G3; decision (a) of 2026-12-20 counts such a lattice as
    published), and AZ_RES_DEG 0.332 replaced by Lyft-40's azimuth step measured on its TRAIN clouds; both from
    analysis/item146_lyft40_lattice.py (CPU job 41831);
  - equal density: W->N's control (TOP only, per-1.5-m-bin random thinning inside the voxel grid, emptied boxes dropped)
    matched to THIS lattice row instead of W->N's.
Each takes the twin's DATA_CONFIG_TAR (Lyft-40 val at rule G), so the in-run evaluation is the Lyft-40 val score.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
import make_factorswap_pl_configs as fs  # noqa: E402
import make_item135_configs as m135  # noqa: E402
import make_item136_configs as m136  # noqa: E402

OUT_DIR = 'cfgs/da-ieee-access-analysis/item146'
NAME = 'w-on-lyft40-ruleg'
JOBS = m136.JOBS                 # O2 (31624, 31811)
SEEDS = (666, 667)
EPOCH = m136.EPOCH               # 7
I135_L64 = 'cfgs/da-ieee-access-analysis/item135/centerpoint-item135-ol40-on-lyft64-ruleg.yaml'
# procedure checks, run first: (tag, cfg, job, epoch, stats, logged Car BEV R40 at IoU 0.7), each reference scored on an
# a6000_ada node, as this job runs:
#   the Waymo detector O2 s666 on nuScenes (item 84, 38003, node03; item 136's first check): the detector;
#   O_L40 s667 on its own Lyft-40 val (in-run, 32128, node13; item 135's check): the Lyft-40 val block and its metric;
#   O_L40 s666 under AdaBN on Lyft-64 (item 135, 41309, node02): the AdaBN procedure on a Lyft TRAIN split.
CHECKS = [('i146chk_W2N_none_s666_31624', m136.W2N, 31624, 7, 'none', 26.5782),
          ('i146chk_OL40own_none_s667_32128', fs.L40_ORACLE, 32128, 30, 'none', 76.6579),
          ('i146chk_OL40onL64_target_s666_31978', I135_L64, 31978, 30, 'target', 66.6991)]


def rule_g():
    return round(m136.G['waymo'] + m136.src_shift() - m135.ground('lyft40'), 2)


# part 2
W2N_LAT = 'cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml'                  # 27807 / 27840
W2N_EQ = 'cfgs/da-ieee-access/centerpoint-global-toponly-recount-latcount-waymo2nuscenes.yaml'  # its equal-density control
LATTICE_JSON = '/home/koyama/data/item146/part2/lyft40_lattice.json'   # analysis/item146_lyft40_lattice.py, job 41831
LAT, EQ = 'w2lyft40-lattice', 'w2lyft40-eqdensity'


def path_of(name=NAME):
    return '%s/centerpoint-item146-%s.yaml' % (OUT_DIR, name)


def lyft40_lattice():
    """(40 line elevations in degrees, 3 decimals, highest first; azimuth step in degrees, 3 decimals)."""
    d = json.load(open(LATTICE_JSON))
    elev = [float(x) for x in d['elevations_deg_3dp']]
    assert len(elev) == 40 and all(a > b for a, b in zip(elev, elev[1:])), elev
    return elev, float(d['azimuth_step_deg_3dp'])


def build():
    body = fs.plain(fs.load(m136.W_ORACLE))
    for k in ('ROOT_DIR', 'LOCAL_RANK'):
        body.pop(k, None)
    tar = fs.plain(fs.load(fs.L40_ORACLE).DATA_CONFIG_TAR)
    shift = rule_g()
    tar['SHIFT_COOR'] = [0.0, 0.0, shift]
    why = ('SHIFT_COOR z %.2f by rule G: g_src %.3f + S_src %.2f - g_tgt %.3f (TRAIN clouds; the label-free height rule)'
           % (shift, m136.G['waymo'], m136.src_shift(), m135.ground('lyft40')))
    body['DATA_CONFIG_TAR'] = tar
    header = ('# EVAL-ONLY twin, experiments_md 20261003_05 §5 item 146 (ANALYSIS, never trained on; target labels only '
              'score): the Waymo oracle O2 (jobs %d / %d, 2 GPUs, epoch %d) scored on Lyft-40 val. FULLY RESOLVED, generated by '
              'analysis/make_item146_configs.py: %s resolved, DATA_CONFIG_TAR replaced by the resolved DATA_CONFIG_TAR of %s, '
              'with %s. Statistics for AdaBN (adabn_eval.sh `target`) come from this block\'s TRAIN split.\n'
              % (JOBS[0], JOBS[1], EPOCH, m136.W_ORACLE, fs.L40_ORACLE, why))
    return header, body


def build_part2(kind):
    """Part 2's training configs: the twin (O2 resolved, Lyft-40 val at rule G) with W->N's DATA_CONFIG of that kind."""
    _, body = build()
    elev, az = lyft40_lattice()
    if kind == LAT:
        dc = fs.plain(fs.load(W2N_LAT).DATA_CONFIG)
        rp = dc['RING_PATTERN']
        assert rp['SPACING_DEG'] == 1.33 and rp['AZ_RES_DEG'] == 0.332, rp
        dc['RING_PATTERN'] = {'TOP_CALIB': rp['TOP_CALIB'], 'ELEVATIONS_DEG': elev, 'AZ_RES_DEG': az,
                              'TOP_ONLY': rp['TOP_ONLY'], 'RECOUNT_GT_POINTS': rp['RECOUNT_GT_POINTS']}
        what = ('lattice thinning to Lyft-40\'s lattice (rule M5): %s\'s DATA_CONFIG (W->N, 27807 / 27840) with '
                'RING_PATTERN.SPACING_DEG 1.33 replaced by ELEVATIONS_DEG, Lyft-40\'s 40 line elevations recovered from its '
                'TRAIN clouds (%.3f .. %.3f deg; the v2 ring cache, G1-G3 pass), and AZ_RES_DEG 0.332 by Lyft-40\'s TRAIN '
                'azimuth step %.3f deg (%s, CPU job 41831). Waymo TOP keeps the row nearest each line inside its own view.'
                % (W2N_LAT, elev[0], elev[-1], az, LATTICE_JSON))
    elif kind == EQ:
        dc = fs.plain(fs.load(W2N_EQ).DATA_CONFIG)
        assert dc['HIST_DIST_REFERENCE_CFG'] == W2N_LAT and dc['HIST_DIST_IN_GRID'] is True, dc['HIST_DIST_REFERENCE_CFG']
        dc['HIST_DIST_REFERENCE_CFG'] = path_of(LAT)
        what = ('the equal-density control (ANALYSIS) of the lattice row %s: %s\'s DATA_CONFIG (W->N\'s control) with '
                'HIST_DIST_REFERENCE_CFG set to that lattice row, so the TOP cloud is thinned at random per 1.5-m bin to its '
                'in-grid points.' % (path_of(LAT), W2N_EQ))
    else:
        raise ValueError(kind)
    body['DATA_CONFIG'] = dc
    header = ('# experiments_md 20261003_05 §5 item 146 part 2, W->L_40 (Waymo -> Lyft-40), TRAINING config: %s Everything '
              'else is the twin %s (the Waymo oracle O2\'s resolved config, 2 GPUs x 3, 7 epochs, with Lyft-40 val at rule G '
              'as DATA_CONFIG_TAR, so the in-run evaluation scores Lyft-40 val). FULLY RESOLVED, generated by '
              'analysis/make_item146_configs.py. Legal: source labels, unlabelled Lyft-40 TRAIN clouds (lattice, azimuth '
              'step, ground); no target label.\n' % (what, path_of()))
    return header, body


def render(hb=None):
    import textwrap
    import yaml
    header, body = hb if hb is not None else build()
    lines = []
    for line in header.rstrip('\n').split('\n'):
        lines += textwrap.wrap(line[2:], 116, initial_indent='# ', subsequent_indent='# ', break_on_hyphens=False) \
            if len(line) > 118 else [line]
    return '\n'.join(lines) + '\n' + yaml.safe_dump(body, sort_keys=False, default_flow_style=None, width=118)


def rows():
    out = [(t, c, j, e, s) for t, c, j, e, s, _ in CHECKS]
    for i, seed in enumerate(SEEDS):
        for stats in ('none', 'target'):
            out.append(('i146_%s_%s_s%d_%d' % (NAME, stats, seed, JOBS[i]), path_of(), JOBS[i], EPOCH, stats))
    return out


def rows2(lat_jobs, eq_jobs):
    """Part 2's scorings: the three checks, then each trained row as trained and under full AdaBN, on the twin
    (the same Lyft-40 val block and TRAIN statistics as O2's R2 rows), final epoch 7."""
    out = [(t, c, j, e, s) for t, c, j, e, s, _ in CHECKS]
    for kind, jobs in ((LAT, lat_jobs), (EQ, eq_jobs)):
        for seed, job in zip(SEEDS, jobs):
            for stats in ('none', 'target'):
                out.append(('i146p2_%s_%s_s%d_%d' % (kind, stats, seed, int(job)), path_of(), int(job), EPOCH, stats))
    return out


def outputs():
    return [(path_of(), render()), (path_of(LAT), render(build_part2(LAT))), (path_of(EQ), render(build_part2(EQ)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--rows', action='store_true')
    ap.add_argument('--rows2', nargs=4, type=int, metavar=('LAT666', 'LAT667', 'EQ666', 'EQ667'))
    a = ap.parse_args()
    if a.rows:
        for r in rows():
            print('%s %s %d %d %s' % r)
        return 0
    if a.rows2:
        for r in rows2(a.rows2[:2], a.rows2[2:]):
            print('%s %s %d %d %s' % r)
        return 0
    bad = 0
    for p, text in outputs():
        if a.check:
            same = os.path.exists(p) and open(p).read() == text
            print('%s %s' % ('same' if same else 'DIFFERS', p))
            bad += not same
            continue
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(p, 'w') as f:
            f.write(text)
        print(p)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
