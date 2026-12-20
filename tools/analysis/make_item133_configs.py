"""Configs and row tables of experiments_md 20261003_05 §5 item 133 (design fixed 2026-12-18 13:10 JST, before any number;
F at two seeds by this session's user, 2026-12-18): parts M and F. ANALYSIS (target labels train F and score every row).

M, the mirror test of the lattice cost (evaluation only). Item 47's 24 checkpoints (O, P = h^lat, L = h^eq, C1 = h^den x seeds
666 / 667 on KITTI, Waymo and PandaSet-64) scored on S'', the target's val thinned by h^eq's OWN training cut, with stats
`none` and `target` (full AdaBN on 1,000 strided frames of S'' TRAIN, eval-mode view, thinned the same way):
  - KITTI (part K): each row's item 42 eval config + DATA_CONFIG_TAR.EVAL_FACTOR_SWAP.RANGE_KEEP = L_K's
    TRAIN_FACTOR_SWAP.RANGE_KEEP, copied exactly (frame-seeded, kitti_factor_swap.apply_points).
  - Waymo (part W): every row is scored with centerpoint-sourceonly-waymo2waymo.yaml, so one twin serves all:
    DATA_CONFIG_TAR.LIDAR_INDICES [0] (L_W trained on the TOP LiDAR) + EVAL_FACTOR_SWAP.RANGE_KEEP at L_W's per-bin rates.
  - PandaSet-64 (part P): each row's item 42 eval config + DATA_CONFIG_TAR.RING_FOV_CUT (L's values) with APPLY_AT_EVAL +
    EVAL_FACTOR_SWAP.RANGE_KEEP at L's per-bin rates.
  L_W's and L's rates were computed when those rows started (HIST_DIST_ON_THE_FLY) and never logged; item 133 V recomputes them
  through train.py's calibration path (analysis/item133_voxel_stats.py, `rates` in /home/koyama/data/item133/V/{w,p}_L.json).
  sample_points_hist_based bins the horizontal radius in 50 bins of 1.5 m and clips beyond 75 m into the last one, which is
  what RANGE_KEEP does with EDGES 0, 1.5, ..., 75 (kitti_factor_swap.radius_bin: beyond the last edge -> the last bin).

F, KITTI trained and scored inside the camera's field of view. O, P_K, L_K and C1 (R3), each its item 42 training config +
FOV_POINTS_ONLY / ALLOW_FOV_POINTS_ONLY True in DATA_CONFIG and DATA_CONFIG_TAR. The KITTI loader thins the full scan before
the crop, so every row trains on its existing thinned clouds cut to the camera's field of view. Seeds 666 / 667, 1 GPU x 6,
152 epochs, as the KITTI rows.

    python analysis/make_item133_configs.py [--check]        # from ST3D/tools; --check: exit 1 if a file on disk differs
    python analysis/make_item133_configs.py --rows K|W|P     # "tag eval_cfg job epoch stats" per M row of a part
    python analysis/make_item133_configs.py --f_rows         # "name seed cfg tag run_name" per F training row
    python analysis/make_item133_configs.py --fr_rows        # the same per FR training row (R1's retraining, T05 item 133 FR)
    python analysis/make_item133_configs.py --fe_rows M|B    # "tag eval_cfg job epoch stats" per FE evaluation (T05 item 133 FE)
    python analysis/make_item133_configs.py --frv_rows A|D|P # the same per FR evaluation: A full AdaBN, D the R8 / R9 drop check,
                                                             # P cropped O at the evaluation-time pitches (item 133 FRP)
    python analysis/make_item133_configs.py --rule_a_json    # M's PandaSet-64 rows for analysis/pandaset_eval_protocols.py

Tests: tests/test_item133_configs.py.
"""
import argparse
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS / 'analysis'))
import make_item42_configs as m42  # noqa: E402

OUT_DIR = 'cfgs/da-ieee-access-analysis/item133'
RATES_DIR = Path('/home/koyama/data/item133/V')
L_K_TRAIN = m42._S2 + 'l-latcount.yaml'
L_P_TRAIN = 'cfgs/da-ieee-access/centerpoint-global-fovcut-recount-latcount-pandaset2nuscenes.yaml'
P_FOV_TRAIN = 'cfgs/da-ieee-access/centerpoint-global-fovcut-recount-pandaset2nuscenes.yaml'   # where RING_FOV_CUT is set
W_EVAL = 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo2waymo.yaml'
EDGES = [round(1.5 * k, 1) for k in range(51)]          # 0, 1.5, ..., 75.0 (50 bins; beyond 75 m -> the last bin)
STATS = ('none', 'target')
F_SEEDS = (666, 667, 668)   # 668 added 2026-12-18 ~19:20 JST (this session's user, on the paper session's request; T05 item 133)
F_ROWS = ('O', 'P', 'L', 'C1')


def flow(v):
    if isinstance(v, list):
        return '[' + ', '.join(flow(x) for x in v) + ']'
    if isinstance(v, bool):
        return 'True' if v else 'False'
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _yaml(path):
    import yaml
    return yaml.safe_load(open(TOOLS / path))


def kitti_range_keep():
    rk = _yaml(L_K_TRAIN)['DATA_CONFIG']['TRAIN_FACTOR_SWAP']['RANGE_KEEP']
    assert set(rk) == {'EDGES', 'RATE'} and len(rk['EDGES']) == len(rk['RATE']) + 1, rk
    return rk


def pandaset_fov_cut():
    c = _yaml(P_FOV_TRAIN)['DATA_CONFIG']['RING_FOV_CUT']
    assert set(c) == {'LABEL_CACHE', 'SPACING_DEG', 'TARGET_FOV_DEG'}, c
    return c


def rates(part, rates_dir=RATES_DIR):
    """L_W's (part W) or L's (part P) per-bin keep rates, recomputed by item 133 V; None if V has not written them yet."""
    f = Path(rates_dir) / ('%s_L.json' % {'W': 'w', 'P': 'p'}[part])
    if not f.exists():
        return None
    r = json.load(open(f))['rates']
    assert r['bins'] == 50 and abs(r['max_dist'] - 75.0) < 1e-9 and r['in_grid'], r
    rate = [round(float(x), 6) for x in r['rate']]
    assert all(0.0 <= x <= 1.0 for x in rate), rate
    return rate


# ---- M ------------------------------------------------------------------------------------------------------------------
def m_twin_path(part, row):
    if part == 'W':
        return '%s/centerpoint-item133-m-waymo-on-heq-cut.yaml' % OUT_DIR
    return '%s/centerpoint-item133-m-%s-%s-on-heq-cut.yaml' % (OUT_DIR, {'K': 'kitti', 'P': 'pandaset'}[part], row.lower())


def m_written_twins():
    """(part, row, base eval config) of every M twin: KITTI and PandaSet O / P / L / C1, and the one Waymo twin."""
    out, seen = [], set()
    for part, row, seed, _, _, cfg, _ in m42.ROWS:
        if part not in ('K', 'W', 'P') or row not in ('O', 'P', 'L', 'C1') or seed != 666:
            continue
        key = m_twin_path(part, row)
        if key not in seen:
            seen.add(key)
            out.append((part, row, W_EVAL if part == 'W' else cfg))
    return out


def _m_rows():
    out = []
    for part, row, seed, job, epoch, _, train_cfg in m42.ROWS:
        if part not in ('K', 'W', 'P') or row not in ('O', 'P', 'L', 'C1'):
            continue
        for stats in STATS:
            out.append((part, row, seed, job, epoch, stats, m_twin_path(part, row), train_cfg))
    smoke = ('K', 'L', 666, 32289, 152, 'none')   # procedure check 2 (42a': 66.89), goes first
    out.sort(key=lambda r: r[:6] != smoke)
    return out


# part, row, seed, training job, final epoch, stats, eval config, training config
M_ROWS = _m_rows()


def m_tag(part, row, seed, job, stats):
    return 'i133M%s_%s_%s_s%d_%d' % (part, row, stats, seed, job)


def m_result_pkl(part, row, seed, job, epoch, stats, cfg):
    """Where adabn_eval.py (--extra_tag tag --eval_tag tag) writes result.pkl for a row."""
    group, stem, t = '/'.join(cfg.split('/')[1:-1]), Path(cfg).stem, m_tag(part, row, seed, job, stats)
    return REPO / 'output' / group / stem / t / 'eval' / ('epoch_%d' % epoch) / t / 'result.pkl'


HEADER_M = """\
# EVAL-ONLY twin for experiments_md 20261003_05 §5 item 133 M (design fixed 2026-12-18 13:10 JST, before any number): the
# {what} scored on S'', the target's val thinned by h^eq's OWN training cut ({cut}), with and without full AdaBN on S'' TRAIN
# clouds (adabn_eval.py --stats target reads this DATA_CONFIG_TAR's train split in the eval-mode view, so the statistics clouds
# are thinned the same way). Base: the row's item 42 eval config, unchanged.
# Written by analysis/make_item133_configs.py; do not edit by hand. ANALYSIS (target labels score only).
"""


def render_m(part, row, base, rates_dir=RATES_DIR):
    if part == 'K':
        rk = kitti_range_keep()
        body = ('DATA_CONFIG_TAR:\n    EVAL_FACTOR_SWAP:\n        RANGE_KEEP:\n            EDGES: %s\n            RATE: %s\n'
                % (flow(rk['EDGES']), flow(rk['RATE'])))
        what, cut = 'KITTI %s row' % row, "L_K's TRAIN_FACTOR_SWAP RANGE_KEEP, copied exactly; frame-seeded draws"
    else:
        rate = rates(part, rates_dir)
        if rate is None:
            return None
        rk = '        RANGE_KEEP:\n            EDGES: %s\n            RATE: %s\n' % (flow(EDGES), flow(rate))
        if part == 'W':
            body = 'DATA_CONFIG_TAR:\n    LIDAR_INDICES: [0]\n    EVAL_FACTOR_SWAP:\n' + rk
            what, cut = ('Waymo rows (one twin for all)',
                         "TOP LiDAR only and L_W's per-bin rates, recomputed by item 133 V; frame-seeded draws")
        else:
            fc = pandaset_fov_cut()
            body = ('DATA_CONFIG_TAR:\n    RING_FOV_CUT:\n' + ''.join('        %s: %s\n' % (k, flow(v)) for k, v in fc.items())
                    + '        APPLY_AT_EVAL: True\n    EVAL_FACTOR_SWAP:\n' + rk)
            what, cut = ('PandaSet-64 %s row' % row,
                         "L's RING_FOV_CUT and per-bin rates, recomputed by item 133 V; frame-seeded draws")
    return HEADER_M.format(what=what, cut=cut) + '_BASE_CONFIG_: %s\n' % base + body


# ---- F ------------------------------------------------------------------------------------------------------------------
def f_train_cfg(row):
    return [r[6] for r in m42.ROWS if r[0] == 'K' and r[1] == row and r[2] == 666][0]


def f_cfg_path(row):
    return '%s/centerpoint-item133-f-kitti-fovcrop-%s.yaml' % (OUT_DIR, row.lower())


F_ROW_TABLE = [(row, seed, f_cfg_path(row), 'i133F_%s_s%d' % (row, seed), 'item133-f-kitti-fovcrop-%s-s%d' % (row.lower(), seed))
               for seed in F_SEEDS for row in F_ROWS]

HEADER_F = """\
# experiments_md 20261003_05 §5 item 133 F (design fixed 2026-12-18 13:10 JST, before any number): the KITTI {row} row of the
# lattice / density swaps, trained and scored inside the camera's field of view. The base is the row's training config
# (item 42's table), unchanged; only the crop is added, to the training and the evaluation blocks. kitti_dataset.py applies
# TRAIN_FACTOR_SWAP to the full scan before the crop, so the row trains on its existing thinned clouds cut to the camera FOV.
# Written by analysis/make_item133_configs.py; do not edit by hand. ANALYSIS (KITTI TRAIN labels).
"""


def render_f(row):
    crop = '    FOV_POINTS_ONLY: True\n    ALLOW_FOV_POINTS_ONLY: True\n'
    return (HEADER_F.format(row=row) + '_BASE_CONFIG_: %s\n' % f_train_cfg(row) + 'DATA_CONFIG:\n' + crop
            + 'DATA_CONFIG_TAR:\n' + crop)


# ---- FR: R1's retraining on cropped KITTI clouds (T05 item 133 FR, design fixed 2026-12-19 14:20 JST, before any run;
# this session's user: 24 runs, every row at two seeds, the in-box row R8 added) -----------------------------------------
_S2 = 'cfgs/da-ieee-access-analysis/factorswap-s2/centerpoint-factorswap-s2-'
_I72 = 'cfgs/da-ieee-access-analysis/item72/centerpoint-item72-kitti-'
_I83 = 'cfgs/da-ieee-access-analysis/item83/centerpoint-item83-kitti-'
# row -> full-cloud training config, in the submission order the paper session asked for (box scale first)
FR_BASE = {
    'R6': _S2 + 'r6-labelsize.yaml',
    'OI': _I72 + 'oracle-xyzi.yaml',
    'I': _I72 + 'imap.yaml',
    'R5': _S2 + 'r5-pitch.yaml',
    'R7': _S2 + 'r7-labelrange.yaml',
    'R11': _S2 + 'r11-reflection.yaml',
    'R9': _S2 + 'r9-bg050.yaml',
    'R8': _S2 + 'r8-fg050.yaml',
    'OLN': _I83 + 'o-ln.yaml',
    'PLN': _I83 + 'p-ln.yaml',
    'LLN': _I83 + 'l-ln.yaml',
    'C1LN': _I83 + 'c1-ln.yaml',
}
FR_ROWS = tuple(FR_BASE)
FR_SEEDS = (666, 667)
FR_REGION = ('R8', 'R9')                                   # box-region thinning, acts on the cropped cloud
FR_LN_DATA = {'OLN': 'O', 'PLN': 'P', 'LLN': 'L', 'C1LN': 'C1'}   # LN row -> the F row whose data it trains on


def fr_cfg_path(row):
    return '%s/centerpoint-item133-fr-kitti-fovcrop-%s.yaml' % (OUT_DIR, row.lower())


# row, seed, config, W&B extra tag, run name; in FR_BASE's order, both seeds of a row together: R6 666, R6 667, OI 666, ...
FR_ROW_TABLE = [(row, seed, fr_cfg_path(row), 'i133FR_%s_s%d' % (row, seed), 'item133-fr-kitti-fovcrop-%s-s%d' % (row.lower(), seed))
                for row in FR_ROWS for seed in FR_SEEDS]

HEADER_FR = """\
# experiments_md 20261003_05 §5 item 133 FR (design fixed 2026-12-19 14:20 JST, before any run): R1's retraining of KITTI's
# {row} row inside the camera's field of view. The base is the row's full-cloud training config, unchanged; only the crop is
# added, to the training and the evaluation blocks, as F. kitti_dataset.py applies point swaps to the full scan before the crop,
# box and label swaps after it, and the box-region thinning (REGION_THIN) to the cropped cloud.
# Written by analysis/make_item133_configs.py; do not edit by hand. ANALYSIS (KITTI TRAIN labels).
"""


def render_fr(row):
    crop = '    FOV_POINTS_ONLY: True\n    ALLOW_FOV_POINTS_ONLY: True\n'
    return (HEADER_FR.format(row=row) + '_BASE_CONFIG_: %s\n' % FR_BASE[row] + 'DATA_CONFIG:\n' + crop
            + 'DATA_CONFIG_TAR:\n' + crop)


# ---- FE: the evaluation-only items on F's cropped checkpoints (T05 item 133 FE, design fixed 2026-12-19 14:55 JST, before any
# number). (d) M's KITTI cut and (e) item 47's KITTI cut, each added to F's config: the KITTI loader applies EVAL_FACTOR_SWAP to
# the full scan before the crop, the order F trained in. ------------------------------------------------------------------
# F's training jobs, (row, seed) -> job (T05 item 133 F's results table)
F_JOBS = {('O', 666): 40943, ('P', 666): 40944, ('L', 666): 40945, ('C1', 666): 40946,
          ('O', 667): 40947, ('P', 667): 40948, ('L', 667): 40949, ('C1', 667): 40950,
          ('O', 668): 41023, ('P', 668): 41024, ('L', 668): 41025, ('C1', 668): 41026}
FE_PARTS = {'M': 'on-heq-cut', 'B': 'on-nuscenes-lattice'}
FE_CHECK = ('O', 666, 'none')   # procedure check 2: F's O seed 666 on F's own config, against its logged 84.30; goes first


def fe_twin_path(part, row):
    return '%s/centerpoint-item133-fe-kitti-fovcrop-%s-%s.yaml' % (OUT_DIR, row.lower(), FE_PARTS[part])


def fe_tag(part, row, seed, job, stats):
    return 'i133FE%s_%s_%s_s%d_%d' % (part, row, stats, seed, job)


def fe_rows(part):
    """(tag, eval config, training job, epoch, stats) per FE evaluation of a part; part M starts with procedure check 2."""
    out = []
    if part == 'M':
        row, seed, stats = FE_CHECK
        job = F_JOBS[(row, seed)]
        out.append(('i133FEchk_%s_%s_s%d_%d' % (row, stats, seed, job), f_cfg_path(row), job, 152, stats))
    for seed in F_SEEDS:
        for row in F_ROWS:
            for stats in STATS:
                job = F_JOBS[(row, seed)]
                out.append((fe_tag(part, row, seed, job, stats), fe_twin_path(part, row), job, 152, stats))
    return out


HEADER_FE = """\
# EVAL-ONLY twin for experiments_md 20261003_05 §5 item 133 FE (design fixed 2026-12-19 14:55 JST, before any number): F's
# cropped KITTI {row} row scored on {what}, with and without full AdaBN on the same clouds of the TRAIN split (adabn_eval.py
# --stats target reads this DATA_CONFIG_TAR's train split in the eval-mode view). Base: the row's F config, unchanged; the
# KITTI loader applies EVAL_FACTOR_SWAP to the full scan before the crop, the order F trained in.
# Written by analysis/make_item133_configs.py; do not edit by hand. ANALYSIS (target labels score only).
"""


def render_fe(part, row):
    if part == 'M':
        rk = kitti_range_keep()
        body = ('DATA_CONFIG_TAR:\n    EVAL_FACTOR_SWAP:\n        RANGE_KEEP:\n            EDGES: %s\n            RATE: %s\n'
                % (flow(rk['EDGES']), flow(rk['RATE'])))
        what = "S'', val thinned by L_K's TRAIN_FACTOR_SWAP RANGE_KEEP (M's KITTI cut, copied exactly), then cropped"
    else:
        import make_item47_configs as m47
        arm = m47.kitti_cut()['RING_THIN']
        body = ('DATA_CONFIG_TAR:\n    EVAL_FACTOR_SWAP:\n        RING_THIN: {MODE: %s, SPACING_DEG: %s, AZ_RES_DEG: %s}\n'
                % (arm['MODE'], flow(arm['SPACING_DEG']), flow(arm['AZ_RES_DEG'])))
        what = "S', val thinned to nuScenes' lattice by P_K's RING_THIN pattern (item 47's KITTI cut, copied exactly), then cropped"
    return HEADER_FE.format(row=row, what=what) + '_BASE_CONFIG_: %s\n' % f_cfg_path(row) + body


# ---- FRV: the evaluations of FR's checkpoints (T05 item 133 FR: "full AdaBN for every FR row" and Appendix A's drop rule for
# R8 / R9, fixed 2026-12-19 14:20 JST; procedure fixed 2026-12-20 before any of these numbers). --------------------------------
# FR's training jobs, (row, seed) -> job (T05 item 133 FR's submission log)
FR_JOBS = {('R6', 666): 41197, ('R6', 667): 41198, ('OI', 666): 41199, ('OI', 667): 41200,
           ('I', 666): 41201, ('I', 667): 41202, ('R5', 666): 41203, ('R5', 667): 41204,
           ('R7', 666): 41205, ('R7', 667): 41206, ('R11', 666): 41209, ('R11', 667): 41211,
           ('R9', 666): 41212, ('R9', 667): 41213, ('R8', 666): 41298, ('R8', 667): 41321,
           ('OLN', 666): 41323, ('OLN', 667): 41326, ('PLN', 666): 41330, ('PLN', 667): 41331,
           ('LLN', 666): 41339, ('LLN', 667): 41341, ('C1LN', 666): 41350, ('C1LN', 667): 41351}
# AdaBN re-estimates BatchNorm statistics; the LN rows replace every BatchNorm (NORM_SWAP), so AdaBN has nothing to act on
# there (adabn_utils.reestimate_bn refuses a model without BatchNorm) and their in-run value is their only value.
FR_BN_ROWS = tuple(r for r in FR_ROWS if r not in FR_LN_DATA)
# Appendix A's drop rule: R8 / R9 and cropped O, each scored on validation clouds cut the way the row trained (item 81a's
# procedure: EVAL_OSENS2 with the row's own REGION_THIN arm and box margin), on one twin of F's cropped O config.
FRCUT = {'bg': 'R9', 'fg': 'R8'}
FRCUT_CHECK = ('O', 666)   # procedure check: F's O seed 666 `none` on F's own config, against its logged 84.3041; goes first


def frcut_arm(cut):
    swap = _yaml(FR_BASE[FRCUT[cut]])['DATA_CONFIG']['TRAIN_FACTOR_SWAP']
    return swap['REGION_THIN'], swap['BOX_MARGIN']


def frcut_twin_path(cut):
    return '%s/centerpoint-item133-frcut-kitti-fovcrop-o-%s%03d.yaml' % (OUT_DIR, cut, round(100 * frcut_arm(cut)[0]['KEEP']))


# IV-D's pitch reliance of the cropped oracle (T05 item 133 FRP, asked by the paper session 2026-12-20): F's cropped O seed 666
# scored unperturbed and at the evaluation-time pitches of OSENS-2's KITTI column (tab:sens). Each twin's EVAL_OSENS2 block is
# copied from OSENS-2's full-cloud KITTI twin. KittiDataset.__getitem__ crops to the camera FOV with the unrotated calibration
# before prepare_data rotates the kept points, so every pitch scores the same points.
FRPITCH = ('m2', 'm1', 'p1', 'p2')
FRPITCH_ROW = ('O', 666)   # the column it replaces has one oracle seed (26843)
OSENS2_KITTI = 'cfgs/da-ieee-access-analysis/osens2/centerpoint-sourceonly-kitti2kitti-noros-zshift-osens2-pitch%s.yaml'


def frpitch_arm(p):
    return _yaml(OSENS2_KITTI % p)['DATA_CONFIG_TAR']['EVAL_OSENS2']


def frpitch_twin_path(p):
    return '%s/centerpoint-item133-frpitch-kitti-fovcrop-o-pitch%s.yaml' % (OUT_DIR, p)


def frv_rows(part):
    """(tag, eval config, training job, epoch, stats) per FR evaluation. A: full AdaBN of every BatchNorm FR row. D: the drop
    check, procedure check first, then per seed O and R9 on the background cut, O and R8 on the in-box cut. P: F's cropped O
    seed 666, unperturbed (the procedure check, first), then at each evaluation-time pitch."""
    out = []
    if part == 'P':
        row, seed = FRPITCH_ROW
        job = F_JOBS[(row, seed)]
        out.append(('i133FRPchk_%s_none_s%d_%d' % (row, seed, job), f_cfg_path(row), job, 152, 'none'))
        for p in FRPITCH:
            out.append(('i133FRP%s_%s_none_s%d_%d' % (p, row, seed, job), frpitch_twin_path(p), job, 152, 'none'))
        return out
    if part == 'A':
        for row in FR_BN_ROWS:
            for seed in FR_SEEDS:
                job = FR_JOBS[(row, seed)]
                out.append(('i133FRA_%s_target_s%d_%d' % (row, seed, job), fr_cfg_path(row), job, 152, 'target'))
        return out
    row, seed = FRCUT_CHECK
    job = F_JOBS[(row, seed)]
    out.append(('i133FRDchk_%s_none_s%d_%d' % (row, seed, job), f_cfg_path(row), job, 152, 'none'))
    for seed in FR_SEEDS:
        for cut, r in FRCUT.items():
            for name, job in (('O', F_JOBS[('O', seed)]), (r, FR_JOBS[(r, seed)])):
                out.append(('i133FRD%s_%s_none_s%d_%d' % (cut, name, seed, job), frcut_twin_path(cut), job, 152, 'none'))
    return out


HEADER_FRCUT = """\
# EVAL-ONLY twin for experiments_md 20261003_05 §5 item 133 FR, Appendix A's drop rule for {row} (fixed 2026-12-19 14:20 JST,
# before any FR run): F's cropped KITTI O config, its validation clouds cut the way {row} trained. EVAL_OSENS2 applies the
# row's own REGION_THIN arm and box margin to the cropped evaluation cloud (item 81a's procedure). Cropped O and {row} are both
# scored on it; {row} - O >= 2 at a seed drops the row at that seed.
# Written by analysis/make_item133_configs.py; do not edit by hand. ANALYSIS (target labels score only).
"""


def render_frcut(cut):
    arm, margin = frcut_arm(cut)
    body = ('DATA_CONFIG_TAR:\n    EVAL_OSENS2:\n        REGION_THIN: {SIDE: %s, KEEP: %s}\n        BOX_MARGIN: %s\n'
            % (arm['SIDE'], flow(arm['KEEP']), flow(margin)))
    return HEADER_FRCUT.format(row=FRCUT[cut]) + '_BASE_CONFIG_: %s\n' % f_cfg_path('O') + body


HEADER_FRPITCH = """\
# EVAL-ONLY twin for experiments_md 20261003_05 §5 item 133 FRP (IV-D's pitch reliance of the cropped oracle): F's cropped
# KITTI O config, its evaluation cloud rotated by {deg} deg about the sensor's lateral axis. The EVAL_OSENS2 block is copied
# from OSENS-2's full-cloud KITTI twin:
#   {src}
# The crop (unrotated calibration) comes first, in KittiDataset.__getitem__; prepare_data then rotates the kept points. GT
# boxes and predictions stay in the original frame.
# Written by analysis/make_item133_configs.py; do not edit by hand. ANALYSIS (target labels score only).
"""


def render_frpitch(p):
    arm = frpitch_arm(p)
    body = 'DATA_CONFIG_TAR:\n    EVAL_OSENS2:\n' + ''.join('        %s: %s\n' % (k, flow(arm[k])) for k in arm)
    return (HEADER_FRPITCH.format(deg=flow(arm['PITCH_DEG']), src=Path(OSENS2_KITTI % p).name)
            + '_BASE_CONFIG_: %s\n' % f_cfg_path('O') + body)


def all_files(rates_dir=RATES_DIR):
    out = [(f_cfg_path(row), render_f(row)) for row in F_ROWS]
    out += [(fr_cfg_path(row), render_fr(row)) for row in FR_ROWS]
    out += [(frcut_twin_path(cut), render_frcut(cut)) for cut in FRCUT]
    out += [(frpitch_twin_path(p), render_frpitch(p)) for p in FRPITCH]
    out += [(fe_twin_path(part, row), render_fe(part, row)) for part in FE_PARTS for row in F_ROWS]
    for part, row, base in m_written_twins():
        text = render_m(part, row, base, rates_dir)
        if text is not None:
            out.append((m_twin_path(part, row), text))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true')
    p.add_argument('--rows', choices=['K', 'W', 'P'])
    p.add_argument('--f_rows', action='store_true')
    p.add_argument('--fr_rows', action='store_true')
    p.add_argument('--fe_rows', choices=sorted(FE_PARTS))
    p.add_argument('--frv_rows', choices=['A', 'D', 'P'])
    p.add_argument('--rule_a_json', action='store_true')
    args = p.parse_args()
    if args.rows:
        for part, row, seed, job, epoch, stats, cfg, _ in M_ROWS:
            if part == args.rows:
                print(m_tag(part, row, seed, job, stats), cfg, job, epoch, stats)
        return
    if args.f_rows:
        for row in F_ROW_TABLE:
            print(*[str(x) for x in row])
        return
    if args.fr_rows:
        for row in FR_ROW_TABLE:
            print(*[str(x) for x in row])
        return
    if args.fe_rows:
        for row in fe_rows(args.fe_rows):
            print(*[str(x) for x in row])
        return
    if args.frv_rows:
        for row in frv_rows(args.frv_rows):
            print(*[str(x) for x in row])
        return
    if args.rule_a_json:   # [label, result.pkl, device 0 = spin, cone False] as analysis/pandaset_eval_protocols.py reads
        print(json.dumps([['%s %s %s s%d (job %d)' % (part, row, stats, seed, job),
                           str(m_result_pkl(part, row, seed, job, epoch, stats, cfg)), 0, False]
                          for part, row, seed, job, epoch, stats, cfg, _ in M_ROWS if part == 'P'], indent=1))
        return
    bad = 0
    for rel, text in all_files():
        path = TOOLS / rel
        if args.check:
            same = path.exists() and path.read_text() == text
            print('%s %s' % ('up to date:' if same else 'DIFFERS:', path))
            bad += not same
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print('wrote', path)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
