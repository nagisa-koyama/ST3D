"""S3a factor-swap operators for P1 (experiments_md episodes/20261116_01 §8.9 stage S3a; rules §4, §7, §8.7).

Each operator moves ONE factor of a PandaSet sensor's frames to the other sensor's value. It returns a keep mask or a
transform of the intensity, never a new cloud, and it never sees a label: `PandasetSeg.load` moves the points and the
labels by the index this module returns, in the same function (§4). Two config keys, both absent by default:

  DATA.FACTOR_SWAP   the TRAINING set of an arm (term_k: retrain with factor k at the source's value);
  DATA.EVAL_PERTURB  the VAL set, by the same operator (the reliance form, §8.7 item 2: the unperturbed oracle scored
                     on val perturbed by the factor).

`tools/train_seg.py` hands either to `PandasetSeg` as its FACTOR_OPS. Without them every sample is today's.

Operators, applied in this fixed order whatever the order of the keys:

  RING       {MODE: pattern | fov_cut, LABEL_CACHE, SPACING_DEG, AZ_RES_DEG, TARGET_FOV_DEG}: keep mask on the recorded
             Pandar64 scan by its laser channels, read from detection's per-frame label cache. The rule is detection's own
             code (pcdet/datasets/pandaset/pandaset_rings.py, loaded by path, never copied). `pattern` = RING_PATTERN:
             the channels nearest a vertical lattice of SPACING_DEG inside TARGET_FOV_DEG, one point per channel per
             azimuth bin of AZ_RES_DEG (null keeps every point of the kept channels), both phases drawn per frame.
             `fov_cut` = RING_FOV_CUT, the control's half: only the channels outside the target's vertical field of view
             go (no AZ_RES_DEG). Pandar64 (device 0) recorded frames only, never with RENDER. Arms n1 / n1d
             (episodes/20261227_02).
  CONE       {FOV_DEG, HEADING_DEG}: keep mask, the evaluation's cone (engine.cone_mask, about the sensor's xy origin,
             SHIFT_COOR's xy removed). FOV_DEG >= 360 keeps every point: the identity (engine.cone_mask itself also
             requires x > 0, so at 360 it would keep only the front half). Arm a3.
  DENSITY    {RATES: <json>}: keep mask. A point in planar range bin b is kept with probability rate[b], the bins and
             the rule of detection's `DataProcessor.sample_points_hist_based` (uniform bins on [0, MAX_DIST), points
             beyond in the last bin). The rates are min(1, detection's `per_bin_sample_rate`) of the in-cone
             points-per-frame histograms of the two TRAIN splits (tools/analysis/pcseg_factor_tables.py). Arm a1.
  INTENSITY  {TABLE: <npz>}: transform of the intensity. Per range ring, x -> F_to^-1(F_from(x)), detection's
             `DataProcessor.map_intensity_to_reference` with its tables' format; integer intensities are dequantised
             over one step first. Arms a2 / a4.
  DETECTION  {<one arm of detection's TRAIN_FACTOR_SWAP>}: detection's own function on the same cloud, with the config
             block and the frame key of detection's PandaSet rows, so the kept points are those rows'. RANGE_KEEP,
             LATTICE_THIN, LATTICE_COUNT (lattice_swap.py) and REFLECTION_DROP (reflection_drop.py) keep a subset,
             INTENSITY_MAP (intensity_swap.py) maps the intensity, PITCH_DEG (waymo_factor_swap.py) moves the points
             (`move`, and `move_boxes` for a loader with boxes). Alone, or RANGE_KEEP after RING fov_cut (detection's
             density row on Pandar64). Rows of nuScenes' values, episodes/20261230_01.

Draws (RING's two phases, DENSITY's keep draw, INTENSITY's dequantisation) come from `key_seed(frame_key, salt)` and are taken over the
frame's FULL point count, then indexed by the points still kept, so a frame gets the same cloud in every epoch and
worker, and one operator's draw does not depend on another's mask. The arm is a fixed counterfactual dataset, not an
augmentation. numpy's global RNG is never used.

  REDRAW     True: RING `pattern` and DENSITY draw anew at every load, as detection's loader does (episodes/20261227_02 §10).
             The caller passes a number per load (`draw`), which joins the salt; the dataset takes it from the sample's
             augmentation seed. Training sets of recorded frames only; no other operator may stand beside it. Absent: the
             fixed draws above, bit for bit.

Files carry the device they apply to; a file for the other sensor raises. PandaSet's sensors are device ints (0, 1);
the nuScenes and SemanticKITTI loaders (pair P2, episodes/20261128_01) pass a sensor NAME instead ('nuscenes',
'semantickitti') and accept INTENSITY only, from a table that carries `from_sensor` / `to_sensor`.

Waymo's TOP LiDAR (sensor 'waymo_top', the swaps of N->W; experiments_md episodes/20261231_05) takes three operators:
  RING       {MODE: pattern, TOP_CALIB, SPACING_DEG, AZ_RES_DEG}: detection's RING_PATTERN on a Waymo cloud, by detection's own
             functions (pcdet/datasets/waymo/waymo_rings.py): the laser rows come from the STORED order of the whole TOP block,
             no-label-zone points included, so the reader passes that block (`stored`) beside the points it kept.
  DENSITY    as above, from a rate file with `apply_to_sensor`; it carries both the same-count control and nuScenes' density.
  INTENSITY  as above, from a table with `from_sensor`.
"""
import functools
import hashlib
import json
import os

import numpy as np

from .engine import cone_mask

ORDER = ('RING', 'CONE', 'DENSITY', 'INTENSITY', 'DETECTION')
SALTS = {'RING': 'factor_ops/ring', 'DENSITY': 'factor_ops/density', 'INTENSITY': 'factor_ops/intensity'}
DEVICE_NAMES = {0: 'Pandar64', 1: 'PandarGT'}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _key_seed(key, salt):
    from .pandaset_seg import key_seed
    return key_seed(key, salt)


# --- label-free reader (the measurement scripts read no annotation) ------------------------------------------------

def points_from_lidar(lidar, device, pose):
    """read_frame's points from an already loaded lidar DataFrame, without the semseg file.
    Returns (points [N, 4] float32, keep [N] indices into the stored frame)."""
    from .pandaset_seg import _ego_from_world
    d = lidar['d'].to_numpy()
    keep = np.arange(len(lidar)) if device == -1 else np.flatnonzero(d == device)
    xyz = lidar[['x', 'y', 'z']].to_numpy()[keep]
    intensity = lidar['i'].to_numpy()[keep] / 255
    ego = _ego_from_world(xyz, pose)
    return np.concatenate([ego, intensity[:, None]], axis=1).astype(np.float32), keep


def read_points(root, seq, frame, device, pose):
    """The points of `pandaset_seg.read_frame`, label-free (tests/test_pcseg_factor_ops.py: identical)."""
    import pandas as pd
    return points_from_lidar(pd.read_pickle(os.path.join(root, seq, 'lidar', '%02d.pkl.gz' % frame)), device, pose)


# --- pure operator functions (tested against the detection functions on the same inputs and draws) ---------------

def planar_range(coord, shift):
    """Planar range about the sensor's xy origin, float32 like detection's `np.linalg.norm(points[:, 0:2])`."""
    return np.linalg.norm(coord[:, :2] - np.asarray(shift, dtype=coord.dtype)[:2], axis=1)


def range_bins(r, max_dist, num_bins):
    """Detection's sample_points_hist_based binning, verbatim, then clipped so a bin is never out of [0, num_bins)."""
    b = np.floor(np.clip(r, 0, max_dist - 0.0001) / max_dist * num_bins).astype(np.int32)
    return np.clip(b, 0, num_bins - 1)


def density_keep(r, max_dist, rate, u):
    """Keep mask: u (uniform [0, 1), one per point) < rate of the point's range bin."""
    rate = np.asarray(rate, dtype=np.float64)
    return u < rate[range_bins(r, max_dist, len(rate))]


def cone_keep(coord, shift, fov_deg, heading_deg=0.0):
    """The evaluation's cone (engine.evaluate: cone_mask(origin_coord[:, :2] - float32 shift[:2], fov, heading)),
    except that FOV_DEG >= 360 keeps every point."""
    if float(fov_deg) >= 360.0:
        return np.ones(len(coord), dtype=bool)
    return cone_mask(coord[:, :2] - np.asarray(shift, dtype=np.float32)[:2], float(fov_deg), float(heading_deg))


def map_intensity(v, r, tables, u=None):
    """Detection's map_intensity_to_reference on intensities v [N] at planar ranges r [N], with the dequantisation
    draw u [N] (uniform on [-from_step / 2, from_step / 2)) given explicitly. Returns float64."""
    edges, from_q, to_q = tables['edges'], tables['from_q'], tables['to_q']
    levels = np.linspace(0.0, 1.0, from_q.shape[1])
    ring = np.clip(np.searchsorted(edges, r, side='right') - 1, 0, len(edges) - 2)
    v = np.asarray(v, dtype=np.float64)
    if tables['from_step'] > 0:
        if u is None or len(u) != len(v):
            raise ValueError('a dequantisation draw per point is needed (from_step %g)' % tables['from_step'])
        v = np.clip(v + u, 0.0, 1.0)
    out = np.empty_like(v)
    for k in np.unique(ring):
        m = ring == k
        xs = np.maximum.accumulate(from_q[k]) + np.arange(len(levels)) * 1e-12
        out[m] = np.interp(np.interp(v[m], xs, levels), levels, to_q[k])
    return out


RINGS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          'pcdet/datasets/pandaset/pandaset_rings.py')


@functools.lru_cache(maxsize=1)
def rings_module():
    """Detection's pandaset_rings.py, loaded by path: read only, without importing the pcdet package."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('pcseg_factor_pandaset_rings', RINGS_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pandaset_ego(coord, shift):
    """load()'s shifted normative coordinates back in PandaSet's ego axes (x right, y forward, z up), float64: the frame
    pandaset_rings.py works in. The inverse of pandaset_seg._ego_from_world's axis swap and of SHIFT_COOR."""
    q = np.asarray(coord, dtype=np.float64)[:, :3] - np.asarray(shift, dtype=np.float64)
    return np.stack([-q[:, 1], q[:, 0], q[:, 2]], axis=1)


# --- magnitudes from histograms (the derivations of tools/analysis/pcseg_factor_tables.py) -------------------------

def density_rates_from_histograms(rho_apply, rho_reference, min_fraction=0.01):
    """min(1, detection's DataProcessor.per_bin_sample_rate), with the sensor being thinned in detection's `src` slot
    and the reference sensor in its `tgt` slot. Under-populated bins (below min_fraction of either side's mean bin)
    keep rate 1, as there."""
    from types import SimpleNamespace
    from pcdet.datasets.processor.data_processor import DataProcessor
    stub = SimpleNamespace(hist_dist_src=np.asarray(rho_apply, dtype=np.float64),
                           hist_dist_tgt=np.asarray(rho_reference, dtype=np.float64),
                           hist_fg_src=None, hist_fg_tgt=None, hist_bg_src=None, hist_bg_tgt=None)
    rate = DataProcessor.per_bin_sample_rate(stub, {'MIN_HIST_BIN_FRACTION': float(min_fraction)})
    return np.minimum(rate, 1.0)


def intensity_tables_from_histograms(hist_from, hist_to, min_points=2000):
    """Detection's table construction (tools/analysis/intensity_testtime_tables.py main()): per ring, quantiles of the
    `from` sensor (mapped) and of the `to` sensor (reference); a ring with < min_points on either side takes the
    all-range quantiles. hist_* are (rings, NUM_LEVELS) counts of dequantised intensity.
    Returns (from_q, to_q, own) with own[k] True where ring k has its own map."""
    from pcdet.datasets.intensity_calibration import quantiles
    hist_from, hist_to = np.asarray(hist_from, np.float64), np.asarray(hist_to, np.float64)
    f_all, t_all = hist_from.sum(axis=0), hist_to.sum(axis=0)
    from_q, to_q, own = [], [], []
    for k in range(len(hist_from)):
        o = hist_to[k].sum() >= min_points and hist_from[k].sum() >= min_points
        from_q.append(quantiles(hist_from[k] if o else f_all))
        to_q.append(quantiles(hist_to[k] if o else t_all))
        own.append(bool(o))
    return np.array(from_q), np.array(to_q), np.array(own)


# --- the operators ----------------------------------------------------------------------------------------------------

class _Ring:
    MODES = {'pattern': {'MODE', 'LABEL_CACHE', 'SPACING_DEG', 'AZ_RES_DEG', 'TARGET_FOV_DEG'},
             'fov_cut': {'MODE', 'LABEL_CACHE', 'SPACING_DEG', 'TARGET_FOV_DEG'}}

    def __init__(self, spec, device, shift):
        spec = dict(spec)
        self.mode = spec.get('MODE')
        if self.mode not in self.MODES or set(spec) != self.MODES[self.mode]:
            raise ValueError('RING: MODE %r with keys %s; expected one of %s' % (self.mode, sorted(spec), self.MODES))
        if device != 0:
            raise ValueError('RING thins Pandar64 (device 0) by its laser channels; the dataset reads device %s' % device)
        self.cache = str(spec['LABEL_CACHE'])
        self.cfg = {k: spec[k] for k in ('SPACING_DEG', 'AZ_RES_DEG', 'TARGET_FOV_DEG') if k in spec}
        self.shift = shift
        self.sha = sha256_file(RINGS_FILE)

    def keep(self, coord, intensity, key, n0, idx, tag=''):
        rings = rings_module()
        if len(idx) != n0:
            raise ValueError('%s: RING must act first, on the whole recorded frame' % key)
        seq, frame = key.split('/')
        labels = rings.load_cached_labels(self.cache, seq, int(frame), n0)     # raises on another cloud's length
        if self.mode == 'fov_cut':
            return np.isin(labels, rings.channels_in_fov(self.cfg['TARGET_FOV_DEG'], self.cfg['SPACING_DEG']))
        rng = np.random.default_rng(_key_seed(key, SALTS['RING'] + tag))
        return rings.ring_pattern_points(pandaset_ego(coord, self.shift), labels, self.cfg, rng)

    def describe(self):
        return 'RING %s %s, labels %s, %s (sha256 %s)' % (self.mode, self.cfg, self.cache, os.path.basename(RINGS_FILE),
                                                         self.sha[:12])


@functools.lru_cache(maxsize=2)
def _top_calib(path):
    import pickle
    with open(path, 'rb') as f:
        return pickle.load(f)


class _WaymoRing:
    KEYS = {'MODE', 'TOP_CALIB', 'SPACING_DEG', 'AZ_RES_DEG'}

    def __init__(self, spec, device, shift):
        spec = dict(spec)
        self.mode = spec.get('MODE')
        if self.mode != 'pattern' or set(spec) != self.KEYS:
            raise ValueError('RING on %s: MODE pattern with keys %s, got %s' % (device, sorted(self.KEYS), spec))
        self.calib = str(spec['TOP_CALIB'])
        self.spacing = float(spec['SPACING_DEG'])
        self.az = None if spec['AZ_RES_DEG'] is None else float(spec['AZ_RES_DEG'])
        self.sha = sha256_file(self.calib)

    def keep(self, coord, intensity, key, n0, idx, tag='', stored=None):
        from pcdet.datasets.waymo import waymo_rings
        if stored is None or len(idx) != n0:
            raise ValueError('%s: RING on Waymo acts first and needs the stored TOP block' % key)
        xyz, rows, segment = stored                      # the whole block, and the row of each point the reader kept
        if len(rows) != n0 or (n0 and not 0 <= rows.min() <= rows.max() < len(xyz)):
            raise ValueError('%s: %d rows for %d points of a stored block of %d' % (key, len(rows), n0, len(xyz)))
        calib = _top_calib(self.calib)[segment]
        beam, col, _, inclinations, _ = waymo_rings.top_beam_ids(xyz, calib['extrinsic'], calib['inclinations'])
        rng = np.random.default_rng(_key_seed(key, SALTS['RING'] + tag))
        return waymo_rings.ring_pattern_mask(beam, col, inclinations, self.spacing, self.az, rng.random(), rng.random())[0][rows]

    def describe(self):
        return 'RING pattern on the TOP LiDAR: spacing %g deg, azimuth step %s deg, calibration %s (sha256 %s)' % (
            self.spacing, self.az, self.calib, self.sha[:12])


class _Cone:
    def __init__(self, spec, device, shift):
        self.fov = float(spec['FOV_DEG'])
        self.heading = float(spec.get('HEADING_DEG', 0.0))
        self.shift = shift

    def keep(self, coord, intensity, key, n0, idx):
        return cone_keep(coord, self.shift, self.fov, self.heading)

    def describe(self):
        return 'CONE %g deg at heading %g%s' % (self.fov, self.heading, ' (identity)' if self.fov >= 360 else '')


class _Density:
    def __init__(self, spec, device, shift):
        self.path = spec['RATES']
        with open(self.path) as f:
            d = json.load(f)
        if d.get('kind') != 'pcseg_density_rate':
            raise ValueError('%s is not a pcseg density-rate file' % self.path)
        to = d['apply_to_sensor'] if 'apply_to_sensor' in d else int(d['apply_to_device'])
        if to != device:
            raise ValueError('%s thins device %s, but the dataset reads device %s' % (self.path, to, device))
        self.max_dist = float(d['max_dist'])
        self.rate = np.asarray(d['rate'], dtype=np.float64)
        if len(self.rate) != int(d['num_bins']) or not np.all((self.rate >= 0) & (self.rate <= 1)):
            raise ValueError('%s: %d rates for %s bins, or a rate outside [0, 1]'
                             % (self.path, len(self.rate), d['num_bins']))
        self.sha = sha256_file(self.path)
        self.shift = shift

    def keep(self, coord, intensity, key, n0, idx, tag=''):
        u = np.random.default_rng(_key_seed(key, SALTS['DENSITY'] + tag)).random(n0)[idx]
        return density_keep(planar_range(coord, self.shift), self.max_dist, self.rate, u)

    def describe(self):
        return 'DENSITY %s (sha256 %s): %d bins to %g m, rate %.3f..%.3f' % (
            self.path, self.sha[:12], len(self.rate), self.max_dist, self.rate.min(), self.rate.max())


class _Intensity:
    def __init__(self, spec, device, shift):
        self.path = spec['TABLE']
        t = np.load(self.path)
        if isinstance(device, str):                              # P2: a sensor name, and a table that names sensors
            if 'from_sensor' not in t.files:
                raise ValueError('%s names no from_sensor, but the dataset reads sensor %r' % (self.path, device))
            if str(t['from_sensor']) != device:
                raise ValueError('%s maps sensor %r, but the dataset reads sensor %r'
                                 % (self.path, str(t['from_sensor']), device))
            self.to_device = str(t['to_sensor'])
        else:
            if 'from_device' not in t.files or int(t['from_device']) != device:
                raise ValueError('%s maps device %s, but the dataset reads device %d'
                                 % (self.path, t['from_device'] if 'from_device' in t.files else None, device))
            self.to_device = int(t['to_device'])
        self.tables = {k: np.asarray(t[k], dtype=np.float64) for k in ('edges', 'from_q', 'to_q')}
        self.tables['from_step'] = float(t['from_step'])
        self.sha = sha256_file(self.path)
        self.shift = shift

    def transform(self, coord, intensity, key, n0, idx):
        step = self.tables['from_step']
        u = None
        if step > 0:
            u = np.random.default_rng(_key_seed(key, SALTS['INTENSITY'])).uniform(-step / 2, step / 2, n0)[idx]
        out = map_intensity(intensity, planar_range(coord, self.shift), self.tables, u)
        return out.astype(intensity.dtype)

    def describe(self):
        return 'INTENSITY %s (sha256 %s): %d rings to %g m, onto device %s, step %g' % (
            self.path, self.sha[:12], len(self.tables['edges']) - 1, self.tables['edges'][-1], self.to_device,
            self.tables['from_step'])


class _DetectionArm:
    sha = None

    def describe(self):                     # a method: the operators are pickled into the spawned loader workers
        text = json.dumps(self.spec, sort_keys=True, default=list)
        return 'DETECTION %s%s' % (text if len(text) < 600 else text[:600] + ' ..',
                                   ' (table sha256 %s)' % self.sha[:12] if self.sha else '')


class _DetectionKeep(_DetectionArm):
    """RANGE_KEEP, LATTICE_THIN, LATTICE_COUNT, REFLECTION_DROP."""

    def __init__(self, arm, spec, device, shift):
        self.arm, self.spec, self.shift = arm, spec, shift
        if arm == 'REFLECTION_DROP':
            from pcdet.datasets.pandaset.pandargt_sweeps import ORIGIN_GT
            from pcdet.datasets.reflection_drop import check_cfg
            check_cfg(spec[arm])
            self.origin = {0: rings_module().ORIGIN, 1: ORIGIN_GT}[device]          # each sensor's own, ego axes
        else:
            from pcdet.datasets import lattice_swap
            lattice_swap.check_cfg(arm, spec[arm])
            if arm != 'RANGE_KEEP' and device != 1:
                raise ValueError('%s thins about PandarGT\'s origin; Pandar64 is thinned by RING' % arm)

    def keep(self, coord, intensity, key, n0, idx):
        if self.arm == 'REFLECTION_DROP':
            from pcdet.datasets.reflection_drop import keep_mask
            if len(idx) != n0:
                raise ValueError('%s: REFLECTION_DROP fits its ground plane on the whole frame' % key)
            level = np.rint(np.asarray(intensity, dtype=np.float64) * 255)          # float32 back to detection's x / 255:
            if np.abs(level / 255 - intensity).max(initial=0) > 1e-6:               # T is compared for equality
                raise ValueError('%s: the intensities are not multiples of 1 / 255' % key)
            return keep_mask(pandaset_ego(coord, self.shift) - self.origin, level / 255, self.spec[self.arm], key)[0]
        from pcdet.datasets import lattice_swap
        rows = np.concatenate([coord, np.arange(len(coord), dtype=np.float32)[:, None]], axis=1)   # exact to 2^24 rows
        out = np.zeros(len(coord), dtype=bool)
        out[lattice_swap.apply_points(rows, self.arm, self.spec, key)[:, 3].astype(np.int64)] = True
        return out


class _DetectionIntensity(_DetectionArm):
    def __init__(self, arm, spec, device, shift):
        from pcdet.datasets import intensity_swap
        intensity_swap.check_cfg(spec[arm])
        path = str(spec[arm]['TABLES'])
        sensor = {0: 'pandaspin', 1: 'pandagt'}[device]
        if os.path.basename(path) != 'nuscenes2%s_rings.npz' % sensor:              # the file itself names no sensor
            raise ValueError('%s does not map %s onto nuScenes' % (path, DEVICE_NAMES[device]))
        intensity_swap.load_tables(path)
        self.arm, self.spec, self.sha = arm, spec, sha256_file(path)

    def transform(self, coord, intensity, key, n0, idx):
        from pcdet.datasets import intensity_swap
        points = np.concatenate([coord, np.asarray(intensity)[:, None]], axis=1).astype(np.float32)
        return intensity_swap.apply_points(points, self.spec, key)[:, 3].astype(intensity.dtype)


class _DetectionPitch(_DetectionArm):
    def __init__(self, arm, spec, device, shift):
        self.arm, self.spec = arm, spec

    def move(self, coord, key):
        from pcdet.datasets.waymo import waymo_factor_swap
        return waymo_factor_swap.apply_points(coord, self.spec, key)

    def move_boxes(self, boxes, key):
        from pcdet.datasets.waymo import waymo_factor_swap
        return waymo_factor_swap.apply_boxes(boxes, None, self.spec, key)


_DETECTION = {'RANGE_KEEP': _DetectionKeep, 'LATTICE_THIN': _DetectionKeep, 'LATTICE_COUNT': _DetectionKeep,
              'REFLECTION_DROP': _DetectionKeep, 'INTENSITY_MAP': _DetectionIntensity, 'PITCH_DEG': _DetectionPitch}


def _detection(spec, device, shift):
    """The operator of one TRAIN_FACTOR_SWAP block, checked by detection's own arm_of."""
    from pcdet.datasets.loader_factor_swap import arm_of
    arm = arm_of(spec, 'pandaset')
    if arm not in _DETECTION:
        raise ValueError('DETECTION: %s acts on boxes; point labels take %s' % (arm, sorted(_DETECTION)))
    return _DETECTION[arm](arm, spec, device, shift)


_BUILD = {'RING': _Ring, 'CONE': _Cone, 'DENSITY': _Density, 'INTENSITY': _Intensity, 'DETECTION': _detection}
SENSOR_OPS = {'nuscenes': {'INTENSITY': _Intensity}, 'semantickitti': {'INTENSITY': _Intensity},      # P2
              'waymo_top': {'RING': _WaymoRing, 'DENSITY': _Density, 'INTENSITY': _Intensity}}


class FactorOps:
    """The operators of one FACTOR_SWAP / EVAL_PERTURB block for one dataset (device, SHIFT_COOR)."""

    def __init__(self, spec, device, shift):
        spec = dict(spec or {})
        self.redraw = 'REDRAW' in spec
        if self.redraw and spec.pop('REDRAW') is not True:
            raise ValueError('factor ops: REDRAW takes True only (omit the key for the fixed draws)')
        unknown = sorted(set(spec) - set(ORDER))
        if unknown or not spec:
            raise ValueError('factor ops: unknown keys %s (known %s)' % (unknown, list(ORDER)) if unknown
                             else 'factor ops: an empty block (omit the key instead)')
        if self.redraw and not {k for k in spec if spec[k] is not None} <= {'RING', 'DENSITY'}:
            raise ValueError('factor ops: REDRAW stands beside RING and DENSITY only, got %s' % sorted(spec))
        build = _BUILD
        if isinstance(device, str):
            build = SENSOR_OPS.get(device, {})
            if set(k for k in spec if spec[k] is not None) - set(build):
                raise ValueError('factor ops for sensor %r: %s only, got %s' % (device, sorted(build), sorted(spec)))
            if device == 'waymo_top' and sum(spec[k] is not None for k in spec) != 1:
                raise ValueError('factor ops for sensor %r: one operator, got %s' % (device, sorted(spec)))
            self.device = device
        else:
            self.device = int(device)
        self.shift = np.asarray(shift, dtype=np.float32)
        self.ops = [(k, build[k](spec[k], self.device, self.shift)) for k in ORDER if spec.get(k) is not None]
        if not self.ops:
            raise ValueError('factor ops: every operator is null')
        names = [k for k, _ in self.ops]
        if 'DETECTION' in names and len(names) > 1 and not (
                names == ['RING', 'DETECTION'] and self.ops[0][1].mode == 'fov_cut' and
                self.ops[1][1].arm == 'RANGE_KEEP'):
            raise ValueError('factor ops: DETECTION stands alone or is RANGE_KEEP after RING fov_cut, got %s' % names)
        if self.redraw and 'DENSITY' not in names and self.ops[0][1].mode != 'pattern':
            raise ValueError('factor ops: RING fov_cut draws nothing, so REDRAW needs a RING pattern or a DENSITY')
        self.moves = any(hasattr(op, 'move') for _, op in self.ops)      # __call__ leaves the coordinates: see move()
        self.reads_stored = any(isinstance(op, _WaymoRing) for _, op in self.ops)

    def describe(self):
        return '; '.join(op.describe() for _, op in self.ops) + ('; REDRAW at every load' if self.redraw else '')

    def move(self, coord, key):
        """The kept points' coordinates after the operators that move points; the input itself when there is none."""
        for _, op in self.ops:
            coord = op.move(coord, key) if hasattr(op, 'move') else coord
        return coord

    def move_boxes(self, boxes, key):
        """[M, >= 7] boxes in the same frame, moved with their points."""
        for _, op in self.ops:
            boxes = op.move_boxes(boxes, key) if hasattr(op, 'move_boxes') else boxes
        return boxes

    def __call__(self, coord, intensity, key, draw=None, stored=None):
        """coord [N, 3] (shifted, as load() holds it), intensity [N] -> (idx [M] int64 indices into the input points,
        intensity [M] of those points). The caller moves every per-point array, the labels included, by idx.
        draw: the number of this load, with REDRAW and only then. stored: (the whole stored TOP block [n, 3], the row of
        each input point in it, the segment), for a Waymo RING and only then."""
        if (stored is not None) != self.reads_stored:
            raise ValueError('%s: the stored block goes with a Waymo RING and only with it' % key)
        if (draw is not None) != self.redraw:
            raise ValueError('%s: a draw per load goes with REDRAW and only with it (REDRAW %s, draw %r)' % (key, self.redraw, draw))
        extra = {'tag': '/draw%d' % draw} if self.redraw else {}
        if stored is not None:                                           # such a block holds the RING alone
            extra['stored'] = stored
        coord = np.asarray(coord)
        if not np.isfinite(coord).all():
            raise ValueError('%s: non-finite coordinates reach the factor ops' % key)
        n0 = len(coord)
        idx = np.arange(n0, dtype=np.int64)
        inten = np.array(intensity, copy=True)
        for name, op in self.ops:
            if hasattr(op, 'keep'):
                k = op.keep(coord[idx], inten[idx], key, n0, idx, **extra)
                idx = idx[k]
            elif hasattr(op, 'transform'):
                inten[idx] = op.transform(coord[idx], inten[idx], key, n0, idx)
        if len(idx) == 0:
            raise ValueError('%s: the factor ops kept no point (%s)' % (key, self.describe()))
        return idx, inten[idx]
