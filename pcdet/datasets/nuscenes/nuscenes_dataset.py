import copy
import json
import pickle
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from ...utils import common_utils, box_utils, level_utils, self_training_utils, conf_calib_utils
from ..dataset import DatasetTemplate
from .. import loader_fast


def distinct_real_sweeps(sweeps, anchor_lidar_path):
    """Drop padded entries: the anchor itself (transform None or the anchor's file) and any file seen before."""
    seen, out = {anchor_lidar_path}, []
    for s in sweeps:
        if s.get('transform_matrix') is None or s['lidar_path'] in seen:
            continue
        seen.add(s['lidar_path']); out.append(s)
    return out


def select_sweep_indices(sweeps, max_sweeps, selection=None):
    """Indices into `sweeps` for one anchor (past sweeps most recent first, as stored; future sweeps, if any, appended
    after them with NEGATIVE time_lag).

    selection None or MODE 'consecutive': the max_sweeps-1 most recent past sweeps (the original loader).
    MODE 'displacement', SPAN_M D: the sweeps nearest to max_sweeps-1 displacement targets spread uniformly over
    (0, min(D, farthest available)], each sweep used once; displacement = norm of the sweep->anchor translation.
    With FUTURE true the targets are split between the past and the future side in proportion to the span each side
    can reach (each up to D), and a target is served from its own side first.
    """
    lags = np.array([float(s.get('time_lag', 0.0)) for s in sweeps])
    is_future = lags < 0
    n_past = int((~is_future).sum())
    future = bool(selection and selection.get('FUTURE', False))
    n = min(max_sweeps - 1, len(sweeps) if future else n_past)
    if n <= 0:
        return []
    if not selection or selection.get('MODE', 'consecutive') == 'consecutive':
        return list(range(n))
    assert selection['MODE'] == 'displacement', selection
    disp = np.array([np.linalg.norm(s['transform_matrix'][:3, 3]) if s.get('transform_matrix') is not None else 0.0
                     for s in sweeps])
    span = float(selection['SPAN_M'])
    if not future:
        cand = np.nonzero(~is_future)[0]
        reach = min(span, float(disp[cand].max()))
        targets = [(t, False) for t in np.linspace(0.0, reach, max_sweeps)[1:]]
    else:
        reach_p = min(span, float(disp[~is_future].max())) if (~is_future).any() else 0.0
        reach_f = min(span, float(disp[is_future].max())) if is_future.any() else 0.0
        tot = reach_p + reach_f
        m_f = int(round(n * reach_f / tot)) if tot > 0 else 0
        m_p = n - m_f
        targets = [(t, False) for t in np.linspace(0.0, reach_p, m_p + 1)[1:]] + \
                  [(t, True) for t in np.linspace(0.0, reach_f, m_f + 1)[1:]]
    chosen = []
    for tgt, side in targets:
        order = np.argsort(np.abs(disp - tgt), kind='stable')
        same = [int(k) for k in order if bool(is_future[k]) == side and int(k) not in chosen]
        other = [int(k) for k in order if int(k) not in chosen and (future or not is_future[k])]
        pick = same[0] if same else (other[0] if other else None)
        if pick is not None:
            chosen.append(pick)
        if len(chosen) >= n:
            break
    return sorted(chosen)


def sweep_min_range(schedule, sweep_age):
    """Smallest range (m) at which the schedule asks for more than `sweep_age` frames.

    `schedule` is a list of [range_start_m, depth_N] pairs, depth non-decreasing with range, e.g.
    [[0, 5], [20, 10], [40, 15]]: 5 frames inside 20 m, 10 from 20 m, 15 from 40 m. A sweep of age
    k (1 = the sweep just before the anchor) contributes only where depth_N >= k + 1. Returns None
    when no ring asks for that sweep at all (it is dropped), 0.0 when every ring does.
    """
    pairs = sorted((float(r), int(n)) for r, n in schedule)
    assert all(pairs[i][1] <= pairs[i + 1][1] for i in range(len(pairs) - 1)), \
        'ACCUMULATION_DEPTH_BY_RANGE must be non-decreasing in depth with range: %s' % (schedule,)
    for r, n in pairs:
        if n >= sweep_age + 1:
            return r
    return None


def sweeps_for_vehicle(dataset_cfg, vehicle):
    """The sweep depth of one frame: MAX_SWEEPS, or its capture vehicle's entry of MAX_SWEEPS_BY_VEHICLE.

    MAX_SWEEPS_BY_VEHICLE (ANALYSIS, opt-in; absent = MAX_SWEEPS for every frame, unchanged) gives ONE nuScenes dataset
    the per-platform depths that the accumulation rows train with as two DATA_CONFIGS blocks (e.g. 27468: Boston n008
    15, Singapore n015 10), so that such a model can be scored on its own input over the whole val split in one AP
    (experiments_md 20261003_05 §5 item 43a, own-input check). MAX_SWEEPS must be at least every entry: it sizes the
    compensator and the info depth. A vehicle without an entry raises rather than falling back silently.
    """
    by_vehicle = dataset_cfg.get('MAX_SWEEPS_BY_VEHICLE', None)
    if not by_vehicle:
        return dataset_cfg.MAX_SWEEPS
    if vehicle not in by_vehicle:
        raise KeyError('MAX_SWEEPS_BY_VEHICLE has no entry for vehicle %r (entries: %s)' % (vehicle, sorted(by_vehicle)))
    depth = int(by_vehicle[vehicle])
    assert 1 <= depth <= int(dataset_cfg.MAX_SWEEPS), \
        'MAX_SWEEPS_BY_VEHICLE %s=%d must lie in [1, MAX_SWEEPS=%s]' % (vehicle, depth, dataset_cfg.MAX_SWEEPS)
    return depth


def sweep_range_mask(points, sweep_age, schedule):
    """Boolean mask over `points` (anchor-frame xyz in the first 3 columns) for sweep_min_range."""
    r_min = sweep_min_range(schedule, sweep_age)
    if r_min is None:
        return np.zeros(len(points), dtype=bool)
    if r_min <= 0:
        return np.ones(len(points), dtype=bool)
    return np.linalg.norm(points[:, :2], axis=1) >= r_min


class NuScenesDataset(DatasetTemplate):
    SUPPORTS_LEVEL_COOR = True

    def sensor_from_vehicle(self, frame_id):
        """Rotation block of this frame's ref_from_car (vehicle -> sensor), keyed by lidar file stem."""
        if getattr(self, '_sensor_from_vehicle', None) is None:
            self._sensor_from_vehicle = {
                Path(info['lidar_path']).stem: np.asarray(info['ref_from_car'], dtype=np.float64)[:3, :3]
                for info in self.infos}
        return self._sensor_from_vehicle[frame_id]

    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, model_ontology=None):
        root_path = (root_path if root_path is not None else Path(dataset_cfg.DATA_PATH)) / dataset_cfg.VERSION
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger,
            model_ontology=model_ontology
        )
        self.infos = []
        self.include_nuscenes_data(self.mode)
        # MAX_SWEEPS_BY_VEHICLE (see sweeps_for_vehicle): the vehicle of every loaded frame, built once here so that
        # forked workers share it; every frame's vehicle must have an entry (checked now, not at the first such frame).
        self._vehicle_by_token = None
        if self.dataset_cfg.get('MAX_SWEEPS_BY_VEHICLE', None):
            log_of = self.sample_token_to_log()
            self._vehicle_by_token = {info['token']: log_of[info['token']]['vehicle'] for info in self.infos}
            for v in sorted(set(self._vehicle_by_token.values())):
                self.logger.info('MAX_SWEEPS_BY_VEHICLE: %s -> %d sweeps' % (v, sweeps_for_vehicle(self.dataset_cfg, v)))

        # Per-object motion compensation. ON whenever this dataset accumulates, because
        # accumulation without it is a label-correlated artefact rather than a weaker version of
        # the same thing - see should_compensate for the rule and the numbers. Built here rather
        # than lazily so the annotation map is created once in the parent process and shared with
        # DataLoader workers by copy-on-write, instead of once per worker.
        self._sweep_compensator = None
        from ..motion_compensation import (
            DevkitSweepCompensator, find_devkit_meta_dir, should_compensate)
        if should_compensate(self.dataset_cfg, self.training, self.logger):
            classes = set(self.dataset_cfg.get('GT_BOXES_MOTION_COMPENSATION_CLASSES', [])) or None
            self._sweep_compensator = DevkitSweepCompensator(
                self.infos, find_devkit_meta_dir(self.root_path, self.dataset_cfg.get('VERSION', None)),
                classes=classes, logger=self.logger)
            # Accumulation and compensation ship together, so a compensator that failed to build
            # must never degrade into plain accumulation - that is the artefact, silently.
            assert self._sweep_compensator is not None, \
                'compensation is required at MAX_SWEEPS=%d but no compensator was built' \
                % self.dataset_cfg.get('MAX_SWEEPS', 1)
        if self.training and self.dataset_cfg.get('BALANCED_RESAMPLING', False):
            self.infos = self.balanced_infos_resampling(self.infos)
        self.draw_conf_calib_curve = self.dataset_cfg.get('DRAW_CONF_CALIB_CURVE', False)
        self.run_conf_calib = self.dataset_cfg.get('RUN_CONF_CALIB', False)

    def include_nuscenes_data(self, mode):
        self.logger.info('Loading NuScenes dataset')
        nuscenes_infos = []

        for info_path in self.dataset_cfg.INFO_PATH[mode]:
            info_path = self.root_path / info_path
            if not info_path.exists():
                continue
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                nuscenes_infos.extend(infos)

        self.infos.extend(nuscenes_infos)
        self.logger.info('Total samples for NuScenes dataset: %d' % (len(nuscenes_infos)))
        self.infos = self.filter_by_platform(self.infos)

    def sample_token_to_log(self):
        """Map every sample token to its log record (vehicle, location, date)."""
        meta = self.root_path / self.dataset_cfg.VERSION
        with open(meta / 'log.json') as f:
            logs = {l['token']: l for l in json.load(f)}
        with open(meta / 'scene.json') as f:
            scene_log = {s['token']: logs[s['log_token']] for s in json.load(f)}
        with open(meta / 'sample.json') as f:
            return {s['token']: scene_log[s['scene_token']] for s in json.load(f)}

    def filter_by_platform(self, infos):
        """Restrict to given capture vehicle(s) and/or location(s).

        nuScenes was captured by two vehicles and the mapping to city is exact:
        n008 -> boston-seaport, n015 -> the three singapore maps. Selecting one
        therefore isolates a sensor-identical but geography/traffic-different subset.
        """
        vehicles = self.dataset_cfg.get('VEHICLE', None)
        locations = self.dataset_cfg.get('LOCATION', None)
        if not vehicles and not locations:
            return infos
        vehicles = [vehicles] if isinstance(vehicles, str) else (vehicles or None)
        locations = [locations] if isinstance(locations, str) else (locations or None)
        log_of = self.sample_token_to_log()
        kept = []
        for info in infos:
            log = log_of.get(info['token'])
            if log is None:
                continue
            if vehicles is not None and log['vehicle'] not in vehicles:
                continue
            if locations is not None and log['location'] not in locations:
                continue
            kept.append(info)
        self.logger.info(
            'VEHICLE=%s LOCATION=%s: kept %d of %d nuscenes samples'
            % (vehicles, locations, len(kept), len(infos))
        )
        assert len(kept) > 0, 'VEHICLE/LOCATION filter matched no nuscenes samples'
        return kept

    def balanced_infos_resampling(self, infos):
        """
        Class-balanced sampling of nuScenes dataset from https://arxiv.org/abs/1908.09492
        """
        if self.class_names is None:
            return infos

        cls_infos = {name: [] for name in self.class_names}
        for info in infos:
            for name in set(info['gt_names']):
                if name in self.class_names:
                    cls_infos[name].append(info)

        duplicated_samples = sum([len(v) for _, v in cls_infos.items()])
        cls_dist = {k: len(v) / duplicated_samples for k, v in cls_infos.items()}

        sampled_infos = []

        frac = 1.0 / len(self.class_names)
        ratios = [frac / v for v in cls_dist.values()]

        for cur_cls_infos, ratio in zip(list(cls_infos.values()), ratios):
            sampled_infos += np.random.choice(
                cur_cls_infos, int(len(cur_cls_infos) * ratio)
            ).tolist()
        self.logger.info('Total samples after balanced resampling: %s' % (len(sampled_infos)))

        cls_infos_new = {name: [] for name in self.class_names}
        for info in sampled_infos:
            for name in set(info['gt_names']):
                if name in self.class_names:
                    cls_infos_new[name].append(info)

        cls_dist_new = {k: len(v) / len(sampled_infos) for k, v in cls_infos_new.items()}

        return sampled_infos

    @staticmethod
    def remove_ego_points(points, center_radius=1.0):
        mask = ~((np.abs(points[:, 0]) < center_radius) & (np.abs(points[:, 1]) < center_radius))
        return points[mask]

    def _eval_keep_ego_points(self):
        """EVAL_KEEP_EGO_POINTS (ANALYSIS, evaluation only; absent = False = unchanged): skip remove_ego_points on the
        evaluation keyframe and its sweeps, so the ego vehicle's own returns (26% of the in-range keyframe points) stay
        in the cloud. OSENS-2 arm B (experiments_md 20261025_03): the oracle, trained with the removal, scored without."""
        return (not self.training) and bool(self.dataset_cfg.get('EVAL_KEEP_EGO_POINTS', False))

    def get_sweep(self, sweep_info, raw=None):
        """`raw`: the sweep file's float32 contents when the caller has read it already (loader_fast.read_bins)."""
        if raw is None:
            lidar_path = self.root_path / sweep_info['lidar_path']
            raw = np.fromfile(str(lidar_path), dtype=np.float32, count=-1)
        points_sweep = raw.reshape([-1, 5])[:, :4]
        if not self._eval_keep_ego_points():
            points_sweep = self.remove_ego_points(points_sweep)
        points_sweep = points_sweep.T
        if sweep_info['transform_matrix'] is not None:
            num_points = points_sweep.shape[1]
            points_sweep[:3, :] = sweep_info['transform_matrix'].dot(
                np.vstack((points_sweep[:3, :], np.ones(num_points))))[:3, :]

        cur_times = sweep_info['time_lag'] * np.ones((1, points_sweep.shape[1]))
        return points_sweep.T, cur_times.T

    def future_sweeps(self, info, max_disp_m):
        """Sweeps AFTER this keyframe in its scene, as sweep dicts in this keyframe's sensor frame, oldest first.

        SWEEP_SELECTION.FUTURE (experiments_md 20261007_03 §15, user 2026-10-08): stored sweeps reach only into the
        past, and for an ego driving forward a far car AHEAD was even farther in every past sweep, so its elevation can
        only shrink and a ring can never sweep across its body. Approaching sweeps can. Each later keyframe f of the
        scene contributes the sweeps recorded between the previous keyframe and f (from f's own `sweeps`, time_lag
        < t_f - t_prev) and f itself, mapped by S_anchor . inv(S_f) . tm_sweep with S = ref_from_car . car_from_global
        - the same chain the past sweeps use. time_lag is negative (the sweep is later than the anchor), so the motion
        compensator interpolates boxes at anchor_t - time_lag, i.e. in the future, within the same scene. Stops past
        max_disp_m of ego displacement or at the scene end. Offline SOURCE data only; no label is read here.
        """
        comp = self._sweep_compensator
        assert comp is not None, 'SWEEP_SELECTION.FUTURE needs the motion compensator (it holds the scene order)'
        if getattr(self, '_frame_to_info', None) is None:
            tok2info = {inf['token']: inf for inf in self.infos}
            self._frame_to_info = {i: tok2info.get(tok) for tok, i in comp.tok2frame.items()}
        i = comp.tok2frame.get(info['token'])
        if i is None:
            return []
        order = comp.scene_order[comp.frames[i]['scene']]
        S_a = comp.frames[i]['S']; t_a = comp.frames[i]['t']
        out = []
        prev_t = t_a
        for j in order[order.index(i) + 1:]:
            f_info = self._frame_to_info.get(j)
            if f_info is None:
                break
            t_f = comp.frames[j]['t']
            A = S_a @ np.linalg.inv(comp.frames[j]['S'])
            mids = [s for s in f_info['sweeps'] if float(s['time_lag']) < (t_f - prev_t) - 1e-3]
            for s in sorted(mids, key=lambda s: -float(s['time_lag'])):
                tm = A @ s['transform_matrix'] if s.get('transform_matrix') is not None else A
                out.append({'lidar_path': s['lidar_path'], 'transform_matrix': tm,
                            'time_lag': t_a - (t_f - float(s['time_lag']))})
            out.append({'lidar_path': f_info['lidar_path'], 'transform_matrix': A, 'time_lag': t_a - t_f})
            prev_t = t_f
            if np.linalg.norm(A[:3, 3]) > max_disp_m:
                break
        return out

    def rerender_points(self, points):
        """DATA_CONFIG.RERENDER = {TARGET_LATTICE: waymo_top | hdl32e, MOUNT_HEIGHT (optional, else the spec's),
        FILL: rule | none, K (4), DR_MAX (0.3), SPAN_MAX_DEG (optional angular variant), H_FILL (False)}."""
        from ..rerender_utils import lattice_spec, rerender
        cfg = self.dataset_cfg.RERENDER
        if getattr(self, '_rerender_spec', None) is None:
            self._rerender_spec = lattice_spec(cfg.TARGET_LATTICE, cfg.get('MOUNT_HEIGHT', None))
        out, _ = rerender(points, self._rerender_spec, fill=cfg.get('FILL', 'rule'), k_rows=int(cfg.get('K', 4)),
                          dr_max=float(cfg.get('DR_MAX', 0.3)), span_max_deg=cfg.get('SPAN_MAX_DEG', None),
                          h_fill=bool(cfg.get('H_FILL', False)))
        return out

    def track_agg_points(self, info, rng=np.random):
        """DATA_CONFIG.TRACK_AGG = {CACHE_DIR (analysis/build_track_agg_cache.py), RAYDROP (npz of
        analysis/waymo_raydrop_rate.py, or None = off), ICP (True), VISIBILITY (True), SENSOR_Z (2.184: the virtual
        target sensor above the ground, SHIFT_COOR frame), ROW_DROP (q of the row-run drop; absent = 0), MIN_RANGE_RATIO (f of range matching;
        absent = 0)}
        (experiments_md 20261010_04 §5.1).

        The whole-track Car aggregation of this anchor - every other keyframe's in-box points of each Car track at the
        anchor, ICP-refined, back-face culled, ray-dropped and row-run dropped - as (N, 5) = x, y, z, intensity, time lag 0 in the
        anchor's LIDAR_TOP frame. Source labels only. An anchor missing from the cache raises."""
        from . import track_aggregation as TA
        cfg = self.dataset_cfg.TRACK_AGG
        if getattr(self, '_track_agg_index', None) is None:
            from ..rerender_utils import lattice_spec
            with open(Path(cfg.CACHE_DIR) / 'index.pkl', 'rb') as f:
                self._track_agg_index = pickle.load(f)
            self._track_agg_raydrop = TA.load_raydrop(cfg.RAYDROP) if cfg.get('RAYDROP', None) else None
            self._track_agg_lattice = lattice_spec('waymo_top')
        scene_token, pos = self._track_agg_index[info['token']]
        scene = TA.load_scene(Path(cfg.CACHE_DIR) / f'{scene_token}.pkl')
        assert scene['frames'][pos]['token'] == info['token'], 'TRACK_AGG cache index and scene file disagree'
        shift_z = float(self.dataset_cfg.SHIFT_COOR[2]) if self.dataset_cfg.get('SHIFT_COOR', None) else 0.0
        sensor = np.array([0.0, 0.0, float(cfg.get('SENSOR_Z', 2.184)) - shift_z])
        agg, ids = TA.aggregate_anchor(scene, pos, sensor, icp=bool(cfg.get('ICP', True)),
                                       visibility=bool(cfg.get('VISIBILITY', True)), return_tids=True,
                                       min_range_ratio=float(cfg.get('MIN_RANGE_RATIO', 0.0) or 0.0))
        lat = self._track_agg_lattice
        if self._track_agg_raydrop is not None and len(agg):
            rd = self._track_agg_raydrop
            keep = TA.raydrop_keep(agg[:, :3], rd['rates'], rd['range_edges'], rd['elev_split_rad'], lat['thetas'],
                                   lat['n_cols'], sensor[2], rng)
            agg, ids = agg[keep], ids[keep]
        # ROW_DROP q (re-gate item 1, experiments_md 20261010_04 §5.1): every (object, lattice row) group of the
        # aggregate is removed with probability q; absent = 0 = off.
        q = float(cfg.get('ROW_DROP', 0.0) or 0.0)
        if q > 0 and len(agg):
            agg = agg[TA.rowrun_keep(agg[:, :3], ids, q, lat['thetas'], lat['n_cols'], sensor[2], rng)]
        out = np.zeros((len(agg), 5), np.float32)
        out[:, :4] = agg[:, :4]
        return out

    def get_lidar_with_sweeps(self, index, max_sweeps=1):
        info = self.infos[index]
        lidar_path = self.root_path / info['lidar_path']
        points = np.fromfile(str(lidar_path), dtype=np.float32, count=-1).reshape([-1, 5])
        # EVAL_RING_THIN (ANALYSIS, evaluation only; absent = unchanged): cut the keyframe's scan pattern by its stored
        # ring index - every STRIDE-th ring ('rows'), every STRIDE-th return per ring ('cols'), or their count-matched
        # random controls (experiments_md 20261010_01 §3: how the nuScenes oracle degrades under pattern changes).
        # Seeded by the lidar path; DRAW k >= 1 redraws the random arms (absent / 0 = the original seed; eval_cut_rng.py).
        thin = self.dataset_cfg.get('EVAL_RING_THIN', None)
        if thin is not None and not self.training:
            assert max_sweeps <= 1, 'EVAL_RING_THIN cuts one scan'
            from ..eval_cut_rng import eval_cut_rng
            from ...utils.beam_downsample_utils import ring_thin_mask
            rng = eval_cut_rng(info['lidar_path'], thin.get('DRAW', None))
            points = points[ring_thin_mask(points, points[:, 4], thin.MODE, stride=thin.get('STRIDE', 2), rng=rng)]
        # TRAIN_BEAM_UPSAMPLE {BEAM_PROB, PHI_THRESHOLD} (training only; absent = unchanged): DTS's RBRS up-sampling of the
        # source keyframe, by its stored ring index and about the sensor origin (pcdet/utils/dts_utils.py; experiments_md
        # T05 §5 item 51, the DTS source model D0). Ego returns go first, so no new point pairs an ego hit with the scene.
        up = self.dataset_cfg.get('TRAIN_BEAM_UPSAMPLE', None)
        if up is not None and self.training:
            assert max_sweeps <= 1, 'TRAIN_BEAM_UPSAMPLE interpolates the rings of one scan'
            from ...utils.dts_utils import ring_upsample
            points = self.remove_ego_points(points, center_radius=1.5)
            points = ring_upsample(points, points[:, 4], up.BEAM_PROB, up.PHI_THRESHOLD, n_rings=32)
        points = points[:, :4]
        if not self._eval_keep_ego_points():
            points = self.remove_ego_points(points, center_radius=1.5)
        sweep_points_list = [points]
        sweep_times_list = [np.zeros((points.shape[0], 1))]

        # Per-range depth schedule (experiments_md/20260929_06 §1): one MAX_SWEEPS over-accumulates
        # the near field and leaves the far field short, and the remaining nuScenes->KITTI gap to the
        # oracle sits at 30-50 m. ACCUMULATION_DEPTH_BY_RANGE keeps sweep k's points only beyond the
        # range at which the schedule asks for more than k sweeps. The anchor frame is always whole.
        schedule = self.dataset_cfg.get('ACCUMULATION_DEPTH_BY_RANGE', None)
        # SWEEP_SELECTION {MODE: displacement, SPAN_M: D}: the same number of sweeps, but chosen so their ego
        # displacements from the anchor spread uniformly over [0, min(D, available)] instead of being the
        # MAX_SWEEPS-1 most recent. Consecutive sweeps move a ring's hit on a distant body by dr * tan(theta)
        # (~1.7 cm per 0.5 m sweep at 40 m), so they stack returns into clumps; spreading them over D lets the
        # rings land on new stripes (experiments_md/20261007_03 §9-10; user's idea 2026-10-07). Label-free:
        # it reads the source's own sweep transforms. Default (absent) = consecutive, unchanged.
        selection = self.dataset_cfg.get('SWEEP_SELECTION', None)
        sweeps = info['sweeps']
        if selection and selection.get('FUTURE', False):
            sweeps = list(sweeps) + self.future_sweeps(info, float(selection['SPAN_M']))
        # The info builder PADS a scene's first keyframes: with no earlier sweep it stores the anchor itself
        # (transform None, time_lag 0), then repeats the oldest sweep, up to the stored count. 700 of 28,130 train
        # anchors (every scene's first keyframe) hold 199 copies of themselves, so 15 "sweeps" there are the anchor
        # 15 times; 5.0% of anchors repeat a file within their first 14 (experiments_md 20261007_03 §15). Displacement
        # selection always uses distinct real sweeps; DEDUP_SWEEPS opts the consecutive mode in. Default consecutive
        # behaviour is unchanged so that earlier rows reproduce.
        if (selection and selection.get('MODE', 'consecutive') == 'displacement') or self.dataset_cfg.get('DEDUP_SWEEPS', False):
            sweeps = distinct_real_sweeps(sweeps, info['lidar_path'])
        ks = select_sweep_indices(sweeps, max_sweeps, selection)
        # The selected sweep files read concurrently, then used in the same order (experiments_md 20261205_02 §5a: a cold
        # NFS read is ~0.1 s per file, 10-22 files per accumulated sample). ST3D_LOADER_FAST=0 reads them one by one.
        raws = loader_fast.read_bins([self.root_path / sweeps[k]['lidar_path'] for k in ks]) \
            if loader_fast.enabled() else [None] * len(ks)
        for j, k in enumerate(ks):
            points_sweep, times_sweep = self.get_sweep(sweeps[k], raw=raws[j])
            if self._sweep_compensator is not None:
                # get_sweep has ego-transformed these into the anchor frame; this additionally
                # moves each tracked object's points onto that object's box in the anchor frame.
                points_sweep = self._sweep_compensator.compensate_sweep(
                    info, sweeps[k], points_sweep)
            if schedule is not None:
                keep = sweep_range_mask(points_sweep, j + 1, schedule)
                points_sweep, times_sweep = points_sweep[keep], times_sweep[keep]
            sweep_points_list.append(points_sweep)
            sweep_times_list.append(times_sweep)

        # KEEP_SCANNED_SURFACES (ANALYSIS, training only; absent = unchanged): of the other frames' points only those on a surface that
        # the present frame scans, on a line or between two (scanned_surfaces.py; experiments_md episodes/20270102_01, item 195).
        if self.training and self.dataset_cfg.get('KEEP_SCANNED_SURFACES', False) and len(sweep_points_list) > 1:
            from .scanned_surfaces import scanned
            assert self._sweep_compensator is not None and schedule is None, \
                'KEEP_SCANNED_SURFACES reads object points on their present boxes: GT_BOXES_MOTION_COMPENSATION, no depth schedule'
            raw = self.remove_ego_points(np.fromfile(str(lidar_path), dtype=np.float32, count=-1).reshape([-1, 5]), center_radius=1.5)
            assert len(raw) == len(sweep_points_list[0])
            acc, age = np.concatenate(sweep_points_list[1:], axis=0), np.concatenate(sweep_times_list[1:], axis=0)
            keep = scanned(acc, raw, raw[:, 4], np.asarray(info['gt_boxes'])[:, :7])
            sweep_points_list, sweep_times_list = [sweep_points_list[0], acc[keep]], [sweep_times_list[0], age[keep]]

        points = np.concatenate(sweep_points_list, axis=0)
        times = np.concatenate(sweep_times_list, axis=0).astype(points.dtype)

        points = np.concatenate((points, times), axis=1)
        return points

    def _attach_ring_labels(self, data_dict, ring_cfg):
        """DTS_VIEWS upsample: append the interpolation flag __getitem__ set (1 = a point DTS's up-sampling added) as the
        trailing column that _split_for_dts reads. BEAM_DISTILL / BEAM_DROP keep the base class's behaviour, unchanged."""
        if self.dataset_cfg.get('DTS_VIEWS', None) is None:
            return super()._attach_ring_labels(data_dict, ring_cfg)
        flag = data_dict.pop('nuscenes_dts_flag', None)
        assert flag is not None and len(flag) == len(data_dict['points']), \
            'the DTS_VIEWS upsample flag comes from get_lidar_dts_upsample in __getitem__ (training only)'
        points = data_dict['points']
        data_dict['points'] = np.concatenate([points, flag.reshape(-1, 1).astype(points.dtype)], axis=1)
        return data_dict

    def _dts_upsample_cfg(self):
        """DTS_VIEWS with MODE upsample, in training (else None): released DTS's two views of a nuScenes TARGET
        (NuScenesDatasetMT, experiments_md T05 §5 item 132 B2). Checked against every key that adds or drops points
        between the read and prepare_data, which would misalign the flag column."""
        v = self.dataset_cfg.get('DTS_VIEWS', None)
        if v is None or not self.training:
            return None
        assert v.get('MODE', None) == 'upsample', 'DTS_VIEWS on nuScenes is MODE upsample (no stored-order rings to drop)'
        assert (self.dataset_cfg.MAX_SWEEPS or 1) <= 1, 'DTS_VIEWS upsample interpolates the rings of one scan'
        for key in ('TRAIN_BEAM_UPSAMPLE', 'TRACK_AGG', 'RERENDER', 'FOV_POINTS_ONLY', 'SWEEP_COUNT_MIX', 'MAX_SWEEPS_BY_VEHICLE',
                    'BEAM_DISTILL', 'BEAM_DROP'):
            assert not self.dataset_cfg.get(key, None), 'DTS_VIEWS upsample with %s is not implemented' % key
        return v

    def get_lidar_dts_upsample(self, index, cfg):
        """(the keyframe as get_lidar_with_sweeps(index, 1) returns it, with released DTS's RBRS up-sampling; a flag per
        point, 1 on the interpolated ones). As item 51's TRAIN_BEAM_UPSAMPLE: rings from the stored ring index, about the
        sensor (before SHIFT_COOR), ego returns removed first so no new point pairs an ego hit with the scene. Probability
        0 returns exactly get_lidar_with_sweeps(index, 1) and no flag up."""
        from ...utils.dts_utils import ring_upsample
        info = self.infos[index]
        raw = np.fromfile(str(self.root_path / info['lidar_path']), dtype=np.float32, count=-1).reshape([-1, 5])
        raw = self.remove_ego_points(raw, center_radius=1.5)
        up = ring_upsample(raw, raw[:, 4], cfg.BEAM_PROB, cfg.PHI_THRESHOLD, n_rings=32)
        flag = (np.arange(len(up)) >= len(raw)).astype(np.float32)
        pts = np.concatenate([up[:, :4], flag[:, None]], axis=1)
        pts = self.remove_ego_points(pts, center_radius=1.5)
        times = np.zeros((len(pts), 1), dtype=pts.dtype)
        return np.concatenate([pts[:, :4], times], axis=1), pts[:, 4].copy()

    def __len__(self):
        if self._merge_all_iters_to_one_epoch:
            return len(self.infos) * self.total_epochs

        return len(self.infos)

    def __getitem__(self, index):
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.infos)

        info = copy.deepcopy(self.infos[index])
        # SWEEP_COUNT_MIX: 'uniform' draws this sample's sweep count from {1, ..., MAX_SWEEPS} in TRAINING, so the
        # accumulated source still shows the detector sparse (single-sweep-like) positives beside dense ones
        # (hypothesis H8, experiments_md/20261008_07). Evaluation and an absent key use MAX_SWEEPS, unchanged.
        max_sweeps = self.dataset_cfg.MAX_SWEEPS
        if self.dataset_cfg.get('MAX_SWEEPS_BY_VEHICLE', None):
            max_sweeps = sweeps_for_vehicle(self.dataset_cfg, self._vehicle_by_token[info['token']])
        mix = self.dataset_cfg.get('SWEEP_COUNT_MIX', None)
        if mix and self.training:
            assert not self.dataset_cfg.get('MAX_SWEEPS_BY_VEHICLE', None), \
                'SWEEP_COUNT_MIX with MAX_SWEEPS_BY_VEHICLE is not implemented'
            assert mix == 'uniform', f'SWEEP_COUNT_MIX: unknown mode {mix!r}'
            max_sweeps = int(np.random.randint(1, int(max_sweeps) + 1))
        dts_up = self._dts_upsample_cfg()
        dts_flag = None
        if dts_up is not None:
            points, dts_flag = self.get_lidar_dts_upsample(index, dts_up)
        else:
            points = self.get_lidar_with_sweeps(index, max_sweeps=max_sweeps)

        # TRACK_AGG (experiments_md 20261010_04 §5.1): append this anchor's whole-track Car aggregation (source labels
        # only) in the anchor's LIDAR_TOP frame, so that INTENSITY_SCALE and SHIFT_COOR treat it like the accumulated
        # cloud; the detector's renderer (27834's z-buffer processor) resolves occlusion after augmentation. Training
        # only; absent = unchanged.
        if self.training and self.dataset_cfg.get('TRACK_AGG', None) is not None:
            assert self.dataset_cfg.get('LEVEL_COOR', None) is None, \
                'TRACK_AGG places its virtual sensor in the unlevelled LIDAR_TOP frame'
            points = np.concatenate([points, self.track_agg_points(info).astype(points.dtype)])

        # nuScenes stores intensity as raw 0-255 returns, while KITTI (as stored), Waymo (tanh in its
        # loader) and PandaSet (/255 in its loader) all arrive in [0, 1]. INTENSITY_SCALE: 255.0 puts
        # nuScenes on the same scale for any config that feeds intensity across datasets
        # (experiments_md/20261003_03); absent, nothing changes - every x,y,z config.
        intensity_scale = self.dataset_cfg.get('INTENSITY_SCALE', None)
        if intensity_scale:
            points[:, 3] /= np.float32(intensity_scale)

        # LEVEL_COOR (pcdet/utils/level_utils.py): about the sensor origin, so before SHIFT_COOR.
        level_R = self.level_rotation_for(Path(info['lidar_path']).stem)
        if level_R is not None:
            points = level_utils.rotate_points(points, level_R)

        if self.dataset_cfg.get('SHIFT_COOR', None):
            points[:, 0:3] += np.array(self.dataset_cfg.SHIFT_COOR, dtype=np.float32)

        # RERENDER (experiments_md 20261009_01): render the accumulated source onto the TARGET sensor's published
        # lattice at this ego pose (z-buffer + surface-continuous fill). Training only, after accumulation and
        # SHIFT_COOR (ground at z ~ 0), before augmentation; the zero-point filter in prepare_data recounts boxes on
        # the rendered cloud. Absent = unchanged.
        if self.training and self.dataset_cfg.get('RERENDER', None) is not None:
            points = self.rerender_points(points)

        input_dict = {
            'points': points,
            'frame_id': Path(info['lidar_path']).stem,
            'metadata': {'token': info['token']}
        }
        if dts_flag is not None:
            assert len(dts_flag) == len(points), 'DTS_VIEWS upsample: a point was added or dropped after the flag was set'
            input_dict['nuscenes_dts_flag'] = dts_flag      # attached by _attach_ring_labels, split by _split_for_dts

        if 'gt_boxes' in info:
            if self.dataset_cfg.get('FILTER_MIN_POINTS_IN_GT', False):
                mask = (info['num_lidar_pts'] > self.dataset_cfg.FILTER_MIN_POINTS_IN_GT - 1)
            else:
                mask = None

            gt_names = info['gt_names'] if mask is None else info['gt_names'][mask]
            gt_boxes = info['gt_boxes'] if mask is None else info['gt_boxes'][mask]

            # Remap GT class names (e.g. nuScenes lowercase -> KITTI capitalized). No-op unless
            # CLASS_MAPPING is set in the dataset cfg (existing ST3D nuScenes configs never set it).
            # Ported from UADA3D's nuscenes_dataset.py::__getitem__.
            class_mapping = self.dataset_cfg.get('CLASS_MAPPING', {})
            if class_mapping:
                gt_names = np.array([class_mapping.get(n, n) for n in gt_names])

            if level_R is not None:
                gt_boxes = level_utils.rotate_boxes(gt_boxes, level_R)
            if self.dataset_cfg.get('SHIFT_COOR', None):
                gt_boxes[:, 0:3] += self.dataset_cfg.SHIFT_COOR

            if self.dataset_cfg.get('USE_PSEUDO_LABEL', None) and self.training:
                gt_boxes = None

            input_dict.update({
                'gt_names': gt_names,
                'gt_boxes': gt_boxes
            })

            # for debug only
            # gt_boxes_mask = np.array([n in self.class_names for n in input_dict['gt_names']], dtype=np.bool_)
            # debug_dict = {'gt_boxes': copy.deepcopy(input_dict['gt_boxes'][gt_boxes_mask])}

        if self.dataset_cfg.get('FOV_POINTS_ONLY', None):
            assert(0)
            input_dict['points'] = self.extract_fov_data(
                input_dict['points'], self.dataset_cfg.FOV_DEGREE, self.dataset_cfg.FOV_ANGLE
            )
            if input_dict['gt_boxes'] is not None:
                fov_gt_flag = self.extract_fov_gt(
                    input_dict['gt_boxes'], self.dataset_cfg.FOV_DEGREE, self.dataset_cfg.FOV_ANGLE
                )
                input_dict.update({
                    'gt_names': input_dict['gt_names'][fov_gt_flag],
                    'gt_boxes': input_dict['gt_boxes'][fov_gt_flag],
                })

        if self.dataset_cfg.get('USE_PSEUDO_LABEL', None) and self.training:
            self.fill_pseudo_labels(input_dict)

        if self.dataset_cfg.get('SET_NAN_VELOCITY_TO_ZEROS', False) and not self.dataset_cfg.get('USE_PSEUDO_LABEL', None):
            gt_boxes = input_dict['gt_boxes']
            gt_boxes[np.isnan(gt_boxes)] = 0
            input_dict['gt_boxes'] = gt_boxes

        if not self.dataset_cfg.PRED_VELOCITY and 'gt_boxes' in input_dict and not self.dataset_cfg.get('USE_PSEUDO_LABEL', None):
            input_dict['gt_boxes'] = input_dict['gt_boxes'][:, [0, 1, 2, 3, 4, 5, 6]]

        data_dict = self.prepare_data(data_dict=input_dict)

        return data_dict

    # def generate_prediction_dicts(self, batch_dict, pred_dicts, class_names, output_path=None):
    #     """
    #     Args:
    #         batch_dict:
    #             frame_id:
    #         pred_dicts: list of pred_dicts
    #             pred_boxes: (N, 7), Tensor
    #             pred_scores: (N), Tensor
    #             pred_labels: (N), Tensor
    #         class_names:
    #         output_path:
    #     Returns:
    #     """
    #     def get_template_prediction(num_samples):
    #         ret_dict = {
    #             'name': np.zeros(num_samples), 'score': np.zeros(num_samples),
    #             'boxes_lidar': np.zeros([num_samples, 7]), 'pred_labels': np.zeros(num_samples)
    #         }
    #         return ret_dict

    #     def generate_single_sample_dict(box_dict):
    #         pred_scores = box_dict['pred_scores'].cpu().numpy()
    #         pred_boxes = box_dict['pred_boxes'].cpu().numpy()
    #         pred_labels = box_dict['pred_labels'].cpu().numpy()
    #         pred_dict = get_template_prediction(pred_scores.shape[0])
    #         if pred_scores.shape[0] == 0:
    #             return pred_dict

    #         if self.dataset_cfg.get('SHIFT_COOR', None):
    #             pred_boxes[:, 0:3] -= self.dataset_cfg.SHIFT_COOR

    #         pred_dict['name'] = np.array(class_names)[pred_labels - 1]
    #         pred_dict['score'] = pred_scores
    #         pred_dict['boxes_lidar'] = pred_boxes
    #         pred_dict['pred_labels'] = pred_labels

    #         return pred_dict

    #     annos = []
    #     for index, box_dict in enumerate(pred_dicts):
    #         single_pred_dict = generate_single_sample_dict(box_dict)
    #         single_pred_dict['frame_id'] = batch_dict['frame_id'][index]
    #         single_pred_dict['metadata'] = batch_dict['metadata'][index]
    #         annos.append(single_pred_dict)

    #     return annos

    def kitti_eval(self, eval_det_annos, eval_gt_annos, class_names):
        from ..kitti.kitti_object_eval_python import eval as kitti_eval

        map_name_to_kitti = {
            'car': 'Car',
            'Car': 'Car', # TODO: remove this once proper head-per-dataset eval is set up.
            'pedestrian': 'Pedestrian',
            'Pedestrian': 'Pedestrian', # TODO: remove this once proper head-per-dataset eval is set up.
            'truck': 'Truck',
            # Ported for the UADA3D KITTI<->nuScenes migration (Car/Pedestrian/Cyclist class set):
            # kitti_eval reads GT names directly from self.infos (raw nuScenes vocabulary), bypassing
            # __getitem__'s CLASS_MAPPING remap entirely, so this dict is the actual place that must
            # know about the motorcycle/bicycle -> Cyclist mapping for correct AP computation.
            'motorcycle': 'Cyclist',
            'bicycle': 'Cyclist',
            'Cyclist': 'Cyclist', # passthrough if already remapped upstream
        }

        def transform_to_kitti_format(annos, info_with_fakelidar=False, is_gt=False):
            for anno in annos:
                if 'name' not in anno:
                    anno['name'] = anno['gt_names']
                    anno.pop('gt_names')

                for k in range(anno['name'].shape[0]):
                    if anno['name'][k] in map_name_to_kitti:
                        anno['name'][k] = map_name_to_kitti[anno['name'][k]]
                    else:
                        anno['name'][k] = 'Person_sitting'

                if 'boxes_lidar' in anno:
                    gt_boxes_lidar = anno['boxes_lidar'].copy()
                else:
                    gt_boxes_lidar = anno['gt_boxes'].copy()

                # filter by fov
                if is_gt and self.dataset_cfg.get('GT_FILTER', None):
                    if self.dataset_cfg.GT_FILTER.get('FOV_FILTER', None):
                        fov_gt_flag = self.extract_fov_gt(
                            gt_boxes_lidar, self.dataset_cfg['FOV_DEGREE'], self.dataset_cfg['FOV_ANGLE']
                        )
                        gt_boxes_lidar = gt_boxes_lidar[fov_gt_flag]
                        anno['name'] = anno['name'][fov_gt_flag]

                anno['bbox'] = np.zeros((len(anno['name']), 4))
                anno['bbox'][:, 2:4] = 50  # [0, 0, 50, 50]
                anno['truncated'] = np.zeros(len(anno['name']))
                anno['occluded'] = np.zeros(len(anno['name']))

                if len(gt_boxes_lidar) > 0:
                    if info_with_fakelidar:
                        gt_boxes_lidar = box_utils.boxes3d_kitti_fakelidar_to_lidar(gt_boxes_lidar)

                    gt_boxes_lidar[:, 2] -= gt_boxes_lidar[:, 5] / 2
                    anno['location'] = np.zeros((gt_boxes_lidar.shape[0], 3))
                    anno['location'][:, 0] = -gt_boxes_lidar[:, 1]  # x = -y_lidar
                    anno['location'][:, 1] = -gt_boxes_lidar[:, 2]  # y = -z_lidar
                    anno['location'][:, 2] = gt_boxes_lidar[:, 0]  # z = x_lidar
                    dxdydz = gt_boxes_lidar[:, 3:6]
                    anno['dimensions'] = dxdydz[:, [0, 2, 1]]  # lwh ==> lhw
                    anno['rotation_y'] = -gt_boxes_lidar[:, 6] - np.pi / 2.0
                    anno['alpha'] = -np.arctan2(-gt_boxes_lidar[:, 1], gt_boxes_lidar[:, 0]) + anno['rotation_y']
                else:
                    anno['location'] = anno['dimensions'] = np.zeros((0, 3))
                    anno['rotation_y'] = anno['alpha'] = np.zeros(0)

        transform_to_kitti_format(eval_det_annos)
        transform_to_kitti_format(eval_gt_annos, info_with_fakelidar=False, is_gt=True)

        kitti_class_names = []
        for x in class_names:
            if x in map_name_to_kitti:
                kitti_class_names.append(map_name_to_kitti[x])
            else:
                kitti_class_names.append('Person_sitting')
        if self.draw_conf_calib_curve:
            conf_calib_utils.generate_calibration_curve(eval_det_annos, eval_gt_annos, kitti_class_names, dataset_name="nuscenes")
        if self.run_conf_calib:
            conf_calib_utils.run_platt_scaling(eval_det_annos, eval_gt_annos, kitti_class_names, dataset_name="nuscenes")

        ap_result_str, ap_dict = kitti_eval.get_official_eval_result(
            gt_annos=eval_gt_annos, dt_annos=eval_det_annos, current_classes=kitti_class_names
        )
        return ap_result_str, ap_dict

    def nuscene_eval(self, det_annos, class_names, **kwargs):
        import json
        from nuscenes.nuscenes import NuScenes
        from . import nuscenes_utils
        nusc = NuScenes(version=self.dataset_cfg.VERSION, dataroot=str(self.root_path), verbose=True)
        nusc_annos = nuscenes_utils.transform_det_annos_to_nusc_annos(det_annos, nusc)
        nusc_annos['meta'] = {
            'use_camera': False,
            'use_lidar': True,
            'use_radar': False,
            'use_map': False,
            'use_external': False,
        }

        output_path = Path(kwargs['output_path'])
        output_path.mkdir(exist_ok=True, parents=True)
        res_path = str(output_path / 'results_nusc.json')
        with open(res_path, 'w') as f:
            json.dump(nusc_annos, f)

        self.logger.info(f'The predictions of NuScenes have been saved to {res_path}')

        if self.dataset_cfg.VERSION == 'v1.0-test':
            return 'No ground-truth annotations for evaluation', {}

        from nuscenes.eval.detection.config import config_factory
        from nuscenes.eval.detection.evaluate import NuScenesEval

        eval_set_map = {
            'v1.0-mini': 'mini_val',
            'v1.0-trainval': 'val',
            'v1.0-test': 'test'
        }
        try:
            eval_version = 'detection_cvpr_2019'
            eval_config = config_factory(eval_version)
        except:
            eval_version = 'cvpr_2019'
            eval_config = config_factory(eval_version)

        nusc_eval = NuScenesEval(
            nusc,
            config=eval_config,
            result_path=res_path,
            eval_set=eval_set_map[self.dataset_cfg.VERSION],
            output_dir=str(output_path),
            verbose=True,
        )
        metrics_summary = nusc_eval.main(plot_examples=0, render_curves=False)

        with open(output_path / 'metrics_summary.json', 'r') as f:
            metrics = json.load(f)

        result_str, result_dict = nuscenes_utils.format_nuscene_results(metrics, self.class_names, version=eval_version)

        return result_str, result_dict

    def evaluation(self, det_annos, class_names, **kwargs):
        if kwargs['eval_metric'] == 'kitti':
            eval_det_annos = copy.deepcopy(det_annos)
            eval_gt_annos = copy.deepcopy(self.infos)
            return self.kitti_eval(eval_det_annos, eval_gt_annos, class_names)
        elif kwargs['eval_metric'] == 'nuscenes':
            return self.nuscene_eval(det_annos, class_names, **kwargs)
        else:
            raise NotImplementedError

    def create_groundtruth_database(self, used_classes=None, max_sweeps=10):
        import torch

        database_save_path = self.root_path / f'gt_database_{max_sweeps}sweeps_withvelo'
        db_info_save_path = self.root_path / f'nuscenes_dbinfos_{max_sweeps}sweeps_withvelo.pkl'

        database_save_path.mkdir(parents=True, exist_ok=True)
        all_db_infos = {}

        for idx in tqdm(range(len(self.infos))):
            sample_idx = idx
            info = self.infos[idx]
            points = self.get_lidar_with_sweeps(idx, max_sweeps=max_sweeps)
            gt_boxes = info['gt_boxes']
            gt_names = info['gt_names']

            box_idxs_of_pts = roiaware_pool3d_utils.points_in_boxes_gpu(
                torch.from_numpy(points[:, 0:3]).unsqueeze(dim=0).float().cuda(),
                torch.from_numpy(gt_boxes[:, 0:7]).unsqueeze(dim=0).float().cuda()
            ).long().squeeze(dim=0).cpu().numpy()

            for i in range(gt_boxes.shape[0]):
                filename = '%s_%s_%d.bin' % (sample_idx, gt_names[i], i)
                filepath = database_save_path / filename
                gt_points = points[box_idxs_of_pts == i]

                gt_points[:, :3] -= gt_boxes[i, :3]
                with open(filepath, 'w') as f:
                    gt_points.tofile(f)

                if (used_classes is None) or gt_names[i] in used_classes:
                    db_path = str(filepath.relative_to(self.root_path))  # gt_database/xxxxx.bin
                    db_info = {'name': gt_names[i], 'path': db_path, 'image_idx': sample_idx, 'gt_idx': i,
                               'box3d_lidar': gt_boxes[i], 'num_points_in_gt': gt_points.shape[0]}
                    if gt_names[i] in all_db_infos:
                        all_db_infos[gt_names[i]].append(db_info)
                    else:
                        all_db_infos[gt_names[i]] = [db_info]
        for k, v in all_db_infos.items():
            print('Database %s: %d' % (k, len(v)))

        with open(db_info_save_path, 'wb') as f:
            pickle.dump(all_db_infos, f)


def create_nuscenes_info(version, data_path, save_path, max_sweeps=10):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils import splits
    from . import nuscenes_utils
    data_path = data_path / version
    save_path = save_path / version
    assert version in ['v1.0-trainval', 'v1.0-test', 'v1.0-mini']
    if version == 'v1.0-trainval':
        train_scenes = splits.train
        val_scenes = splits.val
    elif version == 'v1.0-test':
        train_scenes = splits.test
        val_scenes = []
    elif version == 'v1.0-mini':
        train_scenes = splits.mini_train
        val_scenes = splits.mini_val
    else:
        raise NotImplementedError

    nusc = NuScenes(version=version, dataroot=data_path, verbose=True)
    available_scenes = nuscenes_utils.get_available_scenes(nusc)
    available_scene_names = [s['name'] for s in available_scenes]
    train_scenes = list(filter(lambda x: x in available_scene_names, train_scenes))
    val_scenes = list(filter(lambda x: x in available_scene_names, val_scenes))
    train_scenes = set([available_scenes[available_scene_names.index(s)]['token'] for s in train_scenes])
    val_scenes = set([available_scenes[available_scene_names.index(s)]['token'] for s in val_scenes])

    print('%s: train scene(%d), val scene(%d)' % (version, len(train_scenes), len(val_scenes)))

    train_nusc_infos, val_nusc_infos = nuscenes_utils.fill_trainval_infos(
        data_path=data_path, nusc=nusc, train_scenes=train_scenes, val_scenes=val_scenes,
        test='test' in version, max_sweeps=max_sweeps
    )

    if version == 'v1.0-test':
        print('test sample: %d' % len(train_nusc_infos))
        with open(save_path / f'nuscenes_infos_{max_sweeps}sweeps_test.pkl', 'wb') as f:
            pickle.dump(train_nusc_infos, f)
    else:
        print('train sample: %d, val sample: %d' % (len(train_nusc_infos), len(val_nusc_infos)))
        with open(save_path / f'nuscenes_infos_{max_sweeps}sweeps_train.pkl', 'wb') as f:
            pickle.dump(train_nusc_infos, f)
        with open(save_path / f'nuscenes_infos_{max_sweeps}sweeps_val.pkl', 'wb') as f:
            pickle.dump(val_nusc_infos, f)


if __name__ == '__main__':
    import yaml
    import argparse
    from pathlib import Path
    from easydict import EasyDict

    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config of dataset')
    parser.add_argument('--func', type=str, default='create_nuscenes_infos', help='')
    parser.add_argument('--version', type=str, default='v1.0-trainval', help='')
    args = parser.parse_args()

    if args.func == 'create_nuscenes_infos':
        dataset_cfg = EasyDict(yaml.full_load(open(args.cfg_file)))
        ROOT_DIR = (Path(__file__).resolve().parent / '../../../').resolve()
        dataset_cfg.VERSION = args.version
        create_nuscenes_info(
            version=dataset_cfg.VERSION,
            data_path=ROOT_DIR / 'data' / 'nuscenes',
            save_path=ROOT_DIR / 'data' / 'nuscenes',
            max_sweeps=dataset_cfg.MAX_SWEEPS,
        )

        nuscenes_dataset = NuScenesDataset(
            dataset_cfg=dataset_cfg, class_names=None,
            root_path=ROOT_DIR / 'data' / 'nuscenes',
            logger=common_utils.create_logger(), training=True
        )
        nuscenes_dataset.create_groundtruth_database(max_sweeps=dataset_cfg.MAX_SWEEPS)
