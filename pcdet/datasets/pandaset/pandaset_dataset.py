"""
    Dataset from Pandaset (Hesai)
"""

import copy
import pickle
import os
try:
    import pandas as pd
    import pandaset as ps
except:
    pass 
import numpy as np

from ..dataset import DatasetTemplate
from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from ...utils import conf_calib_utils


import torch


def pose_dict_to_numpy(pose):
    """
        Conert pandaset pose dict to a numpy vector in order to pass it through the network
    """
    pose_np = [pose["position"]["x"],
               pose["position"]["y"],
               pose["position"]["z"],
               pose["heading"]["w"],
               pose["heading"]["x"],
               pose["heading"]["y"],
               pose["heading"]["z"]]

    return pose_np


def pose_numpy_to_dict(pose):
    """
        Conert pandaset pose dict to a numpy vector in order to pass it through the network
    """
    pose_dict = {'position':
                    {'x': pose[0],
                     'y': pose[1],
                     'z': pose[2]},
                 'heading':
                    {'w': pose[3],
                     'x': pose[4],
                     'y': pose[5],
                     'z': pose[6]}}

    return pose_dict



def fov_mask(boxes, fov_degree, heading_degree):
    """Which boxes fall inside a forward cone of `fov_degree` centred on `heading_degree`.

    Thin wrapper over DatasetTemplate.extract_fov_gt so the empty case is handled once:
    rotate_points_along_z is not safe on a zero-row array.
    """
    boxes = np.asarray(boxes)
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool)
    return DatasetTemplate.extract_fov_gt(boxes[:, :7].astype(np.float64),
                                          fov_degree, heading_degree)


def cone_point_mask(points, fov_degree, heading_degree=0.0):
    """Which points fall inside the forward cone of `fov_degree` about `heading_degree`, by the same test as
    DatasetTemplate.extract_fov_gt (the cone every PandarGT-cone evaluation scores in): rotate by -heading, keep
    |atan2(y, x)| < fov / 2 and x > 0. A cone of 360 degrees or more keeps every point (the identity setting)."""
    points = np.asarray(points)
    if fov_degree >= 360.0:
        return np.ones(len(points), dtype=bool)
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    a = -heading_degree / 180.0 * np.pi
    x, y = points[:, 0].astype(np.float64), points[:, 1].astype(np.float64)
    # common_utils.rotate_points_along_z by angle a: x' = x cos a - y sin a, y' = x sin a + y cos a
    xr = x * np.cos(a) - y * np.sin(a)
    yr = x * np.sin(a) + y * np.cos(a)
    return (np.abs(np.arctan2(yr, xr)) < fov_degree / 180.0 * np.pi / 2) & (xr > 0)


def filter_annos_to_fov(annos, box_key, keys, fov_degree, heading_degree):
    """Restrict each anno's per-box arrays to the cone. Returns (kept, total)."""
    kept = total = 0
    for anno in annos:
        boxes = anno.get(box_key, None)
        if boxes is None:
            continue
        m = fov_mask(boxes, fov_degree, heading_degree)
        total += len(m)
        kept += int(m.sum())
        for k in keys:
            v = anno.get(k, None)
            if v is None:
                continue
            v = np.asarray(v)
            # Only arrays indexed BY BOX. A length coincidence would otherwise mangle a
            # fixed-width field - `pose` is 7 numbers, and a frame can hold 7 boxes.
            if v.ndim >= 1 and len(v) == len(m):
                anno[k] = v[m]
    return kept, total


class PandasetDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, model_ontology=None):
        """
        Args:
            root_path:
            dataset_cfg:
            class_names:
            training:
            logger:
        """
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger,
            model_ontology=model_ontology
        )
        if root_path is None:
            root_path = self.dataset_cfg.DATA_PATH
        self.dataset = ps.DataSet(os.path.join(root_path, 'dataset'))
        self.split = self.dataset_cfg.DATA_SPLIT[self.mode]
        self.pandaset_infos = []
        self.include_pandaset_infos(self.mode)

        self.logger = logger

        # Sweep accumulation over NEIGHBOURING ANNOTATED FRAMES. PandaSet has no non-annotated
        # intermediate scans - 103 sequences of 80 frames at exactly 10 Hz, every frame labelled -
        # so a "sweep" here is the previous frame of the same sequence, found by (sequence, frame)
        # because a split can hold a subset and the infos are not promised to be in frame order.
        from ..motion_compensation import build_sequence_index, should_compensate
        self._frame_index = build_sequence_index(
            self.pandaset_infos, lambda i: i['sequence'], lambda i: i['frame_idx'])
        self._compensate = should_compensate(self.dataset_cfg, self.training, self.logger)
        self._compensate_classes = set(
            self.dataset_cfg.get('GT_BOXES_MOTION_COMPENSATION_CLASSES', [])) or None
        self.draw_conf_calib_curve = self.dataset_cfg.get('DRAW_CONF_CALIB_CURVE', False)
        self.run_conf_calib = self.dataset_cfg.get('RUN_CONF_CALIB', False)

        # RING_PATTERN / RING_FOV_CUT (opt-in, training only; experiments_md 20261010_05): thin the Pandar64 scan by
        # its laser channels, read from a per-frame label cache (pandaset_rings.py). RING_PATTERN renders a target
        # sensor's published scan pattern; RING_FOV_CUT only drops the channels outside the target's vertical field
        # of view - the per-bin control's half of the same cut. Labels index ONE raw frame in stored order, so both
        # need the device-0 cloud of a single frame.
        self.ring_pattern_cfg = self.dataset_cfg.get('RING_PATTERN', None)
        self.ring_fov_cut_cfg = self.dataset_cfg.get('RING_FOV_CUT', None)
        ring_cfg = self.ring_pattern_cfg or self.ring_fov_cut_cfg
        if ring_cfg is not None:
            assert self.ring_pattern_cfg is None or self.ring_fov_cut_cfg is None, \
                'RING_PATTERN applies its own field-of-view limit; RING_FOV_CUT is for a row without it'
            assert self.dataset_cfg.get('LIDAR_DEVICE', 0) == 0, 'channel labels exist for the Pandar64 (device 0) only'
            assert (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, \
                'channel labels index one frame in its own pose; accumulated sweeps have no single stored order'
            assert os.path.isdir(ring_cfg['LABEL_CACHE']), 'no ring label cache at %s' % ring_cfg['LABEL_CACHE']
        # RING_FOV_CUT.APPLY_AT_EVAL (ANALYSIS, off by default; experiments_md 20261003_05 §5 item 133 M): cut the EVALUATION
        # cloud to the same channels too, as Waymo's RING_PATTERN.APPLY_AT_EVAL, to score on val cut the way h^eq trained.
        self.ring_fov_cut_at_eval = bool(self.ring_fov_cut_cfg is not None and self.ring_fov_cut_cfg.get('APPLY_AT_EVAL', False))
        if self.ring_fov_cut_at_eval:
            assert self.dataset_cfg.get('EVAL_RING_THIN', None) is None, \
                'RING_FOV_CUT.APPLY_AT_EVAL and EVAL_RING_THIN both index the stored order of one evaluation scan'
        # EVAL_RING_THIN (ANALYSIS, evaluation only; absent = unchanged): cut the EVALUATION scan's pattern by its laser
        # channels (pandaset_rings.eval_thin_mask: lines / columns / azimuth bins, their count-matched random controls,
        # the HDL-32E render, channel-elevation cuts); experiments_md 20261011_03, the PandaSet oracle-degradation table.
        self.eval_ring_thin_cfg = self.dataset_cfg.get('EVAL_RING_THIN', None)
        if self.eval_ring_thin_cfg is not None:
            assert self.dataset_cfg.get('LIDAR_DEVICE', 0) == 0, 'channel labels exist for the Pandar64 (device 0) only'
            assert (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, 'EVAL_RING_THIN cuts one stored scan'
            assert os.path.isdir(self.eval_ring_thin_cfg['LABEL_CACHE']), \
                'no ring label cache at %s' % self.eval_ring_thin_cfg['LABEL_CACHE']

    def include_pandaset_infos(self, mode):
        if self.logger is not None:
            self.logger.info('Loading PandaSet dataset')
        pandaset_infos = []

        for info_path in self.dataset_cfg.INFO_PATH[mode]:
            info_path = os.path.join(self.root_path, info_path)
            if not os.path.exists(info_path):
                continue
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                pandaset_infos.extend(infos)

        self.pandaset_infos.extend(pandaset_infos)

        if self.logger is not None:
            self.logger.info('Total samples for PandaSet dataset ({}): {}'.format(self.mode, len(pandaset_infos)))


    def set_split(self, split):
        self.sequences = self.dataset_cfg.SEQUENCES[split]
        self.split = split


    def __len__(self):
        return len(self.pandaset_infos)


    def __getitem__(self, index):
        """
        To support a custom dataset, implement this function to load the raw data (and labels), then transform them to
        the unified normative coordinate (x pointing forward, z pointing upwards) and call the function self.prepare_data() to process the data and send them
        to the model.

        Args:
            index:

        Returns:

        """
        info = self.pandaset_infos[index]
        seq_idx = info['sequence']

        pose = self._get_pose(info)
        points = self._get_points_with_sweeps(info, pose)
        if self.dataset_cfg.get('SHIFT_COOR', None):
            points[:, 0:3] += np.array(self.dataset_cfg.SHIFT_COOR, dtype=np.float32)
        # EVAL_FACTOR_SWAP (ANALYSIS, evaluation only; absent = unchanged; experiments_md 20261003_05 §5 item 133 M):
        # RANGE_KEEP on the EVALUATION cloud (lattice_swap.eval_range_keep), in the shifted loader frame where the
        # training rows' sample_points_hist_based binned (SHIFT_COOR is z only); keyed by (sequence, frame).
        eval_swap = self.dataset_cfg.get('EVAL_FACTOR_SWAP', None)
        if eval_swap is not None and not self.training:
            from ..lattice_swap import eval_range_keep
            points = eval_range_keep(points, eval_swap, '%s/%02d' % (seq_idx, int(info['frame_idx'])))
        # POINT_CONE_CROP (ANALYSIS, opt-in, absent = unchanged; experiments_md 20261003_05 §5 item 79): keep only the
        # points inside the cone {DEGREE, HEADING}, by the test the cone evaluations use, about the shifted origin as the
        # boxes' cone test is. Set by analysis/adabn_eval.py --stats_point_crop on its statistics loader only.
        crop = self.dataset_cfg.get('POINT_CONE_CROP', None)
        if crop is not None:
            points = points[cone_point_mask(points, float(crop['DEGREE']), float(crop.get('HEADING', 0.0)))]

        boxes, labels, zrot_world_to_ego = self._get_annotations(info, pose)
        if self.dataset_cfg.get('SHIFT_COOR', None):
            boxes[:, 0:3] += self.dataset_cfg.SHIFT_COOR

        pose_np = pose_dict_to_numpy(pose)

        input_dict = {'points': points,
                      'gt_boxes': boxes,
                      'gt_names': labels,
                      'sequence': int(seq_idx),
                      'frame_id': info['frame_idx'],
                      'zrot_world_to_ego': zrot_world_to_ego,
                      'pose': pose_dict_to_numpy(pose)
                     }
        # seq_idx is converted to int because strings can't be passed to
        # the gpu in pytorch
        # zrot_world_to_ego is propagated in order to be able to transform the
        # predicted yaws back to world coordinates

        # TRAIN_FACTOR_SWAP (ANALYSIS, training only; absent = unchanged): one generative factor of the TRAINING data
        # set to its nuScenes value, for the factor-swap oracles (loader_factor_swap.py; experiments_md 20261003_05 §5
        # item 34). Here, with points and boxes both shifted; draws keyed by (sequence, frame), never by dataset index.
        swap = self.dataset_cfg.get('TRAIN_FACTOR_SWAP', None) if self.training else None
        if swap is not None:
            from .. import loader_factor_swap
            loader_factor_swap.check_dataset_cfg(self.dataset_cfg, self.class_names, 'pandaset')
            input_dict = loader_factor_swap.apply(input_dict, swap, self.class_names,
                                                  self.map_ontology_dataset_to_model,
                                                  '%s/%02d' % (seq_idx, int(info['frame_idx'])), 'pandaset')

        # delete default label
        if self.dataset_cfg.get('USE_PSEUDO_LABEL', None) and self.training:
            input_dict['gt_boxes'] = None

        # load saved pseudo label for unlabel data
        if self.dataset_cfg.get('USE_PSEUDO_LABEL', None) and self.training:
            self.fill_pseudo_labels(input_dict)

        data_dict = self.prepare_data(data_dict=input_dict)
        if swap is not None:
            data_dict.pop('num_points_in_gt', None)     # set by the swap for the zero-point filter; not collatable

        return data_dict


    def _get_pose(self, info):
        seq_idx = info['sequence']
        # get pose for world to ego frame transformation
        if self.dataset[seq_idx].lidar.poses is None:
            self.dataset[seq_idx].lidar._load_poses()

        pose = self.dataset[seq_idx].lidar.poses[info['frame_idx']]

        return pose


    def _tracked_boxes(self, info, pose):
        """That frame's boxes in `pose`'s ego frame, keyed by track id."""
        boxes, labels, _, uuids = self._get_annotations(info, pose, return_uuids=True)
        out = {}
        for box, lab, uid in zip(boxes, labels, uuids):
            if uid is None or (self._compensate_classes and lab not in self._compensate_classes):
                continue
            out[uid] = np.asarray(box, dtype=np.float64)
        return out

    def _get_points_with_sweeps(self, info, pose):
        """The anchor frame plus `MAX_SWEEPS - 1` preceding frames, in the anchor's ego frame.

        The accumulation itself is nearly free: PandaSet stores its points in WORLD coordinates
        and `_get_lidar_points` converts world -> ego with whatever pose it is handed, so passing
        the ANCHOR's pose for a neighbouring frame already places that frame's returns in the
        anchor frame. There is no relative-transform chain to get wrong.

        Cost is I/O, not memory: each extra frame is one more points pickle, plus one more cuboids
        pickle when compensating. PandaSet is the loader that stalls (46.5% data-wait before its
        NUM_WORKERS was raised to 8), so depth multiplies the thing that was already the
        bottleneck.
        """
        points = self._get_lidar_points(info, pose)
        max_sweeps = self.dataset_cfg.get('MAX_SWEEPS', 1) or 1
        if max_sweeps <= 1:
            return points

        from ..motion_compensation import move_points_between_boxes, preceding_frames
        boxes_now = self._tracked_boxes(info, pose) if self._compensate else None
        out = [points]
        for j in preceding_frames(self._frame_index, info['sequence'], info['frame_idx'],
                                  max_sweeps):
            sweep_info = self.pandaset_infos[j]
            pts = self._get_lidar_points(sweep_info, pose)
            if boxes_now:
                # Every frame is annotated, so the sweep's boxes are a direct read - no
                # interpolation, unlike the 2 Hz-keyframe datasets.
                pts = move_points_between_boxes(
                    pts, self._tracked_boxes(sweep_info, pose), boxes_now)
            out.append(pts)
        return np.concatenate(out)

    def _get_lidar_points(self, info, pose):
        """
        Get lidar in the unified normative coordinate system for a given frame
        The intensity is normalized to fit [0-1] range (pandaset intensity is in [0-255] range)
        """
        # get lidar points
        lidar_frame = pd.read_pickle(info['lidar_path'])
        # get points for the required lidar(s) only
        device = self.dataset_cfg.get('LIDAR_DEVICE', 0)
        if device != -1:
            lidar_frame = lidar_frame[lidar_frame.d == device]
        world_points = lidar_frame.to_numpy()
        # There seems to be issues with the automatic deletion of pandas datasets sometimes
        del lidar_frame

        points_loc = world_points[:, :3]
        points_int = world_points[:, 3]

        # nromalize intensity
        points_int = points_int / 255

        ego_points = ps.geometry.lidar_points_to_ego(points_loc, pose)
        if (self.training or getattr(self, 'ring_fov_cut_at_eval', False)) and \
                (self.ring_pattern_cfg is not None or self.ring_fov_cut_cfg is not None):
            # In PandaSet ego axes, before the axis swap, SHIFT_COOR and any augmentation; keyed by the frame's
            # (sequence, frame_idx), never by dataset index.
            keep = self._ring_keep_mask(info, ego_points)
            ego_points, points_int = ego_points[keep], points_int[keep]
        if not self.training and self.eval_ring_thin_cfg is not None:
            keep = self._eval_ring_thin_mask(info, ego_points)
            ego_points, points_int = ego_points[keep], points_int[keep]
        swap = self.dataset_cfg.get('TRAIN_FACTOR_SWAP', None) if self.training else None
        if swap is not None and swap.get('REFLECTION_DROP', None) is not None:
            # TRAIN_FACTOR_SWAP.REFLECTION_DROP (R11 / R11r, experiments_md 20261003_05 §5 item 35g; absent = unchanged):
            # in PandaSet ego axes about the fitted sensor origin (M1's frame), before the axis swap, SHIFT_COOR and any
            # augmentation; keyed by (sequence, frame). The boxes it empties fall to prepare_data's recount.
            # The origin is the device's own: Pandar64's, or PandarGT's for LIDAR_DEVICE 1 (item 172).
            from .pandaset_rings import ORIGIN
            from .pandargt_sweeps import ORIGIN_GT
            from ..reflection_drop import keep_mask
            assert device in (0, 1), 'REFLECTION_DROP needs one device (LIDAR_DEVICE 0 or 1), got %s' % device
            origin = ORIGIN_GT if device == 1 else ORIGIN
            keep = keep_mask(np.asarray(ego_points, dtype=np.float64) - origin, points_int, swap['REFLECTION_DROP'],
                             '%s/%02d' % (info['sequence'], int(info['frame_idx'])))[0]
            ego_points, points_int = ego_points[keep], points_int[keep]
        # Pandaset ego coordinates are:
        # - x pointing to the right
        # - y pointing to the front
        # - z pointing up
        # Normative coordinates are:
        # - x pointing foreward
        # - y pointings to the left
        # - z pointing to the top
        # So a transformation is required to the match the normative coordinates
        ego_points = ego_points[:, [1, 0, 2]] # switch x and y
        ego_points[:, 1] = - ego_points[:, 1] # revert y axis

        return np.append(ego_points, np.expand_dims(points_int, axis=1), axis=1).astype(np.float32)


    def _ring_keep_mask(self, info, ego_points):
        """RING_PATTERN / RING_FOV_CUT keep mask over one frame's device-0 points (stored order, PandaSet ego axes)."""
        from .pandaset_rings import load_cached_labels, ring_pattern_points, channels_in_fov
        cfg = self.ring_pattern_cfg if self.ring_pattern_cfg is not None else self.ring_fov_cut_cfg
        labels = load_cached_labels(cfg['LABEL_CACHE'], info['sequence'], info['frame_idx'], len(ego_points))
        if self.ring_pattern_cfg is not None:
            return ring_pattern_points(ego_points, labels, cfg)
        return np.isin(labels, channels_in_fov(cfg['TARGET_FOV_DEG'], cfg['SPACING_DEG']))

    def _eval_ring_thin_mask(self, info, ego_points):
        """EVAL_RING_THIN keep mask over one evaluation frame's device-0 points; random draws are seeded by the frame
        (sequence, frame_idx), so every arm and every rerun cuts a frame the same way; DRAW k >= 1 redraws them (absent /
        0 = the original seed; eval_cut_rng.py, experiments_md 20261003_05 §5 item 30)."""
        from ..eval_cut_rng import eval_cut_rng
        from .pandaset_rings import load_cached_labels, eval_thin_mask
        cfg = self.eval_ring_thin_cfg
        labels = load_cached_labels(cfg['LABEL_CACHE'], info['sequence'], info['frame_idx'], len(ego_points))
        rng = eval_cut_rng('%s/%02d' % (info['sequence'], int(info['frame_idx'])), cfg.get('DRAW', None))
        return eval_thin_mask(ego_points, labels, cfg, rng)

    def _get_annotations(self, info, pose, return_uuids=False):
        """
        Get box informations in the unified normative coordinate system for a given frame

        `pose` is a free parameter, not necessarily this frame's own: PandaSet stores cuboid
        positions in WORLD coordinates, so passing another frame's pose expresses these boxes in
        THAT frame's ego coordinates. Accumulation relies on exactly that.

        With `return_uuids`, also returns the per-cuboid `uuid`, which is PandaSet's track id -
        the devkit documents it as staying the same on every frame an object is tracked in, and
        it measures 100% persistent between consecutive frames on the data here.
        """

        # get boxes
        cuboids = pd.read_pickle(info["cuboids_path"])
        device = self.dataset_cfg.get('LIDAR_DEVICE', 0)
        if device != -1:
            # keep cuboids that are seen by a given device
            cuboids = cuboids[cuboids["cuboids.sensor_id"] != 1 - device]

        xs = cuboids['position.x'].to_numpy()
        ys = cuboids['position.y'].to_numpy()
        zs = cuboids['position.z'].to_numpy()
        dxs = cuboids['dimensions.x'].to_numpy()
        dys = cuboids['dimensions.y'].to_numpy()
        dzs = cuboids['dimensions.z'].to_numpy()
        yaws = cuboids['yaw'].to_numpy()
        labels = cuboids['label'].to_numpy()
        uuids = cuboids['uuid'].to_numpy() if return_uuids else None

        del cuboids  # There seem to be issues with the automatic deletion of pandas datasets sometimes

        labels = np.array([self.dataset_cfg.TRAINING_CATEGORIES.get(lab, lab)
                           for lab in labels] )

        # Compute the center points coordinates in ego coordinates
        centers = np.vstack([xs, ys, zs]).T
        ego_centers = ps.geometry.lidar_points_to_ego(centers, pose)

        # Compute the yaw in ego coordinates
        # The following implementation supposes that the pitch of the car is
        # negligible compared to its yaw, in order to be able to express the
        # bbox coordinates in the ego coordinate system with an {axis aligned
        # box + yaw} only representation
        yaxis_points_from_pose = ps.geometry.lidar_points_to_ego(np.array([[0, 0, 0], [0, 1., 0]]), pose)
        yaxis_from_pose = yaxis_points_from_pose[1, :] - yaxis_points_from_pose[0, :]

        # if yaxis_from_pose[-1] >= 10**-1:
        #     if self.logger is not None:
        #         self.logger.warning("The car's pitch is supposed to be negligible " +
        #                             "sin(pitch) is >= 10**-1 ({})".format(yaxis_from_pose[-1]))

        # rotation angle in rads of the y axis around thz z axis
        zrot_world_to_ego = np.arctan2(-yaxis_from_pose[0], yaxis_from_pose[1])
        ego_yaws = yaws + zrot_world_to_ego

        # Pandaset ego coordinates are:
        # - x pointing to the right
        # - y pointing to the front
        # - z pointing up
        # Normative coordinates are:
        # - x pointing foreward
        # - y pointings to the left
        # - z pointing to the top
        # So a transformation is required to the match the normative coordinates
        ego_xs = ego_centers[:, 1]
        ego_ys = -ego_centers[:, 0]
        ego_zs = ego_centers[:, 2]
        ego_dxs = dys
        ego_dys = dxs  # stays >= 0
        ego_dzs = dzs
        ego_boxes = np.vstack([ego_xs, ego_ys, ego_zs, ego_dxs, ego_dys, ego_dzs, ego_yaws]).T
        if return_uuids:
            return ego_boxes.astype(np.float32), labels, zrot_world_to_ego, uuids
        return ego_boxes.astype(np.float32), labels, zrot_world_to_ego


    def get_infos(self):
        """
        Generate the dataset infos dict for each sample of the dataset.
        For each sample, this dict contains:
            - the sequence index
            - the frame index
            - the path to the lidar data
            - the path to the bounding box annotations
        """
        infos = []
        for seq in self.sequences:
            s = self.dataset[seq]
            s.load_lidar()
            if len(s.lidar.data) > 100:
                raise ValueError("The implementation for this dataset assumes that each sequence is " +
                                 "no longer than 100 frames. The current sequence has {}".format(len(s.lidar.data)))
            info = [{'sequence': seq,
                     'frame_idx': ii,
                     'lidar_path': os.path.join(self.root_path, 'dataset', seq, 'lidar', ("{:02d}.pkl.gz".format(ii))),
                     'cuboids_path': os.path.join(self.root_path, 'dataset', seq,
                                                  'annotations', 'cuboids', ("{:02d}.pkl.gz".format(ii)))
                    } for ii in range(len(s.lidar.data))]
            infos.extend(info)
            del self.dataset._sequences[seq]

        return infos


    def create_groundtruth_database(self, info_path=None, used_classes=None, split='train'):
        database_save_path = os.path.join(self.root_path,
                'gt_database' if split == 'train' else 'gt_database_{}'.format(split))
        db_info_save_path = os.path.join(self.root_path,
                'pandaset_dbinfos_{}.pkl'.format(split))

        os.makedirs(database_save_path, exist_ok=True)
        all_db_infos = {}

        with open(info_path, 'rb') as f:
            infos = pickle.load(f)

        for k in range(len(infos)):
            print('gt_database sample: %d/%d' % (k + 1, len(infos)))
            info = infos[k]
            sample_idx = info['frame_idx']
            pose = self._get_pose(info)
            points = self._get_lidar_points(info, pose)
            gt_boxes, names, _ = self._get_annotations(info, pose)

            num_obj = gt_boxes.shape[0]

            point_indices = roiaware_pool3d_utils.points_in_boxes_cpu(
                torch.from_numpy(points[:, 0:3]), torch.from_numpy(gt_boxes)
            ).numpy()  # (nboxes, npoints)

            for i in range(num_obj):
                tmp_name = names[i].replace("/", "").replace(" ", "")
                filename = '%s_%s_%d.bin' % (sample_idx, tmp_name, i)
                filepath = os.path.join(database_save_path, filename)
                gt_points = points[point_indices[i] > 0]
                gt_points[:, :3] -= gt_boxes[i, :3]
                with open(filepath, 'wb') as f:
                    gt_points.tofile(f)

                if (used_classes is None) or names[i] in used_classes:
                    db_path = os.path.relpath(filepath, self.root_path)  # gt_database/xxxxx.bin
                    db_info = {'name': names[i], 'path': db_path, 'gt_idx': i,
                               'box3d_lidar': gt_boxes[i], 'num_points_in_gt': gt_points.shape[0],
                               'difficulty': -1}
                    if names[i] in all_db_infos:
                        all_db_infos[names[i]].append(db_info)
                    else:
                        all_db_infos[names[i]] = [db_info]
        for k, v in all_db_infos.items():
            print('Database %s: %d' % (k, len(v)))

        with open(db_info_save_path, 'wb') as f:
            pickle.dump(all_db_infos, f)


    def kitti_eval(self, eval_det_annos, eval_gt_annos, class_names):
        from ..kitti.kitti_object_eval_python import eval as kitti_eval
        from ..kitti import kitti_utils

        map_name_to_kitti = {
            'Car': 'Car',
            'Pedestrian': 'Pedestrian',
            'Pedestrian with Object': 'Pedestrian',
            'Pickup Truck': 'Truck',
            'Medium-sized Truck': 'Truck',
            'Semi-truck': 'Truck',
            'Motorized Scooter': 'Cyclist',
            'Bicycle': 'Cyclist',
            'Cyclist': 'Cyclist', # passthrough if already remapped upstream
        }
        # Restrict evaluation to what the sensor can actually see.
        #
        # PandaSet labels the full 360 degrees regardless of which device is loaded, and
        # `cuboids.sensor_id` does not restrict them (device-0 and device-1 GT are near-identical).
        # For PandarGT, a forward flash lidar covering about +-29 degrees, that means 41.7% of its
        # GT boxes contain zero points - and the zero-point GT filter in dataset.py is guarded by
        # `if self.training:`, so at evaluation they survive and score as false negatives. Recall
        # against that target is capped near 58% no matter how good the detector is, and no
        # accumulation depth changes it: a box outside the cone is never illuminated at any N.
        #
        # This is the same correction KITTI already gets - its GT is camera-FOV-only, and
        # kitti_dataset.py drops predictions outside that FOV so the model is not charged for a
        # region its labels never covered. Here the asymmetry runs the other way (labels wider than
        # the sensor), so the GT is what has to be cut.
        #
        # BOTH sides are filtered. Cutting GT alone would leave predictions in the excluded region
        # with nothing to match, turning them into false positives and charging the model for a
        # region the metric has just declared out of scope.
        if self.dataset_cfg.get('EVAL_FOV_FILTER', False):
            deg = float(self.dataset_cfg.get('EVAL_FOV_DEGREE', 60.0))
            heading = float(self.dataset_cfg.get('EVAL_FOV_HEADING', 0.0))
            gk, gt_tot = filter_annos_to_fov(eval_gt_annos, 'gt_boxes',
                                             ('gt_boxes', 'gt_names'), deg, heading)
            dk, d_tot = filter_annos_to_fov(eval_det_annos, 'boxes_lidar',
                                            ('boxes_lidar', 'name', 'score', 'pred_labels'),
                                            deg, heading)
            self.logger.info(
                'EVAL_FOV_FILTER %.1f deg about heading %.1f: GT %d -> %d (%.1f%% dropped), '
                'predictions %d -> %d (%.1f%% dropped)'
                % (deg, heading, gt_tot, gk, 100.0 * (1 - gk / max(gt_tot, 1)),
                   d_tot, dk, 100.0 * (1 - dk / max(d_tot, 1))))

        self.logger.info("len(eval_det_annos): {}".format(len(eval_det_annos)))
        # self.logger.info("len(eval_det_annos[name]): {}".format(len(eval_det_annos['name'])))
        kitti_utils.transform_annotations_to_kitti_format(eval_det_annos, map_name_to_kitti=map_name_to_kitti)
        # self.logger.info("kitti eval_det_annos.shape: {}".format(eval_det_annos.shape))
        kitti_utils.transform_annotations_to_kitti_format(
            eval_gt_annos, map_name_to_kitti=map_name_to_kitti,
            info_with_fakelidar=self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False)
        )
        kitti_class_names = [map_name_to_kitti[x] for x in class_names]

        if self.draw_conf_calib_curve:
            conf_calib_utils.generate_calibration_curve(eval_det_annos, eval_gt_annos, kitti_class_names, dataset_name="pandaset")
        if self.run_conf_calib:
            conf_calib_utils.run_platt_scaling(eval_det_annos, eval_gt_annos, kitti_class_names, dataset_name="pandaset")

        ap_result_str, ap_dict = kitti_eval.get_official_eval_result(
            gt_annos=eval_gt_annos, dt_annos=eval_det_annos, current_classes=kitti_class_names
        )

        return ap_result_str, ap_dict


    def evaluation(self, det_annos, class_names, **kwargs):
        if kwargs['eval_metric'] == 'kitti':
            eval_det_annos = copy.deepcopy(det_annos)
            eval_gt_annos = []
            for info in self.pandaset_infos:
                seq_idx = info['sequence']
                pose = self._get_pose(info)
                boxes, labels, zrot_world_to_ego = self._get_annotations(info, pose)
                gt_dict = {'gt_boxes': boxes,
                           'gt_names': labels,
                           'sequence': int(seq_idx),
                           'frame_id': info['frame_idx'],
                           'zrot_world_to_ego': zrot_world_to_ego,
                           'pose': pose_dict_to_numpy(pose)
                           }
                eval_gt_annos.append(gt_dict)
            return self.kitti_eval(eval_det_annos, eval_gt_annos, class_names)
        else:
            raise NotImplementedError


def create_pandaset_infos(dataset_cfg, class_names, data_path, save_path):
    """
    Create dataset_infos files in order not to have it in a preprocessed pickle
    file with the info for each sample
    See PandasetDataset.get_infos for further details.
    """
    dataset = PandasetDataset(dataset_cfg=dataset_cfg, class_names=class_names, root_path=data_path, training=False)
    for split in ["train", "val", "test"]:
        print("---------------- Start to generate {} data infos ---------------".format(split))
        dataset.set_split(split)
        infos = dataset.get_infos()
        file_path = os.path.join(save_path, 'pandaset_infos_{}.pkl'.format(split))
        with open(file_path, 'wb') as f:
            pickle.dump(infos, f)
        print("Pandaset info {} file is saved to {}".format(split, file_path))

    print('------------Start create groundtruth database for data augmentation-----------')
    dataset = PandasetDataset(dataset_cfg=dataset_cfg, class_names=class_names, root_path=data_path, training=False)
    dataset.set_split("train")
    dataset.create_groundtruth_database(
        os.path.join(save_path, 'pandaset_infos_train.pkl'),
        split="train"
    )
    print('---------------Data preparation Done---------------')


if __name__ == '__main__':
    import sys
    if sys.argv.__len__() > 1 and sys.argv[1] == 'create_pandaset_infos':
        import yaml
        from pathlib import Path
        from easydict import EasyDict
        dataset_cfg = EasyDict(yaml.safe_load(open(sys.argv[2])))
        ROOT_DIR = (Path(__file__).resolve().parent / '../../../').resolve()
        create_pandaset_infos(
            dataset_cfg=dataset_cfg,
            class_names=['Car', 'Pedestrian', 'Cyclist'],
            data_path=ROOT_DIR / 'data' / 'pandaset',
            save_path=ROOT_DIR / 'data' / 'pandaset'
        )




