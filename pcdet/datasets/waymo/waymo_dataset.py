# OpenPCDet PyTorch Dataloader and Evaluation Tools for Waymo Open Dataset
# Reference https://github.com/open-mmlab/OpenPCDet
# Written by Shaoshuai Shi, Chaoxu Guo
# All Rights Reserved 2019-2020.

import os
import pickle
import copy
import numpy as np
import torch
import multiprocessing
from tqdm import tqdm
from pathlib import Path
from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from ...utils import box_utils, common_utils, conf_calib_utils
from ..dataset import DatasetTemplate


class WaymoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, model_ontology=None):
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger,
            model_ontology=model_ontology
        )
        self.data_path = self.root_path / self.dataset_cfg.PROCESSED_DATA_TAG
        self.split = self.dataset_cfg.DATA_SPLIT[self.mode]
        split_dir = self.root_path / 'ImageSets' / (self.split + '.txt')
        self.sample_sequence_list = [x.strip() for x in open(split_dir).readlines()]

        self.infos = []
        self.include_waymo_data(self.mode)

        self.draw_conf_calib_curve = self.dataset_cfg.get('DRAW_CONF_CALIB_CURVE', False)
        self.run_conf_calib = self.dataset_cfg.get('RUN_CONF_CALIB', False)

        # RING_PATTERN (opt-in, training only): thin the TOP scan to a target sensor's published scan PATTERN -
        # rows at its vertical spacing with a random phase, one point per row per its azimuth step - instead of to a
        # density. Laser rows are recovered from the stored point ORDER (waymo_rings.py), before any shuffle or
        # augmentation, so no ring column has to survive the augmentor. Evaluation clouds are untouched.
        # experiments_md 20261005_01 (Waymo -> nuScenes scan-pattern row).
        self.ring_pattern_cfg = self.dataset_cfg.get('RING_PATTERN', None)
        self._top_calib = None
        # LIT_TRANSLATED (opt-in, training only; absent = unchanged): serve LiT's translated nuScenes-style frame in place
        # of the stored cloud (waymo_lit.py). The zero-point GT filter recounts on it (experiments_md 20261015_02).
        self.lit_cfg = self.dataset_cfg.get('LIT_TRANSLATED', None)
        if self.lit_cfg is not None:
            assert (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, 'LIT_TRANSLATED serves one translated scan'
            assert self.ring_pattern_cfg is None and self.dataset_cfg.get('LIDAR_INDICES', None) is None, \
                'LIT_TRANSLATED replaces the cloud; RING_PATTERN / LIDAR_INDICES would act on a cloud it does not use'
            assert self.lit_cfg.get('DIR', None), 'set LIT_TRANSLATED.DIR (LiT sim_nuscenes directory)'
        # EVAL_TOP_THIN (ANALYSIS, evaluation only; absent = unchanged): thin the TOP block of the EVALUATION cloud by
        # whole scan lines (MODE rows, every STRIDE-th beam) or by a count-matched random draw (MODE random), to ask
        # whether lattice-row coverage is what costs a source-trained model (experiments_md 20261009_02).
        self.eval_top_thin_cfg = self.dataset_cfg.get('EVAL_TOP_THIN', None)
        if self.eval_top_thin_cfg is not None:
            assert (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, 'EVAL_TOP_THIN thins one stored scan'
            assert self.dataset_cfg.get('LIDAR_INDICES', None) is None, 'EVAL_TOP_THIN keeps every lidar; drop LIDAR_INDICES'
            assert self.eval_top_thin_cfg.get('TOP_CALIB', None), 'set EVAL_TOP_THIN.TOP_CALIB'
        # TRAIN_TOP_THIN (ANALYSIS, training only; absent = unchanged): the same cut on the TRAINING cloud, with the
        # zero-point filter recounting on the cut cloud. Waymo -> Waymo at half the scan lines vs a count-matched random
        # cut asks whether TRAINING on full line structure is worth AP on a full-line target (20261009_02 §6).
        self.train_top_thin_cfg = self.dataset_cfg.get('TRAIN_TOP_THIN', None)
        if self.train_top_thin_cfg is not None:
            assert (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, 'TRAIN_TOP_THIN thins one stored scan'
            assert self.dataset_cfg.get('LIDAR_INDICES', None) is None, 'TRAIN_TOP_THIN keeps every lidar; drop LIDAR_INDICES'
            assert self.ring_pattern_cfg is None and self.dataset_cfg.get('BEAM_DISTILL', None) is None \
                and self.dataset_cfg.get('BEAM_DROP', None) is None, 'TRAIN_TOP_THIN and another TOP-row thinning both set'
            assert self.train_top_thin_cfg.get('TOP_CALIB', None), 'set TRAIN_TOP_THIN.TOP_CALIB'
        # TRAIN_BEAM_DOWNSAMPLE {BEAM_PROB: [one keep probability per row index], TOP_CALIB, SIDE_CALIB} (training only;
        # absent = unchanged): released DTS's `random_beam_downsample` on a Waymo SOURCE (experiments_md T05 §5 item 132
        # B2). Every stored point is labelled with its range-image row in its own lidar (TOP from the stored order, side
        # lidars from elevation; waymo_rings.lidar_row_labels), one keep flag is drawn per row index per frame, and a
        # point stays if its row's flag is up. The zero-point filter keeps the STORED counts, as the release (its
        # augmentor runs after that filter), so a box the drop empties stays a positive.
        self.train_beam_downsample_cfg = self.dataset_cfg.get('TRAIN_BEAM_DOWNSAMPLE', None)
        if self.train_beam_downsample_cfg is not None:
            bd = self.train_beam_downsample_cfg
            assert (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, 'TRAIN_BEAM_DOWNSAMPLE drops the rows of one stored scan'
            assert self.dataset_cfg.get('LIDAR_INDICES', None) is None, 'TRAIN_BEAM_DOWNSAMPLE labels all five lidars'
            assert self.ring_pattern_cfg is None and self.train_top_thin_cfg is None \
                and self.dataset_cfg.get('BEAM_DISTILL', None) is None and self.dataset_cfg.get('BEAM_DROP', None) is None \
                and self.dataset_cfg.get('DTS_VIEWS', None) is None and self.dataset_cfg.get('TRAIN_FACTOR_SWAP', None) is None \
                and self.dataset_cfg.get('LIT_TRANSLATED', None) is None, \
                'TRAIN_BEAM_DOWNSAMPLE and another reader of the stored cloud both set'
            assert bd.get('TOP_CALIB', None) and bd.get('SIDE_CALIB', None), 'set TRAIN_BEAM_DOWNSAMPLE.TOP_CALIB and SIDE_CALIB'
            assert len(bd.BEAM_PROB) >= 200, 'side lidars have 200 rows: give a keep probability for each row index'
            assert all(0.0 <= float(p) <= 1.0 for p in bd.BEAM_PROB), 'keep probabilities lie in [0, 1]'
        self._side_calib = None
        if self.ring_pattern_cfg is not None:
            assert (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, \
                'RING_PATTERN thins one TOP scan by its row order; accumulated sweeps have no single order'
            # RING_PATTERN.ELEVATIONS_DEG (opt-in, item 146; absent = unchanged): a fixed table of the target's line
            # elevations in place of SPACING_DEG's uniform lattice (waymo_rings.ring_pattern_mask). Exactly one is given.
            assert (self.ring_pattern_cfg.get('SPACING_DEG', None) is None) != \
                (self.ring_pattern_cfg.get('ELEVATIONS_DEG', None) is None), \
                'RING_PATTERN: give SPACING_DEG or ELEVATIONS_DEG, exactly one'
            if self.ring_pattern_cfg.get('ELEVATIONS_DEG', None) is not None:
                from .waymo_rings import check_elevation_table
                check_elevation_table(self.ring_pattern_cfg.ELEVATIONS_DEG)
        # BEAM_DISTILL / BEAM_DROP on Waymo: the ring labels come from the same stored row order, NOT from
        # `beam_downsample_utils.ring_labels`' elevation clustering, which cannot separate Waymo's TOP rows (per-pixel
        # compensation moves a point's apparent inclination by more than the 0.14 deg row spacing). They are computed
        # in __getitem__ and attached by the `_attach_ring_labels` override below.
        ring_cfg = self.beam_distill_cfg if self.beam_distill_cfg is not None else self.beam_drop_cfg
        if ring_cfg is None:
            # DTS_VIEWS (item 51 row D, experiments_md 20261003_05 §5; absent = unchanged): DTS's two views drop whole TOP
            # rows, so they take the same order-recovered labels; side-lidar points carry -1 and stay in both views.
            ring_cfg = getattr(self, 'dts_views_cfg', None)
        self._ring_cfg = ring_cfg
        self._ring_labels_from_order = ring_cfg is not None
        if self._ring_labels_from_order:
            assert self.ring_pattern_cfg is None, 'RING_PATTERN and BEAM_DISTILL / BEAM_DROP both thin the TOP rows'
            assert ring_cfg.NUM_BEAMS == 64, 'Waymo TOP has 64 rows'
            assert (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, 'ring labels are per stored scan'
            assert ring_cfg.get('TOP_CALIB', None), 'set TOP_CALIB (per-segment TOP inclinations + extrinsic)'

    def set_split(self, split):
        super().__init__(
            dataset_cfg=self.dataset_cfg, class_names=self.class_names, training=self.training,
            root_path=self.root_path, logger=self.logger
        )
        self.split = split
        split_dir = self.root_path / 'ImageSets' / (self.split + '.txt')
        self.sample_sequence_list = [x.strip() for x in open(split_dir).readlines()]
        self.infos = []
        self.include_waymo_data(self.mode)

    def include_waymo_data(self, mode):
        self.logger.info('Loading Waymo dataset')
        waymo_infos = []

        num_skipped_infos = 0
        for k in range(len(self.sample_sequence_list)):
            sequence_name = os.path.splitext(self.sample_sequence_list[k])[0]
            info_path = self.data_path / sequence_name / ('%s.pkl' % sequence_name)
            info_path = self.check_sequence_name_with_all_version(info_path)
            if not info_path.exists():
                num_skipped_infos += 1
                continue
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                waymo_infos.extend(infos)

        self.infos.extend(waymo_infos[:])
        self.logger.info('Total skipped info %s' % num_skipped_infos)
        self.logger.info('Total samples for Waymo dataset: %d' % (len(waymo_infos)))

        # Sweep accumulation reaches for NEIGHBOURING ANNOTATED FRAMES - Waymo has no
        # non-annotated intermediate scans, 798 train sequences of ~198 frames at 10 Hz. Those
        # neighbours must be indexed over the UNSAMPLED list: SAMPLED_INTERVAL keeps every 2nd
        # frame for training, so an index built after it would find no neighbour at all and
        # accumulation would silently be a no-op. The full list is retained only when a config
        # actually accumulates, so MAX_SWEEPS 1 costs nothing.
        from ..motion_compensation import build_sequence_index, should_compensate
        self._compensate = should_compensate(self.dataset_cfg, self.training, self.logger)
        self._compensate_classes = set(
            self.dataset_cfg.get('GT_BOXES_MOTION_COMPENSATION_CLASSES', [])) or None
        if (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) > 1:
            self._sweep_infos = waymo_infos
            self._frame_index = build_sequence_index(
                waymo_infos,
                lambda i: i['point_cloud']['lidar_sequence'],
                lambda i: i['point_cloud']['sample_idx'])
        else:
            self._sweep_infos, self._frame_index = [], {}

        if self.dataset_cfg.SAMPLED_INTERVAL[mode] > 1:
            sampled_waymo_infos = []
            for k in range(0, len(self.infos), self.dataset_cfg.SAMPLED_INTERVAL[mode]):
                sampled_waymo_infos.append(self.infos[k])
            self.infos = sampled_waymo_infos
            self.logger.info('Total sampled samples for Waymo dataset: %d' % len(self.infos))

    @staticmethod
    def check_sequence_name_with_all_version(sequence_file):
        if '_with_camera_labels' not in str(sequence_file) and not sequence_file.exists():
            sequence_file = Path(str(sequence_file)[:-9] + '_with_camera_labels.tfrecord')
        if '_with_camera_labels' in str(sequence_file) and not sequence_file.exists():
            sequence_file = Path(str(sequence_file).replace('_with_camera_labels', ''))

        return sequence_file

    def get_infos(self, raw_data_path, save_path, num_workers=multiprocessing.cpu_count(), has_label=True, sampled_interval=1):
        import concurrent.futures as futures
        from functools import partial
        from . import waymo_utils
        print('---------------The waymo sample interval is %d, total sequecnes is %d-----------------'
              % (sampled_interval, len(self.sample_sequence_list)))

        process_single_sequence = partial(
            waymo_utils.process_single_sequence,
            save_path=save_path, sampled_interval=sampled_interval, has_label=has_label
        )
        sample_sequence_file_list = [
            self.check_sequence_name_with_all_version(raw_data_path / sequence_file)
            for sequence_file in self.sample_sequence_list
        ]

        # process_single_sequence(sample_sequence_file_list[0])
        with futures.ThreadPoolExecutor(num_workers) as executor:
            sequence_infos = list(tqdm(executor.map(process_single_sequence, sample_sequence_file_list),
                                       total=len(sample_sequence_file_list)))
        all_sequences_infos = [item for infos in sequence_infos for item in infos]
        return all_sequences_infos

    def get_lidar(self, sequence_name, sample_idx, num_points_of_each_lidar=None, return_top_mask=False):
        lidar_file = self.data_path / sequence_name / ('%04d.npy' % sample_idx)
        point_features = np.load(lidar_file)  # (N, 7): [x, y, z, intensity, elongation, NLZ_flag]
        # return_top_mask (TRAIN_FACTOR_SWAP.REFLECTION_DROP only; default False = unchanged): also return which of the
        # returned points are the TOP lidar's (the first block of the stored order), carried through the same filters.
        if return_top_mask:
            assert num_points_of_each_lidar is not None and \
                int(np.sum(num_points_of_each_lidar)) == len(point_features), 'per-lidar counts do not match the file'
            is_top = np.arange(len(point_features)) < int(num_points_of_each_lidar[0])

        # LIDAR_INDICES (opt-in; absent = all five lidars, unchanged): keep only the listed lidars,
        # 0 = TOP, in the stored order (lidars sorted by name, each block row-major), sliced by the
        # info's per-lidar counts BEFORE the NLZ filter, which is what those counts describe.
        # Analysis key (experiments_md 20261008_05): a nuScenes-trained model on a TOP-only Waymo.
        lidar_indices = self.dataset_cfg.get('LIDAR_INDICES', None)
        if lidar_indices is not None:
            counts = np.asarray(num_points_of_each_lidar, dtype=np.int64)
            assert counts.sum() == len(point_features), 'per-lidar counts do not match the file'
            ends = np.cumsum(counts); starts = ends - counts
            keep = np.zeros(len(point_features), dtype=bool)
            for i in lidar_indices:
                keep[starts[i]:ends[i]] = True
            point_features = point_features[keep]
            if return_top_mask:
                is_top = is_top[keep]

        points_all, NLZ_flag = point_features[:, 0:5], point_features[:, 5]
        points_all = points_all[NLZ_flag == -1]
        points_all[:, 3] = np.tanh(points_all[:, 3])
        if return_top_mask:
            return points_all, is_top[NLZ_flag == -1]
        return points_all

    def _top_calibration(self, path):
        if self._top_calib is None:
            with open(path, 'rb') as f:
                self._top_calib = pickle.load(f)
        return self._top_calib

    def _raw_frame(self, info):
        pc_info = info['point_cloud']
        return np.load(self.data_path / pc_info['lidar_sequence'] / ('%04d.npy' % pc_info['sample_idx']))

    def get_lidar_beam_downsample(self, info):
        """One training frame after released DTS's per-row beam drop (TRAIN_BEAM_DOWNSAMPLE; waymo_rings.beam_drop_points)."""
        from .waymo_rings import beam_drop_points
        bd = self.train_beam_downsample_cfg
        seq = info['point_cloud']['lidar_sequence']
        if self._side_calib is None:
            with open(bd.SIDE_CALIB, 'rb') as f:
                self._side_calib = pickle.load(f)
        return beam_drop_points(self._raw_frame(info), info['num_points_of_each_lidar'],
                                self._top_calibration(bd.TOP_CALIB)[seq], self._side_calib[seq],
                                list(bd.BEAM_PROB), np.random.default_rng())

    def get_lidar_ring_pattern(self, info):
        """One training frame thinned to RING_PATTERN's scan pattern (see __init__ and waymo_rings.py)."""
        from .waymo_rings import ring_pattern_points
        calib = self._top_calibration(self.ring_pattern_cfg.TOP_CALIB)[info['point_cloud']['lidar_sequence']]
        return ring_pattern_points(self._raw_frame(info), info['num_points_of_each_lidar'], calib, self.ring_pattern_cfg)

    def get_lidar_eval_top_thin(self, info):
        """ANALYSIS: the evaluation frame with its TOP block thinned (EVAL_TOP_THIN; waymo_rings.eval_top_thin_points).
        The random arm is seeded by the frame id, so two scorings of one checkpoint see the same points; EVAL_TOP_THIN.DRAW
        k >= 1 redraws it (absent / 0 = the original seed; eval_cut_rng.py, experiments_md 20261003_05 §5 item 30)."""
        from ..eval_cut_rng import eval_cut_rng
        rng = eval_cut_rng(info['frame_id'], self.eval_top_thin_cfg.get('DRAW', None))
        return self.get_lidar_top_thin(info, self.eval_top_thin_cfg, rng)

    def get_lidar_top_thin(self, info, cfg, rng):
        """One stored frame with its TOP block thinned by `cfg` (EVAL_TOP_THIN or TRAIN_TOP_THIN)."""
        from .waymo_rings import eval_top_thin_points
        calib = self._top_calibration(cfg.TOP_CALIB)[info['point_cloud']['lidar_sequence']]
        if cfg.get('REGION', None) is not None:
            # ANALYSIS (experiments_md 20261010_04 §5.0a; absent = unchanged): thin only INSIDE or only OUTSIDE the
            # frame's boxes from REGION.BOX_FILE (a legal model's predictions; waymo_region_thin.py)
            from .waymo_region_thin import region_top_thin_points
            region = cfg.REGION
            return region_top_thin_points(self._raw_frame(info), info['num_points_of_each_lidar'], calib, cfg.MODE,
                                          self._region_boxes(region.BOX_FILE, info['frame_id']), region.SIDE,
                                          margin_xy=region.MARGIN_XY, margin_z=region.MARGIN_Z,
                                          stride=cfg.get('STRIDE', 2), rng=rng)
        return eval_top_thin_points(self._raw_frame(info), info['num_points_of_each_lidar'], calib, cfg.MODE,
                                    stride=cfg.get('STRIDE', 2), rng=rng, az_res_deg=cfg.get('AZ_RES_DEG', None))

    def _region_boxes(self, box_file, frame_id):
        """The REGION box-file entry of one frame ({frame_id: {'boxes', 'labels'}}, loaded once per process). A frame
        missing from the file is an error, not an empty region: every evaluated frame must have been predicted."""
        if getattr(self, '_region_box_path', None) != box_file:
            import pickle
            with open(box_file, 'rb') as f:
                self._region_box_table = pickle.load(f)
            self._region_box_path = box_file
        if frame_id not in self._region_box_table:
            raise KeyError('frame %s is not in REGION.BOX_FILE %s' % (frame_id, box_file))
        return self._region_box_table[frame_id]

    def get_lidar_with_ring_labels(self, info):
        """(points, ring label per point) for BEAM_DISTILL / BEAM_DROP / DTS_VIEWS: TOP rows from the stored order, side lidars -1."""
        from .waymo_rings import ring_labelled_points
        calib = self._top_calibration(self._ring_cfg.TOP_CALIB)[info['point_cloud']['lidar_sequence']]
        return ring_labelled_points(self._raw_frame(info), info['num_points_of_each_lidar'], calib)

    def _attach_ring_labels(self, data_dict, ring_cfg):
        """Append the order-recovered ring labels __getitem__ computed (the base class would cluster elevations)."""
        label = data_dict.pop('waymo_ring_label', None)
        assert label is not None and len(label) == len(data_dict['points']), \
            'Waymo ring labels must come from get_lidar_with_ring_labels (stored row order); elevation clustering ' \
            'does not recover Waymo TOP rows'
        points = data_dict['points']
        data_dict['points'] = np.concatenate([points, label.reshape(-1, 1).astype(points.dtype)], axis=1)
        return data_dict

    def _tracked_boxes(self, info, S_anchor):
        """That frame's boxes in the anchor's vehicle frame, keyed by Waymo's `obj_ids` track id."""
        from ..motion_compensation import boxes_to_frame
        annos = info.get('annos', None)
        if not annos or 'obj_ids' not in annos:
            return {}
        return boxes_to_frame(
            np.asarray(annos['gt_boxes_lidar'])[:, :7], np.asarray(annos['name']),
            list(annos['obj_ids']), np.linalg.inv(np.asarray(info['pose'])), S_anchor,
            self._compensate_classes)

    def get_lidar_with_sweeps(self, info):
        """The anchor frame plus `MAX_SWEEPS - 1` preceding frames, in the anchor's vehicle frame.

        `info['pose']` is vehicle -> global, so the global -> vehicle transform is its inverse and
        a neighbour reaches the anchor by `inv(pose_anchor) @ pose_j`. Measured ego motion between
        consecutive frames is ~0.54 m, and Waymo's own docs call transforms between nearby frames
        very accurate, so the chain is sound over the depths in play (N=2 to KITTI).

        On the `num_points_in_gt` disagreement, which was expected to block this: it does not.
        Exact counting gives a low ratio against the stored value in aggregate, but that aggregate
        is dominated by boxes holding no points at all in this cloud. Restricted to boxes with
        points nearby the ratio is 0.578, and the median offset between a box and the points
        around it is 0.25 / 0.02 / -0.19 m with an IQR several times larger - i.e. noise, not a
        systematic shift. Boxes and points share a frame; the stored count is simply a different
        population (Waymo counts all returns, this pipeline keeps the first). Measured end to end
        at MAX_SWEEPS 5, moving/static goes 0.61 -> 1.03 with static untouched.
        """
        pc_info = info['point_cloud']
        if getattr(self, 'lit_cfg', None) is not None and self.training:
            from .waymo_lit import load_translated
            return load_translated(self.lit_cfg.DIR, pc_info['lidar_sequence'], pc_info['sample_idx'])
        # RING_PATTERN.APPLY_AT_EVAL (ANALYSIS, off by default): render the EVALUATION cloud to the pattern too - the
        # Waymo oracle scored on a Waymo val cloud thinned to nuScenes' published scan pattern (20261010_01).
        if self.ring_pattern_cfg is not None and (self.training or self.ring_pattern_cfg.get('APPLY_AT_EVAL', False)):
            return self.get_lidar_ring_pattern(info)
        if self.eval_top_thin_cfg is not None and not self.training:
            return self.get_lidar_eval_top_thin(info)
        if self.train_top_thin_cfg is not None and self.training:
            return self.get_lidar_top_thin(info, self.train_top_thin_cfg, np.random.default_rng())
        if getattr(self, 'train_beam_downsample_cfg', None) is not None and self.training:
            return self.get_lidar_beam_downsample(info)
        points = self.get_lidar(pc_info['lidar_sequence'], pc_info['sample_idx'],
                                info.get('num_points_of_each_lidar', None))
        max_sweeps = self.dataset_cfg.get('MAX_SWEEPS', 1) or 1
        if max_sweeps <= 1:
            return points

        from ..motion_compensation import move_points_between_boxes, preceding_frames
        S_anchor = np.linalg.inv(np.asarray(info['pose']))
        boxes_now = self._tracked_boxes(info, S_anchor) if self._compensate else None
        out = [points]
        for j in preceding_frames(self._frame_index, pc_info['lidar_sequence'],
                                  pc_info['sample_idx'], max_sweeps):
            sweep_info = self._sweep_infos[j]
            pts = self.get_lidar(sweep_info['point_cloud']['lidar_sequence'],
                                 sweep_info['point_cloud']['sample_idx'],
                                 sweep_info.get('num_points_of_each_lidar', None))
            T = S_anchor @ np.asarray(sweep_info['pose'])
            pts[:, :3] = pts[:, :3] @ T[:3, :3].T + T[:3, 3]
            if boxes_now:
                # Every frame is annotated, so the sweep's boxes are a direct read - no
                # interpolation, unlike the 2 Hz-keyframe datasets.
                pts = move_points_between_boxes(pts, self._tracked_boxes(sweep_info, S_anchor),
                                                boxes_now)
            out.append(pts)
        return np.concatenate(out)

    def __len__(self):
        if self._merge_all_iters_to_one_epoch:
            return len(self.infos) * self.total_epochs

        return len(self.infos)

    def __getitem__(self, index):
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.infos)

        info = copy.deepcopy(self.infos[index])
        pc_info = info['point_cloud']
        sequence_name = pc_info['lidar_sequence']
        sample_idx = pc_info['sample_idx']
        ring_label = None
        swap = self.dataset_cfg.get('TRAIN_FACTOR_SWAP', None) if self.training else None
        reflection_keep = None
        recorded_points = None
        if self._ring_labels_from_order and self.training:
            points, ring_label = self.get_lidar_with_ring_labels(info)
        elif swap is not None and swap.get('ACCUMULATED_TOP', None) is not None:
            # ACCUMULATED_TOP (item 193): the TOP block replaced by as many points of the accumulated TOP clouds, stored per frame.
            # As below, check_dataset_cfg rules out every other training reader.
            from . import waymo_factor_swap
            recorded_points, is_top = self.get_lidar(sequence_name, sample_idx, info.get('num_points_of_each_lidar', None),
                                                     return_top_mask=True)
            points = waymo_factor_swap.accumulated_top(recorded_points, is_top, swap, sequence_name, sample_idx)
        elif swap is not None and swap.get('REFLECTION_DROP', None) is not None:
            # REFLECTION_DROP needs the TOP block of the stored cloud. check_dataset_cfg (below) rules out every other
            # training reader (MAX_SWEEPS > 1, RING_PATTERN, TRAIN_TOP_THIN, LIT_TRANSLATED), so this is the cloud
            # get_lidar_with_sweeps would return, plus its TOP mask.
            points, is_top = self.get_lidar(sequence_name, sample_idx, info.get('num_points_of_each_lidar', None),
                                            return_top_mask=True)
        else:
            points = self.get_lidar_with_sweeps(info)
        # TRAIN_FACTOR_SWAP (ANALYSIS, training only; absent = unchanged): one generative factor of the TRAINING data set
        # to its nuScenes value, for the N->W factor-swap oracles (waymo_factor_swap.py; experiments_md 20261003_05 §5
        # item 24). Point arm here, on the stored cloud; box arms below, before SHIFT_COOR; the rest after the boxes.
        if swap is not None:
            from . import waymo_factor_swap
            waymo_factor_swap.check_dataset_cfg(self.dataset_cfg, self.class_names)
            if waymo_factor_swap.arm_of(swap) == 'REFLECTION_DROP':
                calib = self._top_calibration(swap.REFLECTION_DROP.TOP_CALIB)[sequence_name]
                reflection_keep = waymo_factor_swap.reflection_keep(points, is_top, calib['extrinsic'], swap,
                                                                    info['frame_id'])
            points = waymo_factor_swap.apply_points(points, swap, info['frame_id'])
        # EVAL_FACTOR_SWAP (ANALYSIS, evaluation only; absent = unchanged; experiments_md 20261003_05 §5 item 133 M):
        # RANGE_KEEP on the EVALUATION cloud (lattice_swap.eval_range_keep), seeded by frame_id. Waymo's SHIFT_COOR is
        # 0 / z only, so the horizontal radius is the one the training rows' sample_points_hist_based binned.
        eval_swap = self.dataset_cfg.get('EVAL_FACTOR_SWAP', None)
        if eval_swap is not None and not self.training:
            from ..lattice_swap import eval_range_keep
            points = eval_range_keep(points, eval_swap, info['frame_id'])
        if self.dataset_cfg.get('SHIFT_COOR', None):
            points[:, 0:3] += np.array(self.dataset_cfg.SHIFT_COOR, dtype=np.float32)

        input_dict = {
            'points': points,
            'frame_id': info['frame_id'],
            'sample_idx': sample_idx
        }
        if ring_label is not None:
            input_dict['waymo_ring_label'] = ring_label
        if reflection_keep is not None:
            input_dict['reflection_keep'] = reflection_keep     # applied (and popped) by waymo_factor_swap.finish
        if recorded_points is not None:
            input_dict['recorded_points'] = recorded_points     # read (and popped) by waymo_factor_swap.finish for its recount

        if 'annos' in info:
            annos = info['annos']
            annos = common_utils.drop_info_with_name(annos, name='unknown')

            assert self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False) == False, "INFO_WITH_FAKELIDAR is not supported in kitti_eval"
            if self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False):
                gt_boxes_lidar = box_utils.boxes3d_kitti_fakelidar_to_lidar(annos['gt_boxes_lidar'])
            else:
                gt_boxes_lidar = annos['gt_boxes_lidar']
            if swap is not None:
                gt_boxes_lidar = waymo_factor_swap.apply_boxes(
                    gt_boxes_lidar, waymo_factor_swap.model_names(annos['name'], self.map_ontology_dataset_to_model),
                    swap, info['frame_id'])

            if self.dataset_cfg.get('SHIFT_COOR', None):
                gt_boxes_lidar[:, 0:3] += self.dataset_cfg.SHIFT_COOR

            input_dict.update({
                'gt_names': annos['name'],
                'gt_boxes': gt_boxes_lidar,
                'num_points_in_gt': annos.get('num_points_in_gt', None),
                'num_points_of_each_lidar': info['num_points_of_each_lidar']
            })

            if self.dataset_cfg.get('USE_PSEUDO_LABEL', None) and self.training:
                input_dict['gt_boxes'] = None

            if self.dataset_cfg.get('USE_PSEUDO_LABEL', None) and self.training:
                input_dict['gt_boxes'] = None

            # LIT_TRANSLATED.KEEP_CLASSES (Waymo names, e.g. ['Vehicle']): drop the other classes' boxes. LiT erased those
            # objects from the translated scene, so their boxes would label bare ground (waymo_lit.keep_classes_mask).
            if getattr(self, 'lit_cfg', None) is not None and self.training \
                    and self.lit_cfg.get('KEEP_CLASSES', None) is not None and input_dict['gt_boxes'] is not None:
                from .waymo_lit import keep_classes_mask
                m = keep_classes_mask(input_dict['gt_names'], self.lit_cfg.KEEP_CLASSES)
                input_dict.update({'gt_names': input_dict['gt_names'][m], 'gt_boxes': input_dict['gt_boxes'][m]})

            # RING_PATTERN keeps ~10% of the cloud, so Waymo's stored per-box count (all returns, all lidars) no longer
            # says whether a box holds a point: 17.4% of Car training boxes would be empty and still trained as
            # positives (control 3.1%). A sensor with the target's pattern only yields labels with >= 1 point, so the
            # zero-point filter recounts on the thinned cloud (prepare_data does when the count is None).
            if self.ring_pattern_cfg is not None and self.training and self.ring_pattern_cfg.get('RECOUNT_GT_POINTS', True):
                input_dict['num_points_in_gt'] = None
            # LIT_TRANSLATED replaces the whole cloud, so the stored per-box count (all returns, all five lidars) says nothing
            # about the translated one: recount, and drop the boxes the translation left empty (as 27807 did).
            if getattr(self, 'lit_cfg', None) is not None and self.training:
                input_dict['num_points_in_gt'] = None
            # TRAIN_TOP_THIN removes TOP points, so the stored count no longer says whether a box holds a point either.
            if self.train_top_thin_cfg is not None and self.training:
                input_dict['num_points_in_gt'] = None
            # TRAIN_FACTOR_SWAP's arms that need points and boxes together: REGION_THIN (with a recount of the boxes it
            # empties) and GT_IGNORE_BY_RANGE (gt_classes from the MODEL names; raw 'Vehicle' is not a model class).
            if swap is not None:
                input_dict = waymo_factor_swap.finish(input_dict, swap, self.class_names,
                                                      self.map_ontology_dataset_to_model, info['frame_id'])
        assert 'reflection_keep' not in input_dict, 'REFLECTION_DROP needs a labelled training frame (finish applies it)'
        assert 'recorded_points' not in input_dict, 'ACCUMULATED_TOP needs a labelled training frame (finish recounts its boxes)'

            # for debug only
            # gt_boxes_mask = np.array([n in self.class_names for n in input_dict['gt_names']], dtype=np.bool_)
            # debug_dict = {'gt_boxes': copy.deepcopy(gt_boxes_lidar[gt_boxes_mask])}

        # Based on order of LiDARs:
        # https://github.com/waymo-research/waymo-open-dataset/blob/bae19fa0a36664da18b691349955b95b29402713/waymo_open_dataset/dataset.proto#L60
        # TOP, FRONT, SIDE_LEFT, SIDE_RIGHT,  REAR
        # selected_lidar_index = self.dataset_cfg.get('SELECTED_LIDAR_INDEX', None)
        # if selected_lidar_index:
        #     selected_lidar_begin = 0
        #     selected_lidar_end = 0
        #     for index in range(selected_lidar_index + 1): # Assumes 0-index.
        #         selected_lidar_begin = selected_lidar_end
        #         print("len(input_dict['num_points_of_each_lidar']):", len(input_dict['num_points_of_each_lidar']))
        #         print("index:", index)
        #         print("input_dict['num_points_of_each_lidar']:", input_dict['num_points_of_each_lidar'])
        #         selected_lidar_end += int(input_dict['num_points_of_each_lidar'][index])
        # else:
        #     selected_lidar_begin = 0
        #     selected_lidar_end = input_dict['points'].shape[0]
        # input_dict['points'] = copy.deepcopy(input_dict['points'][selected_lidar_begin:selected_lidar_end, :])

        if self.dataset_cfg.get('FOV_POINTS_ONLY', None):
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
                    'num_points_in_gt': input_dict['num_points_in_gt'][fov_gt_flag] if input_dict['num_points_in_gt'] is not None else None
                })

        # load saved pseudo label for unlabeled data
        if self.dataset_cfg.get('USE_PSEUDO_LABEL', None) and self.training:
            self.fill_pseudo_labels(input_dict)

        data_dict = self.prepare_data(data_dict=input_dict)
        # BEAM_DISTILL makes prepare_data return a (student, teacher) pair; both streams get the same bookkeeping
        for d in (data_dict if isinstance(data_dict, tuple) else (data_dict,)):
            d['metadata'] = info.get('metadata', info['frame_id'])
            d.pop('num_points_in_gt', None)
        return data_dict

    # @staticmethod
    # def generate_prediction_dicts(batch_dict, pred_dicts, class_names, output_path=None):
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
    #             'boxes_lidar': np.zeros([num_samples, 7])
    #         }
    #         return ret_dict

        # def generate_single_sample_dict(box_dict):
        #     pred_scores = box_dict['pred_scores'].cpu().numpy()
        #     pred_boxes = box_dict['pred_boxes'].cpu().numpy()
        #     pred_labels = box_dict['pred_labels'].cpu().numpy()
        #     pred_dict = get_template_prediction(pred_scores.shape[0])
        #     if pred_scores.shape[0] == 0:
        #         return pred_dict
        #     if self.dataset_cfg.get('SHIFT_COOR', None):
        #         pred_boxes[:, 0:3] -= self.dataset_cfg.SHIFT_COOR

        #     pred_dict['name'] = np.array(class_names)[pred_labels - 1]
        #     pred_dict['score'] = pred_scores
        #     pred_dict['boxes_lidar'] = pred_boxes
        #     pred_dict['pred_labels'] = pred_labels

        #     return pred_dict

        # annos = []
        # for index, box_dict in enumerate(pred_dicts):
        #     single_pred_dict = generate_single_sample_dict(box_dict)
        #     single_pred_dict['frame_id'] = batch_dict['frame_id'][index]
        #     single_pred_dict['metadata'] = batch_dict['metadata'][index]
        #     annos.append(single_pred_dict)

        # return annos

    def evaluation(self, det_annos, class_names, **kwargs):
        if 'annos' not in self.infos[0].keys():
            return 'No ground-truth boxes for evaluation', {}

        def kitti_eval(eval_det_annos, eval_gt_annos):
            from ..kitti.kitti_object_eval_python import eval as kitti_eval
            from ..kitti import kitti_utils

            map_name_to_kitti = {
                'Vehicle': 'Car',
                'Pedestrian': 'Pedestrian',
                'Cyclist': 'Cyclist',
                'Sign': 'Sign',
                'Car': 'Car'
            }
            kitti_utils.transform_annotations_to_kitti_format(eval_det_annos, map_name_to_kitti=map_name_to_kitti)
            kitti_utils.transform_annotations_to_kitti_format(
                eval_gt_annos, map_name_to_kitti=map_name_to_kitti,
                info_with_fakelidar=self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False)
            )
            kitti_class_names = [map_name_to_kitti[x] for x in class_names]

            if self.draw_conf_calib_curve:
                conf_calib_utils.generate_calibration_curve(eval_det_annos, eval_gt_annos, kitti_class_names, dataset_name="waymo")
            if self.run_conf_calib:
                conf_calib_utils.run_platt_scaling(eval_det_annos, eval_gt_annos, kitti_class_names, dataset_name="waymo")

            ap_result_str, ap_dict = kitti_eval.get_official_eval_result(
                gt_annos=eval_gt_annos, dt_annos=eval_det_annos, current_classes=kitti_class_names
            )
            return ap_result_str, ap_dict

        def waymo_eval(eval_det_annos, eval_gt_annos):
            from .waymo_eval import OpenPCDetWaymoDetectionMetricsEstimator
            eval = OpenPCDetWaymoDetectionMetricsEstimator()

            ap_dict = eval.waymo_evaluation(
                eval_det_annos, eval_gt_annos, class_name=class_names,
                distance_thresh=1000, fake_gt_infos=self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False)
            )
            ap_result_str = '\n'
            for key in ap_dict:
                ap_dict[key] = ap_dict[key][0]
                ap_result_str += '%s: %.4f \n' % (key, ap_dict[key])

            return ap_result_str, ap_dict

        eval_det_annos = copy.deepcopy(det_annos)
        eval_gt_annos = [copy.deepcopy(info['annos']) for info in self.infos]
        # eval_gt_annos = eval_gt_annos[0:len(eval_det_annos)]

        if kwargs['eval_metric'] == 'kitti':
            ap_result_str, ap_dict = kitti_eval(eval_det_annos, eval_gt_annos)
        elif kwargs['eval_metric'] == 'waymo':
            ap_result_str, ap_dict = waymo_eval(eval_det_annos, eval_gt_annos)
        else:
            raise NotImplementedError

        return ap_result_str, ap_dict

    def create_groundtruth_database(self, info_path, save_path, used_classes=None, split='train', sampled_interval=10,
                                    processed_data_tag=None):
        database_save_path = save_path / ('pcdet_gt_database_%s_sampled_%d' % (split, sampled_interval))
        db_info_save_path = save_path / ('pcdet_waymo_dbinfos_%s_sampled_%d.pkl' % (split, sampled_interval))

        database_save_path.mkdir(parents=True, exist_ok=True)
        all_db_infos = {}

        with open(info_path, 'rb') as f:
            infos = pickle.load(f)

        for k in range(0, len(infos), sampled_interval):
            print('gt_database sample: %d/%d' % (k + 1, len(infos)))
            info = infos[k]

            pc_info = info['point_cloud']
            sequence_name = pc_info['lidar_sequence']
            sample_idx = pc_info['sample_idx']
            points = self.get_lidar(sequence_name, sample_idx)

            annos = info['annos']
            names = annos['name']
            difficulty = annos['difficulty']
            gt_boxes = annos['gt_boxes_lidar']

            num_obj = gt_boxes.shape[0]

            box_idxs_of_pts = roiaware_pool3d_utils.points_in_boxes_gpu(
                torch.from_numpy(points[:, 0:3]).unsqueeze(dim=0).float().cuda(),
                torch.from_numpy(gt_boxes[:, 0:7]).unsqueeze(dim=0).float().cuda()
            ).long().squeeze(dim=0).cpu().numpy()

            for i in range(num_obj):
                filename = '%s_%04d_%s_%d.bin' % (sequence_name, sample_idx, names[i], i)
                filepath = database_save_path / filename
                gt_points = points[box_idxs_of_pts == i]
                gt_points[:, :3] -= gt_boxes[i, :3]

                if (used_classes is None) or names[i] in used_classes:
                    with open(filepath, 'w') as f:
                        gt_points.tofile(f)

                    db_path = str(filepath.relative_to(self.root_path))  # gt_database/xxxxx.bin
                    db_info = {'name': names[i], 'path': db_path, 'sequence_name': sequence_name,
                               'sample_idx': sample_idx, 'gt_idx': i, 'box3d_lidar': gt_boxes[i],
                               'num_points_in_gt': gt_points.shape[0], 'difficulty': difficulty[i]}
                    if names[i] in all_db_infos:
                        all_db_infos[names[i]].append(db_info)
                    else:
                        all_db_infos[names[i]] = [db_info]
        for k, v in all_db_infos.items():
            print('Database %s: %d' % (k, len(v)))

        with open(db_info_save_path, 'wb') as f:
            pickle.dump(all_db_infos, f)


def create_waymo_infos(dataset_cfg, class_names, data_path, save_path,
                       raw_data_tag='raw_data', processed_data_tag='waymo_processed_data',
                       workers=multiprocessing.cpu_count()):
    dataset = WaymoDataset(
        dataset_cfg=dataset_cfg, class_names=class_names, root_path=data_path,
        training=False, logger=common_utils.create_logger()
    )
    train_split, val_split = 'train', 'val'

    train_filename = save_path / ('waymo_infos_%s.pkl' % train_split)
    val_filename = save_path / ('waymo_infos_%s.pkl' % val_split)

    print('---------------Start to generate data infos---------------')

    dataset.set_split(train_split)
    waymo_infos_train = dataset.get_infos(
        raw_data_path=data_path / raw_data_tag,
        save_path=save_path / processed_data_tag, num_workers=workers, has_label=True,
        sampled_interval=1
    )
    with open(train_filename, 'wb') as f:
        pickle.dump(waymo_infos_train, f)
    print('----------------Waymo info train file is saved to %s----------------' % train_filename)

    dataset.set_split(val_split)
    waymo_infos_val = dataset.get_infos(
        raw_data_path=data_path / raw_data_tag,
        save_path=save_path / processed_data_tag, num_workers=workers, has_label=True,
        sampled_interval=1
    )
    with open(val_filename, 'wb') as f:
        pickle.dump(waymo_infos_val, f)
    print('----------------Waymo info val file is saved to %s----------------' % val_filename)

    print('---------------Start create groundtruth database for data augmentation---------------')
    dataset.set_split(train_split)
    dataset.create_groundtruth_database(
        info_path=train_filename, save_path=save_path, split='train', sampled_interval=10,
        used_classes=['Vehicle', 'Pedestrian', 'Cyclist']
    )
    print('---------------Data preparation Done---------------')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config of dataset')
    parser.add_argument('--func', type=str, default='create_waymo_infos', help='')
    args = parser.parse_args()

    if args.func == 'create_waymo_infos':
        import yaml
        from easydict import EasyDict
        dataset_cfg = EasyDict(yaml.load(open(args.cfg_file)))
        ROOT_DIR = (Path(__file__).resolve().parent / '../../../').resolve()
        create_waymo_infos(
            dataset_cfg=dataset_cfg,
            class_names=['Vehicle', 'Pedestrian', 'Cyclist'],
            data_path=ROOT_DIR / 'data' / 'waymo',
            save_path=ROOT_DIR / 'data' / 'waymo',
            raw_data_tag='raw_data',
            processed_data_tag=dataset_cfg.PROCESSED_DATA_TAG
        )
