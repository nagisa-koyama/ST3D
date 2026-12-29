import copy
import pickle
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from ...utils import common_utils, box_utils, conf_calib_utils, level_utils
from ..dataset import DatasetTemplate


class LyftDataset(DatasetTemplate):
    SUPPORTS_LEVEL_COOR = True

    def sensor_from_vehicle(self, frame_id):
        """Rotation block of this frame's ref_from_car (vehicle -> sensor), keyed by lidar file stem."""
        if getattr(self, '_sensor_from_vehicle', None) is None:
            self._sensor_from_vehicle = {
                Path(info['lidar_path']).stem: np.asarray(info['ref_from_car'], dtype=np.float64)[:3, :3]
                for info in self.infos}
        return self._sensor_from_vehicle[frame_id]

    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, model_ontology=None):
        self.root_path = (root_path if root_path is not None else Path(dataset_cfg.DATA_PATH)) / dataset_cfg.VERSION
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=self.root_path, logger=logger,
            model_ontology=model_ontology
        )
        # RING_PATTERN (opt-in, training only; experiments_md 20261024_01): thin each RAW LIDAR_TOP scan to a target
        # sensor's published scan pattern, by the laser rings recovered offline (lyft_ring_pattern.py; cache written
        # by tools/analysis/lyft_ring_cache.py, gate run 2's recovery). A cache covers ONE platform: PLATFORM, absent =
        # '40' (the v1 cache); '64' takes a cache of recovery v2 (tools/analysis/lyft64_ring_cache.py, experiments_md T05
        # §5 item 121). TARGET_FOV_DEG (absent = the source's whole range) limits the lattice to the target's vertical
        # field of view as PandaSet's RING_PATTERN does. RING_FOV_CUT (opt-in, training only, item 121) only drops the
        # rings outside that field of view, for a control row without the pattern (PandaSet's key of the same name).
        # Rings index ONE stored scan, so either key requires LIDAR_CONFIG equal to the platform, one frame and
        # KEEP_FRAMES (exact-count frames); those are checked before any info is read. The cache is loaded here, in the
        # parent, so every training frame is checked against it before a loader exists.
        # RING_PATTERN.APPLY_AT_EVAL (opt-in, absent = training only as before; experiments_md T05 §5 item 149): the pattern
        # and KEEP_FRAMES apply in evaluation mode too, the phases drawn per frame from a generator seeded by crc32 of the
        # lidar stem, so a teacher pass over a labelled Lyft val split sees the lattice it trained on, reproducibly. Waymo's
        # key of the same name does the same for Waymo val.
        rp_cfg = self.dataset_cfg.get('RING_PATTERN', None)
        self.ring_pattern_at_eval = rp_cfg is not None and bool(rp_cfg.get('APPLY_AT_EVAL', False))
        self.ring_pattern_cfg = rp_cfg if (self.training or self.ring_pattern_at_eval) else None
        self.ring_fov_cut_cfg = self.dataset_cfg.get('RING_FOV_CUT', None) if self.training else None
        self._ring_cache = None
        ring_cfg = self.ring_pattern_cfg if self.ring_pattern_cfg is not None else self.ring_fov_cut_cfg
        if ring_cfg is not None:
            assert self.ring_pattern_cfg is None or self.ring_fov_cut_cfg is None, \
                'RING_PATTERN applies its own field-of-view limit (TARGET_FOV_DEG); RING_FOV_CUT is for a row without it'
            if self.ring_fov_cut_cfg is not None:
                assert self.ring_fov_cut_cfg.get('TARGET_FOV_DEG', None) is not None, 'RING_FOV_CUT needs TARGET_FOV_DEG'
            platform = str(ring_cfg.get('PLATFORM', '40'))
            assert platform in ('40', '64'), 'RING_PATTERN.PLATFORM must be 40 or 64, got %s' % platform
            assert str(self.dataset_cfg.get('LIDAR_CONFIG', None)) == platform, \
                'RING_PATTERN: the ring cache covers the %s-beam platform only (LIDAR_CONFIG: %s)' % (platform, platform)
            assert int(ring_cfg['N_RINGS']) == int(platform), \
                'RING_PATTERN: N_RINGS %s on the %s-beam platform' % (ring_cfg['N_RINGS'], platform)
            assert (self.dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, \
                'RING_PATTERN: rings index one stored scan; accumulated sweeps have no single stored order'
            assert self.dataset_cfg.get('KEEP_FRAMES', None) is not None, \
                'RING_PATTERN: set KEEP_FRAMES to the exact-ring-count list the cache was built with'

        self.infos = []
        self.include_lyft_data(self.mode)

        if ring_cfg is not None:
            from . import lyft_ring_pattern
            rp = ring_cfg
            cache = lyft_ring_pattern.load_ring_cache(rp['RING_CACHE'], rp.get('SHA256', None))
            stems = [Path(i['lidar_path']).stem for i in self.infos]
            missing = [s for s in stems if s not in cache]
            assert not missing, 'RING_PATTERN: %d training frames have no ring cache entry, e.g. %s' % (
                len(missing), missing[:3])
            wrong = [s for s in stems if len(cache[s]['lev']) != int(rp['N_RINGS'])]
            assert not wrong, 'RING_PATTERN: %d training frames do not hold %d rings, e.g. %s' % (
                len(wrong), int(rp['N_RINGS']), wrong[:3])
            self._ring_cache = {s: cache[s] for s in stems}
            if self.ring_pattern_cfg is not None:
                self.logger.info('RING_PATTERN: %d frames, %d rings each, lattice %.2f deg, azimuth bin %.3f deg, field of '
                                 'view %s' % (len(self._ring_cache), int(rp['N_RINGS']), float(rp['SPACING_DEG']),
                                              float(rp['AZ_RES_DEG']), rp.get('TARGET_FOV_DEG', 'the source\'s')))
            else:
                self.logger.info('RING_FOV_CUT: %d frames, %d rings each, rings within %.3f deg of %s kept'
                                 % (len(self._ring_cache), int(rp['N_RINGS']), float(rp['SPACING_DEG']) / 2.0,
                                    list(rp['TARGET_FOV_DEG'])))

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
        self.draw_conf_calib_curve = self.dataset_cfg.get('DRAW_CONF_CALIB_CURVE', False)
        self.run_conf_calib = self.dataset_cfg.get('RUN_CONF_CALIB', False)

    def include_lyft_data(self, mode):
        self.logger.info('Loading lyft dataset')
        lyft_infos = []

        for info_path in self.dataset_cfg.INFO_PATH[mode]:
            info_path = self.root_path / info_path
            if not info_path.exists():
                continue
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                lyft_infos.extend(infos)

        self.infos.extend(lyft_infos)
        self.logger.info('Total samples for lyft dataset: %d' % (len(lyft_infos)))
        self.infos = self.filter_by_lidar_config(self.infos)
        self.infos = self.filter_by_keep_frames(self.infos)

    def filter_by_keep_frames(self, infos):
        """KEEP_FRAMES (opt-in, training only; experiments_md 20261024_01): train on the frames named in LIST (lidar
        file stems, one per line; SHA256 pins the committed file). Every listed frame must be found after the
        LIDAR_CONFIG filter, so a list naming a frame of another platform or split fails here, not silently."""
        cfg = self.dataset_cfg.get('KEEP_FRAMES', None)
        if cfg is None:
            return infos
        if not self.training and not getattr(self, 'ring_pattern_at_eval', False):
            self.logger.info('KEEP_FRAMES is a training-split list: not applied in %s mode' % self.mode)
            return infos
        from . import lyft_ring_pattern
        stems = lyft_ring_pattern.read_keep_list(cfg['LIST'], cfg.get('SHA256', None))
        want = set(stems)
        kept = [info for info in infos if Path(info['lidar_path']).stem in want]
        assert len(kept) == len(stems), 'KEEP_FRAMES: %d of %d listed frames found in the %d infos' % (
            len(kept), len(stems), len(infos))
        self.logger.info('KEEP_FRAMES: kept %d of %d lyft samples (%s)' % (len(kept), len(infos), cfg['LIST']))
        return kept

    # Lyft ships two vehicle configurations: BETA_V0 carries 40-beam lidars,
    # BETA_PLUS_PLUS carries 64-beam ones. The host is the first token of the
    # lidar filename ('host-a101_lidar1_<ts>.bin'); the split is host-pure and
    # also visible as a bimodal point count (~65k vs ~108k per frame).
    LIDAR_64_HOSTS = ('host-a101', 'host-a102')

    def filter_by_lidar_config(self, infos):
        cfg = self.dataset_cfg.get('LIDAR_CONFIG', None)
        if cfg is None or str(cfg).lower() == 'all':
            return infos
        assert str(cfg) in ('40', '64'), 'LIDAR_CONFIG must be 40, 64 or "all", got %s' % cfg
        want_64 = str(cfg) == '64'
        kept = [
            info for info in infos
            if (Path(info['lidar_path']).name.split('_')[0] in self.LIDAR_64_HOSTS) == want_64
        ]
        self.logger.info('LIDAR_CONFIG=%s: kept %d of %d lyft samples' % (cfg, len(kept), len(infos)))
        assert len(kept) > 0, 'LIDAR_CONFIG=%s matched no lyft samples' % cfg
        return kept

    @staticmethod
    def remove_ego_points(points, center_radius=1.0):
        mask = ~((np.abs(points[:, 0]) < center_radius*1.5) & (np.abs(points[:, 1]) < center_radius))
        return points[mask]

    def get_sweep(self, sweep_info):
        lidar_path = self.root_path / sweep_info['lidar_path']
        points_sweep = np.fromfile(str(lidar_path), dtype=np.float32, count=-1)
        if points_sweep.shape[0] % 5 != 0:
            points_sweep = points_sweep[: points_sweep.shape[0] - (points_sweep.shape[0] % 5)]
        points_sweep = points_sweep.reshape([-1, 5])[:, :4]

        points_sweep = self.remove_ego_points(points_sweep).T
        if sweep_info['transform_matrix'] is not None:
            num_points = points_sweep.shape[1]
            points_sweep[:3, :] = sweep_info['transform_matrix'].dot(
                np.vstack((points_sweep[:3, :], np.ones(num_points))))[:3, :]

        cur_times = sweep_info['time_lag'] * np.ones((1, points_sweep.shape[1]))
        return points_sweep.T, cur_times.T

    def get_lidar_with_sweeps(self, index, max_sweeps=1):
        info = self.infos[index]
        lidar_path = self.root_path / info['lidar_path']
        points = np.fromfile(str(lidar_path), dtype=np.float32, count=-1)
        if points.shape[0] % 5 != 0:
            points = points[: points.shape[0] - (points.shape[0] % 5)]
        points = points.reshape([-1, 5])[:, :4]

        sweep_points_list = [points]
        sweep_times_list = [np.zeros((points.shape[0], 1))]

        # for k in np.random.choice(len(info['sweeps']), max_sweeps - 1, replace=False):
        for k in range(max_sweeps - 1):
            points_sweep, times_sweep = self.get_sweep(info['sweeps'][k])
            if self._sweep_compensator is not None:
                # get_sweep has ego-transformed these into the anchor frame; this additionally
                # moves each tracked object's points onto that object's box in the anchor frame.
                points_sweep = self._sweep_compensator.compensate_sweep(
                    info, info['sweeps'][k], points_sweep)
            sweep_points_list.append(points_sweep)
            sweep_times_list.append(times_sweep)

        points = np.concatenate(sweep_points_list, axis=0)
        times = np.concatenate(sweep_times_list, axis=0).astype(points.dtype)

        points = np.concatenate((points, times), axis=1)
        return points

    def __len__(self):
        if self._merge_all_iters_to_one_epoch:
            return len(self.infos) * self.total_epochs

        return len(self.infos)

    def __getitem__(self, index):
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.infos)

        info = copy.deepcopy(self.infos[index])
        points = self.get_lidar_with_sweeps(index, max_sweeps=self.dataset_cfg.MAX_SWEEPS)

        # RING_PATTERN: on the RAW sensor-frame scan in stored order, before LEVEL_COOR, SHIFT_COOR and augmentation,
        # so the zero-point GT filter in prepare_data recounts the thinned cloud (Lyft infos carry no point count).
        if self.ring_pattern_cfg is not None and (self.training or self.ring_pattern_at_eval):
            from . import lyft_ring_pattern
            stem = Path(info['lidar_path']).stem
            # training: np.random, as before; evaluation (APPLY_AT_EVAL): phases seeded by the frame, the same every pass
            rng = None if self.training else lyft_ring_pattern.frame_rng(stem)
            points = points[lyft_ring_pattern.ring_pattern_keep(stem, points, self._ring_cache.get(stem, None),
                                                                 self.ring_pattern_cfg, rng=rng)]
        elif self.ring_fov_cut_cfg is not None and self.training:
            from . import lyft_ring_pattern
            stem = Path(info['lidar_path']).stem
            points = points[lyft_ring_pattern.ring_fov_cut_keep(stem, points, self._ring_cache.get(stem, None),
                                                                self.ring_fov_cut_cfg)]

        # LEVEL_COOR (pcdet/utils/level_utils.py): about the sensor origin, so before SHIFT_COOR.
        level_R = self.level_rotation_for(Path(info['lidar_path']).stem)
        if level_R is not None:
            points = level_utils.rotate_points(points, level_R)

        if self.dataset_cfg.get('SHIFT_COOR', None):
            points[:, 0:3] += np.array(self.dataset_cfg.SHIFT_COOR, dtype=np.float32)

        input_dict = {
            'points': points,
            'frame_id': Path(info['lidar_path']).stem,
            'metadata': {'token': info['token']}
        }

        if 'gt_boxes' in info:
            input_dict.update({
                'gt_boxes': info['gt_boxes'],
                'gt_names': info['gt_names']
            })

            if level_R is not None:
                input_dict['gt_boxes'] = level_utils.rotate_boxes(input_dict['gt_boxes'], level_R)
            if self.dataset_cfg.get('SHIFT_COOR', None):
                input_dict['gt_boxes'][:, 0:3] += self.dataset_cfg.SHIFT_COOR

        # TRAIN_FACTOR_SWAP (ANALYSIS, training only; absent = unchanged): one generative factor of the TRAINING data
        # set to its nuScenes value, for the factor-swap oracles (loader_factor_swap.py; experiments_md 20261003_05 §5
        # item 34). Here, with points and boxes both shifted; draws keyed by the lidar file stem.
        swap = self.dataset_cfg.get('TRAIN_FACTOR_SWAP', None) if self.training else None
        if swap is not None:
            from .. import loader_factor_swap
            loader_factor_swap.check_dataset_cfg(self.dataset_cfg, self.class_names, 'lyft')
            input_dict = loader_factor_swap.apply(input_dict, swap, self.class_names,
                                                  self.map_ontology_dataset_to_model, input_dict['frame_id'], 'lyft')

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

    def kitti_eval(self, eval_det_annos, eval_gt_annos, class_names):
        from ..kitti.kitti_object_eval_python import eval as kitti_eval
        from ..kitti import kitti_utils

        map_name_to_kitti = {
            'Car': 'Car', # TODO: remove this once proper head-per-dataset eval is set up.
            'car': 'Car',
            'pedestrian': 'Pedestrian',
            'Pedestrian': 'Pedestrian', # TODO: remove this once proper head-per-dataset eval is set up.
            'truck': 'Truck',
            'bicycle': 'Cyclist',
            'motorcycle': 'Cyclist',
            'Cyclist': 'Cyclist', # passthrough if already remapped upstream
        }

        kitti_utils.transform_annotations_to_kitti_format(eval_det_annos, map_name_to_kitti=map_name_to_kitti)
        kitti_utils.transform_annotations_to_kitti_format(
            eval_gt_annos, map_name_to_kitti=map_name_to_kitti,
            info_with_fakelidar=self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False)
        )
        print("class_namesin lyft_datsaet:", class_names)
        print("map_name_to_kitti in lyft_dataset:", map_name_to_kitti)
        kitti_class_names = [map_name_to_kitti[x] for x in class_names]

        if self.draw_conf_calib_curve:
            conf_calib_utils.generate_calibration_curve(eval_det_annos, eval_gt_annos, kitti_class_names, dataset_name="lyft")
        if self.run_conf_calib:
            conf_calib_utils.run_platt_scaling(eval_det_annos, eval_gt_annos, kitti_class_names, dataset_name="lyft")

        ap_result_str, ap_dict = kitti_eval.get_official_eval_result(
            gt_annos=eval_gt_annos, dt_annos=eval_det_annos, current_classes=kitti_class_names
        )
        return ap_result_str, ap_dict

    def evaluation(self, det_annos, class_names, **kwargs):
        if kwargs['eval_metric'] == 'kitti':
            eval_det_annos = copy.deepcopy(det_annos)
            eval_gt_annos = copy.deepcopy(self.infos)
            return self.kitti_eval(eval_det_annos, eval_gt_annos, class_names)
        elif kwargs['eval_metric'] == 'lyft':
            return self.lyft_eval(det_annos, class_names, 
                                  iou_thresholds=self.dataset_cfg.EVAL_LYFT_IOU_LIST)
        else:
            raise NotImplementedError
    
    def lyft_eval(self, det_annos, class_names, iou_thresholds=[0.5]):
        from lyft_dataset_sdk.lyftdataset import LyftDataset as Lyft
        from . import lyft_utils
        # from lyft_dataset_sdk.eval.detection.mAP_evaluation import get_average_precisions
        from .lyft_mAP_eval.lyft_eval import get_average_precisions

        lyft = Lyft(json_path=self.root_path / 'data', data_path=self.root_path, verbose=True)

        det_lyft_boxes, sample_tokens = lyft_utils.convert_det_to_lyft_format(lyft, det_annos)
        gt_lyft_boxes = lyft_utils.load_lyft_gt_by_tokens(lyft, sample_tokens)

        average_precisions = get_average_precisions(gt_lyft_boxes, det_lyft_boxes, class_names, iou_thresholds)

        ap_result_str, ap_dict = lyft_utils.format_lyft_results(average_precisions, class_names, iou_thresholds, version=self.dataset_cfg.VERSION)

        return ap_result_str, ap_dict

    def create_groundtruth_database(self, used_classes=None, max_sweeps=10):
        import torch

        database_save_path = self.root_path / f'gt_database'
        db_info_save_path = self.root_path / f'lyft_dbinfos_{max_sweeps}sweeps.pkl'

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


def create_lyft_info(version, data_path, save_path, split, max_sweeps=10):
    from lyft_dataset_sdk.lyftdataset import LyftDataset
    from . import lyft_utils
    data_path = data_path / version
    save_path = save_path / version
    split_path = data_path.parent / 'ImageSets'

    if split is not None:
        save_path = save_path / split
        split_path = split_path / split

    save_path.mkdir(exist_ok=True)

    assert version in ['trainval', 'one_scene', 'test']

    if version == 'trainval':
        train_split_path = split_path / 'train.txt'
        val_split_path = split_path / 'val.txt'
    elif version == 'test':
        train_split_path = split_path / 'test.txt'
        val_split_path = None
    elif version == 'one_scene':
        train_split_path = split_path / 'one_scene.txt'
        val_split_path = split_path / 'one_scene.txt'
    else:
        raise NotImplementedError

    train_scenes = [x.strip() for x in open(train_split_path).readlines()] if train_split_path.exists() else []
    val_scenes = [x.strip() for x in open(val_split_path).readlines()] if val_split_path is not None and val_split_path.exists() else []

    lyft = LyftDataset(json_path=data_path / 'data', data_path=data_path, verbose=True)

    available_scenes = lyft_utils.get_available_scenes(lyft)
    available_scene_names = [s['name'] for s in available_scenes]
    train_scenes = list(filter(lambda x: x in available_scene_names, train_scenes))
    val_scenes = list(filter(lambda x: x in available_scene_names, val_scenes))
    train_scenes = set([available_scenes[available_scene_names.index(s)]['token'] for s in train_scenes])
    val_scenes = set([available_scenes[available_scene_names.index(s)]['token'] for s in val_scenes])

    print('%s: train scene(%d), val scene(%d)' % (version, len(train_scenes), len(val_scenes)))

    train_lyft_infos, val_lyft_infos = lyft_utils.fill_trainval_infos(
        data_path=data_path, lyft=lyft, train_scenes=train_scenes, val_scenes=val_scenes,
        test='test' in version, max_sweeps=max_sweeps
    )

    if version == 'test':
        print('test sample: %d' % len(train_lyft_infos))
        with open(save_path / f'lyft_infos_test.pkl', 'wb') as f:
            pickle.dump(train_lyft_infos, f)
    else:
        print('train sample: %d, val sample: %d' % (len(train_lyft_infos), len(val_lyft_infos)))
        with open(save_path / f'lyft_infos_train.pkl', 'wb') as f:
            pickle.dump(train_lyft_infos, f)
        with open(save_path / f'lyft_infos_val.pkl', 'wb') as f:
            pickle.dump(val_lyft_infos, f)


if __name__ == '__main__':
    import yaml
    import argparse
    from pathlib import Path
    from easydict import EasyDict

    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config of dataset')
    parser.add_argument('--func', type=str, default='create_lyft_infos', help='')
    parser.add_argument('--version', type=str, default='trainval', help='')
    parser.add_argument('--split', type=str, default=None, help='')
    parser.add_argument('--max_sweeps', type=int, default=10, help='')
    args = parser.parse_args()

    if args.func == 'create_lyft_infos':
        try:
            yaml_config = yaml.safe_load(open(args.cfg_file), Loader=yaml.FullLoader)
        except:
            yaml_config = yaml.safe_load(open(args.cfg_file))
        dataset_cfg = EasyDict(yaml_config)
        ROOT_DIR = (Path(__file__).resolve().parent / '../../../').resolve()
        dataset_cfg.VERSION = args.version
        dataset_cfg.MAX_SWEEPS = args.max_sweeps 
        create_lyft_info(
            version=dataset_cfg.VERSION,
            data_path=ROOT_DIR / 'data' / 'lyft',
            save_path=ROOT_DIR / 'data' / 'lyft',
            split=args.split,
            max_sweeps=dataset_cfg.MAX_SWEEPS
        )

        lyft_dataset = LyftDataset(
            dataset_cfg=dataset_cfg, class_names=None,
            root_path=ROOT_DIR / 'data' / 'lyft',
            logger=common_utils.create_logger(), training=True
        )

        if args.version != 'test':
            lyft_dataset.create_groundtruth_database(max_sweeps=dataset_cfg.MAX_SWEEPS)
