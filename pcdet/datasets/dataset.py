import torch
import copy
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch.utils.data as torch_data
from .augmentor.data_augmentor import DataAugmentor
from .processor.data_processor import DataProcessor
from .processor.point_feature_encoder import PointFeatureEncoder
from ..utils import beam_downsample_utils, common_utils, box_utils, level_utils, self_training_utils
from ..ops.roiaware_pool3d import roiaware_pool3d_utils
from ..utils.ontology_mapping import get_ontology_mapping
from . import norm_cone


class DatasetTemplate(torch_data.Dataset):
    # LEVEL_COOR (pcdet/utils/level_utils.py) is applied inside each loader's __getitem__, so a
    # loader that does not implement it would silently ignore the key. Loaders that do set this.
    SUPPORTS_LEVEL_COOR = False

    def __init__(self, dataset_cfg=None, class_names=None, training=True, root_path=None, logger=None,
                 model_ontology=None):
        super().__init__()
        self.dataset_cfg = dataset_cfg
        # LEVEL_COOR: remove the sensor's roll/pitch relative to the vehicle (from the extrinsic) and
        # optionally re-tilt, about the sensor origin and before SHIFT_COOR. Absent => no change.
        self.level_cfg = dataset_cfg.get('LEVEL_COOR', None)
        if self.level_cfg:
            assert self.SUPPORTS_LEVEL_COOR, (
                f'LEVEL_COOR is set but {type(self).__name__} does not apply it; only the nuScenes and '
                f'Lyft loaders do')
            # Rings are cones about the SENSOR axis; levelling tilts them, so ring recovery would no
            # longer see flat rings. Pseudo-labels round-trip through the levelled frame untested.
            assert not dataset_cfg.get('BEAM_DISTILL', None) and not dataset_cfg.get('BEAM_DROP', None), \
                'LEVEL_COOR with BEAM_DISTILL/BEAM_DROP is untested: ring recovery assumes an untilted sensor'
            assert not dataset_cfg.get('USE_PSEUDO_LABEL', False), \
                'LEVEL_COOR with USE_PSEUDO_LABEL is untested'
        self.training = training
        self.class_names = copy.deepcopy(class_names)
        self.dataset_ontology = dataset_cfg.get('ONTOLOGY', None)
        logger.info("Dataset ontology: %s", self.dataset_ontology)
        logger.info("Model ontology: %s", model_ontology)

        self.dataset_class_names = copy.deepcopy(class_names)
        self.map_ontology_dataset_to_model = None
        self.model_ontology_name = None
        self.map_ontology_model_to_dataset = None
        # Two distinct situations both use "dataset:class" CLASS_NAMES, and they need different
        # handling. The discriminator is NOT "do the names contain ':'" - both do - but whether any
        # class is prefixed with THIS dataset's ontology:
        #
        #   (a) the model has a head for this dataset (e.g. CLASS_NAMES spans lyft:* and nuscenes:*
        #       and we are evaluating on nuScenes) -> keep just this dataset's classes;
        #   (b) it does not (e.g. a naive nuScenes-trained model, CLASS_NAMES = nuscenes:*, scored
        #       against KITTI GT) -> cross-map the model's class names into this dataset's
        #       namespace via map_head_per_dataset_to_<dataset>.
        #
        # (b) is a real, intended configuration - it is how every `*_default` / `*_calibrated`
        # cross-dataset row in da-MIRU2025 is evaluated, and the map exists for exactly it, keyed by
        # PREFIXED names ('nuscenes:car' -> 'kitti:Car'). An earlier revision of this code asserted
        # here instead, on the mistaken premise that those maps take plain names; that made the
        # whole naive/calibrated eval path unreachable. See
        # experiments_md/20260921_04_head_per_dataset_cross_dataset_eval.md and 20260823_06.
        if class_names is not None and ":" in class_names[0]:
            for cls in class_names:
                assert (cls.count(":") == 1)
            self.dataset_class_names = [
                cls for cls in class_names if cls.split(":")[0] == self.dataset_ontology
            ]
            model_ontologies = {cls.split(":")[0] for cls in class_names}
            if len(self.dataset_class_names) == 0 and len(model_ontologies) == 1:
                # Case (b): a SINGLE-ontology model scored against a different dataset's GT.
                # Restricted to one prefix on purpose: if CLASS_NAMES spans several heads and none
                # matches this dataset, the mapping is ambiguous (two heads would collapse onto the
                # same target class), which is a misconfiguration rather than a cross-dataset eval,
                # so it must keep falling through to the assert below.
                assert model_ontology is not None and self.dataset_ontology is not None, (
                    "No class in {} matches this dataset's ONTOLOGY ({!r}), and no ontology "
                    "mapping is available to cross-map them (model_ontology={!r}). Check for a "
                    "typo/mismatch between the per-dataset ONTOLOGY config and the "
                    "'<dataset>:<label>' prefixes used in CLASS_NAMES.".format(
                        class_names, self.dataset_ontology, model_ontology)
                )
                # Only the model->dataset direction is set. The reverse
                # (map_<dataset>_to_head_per_dataset) is used further down to REWRITE GT names, and
                # those dicts are known-broken -- they emit 'waymo:...' whatever the real dataset is
                # and are marked "not used" in ontology_mapping.py. Leaving it None lets the
                # multi-head block in prepare_data() prefix plain GT names with this dataset's own
                # ontology ('Car' -> 'kitti:Car'), which is what dataset_class_names below expects.
                self.map_ontology_model_to_dataset = get_ontology_mapping(
                    model_ontology, self.dataset_ontology)
                # Same early-assertion principle as the single-ontology branch below: name what
                # is missing and in which direction, at construction, rather than a bare KeyError.
                missing = [l for l in class_names if l not in self.map_ontology_model_to_dataset]
                assert not missing, (
                    'head_per_dataset: ontology map {!r} -> {!r} does not cover CLASS_NAMES {}. '
                    'Available keys: {}'.format(
                        model_ontology, self.dataset_ontology, missing,
                        sorted(self.map_ontology_model_to_dataset)))
                self.dataset_class_names = [
                    self.map_ontology_model_to_dataset[label] for label in class_names
                ]
            assert len(self.dataset_class_names) > 0, (
                "No class in {} matches this dataset's ONTOLOGY ({!r}), and they span {} model "
                "ontologies so they cannot be unambiguously cross-mapped. Check for a "
                "typo/mismatch between the per-dataset ONTOLOGY config and the "
                "'<dataset>:<label>' prefixes used in CLASS_NAMES.".format(
                    class_names, self.dataset_ontology, len(model_ontologies))
            )
        elif model_ontology is not None and self.dataset_ontology is not None and model_ontology != self.dataset_ontology:
            # Plain (non-prefixed) class names. These maps ARE keyed by plain names, so the
            # 'head_per_dataset' sentinel has no place here - it belongs to the branch above.
            assert model_ontology != 'head_per_dataset' and self.dataset_ontology != 'head_per_dataset', (
                "Refusing to use single-ontology cross-mapping with the 'head_per_dataset' "
                "sentinel (model_ontology={!r}, dataset_ontology={!r}, class_names={!r}). This "
                "combination should have been handled by the 'dataset:class' branch above -- "
                "check that CLASS_NAMES uses '<dataset>:<label>' formatting.".format(
                    model_ontology, self.dataset_ontology, class_names)
            )
            self.model_ontology_name = model_ontology
            self.map_ontology_dataset_to_model = get_ontology_mapping(self.dataset_ontology, model_ontology)
            self.map_ontology_model_to_dataset = get_ontology_mapping(model_ontology, self.dataset_ontology)
            self.dataset_class_names = [self.map_ontology_model_to_dataset[label] for label in class_names]
        # EARLY ASSERTION on the mapping configuration. Every class the model asks for must survive
        # the round trip model -> dataset -> model, or gt_names will fail (or silently change
        # class) at the first sample instead of here. Checked at construction because a dataset is
        # built in seconds on a CPU node, while the first sample of a real run is minutes into a
        # GPU allocation - which is how job 25940 spent 20 minutes to surface a mapping problem.
        if self.map_ontology_dataset_to_model is not None:
            missing = [n for n in self.dataset_class_names
                       if n not in self.map_ontology_dataset_to_model]
            assert not missing, (
                'ontology map {!r} -> {!r} does not cover {}, which are the dataset-vocabulary '
                'names for CLASS_NAMES {}. Available keys: {}'.format(
                    self.dataset_ontology, model_ontology, missing, class_names,
                    sorted(self.map_ontology_dataset_to_model)))
            round_trip = [self.map_ontology_dataset_to_model[n] for n in self.dataset_class_names]
            assert round_trip == list(class_names), (
                'ontology map is not round-trip consistent: CLASS_NAMES {} -> dataset {} -> {}. '
                'A class that does not come back to itself would be trained under one label and '
                'scored under another.'.format(
                    list(class_names), self.dataset_class_names, round_trip))

        logger.info("Model class names: {}".format(class_names))
        logger.info("Mapping from dataset to model ontology: {}".format(
              self.map_ontology_dataset_to_model if self.map_ontology_dataset_to_model else "None"))
        logger.info("Mapping from model to dataset ontology: {}".format(
              self.map_ontology_model_to_dataset if self.map_ontology_model_to_dataset else "None"))
        logger.info("Mapped dataset class names: {}".format(self.dataset_class_names))

        self.logger = logger
        self.root_path = root_path if root_path is not None else Path(self.dataset_cfg.DATA_PATH)
        self.logger = logger
        if self.dataset_cfg is None or class_names is None:
            return

        self.point_cloud_range = np.array(self.dataset_cfg.POINT_CLOUD_RANGE, dtype=np.float32)
        self.point_feature_encoder = PointFeatureEncoder(
            self.dataset_cfg.POINT_FEATURE_ENCODING,
            point_cloud_range=self.point_cloud_range
        )
        hist_dist_kitti_path = self.dataset_cfg.get('HIST_DIST_KITTI_PATH', None)
        hist_dist_nuscenes_path = self.dataset_cfg.get('HIST_DIST_NUSCENES_PATH', None)
        hist_dist_waymo_path = self.dataset_cfg.get('HIST_DIST_WAYMO_PATH', None)
        hist_dist_lyft_path = self.dataset_cfg.get('HIST_DIST_LYFT_PATH', None)
        hist_dist_pandaset_path = self.dataset_cfg.get('HIST_DIST_PANDASET_PATH', None)
        self.hist_dist = dict()
        self.hist_dist["kitti"] = np.load(hist_dist_kitti_path) if hist_dist_kitti_path is not None else None
        self.hist_dist["nuscenes"] = np.load(hist_dist_nuscenes_path) if hist_dist_nuscenes_path is not None else None
        self.hist_dist["waymo"] = np.load(hist_dist_waymo_path) if hist_dist_waymo_path is not None else None
        self.hist_dist["lyft"] = np.load(hist_dist_lyft_path) if hist_dist_lyft_path is not None else None
        self.hist_dist["pandaset"] = np.load(hist_dist_pandaset_path) if hist_dist_pandaset_path is not None else None
        point_calib_target = self.dataset_cfg.get('POINT_CALIB_TAR', "kitti")
        assert point_calib_target in self.hist_dist, "Invalid point calibration target: {}".format(point_calib_target)
        # UNSUPERVISED marks a domain-adaptation TARGET: a dataset the model trains against
        # without using its labels. UADA3D-native reads this key (its dataset.py:36) and it does
        # three things there; ST3D's port never implemented it, so the key sat in nine migrated
        # `*-rospm-C` configs doing NOTHING while `adaptive_train.py` built the target loader with
        # training=True. The consequence was not cosmetic: the target got a DataAugmentor and ran
        # the full GT-requiring path below, so `random_object_scaling` was resizing the TARGET's
        # objects using the TARGET's ground-truth boxes. That is a use of target labels - not
        # UDA-legal - and it is not what the method does.
        #
        # Matching the paper, an unsupervised domain is loaded RAW: no augmentation at all, not
        # even the label-free world-level ones, and no requirement that it carry boxes.
        self.unsupervised = self.dataset_cfg.get('UNSUPERVISED', False)
        if self.unsupervised or not self.training:
            self.data_augmentor = None
        else:
            self.data_augmentor = DataAugmentor(
                self.root_path, self.dataset_cfg.DATA_AUGMENTOR, self.dataset_class_names,
                logger=self.logger,
                map_ontology_dataset_to_model=self.map_ontology_dataset_to_model,
                dataset_ontology=self.dataset_ontology
            )
        self.data_processor = DataProcessor(
            self.dataset_cfg.DATA_PROCESSOR, point_cloud_range=self.point_cloud_range,
            training=self.training, num_point_features=self.point_feature_encoder.num_point_features,
            hist_dist_src=self.hist_dist[self.dataset_ontology], hist_dist_tgt=self.hist_dist[point_calib_target]
        )
        self.grid_size = self.data_processor.grid_size
        self.voxel_size = self.data_processor.voxel_size
        # DALI PTSN. Held on the dataset as well as on the processor so that the inverse applied
        # to predictions can be read back from the very object that applied the forward transform
        # (self_training_utils.save_pseudo_label_epoch), rather than from config a second time.
        self.ptsn_scale = 1.0
        # Self-training pseudo-labels, held ON the dataset so they reach DataLoader workers however
        # those are started. `fill_pseudo_labels` used to read `self_training_utils.PSEUDO_LABELS`
        # directly, which works under fork (copy-on-write inherits the dict) and fails under
        # spawn, which is what every DDP run uses: a spawned worker re-imports the module and sees
        # an EMPTY dict. train_model_st installs the live dict here (set_pseudo_labels) before any
        # loader is iterated; each re-fork/re-spawn after a generation pass pickles the current
        # contents. None means "read the module global", the pre-DDP behaviour.
        self.pseudo_labels = None
        # LiDAR Distillation. Present => __getitem__ yields a (student, teacher) pair in training;
        # absent => this dataset behaves exactly as before, which is what keeps every other family
        # untouched. `beam_centroids` caches the fitted ring elevations per dataset instance, i.e.
        # per DataLoader worker.
        self.beam_distill_cfg = self.dataset_cfg.get('BEAM_DISTILL', None)
        # BEAM_DROP: keep KEEP_BEAMS of the source's NUM_BEAMS rings, a random subset per frame, in
        # training only - the beam-count-matching control for a dense -> sparse pair. Both blocks
        # need ring labels, which `_attach_ring_labels` computes BEFORE augmentation, about the
        # sensor (SHIFT_COOR), and carries through the augmentor as a trailing point column.
        self.beam_drop_cfg = self.dataset_cfg.get('BEAM_DROP', None)
        assert self.beam_distill_cfg is None or self.beam_drop_cfg is None, \
            'BEAM_DISTILL and BEAM_DROP both drop rings from the same cloud; set one of them'
        # DTS_VIEWS {NUM_BEAMS, KEEP_PROB, TEACHER_KEEP_PROB} (training only; absent = unchanged): DTS's two views of
        # one target frame (experiments_md T05 §5 item 51, row D) - a student view with each beam kept with probability
        # KEEP_PROB and a teacher view with its own independent mask (TEACHER_KEEP_PROB; null = the whole cloud), both
        # split after ONE augmentation draw (see _split_for_dts). Ring labels must come from the stored point order
        # (a dataset override of _attach_ring_labels: KITTI, Waymo), never from elevation clustering.
        self.dts_views_cfg = self.dataset_cfg.get('DTS_VIEWS', None)
        assert self.dts_views_cfg is None or (self.beam_distill_cfg is None and self.beam_drop_cfg is None), \
            'DTS_VIEWS, BEAM_DISTILL and BEAM_DROP all drop rings from the same cloud; set one of them'
        self.beam_centroids = None
        self.total_epochs = 0
        self._merge_all_iters_to_one_epoch = False

    @property
    def mode(self):
        return 'train' if self.training else 'test'

    def __getstate__(self):
        d = dict(self.__dict__)
        del d['logger']
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)

    def sensor_from_vehicle(self, frame_id):
        """3x3 rotation vehicle -> sensor for this frame, or None if the dataset has no extrinsic."""
        return None

    def level_rotation_for(self, frame_id):
        """The LEVEL_COOR rotation for this frame (about the sensor origin), or None when unset."""
        if not self.level_cfg:
            return None
        return level_utils.level_rotation(
            self.sensor_from_vehicle(frame_id),
            pitch_deg=self.level_cfg.get('PITCH_DEG', 0.0),
            roll_deg=self.level_cfg.get('ROLL_DEG', 0.0),
            from_extrinsic=self.level_cfg.get('FROM_EXTRINSIC', True))

    def generate_prediction_dicts(self, batch_dict, pred_dicts, class_names, output_path=None):
        """
        Args:
            batch_dict:
                frame_id:
            pred_dicts: list of pred_dicts
                pred_boxes: (N, 7 or 9), Tensor
                pred_scores: (N), Tensor
                pred_labels: (N), Tensor
            class_names:
            output_path:

        Returns:

        """

        def get_template_prediction(num_samples):
            box_dim = 9 if self.dataset_cfg.get('TRAIN_WITH_SPEED', False) else 7
            ret_dict = {
                'name': np.zeros(num_samples), 'score': np.zeros(num_samples),
                'boxes_lidar': np.zeros([num_samples, box_dim]), 'pred_labels': np.zeros(num_samples)
            }
            return ret_dict

        def generate_single_sample_dict(box_dict, frame_id):
            pred_scores = box_dict['pred_scores'].cpu().numpy()
            pred_boxes = box_dict['pred_boxes'].cpu().numpy()
            pred_labels = box_dict['pred_labels'].cpu().numpy()
            pred_dict = get_template_prediction(pred_scores.shape[0])
            if pred_scores.shape[0] == 0:
                return pred_dict
            if self.dataset_cfg.get('SHIFT_COOR', None):
                pred_boxes[:, 0:3] -= self.dataset_cfg.SHIFT_COOR
            level_R = self.level_rotation_for(frame_id)
            if level_R is not None:
                pred_boxes = level_utils.rotate_boxes(pred_boxes, level_R.T)

            pred_dict['name'] = np.array(class_names)[pred_labels - 1]
            pred_dict['score'] = pred_scores
            pred_dict['boxes_lidar'] = pred_boxes
            pred_dict['pred_labels'] = pred_labels

            # print("name in generate_single_sample_dict:", pred_dict['name'])
            return pred_dict

        annos = []
        for index, box_dict in enumerate(pred_dicts):
            single_pred_dict = generate_single_sample_dict(box_dict, batch_dict['frame_id'][index])
            single_pred_dict['frame_id'] = batch_dict['frame_id'][index]
            if 'metadata' in batch_dict:
                single_pred_dict['metadata'] = batch_dict['metadata'][index]
            annos.append(single_pred_dict)

        return annos

    @staticmethod
    def __vis__(points, gt_boxes, ref_boxes=None, gt_scores=None, ref_scores=None, labels=None, use_fakelidar=False):
        import visual_utils.visualize_utils as vis
        import mayavi.mlab as mlab
        gt_boxes = copy.deepcopy(gt_boxes)
        if use_fakelidar:
            gt_boxes = box_utils.boxes3d_kitti_lidar_to_fakelidar(gt_boxes)

        if ref_boxes is not None:
            ref_boxes = copy.deepcopy(ref_boxes)
            if use_fakelidar:
                ref_boxes = box_utils.boxes3d_kitti_lidar_to_fakelidar(ref_boxes)

        vis.draw_scenes(points, gt_boxes, ref_boxes=ref_boxes, gt_scores=gt_scores,
                        ref_scores=ref_scores, ref_labels=labels)
        # mlab.show(stop=True)

    @staticmethod
    def __vis_fake__(points, gt_boxes, ref_boxes=None, scores=None, use_fakelidar=True):
        import visual_utils.visualize_utils as vis
        import mayavi.mlab as mlab
        gt_boxes = copy.deepcopy(gt_boxes)
        if use_fakelidar:
            gt_boxes = box_utils.boxes3d_kitti_lidar_to_fakelidar(gt_boxes)

        if ref_boxes is not None:
            ref_boxes = copy.deepcopy(ref_boxes)
            if use_fakelidar:
                ref_boxes = box_utils.boxes3d_kitti_lidar_to_fakelidar(ref_boxes)

        vis.draw_scenes(points, gt_boxes, ref_boxes=ref_boxes, ref_scores=scores)
        # mlab.show(stop=True)

    @staticmethod
    def extract_fov_data(points, fov_degree, heading_angle):
        """
        Args:
            points: (N, 3 + C)
            fov_degree: [0~180]
            heading_angle: [0~360] in lidar coords, 0 is the x-axis, increase clockwise
        Returns:
        """
        half_fov_degree = fov_degree / 180 * np.pi / 2
        heading_angle = -heading_angle / 180 * np.pi
        points_new = common_utils.rotate_points_along_z(
            points.copy()[np.newaxis, :, :], np.array([heading_angle])
        )[0]
        angle = np.arctan2(points_new[:, 1], points_new[:, 0])
        fov_mask = ((np.abs(angle) < half_fov_degree) & (points_new[:, 0] > 0))
        points = points_new[fov_mask]
        return points

    @staticmethod
    def extract_fov_gt(gt_boxes, fov_degree, heading_angle):
        """
        Args:
            anno_dict:
            fov_degree: [0~180]
            heading_angle: [0~360] in lidar coords, 0 is the x-axis, increase clockwise
        Returns:
        """
        half_fov_degree = fov_degree / 180 * np.pi / 2
        heading_angle = -heading_angle / 180 * np.pi
        gt_boxes_lidar = copy.deepcopy(gt_boxes)
        gt_boxes_lidar = common_utils.rotate_points_along_z(
            gt_boxes_lidar[np.newaxis, :, :], np.array([heading_angle])
        )[0]
        gt_boxes_lidar[:, 6] += heading_angle
        gt_angle = np.arctan2(gt_boxes_lidar[:, 1], gt_boxes_lidar[:, 0])
        fov_gt_mask = ((np.abs(gt_angle) < half_fov_degree) & (gt_boxes_lidar[:, 0] > 0))
        return fov_gt_mask

    def set_pseudo_labels(self, pseudo_labels):
        """Install the pseudo-label dict this dataset's workers must read (see __init__).

        Pass `self_training_utils.PSEUDO_LABELS` itself, not a copy: generation passes rewrite that
        dict IN PLACE (clear + update), so one reference stays current for the whole run, and each
        worker re-fork/re-spawn after a pass pickles whatever it holds at that moment.
        """
        self.pseudo_labels = pseudo_labels

    def fill_pseudo_labels(self, input_dict):
        gt_boxes = self_training_utils.load_ps_label(
            input_dict['frame_id'], getattr(self, 'pseudo_labels', None))
        gt_scores = gt_boxes[:, 8]
        gt_classes = gt_boxes[:, 7]
        gt_boxes = gt_boxes[:, :7]

        # only suitable for only one classes, generating gt_names for prepare data
        gt_names = np.array(self.class_names)[np.abs(gt_classes.astype(np.int32)) - 1]

        input_dict['gt_boxes'] = gt_boxes
        input_dict['gt_names'] = gt_names
        input_dict['gt_classes'] = gt_classes
        input_dict['gt_scores'] = gt_scores
        input_dict['pos_ps_bbox'] = np.zeros((len(self.class_names)), dtype=np.float32)
        input_dict['ign_ps_bbox'] = np.zeros((len(self.class_names)), dtype=np.float32)
        for i in range(len(self.class_names)):
            num_total_boxes = (np.abs(gt_classes) == (i+1)).sum()
            num_ps_bbox = (gt_classes == (i+1)).sum()
            input_dict['pos_ps_bbox'][i] = num_ps_bbox
            input_dict['ign_ps_bbox'][i] = num_total_boxes - num_ps_bbox

        if (getattr(self, 'dataset_cfg', None) or {}).get(common_utils.ANALYSIS_TARGET_GT_KEY, None):
            # PL-GT (ANALYSIS; absent = unchanged): these labels ARE the target's ground truth, already through the
            # oracle's zero-point filter on the STORED count (self_training_utils.target_gt_to_pseudo_label_entry).
            # Hand that count to prepare_data, as the oracle's labels carry theirs, instead of recounting on the
            # first-return cloud, which would drop the boxes the oracle trained on with only other returns inside.
            labels = getattr(self, 'pseudo_labels', None)
            labels = labels if labels is not None else self_training_utils.PSEUDO_LABELS
            input_dict['num_points_in_gt'] = np.asarray(labels[input_dict['frame_id']]['num_points_in_gt'])
        elif (getattr(self, 'dataset_cfg', None) or {}).get(common_utils.ANALYSIS_TARGET_PL_MATCH_KEY, None):
            # PL-MATCH (ANALYSIS; absent = unchanged; experiments_md 20261028_05): a box whose geometry was replaced by
            # a GT box carries that GT's STORED count and is filtered as PL-GT filters its GT boxes; every other box
            # (an unmatched positive or the ignore band, count PL_MATCH_RECOUNT) is recounted here on the loaded
            # cloud with the very call prepare_data makes when the count is absent (nothing touches the points or
            # boxes in between), i.e. exactly as the plain pseudo-label path treats it.
            labels = getattr(self, 'pseudo_labels', None)
            labels = labels if labels is not None else self_training_utils.PSEUDO_LABELS
            stored = np.asarray(labels[input_dict['frame_id']]['num_points_in_gt']).astype(np.int64)
            assert len(stored) == len(gt_boxes), (input_dict['frame_id'], len(stored), len(gt_boxes))
            counts = stored.copy()
            recount = stored == self_training_utils.PL_MATCH_RECOUNT
            if recount.any():
                counts[recount] = roiaware_pool3d_utils.points_in_boxes_cpu(
                    torch.from_numpy(input_dict['points'][:, :3]),
                    torch.from_numpy(gt_boxes[recount])).numpy().sum(axis=1)
            input_dict['num_points_in_gt'] = counts
        else:
            input_dict.pop('num_points_in_gt', None)

    def merge_all_iters_to_one_epoch(self, merge=True, epochs=None):
        if merge:
            self._merge_all_iters_to_one_epoch = True
            self.total_epochs = epochs
        else:
            self._merge_all_iters_to_one_epoch = False

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, index):
        """
        To support a custom dataset, implement this function to load the raw data (and labels), then transform them to
        the unified normative coordinate and call the function self.prepare_data() to process the data and send them
        to the model.

        Args:
            index:

        Returns:

        """
        raise NotImplementedError

    def prepare_data(self, data_dict):
        """
        Args:
            data_dict:
                points: (N, 3 + C_in)
                gt_boxes: optional, (N, 7 + C) [x, y, z, dx, dy, dz, heading, ...]
                gt_names: optional, (N), string
                ...

        Returns:
            data_dict:
                frame_id: string
                points: (N, 3 + C_in)
                gt_boxes: optional, (N, 7 + C) [x, y, z, dx, dy, dz, heading, ...]
                gt_names: optional, (N), string
                use_lead_xyz: bool
                voxels: optional (num_voxels, max_points_per_voxel, 3 + C)
                voxel_coords: optional (num_voxels, 3)
                voxel_num_points: optional (num_voxels)
                ...
        """
        # print("data_dict[gt_names] in the beginning of prepare_data", data_dict['gt_names'])

        # NORM_STATS_CONE (experiments_md T05 §5 item 74b; absent = unchanged): the frame's scoring cone for the normalization
        # layers' statistics (norm_cone.py), its axis tracked through the augmentor below.
        cone = norm_cone.cone_of(self.dataset_cfg)
        cone_heading = None if cone is None else cone[1]

        # EVAL_OSENS2 (ANALYSIS, evaluation only; absent = unchanged): one perturbation of the evaluation cloud's points
        # (pitch, background / foreground thinning, ground removal) for the target-oracle sensitivity analysis OSENS-2
        # (experiments_md 20261025_03; osens2_utils.py). Here, before the class filter, every box the loader keeps is
        # seen; GT boxes are never moved.
        if not self.training and self.dataset_cfg.get('EVAL_OSENS2', None) is not None:
            from .osens2_utils import apply_in_prepare_data
            data_dict = apply_in_prepare_data(data_dict, self.dataset_cfg.EVAL_OSENS2)

        # ontology remapping
        # Pseudo-labelled names are ALREADY in the model vocabulary and must not be mapped again.
        # `fill_pseudo_labels` builds gt_names from `self.class_names` ('Car', 'Pedestrian',
        # 'Cyclist'), while this map is keyed by the DATASET vocabulary ('car', 'bicycle', ...), so
        # a second pass raises `KeyError: 'Car'` - job 25940, which is the first time anything ever
        # read a pseudo-labelled target through prepare_data (the foreground calibration does).
        # The condition mirrors exactly the one under which fill_pseudo_labels ran in __getitem__,
        # so an eval-mode pass over the same dataset still maps normally.
        names_are_pseudo_labels = bool(
            self.dataset_cfg.get('USE_PSEUDO_LABEL', False)) and self.training

        if self.map_ontology_dataset_to_model is not None and not names_are_pseudo_labels:
            updated_gt_names = []
            # print("data_dict[gt_names] in prepare_data before ontology remap", data_dict['gt_names'])
            # print("self.map_ontology_dataset_to_model", self.map_ontology_dataset_to_model)
            for index in range(data_dict['gt_names'].size):
                # Note: previously updated name is trancated due to initially allocated smaller memory size.
                # Resolved by newly creating numpy.array instead of updating existing element.
                name = data_dict['gt_names'][index]
                if name not in self.map_ontology_dataset_to_model:
                    # A bare KeyError here names only the missing key, which sent job 25940's
                    # diagnosis through the wrong layer. Say which vocabulary was expected and
                    # what the most likely cause is.
                    looks_mapped = name in (self.class_names or [])
                    raise KeyError(
                        '{!r} is not in the {!r} -> {!r} ontology map (keys: {}). {}'.format(
                            name, self.dataset_ontology, self.model_ontology_name,
                            sorted(self.map_ontology_dataset_to_model)[:8],
                            'It IS one of the model class names, so these gt_names have already '
                            'been mapped - something set them in model vocabulary (pseudo-labels '
                            'do) and they are being mapped a second time.' if looks_mapped else
                            'Expected a name in the DATASET vocabulary.'))
                updated_gt_names.append(self.map_ontology_dataset_to_model[name])
            assert len(updated_gt_names) == len(data_dict['gt_names'])
            data_dict['gt_names'] = np.array(updated_gt_names)
            # print("data_dict[gt_names] in prepare_data after ontology remap", data_dict['gt_names'])

        # Multi-head handling
        if ":" in self.dataset_class_names[0]:
            updated_gt_names = []
            for index in range(data_dict['gt_names'].size):
                # Note: previously updated name is trancated due to initially allocated smaller memory size.
                # Resolved by newly creating numpy.array instead of updating existing element.
                if ":" in data_dict['gt_names'][index]:
                    updated_gt_names.append(data_dict['gt_names'][index])
                else:
                    updated_gt_names.append(self.dataset_ontology + ":" + data_dict['gt_names'][index])
                assert (updated_gt_names[-1].count(":") == 1)
            data_dict['gt_names'] = np.array(updated_gt_names)
            # print("data_dict[gt_names] in prepare_data after multi-head label update", data_dict['gt_names'])

        ring_cfg = self.beam_distill_cfg if self.beam_distill_cfg is not None else self.beam_drop_cfg
        if ring_cfg is None:
            ring_cfg = getattr(self, 'dts_views_cfg', None)  # getattr: datasets built without __init__ (test stubs)
            if ring_cfg is not None:
                assert type(self)._attach_ring_labels is not DatasetTemplate._attach_ring_labels, \
                    'DTS_VIEWS needs ring labels from the stored point order (%s has no override)' % type(self).__name__
        if ring_cfg is not None and self.training:
            data_dict = self._attach_ring_labels(data_dict, ring_cfg)

        # IGNORE_OTHER_CLASSES (training only, off unless set): a labelled box whose class is outside
        # CLASS_NAMES (nuScenes truck / bus / trailer / barrier ... under the KITTI ontology) is kept as a
        # class-less IGNORE region instead of being dropped, so its points are not learned as background.
        # Generic by construction - every class outside CLASS_NAMES, none chosen - and it reads only the
        # labels of the domain it is set on, i.e. the SOURCE. Only CenterHead understands the label;
        # an anchor head indexes classes with abs() and fails loudly on it.
        ignore_other_classes = (self.training and not self.unsupervised
                                and bool(self.dataset_cfg.get('IGNORE_OTHER_CLASSES', False)))

        # `and not self.unsupervised`: everything in this block reads or rewrites ground truth -
        # the zero-point filter, the assert, the class mask and the augmentor - so a DA target
        # must skip all of it. See the note at self.unsupervised in __init__.
        if self.training and not self.unsupervised:
            # filter gt_boxes without points
            num_points_in_gt = data_dict.get('num_points_in_gt', None)
            if num_points_in_gt is None:
                num_points_in_gt = roiaware_pool3d_utils.points_in_boxes_cpu(
                    torch.from_numpy(data_dict['points'][:, :3]),
                    torch.from_numpy(data_dict['gt_boxes'][:, :7])).numpy().sum(axis=1)
            mask = (num_points_in_gt >= self.dataset_cfg.get('MIN_POINTS_OF_GT', 1))
            data_dict['gt_boxes'] = data_dict['gt_boxes'][mask]
            data_dict['gt_names'] = data_dict['gt_names'][mask]
            if 'gt_classes' in data_dict:
                data_dict['gt_classes'] = data_dict['gt_classes'][mask]
                data_dict['gt_scores'] = data_dict['gt_scores'][mask]

            assert 'gt_boxes' in data_dict, 'gt_boxes should be provided for training'
            gt_boxes_mask = np.array([n in self.class_names for n in data_dict['gt_names']], dtype=np.bool_)
            aug_input = {**data_dict, 'gt_boxes_mask': gt_boxes_mask}
            if ignore_other_classes:
                aug_input['gt_boxes_ignore_mask'] = ~gt_boxes_mask

            # ROW_EXTRUSION (experiments_md 20261021_02; T05 §5 RX): source points stacked in height at the target
            # lattice's rows, bounded by the source boxes (augmentor/row_extrusion.py). RR's slot: after the zero-point
            # filter, before the augmentor queue; only 'points' changes and the global RNG is not advanced. Absent =
            # unchanged.
            if self.dataset_cfg.get('ROW_EXTRUSION', None) is not None:
                from .augmentor import row_extrusion
                aug_input = row_extrusion.apply_in_loader(aug_input, self.dataset_cfg.ROW_EXTRUSION)

            if cone is not None:
                aug_input['points'] = norm_cone.add_probe(aug_input['points'], cone_heading)
            data_dict = self.data_augmentor.forward(data_dict=aug_input)
            if cone is not None:
                data_dict['points'], cone_heading = norm_cone.pop_probe(data_dict['points'])

        if data_dict.get('gt_boxes', None) is not None:
            if ignore_other_classes:
                # Every box is kept; those outside CLASS_NAMES carry IGNORE_CLASS_LABEL, which CenterHead
                # turns into a zero-weight region of the heatmap loss instead of background.
                selected = np.ones(len(data_dict['gt_names']), dtype=np.bool_)
            else:
                selected = common_utils.keep_arrays_by_name(data_dict['gt_names'], self.class_names)
            # print("self.class_names", self.class_names)
            # print("selected:", selected)
            data_dict['gt_boxes'] = data_dict['gt_boxes'][selected]
            data_dict['gt_names'] = data_dict['gt_names'][selected]
            # for pseudo label has ignore labels.
            if 'gt_classes' not in data_dict:
                gt_classes = np.array([self.class_names.index(n) + 1 if n in self.class_names
                                       else common_utils.IGNORE_CLASS_LABEL
                                       for n in data_dict['gt_names']], dtype=np.int32)
            else:
                gt_classes = data_dict['gt_classes'][selected]
                data_dict['gt_scores'] = data_dict['gt_scores'][selected]
            # Concatenates gt_classes to gt_boxes and expands the dimension from 7 to 8.
            gt_boxes = np.concatenate((data_dict['gt_boxes'], gt_classes.reshape(-1, 1).astype(np.float32)), axis=1)
            data_dict['gt_boxes'] = gt_boxes

        # LiDAR Distillation: one augmented cloud, two beam resolutions.
        if self.beam_distill_cfg is not None and self.training:
            return self._split_for_beam_distillation(data_dict)
        if getattr(self, 'dts_views_cfg', None) is not None and self.training:
            return self._split_for_dts(data_dict)
        if self.beam_drop_cfg is not None and self.training:
            ring, data_dict['points'] = self._pop_ring_labels(data_dict['points'])
            data_dict['points'] = data_dict['points'][beam_downsample_utils.random_ring_subset_mask(
                ring, self.beam_drop_cfg.NUM_BEAMS, self.beam_drop_cfg.KEEP_BEAMS)]

        # Intensity statistics (pcdet/datasets/intensity_calibration.py) need the points as they stand
        # here: augmented exactly like `gt_boxes`, and still carrying every source feature - the encoder
        # below drops intensity in the x, y, z protocol. Off unless a statistics pass sets it.
        if getattr(self, 'keep_raw_points', False):
            data_dict['points_raw'] = np.array(data_dict['points'], copy=True)

        data_dict = self.point_feature_encoder.forward(data_dict)

        data_dict = self.data_processor.forward(
            data_dict=data_dict
        )
        if cone is not None:
            data_dict['norm_cone'] = norm_cone.params(cone[0], cone_heading, self.point_cloud_range)

        # if self.training and len(data_dict['gt_boxes']) == 0:
        #     new_index = np.random.randint(self.__len__())
        #     return self.__getitem__(new_index)
        # print("selected gt_names at prepare_data:", data_dict['gt_names'])
        # print("gt_classes at prepare_data:", gt_classes)
        # data_dict.pop('gt_names', None)
        # data_dict.pop('gt_classes', None)

        return data_dict

    def _attach_ring_labels(self, data_dict, ring_cfg):
        """Append each point's laser ring as a trailing column, measured about the SENSOR.

        Runs before augmentation, when the only transform applied since the file was read is
        SHIFT_COOR, so the sensor sits exactly at SHIFT_COOR. Every augmentation in use keeps
        trailing columns: world flip / rotation / scaling touch x, y, z only, and object scaling
        moves whole rows (and removes some), so a per-point label survives where a precomputed
        mask would not. `_pop_ring_labels` strips the column before the point feature encoder.
        """
        points = data_dict['points']
        origin = self.dataset_cfg.get('SHIFT_COOR', None) or (0.0, 0.0, 0.0)
        label, self.beam_centroids = beam_downsample_utils.ring_labels(
            points, ring_cfg.NUM_BEAMS, sensor_origin=origin, centroids=self.beam_centroids,
            max_fit_points=ring_cfg.get('MAX_FIT_POINTS', 20000))
        data_dict['points'] = np.concatenate(
            [points, label.reshape(-1, 1).astype(points.dtype)], axis=1)
        return data_dict

    @staticmethod
    def _pop_ring_labels(points):
        """(ring label per point, the points without the label column)."""
        return points[:, -1].astype(np.int64), np.ascontiguousarray(points[:, :-1])

    def _split_for_beam_distillation(self, data_dict):
        """Return (student, teacher) views of ONE augmented frame, at two beam resolutions.

        The LiDAR Distillation baseline imitates the teacher's BEV feature map cell by cell, so the
        two streams must describe the SAME scene in the SAME pose - a teacher rotated differently
        from its student makes the imitation loss compare unrelated locations and is worse than no
        loss at all. The reference implementation runs two independent Dataset objects over the same
        index and copies the student's sampled augmentation parameters into the teacher
        (`MyDataset.__getitem__`, keys `random_flip_along_x` / `global_rotation` / `global_scaling`),
        which requires those parameters to be recorded, replayed, and kept in step with every future
        augmentation that is added.

        Splitting AFTER the augmentor removes the problem rather than solving it: there is one draw,
        so there is nothing to keep in step, and alignment is exact by construction rather than by
        agreement between two code paths. It also halves the file reads, which matters on this
        cluster - a cold NFS lidar read costs 47 ms against 2 ms warm.

        Both streams keep identical `gt_boxes`: the boxes are fixed before this point, and no later
        stage filters them by point count, so a mask built from GT is valid for both feature maps.
        """
        beam_ratio = self.beam_distill_cfg.get('BEAM_RATIO', 1)
        bin_ratio = self.beam_distill_cfg.get('BIN_RATIO', 1)
        assert beam_ratio > 1 or bin_ratio > 1, \
            'BEAM_DISTILL with BEAM_RATIO 1 and BIN_RATIO 1 would give the student the teacher\'s ' \
            'own cloud, making the imitation loss identically zero. Set one of them.'

        # Rings come from the label `_attach_ring_labels` computed before augmentation, about the
        # sensor. Until 2026-10-01 they were re-derived here from the shifted, augmented cloud,
        # which recovers no rings at all (keep-mask agreement 0.50 with the true one) - so the
        # student was thinned by elevation bands about the ground, not by laser rings.
        ring, points = self._pop_ring_labels(data_dict['points'])
        _, phi, _ = beam_downsample_utils.compute_angles(points)
        student_points = points[beam_downsample_utils.generate_mask(
            phi, ring, self.beam_distill_cfg.NUM_BEAMS, beam_ratio=beam_ratio, bin_ratio=bin_ratio)]
        data_dict['points'] = points

        def _stream(points):
            # Fresh arrays per stream: the processor edits 'points' and 'gt_boxes' in place, so two
            # streams sharing either would have the first one processed corrupt the second.
            stream = dict(data_dict)
            stream['points'] = points.copy()
            if stream.get('gt_boxes', None) is not None:
                stream['gt_boxes'] = stream['gt_boxes'].copy()
            if stream.get('gt_names', None) is not None:
                stream['gt_names'] = stream['gt_names'].copy()
            stream = self.point_feature_encoder.forward(stream)
            return self.data_processor.forward(data_dict=stream)

        # STUDENT_ONLY (opt-in): LiDAR Distillation's pseudo-low-beam DATA STEP alone - the student's cloud, exactly
        # as a distillation run's student sees it, as a single sample with no teacher stream (and so no DISTILL).
        # The data-only control that separates LD's beam-count decimation from its distillation, and from a
        # spacing-matched selection (RING_PATTERN; experiments_md 20261005_01 §15.9).
        if self.beam_distill_cfg.get('STUDENT_ONLY', False):
            return _stream(student_points)
        # TEACHER_BEAM_RATIO / TEACHER_BIN_RATIO (opt-in; absent = the teacher runs the UNTOUCHED cloud, as before): a
        # LATER stage of the paper's progressive curriculum (Algorithm 1). There the teacher D_{j-1} is the previous
        # stage's student, so it sees the previous stage's cloud: Waymo -> nuScenes stage 2 has the teacher on 64 -> 32
        # rows (2, 1) and the student on 64 -> 16* (4, 2). Both masks come from the same ring labels and azimuths of the
        # same augmented frame; the student must be a coarser decimation of the teacher's cloud (experiments_md
        # 20261003_05 §5 item 102).
        t_beam = self.beam_distill_cfg.get('TEACHER_BEAM_RATIO', None)
        t_bin = self.beam_distill_cfg.get('TEACHER_BIN_RATIO', None)
        if t_beam is None and t_bin is None:
            teacher_points = data_dict['points']
        else:
            t_beam, t_bin = t_beam or 1, t_bin or 1
            assert beam_ratio % t_beam == 0 and bin_ratio % t_bin == 0 and (beam_ratio, bin_ratio) != (t_beam, t_bin), \
                'TEACHER_BEAM_RATIO / TEACHER_BIN_RATIO (%d, %d) must divide the student\'s BEAM_RATIO / BIN_RATIO ' \
                '(%d, %d) and differ from them: the student is the next, coarser stage of the teacher\'s cloud' % (
                    t_beam, t_bin, beam_ratio, bin_ratio)
            teacher_points = points[beam_downsample_utils.generate_mask(
                phi, ring, self.beam_distill_cfg.NUM_BEAMS, beam_ratio=t_beam, bin_ratio=t_bin)]
        # Student first, so that if the pair is ever logged the order matches the loss's argument
        # order. The teacher is the higher-beam stream.
        return _stream(student_points), _stream(teacher_points)

    def _split_for_dts(self, data_dict):
        """(student, teacher) views of ONE augmented target frame for DTS (DTS_VIEWS; item 51 row D).

        Released DTS (kitti_dataset_mt.py) reads the frame once, augments the student copy and leaves the teacher copy
        un-augmented, then matches the two views' boxes after an inverse transform that is applied to another tensor
        (the frame mismatch item 51 corrects). Splitting after the augmentor, as _split_for_beam_distillation does, puts
        both views in one pose, so the graph nodes compare like with like; the departure is that the teacher's view is
        augmented too. Each view draws its own per-beam Bernoulli mask (dts_utils.beam_keep_mask); points without a
        beam (ring < 0) stay in both. Both views keep the same gt_boxes (the pseudo-labels).
        """
        from ..utils.dts_utils import beam_keep_mask
        ring, points = self._pop_ring_labels(data_dict['points'])
        cfg = self.dts_views_cfg
        if cfg.get('MODE', 'downsample') == 'upsample':
            # MODE upsample (nuScenes target, released DTS's W->N; experiments_md T05 §5 item 132 B2): the trailing column is
            # the interpolation flag, so the student takes the up-sampled cloud and the teacher the original points only.
            assert set(np.unique(ring).tolist()) <= {0, 1}, 'DTS_VIEWS upsample expects a 0 / 1 interpolation flag'
            student, teacher = points, points[ring == 0]
        else:
            student = points[beam_keep_mask(ring, cfg.NUM_BEAMS, cfg.KEEP_PROB)]
            tp = cfg.get('TEACHER_KEEP_PROB', None)
            teacher = points if tp is None else points[beam_keep_mask(ring, cfg.NUM_BEAMS, tp)]

        def _stream(pts):
            stream = dict(data_dict)
            stream['points'] = pts.copy()
            for key in ('gt_boxes', 'gt_names', 'gt_classes', 'gt_scores'):
                if stream.get(key, None) is not None:
                    stream[key] = stream[key].copy()
            stream = self.point_feature_encoder.forward(stream)
            return self.data_processor.forward(data_dict=stream)

        return _stream(student), _stream(teacher)

    @staticmethod
    def collate_batch(batch_list, _unused=False):
        # A beam-distillation dataset yields (student, teacher) pairs, so collate each side
        # separately and hand back two batch dicts. Mirrors the reference implementation's branch.
        if len(batch_list) > 0 and isinstance(batch_list[0], tuple):
            return [DatasetTemplate.collate_batch([pair[i] for pair in batch_list])
                    for i in range(len(batch_list[0]))]

        data_dict = defaultdict(list)
        for cur_sample in batch_list:
            for key, val in cur_sample.items():
                data_dict[key].append(val)
        batch_size = len(batch_list)
        ret = {}

        for key, val in data_dict.items():
            try:
                if key in ['voxels', 'voxel_num_points']:
                    ret[key] = np.concatenate(val, axis=0)
                elif key in ['points', 'voxel_coords']:
                    coors = []
                    for i, coor in enumerate(val):
                        coor_pad = np.pad(coor, ((0, 0), (1, 0)), mode='constant', constant_values=i)
                        coors.append(coor_pad)
                    ret[key] = np.concatenate(coors, axis=0)
                elif key in ['gt_boxes']:
                    max_gt = max([len(x) for x in val])
                    batch_gt_boxes3d = np.zeros((batch_size, max_gt, val[0].shape[-1]), dtype=np.float32)
                    for k in range(batch_size):
                        batch_gt_boxes3d[k, :val[k].__len__(), :] = val[k]
                    ret[key] = batch_gt_boxes3d
                elif key in ['gt_scores']:
                    max_gt = max([len(x) for x in val])
                    batch_scores = np.zeros((batch_size, max_gt), dtype=np.float32)
                    for k in range(batch_size):
                        batch_scores[k, :val[k].__len__()] = val[k]
                    ret[key] = batch_scores
                elif key in ['gt_names', 'gt_classes']:
                    max_gt = max([len(x) for x in val])
                    batch_names = np.full((batch_size, max_gt), "", dtype=object)
                    for k in range(batch_size):
                        batch_names[k, :val[k].__len__()] = val[k]
                    ret[key] = batch_names
                else:
                    ret[key] = np.stack(val, axis=0)
            except:
                print('Error in collate_batch: key=%s' % key)
                raise TypeError

        ret['batch_size'] = batch_size
        return ret

    def set_ptsn_scale(self, scale):
        """Install DALI's PTSN input scale on this dataset (see pcdet/utils/ptsn_utils.py).

        Call before any loader over this dataset is first iterated - workers fork a copy. The
        scaling itself only takes effect in eval mode, so a dataset shared between a training
        loader and a generation loader gets it on the generation pass alone.
        """
        scale = float(scale)
        assert scale > 0, 'PTSN scale must be positive, got %r' % scale
        self.ptsn_scale = scale
        self.data_processor.set_ptsn_scale(scale)

    def eval(self):
        self.training = False
        self.data_processor.eval()

    def train(self):
        self.training = True
        self.data_processor.train()
