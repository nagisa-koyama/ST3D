"""The segmentation rows' samples with ST3D's boxes beside them, for a detection head on SpUNet (experiments_md
20261230_02 §5; spunet_det.py): PandasetSegBoxes for PandaSet's two sensors, NuScenesSegBoxes for nuScenes' keyframes,
WaymoSegBoxes for Waymo's frames with point labels.

A sample's points, labels, voxel draw and augmentation are the segmentation loader's own, untouched: the box side only READS what the
segmentation side did. So a joint row sees, frame by frame, what the segmentation row with the same seed sees.
  - The boxes are ST3D's (PandasetDataset._get_annotations, or NuScenesDataset's infos; class map and zero-point filter as in
    prepare_data). The filter counts the points of the cloud the network is given, after a factor swap.
  - nuScenes' boxes are stored in the LIDAR_TOP frame (x right, y forward) and are turned with the points into PandaSet's axes
    (NuScenesSeg AXES x_forward); predictions are turned back before ST3D's metric reads them (to_box_frame).
  - They follow the points' rotation, scale and flips, by repeating the sample's draws from the same seed. The jitter moves
    points only.
  - The voxel grid starts at each cloud's own minimum, so the cells of the bottleneck (16 voxels, 0.8 m) lie differently
    in every sample. bev_window says which cell is the detector's first one and by how much (at most half a cell) that cell
    is off; the boxes are handed over in the detector's frame, and predictions are shifted back (spunet_det.py).
"""
import copy
import logging

import numpy as np
import torch

from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
from pcdet.utils import box_utils, common_utils

from .. import IGNORE
from ..nuscenes_seg import NuScenesSeg
from ..pandaset_seg import PandasetSeg, collate, frame_key
from ..waymo_seg import WaymoSeg, frame_key as waymo_key
from ..waymo_box_types import NAMED, PAIR, check_pair
from .dataset import UNSUPPORTED

STRIDE = 16                                  # SpUNet's four strided stages: voxels per bottleneck cell


def bev_window(origin, grid_size, lo):
    """origin: the voxel index (world / grid_size) of the grid's cell 0. Returns (cell0, shift): bottleneck cell
    c covers the detector's cell c - cell0, and world = detector frame + shift, |shift| <= half a cell."""
    lo_vox = np.rint(np.asarray(lo, dtype=np.float64) / grid_size)
    cell0 = np.rint((lo_vox - origin) / STRIDE)
    return cell0.astype(np.int64), ((cell0 * STRIDE + origin - lo_vox) * grid_size).astype(np.float32)


def grid_origin(sample, grid_size):
    """The voxel index of the sample's grid cell 0, from its own coordinates (grid_sample does not return it)."""
    o = np.floor(sample['feat'][:, :3] / np.asarray(grid_size)).astype(np.int64) - sample['grid_coord']
    if (o != o[0]).any():
        raise ValueError('%s: grid_coord is not a shifted voxel index of feat' % sample['frame_key'])
    return o[0]


def augment_boxes(boxes, rng, cfg):
    """pandaset_seg.augment on [N, 7] boxes. `rng` is a fresh generator with the seed the points' call got: the draws
    are repeated in its order, up to the jitter, which comes last and leaves boxes alone."""
    boxes = np.array(boxes, dtype=np.float32, copy=True)
    if cfg.get('ROTATE_Z_PROB', 0) and rng.random() < cfg['ROTATE_Z_PROB']:
        a = rng.uniform(-1, 1) * np.pi
        c, s = np.cos(a), np.sin(a)
        boxes[:, :2] = boxes[:, :2] @ np.array([[c, s], [-s, c]], dtype=np.float32)
        boxes[:, 6] += a
    if cfg.get('SCALE', None):
        boxes[:, :6] *= rng.uniform(*cfg['SCALE'])
    if cfg.get('FLIP_PROB', 0):
        if rng.random() < cfg['FLIP_PROB']:
            boxes[:, 0] = -boxes[:, 0]
            boxes[:, 6] = np.pi - boxes[:, 6]
        if rng.random() < cfg['FLIP_PROB']:
            boxes[:, 1] = -boxes[:, 1]
            boxes[:, 6] = -boxes[:, 6]
    boxes[:, 6] -= 2 * np.pi * np.floor(boxes[:, 6] / (2 * np.pi) + 0.5)
    return boxes


def box_dataset(det_cfg, device, training, logger):
    """ST3D's PandasetDataset for one sensor, from the detection row's config: DATA_CONFIG or DATA_CONFIG_TAR, whichever
    reads this sensor. Used for its annotations, its class map and its metric; no sample is drawn from it."""
    from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset
    block = _one_block(det_cfg, lambda b: b.DATASET == 'PandasetDataset' and int(b.get('LIDAR_DEVICE', 0)) == device,
                       'device %d' % device, UNSUPPORTED)
    return PandasetDataset(dataset_cfg=block, class_names=list(det_cfg.CLASS_NAMES), training=training,
                           logger=logger or logging.getLogger(__name__), model_ontology=det_cfg.get('ONTOLOGY', None))


NUSCENES_UNSUPPORTED = UNSUPPORTED + (
    'BALANCED_RESAMPLING', 'VEHICLE', 'LOCATION', 'CLASS_MAPPING', 'GT_FILTER', 'TRAIN_BEAM_UPSAMPLE', 'TRACK_AGG',
    'MAX_SWEEPS_BY_VEHICLE', 'SWEEP_COUNT_MIX', 'DTS_VIEWS')                 # each changes the frames, the boxes or the metric


def nuscenes_box_dataset(det_cfg, training, logger):
    """box_dataset for nuScenes: the block of a detection config that reads it."""
    from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
    block = _one_block(det_cfg, lambda b: b.DATASET == 'NuScenesDataset', 'nuScenes', NUSCENES_UNSUPPORTED)
    ds = NuScenesDataset(dataset_cfg=block, class_names=list(det_cfg.CLASS_NAMES), training=training,
                         logger=logger or logging.getLogger(__name__), model_ontology=det_cfg.get('ONTOLOGY', None))
    # The stored infos list ten sweeps and six cameras a frame (450 MB for train), and every spawned worker gets a copy.
    ds.infos = [{k: i[k] for k in ('token', 'lidar_path', 'gt_boxes', 'gt_names', 'num_lidar_pts')} for i in ds.infos]
    return ds


WAYMO_UNSUPPORTED = UNSUPPORTED + (
    'LIDAR_INDICES', 'RING_PATTERN', 'TRAIN_TOP_THIN', 'LIT_TRANSLATED', 'TRAIN_BEAM_DOWNSAMPLE', 'TRAIN_FACTOR_SWAP',
    'EVAL_FACTOR_SWAP', 'INFO_WITH_FAKELIDAR', 'FOV_POINTS_ONLY', 'DTS_VIEWS')


def waymo_box_dataset(det_cfg, training, logger, box_file, types=None):
    """box_dataset for Waymo: the block of a detection config that reads it, on the frames with point labels alone. box_file:
    of tools/analysis/pcseg_waymo_boxes.py for this split; the configs' SAMPLED_INTERVAL would skip half of them.
    types: waymo_box_types.BoxTypes, W->N's training set only: the head then names Vehicle's types, which no class map of ST3D reaches
    from Waymo (it is one name to one name), so the data set is built with the names that it does reach."""
    import pickle
    from pcdet.datasets.waymo.waymo_dataset import WaymoDataset

    class LabelledFrames(WaymoDataset):
        def include_waymo_data(self, mode):
            with open(box_file, 'rb') as f:
                self.infos = pickle.load(f)
            self._compensate, self._compensate_classes, self._sweep_infos, self._frame_index = False, None, [], {}

    block = _one_block(det_cfg, lambda b: b.DATASET == 'WaymoDataset', 'Waymo', WAYMO_UNSUPPORTED)
    names = list(det_cfg.CLASS_NAMES)
    if types is not None:
        types.check_classes(names, det_cfg.get('ONTOLOGY', None))
    reached = [n for n in names if types is None or n == 'car' or n not in NAMED]
    ds = LabelledFrames(dataset_cfg=block, class_names=reached, training=training,
                        logger=logger or logging.getLogger(__name__), model_ontology=det_cfg.get('ONTOLOGY', None))
    ds.class_names = names
    ds.__class__ = WaymoDataset                          # a class made in a function cannot be sent to a spawned worker
    return ds


def _one_block(det_cfg, wanted, what, unsupported):
    blocks = [det_cfg[k] for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR') if wanted(det_cfg[k])]
    if len(blocks) != 1:
        raise ValueError('%d data blocks of the detection config read %s' % (len(blocks), what))
    block = copy.deepcopy(blocks[0])
    present = [k for k in unsupported + ('IGNORE_OTHER_CLASSES',) if block.get(k, None)]
    if present or (block.get('MAX_SWEEPS', 1) or 1) > 1:
        raise ValueError('boxes for one unmodified frame per sample; unsupported: %s' % (present or 'MAX_SWEEPS > 1'))
    return block


def turn_boxes(boxes, back=False):
    """[N, 7+] boxes of the LIDAR_TOP frame in turn_axes' 'x_forward' axes (a quarter turn, the heading with it), or back."""
    out = boxes.clone() if torch.is_tensor(boxes) else np.array(boxes, copy=True)
    x, y = boxes[:, 0], boxes[:, 1]
    out[:, 0], out[:, 1] = (-y, x) if back else (y, -x)
    out[:, 6] = boxes[:, 6] + (np.pi / 2 if back else -np.pi / 2)
    return out


class _Boxes:
    """What the two loaders share. A loader gives annotations(index), keys() and, where its axes are turned, to_box_frame."""

    def _take(self, boxes, training):
        self.boxes = boxes
        shift = np.asarray(boxes.dataset_cfg.get('SHIFT_COOR', None) or [0.0, 0.0, 0.0], dtype=np.float32)
        if boxes.training != training or not np.array_equal(shift, self.shift):
            raise ValueError('the boxes are read with SHIFT_COOR %s, training %s; the points with %s, %s'
                             % (shift, boxes.training, self.shift, training))
        self.range = np.asarray(boxes.point_cloud_range, dtype=np.float32)
        self._coord = None                   # the cloud before augmentation, for the zero-point filter

    def to_box_frame(self, boxes):
        """Predicted boxes in the axes of ST3D's annotations, SHIFT_COOR still on (generate_prediction_dicts takes it off)."""
        return boxes

    def box_labels(self, index, names):
        """[M] 1-based class of each annotated box, 0 = no class of this row; negative = an ignore region to CenterHead."""
        ds = self.boxes
        names = [ds.map_ontology_dataset_to_model[n] for n in names]
        return np.array([ds.class_names.index(x) + 1 if x in ds.class_names else 0 for x in names], dtype=np.float32)

    def frame_boxes(self, index, coord):
        """[M, 8] x, y, z, dx, dy, dz, heading, class (1-based) of one frame, before augmentation: prepare_data's steps up
        to the augmentor and its class selection."""
        ds = self.boxes
        boxes, names = self.annotations(index)
        if len(boxes) == 0:
            return np.zeros((0, 8), dtype=np.float32)
        boxes[:, :3] += self.shift
        label = self.box_labels(index, names)
        n = points_in_boxes_cpu(torch.from_numpy(np.ascontiguousarray(coord[:, :3], dtype=np.float32)),
                                torch.from_numpy(boxes[:, :7])).numpy().sum(axis=1)
        keep = (n >= ds.dataset_cfg.get('MIN_POINTS_OF_GT', 1)) & (label != 0)
        boxes = np.concatenate([boxes, label[:, None]], axis=1)[keep]
        if self.factor_ops is not None and self.factor_ops.moves:
            boxes = self.factor_ops.move_boxes(boxes, self.keys([index])[0])
        return boxes

    def __getitem__(self, index):
        if self.training:                    # look at the seed the points are about to draw, and put it back
            state = np.random.get_state()
            seed = np.random.randint(0, 2 ** 31 - 1)
            np.random.set_state(state)
        sample = super().__getitem__(index)
        sample['bev_cell0'], sample['bev_shift'] = bev_window(grid_origin(sample, self.grid_size), self.grid_size,
                                                              self.range[:3])
        if self.training:
            boxes = self.frame_boxes(index, self._coord)
            if self.aug is not None:
                boxes[:, :7] = augment_boxes(boxes[:, :7], np.random.default_rng(seed), self.aug)
            if len(boxes):
                boxes = boxes[box_utils.mask_boxes_outside_range_numpy(boxes, self.range, min_num_corners=1)]
            boxes[:, :3] -= sample['bev_shift']
            sample['gt_boxes'] = boxes.astype(np.float32)
        return sample


class PandasetSegBoxes(_Boxes, PandasetSeg):
    """boxes: a box_dataset of the same sensor and split. Training samples gain gt_boxes [M, 8] in the detector's frame.
    Evaluation reads EVERY frame of the split, as the detection rows do: a sequence without point labels gets IGNORE on
    every point, so the segmentation score is that of the labelled sequences."""

    def __init__(self, cfg, training, boxes, logger=None):
        super().__init__(cfg, training, logger)
        self._take(boxes, training)
        if self.redraw:
            raise ValueError('REDRAW is not supported with boxes: their points are counted on the fixed cloud')
        self.infos = {(i['sequence'], int(i['frame_idx'])): i for i in boxes.pandaset_infos}
        self.labelled = set(self.sequences)
        if not training:
            if self.factor_ops is not None or self.render is not None:
                raise ValueError('boxes are scored on the recorded cloud, not on a perturbed one')
            wanted = set(cfg['SEQUENCES'])                     # the whole split, or a smoke's part of it
            boxes.pandaset_infos = [i for i in boxes.pandaset_infos if i['sequence'] in wanted]
            if {i['sequence'] for i in boxes.pandaset_infos} != wanted:
                raise ValueError('sequences without boxes: %s' % sorted(wanted - {i['sequence'] for i in boxes.pandaset_infos}))
            self.frames = [(i['sequence'], int(i['frame_idx'])) for i in boxes.pandaset_infos]   # the metric's order
        missing = [f for f in self.frames if f not in self.infos]
        if missing:
            raise ValueError('%d frames without boxes, e.g. %s' % (len(missing), missing[:3]))

    def keys(self, indices=None):
        return [frame_key(*self.frames[i]) for i in (range(len(self.frames)) if indices is None else indices)]

    def load(self, index):
        seq, frame = self.frames[index]
        self._coord = None
        if seq in self.labelled:
            out = super().load(index)
        else:
            info = self.infos[(seq, frame)]
            points = self.boxes._get_lidar_points(info, self.boxes._get_pose(info))
            out = (points[:, :3] + self.shift, points[:, 3:4], np.full(len(points), IGNORE, dtype=np.int64),
                   frame_key(seq, frame))
        if self._coord is None:
            self._coord = out[0]
        return out

    def place(self, coord, key):
        self._coord = coord                  # pitched rows count the points of the boxes before the pitch, as detection's
        return super().place(coord, key)

    def annotations(self, index):
        info = self.infos[self.frames[index]]
        boxes, names, _ = self.boxes._get_annotations(info, self.boxes._get_pose(info))
        return boxes, names


class NuScenesSegBoxes(_Boxes, NuScenesSeg):
    """boxes: a nuscenes_box_dataset of the same split. Every keyframe of train and val has both labels, so training and
    evaluation read the segmentation row's frames. Points and boxes are joined by the cloud's file: the frame key of the
    point labels is the sample_data token, that of the boxes the sample token. The points include the car's own returns,
    which detection removes; the zero-point filter therefore counts them."""

    def __init__(self, cfg, training, boxes, logger=None):
        super().__init__(cfg, training, logger)
        if self.axes != 'x_forward':
            raise ValueError('boxes need AXES x_forward, the axes of the PandaSet rows and of the evaluation cone; not %r' % self.axes)
        self._take(boxes, training)
        if self.shift[:2].any():
            raise ValueError('SHIFT_COOR %s: a shift in x or y would be taken off in the stored axes' % self.shift)
        if not training and self.factor_ops is not None:
            raise ValueError('boxes are scored on the recorded cloud, not on a perturbed one')
        self.infos = {str(i['lidar_path']): i for i in boxes.infos}
        missing = [f[1] for f in self.frames if f[1] not in self.infos]
        if missing or len(self.infos) != len(boxes.infos):
            raise ValueError('%d frames without boxes, e.g. %s; %d box records of %d clouds'
                             % (len(missing), missing[:3], len(boxes.infos), len(self.infos)))
        if not training:
            boxes.infos = [self.infos[f[1]] for f in self.frames]             # the metric's frames and order: ours

    def keys(self, indices=None):
        return [self.frames[i][0] for i in (range(len(self.frames)) if indices is None else indices)]

    def load(self, index):
        out = super().load(index)
        self._coord = out[0]
        return out

    def annotations(self, index):
        info, least = self.infos[self.frames[index][1]], int(self.boxes.dataset_cfg.get('FILTER_MIN_POINTS_IN_GT', 0) or 0)
        m = np.asarray(info['num_lidar_pts']) >= least                        # the annotation's own count; velocity not read
        return turn_boxes(info['gt_boxes'][m, :7].astype(np.float32)), info['gt_names'][m]

    def to_box_frame(self, boxes):
        return turn_boxes(boxes, back=True)


class WaymoSegBoxes(_Boxes, WaymoSeg):
    """boxes: a waymo_box_dataset of the same split. The frames are the segmentation row's, about every fifth from the first
    labelled one; the detection paper's rows train on every second frame and are scored on another fifth, so AP values of the two
    are not on the same frames. The points are detection's cloud (LIDARS all). The zero-point filter counts them, as for the
    other data sets here; detection's own rows filter by Waymo's stored count, which includes second returns.
    types: waymo_box_types.BoxTypes, for W->N alone: a Vehicle box gets the type its object has in the point labels, and is an ignore
    region where that is not settled."""

    def __init__(self, cfg, training, boxes, logger=None, types=None):
        super().__init__(cfg, training, logger)
        if types is not None:
            check_pair(PAIR, 'WaymoSeg', cfg['SPLIT'], training, swap=cfg.get('FACTOR_OPS', None))
        self.types = types
        if self.lidars != 'all':
            raise ValueError('boxes need LIDARS all: they were annotated, and detection is scored, on the five LiDARs')
        if self.cone is not None and not training:
            raise ValueError('FRONT_CONE: the metric knows no cone on Waymo, and would count the boxes outside it as missed')
        self._take(boxes, training)
        infos = {(i['point_cloud']['lidar_sequence'], int(i['point_cloud']['sample_idx'])): i for i in boxes.infos}
        missing = [f for f in self.frames if f not in infos]
        if missing or len(infos) != len(boxes.infos):
            raise ValueError('%d frames without boxes, e.g. %s; %d box records of %d frames'
                             % (len(missing), missing[:3], len(boxes.infos), len(infos)))
        boxes.infos = [infos[f] for f in self.frames]                         # the metric's frames and order: ours
        if types is not None:                                                  # every frame now, not one of them hours into a run
            self.type_names = [types.of(s, f, i['annos']['name'])[i['annos']['name'] != 'unknown']
                               for (s, f), i in zip(self.frames, boxes.infos)]
            self.types = types.path
            if logger is not None:
                logger.info('WaymoSegBoxes: %s only, Vehicle boxes by the point labels of %s: %s' % (PAIR, types.path, self.type_counts()))

    def keys(self, indices=None):
        return [waymo_key(*self.frames[i]) for i in (range(len(self.frames)) if indices is None else indices)]

    def load(self, index):
        out = super().load(index)
        self._coord = out[0]
        return out

    def annotations(self, index):
        annos = self.boxes.infos[index]['annos']
        known = annos['name'] != 'unknown'
        return annos['gt_boxes_lidar'][known].astype(np.float32), annos['name'][known]

    def type_counts(self):
        names, n = np.unique(np.concatenate([np.array(['ignore' if x is None else x for x in t], dtype=object) for t in self.type_names]).astype(str),
                             return_counts=True)
        return {str(k): int(v) for k, v in zip(names, n) if k}

    def box_labels(self, index, names):
        if self.types is None:
            return super().box_labels(index, names)
        ds, out = self.boxes, np.zeros(len(names), dtype=np.float32)
        typed = self.type_names[index]
        other = np.flatnonzero(typed == '')                                    # Pedestrian, Cyclist: the class map's
        out[other] = super().box_labels(index, [names[k] for k in other])
        for k in np.flatnonzero(typed != ''):
            out[k] = common_utils.IGNORE_CLASS_LABEL if typed[k] is None else ds.class_names.index(typed[k]) + 1
        return out


def collate_boxes(samples):
    out = collate(samples)
    if 'bev_cell0' in samples[0]:            # the in-run segmentation evaluation reads plain PandasetSeg samples
        out['bev_cell0'] = torch.as_tensor(np.stack([s['bev_cell0'] for s in samples]))
        out['bev_shift'] = torch.as_tensor(np.stack([s['bev_shift'] for s in samples]))
    if 'gt_boxes' in samples[0]:             # zero rows pad: label 0 is background to CenterHead
        gt = np.zeros((len(samples), max(1, max(len(s['gt_boxes']) for s in samples)), 8), dtype=np.float32)
        for k, s in enumerate(samples):
            gt[k, :len(s['gt_boxes'])] = s['gt_boxes']
        out['gt_boxes'] = torch.as_tensor(gt)
    return out
