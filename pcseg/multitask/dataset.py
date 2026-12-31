"""PandaSet for joint training: ST3D's PandasetDataset, unchanged, with one semantic label per point.

The label rides through prepare_data as a trailing point column, as ST3D's own ring labels do: world flip, rotation and
scaling touch x, y, z only, and object scaling moves or drops whole rows. prepare_data strips the column again BEFORE
the sample leaves the dataset, so no network input can hold a label (tests/test_pcseg_mtl_data.py).

Dataset config, beside ST3D's keys:
  SEG: {CLASS_MAP: <pcseg class map>}     per-point labels; absent = detection only, the label files are never read
  FACTOR_SWAP: {INTENSITY: {TABLE: ..}}   TRAINING only: pcseg's factor-swap block, the segmentation rows' operators
                                          and files, applied as PandasetSeg.load applies them (experiments_md
                                          20261212_03): RENDER {CACHE: ..} replaces the cloud by its cached re-render
                                          first, then CONE / DENSITY keep masks and the INTENSITY map act on it, with the
                                          same frame-keyed draws, so a frame's points equal the segmentation row's. The
                                          points go before the zero-point GT filter, which therefore counts the swapped
                                          cloud: a box the swap empties leaves the frame's training targets.
                                          RING and DETECTION (nuScenes' values, 20261230_01) likewise; DETECTION PITCH_DEG
                                          moves the points and the boxes together, after SHIFT_COOR. REDRAW is refused.
  FACTOR_SWAP_EVAL: True                  also in eval mode: the SOURCE's val set in the input the row was trained on
                                          (tools/analysis/pcseg_mtl_eval.py); absent everywhere else
  TRAIN_ONLY_LABELLED / EVAL_ONLY_LABELLED: True
                                          keep the frames of the sequences with point labels only (the 45 train / 15 val
                                          sequences of the segmentation rows); absent = every frame. A RENDER op needs it
                                          in its mode: the caches hold those sequences only.
  OCC: {ROOT: .., QUERIES: [..], ONLY_LABELLED: True}
                                          TRAINING only (ignored in eval mode): the shape-only occupancy teacher of this
                                          sensor (occ_shape.py) as `occ_queries` [M, 5]: frame in the batch, x, y, z,
                                          state. QUERIES: how many free, free-near and occupied voxel centres a frame
                                          draws. ONLY_LABELLED: teach on the sequences with point labels only, the
                                          frames the segmentation row is taught on.

A sequence without semseg (16 of the 61 train sequences) keeps its boxes and gets IGNORE on every point.
"""
import json
import os

import numpy as np
import torch

from pcdet.datasets.dataset import DatasetTemplate
from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset

from .. import IGNORE
from ..class_map import build_class_map
from ..factor_ops import FactorOps
from ..losses_metrics import ConfusionMatrix
from ..pandaset_seg import frame_key, has_semseg, load_poses, read_frame
from . import occ_shape

# Keys of PandasetDataset / prepare_data that drop, add or re-index points where this reader would not follow.
UNSUPPORTED = ('RING_PATTERN', 'RING_FOV_CUT', 'EVAL_RING_THIN', 'TRAIN_FACTOR_SWAP', 'BEAM_DISTILL', 'BEAM_DROP',
               'EVAL_OSENS2', 'ROW_EXTRUSION', 'USE_PSEUDO_LABEL', 'LEVEL_COOR', 'HIST_DIST_ON_THE_FLY', 'RERENDER')
SEG_KEYS = ('seg_voxel_label', 'seg_point_label', 'seg_point_voxel')


class _LabelCarryingEncoder:
    """ST3D's PointFeatureEncoder plus the trailing label column. num_point_features stays the encoder's own: it is
    what the detector is built from, and the label is not one of the network's features."""

    def __init__(self, encoder):
        self.encoder = encoder

    @property
    def num_point_features(self):
        return self.encoder.num_point_features

    @property
    def used_feature_list(self):
        return self.encoder.used_feature_list

    @property
    def src_feature_list(self):
        return self.encoder.src_feature_list

    def forward(self, data_dict):
        label = data_dict['points'][:, -1:]
        data_dict['points'] = data_dict['points'][:, :-1]
        data_dict = self.encoder.forward(data_dict)
        data_dict['points'] = np.concatenate([data_dict['points'], label], axis=1)
        return data_dict


def points_to_voxels(xyz, voxel_coords, pc_range, voxel_size, grid_size):
    """Index of each point's voxel in voxel_coords [V, 3] (z, y, x), -1 where the voxel is absent. The arithmetic is
    spconv's Point2VoxelCPU: float32, FLOORED after the lower bound is subtracted. An integer cast would put a point up
    to one voxel below the range into voxel 0, which spconv drops."""
    lo = np.asarray(pc_range[:3], dtype=np.float32)
    vs = np.asarray(voxel_size, dtype=np.float32)
    g = np.asarray(grid_size, dtype=np.int64)                                       # x, y, z
    c = np.floor((xyz.astype(np.float32) - lo) / vs).astype(np.int64)
    flat = (c[:, 2] * g[1] + c[:, 1]) * g[0] + c[:, 0]
    v = voxel_coords.astype(np.int64)
    vflat = (v[:, 0] * g[1] + v[:, 1]) * g[0] + v[:, 2]
    order = np.argsort(vflat)
    pos = np.minimum(np.searchsorted(vflat[order], flat), len(order) - 1)
    idx = order[pos]
    inside = ((c >= 0) & (c < g)).all(1)
    return np.where(inside & (vflat[idx] == flat), idx, -1)


class ShapeTeacher:
    """Draws a frame's teacher voxels and sends their centres through the frame's own augmentation.

    The augmentor runs twice from the same random state, first on the cloud and then on the voxel centres, so a centre
    moves as a LiDAR point there would: with its box when the box is resized, dropped when a grown box swallows it,
    then with the world's flip, turn and scale. The cloud's pass is ST3D's own, untouched, and the random state
    afterwards is the one it leaves."""

    def __init__(self, cfg, shift, device, pc_range, sequences):
        self.root = str(cfg['ROOT'])
        self.n = [int(x) for x in cfg['QUERIES']]
        with open(os.path.join(self.root, 'manifest.json')) as f:
            m = json.load(f)
        if m['device'] != device:
            raise ValueError('%s teaches device %d, the dataset reads device %d' % (self.root, m['device'], device))
        if m['codes'] != {'unknown': occ_shape.UNKNOWN, 'free': occ_shape.FREE, 'free_near': occ_shape.FREE_NEAR,
                          'occupied': occ_shape.OCCUPIED}:
            raise ValueError('%s: other state codes' % self.root)
        self.cell = float(m['grid']['voxel'])
        self.lo = np.asarray(m['grid']['lo'], dtype=np.float64) + shift
        self.range = np.asarray(pc_range, dtype=np.float64)
        if np.abs(self.lo - self.range[:3]).max() > 1e-4:              # its voxels are then the head's cells
            raise ValueError('%s starts at %s, the network at %s' % (self.root, self.lo, self.range[:3]))
        self.sequences = set(sequences)
        missing = [s for s in sequences if not os.path.exists(os.path.join(self.root, s, 'stats.json'))]
        if missing:
            raise ValueError('%s lacks %s' % (self.root, missing))

    def draw(self, seq, frame, rng):
        """[M, 4]: voxel centre after SHIFT_COOR, state."""
        state = occ_shape.read_state(self.root, seq, frame)
        flat, out = state.reshape(-1), []
        for code, n in zip((occ_shape.FREE, occ_shape.FREE_NEAR, occ_shape.OCCUPIED), self.n):
            idx = np.flatnonzero(flat == code)
            if len(idx) > n:
                idx = idx[rng.choice(len(idx), size=n, replace=False, shuffle=False)]
            c = self.lo + (np.stack(np.unravel_index(idx, state.shape), axis=1) + 0.5) * self.cell
            out.append(np.concatenate([c, np.full((len(idx), 1), code)], axis=1))
        return np.concatenate(out).astype(np.float32)

    def augment(self, augmentor, data_dict):
        seq = '%03d' % int(data_dict['sequence'])
        if seq not in self.sequences:
            out = augmentor.forward(data_dict=data_dict)
            out['occ_queries'] = np.zeros((0, 4), dtype=np.float32)
            return out
        before = np.random.get_state()
        rng = np.random.default_rng(np.random.randint(2 ** 31, size=4))    # looked at, then put back
        np.random.set_state(before)
        twin = {k: np.array(data_dict[k], copy=True) for k in ('gt_boxes', 'gt_names', 'gt_boxes_mask')}
        twin['points'] = self.draw(seq, data_dict['frame_id'], rng)
        out = augmentor.forward(data_dict=data_dict)
        after = np.random.get_state()
        np.random.set_state(before)
        twin = augmentor.forward(data_dict=twin)
        end = np.random.get_state()
        if not np.array_equal(twin['gt_boxes'], out['gt_boxes']) or end[2] != after[2] or (end[1] != after[1]).any():
            raise RuntimeError('%s/%s: the teacher was augmented differently from its cloud' % (seq, data_dict['frame_id']))
        q = twin['points']
        out['occ_queries'] = q[((q[:, :3] >= self.range[:3]) & (q[:, :3] < self.range[3:])).all(1)]
        return out


class _TeachingAugmentor:
    """ST3D's DataAugmentor with the teacher beside it."""

    def __init__(self, augmentor, teacher):
        self.augmentor, self.teacher = augmentor, teacher

    def forward(self, data_dict):
        return self.teacher.augment(self.augmentor, data_dict)


class PandasetMultiTask(PandasetDataset):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, model_ontology=None):
        present = [k for k in UNSUPPORTED if dataset_cfg.get(k, None)]
        if present or (dataset_cfg.get('MAX_SWEEPS', 1) or 1) > 1:
            raise ValueError('PandasetMultiTask: one unmodified frame per sample; unsupported: %s'
                             % (present or 'MAX_SWEEPS > 1'))
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path,
                         logger=logger, model_ontology=model_ontology)
        self.device = int(dataset_cfg.get('LIDAR_DEVICE', 0))
        self.shift = np.asarray(dataset_cfg.get('SHIFT_COOR', None) or [0.0, 0.0, 0.0], dtype=np.float32)
        seg_root = os.path.join(str(self.root_path), 'dataset')
        only = dataset_cfg.get('TRAIN_ONLY_LABELLED' if training else 'EVAL_ONLY_LABELLED', False)
        if only:
            n = len(self.pandaset_infos)
            self.pandaset_infos = [i for i in self.pandaset_infos if has_semseg(seg_root, i['sequence'])]
            from pcdet.datasets.motion_compensation import build_sequence_index
            self._frame_index = build_sequence_index(self.pandaset_infos, lambda i: i['sequence'],
                                                     lambda i: i['frame_idx'])
            logger.info('PandasetMultiTask (%s, device %d): the frames of sequences with point labels only, %d of %d'
                        % (self.mode, self.device, len(self.pandaset_infos), n))
        swap = dataset_cfg.get('FACTOR_SWAP', None) if training or dataset_cfg.get('FACTOR_SWAP_EVAL', False) else None
        swap = None if swap is None else dict(swap)
        if swap is not None:
            unknown = sorted(set(swap) - {'CONE', 'DENSITY', 'INTENSITY', 'RENDER', 'RING', 'DETECTION'})
            if unknown or not any(swap.get(k) is not None for k in swap):
                raise ValueError('PandasetMultiTask: FACTOR_SWAP takes CONE, DENSITY, INTENSITY, RENDER, RING, DETECTION; got %s'
                                 % sorted(swap))
        render = None if swap is None else swap.pop('RENDER', None)
        self.render = None
        if render is not None:
            from ..render_cache import RenderCache
            if not only:
                raise ValueError('FACTOR_SWAP.RENDER needs %s: the caches hold the labelled sequences only'
                                 % ('TRAIN_ONLY_LABELLED' if training else 'EVAL_ONLY_LABELLED'))
            self.render = RenderCache(render, self.device)
        swap = None if swap is None or not any(v is not None for v in swap.values()) else swap
        self.factor_ops = None if swap is None else FactorOps(swap, self.device, self.shift)
        if self.factor_ops is not None and self.factor_ops.moves and not training:
            raise ValueError('FACTOR_SWAP_EVAL: a swap that moves the points would be scored against boxes that did not move')
        if swap is not None and (swap.get('INTENSITY') is not None or 'INTENSITY_MAP' in (swap.get('DETECTION') or {})) and \
                'intensity' not in self.point_feature_encoder.used_feature_list:
            raise ValueError('the swap maps the intensity but the network does not read intensity: the row would be '
                             'the x, y, z row under another name')
        self._seg_poses = {}
        seg = dataset_cfg.get('SEG', None)
        self.class_map = None if seg is None else build_class_map(seg['CLASS_MAP'])
        self.seg_matrix = None
        if self.class_map is not None:
            self.point_feature_encoder = _LabelCarryingEncoder(self.point_feature_encoder)
            self.data_processor.num_point_features += 1            # the voxel generator carries the label column
            self.reset_seg_matrix()
            seqs = sorted({i['sequence'] for i in self.pandaset_infos})
            self.labelled = {s for s in seqs if has_semseg(os.path.join(str(self.root_path), 'dataset'), s)}
            n = sum(i['sequence'] in self.labelled for i in self.pandaset_infos)
            logger.info('PandasetMultiTask (%s, device %d): %d of %d sequences and %d of %d frames carry point labels; '
                        'the others train detection only' % (self.mode, self.device, len(self.labelled), len(seqs), n,
                                                             len(self.pandaset_infos)))
        if self.render is not None:
            logger.info('PandasetMultiTask (%s, device %d): %s' % (self.mode, self.device, self.render.describe()))
        if self.factor_ops is not None:
            logger.info('PandasetMultiTask (%s, device %d): %s' % (self.mode, self.device, self.factor_ops.describe()))
        occ = dataset_cfg.get('OCC', None) if training else None
        self.teacher = None
        if occ is not None:
            seqs = sorted({i['sequence'] for i in self.pandaset_infos})
            if occ['ONLY_LABELLED']:
                seqs = [s for s in seqs if has_semseg(os.path.join(str(self.root_path), 'dataset'), s)]
            self.teacher = ShapeTeacher(occ, self.shift, self.device, self.point_cloud_range, seqs)
            self.data_augmentor = _TeachingAugmentor(self.data_augmentor, self.teacher)
            logger.info('PandasetMultiTask (%s, device %d): shape-only occupancy from %s on %d sequences, up to %s free / '
                        'free-near / occupied voxels a frame' % (self.mode, self.device, self.teacher.root, len(seqs),
                                                                 self.teacher.n))

    # --- reading ----------------------------------------------------------------------------------------------------

    def _get_lidar_points(self, info, pose):
        """x, y, z, intensity[, label]. The points of a labelled frame come from pcseg's read_frame, which equals
        ST3D's reader point for point (tests/test_pcseg_pandaset_reader.py), because the label needs the stored
        device column ST3D drops."""
        seq, frame = info['sequence'], int(info['frame_idx'])
        label = None
        root = os.path.join(str(self.root_path), 'dataset')
        if self.render is not None:
            # The segmentation rows' re-render (pcseg/render_cache.py): cached coordinates in this frame's ego frame,
            # the intensity and raw label of the source point each came from, read by its (frame, index).
            if seq not in self._seg_poses:
                self._seg_poses[seq] = load_poses(root, seq)

            def read(g):
                pts, lab, _ = read_frame(root, seq, g, self.device, self._seg_poses[seq][g])
                return pts, lab
            points, raw = self.render.load(read, seq, frame)
            if self.class_map is not None:
                label = self.class_map(raw)
        elif self.class_map is not None and seq in self.labelled:
            points, raw, _ = read_frame(root, seq, frame, self.device, pose)
            label = self.class_map(raw)
        else:
            points = super()._get_lidar_points(info, pose)
            if self.class_map is not None:
                label = np.full(len(points), IGNORE, dtype=np.int64)
        if self.factor_ops is not None:
            # A keep index and the transformed intensity of the kept points, as in PandasetSeg.load; the label follows
            # by the same index. The ops never see a label or a box.
            idx, inten = self.factor_ops(points[:, :3] + self.shift, points[:, 3], frame_key(seq, frame))
            points = points[idx].copy()
            points[:, 3] = inten
            if label is not None:
                label = label[idx]
        if label is None:
            return points
        return np.concatenate([points, label[:, None].astype(np.float32)], axis=1)

    def prepare_data(self, data_dict):
        if self.factor_ops is not None and self.factor_ops.moves:
            # Where detection's rows apply TRAIN_FACTOR_SWAP: points and boxes both shifted, before anything counts points.
            key = frame_key('%03d' % int(data_dict['sequence']), int(data_dict['frame_id']))
            data_dict['points'][:, :3] = self.factor_ops.move(data_dict['points'][:, :3], key)
            data_dict['gt_boxes'] = self.factor_ops.move_boxes(data_dict['gt_boxes'], key)
        out = super().prepare_data(data_dict)
        if self.class_map is None:
            return out
        points, voxels = out['points'], out['voxels']
        # A voxel's label is its first stored point's. Training shuffles the points first, so that is a random
        # representative, the segmentation rows' convention (Pointcept's GridSample).
        out['seg_voxel_label'] = self._as_label(voxels[:, 0, -1])
        out['voxels'] = np.ascontiguousarray(voxels[..., :-1])
        out['points'] = np.ascontiguousarray(points[:, :-1])
        if not self.training:
            out['seg_point_label'] = self._as_label(points[:, -1])
            out['seg_point_voxel'] = points_to_voxels(points[:, :3], out['voxel_coords'], self.point_cloud_range,
                                                      self.voxel_size, self.grid_size)
        return out

    def _as_label(self, column):
        lab = np.rint(column).astype(np.int64)
        n = self.class_map.num_classes
        if len(lab) and (np.abs(column - lab).max() > 0 or lab.min() < IGNORE or lab.max() >= n):
            raise ValueError('the label column was altered on its way through the loader: %s' % np.unique(column)[:10])
        return lab

    @staticmethod
    def collate_batch(batch_list, _unused=False):
        seg = {k: [s.pop(k) for s in batch_list] for k in SEG_KEYS if k in batch_list[0]}
        n_vox = [len(s['voxels']) for s in batch_list]
        occ = [s.pop('occ_queries') for s in batch_list] if 'occ_queries' in batch_list[0] else None
        out = DatasetTemplate.collate_batch(batch_list)
        if occ is not None:
            out['occ_queries'] = torch.as_tensor(np.concatenate(
                [np.concatenate([np.full((len(q), 1), b, dtype=np.float32), q], axis=1) for b, q in enumerate(occ)]))
        if 'seg_point_voxel' in seg:
            start = np.concatenate([[0], np.cumsum(n_vox)[:-1]])
            seg['seg_point_voxel'] = [np.where(v >= 0, v + o, -1) for v, o in zip(seg['seg_point_voxel'], start)]
        # torch tensors, not numpy: load_data_to_gpu turns every numpy array into float32.
        out.update({k: torch.as_tensor(np.concatenate(v), dtype=torch.long) for k, v in seg.items()})
        return out

    # --- scoring ----------------------------------------------------------------------------------------------------

    def reset_seg_matrix(self):
        n = self.class_map.num_classes
        self.seg_matrix = {'point': ConfusionMatrix(n), 'cone': ConfusionMatrix(n)}
        self.seg_points_without_voxel = 0

    def generate_prediction_dicts(self, batch_dict, pred_dicts, class_names, output_path=None):
        """ST3D's evaluation loop calls this with the batch and the network's outputs, so the segmentation is scored
        here, in the same pass."""
        if self.class_map is not None:
            self.score_segmentation(batch_dict, pred_dicts)
        return super().generate_prediction_dicts(batch_dict, pred_dicts, class_names, output_path)

    def score_segmentation(self, batch_dict, pred_dicts):
        """Every point inside the detection range takes its voxel's prediction. Takes the prediction out of
        pred_dicts."""
        if not pred_dicts or 'seg_voxel_pred' not in pred_dicts[0]:
            raise RuntimeError('the network returned no segmentation to score')
        pred = pred_dicts[0].pop('seg_voxel_pred')
        from ..engine import cone_mask
        pv = batch_dict['seg_point_voxel'].cpu().numpy()
        gt = batch_dict['seg_point_label'].cpu().numpy()
        ok = pv >= 0
        self.seg_points_without_voxel += int((~ok).sum())
        p = pred.cpu().numpy()[pv[ok]]
        self.seg_matrix['point'].update(p, gt[ok])
        xy = batch_dict['points'][:, 1:3].cpu().numpy()[ok] - self.shift[:2]
        c = cone_mask(xy, 60.0, 0.0)                       # PandarGT's cone, as EVAL_FOV_DEGREE
        self.seg_matrix['cone'].update(p[c], gt[ok][c])


def register():
    """Make build_dataloader find the class by name, without editing pcdet/datasets/__init__.py."""
    import pcdet.datasets as d
    d.__all__['PandasetMultiTask'] = PandasetMultiTask
