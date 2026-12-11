"""PandaSet for joint training: ST3D's PandasetDataset, unchanged, with one semantic label per point.

The label rides through prepare_data as a trailing point column, as ST3D's own ring labels do: world flip, rotation and
scaling touch x, y, z only, and object scaling moves or drops whole rows. prepare_data strips the column again BEFORE
the sample leaves the dataset, so no network input can hold a label (tests/test_pcseg_mtl_data.py).

Dataset config, beside ST3D's keys:
  SEG: {CLASS_MAP: <pcseg class map>}     per-point labels; absent = detection only, the label files are never read
  FACTOR_SWAP: {INTENSITY: {TABLE: ..}}   TRAINING only: pcseg's label-free intensity map (pcseg/factor_ops.py), same
                                          frame-keyed draw, so the intensities equal the segmentation rows'
  FACTOR_SWAP_EVAL: True                  also in eval mode: the SOURCE's val set in the input the row was trained on
                                          (tools/analysis/pcseg_mtl_eval.py); absent everywhere else

A sequence without semseg (16 of the 61 train sequences) keeps its boxes and gets IGNORE on every point.
"""
import os

import numpy as np
import torch

from pcdet.datasets.dataset import DatasetTemplate
from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset

from .. import IGNORE
from ..class_map import build_class_map
from ..factor_ops import FactorOps
from ..losses_metrics import ConfusionMatrix
from ..pandaset_seg import frame_key, has_semseg, read_frame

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
        swap = dataset_cfg.get('FACTOR_SWAP', None) if training or dataset_cfg.get('FACTOR_SWAP_EVAL', False) else None
        if swap is not None and set(swap) != {'INTENSITY'}:
            raise ValueError('PandasetMultiTask: FACTOR_SWAP takes INTENSITY only, got %s' % sorted(swap))
        self.factor_ops = None if swap is None else FactorOps(dict(swap), self.device, self.shift)
        if self.factor_ops is not None and 'intensity' not in self.point_feature_encoder.used_feature_list:
            raise ValueError('FACTOR_SWAP.INTENSITY is set but the network does not read intensity: the row would be '
                             'the x, y, z row under another name')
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
        if self.factor_ops is not None:
            logger.info('PandasetMultiTask (%s, device %d): %s' % (self.mode, self.device, self.factor_ops.describe()))

    # --- reading ----------------------------------------------------------------------------------------------------

    def _get_lidar_points(self, info, pose):
        """x, y, z, intensity[, label]. The points of a labelled frame come from pcseg's read_frame, which equals
        ST3D's reader point for point (tests/test_pcseg_pandaset_reader.py), because the label needs the stored
        device column ST3D drops."""
        seq, frame = info['sequence'], int(info['frame_idx'])
        label = None
        if self.class_map is not None and seq in self.labelled:
            root = os.path.join(str(self.root_path), 'dataset')
            points, raw, _ = read_frame(root, seq, frame, self.device, pose)
            label = self.class_map(raw)
        else:
            points = super()._get_lidar_points(info, pose)
            if self.class_map is not None:
                label = np.full(len(points), IGNORE, dtype=np.int64)
        if self.factor_ops is not None:
            idx, inten = self.factor_ops(points[:, :3] + self.shift, points[:, 3], frame_key(seq, frame))
            if len(idx) != len(points):
                raise RuntimeError('an INTENSITY op must keep every point')
            points = points.copy()
            points[:, 3] = inten
        if label is None:
            return points
        return np.concatenate([points, label[:, None].astype(np.float32)], axis=1)

    def prepare_data(self, data_dict):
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
        out = DatasetTemplate.collate_batch(batch_list)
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
        """ST3D's evaluation loop calls this with the batch the network has just run on, so the segmentation is
        scored here, in the same pass: every point inside the detection range takes its voxel's prediction."""
        pred = batch_dict.get('seg_voxel_pred', None)
        if pred is not None and self.class_map is not None:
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
        return super().generate_prediction_dicts(batch_dict, pred_dicts, class_names, output_path)


def register():
    """Make build_dataloader find the class by name, without editing pcdet/datasets/__init__.py."""
    import pcdet.datasets as d
    d.__all__['PandasetMultiTask'] = PandasetMultiTask
