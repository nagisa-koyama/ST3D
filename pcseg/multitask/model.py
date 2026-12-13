"""CenterPoint with a second task on its 3D backbone: point segmentation, or shape-only occupancy.

Shared trunk: VoxelResBackBone8x conv_input .. conv4. Detection keeps conv_out, the BEV backbone and CenterHead exactly
as ST3D builds them. Segmentation adds a decoder from conv4 back to the input voxels: SpUNet's (inverse convolution,
skip by concatenation, two residual blocks per stage, widths 128 / 96 / 96), then a linear classifier. Occupancy
(MODEL.OCC_HEAD, occ_head.py) reads conv4 alone and exists in training only: evaluation never runs it.

Without MODEL.SEG_HEAD and MODEL.OCC_HEAD this is ST3D's CenterPoint: same modules, same initial weights, same random
state afterwards.

MODEL.SEG_ONLY: True (with SEG_HEAD) is the segmentation-only twin of a joint row (experiments_md 20261213_01): the
detector is built as in the joint row, so the trunk and the decoder start from the same weights and the random state
afterwards is the same, but its own modules are frozen: the BEV backbone and CenterHead never run, and conv_out runs
inside the 3D backbone's forward with its output unused (its BatchNorm statistics move, nothing reads them). Only the
segmentation loss trains the trunk. Evaluation returns no box.
"""
from collections import OrderedDict
from functools import partial

import torch
import torch.nn as nn
import spconv.pytorch as spconv

from pcdet.models.detectors.centerpoint import CenterPoint

from ..engine import train_loss
from ..spunet import BasicBlock
from .occ_head import OccHead, occ_loss
from .occ_shape import FREE, FREE_NEAR, OCCUPIED

ENCODER_CHANNELS = (16, 32, 64, 128)        # VoxelResBackBone8x conv1 .. conv4
TRUNK = ('conv_input', 'conv1', 'conv2', 'conv3', 'conv4')


class SegDecoder(nn.Module):
    def __init__(self, num_classes, channels=(128, 96, 96), blocks=2):
        super().__init__()
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        c_in = ENCODER_CHANNELS[-1]
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for c, skip, level in zip(channels, ENCODER_CHANNELS[-2::-1], (4, 3, 2)):
            # 'spconv<level>' is the key under which the backbone's strided convolution stored its index map.
            self.up.append(spconv.SparseSequential(
                spconv.SparseInverseConv3d(c_in, c, 3, indice_key='spconv%d' % level, bias=False), norm_fn(c),
                nn.ReLU()))
            self.dec.append(spconv.SparseSequential(OrderedDict([
                ('block%d' % i, BasicBlock(c + skip if i == 0 else c, c, norm_fn=norm_fn,
                                           indice_key='res%d' % (level - 1)))
                for i in range(blocks)])))
            c_in = c
        self.classifier = nn.Linear(c_in, num_classes)

    def forward(self, batch_dict):
        f = batch_dict['multi_scale_3d_features']
        x = f['x_conv4']
        for up, dec, name in zip(self.up, self.dec, ('x_conv3', 'x_conv2', 'x_conv1')):
            x = up(x)
            x = dec(x.replace_feature(torch.cat([x.features, f[name].features], dim=1)))
        return self.classifier(x.features)           # one row per input voxel, in voxel_coords order


class MultiTaskCenterPoint(CenterPoint):
    seg_only = False                             # MODEL.SEG_ONLY, set in __init__

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        seg = model_cfg.get('SEG_HEAD', None)
        self.seg_head = None
        if seg is not None:
            if dataset.class_map is None:
                raise ValueError('MODEL.SEG_HEAD needs DATA_CONFIG.SEG')
            if model_cfg.BACKBONE_3D.NAME != 'VoxelResBackBone8x':
                raise ValueError('SegDecoder reads VoxelResBackBone8x, not %s' % model_cfg.BACKBONE_3D.NAME)
            # A forked RNG: the detector's weights, the frame order and the augmentation draws of a joint row are then
            # those of the detection-only row with the same seed.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed())
                self.seg_head = SegDecoder(dataset.class_map.num_classes, tuple(seg.get('CHANNELS', (128, 96, 96))),
                                           int(seg.get('BLOCKS', 2)))
        occ = model_cfg.get('OCC_HEAD', None)
        self.occ_head = None
        if occ is not None:
            if seg is not None:
                raise ValueError('one auxiliary task per row: MODEL.SEG_HEAD or MODEL.OCC_HEAD')
            if model_cfg.BACKBONE_3D.NAME != 'VoxelResBackBone8x':
                raise ValueError('OccHead reads VoxelResBackBone8x, not %s' % model_cfg.BACKBONE_3D.NAME)
            depth = int(dataset.grid_size[2]) + 1                      # the backbone's sparse_shape
            for pad in (1, 1, 0):                                      # conv2, conv3, conv4 in z
                depth = (depth + 2 * pad - 3) // 2 + 1
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed())
                self.occ_head = OccHead(ENCODER_CHANNELS[-1] * depth, 8, dataset.point_cloud_range, dataset.voxel_size,
                                        channels=tuple(occ.get('CHANNELS', (128, 64, 32))),
                                        blocks=int(occ.get('BLOCKS', 3)))
        self.aux_task = 'seg' if seg is not None else 'occ' if occ is not None else None
        self.seg_only = bool(model_cfg.get('SEG_ONLY', False))
        if self.seg_only:
            if seg is None:
                raise ValueError('MODEL.SEG_ONLY needs MODEL.SEG_HEAD')
            if list(self.module_list[:2]) != [self.vfe, self.backbone_3d]:
                raise ValueError('SEG_ONLY runs vfe and backbone_3d, but module_list starts with %s'
                                 % [type(m).__name__ for m in self.module_list[:2]])
            for p in self.parameter_split()[1]:
                p.requires_grad_(False)          # adam_onecycle's decoupled weight decay skips these as well

    def trunk_groups(self):
        return OrderedDict((n, list(getattr(self.backbone_3d, n).parameters())) for n in TRUNK)

    def parameter_split(self):
        """(shared trunk, detection only, second task only): a partition of the trainable parameters."""
        shared = [p for g in self.trunk_groups().values() for p in g]
        aux = [p for h in (self.seg_head, self.occ_head) if h is not None for p in h.parameters()]
        taken = {id(p) for p in shared + aux}
        det = [p for p in self.parameters() if id(p) not in taken]
        return shared, det, aux

    def forward(self, batch_dict):
        if self.seg_only:
            return self._forward_seg_only(batch_dict)
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)
        logits = None if self.seg_head is None else self.seg_head(batch_dict)
        if not self.training:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            if logits is not None:
                # With the outputs, not in batch_dict: DDP hands the module a COPY of its input dict, so a key written
                # there never reaches the evaluation loop (39530 / 39532: no point scored on two GPUs).
                pred_dicts[0]['seg_voxel_pred'] = logits.argmax(1)
            return pred_dicts, recall_dicts
        loss_det, tb_dict, disp_dict, dann_loss = self.get_training_loss()
        assert dann_loss is None, 'no domain loss in a source-only multi-task row'
        losses = {'det': loss_det}
        if logits is not None:
            # Every labelled voxel of the GLOBAL batch weighs the same: frames without point labels make the count
            # differ between ranks. A batch with none at all gives a zero loss with a graph, not nan.
            target = batch_dict['seg_voxel_label'].to(logits.device)
            losses['seg'] = train_loss(logits.float(), target, global_mean=True)
        if self.occ_head is not None:
            logit = self.occ_head(batch_dict).float()
            state = batch_dict['occ_queries'][:, 4].to(logit.device)
            losses['occ'] = occ_loss(logit, state)
            # right answers and queries per state, for the log: does the head learn what it is taught?
            right = (logit.detach() > 0) == (state == OCCUPIED)
            self.occ_counts = torch.stack([torch.stack([right[state == c].sum(), (state == c).sum()])
                                           for c in (FREE, FREE_NEAR, OCCUPIED)]).double()
        return losses, tb_dict, disp_dict

    def _forward_seg_only(self, batch_dict):
        batch_dict = self.backbone_3d(self.vfe(batch_dict))
        logits = self.seg_head(batch_dict)
        if not self.training:
            dev = logits.device
            pred_dicts = [{'pred_boxes': torch.zeros((0, 7), device=dev), 'pred_scores': torch.zeros(0, device=dev),
                           'pred_labels': torch.zeros(0, dtype=torch.long, device=dev)}
                          for _ in range(batch_dict['batch_size'])]
            pred_dicts[0]['seg_voxel_pred'] = logits.argmax(1)
            return pred_dicts, {}
        target = batch_dict['seg_voxel_label'].to(logits.device)
        return {'seg': train_loss(logits.float(), target, global_mean=True)}, {}, {}
