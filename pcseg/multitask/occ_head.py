"""Occupancy head on the shared 3D trunk: an occupied / free logit per 0.2 m voxel of the whole volume (20261211_03).

It reads conv4, the trunk's last stage, as the detection head's own layers and the segmentation decoder do, and nothing
after it. conv4 holds features only where points fell, so a 2D network over its height-stacked form fills the cells
between them; the last layer's channels are the heights. The target comes as points with a state (dataset.py), because
the augmentation turns and scales the teacher's grid: the logit volume is read at each point by trilinear
interpolation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..engine import all_reduce_sum, rank_world
from .occ_shape import OCCUPIED


class OccHead(nn.Module):
    def __init__(self, in_channels, in_stride, point_cloud_range, voxel_size, cell=0.2, channels=(128, 64, 32), blocks=3):
        super().__init__()
        r = torch.as_tensor(point_cloud_range, dtype=torch.float32)
        self.register_buffer('lo', r[:3], persistent=False)
        self.register_buffer('hi', r[3:], persistent=False)
        nz = float((r[5] - r[2]) / cell)
        up = float(voxel_size[0]) * in_stride / cell
        if abs(nz - round(nz)) > 1e-4 or abs(up - 4) > 1e-4:
            raise ValueError('OccHead: the range is no multiple of %s m, or the trunk cell is not 4 cells' % cell)
        c0, c1, c2 = channels

        def conv(a, b):
            return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b, eps=1e-3, momentum=0.01), nn.ReLU()]

        def double(a, b):
            return [nn.ConvTranspose2d(a, b, 2, stride=2, bias=False), nn.BatchNorm2d(b, eps=1e-3, momentum=0.01),
                    nn.ReLU()]
        layers = conv(in_channels, c0)
        for _ in range(blocks):
            layers += conv(c0, c0)
        self.net = nn.Sequential(*layers, *double(c0, c1), *conv(c1, c1), *double(c1, c2),
                                 nn.Conv2d(c2, round(nz), 3, padding=1))

    def volume(self, x_conv4):
        """[B, Z, Y, X] logits."""
        d = x_conv4.dense()
        return self.net(d.flatten(1, 2))

    def read(self, volume, queries):
        """Logit at each query (batch index, x, y, z, ...), trilinear between voxel centres."""
        out = volume.sum() * 0.0 + volume.new_zeros(len(queries))             # a graph even without a query (DDP)
        g = 2 * (queries[:, 1:4] - self.lo) / (self.hi - self.lo) - 1          # x, y, z: grid_sample's order
        for b in range(len(volume)):
            m = queries[:, 0] == b
            if not bool(m.any()):
                continue
            out[m] = F.grid_sample(volume[b][None, None], g[m][None, None, None], mode='bilinear',
                                   padding_mode='border', align_corners=False).reshape(-1)
        return out

    def forward(self, batch_dict):
        q = batch_dict['occ_queries'].to(self.lo.device)
        return self.read(self.volume(batch_dict['multi_scale_3d_features']['x_conv4']), q)


def occ_loss(logits, state):
    """Binary cross-entropy, every query of the GLOBAL batch weighing the same (losses: model.py's segmentation rule).
    A batch without a query (frames of sequences outside the teacher) gives a zero loss with a graph."""
    _, world = rank_world()
    n = all_reduce_sum(torch.as_tensor(float(len(logits)), dtype=torch.float64, device=logits.device))
    if float(n) == 0 or len(logits) == 0:
        return logits.sum() * 0.0
    target = (state == OCCUPIED).to(logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, target, reduction='sum') * (world / n.to(logits.dtype))
