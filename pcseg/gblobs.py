"""GBlobs (Malic et al., CVPR 2025, arXiv 2503.08639) as SpUNet's input (experiments_md episodes/20270101_09 §5): each voxel is described by
the Gaussian blob of its points, their mean from the voxel's CENTRE and their covariance, and not by absolute coordinates. Detection's port is
pcdet/models/backbones_3d/vfe/gblobs_vfe.py (RELATIVE_DISTANCE True); tests/test_pcseg_gblobs.py holds the two to the same values.

The intensity stays the column it is in the base row, so the coordinates are the only thing that changes. Position still reaches the network
through the voxel indices. At 5 cm most voxels hold one point, and its covariance is zero.
"""
import numpy as np

WIDTH = 12


def blobs(coord, inverse, n_voxels, grid_size):
    """[n_voxels, 12] float32: mean - voxel centre (3, metres), covariance (9, metres squared, unbiased, zero for a single point).
    inverse: the voxel of each point, grid_sample's. Call it on the coordinates that were voxelised, after the augmentation."""
    c = np.asarray(coord, dtype=np.float64)
    if len(c) != len(inverse) or len(c) == 0:
        raise ValueError('%d points, %d voxel numbers' % (len(c), len(inverse)))
    n = np.bincount(inverse, minlength=n_voxels).astype(np.float64)
    if len(n) != n_voxels or n.min() == 0:
        raise ValueError('a voxel without a point, or a voxel number beyond %d' % n_voxels)
    local = c - (np.floor(c / grid_size) + 0.5) * grid_size         # each point from the centre of its own voxel: small numbers, no cancellation
    mean = np.stack([np.bincount(inverse, local[:, k], n_voxels) for k in range(3)], 1) / n[:, None]
    d = local - mean[inverse]
    cov = np.empty((n_voxels, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = np.bincount(inverse, d[:, i] * d[:, j], n_voxels) / np.maximum(n - 1, 1)
    return np.concatenate([mean, cov.reshape(n_voxels, 9)], 1).astype(np.float32)
