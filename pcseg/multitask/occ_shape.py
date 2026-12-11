"""Shape-only occupancy teacher of one PandaSet sensor: occupied / free / unknown, no class (experiments_md 20261211_03).

Built from the SOURCE sensor's clouds, the poses and the SOURCE boxes. The point-label files are never opened, so a row
trained on it compares shape against the point labels of the segmentation row. pcocc's v1 ground truths cannot be used:
they read PandarGT's clouds, boxes and point labels, and are evaluation data.

Geometry is pcocc's, called read-only (mover tracks, placement, exact ray traversal, 2.5-70 m range cut, every frame of
the sequence accumulated). What differs from pcocc's G64, all of it because no point label is read:
- grid: the network's own volume, all around, so that a target exists wherever the two other tasks have one;
- Reflection, Smoke, Exhaust and Spray points are not recognised and count as ordinary points;
- a movable object no box holds (an unannotated pedestrian) is not recognised and leaves a trace;
- the 0.2 m shell around a mover's box takes any point higher than SHELL_FLOOR above the box's bottom (pcocc takes any
  point of a movable CLASS), so the road beside and under the box stays road.
"""
import os

import numpy as np
import pandas as pd

from pcocc.build import MOVER_SHELL, RANGE_CUT
from pcocc.grid import Grid
from pcocc.movers import RAW_MOVABLE, Cuboids, assign_movers, place, placement_rows, time_cuboids
from pcocc.poses import Poses
from pcocc.raycast import traverse
from pcocc.scans import PANDAR64, PANDARGT

from ..pandaset_seg import N_FRAMES

UNKNOWN, FREE, FREE_NEAR, OCCUPIED = 0, 1, 2, 3        # FREE_NEAR: free, with an occupied voxel among its 26 neighbours
SHELL_FLOOR = 0.3                                      # m above the box's bottom; fixed before the first build
# The detector's volume [-75.2, 75.2) x [-75.2, 75.2) x [-2, 4) m, after SHIFT_COOR z +0.30, in the ego frame before it.
SHIFT_Z = 0.30
GRID = Grid(lo=(-75.2, -75.2, -2.0 - SHIFT_Z), voxel=0.2, shape=(752, 752, 30))


class SourceScans:
    """The window's points of ONE device in the form pcocc.movers reads. `raw` is a constant movable class: pcocc's
    shell then takes every point, and `movers_of` below hands back those too close to the road."""

    def __init__(self, root, seq, device, stale=None, frames=None):
        frames = range(N_FRAMES) if frames is None else frames
        xyz, t, fr = [], [], []
        for f in frames:
            lidar = pd.read_pickle(os.path.join(root, seq, 'lidar', '%02d.pkl.gz' % f))
            lidar = lidar[lidar['d'].to_numpy() == device]
            xyz.append(lidar[['x', 'y', 'z']].to_numpy(dtype=np.float64))
            t.append(lidar['t'].to_numpy(dtype=np.float64))
            fr.append(np.full(len(lidar), f, dtype=np.int16))
        self.seq, self.device = seq, device
        self.xyz, self.t, self.frame = np.concatenate(xyz), np.concatenate(t), np.concatenate(fr)
        self.dev = np.full(len(self.t), device, dtype=np.int8)
        self.raw = np.full(len(self.t), RAW_MOVABLE[0], dtype=np.int16)
        self.stale_frames = {PANDAR64: set(), PANDARGT: set()}
        self.stale_frames[device] = set((stale or {}).get(seq, {}).get(device, ()))
        self.stale = np.isin(self.frame, sorted(self.stale_frames[device]))

    def __len__(self):
        return len(self.t)


def movers_of(cub, scans, usable, shell=MOVER_SHELL, floor=SHELL_FLOOR):
    """pcocc's assignment with a class-free shell: a point outside the annotated box keeps its mover only if it is
    higher than `floor` above the box's bottom."""
    mover, box, stats = assign_movers(cub, scans, usable=usable, shell=shell)
    rows = np.flatnonzero(~cub.stationary)
    dims = np.full((len(cub.uuid_names), 3), np.nan)
    dims[cub.uid[rows]] = cub.dims[rows]                                # a uuid's box keeps its size (checked below)
    if not np.array_equal(dims[cub.uid[rows]], cub.dims[rows]):
        dims = None
    m = np.flatnonzero(mover >= 0)
    if dims is None:                                                    # per frame, where a size does change
        at = np.array([cub.row_at[(int(f), int(u))] for f, u in zip(scans.frame[m], mover[m])], dtype=np.int64)
        d = cub.dims[at]
    else:
        d = dims[mover[m]]
    q = box[m]
    outside = (np.abs(q) > d / 2).any(1)
    low = q[:, 2] + d[:, 2] / 2 < floor
    drop = m[outside & low]
    mover[drop] = -1
    box[drop] = np.nan
    return mover, box, dict(stats, mover_points=int((mover >= 0).sum()), shell_points=int((outside & ~low).sum()),
                            shell_points_left_to_the_ground=int(len(drop)))


def near(occ):
    """Voxels with an occupied voxel among their 26 neighbours or themselves."""
    out = occ.copy()
    for ax in range(3):
        src = out.copy()
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        out[tuple(a)] |= src[tuple(b)]
        out[tuple(b)] |= src[tuple(a)]
    return out


class SequenceShape:
    def __init__(self, root, seq, device, origin, stale, grid=GRID, frames=None):
        self.grid = grid
        self.scans = s = SourceScans(root, seq, device, stale, frames)
        self.poses = Poses(root, seq)
        self.origin = self.poses.world_from_ego_at(np.asarray(origin, dtype=np.float64)[None], s.t)
        rng = np.linalg.norm(s.xyz - self.origin, axis=1)
        self.base = (rng >= RANGE_CUT[0]) & (rng <= RANGE_CUT[1]) & ~s.stale
        self.cub = Cuboids(root, seq, self.poses.times, frames=frames)
        self.stats = {'points': len(s), 'stale_points': int(s.stale.sum()), 'used_points': int(self.base.sum())}
        self.stats.update(time_cuboids(self.cub, s, usable=~s.stale))
        self.mover, self.box, st = movers_of(self.cub, s, self.base)
        self.stats.update(st)
        own = np.isin(self.cub.sensor[np.isin(self.cub.uid, np.unique(self.mover[self.mover >= 0]))], (-1, device))
        if not own.all():
            raise RuntimeError('%s: a mover of the other sensor holds points of device %d' % (seq, device))

    def occupying(self, t):
        """(points in frame t's ego frame, their row in the scans): static points moved there, mover points placed at
        their box in frame t, none where the box is absent."""
        s = self.scans
        st = np.flatnonzero(self.base & (self.mover < 0))
        mv = np.flatnonzero(self.base & (self.mover >= 0))
        rows, _ = placement_rows(self.cub, t, 'own')
        w, placed = place(self.cub, rows, self.mover[mv], self.box[mv])
        xyz = np.concatenate([s.xyz[st], w[placed]])
        return self.poses.ego_from_world_static(xyz, t), np.concatenate([st, mv[placed]])

    def frame(self, t):
        """State per voxel, uint8 [X, Y, Z]."""
        s, g = self.scans, self.grid
        occ = np.zeros(g.shape, dtype=bool)
        xyz, _ = self.occupying(t)
        ijk, ins = g.index(xyz)
        occ[tuple(ijk[ins].T)] = True
        trav, _ = traverse(self.poses.ego_from_world_static(self.origin[self.base], t),
                           self.poses.ego_from_world_static(s.xyz[self.base], t), g)
        state = np.where(trav.astype(bool), FREE, UNKNOWN).astype(np.uint8)
        state[(state == FREE) & near(occ)] = FREE_NEAR
        state[occ] = OCCUPIED                                           # a point outranks the rays that pass its voxel
        return state


def read_state(root, seq, frame):
    with np.load(os.path.join(root, seq, '%02d.npz' % int(frame))) as z:
        return z['state']
