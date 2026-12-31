"""The type of Waymo's Vehicle boxes (car, truck, bus, motorcycle), read from Waymo's own point labels, for W->N and for nothing else
(experiments_md episodes/20270101_01 §3.1; the file is written by tools/analysis/pcseg_waymo_box_types.py).

Waymo's boxes have one class Vehicle, nuScenes' ten classes. In W->N Waymo is the SOURCE, so its point labels may tell a Vehicle box's type. In
N->W, or in any other pair with Waymo as the target, the same step would match target points with target labels, which no method may do
(experiments_md memory/repo/uda_legality_rule.md). The user, 2027-01-01: the split boxes are for W->N alone, held by assertions and tests.

Where a use outside W->N stops, each with BoxTypesOutsidePair:
  - the file is made from the TRAIN split only, and says so (make_header, read);
  - a data set takes types only as W->N's training source (check_pair, from pcseg/multitask/seg_boxes.py and tools/train_mtl_spunet.py);
  - a model trained on them is scored on nuScenes only, checked before the first step (tools/train_mtl_spunet.py);
  - its checkpoints carry MARK, and a model of any other row refuses them (check_checkpoint, from pcseg/multitask/spunet_det.py).
They raise and are no assert statements: python -O would remove those.

The rule, which reads no target label: a labelled frame votes for an object if its box holds at least MIN_POINTS points of the TOP LiDAR
and one of a vehicle class; the vote is the most common vehicle class among them. The object's type is the class with the most votes, then with
the most points; a tie in both leaves it without a type. The type holds for all of the object's frames. The motorcyclist's points count as
motorcycle: by Waymo's specification "motorcycles and motorcyclists are labeled as vehicles".

What is not settled is left out and not guessed: a Vehicle box without a type, and other_vehicle (construction vehicles, RVs, trams, pedicabs, for
which nuScenes has several classes), become ignore regions. `sure` keeps, per box, the share of the object's vehicle points that agree with its
type, so that a later rule can cut on it. Pickups are NOT told apart: nuScenes calls them trucks, Waymo's public text does not mention them.
"""
import pickle

import numpy as np

PAIR = 'W->N'
VERSION = 1
SOURCE, SPLIT, TARGET = 'WaymoSeg', 'train', 'NuScenesSeg'
MARK = 'box_types_w2n'                       # the buffer a model trained on typed boxes carries
TYPES = ('car', 'truck', 'bus', 'other_vehicle', 'motorcycle')               # codes 1..5
CODE = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 13: 5}  # Segmentation.Type -> code; 5 motorcyclist, 13 motorcycle
UNTYPED, NOT_VEHICLE = 0, 255
NAMED = ('car', 'truck', 'bus', 'motorcycle')                                # nuScenes classes; the rest of TYPES is ignored
MIN_POINTS = 5
N_CLASSES = 23                               # Segmentation.Type 0..22

_LUT = np.zeros(N_CLASSES, dtype=np.int64)
_LUT[list(CODE)] = list(CODE.values())


class BoxTypesOutsidePair(AssertionError):
    pass


def check_pair(pair, source, split, training, scored=(), swap=None):
    """Raises unless this is W->N's training set, or its model on W->N's target. scored: the data sets the model is scored on."""
    def stop(what):
        raise BoxTypesOutsidePair('Waymo boxes split by point labels are for %s only: %s' % (PAIR, what))
    if pair != PAIR:
        stop('PAIR is %r' % (pair,))
    if source != SOURCE:
        stop('the training data are %s; with Waymo as the target its labels are out of reach' % source)
    if split != SPLIT or not training:
        stop('split %s, training %s' % (split, training))
    if swap is not None:
        stop('a factor swap of the Waymo clouds is a row of N->W')
    for name in scored:
        if name != TARGET:
            stop('the model would be scored on %s' % name)


def check_checkpoint(marked, expected):
    """marked: the checkpoint is of a model trained on typed boxes; expected: the model that reads it is one."""
    if bool(marked) != bool(expected):
        raise BoxTypesOutsidePair('the checkpoint was trained %s Waymo boxes split by point labels, this row is configured %s them (%s only)'
                                  % ('on' if marked else 'without', 'with' if expected else 'without', PAIR))


# --- the rule -----------------------------------------------------------------------------------------------------------

def frame_counts(points, raw, boxes):
    """points [N, 3], raw [N] Segmentation.Type, boxes [M, 7]: ([M] points inside, [M, 6] of them by code, 0 = no vehicle class)."""
    raw = np.asarray(raw)
    if len(raw) != len(points):
        raise ValueError('%d labels for %d points' % (len(raw), len(points)))
    if len(raw) and (raw.min() < 0 or raw.max() >= N_CLASSES):               # -1 would read the last class
        raise ValueError('point labels %d..%d, not 0..%d' % (raw.min(), raw.max(), N_CLASSES - 1))
    code = _LUT[raw]
    inside, by = np.zeros(len(boxes), dtype=np.int64), np.zeros((len(boxes), len(TYPES) + 1), dtype=np.int64)
    for k, b in enumerate(np.asarray(boxes, dtype=np.float64)):
        near = np.flatnonzero(np.abs(points[:, 0] - b[0]) < (b[3] + b[4]) / 2)                  # half the diagonal is shorter
        d = points[near] - b[:3]
        c, s = np.cos(b[6]), np.sin(b[6])
        m = ((np.abs(d[:, 0] * c + d[:, 1] * s) < b[3] / 2) & (np.abs(-d[:, 0] * s + d[:, 1] * c) < b[4] / 2)
             & (np.abs(d[:, 2]) < b[5] / 2))
        inside[k], by[k] = m.sum(), np.bincount(code[near[m]], minlength=len(TYPES) + 1)
    return inside, by


def object_type(inside, by):
    """One object's labelled frames, as frame_counts gives them: (code or UNTYPED, share of the vehicle points that agree, frames that voted)."""
    inside, by = np.asarray(inside), np.asarray(by).reshape(-1, len(TYPES) + 1)[:, 1:]
    votes = by[(inside >= MIN_POINTS) & (by.sum(1) > 0)]
    if len(votes) == 0:
        return UNTYPED, 0.0, 0
    points = votes.sum(0)
    first = np.zeros(len(TYPES), dtype=np.int64)
    for v in votes:
        first[v == v.max()] += 1                                             # a tie inside a frame is a vote for each
    best = np.lexsort((points, first))[::-1]
    a, b = best[:2]
    if first[a] == first[b] and points[a] == points[b]:
        return UNTYPED, 0.0, len(votes)
    return int(a) + 1, float(points[a] / points.sum()), len(votes)


# --- the file -----------------------------------------------------------------------------------------------------------

def make_header(split, segments, index):
    """index: the 'splits' of index_v1.json. No split but TRAIN, and no segment of another one."""
    if split != SPLIT:
        raise BoxTypesOutsidePair('types are read from the labels of the %s split only, not of %r' % (SPLIT, split))
    foreign = [s for s in segments if s not in index[SPLIT] or any(s in index[k] for k in index if k != SPLIT)]
    if foreign:
        raise BoxTypesOutsidePair('%d segments outside the %s split, e.g. %s' % (len(foreign), SPLIT, foreign[0]))
    return {'version': VERSION, 'pair': PAIR, 'source': SOURCE, 'split': split, 'types': TYPES, 'min_points': MIN_POINTS}


def read(path):
    with open(path, 'rb') as f:
        d = pickle.load(f)
    h = d['header']
    if (h['pair'], h['source'], h['split']) != (PAIR, SOURCE, SPLIT):
        raise BoxTypesOutsidePair('%s was made for %s from %s, split %s' % (path, h['pair'], h['source'], h['split']))
    if h['version'] != VERSION or tuple(h['types']) != TYPES:
        raise ValueError('%s: version %s, types %s' % (path, h['version'], h['types']))
    return d


class BoxTypes:
    """The types for one training set of W->N. pair, source, split, training and swap say what the set is (check_pair)."""

    def __init__(self, path, pair, source, split, training, swap=None):
        check_pair(pair, source, split, training, swap=swap)
        d = read(path)
        self.path, self.segments = path, d['segments']

    @staticmethod
    def check_classes(names, ontology):
        missing = [n for n in NAMED if n not in names]
        if ontology != 'nuscenes' or missing:
            raise ValueError('typed boxes need a head in the vocabulary of nuScenes, with %s; got %s, %s' % (', '.join(NAMED), ontology, list(names)))

    def of(self, segment, frame, names):
        """[n] object array, one entry per annotated box in the stored order: the class name, None = ignore this box, '' = no Vehicle box."""
        if segment not in self.segments:
            raise ValueError('%s: no types for segment %s' % (self.path, segment))
        code = self.segments[segment]['frames'][int(frame)]['type']
        vehicle = np.asarray(names) == 'Vehicle'
        if len(code) != len(vehicle) or not np.array_equal(code != NOT_VEHICLE, vehicle):
            raise ValueError('%s/%s: the types do not fit the annotations' % (segment, frame))
        out = np.full(len(code), '', dtype=object)
        for k in np.flatnonzero(vehicle):
            t = TYPES[code[k] - 1] if code[k] != UNTYPED else None
            out[k] = t if t in NAMED else None
        return out
