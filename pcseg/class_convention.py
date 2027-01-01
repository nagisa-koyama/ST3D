"""The source's class convention put into the target's TRAINING labels: the annotation convention as a swapped factor (experiments_md
episodes/20270101_02; ANALYSIS: it changes target labels that train an oracle, and it is no part of a method).

A table is written from RAW class to RAW class (the user, 2027-01-01: the target's raw classes are the place to start from), and the
training names follow from it in three steps:

    target raw class -> nuScenes raw class -> nuScenes' 16 model classes (the official table) -> the target's own word for that class

Only the first and the last step are decided here, from the public annotation guides and the class names, never from point shares or
scores. The guides, read again on 2027-01-01:
  nuScenes   nuscenes-devkit docs/instructions_nuscenes.md, docs/instructions_lidarseg.md
  PandaSet   pandaset-devkit docs/annotation_instructions_semseg.pdf
  Waymo      waymo-open-dataset protos/segmentation.proto
`None` = the guides do not settle it: the class keeps the target's own label (OPEN says why). A raw class that the target's own table
ignores stays ignored, whatever nuScenes calls it: which classes are trained at all is no part of this swap.
"""
import pickle

import numpy as np

from .class_map import (NUSCENES_LIDARSEG16_NAMES, NUSCENES_LIDARSEG16_RAW_TO_NAME, NUSCENES_RAW32_NAMES, PANDASET_SCALR17_NAMES,
                        PANDASET_SCALR17_RAW_TO_NAME, WAYMO_22_RAW_TO_NAME, WAYMO_RAW23_NAMES, ClassMap)

PANDASET_TO_NUSCENES = {
    5: 'static.vegetation',                     # Vegetation: "Plants, bushes, shrubbery, trees, or other green features"
    6: 'flat.terrain',                          # Ground, no definition: terrain or flat.other, the same word in PandaSet
    7: 'flat.driveable_surface',                # Road
    8: 'flat.driveable_surface', 9: 'flat.driveable_surface', 10: 'flat.driveable_surface',     # Lane Line, Stop Line, Other Road Marking
    11: 'flat.sidewalk',                        # Sidewalk
    12: 'flat.driveable_surface',               # Driveway; nuScenes: "all paved or unpaved surfaces that a car can drive on"
    13: 'vehicle.car',                          # Car: "Sedans, coupes, SUVs"
    14: 'vehicle.truck',                        # Pickup Truck; nuScenes' truck: "including pick-ups"
    15: 'vehicle.truck',                        # Medium-sized Truck, with delivery vans; nuScenes: "primarily designed to haul cargo"
    16: 'vehicle.truck',                        # Semi-truck, its trailer apart in both data sets
    17: 'vehicle.trailer',                      # Towed Object
    18: 'vehicle.motorcycle',                   # Motorcycle, rider included in both
    19: 'vehicle.construction',                 # Construction Vehicle
    20: None, 21: None,                         # Uncommon Vehicle, Pedicab
    23: 'vehicle.bus.rigid',                    # Bus
    26: 'vehicle.bicycle',                      # Bicycle, rider included in both
    27: None, 28: None, 29: None,               # Train, Trolley, Tram / Subway
    30: 'human.pedestrian.adult', 31: 'human.pedestrian.adult',      # Pedestrian, Pedestrian with Object
    34: 'static.manmade',                       # Pylons: "Permanent short poles ... fixed to the road"; nuScenes' manmade: "poles"
    35: 'static.manmade',                       # Road Barriers, permanent; nuScenes' barrier: "installed permanently ... do NOT include"
    36: 'static.manmade',                       # Signs; nuScenes' manmade: "street signs"
    37: 'movable_object.trafficcone',           # Cones
    38: 'static.manmade',                       # Construction Signs: a sign, though not a permanent one
    39: 'movable_object.barrier',               # Temporary Construction Barriers
    41: 'static.manmade',                       # Building
    42: None,                                   # Other Static Object
}
WAYMO_TO_NUSCENES = {
    1: 'vehicle.car',                           # car; its pickups are nuScenes' trucks, see LongVehicles
    2: 'vehicle.truck', 3: 'vehicle.bus.rigid',
    4: None,                                    # other_vehicle
    5: 'vehicle.motorcycle', 6: 'vehicle.bicycle',                   # motorcyclist, bicyclist: nuScenes includes the rider
    7: 'human.pedestrian.adult',
    8: 'static.manmade', 9: 'static.manmade', 10: 'static.manmade',  # sign, traffic_light, pole
    11: 'movable_object.trafficcone',           # construction_cone
    12: 'vehicle.bicycle', 13: 'vehicle.motorcycle',
    14: 'static.manmade',                       # building
    15: 'static.vegetation', 16: 'static.vegetation',                # vegetation, tree_trunk
    17: 'flat.terrain',                         # curb; nuScenes' terrain: "includes a possibly delimiting curb"
    18: 'flat.driveable_surface', 19: 'flat.driveable_surface',      # road, lane_marker
    20: 'flat.driveable_surface',               # other_ground: other markings, bumps, cat's eyes, rail tracks
    21: 'flat.terrain',                         # walkable
    22: 'flat.sidewalk',                        # sidewalk
}
OPEN = {
    'pandaset': {
        20: 'meter maids, tuk tuks and street sweepers are one class; nuScenes puts light three-wheelers under motorcycle and names no sweeper',
        21: "a human-powered three-wheeler; nuScenes' bicycle has two wheels and its light three-wheelers are under motorcycle",
        27: 'nuScenes names no rail vehicle', 28: 'nuScenes names no rail vehicle', 29: 'nuScenes names no rail vehicle',
        42: 'no definition; static.manmade or static.other (ignored)',
    },
    'waymo': {4: 'construction vehicles, RVs and rail vehicles are one class'},
}
# nuScenes' model class -> the target's word for it. Two of nuScenes' classes may share a word; a class with no word is absent.
PANDASET_WORDS = {
    'barrier': 'barrier', 'bicycle': 'bicycle', 'bus': 'bus', 'car': 'car', 'construction_vehicle': 'other_vehicle',
    'motorcycle': 'motorcycle', 'pedestrian': 'pedestrian', 'traffic_cone': 'traffic_cone', 'trailer': 'other_vehicle', 'truck': 'truck',
    'driveable_surface': 'road', 'other_flat': 'ground', 'sidewalk': 'sidewalk', 'terrain': 'ground', 'manmade': 'manmade',
    'vegetation': 'vegetation',
}
WAYMO_WORDS = {
    'bicycle': 'bicycle', 'bus': 'bus', 'car': 'car', 'construction_vehicle': 'other_vehicle', 'motorcycle': 'motorcycle',
    'pedestrian': 'pedestrian', 'traffic_cone': 'construction_cone', 'truck': 'truck', 'driveable_surface': 'road',
    'sidewalk': 'sidewalk', 'terrain': 'walkable', 'manmade': 'building', 'vegetation': 'vegetation',
}


def in_nuscenes_convention(own, table, words):
    """{target raw id: model class name or None} of the swapped training labels. own: the target's own raw -> name table."""
    trained = {r for r, n in own.items() if n is not None}
    if set(table) != trained:
        raise ValueError('the table misses raw ids %s and names ignored ones %s' % (sorted(trained - set(table)), sorted(set(table) - trained)))
    out = dict(own)
    for raw, nus in table.items():
        if nus is None:
            continue
        name = NUSCENES_LIDARSEG16_RAW_TO_NAME[NUSCENES_RAW32_NAMES.index(nus)]
        if name is None:
            raise ValueError('raw id %d: nuScenes leaves %s out of its 16 classes; list it as open' % (raw, nus))
        out[raw] = words[name]
    return out


PANDASET_RAW_TO_NAME = in_nuscenes_convention(PANDASET_SCALR17_RAW_TO_NAME, PANDASET_TO_NUSCENES, PANDASET_WORDS)
WAYMO_RAW_TO_NAME = in_nuscenes_convention(WAYMO_22_RAW_TO_NAME, WAYMO_TO_NUSCENES, WAYMO_WORDS)
assert set(PANDASET_WORDS) <= set(NUSCENES_LIDARSEG16_NAMES) and set(WAYMO_WORDS) <= set(NUSCENES_LIDARSEG16_NAMES)

# name of the swapped table -> (the target's own table, its model classes, the swapped raw -> name table, the classes without training points)
SWAPS = {
    'pandaset_scalr17_in_nuscenes_convention': ('pandaset_scalr17', PANDASET_SCALR17_NAMES, PANDASET_RAW_TO_NAME,
                                                ('traffic_sign', 'road_marking', 'driveway')),
    'waymo_22_in_nuscenes_convention': ('waymo_22', WAYMO_RAW23_NAMES[1:], WAYMO_RAW_TO_NAME,
                                        ('motorcyclist', 'bicyclist', 'sign', 'traffic_light', 'pole', 'tree_trunk', 'curb', 'lane_marker',
                                         'other_ground')),
}


class LongVehicles:
    """Waymo labels no pickup, and nuScenes calls a pickup a truck. The part of this that a length can express: a point labelled car inside a
    Vehicle box of MIN_LENGTH metres or more becomes truck (raw ids 1 -> 2). 5.55 m is the length with the fewest errors between car and truck
    on nuScenes' TRAIN boxes, the rule of the detection swap (episodes/20270101_01 §7.1). Large SUVs go with it, short pickups stay. Where boxes
    overlap, the smallest one holds the point. Every label other than car stays."""
    CAR, TRUCK = WAYMO_RAW23_NAMES.index('car'), WAYMO_RAW23_NAMES.index('truck')

    def __init__(self, cfg):
        cfg = dict(cfg)
        self.min_length, self.path = float(cfg.pop('MIN_LENGTH')), cfg.pop('BOXES')
        if cfg or self.min_length <= 0:
            raise ValueError('LONG_CAR_IS_TRUCK: MIN_LENGTH > 0 and BOXES, got also %s' % sorted(cfg))
        with open(self.path, 'rb') as f:
            records = pickle.load(f)
        self.known, self.boxes = set(), {}
        for r in records:
            key = (r['point_cloud']['lidar_sequence'], int(r['point_cloud']['sample_idx']))
            b = np.asarray(r['annos']['gt_boxes_lidar'], dtype=np.float64)[np.asarray(r['annos']['name']) == 'Vehicle', :7]
            self.known.add(key)
            if (b[:, 3] >= self.min_length).any():                              # the other frames change nothing
                self.boxes[key] = b[np.argsort(-b[:, 3] * b[:, 4] * b[:, 5], kind='stable')]

    def __call__(self, xyz, raw, segment, frame):
        """raw with the cars of long vehicles renamed. xyz: the same points in the vehicle frame, before any shift."""
        if (segment, frame) not in self.known:
            raise ValueError('%s/%04d has no record in %s' % (segment, frame, self.path))
        boxes = self.boxes.get((segment, frame))
        car = np.flatnonzero(raw == self.CAR)
        if boxes is None or not len(car):
            return raw
        pts, long = xyz[car].astype(np.float64), np.zeros(len(car), dtype=bool)
        for b in boxes:                                                         # large to small: the smallest box is the last to write
            d = pts - b[:3]
            c, s = np.cos(b[6]), np.sin(b[6])
            inside = ((np.abs(d[:, 0] * c + d[:, 1] * s) < b[3] / 2) & (np.abs(d[:, 1] * c - d[:, 0] * s) < b[4] / 2)
                      & (np.abs(d[:, 2]) < b[5] / 2))
            long[inside] = b[3] >= self.min_length
        out = raw.copy()
        out[car[long]] = self.TRUCK
        return out

    def describe(self):
        return 'car points in Vehicle boxes of %.2f m or more are truck (%d of %d frames have one)' % (self.min_length, len(self.boxes), len(self.known))


class LabelSwap:
    """DATA.TRAIN_LABEL_SWAP: {CLASS_MAP: a name of SWAPS, LONG_CAR_IS_TRUCK (Waymo only, optional): {MIN_LENGTH, BOXES}}."""

    def __init__(self, cfg, own_map, training):
        cfg = dict(cfg)
        name, long = cfg.pop('CLASS_MAP'), cfg.pop('LONG_CAR_IS_TRUCK', None)
        if cfg:
            raise ValueError('TRAIN_LABEL_SWAP: unknown keys %s' % sorted(cfg))
        if not training:
            raise ValueError("TRAIN_LABEL_SWAP is for a TRAINING set: the score is taken on the target's own labels")
        if name not in SWAPS:
            raise KeyError('unknown label swap %r; known: %s' % (name, sorted(SWAPS)))
        own, names, table, absent = SWAPS[name]
        if own != own_map:
            raise ValueError('%s swaps %s, the data set is read with %s' % (name, own, own_map))
        if long is not None and own != 'waymo_22':
            raise ValueError("LONG_CAR_IS_TRUCK is for Waymo: %s already has its pickups with the trucks" % own)
        self.name, self.absent = name, absent
        self.class_map = ClassMap(names, table, absent=absent)
        self.long = None if long is None else LongVehicles(long)

    def describe(self):
        return '%s; classes without a training point: %s%s' % (self.name, ', '.join(self.absent), '' if self.long is None else '; ' + self.long.describe())
