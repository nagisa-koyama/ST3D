"""analysis/target_dump.py reads only the frames a pseudo-label file covers (tools/analysis/target_dump_frames.py).
Before the fix it read every nuScenes / Lyft frame, so a file from a 16-frame --use_subset smoke raised in load_ps_label at
the dump's second frame (experiments_md 20261003_05 §5 item 93, check 3). Run from the repo root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
from target_dump_frames import frames_with_labels  # noqa: E402


class NuScenesDataset:
    def __init__(self, stems):
        self.infos = [{'lidar_path': 'samples/LIDAR_TOP/%s.pcd.bin' % s} for s in stems]

    def __len__(self):
        return len(self.infos)


class LyftDataset(NuScenesDataset):
    def __init__(self, stems):
        self.infos = [{'lidar_path': 'lidar/%s.bin' % s} for s in stems]


class KittiDataset:
    def __init__(self, ids):
        self.kitti_infos = [{'point_cloud': {'lidar_idx': i}} for i in ids]

    def __len__(self):
        return len(self.kitti_infos)


class WaymoDataset:
    def __len__(self):
        return 5


def test_nuscenes_frames_are_the_labelled_ones():
    ds = NuScenesDataset(['a', 'b', 'c', 'd'])
    assert frames_with_labels(ds, {'a.pcd': 0, 'c.pcd': 0}) == [0, 2]   # Path('x.pcd.bin').stem == 'x.pcd'


def test_lyft_and_kitti_frames_are_the_labelled_ones():
    assert frames_with_labels(LyftDataset(['h1', 'h2', 'h3']), {'h3': 0}) == [2]
    assert frames_with_labels(KittiDataset(['000001', '000002']), {'000002': 0}) == [1]


def test_other_loaders_keep_every_frame():
    assert frames_with_labels(WaymoDataset(), {}) == [0, 1, 2, 3, 4]
