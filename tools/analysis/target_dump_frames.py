"""Which frames analysis/target_dump.py reads when it is given a pseudo-label file.

A pseudo-label file need not cover the whole dataset: one written by a --use_subset smoke covers 16 frames (experiments_md
20261003_05 §5 item 93, check 3), and reading any other frame raises in self_training_utils.load_ps_label. The frames are
therefore those whose key is in the file, with the key each loader uses as `frame_id`:
  KITTI: info['point_cloud']['lidar_idx'];  nuScenes and Lyft: Path(info['lidar_path']).stem.
Other loaders keep every frame, as before.
"""
from pathlib import Path


def frames_with_labels(ds, ps):
    if hasattr(ds, 'kitti_infos'):
        return [i for i, info in enumerate(ds.kitti_infos) if info['point_cloud']['lidar_idx'] in ps]
    if type(ds).__name__ in ('NuScenesDataset', 'LyftDataset'):
        return [i for i, info in enumerate(ds.infos) if Path(info['lidar_path']).stem in ps]
    return list(range(len(ds)))
