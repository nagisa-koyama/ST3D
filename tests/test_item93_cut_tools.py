"""Item 93's cut tools on a Lyft-source teacher (experiments_md 20261003_05 §5 item 93; ST3D tools/analysis/
pseudo_label_threshold): rule B on Lyft val counts ">= 1 lidar point" on the keyframe cloud, and the flat rule-B config
can take its dataset block from the teacher's training config. Run from the repo root inside the container."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'tools' / 'analysis' / 'pseudo_label_threshold'
sys.path.insert(0, str(P))
import source_precision_cut as spc  # noqa: E402


def test_points_in_boxes_follows_the_heading():
    box = np.array([[10.0, 5.0, 0.0, 4.0, 1.0, 2.0, np.pi / 2]])     # 4 m long along +y after the rotation
    pts = np.array([[10.0, 6.8, 0.0],     # inside: 1.8 m along the long axis
                    [11.8, 5.0, 0.0],     # outside: 1.8 m across, the half-width is 0.5 m
                    [10.0, 5.0, 1.2],     # outside: above the half-height
                    [10.2, 3.3, -0.9]])   # inside
    assert spc.points_in_boxes(pts, box).tolist() == [2]
    assert spc.points_in_boxes(pts, np.zeros((0, 7))).tolist() == []


def test_lyft_gt_counts_points_on_the_keyframe_cloud(tmp_path):
    (tmp_path / 'lidar').mkdir()
    cloud = np.zeros((3, 5), np.float32)
    cloud[:, :3] = [[1.0, 1.0, 0.0], [1.2, 0.9, 0.1], [30.0, 0.0, 0.0]]
    cloud.tofile(tmp_path / 'lidar' / 'host-a_lidar1_7.bin')
    info = {'lidar_path': 'lidar/host-a_lidar1_7.bin', 'gt_names': ['car', 'pedestrian'],
            'gt_boxes': np.array([[1.0, 1.0, 0.0, 4.0, 2.0, 1.5, 0.0], [-20.0, 0.0, 0.0, 0.6, 0.6, 1.7, 0.0]])}
    fid, names, boxes, npts = spc.gt_of(info, 'lyft', str(tmp_path))
    assert fid == 'host-a_lidar1_7'                  # the Lyft loader's frame_id: Path(lidar_path).stem
    assert names.tolist() == ['car', 'pedestrian'] and boxes.shape == (2, 7)
    assert npts.tolist() == [2, 0]                   # the pedestrian has no point: rule B drops it


def test_lyft_cloud_with_a_partial_record_reads_as_the_loader_reads_it(tmp_path):
    """A Lyft file whose float count is not a multiple of 5 (job 38233 died on one with reshape(-1, 5)): the trailing
    partial record is dropped, exactly as LyftDataset.get_lidar_with_sweeps does, and the boxes are still counted."""
    import types
    sys.path.insert(0, str(ROOT / 'tools'))
    import _init_path  # noqa: F401
    from pcdet.datasets.lyft.lyft_dataset import LyftDataset
    (tmp_path / 'lidar').mkdir()
    cloud = np.zeros((4, 5), np.float32)
    cloud[:, :3] = [[1.0, 1.0, 0.0], [1.2, 0.9, 0.1], [30.0, 0.0, 0.0], [0.8, 1.1, -0.2]]
    np.concatenate([cloud.ravel(), np.float32([7.0, 8.0, 9.0])]).tofile(tmp_path / 'lidar' / 'host-a_lidar1_8.bin')
    info = {'lidar_path': 'lidar/host-a_lidar1_8.bin', 'gt_names': ['car'],
            'gt_boxes': np.array([[1.0, 1.0, 0.0, 4.0, 2.0, 1.5, 0.0]])}
    _, _, _, npts = spc.gt_of(info, 'lyft', str(tmp_path))
    assert npts.tolist() == [3]
    fake = types.SimpleNamespace(infos=[info], root_path=tmp_path, _sweep_compensator=None)
    loader = LyftDataset.get_lidar_with_sweeps(fake, 0, max_sweeps=1)
    ours = spc.lyft_keyframe_points(tmp_path / info['lidar_path'])
    assert np.array_equal(loader[:, :4], ours[:, :4]) and loader.shape[0] == 4


def test_source_from_flat_config_is_the_teacher_input_on_val(tmp_path):
    """The Lyft student splits its source in two blocks (SHIFT_COOR 1.87 / 2.04); the flat config must carry the
    teacher's single training block (37557's config) on Lyft val, with the student's LN teacher model."""
    out = tmp_path / 'flat.yaml'
    cfg = 'cfgs/da-ieee-access-analysis/item93/centerpoint-item93-s-st3d-lyft2nuscenes.yaml'
    teacher = 'cfgs/da-ieee-access-analysis/item74/centerpoint-item74-lyft2nuscenes-ln.yaml'
    subprocess.run([sys.executable, str(P / 'make_teacher_on_source_val_cfg.py'), '--cfg_file', cfg, '--source_from',
                    teacher, '--out', str(out)], cwd=ROOT / 'tools', check=True, capture_output=True)
    flat = yaml.safe_load(open(out))
    t = subprocess.run([sys.executable, '-c', 'import sys, json; sys.path.insert(0, "."); import _init_path; '
                        'from easydict import EasyDict; from pcdet.config import cfg_from_yaml_file; '
                        'print(json.dumps(cfg_from_yaml_file(sys.argv[1], EasyDict()).DATA_CONFIG))', teacher],
                       cwd=ROOT / 'tools', check=True, capture_output=True, text=True)
    import json
    src = json.loads(t.stdout.strip().splitlines()[-1])
    tar = flat['DATA_CONFIG_TAR']
    assert tar['DATASET'] == 'LyftDataset' and tar['DATA_SPLIT'] == {'train': 'val', 'test': 'val'}
    assert tar['INFO_PATH'] == {'train': ['lyft_infos_val.pkl'], 'test': ['lyft_infos_val.pkl']}
    assert tar['USE_PSEUDO_LABEL'] is True and tar['SHIFT_COOR'] == [0.0, 0.0, 1.87]
    for k in set(src) | set(tar):
        if k not in ('DATA_SPLIT', 'INFO_PATH', 'USE_PSEUDO_LABEL', '_BASE_CONFIG_'):
            assert src.get(k) == tar.get(k), k
    assert flat['SELF_TRAIN']['MODEL_TEACHER']['NORM_SWAP'] == {'TYPE': 'layer'}


def test_item93_flat_cfg_keeps_the_view_and_admits_only_the_swap(tmp_path, monkeypatch):
    import item93_flat_cfg as m
    assert m.teacher_diff({'A': {'B': 1}, 'NORM_SWAP': {'TYPE': 'layer'}}, {'A': {'B': 1}}) == ['NORM_SWAP.TYPE']
    assert m.teacher_diff({'A': {'B': 2}}, {'A': {'B': 1}}) == ['A.B']
    monkeypatch.chdir(ROOT / 'tools')
    old = 'analysis/pseudo_label_threshold/cfgs/teacher_s2_on_nuscenes_val_n008_15sweeps.yaml'
    out = tmp_path / 'new.yaml'
    # the BN student: no NORM_SWAP in its teacher, so nothing is written
    assert m.main(['--cfg_file', 'cfgs/da-ieee-access/centerpoint-accum-st3d-nuscenes2kitti.yaml', '--tar_from', old,
                   '--out', str(out)]) == 1 and not out.exists()
    assert m.main(['--cfg_file', 'cfgs/da-ieee-access-analysis/item93/centerpoint-item93-s-accum-st3d-nuscenes2kitti.yaml',
                   '--tar_from', old, '--out', str(out)]) == 0
    new = yaml.safe_load(open(out))
    assert new['DATA_CONFIG_TAR'] == yaml.safe_load(open(old))['DATA_CONFIG_TAR']
    assert new['SELF_TRAIN']['MODEL_TEACHER']['NORM_SWAP'] == {'TYPE': 'layer'}
