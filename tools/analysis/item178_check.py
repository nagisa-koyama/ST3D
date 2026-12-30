"""Item 178 (experiments_md T05 item 178): checks of the larger early-stage voxels before the trainings.

    python analysis/item178_check.py voxels <a|c> [n_frames]   CPU: voxels per frame and points lost at several point limits
    python analysis/item178_check.py model <a|b|c>             1 GPU: stage shapes, same targets as the reference, training steps

The random-downsampling row is left out of `voxels`: its density matching is measured by train.py, so a loader built here gives
the cloud before the thinning. It has the density of the scan-pattern row by construction.
"""
import sys

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: E402,F401
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

REF = {'a': 'centerpoint-sourceonly-waymo', 'c': 'centerpoint-ringpattern-waymo2nuscenes', 'b': 'centerpoint-global-toponly-recount-latcount-waymo2nuscenes'}
NAME = {'a': 'sourceonly', 'c': 'ringpattern', 'b': 'latcount'}
SIZES = {'base': (0.1, 0.1, 0.15), 'v': (0.1, 0.1, 0.60), 'h': (0.4, 0.4, 0.15), 'vh': (0.4, 0.4, 0.60)}
LIMITS = (10, 20, 40, 80, 160, 640)


def load(rel):
    cfg = EasyDict()
    cfg_from_yaml_file(f'cfgs/da-ieee-access/{rel}.yaml', cfg)
    return cfg


def dataset(cfg, key, training):
    return build_dataloader(dataset_cfg=cfg[key], class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                            logger=common_utils.create_logger(), training=training, model_ontology=cfg.get('ONTOLOGY'))[0]


def points_per_voxel(points, size, lo):
    ijk = np.floor((points[:, :3] - lo) / np.array(size)).astype(np.int64)
    return np.unique(ijk[:, 0] * 10 ** 7 + ijk[:, 1] * 10 ** 3 + ijk[:, 2], return_counts=True)[1]


def check_voxels(n, arm):
    cfg = load(REF[arm])
    for key, training in (('DATA_CONFIG', True), ('DATA_CONFIG_TAR', False)):
        ds = dataset(cfg, key, training)
        lo, res = np.array(ds.point_cloud_range[:3]), {v: [] for v in SIZES}
        for i in range(0, len(ds), max(1, len(ds) // n)):
            pts = ds[i]['points']
            for v, size in SIZES.items():
                res[v].append(points_per_voxel(pts, size, lo))
        for v, r in res.items():
            c = np.concatenate(r)
            lost = ', '.join(f'{m}: {np.maximum(c - m, 0).sum() / c.sum():.3%}' for m in LIMITS)
            print(f'{arm} {key} {v:4s} frames {len(r)}, points {c.sum() / len(r):.0f}, voxels {len(c) / len(r):.0f} (max {max(map(len, r))}), '
                  f'points per voxel {c.mean():.2f} (max {c.max()}); points lost by limit {lost}', flush=True)


def check_model(arms):
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    out, heat = {}, {}
    for arm in arms:
        for tag in SIZES:
            cfg = load(REF[arm] if tag == 'base' else f'item178/centerpoint-vox{tag}-{NAME[arm]}-waymo2nuscenes')
            ds = dataset(cfg, 'DATA_CONFIG', True)
            np.random.seed(0)
            torch.manual_seed(0)
            batch = ds.collate_batch([ds[i] for i in (10, 5000, 12000)])
            load_data_to_gpu(batch)
            net = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds).cuda().train()
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            loss = []
            for step in range(3):
                b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
                ret, tb, _ = net(b)
                ret['loss'].backward()
                opt.step()
                opt.zero_grad()
                loss.append(round(float(ret['loss']), 3))
            t = net.dense_head.forward_ret_dict['target_dicts']
            bb = net.backbone_3d
            shapes = {k: tuple(v.spatial_shape) for k, v in b['multi_scale_3d_features'].items()}
            out[arm, tag] = dict(params=sum(p.numel() for p in net.parameters()), gt=tuple(batch['gt_boxes'].shape),
                                 peaks=[int((h == 1).sum()) for h in t['heatmaps'][0].transpose(0, 1)], bev=tuple(b['spatial_features'].shape))
            heat[arm, tag] = t['heatmaps'][0].detach().cpu()
            print(arm, tag, 'input', tuple(bb.sparse_shape), shapes, out[arm, tag], 'loss', loss,
                  'finite', all(torch.isfinite(p).all().item() for p in net.parameters()), flush=True)
            del net, opt
            torch.cuda.empty_cache()
        b = out[arm, 'base']
        for tag in ('v', 'h', 'vh'):
            assert out[arm, tag] == b, (tag, out[arm, tag], b)
            assert (heat[arm, tag] - heat[arm, 'base']).abs().max() < 1e-3, (arm, tag)
    print('MODEL CHECK PASSED')


if __name__ == '__main__':
    what, arm = sys.argv[1:3]
    assert arm in REF and arm + what != 'bvoxels', arm
    check_voxels(int(sys.argv[3]) if len(sys.argv) > 3 else 60, arm) if what == 'voxels' else check_model([arm])
