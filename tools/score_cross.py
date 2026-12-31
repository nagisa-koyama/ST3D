"""Score a pcseg checkpoint on another dataset's val split and store the counts per frame, raw label by predicted class
(pcseg/cross_score.py; experiments_md episodes/20261227_02 §5.1). One GPU, no W&B. Prints no score.

    python score_cross.py --cfg_file cfgs/pcseg/spunet-pandaset64-xyz.yaml --ckpt <checkpoint_epoch_391.pth> \
        --target_cfg cfgs/pcseg/target-nuscenes-as-pandaset64.yaml --out <dir>/trained [--adabn_frames 1200]

--cfg_file gives the network and its classes, --target_cfg the clouds (its MODEL and OPTIMIZATION blocks are not read).
AdaBN reads strided frames of the TARGET's train split; the labels are removed before the forward pass (pcseg/adabn.py).
"""
import _init_path  # noqa: F401  (sys.path and the allocator guard, before torch touches CUDA)
import argparse
import os
import time
from pathlib import Path

RAW_MAPS = {'NuScenesSeg': 'nuscenes_raw32', 'PandasetSeg': 'pandaset_raw43', 'WaymoSeg': 'waymo_raw23',
            'SemanticKittiSeg': 'semantickitti_raw34', 'Kitti360Seg': 'kitti360_raw45'}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--cfg_file', required=True, help='the trained model\'s config')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--target_cfg', required=True)
    p.add_argument('--out', required=True, help='a new directory')
    p.add_argument('--adabn_frames', type=int, default=0)
    p.add_argument('--adabn_batch', type=int, default=4)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max_frames', type=int, default=0, help='strided subset of the val split, for smokes; 0 = all')
    return p.parse_args(argv)


def check_configs(model_cfg, target_cfg):
    """The target config must keep the raw labels, and the model must not read the intensity (its scale differs between
    sensors, and no map is applied here)."""
    want = RAW_MAPS[target_cfg.DATA.NAME]
    if target_cfg.DATA.CLASS_MAP != want:
        raise ValueError('target CLASS_MAP %s: the counts are stored per raw label (%s)' % (target_cfg.DATA.CLASS_MAP, want))
    if model_cfg.MODEL.get('FEATURE_COLUMNS', None) != [0, 1, 2]:
        raise ValueError('the model reads the intensity; cross scoring takes x, y, z models only')
    if model_cfg.DATA.GRID_SIZE != target_cfg.DATA.GRID_SIZE:
        raise ValueError('voxel sizes differ')
    if target_cfg.DATA.get('EVAL_PERTURB', None) is not None:
        raise ValueError('the target clouds are perturbed')


def main(argv=None):
    args = parse_args(argv)
    import numpy as np
    import torch
    import train_seg
    from test_seg import head_commit
    from pcseg import adabn as adabn_mod, cross_score, engine
    from pcseg.class_map import build_class_map
    from pcseg.pandaset_seg import collate
    model_cfg, target_cfg = train_seg.load_cfg(args.cfg_file), train_seg.load_cfg(args.target_cfg)
    check_configs(model_cfg, target_cfg)
    pred_names = build_class_map(model_cfg.DATA.CLASS_MAP).names
    raw_names = build_class_map(target_cfg.DATA.CLASS_MAP).names
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    device = torch.device('cuda')
    val = train_seg.build_datasets(target_cfg)['val']
    model = train_seg.build_model(model_cfg, len(pred_names)).to(device)
    epoch = engine.load_checkpoint(args.ckpt, model)
    res = {'cfg_file': args.cfg_file, 'target_cfg': args.target_cfg, 'ckpt': os.path.abspath(args.ckpt), 'epoch': epoch,
           'commit': head_commit(), 'slurm_job': os.environ.get('SLURM_JOB_ID'), 'gpu': torch.cuda.get_device_name(0),
           'raw_names': raw_names, 'pred_names': pred_names, 'shift': list(target_cfg.DATA.SHIFT_COOR),
           'axes': target_cfg.DATA.get('AXES', None), 'val_frames': len(val)}

    def loader(ds, frames, batch):
        return torch.utils.data.DataLoader(ds, batch_size=batch, sampler=frames, num_workers=args.workers,
                                           collate_fn=collate)
    t0 = time.time()
    if args.adabn_frames:
        stats = train_seg.build_stats_dataset(target_cfg)
        saved, seen = adabn_mod.reestimate_bn(
            model, loader(stats, adabn_mod.strided(len(stats), args.adabn_frames), args.adabn_batch), device)
        gap = adabn_mod.bn_gap(model, saved)
        res['adabn'] = {'frames': len(seen), 'of': len(stats), 'batch': args.adabn_batch, 'first': seen[0],
                        'last': seen[-1], 'mean_shift': sum(g['mean_shift'] for g in gap) / len(gap),
                        'abs_log_sd_ratio': sum(g['abs_log_sd_ratio'] for g in gap) / len(gap)}
    model.eval()
    frames = adabn_mod.strided(len(val), args.max_frames) if args.max_frames else list(range(len(val)))
    keys, tables = cross_score.evaluate_cross(model, loader(val, frames, args.batch), len(raw_names), len(pred_names),
                                              device, unlabelled=getattr(val, 'unlabelled_points', False))
    if len(set(keys)) != len(frames):
        raise RuntimeError('%d frames scored, %d asked' % (len(set(keys)), len(frames)))
    np.savez_compressed(out / 'tables.npz', keys=np.array(keys), tables=tables)
    res.update(frames=len(keys), points=int(tables.sum()), seconds=time.time() - t0,
               peak_mem_gib=torch.cuda.max_memory_allocated(device) / 2 ** 30)
    engine.write_json(out / 'meta.json', res)                      # last: a directory without it is not a finished score
    print('wrote %s: %d frames, %d points, %.0f s' % (out, res['frames'], res['points'], res['seconds']), flush=True)


if __name__ == '__main__':
    main()
