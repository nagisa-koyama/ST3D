"""Scores a model trained on nuScenes, or adapted from one, on Waymo's val frames (N -> W, development pair; experiments_md episodes/20270101_09
§4) and stores the counts per frame, raw label by predicted class. One GPU, no W&B. Prints no score.

    python score_waymo_from_nuscenes.py --cfg_file cfgs/pcseg/spunet-nuscenes.yaml --ckpt <.pth> --out <new dir> [--adabn_frames 1200]

tables.npz: 'tables' the largest of the 16 outputs, 'tables10' the largest of the 12 that have a counterpart among TTYD's ten classes.
A checkpoint of adapt_ttyd.py is recognised by its own mark."""
import _init_path  # noqa: F401
import argparse
import os
import time
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--cfg_file', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--target_cfg', default='cfgs/pcseg/spunet-waymo-top.yaml')
    p.add_argument('--out', required=True, help='a new directory')
    p.add_argument('--adabn_frames', type=int, default=0)
    p.add_argument('--adabn_batch', type=int, default=4)
    p.add_argument('--val_step', type=int, default=1)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=6)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import numpy as np
    import torch
    import train_seg
    from test_seg import head_commit
    from pcseg import adabn, cross_score, engine, ttyd
    from pcseg.class_map import WAYMO_RAW23_NAMES, build_class_map
    from pcseg.pandaset_seg import collate, set_features
    from pcseg.waymo_as_nuscenes import WaymoAsNuScenes
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    cfg, data = train_seg.load_cfg(args.cfg_file), train_seg.load_cfg(args.target_cfg).DATA
    names = build_class_map(cfg.DATA.CLASS_MAP).names
    state = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    model = train_seg.build_model(cfg, len(names)).to(device)
    if state.get('ttyd', False):
        if args.adabn_frames:
            raise ValueError('the scales and shifts were learned for the source statistics: no AdaBN on top')
        ttyd.add_affine(model)
    model.load_state_dict(state['model_state'])
    res = {'cfg_file': args.cfg_file, 'ckpt': os.path.abspath(args.ckpt), 'epoch': int(state['epoch']), 'ttyd': bool(state.get('ttyd', False)),
           'commit': head_commit(), 'slurm_job': os.environ.get('SLURM_JOB_ID'), 'gpu': torch.cuda.get_device_name(0),
           'raw_names': list(WAYMO_RAW23_NAMES), 'pred_names': names, 'val_step': args.val_step,
           'features': cfg.DATA.get('FEATURES', None)}

    def loader(ds, frames, batch):
        set_features(ds, cfg.DATA.get('FEATURES', None))           # the clouds are described as the model was trained to read them
        return torch.utils.data.DataLoader(ds, batch_size=batch, sampler=frames, num_workers=args.workers, collate_fn=collate)
    t0 = time.time()
    if args.adabn_frames:
        stats = WaymoAsNuScenes(data, 'train', True)
        _, seen = adabn.reestimate_bn(model, loader(stats, adabn.strided(len(stats), args.adabn_frames), args.adabn_batch), device)
        res['adabn'] = {'frames': len(seen), 'of': len(stats), 'batch': args.adabn_batch, 'first': seen[0], 'last': seen[-1]}
    val = WaymoAsNuScenes(data, 'val', True)
    frames = list(range(0, len(val), args.val_step))
    allowed = [i for i, n in enumerate(names) if ttyd.NUSCENES16_TO_10[n] is not None]
    keys, tables, tables10 = cross_score.evaluate_cross(model, loader(val, frames, args.batch), len(WAYMO_RAW23_NAMES), len(names), device,
                                                        allowed=allowed)
    if len(set(keys)) != len(frames):
        raise RuntimeError('%d frames scored, %d asked' % (len(set(keys)), len(frames)))
    np.savez_compressed(out / 'tables.npz', keys=np.array(keys), tables=tables, tables10=tables10)
    res.update(frames=len(keys), of=len(val), points=int(tables.sum()), seconds=time.time() - t0)
    engine.write_json(out / 'meta.json', res)                      # last: a directory without it is not a finished score
    print('wrote %s: %d frames, %d points, %.0f s' % (out, res['frames'], res['points'], res['seconds']), flush=True)


if __name__ == '__main__':
    main()
