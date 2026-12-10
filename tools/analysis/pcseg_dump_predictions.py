"""Store a pcseg checkpoint's per-point predictions on its config's val split (experiments_md episodes/20261210_01
part B): one uint8 .npy per frame, in the order of pandaset_seg.read_frame's points (the frame's points of the
config's LIDAR_DEVICE, no point dropped). Same loader, voxel draw and fp32 forward as engine.evaluate.

Check: with --expect <shard json of the same checkpoint and config>, the confusion matrix of the stored predictions must
give the same per-class ground-truth totals, and at most --max_moved points may sit in another cell (GPU kernels differ
by a few points between generations); otherwise exit 1.

    python3 analysis/pcseg_dump_predictions.py --cfg_file cfgs/pcseg/spunet-pandasetgt.yaml --ckpt ... --out <dir> \
        --expect /home/koyama/data/pcseg/test_seg/.../shard_000_of_001.json
One GPU, no W&B. Run from <worktree>/tools.
"""
import argparse
import json
import os
import sys

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.dirname(TOOLS))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402


def frame_file(key):
    return key.replace('/', '_') + '.npy'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--expect', default=None)
    ap.add_argument('--max_moved', type=int, default=100)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    import torch
    import train_seg
    from pcseg import engine
    from pcseg.class_map import build_class_map
    from pcseg.losses_metrics import ConfusionMatrix
    from pcseg.pandaset_seg import collate
    cfg = train_seg.load_cfg(a.cfg_file)
    if cfg.DATA.get('EVAL_PERTURB', None) is not None:
        raise ValueError('the stored predictions must line up with read_frame: no EVAL_PERTURB config')
    names = build_class_map(cfg.DATA.CLASS_MAP).names
    device = torch.device('cuda')
    val = train_seg.build_datasets(cfg)['val']
    model = train_seg.build_model(cfg, len(names)).to(device)
    epoch = engine.load_checkpoint(a.ckpt, model)
    model.eval()
    os.makedirs(a.out, exist_ok=False)
    loader = torch.utils.data.DataLoader(val, batch_size=int(cfg.OPTIMIZATION.get('EVAL_BATCH_PER_GPU', 4)),
                                         num_workers=a.workers, collate_fn=collate)
    cm, frames = ConfusionMatrix(len(names)), 0
    with torch.no_grad():
        for batch in loader:
            b = engine.to_device(batch, device)
            pred = model(b).float().argmax(1)[b['inverse'].to(device)].cpu().numpy()
            cm.update(pred, batch['origin_segment'].numpy())
            start = 0
            for key, end in zip(batch['frame_key'], batch['origin_offset'].tolist()):
                np.save(os.path.join(a.out, frame_file(key)), pred[start:end].astype(np.uint8))
                start = end
                frames += 1
    info = {'cfg_file': a.cfg_file, 'ckpt': os.path.abspath(a.ckpt), 'epoch': epoch, 'frames': frames, 'names': names,
            'lidar_device': int(cfg.DATA.LIDAR_DEVICE), 'matrix': cm.mat.tolist()}
    ok = frames == len(val)
    if a.expect:
        ref = np.asarray(json.load(open(a.expect))['plain']['matrices']['point'])
        info['expect'] = {'file': a.expect, 'same_gt': bool((ref.sum(1) == cm.mat.sum(1)).all()),
                          'moved': int(np.abs(ref - cm.mat).sum() // 2)}
        ok = ok and info['expect']['same_gt'] and info['expect']['moved'] <= a.max_moved
    info['pass'] = bool(ok)
    json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1)
    print('%d frames to %s; check %s: %s' % (frames, a.out, info.get('expect'), 'PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
