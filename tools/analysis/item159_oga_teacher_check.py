"""Why DTS's graph loss loses all its pairs on W->N in our settings (experiments_md T05 §5 item 159). DIAGNOSTIC, no label read.

In 43345 / 43346 the OGA pairs per batch fall from about 900 to 0 around the middle of the 70,335 steps. The port follows
the release (WoodwindHu/DTS @ 4aad196): `update_ema_variables` averages parameters() only, and the epoch-0 pseudo-label
pass puts the EMA teacher in eval mode for good, so the teacher holds the student's weights (0.999 average, a lag of about
1,000 steps) with the BatchNorm statistics of the START (D0_W). Suspected cause: the weights move away from those statistics.

Test, per run and epoch k, on frames of nuScenes TRAIN (eval-mode view, one cloud for both networks):
  start_stats   teacher = checkpoint k's weights with D0_W's BatchNorm buffers (the teacher of training, without its lag)
  own_stats     teacher = checkpoint k's weights with checkpoint k's own buffers (what averaging the buffers would give)
  student       checkpoint k as saved, decoded with the student's node settings
Counted with the port's own `decode_nodes` and the config's thresholds: pairs per frame (student nodes whose best teacher
node reaches INTER_GRAPH_THRESHOLD), teacher nodes, their best score, the share of the teacher's nodes with a
non-finite or > 20 m side.
Fixed before the run: the cause is confirmed if start_stats gives < 5 % of epoch 1's pairs at epochs 8-15 while own_stats keeps
> 50 % of them; it is refuted (and the port must be searched further) if start_stats keeps > 50 % there.

    python analysis/item159_oga_teacher_check.py --cfg_file cfgs/da-ieee-access/item159/centerpoint-dts-waymo2nuscenes.yaml \
        --start <D0_W epoch 7> --runs 666:<ckpt dir> 667:<ckpt dir> --epochs 1 3 5 6 7 8 10 15 --frames 200 --out x.tsv
"""
import argparse
import logging
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.models import build_network, load_data_to_gpu  # noqa: E402
from pcdet.ops.iou3d_nms import iou3d_nms_utils  # noqa: E402
from pcdet.utils import adabn_utils, dts_utils  # noqa: E402


def mixed_state(weights, buffers, buffer_names):
    """weights' state dict with every BatchNorm buffer (running_mean / running_var / num_batches_tracked) from `buffers`."""
    return {k: (buffers[k] if k in buffer_names else v) for k, v in weights.items()}


def nodes(model, batch, settings):
    b = dict(batch)
    with torch.no_grad():
        for module in model.module_list:
            b = module(b)
        head = model.dense_head
        return dts_utils.decode_nodes(head, head.forward_ret_dict['pred_dicts'], settings.TOPK, settings.NMS_THRESH,
                                      settings.POST_MAX, False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg_file', required=True)
    p.add_argument('--start', required=True)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--epochs', nargs='+', type=int, required=True)
    p.add_argument('--frames', type=int, default=200)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    cfg_from_yaml_file(a.cfg_file, cfg)
    logger = logging.getLogger('oga'); logger.setLevel(logging.INFO); logger.addHandler(logging.StreamHandler(sys.stdout))
    loader = adabn_utils.train_split_stats_loader(cfg.DATA_CONFIG_TAR, cfg.CLASS_NAMES, cfg.get('ONTOLOGY', None), a.frames, 1, 4,
                                                  logger)
    teacher = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=loader.dataset.dataset).cuda().eval()
    student = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=loader.dataset.dataset).cuda().eval()
    bn = {n for n, _ in teacher.named_buffers() if n.rsplit('.', 1)[-1] in ('running_mean', 'running_var', 'num_batches_tracked')}
    assert len(bn) == 3 * len(adabn_utils.bn_layers(teacher)), (len(bn), len(adabn_utils.bn_layers(teacher)))
    start = torch.load(a.start, map_location='cpu', weights_only=False)['model_state']
    dts = cfg.SELF_TRAIN.DTS
    thr = float(dts.INTER_GRAPH_THRESHOLD)
    out = open(a.out, 'w')

    def emit(*x):
        s = '\t'.join('%.4f' % v if isinstance(v, float) else str(v) for v in x)
        print(s, flush=True); out.write(s + '\n'); out.flush()

    emit('run', 'epoch', 'teacher', 'frames', 'pairs', 'student_nodes', 'teacher_nodes', 'teacher_best_score', 'teacher_bad_box_share')
    jobs = [('start', 0, start)]
    for spec in a.runs:
        name, d = spec.split(':', 1)
        jobs += [(name, e, None if e else start, Path(d) / f'checkpoint_epoch_{e}.pth') for e in a.epochs]
    for job in jobs:
        name, e = job[0], job[1]
        w = job[2] if len(job) == 3 else torch.load(job[3], map_location='cpu', weights_only=False)['model_state']
        assert set(w) == set(start) and bn <= set(w)
        student.load_state_dict(w, strict=True)
        for kind, buffers in (('start_stats', start), ('own_stats', w)):
            teacher.load_state_dict(mixed_state(w, buffers, bn), strict=True)
            rows = []
            for batch in loader:
                load_data_to_gpu(batch)
                (sb, _), = nodes(student, batch, dts.STUDENT_NODES)
                (tb, tl), = nodes(teacher, batch, dts.TEACHER_NODES)
                pairs = int((iou3d_nms_utils.boxes_iou3d_gpu(sb, tb).max(dim=1)[0] >= thr).sum()) if len(sb) and len(tb) else 0
                side = tb[:, 3:6]
                bad = float(((~torch.isfinite(tb)).any(1) | (side > 20).any(1)).float().mean()) if len(tb) else float('nan')
                rows.append((pairs, len(sb), len(tb), float(torch.sigmoid(tl).max()) if len(tl) else 0.0, bad))
            m = np.nanmean(np.array(rows, float), axis=0)
            emit(name, e, kind, len(rows), *[float(v) for v in m])
    out.close()


if __name__ == '__main__':
    main()
