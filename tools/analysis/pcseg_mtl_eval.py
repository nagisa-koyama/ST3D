"""Score one multi-task (or detection-only) checkpoint of the Pandar64 -> PandarGT rows on both sensors and under AdaBN
(experiments_md episodes/20261211_01 §7). No training; BatchNorm buffers are the only thing that changes.

  target             PandarGT val, as trained: the procedure check against the row's in-run evaluation
  source             Pandar64 val, in the input the row was trained on (a mapped-intensity row reads the mapped
                     intensities here too)
  target_adabn       PandarGT val, every BatchNorm re-estimated on 1,000 PandarGT TRAIN clouds (a segmentation-only row,
                     MODEL.SEG_ONLY: the layers of the 3D backbone and the decoder, the only ones it runs)
  target_adabn_cone  the same, each BatchNorm2d over the BEV cells inside PandarGT's published field of view only
                     (pcdet/utils/adabn_masked.py, T05 item 45)

UDA: the statistics come from unlabelled target TRAIN clouds, the point labels are not read and the boxes are removed
from the batch before the forward pass. The scores read labels, as every evaluation does.

    cd <worktree>/tools
    ENTRY=analysis/pcseg_mtl_eval.py BATCH=6 ... scripts/run_seg.sh cfgs/pcseg/mtl/<cfg>.yaml <tag> <run_name> \
        --ckpt /storage/wandb/run-.../files/ckpt/checkpoint_epoch_115.pth --out_dir /storage/pcseg/mtl/sides/<row>
Each arm writes <out_dir>/<arm>/{result.pkl, metrics.json, arm.json}. AP per class: analysis/pcseg_mtl_sides.py.
"""
import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

ARMS = ('target', 'source', 'target_adabn', 'target_adabn_cone')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cfg_file', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--arms', nargs='+', default=list(ARMS), choices=ARMS)
    p.add_argument('--batch_size', type=int, default=6)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--stats_frames', type=int, default=1000)
    p.add_argument('--stats_batch', type=int, default=4)
    p.add_argument('--run_name', default=None)
    p.add_argument('--extra_tag', default='mtl_eval')
    p.add_argument('--fix_random_seed', action='store_true')
    p.add_argument('--seed', type=int, default=666)
    p.add_argument('--subset', action='store_true', help='smokes: 16 frames per evaluation')
    p.set_defaults(ddp_sampler_seed=False)
    return p.parse_args(argv)


def source_block(cfg):
    """DATA_CONFIG read in eval mode on its val split, with the training input's intensity map where the row has one."""
    block = copy.deepcopy(cfg.DATA_CONFIG)
    if block.get('FACTOR_SWAP', None):
        block.FACTOR_SWAP_EVAL = True
    return block


def stats_block(cfg):
    """The target block for the AdaBN clouds. Without SEG no point label is read."""
    block = copy.deepcopy(cfg.DATA_CONFIG_TAR)
    dict.pop(block, 'SEG', None)
    return block


class WithoutLabels:
    """Batches of a loader without their boxes: no label can reach the statistics."""
    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            batch.pop('gt_boxes', None)
            if any('label' in k for k in batch):
                raise RuntimeError('a label in the statistics batch: %s' % sorted(batch))
            yield batch


def load_exactly(model, path, logger):
    """load_params_from_file skips what does not fit; a checkpoint of another config must not be scored."""
    import torch
    state = torch.load(path, map_location='cpu', weights_only=False)
    have, need = state['model_state'], model.state_dict()
    if set(have) != set(need) or any(have[k].shape != need[k].shape for k in need):
        raise RuntimeError('%s does not fit this config: %s' % (path, sorted(set(have) ^ set(need))[:6]))
    model.load_params_from_file(path, logger=logger, to_cpu=False)
    return int(state['epoch'])


SEG_LAYERS = '^(backbone_3d|seg_head)[.]'            # what a segmentation-only row runs


def check_reached(model, layers):
    """A BatchNorm layer that no batch reached keeps the reset values (mean 0, variance 1): its scores mean nothing."""
    from pcdet.utils import adabn_utils
    left = [n for n, m in adabn_utils.bn_layers(model) if re.search(layers, n)
            and bool((m.running_mean == 0).all()) and bool((m.running_var == 1).all())]
    if left:
        raise RuntimeError('no statistics reached %d BatchNorm layers: %s' % (len(left), left[:4]))


def adapt(model, cfg, cone, args, logger):
    from pcdet.utils import adabn_masked, adabn_utils
    layers = SEG_LAYERS if getattr(model, 'seg_only', False) else None
    if cone and layers:
        raise ValueError('the cone statistics are of the BEV layers, which a segmentation-only row never runs')
    block = stats_block(cfg)
    loader = WithoutLabels(adabn_utils.train_split_stats_loader(block, cfg.CLASS_NAMES, cfg.get('ONTOLOGY', None),
                                                                args.stats_frames, args.stats_batch, args.workers,
                                                                logger))
    diag = None
    if cone:
        fov, heading = float(block.EVAL_FOV_DEGREE), float(block.EVAL_FOV_HEADING)
        saved, diag = adabn_masked.reestimate_bn_bev_masked(
            model, loader, adabn_masked.cone_mask_fn(block.POINT_CLOUD_RANGE, fov, heading), logger)
    else:
        saved = adabn_utils.reestimate_bn(model, loader, logger, layers=layers)
    check_reached(model, layers or '')
    gap = {n: g for n, g in adabn_utils.bn_gap(model, saved).items() if re.search(layers or '', n)}
    summary = adabn_utils.summarise_gap(gap)
    for k, v in summary.items():
        logger.info('AdaBN gap %-12s %3d layers, mean shift %.3f, |log sd ratio| %.3f'
                    % (k, v['layers'], v['mean_shift'], v['log_sd_ratio']))
    return {'frames': args.stats_frames, 'layers': len(gap), 'cone': cone, 'gap': summary, 'mask': diag}


def main(argv=None):
    args = parse_args(argv)
    import train_mtl as T
    cfg = T.load_cfg(args.cfg_file)

    import wandb
    from pcdet.utils import common_utils
    from pcseg.engine import write_json
    if int(os.environ.get('WORLD_SIZE', 1)) > 1:
        raise SystemExit('one GPU: the statistics pass is not distributed')
    if args.fix_random_seed:
        common_utils.set_random_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wandb.init(config=dict(cfg), project='st3d', name=args.run_name, dir='/storage',
               notes=common_utils.wandb_notes_with_job_id(), tags=common_utils.wandb_tags(cfg, 'pcseg_mtl_eval'))
    wandb.config.update({'args': vars(args)})
    logger = common_utils.create_logger(out / ('log_%s.txt' % time.strftime('%Y%m%d-%H%M%S')), rank=0)
    for k, v in vars(args).items():
        logger.info('%-14s %s' % (k, v))

    cfg.EVAL_SOURCE = source_block(cfg)
    sets = {}
    for key in ('DATA_CONFIG_TAR', 'EVAL_SOURCE'):
        if key == 'DATA_CONFIG_TAR' or 'source' in args.arms:
            sets[key] = T.build_loader(cfg, key, args.batch_size, False, args.workers, logger, False, args)
    model = T.build_model(cfg, sets['DATA_CONFIG_TAR'][0])
    model.cuda()
    for arm in args.arms:
        t0 = time.time()
        epoch = load_exactly(model, args.ckpt, logger)                 # weights AND statistics, afresh for every arm
        model.eval()
        key = 'EVAL_SOURCE' if arm == 'source' else 'DATA_CONFIG_TAR'
        info = {'arm': arm, 'cfg': Path(args.cfg_file).stem, 'ckpt': args.ckpt, 'epoch': epoch, 'subset': args.subset,
                'device': int(cfg[key].LIDAR_DEVICE),
                'adabn': adapt(model, cfg, arm.endswith('cone'), args, logger) if 'adabn' in arm else None}
        logger.info('=== %s, epoch %d, device %d ===' % (arm, epoch, info['device']))
        ret = T.evaluate(cfg, model, sets[key][0], sets[key][1], epoch, logger, 1, out / arm, args)
        info['seconds'] = time.time() - t0
        write_json(out / arm / 'arm.json', info)                       # last: an arm without it did not finish
        wandb.run.summary.update({'%s/%s' % (arm, k): v for k, v in ret.items() if isinstance(v, (int, float))})
        logger.info('=== %s done in %.0f s ===' % (arm, info['seconds']))
    logger.info('pcseg multi-task evaluation finished: %s' % json.dumps(args.arms))
    wandb.finish()


if __name__ == '__main__':
    main()
