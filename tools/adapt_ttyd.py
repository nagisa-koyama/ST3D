"""TTYD on N -> W (pcseg/ttyd.py; development pair; experiments_md episodes/20270101_09 §4): adapts a SpUNet trained on nuScenes to Waymo's
unlabelled TRAIN clouds. One GPU, four clouds per step, as published. Reads no target label and prints no score.

    BATCH=4 ENTRY=adapt_ttyd.py scripts/run_seg.sh cfgs/pcseg/spunet-nuscenes.yaml <tag> <run name> --seed 666 \
        --ckpt <checkpoint_epoch_50.pth of the source model>

--cfg_file is the SOURCE model's config. Writes ckpt/core_<iteration>.pth (the scales and shifts alone), ckpt/core.pth (stage 1's result,
the whole model), ckpt/ttyd_<iteration>.pth (stage 2; the last one is the result) and ttyd.json.
"""
import _init_path  # noqa: F401  (sys.path and the allocator guard, before torch touches CUDA)
import argparse
import datetime
import json
import os
import time
from pathlib import Path

COUNTS = '/home/koyama/data/pcseg/ttyd/nuscenes_train_counts.json'      # tools/analysis/pcseg_source_class_counts.py


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--cfg_file', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--fix_random_seed', action='store_true')
    p.add_argument('--seed', type=int, default=666)
    p.add_argument('--run_name', default=None)
    p.add_argument('--extra_tag', default='default')
    p.add_argument('--counts', default=COUNTS)
    p.add_argument('--target_cfg', default='cfgs/pcseg/spunet-waymo-top.yaml')
    p.add_argument('--stop_frames', type=int, default=1200, help='TRAIN clouds the agreement is measured on, AdaBN\'s')
    p.add_argument('--stop_batch', type=int, default=8, help='clouds per batch of the per-batch reference (the released evaluator)')
    p.add_argument('--stage1_iters', type=int, default=20000)
    p.add_argument('--every', type=int, default=1000)
    p.add_argument('--stage2_iters', type=int, default=20010)
    p.add_argument('--core', default=None, help='start stage 2 from this core.pth')
    p.add_argument('--no_wandb', action='store_true')
    p.add_argument('--out_dir', default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if int(os.environ.get('WORLD_SIZE', 1)) != 1:
        raise ValueError('one GPU: the class shares and the per-batch statistics are those of the whole batch')
    import torch
    import train_seg
    from pcdet.utils import common_utils
    from pcseg import adabn, engine, ttyd
    from pcseg.class_map import build_class_map
    from pcseg.waymo_as_nuscenes import WaymoAsNuScenes
    cfg = train_seg.load_cfg(args.cfg_file)
    if cfg.DATA.CLASS_MAP != 'nuscenes_lidarseg16' or cfg.DATA.get('FEATURES', None) is not None or cfg.DATA.get('AXES', None) is not None or any(cfg.DATA.SHIFT_COOR):
        raise ValueError('the source must be nuScenes in its own axes, unshifted, with the 16 classes: %s' % args.cfg_file)
    if args.fix_random_seed:
        common_utils.set_random_seed(args.seed)
    device = torch.device('cuda')

    run = None
    if args.no_wandb:
        out = Path(args.out_dir or 'ttyd_local_%s' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    else:
        import wandb
        os.environ.setdefault('WANDB_IGNORE_GLOBS', '*.pth,*.pth.tmp')
        run = wandb.init(config=dict(cfg, TTYD=vars(args)), project='st3d', name=args.run_name, dir='/storage',
                         notes=common_utils.wandb_notes_with_job_id(), tags=common_utils.wandb_tags(cfg, args.extra_tag))
        out = Path(wandb.run.dir)
    ck = out / 'ckpt'
    ck.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(out / 'log_ttyd.txt')
    for k, v in vars(args).items():
        logger.info('%-16s %s' % (k, v))

    names = build_class_map(cfg.DATA.CLASS_MAP).names
    counts = json.load(open(args.counts))
    if counts['split'] != 'train':
        raise ValueError('%s: split %s' % (args.counts, counts['split']))
    merge, prior = ttyd.merge_matrix(names), ttyd.prior_of(counts['counts'], names)
    logger.info('source class shares: %s' % ', '.join('%s %.5f' % x for x in zip(ttyd.NAMES10, prior.tolist())))
    clouds = WaymoAsNuScenes(train_seg.load_cfg(args.target_cfg).DATA, 'train', False, logger=logger)
    stop_set = torch.utils.data.Subset(ttyd.TargetViews(clouds, ('plain',)), adabn.strided(len(clouds), args.stop_frames))

    def loader(ds, batch, shuffle):
        return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=shuffle, num_workers=args.workers,
                                           collate_fn=ttyd.collate_views, pin_memory=True)
    model = train_seg.build_model(cfg, len(names)).to(device)
    epoch = engine.load_checkpoint(args.ckpt, model)
    logger.info('source model: %s, epoch %d; %d unlabelled target clouds, %d for the agreement' % (args.ckpt, epoch, len(clouds), len(stop_set)))
    t0 = time.time()
    last = {'t': t0, 'it': 0}

    def log(stage):
        def f(d):
            shares = d.pop('shares', None)
            if 'loss' in d and d['iteration'] > last['it']:
                d['s_per_iteration'] = (time.time() - last['t']) / (d['iteration'] - last['it'])
            if 'loss' in d:
                last.update(t=time.time(), it=d['iteration'])
            logger.info('%s %s' % (stage, ' '.join('%s %s' % (k, '%.5g' % v if isinstance(v, float) else v) for k, v in d.items())))
            if shares is not None and (d['iteration'] % args.every == 0):
                logger.info('%s predicted shares: %s' % (stage, ', '.join('%s %.4f' % x for x in zip(names, shares))))
            if run is not None:
                run.log({'%s/%s' % (stage, k): v for k, v in d.items()} | ({} if shares is None else
                                                                          {'%s/share/%s' % (stage, n): s for n, s in zip(names, shares)}))
        return f

    def whole(path, m):
        torch.save({'ttyd': True, 'model_state': {k: v.cpu() for k, v in m.state_dict().items()}, 'epoch': epoch, 'source': args.ckpt}, path)

    res = {'source': args.ckpt, 'args': vars(args), 'prior': prior.tolist()}
    if args.core:
        ttyd.add_affine(model)
        model.load_state_dict(torch.load(args.core, map_location='cpu', weights_only=False)['model_state'])
        logger.info('stage 1 skipped: %s' % args.core)
    else:
        res['stage1'] = ttyd.run_stage1(
            model, loader(ttyd.TargetViews(clouds, ('aug',)), args.batch_size, True), loader(stop_set, args.stop_batch, False), merge, prior,
            device, iterations=args.stage1_iters, every=args.every, log=log('stage1'),
            save=lambda it, ps: torch.save([p.detach().cpu() for p in ps], ck / ('core_%d.pth' % it)))
        res['stage1']['seconds'] = time.time() - t0
        whole(ck / 'core.pth', model)
        logger.info('stage 1: %s' % res['stage1'])
        engine.write_json(out / 'ttyd.json', res)
    if args.stage2_iters:
        t1 = time.time()
        last.update(t=t1, it=0)
        res['stage2'] = ttyd.run_stage2(model, loader(ttyd.TargetViews(clouds), args.batch_size, True), device, iterations=args.stage2_iters,
                                        log=log('stage2'), save=lambda it, m: whole(ck / ('ttyd_%d.pth' % it), m))
        res['stage2']['seconds'] = time.time() - t1
        logger.info('stage 2: %s' % res['stage2'])
    res.update(seconds=time.time() - t0, peak_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30, gpu=torch.cuda.get_device_name(0))
    engine.write_json(out / 'ttyd.json', res)
    logger.info('TTYD finished: %.0f s, peak GPU memory %.1f GiB on %s' % (res['seconds'], res['peak_mem_gib'], res['gpu']))
    if run is not None:
        run.finish()


if __name__ == '__main__':
    main()
