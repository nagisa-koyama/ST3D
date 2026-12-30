"""Joint training of detection and a second task (point segmentation, or shape-only occupancy) on PandaSet, source only
(experiments_md 20261211_01, 20261211_03).

    ENTRY=train_mtl.py BATCH=6 WANDB_NOTES="..." scripts/submit.sh --nice=100 ... \
        scripts/run_seg.sh cfgs/pcseg/mtl/<x>.yaml [tag] [run_name] [--sync_bn] [...]

Trains on DATA_CONFIG's labels alone. DATA_CONFIG_TAR is built for the evaluation only, after the last epoch: ST3D's
detection evaluation, with the segmentation scored in the same pass. No epoch and no setting is chosen on it.
"""
import _init_path  # noqa: F401  (sys.path and the allocator guard, before torch touches CUDA)
import argparse
import datetime
import os
import time
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='pcseg multi-task training')
    p.add_argument('--cfg_file', required=True)
    p.add_argument('--batch_size', type=int, required=True, help='TOTAL across ranks')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--workers', type=int, default=None, help='per rank; default OPTIMIZATION.NUM_WORKERS')
    p.add_argument('--extra_tag', default='default')
    p.add_argument('--run_name', default=None)
    p.add_argument('--ckpt', default=None, help='resume training, or the weights to score with --eval_only')
    p.add_argument('--eval_only', action='store_true')
    p.add_argument('--launcher', choices=['none', 'pytorch'], default='none')
    p.add_argument('--tcp_port', type=int, default=18888)
    p.add_argument('--local_rank', type=int, default=int(os.environ.get('LOCAL_RANK', 0)))
    p.add_argument('--fix_random_seed', action='store_true')
    p.add_argument('--seed', type=int, default=666)
    p.add_argument('--sync_bn', action='store_true')
    p.add_argument('--ddp_sampler_seed', action='store_true', help='--seed also sets the DDP frame order')
    p.add_argument('--max_iters', type=int, default=None, help='smokes: iterations per epoch')
    p.add_argument('--subset', action='store_true',
                   help='smokes: the first 16 frames of each dataset (sequence 014 of TRAIN has no point labels)')
    p.add_argument('--save_every', type=int, default=5)
    p.add_argument('--max_ckpt', type=int, default=3)
    p.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER)
    return p.parse_args(argv)


def load_cfg(cfg_file, set_cfgs=None):
    from easydict import EasyDict
    from pcdet.config import cfg_from_list, cfg_from_yaml_file
    cfg = EasyDict(LOCAL_RANK=0)
    cfg_from_yaml_file(cfg_file, cfg)
    if set_cfgs:
        cfg_from_list(set_cfgs, cfg)
    check_cfg(cfg, cfg_file)
    cfg.TAG = Path(cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(cfg_file.split('/')[1:-1])
    return cfg


def check_cfg(cfg, name):
    from pcseg.multitask.grads import MODES
    if not cfg.get('PCSEG_MTL', False):
        raise ValueError('%s is not a multi-task config (PCSEG_MTL: True missing)' % name)
    if cfg.get('SELF_TRAIN', None) or cfg.get('DISTILL', None):
        raise ValueError('%s: source-only training; SELF_TRAIN / DISTILL are not supported' % name)
    for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        if cfg[k].DATASET != 'PandasetMultiTask':
            raise ValueError('%s: %s.DATASET is %s' % (name, k, cfg[k].DATASET))
    if cfg.DATA_CONFIG_TAR.get('FACTOR_SWAP', None):
        raise ValueError('%s: FACTOR_SWAP belongs to the source; the target is scored as recorded' % name)
    used = [list(cfg[k].POINT_FEATURE_ENCODING.used_feature_list) for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR')]
    if used[0] != used[1]:
        raise ValueError('%s: source reads %s, target %s' % (name, used[0], used[1]))
    seg = [cfg.MODEL.get('SEG_HEAD', None), cfg.DATA_CONFIG.get('SEG', None), cfg.DATA_CONFIG_TAR.get('SEG', None)]
    if len({x is None for x in seg}) != 1:
        raise ValueError('%s: MODEL.SEG_HEAD, DATA_CONFIG.SEG and DATA_CONFIG_TAR.SEG go together' % name)
    occ = [cfg.MODEL.get('OCC_HEAD', None), cfg.DATA_CONFIG.get('OCC', None)]
    if len({x is None for x in occ}) != 1:
        raise ValueError('%s: MODEL.OCC_HEAD and DATA_CONFIG.OCC go together' % name)
    if cfg.DATA_CONFIG_TAR.get('OCC', None):
        raise ValueError('%s: the occupancy teacher belongs to the source; the target has none' % name)
    if occ[0] is not None and seg[0] is not None:
        raise ValueError('%s: one auxiliary task per row, SEG_HEAD or OCC_HEAD' % name)
    if cfg.MTL.GRADIENT not in MODES:
        raise ValueError('%s: MTL.GRADIENT %s not in %s' % (name, cfg.MTL.GRADIENT, MODES))
    if cfg.MTL.GRADIENT == 'pcgrad' and seg[0] is None and occ[0] is None:
        raise ValueError('%s: PCGrad needs two tasks' % name)
    if cfg.MODEL.get('SEG_ONLY', False):
        if seg[0] is None:
            raise ValueError('%s: MODEL.SEG_ONLY needs MODEL.SEG_HEAD' % name)
        if cfg.MTL.GRADIENT != 'sum':
            raise ValueError('%s: MODEL.SEG_ONLY trains one task; GRADIENT %s needs two' % (name, cfg.MTL.GRADIENT))


def build_loader(cfg, key, batch_size, dist, workers, logger, training, args):
    from pcdet.datasets import build_dataloader
    from pcseg.multitask.dataset import register
    register()
    built = build_dataloader(dataset_cfg=cfg[key], class_names=cfg.CLASS_NAMES, batch_size=batch_size, dist=dist,
                            workers=workers, logger=logger, training=training, model_ontology=cfg.get('ONTOLOGY', None),
                            use_subset=args.subset, sampler_seed=args.seed if args.ddp_sampler_seed else None)
    if args.subset and not training:
        del built[0].pandaset_infos[len(built[1].dataset):]        # the metric pairs predictions with EVERY info
    return built


def build_model(cfg, dataset):
    from pcseg.multitask.model import MultiTaskCenterPoint
    return MultiTaskCenterPoint(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)


def segmentation_pass(model, loader, dataset, world, logger):
    """The evaluation of a segmentation-only row: eval_one_epoch's forward pass and the dataset's segmentation scoring,
    without the boxes."""
    import torch
    from pcdet.models import load_data_to_gpu
    if world > 1:
        raise ValueError('a segmentation-only row is scored on one GPU')
    model.eval()
    with torch.no_grad():
        for batch in loader:
            load_data_to_gpu(batch)
            pred_dicts, _ = model(batch)
            dataset.score_segmentation(batch, pred_dicts)
    logger.info('segmentation-only evaluation: %d frames' % len(loader.dataset))


def evaluate(cfg, model, dataset, loader, epoch, logger, world, out_dir, args):
    from eval_utils.eval_utils import eval_one_epoch
    from pcseg.engine import write_json
    from pcseg.multitask.engine import seg_metrics
    if world > 1 and len(loader.dataset) % world:
        raise ValueError('%d frames on %d ranks: the sampler would pad, and the segmentation would count frames twice'
                         % (len(loader.dataset), world))
    if dataset.class_map is not None:
        dataset.reset_seg_matrix()
    t0 = time.time()
    if getattr(model, 'seg_only', False):
        segmentation_pass(model, loader, dataset, world, logger)    # no box to score
        Path(out_dir).mkdir(parents=True, exist_ok=True)            # eval_one_epoch makes it on the other path (40000)
        out = {}
    else:
        ret = eval_one_epoch(cfg, model, loader, epoch, logger, dist_test=world > 1, result_dir=out_dir, args=args)
        out = {k: float(v) for k, v in ret.items()}
    if dataset.class_map is not None:
        m, mats = seg_metrics(dataset)
        logger.info('segmentation inside the detection range: point mIoU %.4f, in PandarGT\'s cone %.4f (%d labelled '
                    'points; %d points above or below the grid are not scored)'
                    % (m['seg_point/miou'], m['seg_cone/miou'], m['seg_point/points'], m['seg_points_without_voxel']))
        for n in dataset.class_map.names:
            logger.info('    %-16s IoU %.4f  cone %.4f' % (n, m['seg_point/iou/' + n], m['seg_cone/iou/' + n]))
        out.update(m, matrices={k: v.tolist() for k, v in mats.items()})
    out['eval_s'] = time.time() - t0
    if cfg.LOCAL_RANK == 0:
        write_json(Path(out_dir) / 'metrics.json', out)
    return out


def main(argv=None):
    args = parse_args(argv)
    cfg = load_cfg(args.cfg_file, args.set_cfgs)

    import torch
    import torch.distributed as dist
    import wandb
    from pcdet.config import log_config_to_file
    from pcdet.utils import common_utils
    from pcseg.engine import prune_checkpoints, write_json
    from pcseg.multitask import engine
    from train_utils.optimization import build_optimizer, build_scheduler

    if args.launcher == 'none':
        world = 1
    else:
        world, cfg.LOCAL_RANK = common_utils.init_dist_pytorch(args.tcp_port, args.local_rank, backend='nccl')
    rank = cfg.LOCAL_RANK
    if args.batch_size % world:
        raise ValueError('total batch %d is not divisible by %d ranks' % (args.batch_size, world))
    if world > 1 and cfg.MODEL.get('SEG_ONLY', False):
        raise ValueError('MODEL.SEG_ONLY on one GPU: DDP would wait for the frozen detector\'s gradients')
    if world > 1 and not args.sync_bn and not args.eval_only:
        raise ValueError('--sync_bn missing at %d ranks: BatchNorm statistics would come from %d frames per GPU, not from '
                         'the global batch of %d, and the row would not compare with a one-GPU row'
                         % (world, args.batch_size // world, args.batch_size))
    bs = args.batch_size // world
    opt = cfg.OPTIMIZATION
    epochs = int(opt.NUM_EPOCHS) if args.epochs is None else args.epochs
    workers = int(opt.get('NUM_WORKERS', 4)) if args.workers is None else args.workers
    if args.fix_random_seed:
        common_utils.set_random_seed(args.seed)                    # as train.py: the same seed on every rank

    os.environ.setdefault('WANDB_IGNORE_GLOBS', '*.pth,*.pth.tmp')
    if rank == 0:
        wandb.init(config=dict(cfg), project='st3d', name=args.run_name, dir='/storage',
                   notes=common_utils.wandb_notes_with_job_id(), tags=common_utils.wandb_tags(cfg, 'train_mtl'))
        wandb.config.update(common_utils.wandb_launch_config(world, bs))
        wandb.config.update({'args': vars(args)})
        print('W&B run directory:', wandb.run.dir)
    obj = [wandb.run.dir if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(obj, src=0)
    output_dir = Path(obj[0])
    ckpt_dir = output_dir / 'ckpt'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(
        output_dir / ('log_train_mtl_%s.txt' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S')), rank=rank)
    logger.info('global batch size: %d (%d per GPU x %d)' % (args.batch_size, bs, world))
    for k, v in vars(args).items():
        logger.info('%-18s %s' % (k, v))
    log_config_to_file(cfg, logger=logger)
    if rank == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))

    train_set, train_loader, _ = build_loader(cfg, 'DATA_CONFIG', bs, world > 1, workers, logger, True, args)
    if rank == 0:
        dump = engine.target_dump(train_set, n_frames=int(cfg.MTL.get('TARGET_DUMP_FRAMES', 4)))
        write_json(output_dir / 'target_dump.json', dump)
        for r in dump:
            logger.info('target dump: %s' % r)
    if world > 1:
        dist.barrier()

    model = build_model(cfg, train_set)
    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()
    optimizer = build_optimizer(model, opt)
    start_epoch = it = 0
    if args.ckpt and args.eval_only:
        model.load_params_from_file(args.ckpt, logger=logger, to_cpu=world > 1)
        epochs = int(torch.load(args.ckpt, map_location='cpu', weights_only=False)['epoch'])   # names the output
    elif args.ckpt:
        it, start_epoch = model.load_params_with_optimizer(args.ckpt, to_cpu=world > 1, optimizer=optimizer,
                                                           logger=logger)
    elif args.eval_only:
        raise ValueError('--eval_only needs --ckpt')
    core = model
    n_par = [sum(p.numel() for p in g) for g in core.parameter_split()]
    logger.info('parameters: shared trunk %d, detection only %d, second task (%s) only %d; SEG_ONLY %s, '
                'GRADIENT %s, SEG_WEIGHT %s, OCC_WEIGHT %s, sync_bn %s'
                % (*n_par[:2], core.aux_task, n_par[2], core.seg_only, cfg.MTL.GRADIENT,
                   cfg.MTL.SEG_WEIGHT, cfg.MTL.get('OCC_WEIGHT', None), args.sync_bn))
    model.train()
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[torch.cuda.current_device()])
    steps = len(train_loader) if args.max_iters is None else min(len(train_loader), args.max_iters)
    scheduler, _ = build_scheduler(optimizer, total_iters_each_epoch=steps, total_epochs=epochs, last_epoch=-1,
                                   optim_cfg=opt)
    logger.info('%d frames, %d iterations per epoch, %d epochs, %d steps'
                % (len(train_loader.dataset), steps, epochs, steps * epochs))

    log_fn = wandb.log if rank == 0 else None
    t_start, timing = time.time(), []
    for epoch in range(start_epoch, epochs) if not args.eval_only else ():
        t0 = time.time()
        it, means = engine.train_one_epoch(model, train_loader, optimizer, scheduler, it, epoch, opt, cfg.MTL,
                                           logger=logger, log_fn=log_fn, max_iters=args.max_iters)
        row = dict(means, epoch=epoch, train_s=time.time() - t0,
                   peak_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
        timing.append(row)
        logger.info('epoch %d: %s' % (epoch, ' '.join('%s %.4g' % x for x in row.items() if x[0] != 'epoch')))
        if rank == 0:
            wandb.log({'epoch/' + k: v for k, v in row.items()})
            if (epoch + 1) % args.save_every == 0 or epoch == epochs - 1:
                engine.save_checkpoint(ckpt_dir / ('checkpoint_epoch_%d.pth' % (epoch + 1)), model, optimizer,
                                       epoch + 1, it)
                prune_checkpoints(ckpt_dir, args.max_ckpt)
        if world > 1:
            dist.barrier()
    train_s = time.time() - t_start

    eval_set, eval_loader, _ = build_loader(cfg, 'DATA_CONFIG_TAR', min(bs, 10), world > 1, workers, logger, False,
                                            args)
    result = evaluate(cfg, core, eval_set, eval_loader, epochs, logger, world,
                      output_dir / 'eval' / ('epoch_%d' % epochs), args)
    if rank == 0:
        write_json(output_dir / 'train_summary.json', {'train_s': train_s, 'gpus': world, 'epochs': timing,
                                                       'final': {k: v for k, v in result.items() if k != 'matrices'}})
        wandb.run.summary.update({'final/' + k: v for k, v in result.items() if isinstance(v, (int, float))})
        wandb.run.summary.update({'time/train_gpu_hours': train_s * world / 3600.0})
    logger.info('pcseg multi-task finished: training %.0f s on %d GPU(s), evaluation %.0f s'
                % (train_s, world, result['eval_s']))
    if world > 1:
        dist.barrier()
    if rank == 0:
        wandb.finish()


if __name__ == '__main__':
    main()
