"""SpUNet with CenterPoint's detection head: joint or detection-only training (experiments_md 20261230_02 §5).

    ENTRY=train_mtl_spunet.py BATCH=12 scripts/submit.sh ... scripts/run_seg.sh cfgs/pcseg/<segmentation row>.yaml [tag] \
        [run_name] --task joint [--score cfgs/pcseg/<another sensor>.yaml ...]

train_seg.py runs the training, with the model, the samples and the loss replaced. So a joint row and the segmentation row
of the same config and seed (train_seg.py) share the network's initial weights, frames, augmentation, optimiser and
schedule, and differ in the detection loss alone.

After the last epoch both tasks are scored on the config's own val split and on those of the --score configs (another
sensor's segmentation config: only its DATA block is read). --eval_only --ckpt <file> --out_dir <dir> only scores.
"""
import _init_path  # noqa: F401  (sys.path and the allocator guard, before torch touches CUDA)
import argparse
import functools
from pathlib import Path

import train_seg

DETECTION = 'cfgs/pcseg/mtl/spunet-detection.yaml'


def parse_args(argv=None):
    """Returns (own arguments, the rest for train_seg.py)."""
    p = argparse.ArgumentParser(description='SpUNet + CenterPoint head', allow_abbrev=False)
    p.add_argument('--task', required=True, choices=('joint', 'det'))
    p.add_argument('--detection', default=DETECTION)
    p.add_argument('--score', action='append', default=[], help='a further segmentation config whose val split is scored')
    p.add_argument('--eval_only', action='store_true')
    return p.parse_known_args(argv)


def load_detection(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    d = cfg_from_yaml_file(path, EasyDict()).DETECTION
    d.ROW = cfg_from_yaml_file(d.CFG, EasyDict())
    return d


def check_data(cfg):
    d = cfg.DATA
    if d.NAME != 'PandasetSeg':
        raise ValueError('boxes come from PandaSet only, not from %s' % d.NAME)
    if d.get('EVAL_PERTURB', None) is not None:
        raise ValueError('EVAL_PERTURB: boxes are scored on the recorded cloud')


def build_datasets(det, task, cfg, logger=None):
    """The segmentation row's datasets, the training one with boxes. The in-run evaluation stays the segmentation row's."""
    from pcseg.multitask.seg_boxes import PandasetSegBoxes, box_dataset
    check_data(cfg)
    sets = train_seg.build_datasets(cfg, logger)
    seg = sets['train']
    sets['train'] = PandasetSegBoxes(seg.cfg, True, box_dataset(det.ROW, seg.device, True, logger), logger)
    if logger is not None:
        from pcseg.multitask.spunet_det import boxes_dump
        for row in boxes_dump(sets['train'], n_frames=int(cfg.get('TARGET_DUMP_FRAMES', 4))):
            logger.info('box target dump: %s' % row)
    return sets


def scoring_set(det, cfg, logger=None):
    from pcseg.multitask.seg_boxes import PandasetSegBoxes, box_dataset
    check_data(cfg)
    d = cfg.DATA
    c = {k: d[k] for k in ('ROOT', 'LIDAR_DEVICE', 'SHIFT_COOR', 'CLASS_MAP', 'GRID_SIZE')}
    return PandasetSegBoxes(dict(c, SEQUENCES=d.SPLITS.val), False, box_dataset(det.ROW, int(d.LIDAR_DEVICE), False, logger),
                            logger)


def build_model(det, task, cfg, num_classes):
    from pcseg.multitask.spunet_det import SpUNetDetector
    m = cfg.MODEL
    if m.NAME != 'SpUNet':
        raise ValueError('unknown MODEL.NAME %s' % m.NAME)
    return SpUNetDetector(det.ROW, task, float(cfg.DATA.GRID_SIZE), in_channels=int(m.IN_CHANNELS), num_classes=num_classes,
                          channels=tuple(m.CHANNELS), layers=tuple(m.LAYERS), feature_columns=m.get('FEATURE_COLUMNS', None))


def score_all(det, cfgs, model, names, device, output_dir, logger, run, workers, batch, cone):
    import torch
    from pcseg import engine
    from pcseg.multitask import spunet_det
    from pcseg.multitask.seg_boxes import collate_boxes
    rank, world = engine.rank_world()
    for name, cfg in cfgs.items():
        ds = scoring_set(det, cfg, logger)
        if ds.class_map.names != names:
            raise ValueError('%s has other classes than the network' % name)
        loader = torch.utils.data.DataLoader(ds, batch_size=batch, sampler=engine.ShardSampler(len(ds), rank, world),
                                             num_workers=workers, collate_fn=collate_boxes, pin_memory=True)
        logger.info('scoring both tasks on %s: %d frames' % (name, len(ds)))
        m = spunet_det.score(model, loader, names, device, Path(output_dir) / 'score' / name, logger, cone=cone or (60.0, 0.0))
        if run is not None:
            run.summary.update({'score/%s/%s' % (name, k): v for k, v in m.items() if isinstance(v, (int, float))})


def score_cfgs(cfg, paths):
    out = {cfg.TAG: cfg}
    for p in paths:
        c = train_seg.load_cfg(p)
        if c.DATA.GRID_SIZE != cfg.DATA.GRID_SIZE:
            raise ValueError('%s: GRID_SIZE %s, the network was trained at %s' % (p, c.DATA.GRID_SIZE, cfg.DATA.GRID_SIZE))
        out[c.TAG] = c
    return out


def make_parts(own, det):
    from pcseg.multitask import spunet_det
    from pcseg.multitask.seg_boxes import collate_boxes
    parts = train_seg.default_parts()
    parts.build_datasets = functools.partial(build_datasets, det, own.task)
    parts.collate = collate_boxes
    parts.build_model = functools.partial(build_model, det, own.task)
    parts.train_one_epoch = functools.partial(spunet_det.train_one_epoch, weight=float(det.WEIGHT), mode=det.GRADIENT,
                                              measure_every=int(det.MEASURE_EVERY))
    if own.task == 'det':
        parts.evaluate = spunet_det.no_evaluation

    def finish(model, cfg, names, device, output_dir, logger, run, workers, cone):
        score_all(det, score_cfgs(cfg, own.score), model, names, device, output_dir, logger, run, workers,
                  int(cfg.OPTIMIZATION.get('EVAL_BATCH_PER_GPU', 4)), cone)
    parts.finish = finish
    parts.tag = 'train_mtl_spunet'
    parts.config = {'TASK': own.task, 'DETECTION': {k: v for k, v in det.items() if k != 'ROW'}, 'SCORE': own.score}
    return parts


def eval_only(own, det, rest):
    import torch
    from pcdet.utils import common_utils
    from pcseg import engine
    from pcseg.class_map import build_class_map
    args = train_seg.parse_args(rest)
    if not (args.ckpt and args.out_dir):
        raise ValueError('--eval_only needs --ckpt and --out_dir')
    cfg = train_seg.load_cfg(args.cfg_file, args.set_cfgs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(out / 'log_score.txt')
    names, device = build_class_map(cfg.DATA.CLASS_MAP).names, torch.device('cuda')
    model = build_model(det, own.task, cfg, len(names)).to(device)
    logger.info('%s after %d epochs' % (args.ckpt, engine.load_checkpoint(args.ckpt, model) + 1))
    cone = cfg.get('EVAL', {}).get('CONE', None)
    score_all(det, score_cfgs(cfg, own.score), model, names, device, out, logger, None, args.workers or 8,
              int(cfg.OPTIMIZATION.get('EVAL_BATCH_PER_GPU', 4)),
              None if cone is None else (float(cone.FOV_DEG), float(cone.get('HEADING_DEG', 0.0))))


def main(argv=None):
    own, rest = parse_args(argv)
    det = load_detection(own.detection)
    if own.eval_only:
        return eval_only(own, det, rest)
    return train_seg.main(rest, make_parts(own, det))


if __name__ == '__main__':
    main()
