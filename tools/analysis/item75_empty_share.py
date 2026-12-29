"""Item 75 (experiments_md 20261003_05 §5 item 75; user 2026-11-29 「(a)と(b)を実施して」): does AdaBN's far residual on
nuScenes -> KITTI come from the share of EMPTY dense-BEV cells differing between source and target? Analysis rows (KITTI val
labels score only); both steps read only unlabelled clouds (source labels only through the source's training augmentation).

    python3 analysis/item75_empty_share.py shares --cfg_file CFG --ckpt CKPT --out SHARES.json [--frames 1000]
    python3 analysis/item75_empty_share.py adabn --cfg_file CFG --ckpt CKPT --share own|source --shares SHARES.json \
        --extra_tag T --eval_tag T [--run_name N]

(a) `shares`: the empty share (pcdet/utils/adabn_share.py: no active 3D-backbone site in the cell's column at the BEV input,
    resized to each BatchNorm2d's map) per map size and per range ring, over 1,000 strided frames of
    - `src_aug`: nuScenes train as the source's BatchNorm saw it in training (training=True, the config's augmentation);
    - `src_noaug`: nuScenes train, eval-mode view;
    - `tgt_train`: KITTI train, eval-mode view (what AdaBN reads);
    - `tgt_val`: KITTI val (the scored split; descriptive).
    Only the 3D backbone runs, so the weights do not matter (one checkpoint serves).
(b) `adabn`: AdaBN on 1,000 strided KITTI train frames (batch 4, as analysis/adabn_eval.py), every BatchNorm2d's batch
    statistics mixed at `own` (the batch's share: plain AdaBN, the identity) or `source` (each map size at src_aug's mean
    share), then KITTI val. Writes share_diag.json beside result.pkl.
Tests of the pieces: tests/test_adabn_share.py.
"""
import argparse
import copy
import datetime
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

RINGS = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, 70.4), (70.4, 1000.0)]


def _setup(cfg_file, set_cfgs=None):
    from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file
    cfg_from_yaml_file(cfg_file, cfg)
    cfg.TAG = Path(cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(cfg_file.split('/')[1:-1])
    if set_cfgs:
        cfg_from_list(set_cfgs, cfg)
    np.random.seed(1024)
    return cfg


def _model(cfg, ckpt, logger, test_set):
    from pcdet.models import build_network
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    model.load_params_from_file(filename=ckpt, logger=logger, to_cpu=False)
    return model.cuda()


def _strided(ds, frames, batch, workers):
    from torch.utils.data import DataLoader, Subset
    stride = max(1, len(ds) // frames)
    idx = list(range(0, len(ds), stride))[:frames]
    return DataLoader(Subset(ds, idx), batch_size=batch, shuffle=False, num_workers=workers, collate_fn=ds.collate_batch,
                      pin_memory=True), len(idx), len(ds), stride


def cmd_shares(args):
    from pcdet.datasets import __all__ as DATASETS
    from pcdet.datasets import build_dataloader
    from pcdet.utils import adabn_share, common_utils
    cfg = _setup(args.cfg_file)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(out.with_suffix('.log'), rank=0)
    ontology = cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None)
    test_set, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, batch_size=4,
                                      dist=False, workers=args.workers, logger=logger, training=False,
                                      model_ontology=ontology)
    model = _model(cfg, args.ckpt, logger, test_set)

    def split(block, which, training):
        b = copy.deepcopy(block)
        b.DATA_SPLIT['test'] = b.DATA_SPLIT[which]
        if 'INFO_PATH' in b:
            b.INFO_PATH['test'] = b.INFO_PATH[which]
        if training:
            b.DATA_SPLIT['train'], b.INFO_PATH['train'] = b.DATA_SPLIT[which], b.INFO_PATH[which]
        return DATASETS[b.DATASET](dataset_cfg=b, class_names=cfg.CLASS_NAMES, root_path=None, training=training,
                                   logger=logger, model_ontology=ontology)

    sets = {'src_aug': (cfg.DATA_CONFIG, 'train', True), 'src_noaug': (cfg.DATA_CONFIG, 'train', False),
            'tgt_train': (cfg.DATA_CONFIG_TAR, 'train', False), 'tgt_val': (cfg.DATA_CONFIG_TAR, 'test', False)}
    res = {}
    resolutions = None
    for name in ('tgt_train', 'src_aug', 'src_noaug', 'tgt_val'):
        block, which, training = sets[name]
        ds = split(block, which, training)
        loader, n, total, stride = _strided(ds, args.frames, 4, args.workers)
        if resolutions is None:
            sizes = adabn_share.bn2d_resolutions(model, next(iter(loader)))
            resolutions = sorted(set(sizes.values()))
            logger.info('[share] BatchNorm2d map sizes %s over %d layers' % (resolutions, len(sizes)))
        logger.info('[share] %s: %d of %d frames of %s (stride %d), training view %s'
                    % (name, n, total, block.DATASET, stride, training))
        r = adabn_share.measure_shares(model, loader, resolutions, block.POINT_CLOUD_RANGE, RINGS, logger)
        res[name] = dict(r, dataset=block.DATASET, split=block.DATA_SPLIT[which], training_view=training, frames=n,
                         of=total, stride=stride)
        logger.info('[share] %s: %s' % (name, json.dumps(r['resolutions'])))
    json.dump(dict(cfg_file=args.cfg_file, ckpt=args.ckpt, rings=RINGS, layer_sizes={k: list(v) for k, v in sizes.items()},
                   sets=res), open(out, 'w'), indent=1)
    logger.info('[share] wrote %s' % out)


def cmd_adabn(args):
    import wandb
    from eval_utils import eval_utils
    from pcdet.config import log_config_to_file
    from pcdet.datasets import build_dataloader
    from pcdet.utils import adabn_share, adabn_utils, common_utils
    cfg = _setup(args.cfg_file)
    epoch_id = ''.join(c for c in Path(args.ckpt).stem if c.isdigit()) or 'no_number'
    out_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag / 'eval' / f'epoch_{epoch_id}' / args.eval_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(out_dir / f'log_share_{datetime.datetime.now():%Y%m%d-%H%M%S}.txt', rank=0)
    share = 'own'
    if args.share == 'source':
        s = json.load(open(args.shares))['sets'][args.share_set]['resolutions']
        share = {tuple(int(v) for v in k.split('x')): float(d['mean']) for k, d in s.items()}
    wandb.init(config=vars(cfg), project='st3d', name=args.run_name, notes=common_utils.wandb_notes_with_job_id(),
               tags=common_utils.wandb_tags(cfg, 'adabn_eval', cfg_file=args.cfg_file))
    wandb.config.update({'adabn_share': dict(share=args.share, share_set=args.share_set, values=str(share),
                                             stats_frames=args.stats_frames, ckpt=args.ckpt)})
    for k, v in vars(args).items():
        logger.info(f'{k:16} {v}')
    log_config_to_file(cfg, logger=logger)
    ontology = cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None)
    test_set, test_loader, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES,
                                                batch_size=args.batch_size, dist=False, workers=args.workers,
                                                logger=logger, training=False, model_ontology=ontology)
    model = _model(cfg, args.ckpt, logger, test_set)
    loader = adabn_utils.train_split_stats_loader(cfg.DATA_CONFIG_TAR, cfg.CLASS_NAMES, ontology, args.stats_frames,
                                                  args.stats_batch, args.workers, logger)
    logger.info('[share] BatchNorm2d share: %s' % (share if share == 'own' else
                                                   {'%dx%d' % k: round(v, 4) for k, v in share.items()}))
    saved, diag = adabn_share.reestimate_bn_share(model, loader, share, logger)
    gap = adabn_utils.summarise_gap(adabn_utils.bn_gap(model, saved))
    json.dump(dict(share=args.share, values=None if share == 'own' else {'%dx%d' % k: v for k, v in share.items()},
                   layers=diag, gap=gap), open(out_dir / 'share_diag.json', 'w'), indent=1)
    eval_utils.eval_one_epoch(cfg, model, test_loader, epoch_id, logger, dist_test=False, result_dir=out_dir,
                              save_to_file=False, args=args)
    logger.info(f'[share] done: {out_dir}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('shares')
    a.add_argument('--cfg_file', required=True); a.add_argument('--ckpt', required=True); a.add_argument('--out', required=True)
    a.add_argument('--frames', type=int, default=1000); a.add_argument('--workers', type=int, default=4)
    b = sub.add_parser('adabn')
    b.add_argument('--cfg_file', required=True); b.add_argument('--ckpt', required=True)
    b.add_argument('--share', choices=['own', 'source'], required=True)
    b.add_argument('--shares', default=None); b.add_argument('--share_set', default='src_aug')
    b.add_argument('--stats_frames', type=int, default=1000); b.add_argument('--stats_batch', type=int, default=4)
    b.add_argument('--batch_size', type=int, default=6); b.add_argument('--workers', type=int, default=4)
    b.add_argument('--extra_tag', required=True); b.add_argument('--eval_tag', required=True)
    b.add_argument('--run_name', default=None)
    b.add_argument('--save_to_file', action='store_true')
    args = p.parse_args()
    if args.cmd == 'adabn' and args.share == 'source' and not args.shares:
        p.error('--share source needs --shares')
    cmd_shares(args) if args.cmd == 'shares' else cmd_adabn(args)


if __name__ == '__main__':
    main()
