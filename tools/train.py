import _init_path
import os
from pathlib import Path
import argparse
import copy
import datetime
import glob
import subprocess

import torch
import torch.nn as nn
import torch.distributed as dist
from test import repeat_eval_ckpt, get_all_configs, get_eval_configs

import wandb

from torchinfo import summary

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import assert_target_labels_are_not_used, build_dataloader, link_point_calibration
from pcdet.models.model_utils.dsnorm import DSNorm
from pcdet.models import build_network, model_fn_decorator
from pcdet.utils import common_utils
from train_utils.optimization import build_optimizer, build_scheduler
from train_utils.train_utils import train_model
from train_utils.train_st_utils import train_model_st, self_training_iters_per_epoch, student_is_teacher


def train_sampler_seed(args):
    """The seed for the training DistributedSampler: --seed with --ddp_sampler_seed, else None (seed 0)."""
    return args.seed if getattr(args, 'ddp_sampler_seed', False) else None


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for training')
    parser.add_argument('--batch_size', type=int, default=None, required=False, help='batch size for training')
    parser.add_argument('--epochs', type=int, default=None, required=False, help='number of epochs to train for')
    # default=None, not 4, so the yaml's OPTIMIZATION.NUM_WORKERS is actually used - same
    # pattern as --batch_size above, and for the same reason: a non-None argparse default
    # silently wins over the config and nobody notices (train.py's --batch_size carried a
    # default=16 for months that way, fixed in 5456291).
    parser.add_argument('--workers', type=int, default=None, help='dataloader workers per GPU; '
                        'default comes from OPTIMIZATION.NUM_WORKERS, else 4')
    parser.add_argument('--extra_tag', type=str, default='default', help='extra tag for this experiment')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint to start from')
    parser.add_argument('--pretrained_model', type=str, default=None, help='pretrained_model')
    parser.add_argument('--pretrained_model_teacher', type=str, default=None, help='pretrained_model for teacher model')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none')
    parser.add_argument('--tcp_port', type=int, default=18888, help='tcp port for distrbuted training')
    parser.add_argument('--sync_bn', action='store_true', default=False, help='whether to use sync bn')
    parser.add_argument('--fix_random_seed', action='store_true', default=False, help='')
    # The seed --fix_random_seed installs. 666 is what every run so far used, so a second seed of a
    # row means passing a different value here; omitting it reproduces the historical behaviour.
    parser.add_argument('--seed', type=int, default=666, help='seed used with --fix_random_seed')
    # Opt-in (absent = the historical behaviour): under DDP the training DistributedSampler orders
    # frames by its own seed (default 0) + epoch, so without this flag --seed never changes the frame
    # order or the rank split of a 2-GPU run. With it, the sampler gets --seed. One GPU is unaffected:
    # there the DataLoader already shuffles from the RNG --seed sets. experiments_md T05 item 40.
    parser.add_argument('--ddp_sampler_seed', action='store_true', default=False,
                        help='pass --seed to the training DistributedSampler (DDP frame order)')
    parser.add_argument('--ckpt_save_interval', type=int, default=1, help='number of training epochs')
    # Default falls back to LOCAL_RANK env var, not a hardcoded 0. Modern torch.distributed.launch
    # /torchrun (torch>=2.x) no longer passes --local_rank to the child process: by default it
    # passes --local-rank (hyphen), which this argparse does not recognize (argparse does not
    # treat --local_rank/--local-rank as aliases) and the whole launch fails with "unrecognized
    # arguments"; with --use-env it passes NEITHER and only sets the LOCAL_RANK env var, which the
    # old default of 0 ignored - every process then defaulted to local_rank=0 and collided in
    # init_dist_pytorch's `dist.init_process_group(rank=local_rank, ...)` (rank 0 claimed twice,
    # world_size mismatch). This default lets --use-env work without every process racing to be
    # rank 0; explicit --local_rank N on the command line still overrides it as before. Found
    # 2026-09-22 validating multi-GPU DDP for the da-ieee-access throughput profiling - no DDP job
    # in this repo appears to have run successfully against this torch version before.
    parser.add_argument('--local_rank', type=int, default=int(os.environ.get('LOCAL_RANK', 0)),
                        help='local rank for distributed training')
    # Above every NUM_EPOCHS, so that no epoch is deleted from local disk: W&B holds only the last one (--wandb_upload_all_ckpts).
    parser.add_argument('--max_ckpt_save_num', type=int, default=1000, help='max number of saved checkpoint')
    parser.add_argument('--wandb_upload_all_ckpts', action='store_true', default=False,
                        help='upload every epoch to W&B; by default only the last one, the others stay on local disk')
    parser.add_argument('--merge_all_iters_to_one_epoch', action='store_true', default=False, help='')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='set extra config keys if needed')

    parser.add_argument('--max_waiting_mins', type=int, default=0, help='max waiting minutes')
    parser.add_argument('--start_epoch', type=int, default=0, help='')
    parser.add_argument('--save_to_file', action='store_true', default=False, help='')
    parser.add_argument('--eval_fov_only', action='store_true', default=False, help='')
    parser.add_argument('--eval_src', action='store_true', default=False, help='')
    # default=None so OPTIMIZATION.NUM_EPOCHS_TO_EVAL is reachable; 100 if neither is set,
    # which preserves the historical behaviour for every config that does not declare it.
    parser.add_argument('--num_epochs_to_eval', type=int, default=None,
                        help='how many trailing checkpoints to evaluate; default comes from '
                             'OPTIMIZATION.NUM_EPOCHS_TO_EVAL, else 100')
    parser.add_argument('--run_name', type=str, default=None, help='run name for wandb')
    parser.add_argument('--use_subset', action='store_true', help='use subset of data for quick test')
    parser.add_argument('--no_shuffle', action='store_true',
                        help='disable training-set shuffling. Only for A/B-ing the 2026-09-21 '
                             'shuffle fix against runs made while it was broken - see '
                             'experiments_md/20260921_03_dataloader_shuffle_disabled_in_training.md. '
                             'Not for normal training.')

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])  # remove 'cfgs' and 'xxxx.yaml'

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    if args.launcher == 'none':
        dist_train = False
        total_gpus = 1
    else:
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_train = True

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0, 'Batch size should match the number of gpus'
        args.batch_size = args.batch_size // total_gpus

    args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS if args.epochs is None else args.epochs

    # Per-source, because the right value depends on whether that source's loader actually
    # stalls the GPU - measured in experiments_md/20260922_06. Absent key keeps the old 4.
    if args.workers is None:
        args.workers = cfg.get('OPTIMIZATION', {}).get('NUM_WORKERS', 4)

    # Evaluation is NOT free: one evaluation costs about as much as one KITTI training epoch
    # (299.5 s vs 300.2 s, job 25730), and over half of that is single-threaded AP
    # computation on rank 0. At the historical default of 100 that is ~12 h per long run.
    # See experiments_md/20260922_06 section 4d.
    if args.num_epochs_to_eval is None:
        args.num_epochs_to_eval = cfg.get('OPTIMIZATION', {}).get('NUM_EPOCHS_TO_EVAL', 100)

    if args.fix_random_seed:
        common_utils.set_random_seed(args.seed)

    if cfg.LOCAL_RANK == 0:
        wandb.init(config=vars(cfg), project="st3d", name=args.run_name, dir="/storage", settings=common_utils.wandb_ckpt_settings(args.epochs, args.ckpt_save_interval, args.wandb_upload_all_ckpts), notes=common_utils.wandb_notes_with_job_id(), tags=common_utils.wandb_tags(cfg, 'train'))
        wandb.config.update(common_utils.wandb_launch_config(total_gpus, args.batch_size))
        print("W&B run directory:", wandb.run.dir)

    # Share wandb output dir across all ranks so every process uses the same paths.
    if dist_train:
        object_list = [wandb.run.dir if cfg.LOCAL_RANK == 0 else None]
        dist.broadcast_object_list(object_list, src=0)
        output_dir = Path(object_list[0])
    else:
        output_dir = Path(wandb.run.dir)

    ckpt_dir = output_dir / 'ckpt'
    ps_label_dir = output_dir / 'ps_label'
    ps_label_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / ('log_train_%s.txt' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # log to file
    logger.info('**********************Start logging**********************')
    gpu_list = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ.keys() else 'ALL'
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)

    if dist_train:
        logger.info('total_batch_size: %d' % (total_gpus * args.batch_size))
    # The GLOBAL batch is derived (per-GPU x GPU count) and appears in no config file and in no
    # argparse value, so it is the one number a reader cannot check anywhere else - and getting it
    # wrong is silent. Launching the da-ieee-access family on 2 GPUs without `--batch_size 6` gives
    # a global batch of 12 and half the optimizer steps, with no error. Log it, and the step count
    # it implies, so a wrong recipe is visible in the first screen of every job log.
    logger.info('global batch size: %d (%d per GPU x %d GPU%s)'
                % (total_gpus * args.batch_size, args.batch_size, total_gpus,
                   '' if total_gpus == 1 else 's'))
    if cfg.OPTIMIZATION.get('GRAD_ACCUM_STEPS', 1) > 1:
        logger.info('GRAD_ACCUM_STEPS %d: %d frames per weight update' % (
            cfg.OPTIMIZATION.GRAD_ACCUM_STEPS, total_gpus * args.batch_size * cfg.OPTIMIZATION.GRAD_ACCUM_STEPS))
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)
    if cfg.LOCAL_RANK == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))

    # -----------------------create dataloaders---------------------------
    if cfg.get('DATA_CONFIG', None):
        data_configs = {'DATA_CONFIG': cfg.DATA_CONFIG}
    elif cfg.get('DATA_CONFIGS', None):
        data_configs = cfg.DATA_CONFIGS
    else:
        assert False, "Eigher DATA_CONFIG or DATA_CONFIGS should be defined"
    source_datasets = list()
    source_class_names = cfg.CLASS_NAMES
    if cfg.get('SELF_TRAIN', None) and cfg.SELF_TRAIN.get('MODEL_TEACHER', None):
        teacher_class_names = cfg.SELF_TRAIN.MODEL_TEACHER.get('CLASS_NAMES', None)
        if teacher_class_names is not None:
            source_class_names = copy.deepcopy(teacher_class_names)

    # Drop the source's ontology remap ONLY for a head_per_dataset teacher, whose class names are
    # already prefixed and must not be cross-mapped. The condition used to be "MODEL_TEACHER.ONTOLOGY
    # is set at all", which is not what the comment said and not what was meant.
    #
    # What that cost: with a teacher ONTOLOGY of 'kitti', the SOURCE was built with
    # model_ontology=None, so map_ontology_dataset_to_model was None, so Lyft's gt_names stayed
    # lowercase ('car', 'pedestrian') - and keep_arrays_by_name() in prepare_data then dropped
    # every box, because CLASS_NAMES are ['Car', 'Pedestrian', 'Cyclist']. Measured on the real
    # config: model_ontology='kitti' gives 51/6/28/10 boxes in the first sampled frames,
    # model_ontology=None gives 0/0/0/0.
    #
    # So the source contributed NO ground truth at all: the source detection loss had no positives
    # for the whole run, and the foreground calibration reported an empty source channel (job
    # 25941/25943, "NO boxes in any sampled frame", frames_used=1000, boxes_seen=0). The empty
    # channel was the visible symptom; the missing source supervision was the actual damage.
    source_model_ontology = cfg.get('ONTOLOGY', None)
    if cfg.get('SELF_TRAIN', None):
        teacher_cfg = cfg.SELF_TRAIN.get('MODEL_TEACHER', None)
        if teacher_cfg is not None and teacher_cfg.get('ONTOLOGY', None) == 'head_per_dataset':
            source_model_ontology = None
    for data_config in data_configs.values():
        source_set, source_loader, source_sampler = build_dataloader(
            dataset_cfg=data_config,
            class_names=source_class_names,
            batch_size=args.batch_size,
            dist=dist_train, workers=args.workers,
            logger=logger,
            training=True,
            merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
            total_epochs=args.epochs,
            model_ontology=source_model_ontology,
            use_subset=args.use_subset,
            force_no_shuffle=args.no_shuffle,
            sampler_seed=train_sampler_seed(args)
        )
        dataset = dict(dataset_class=source_set, loader=source_loader, sampler=source_sampler)
        source_datasets.append(dataset)

    # A DA target must never contribute its REAL labels. Checked here, before a
    # loader exists, so a misconfigured run dies in seconds rather than minutes.
    assert_target_labels_are_not_used(cfg, bool(cfg.get('SELF_TRAIN', None)), logger)
    if cfg.get('SELF_TRAIN', None):
        target_set, target_loader, target_sampler = build_dataloader(
            cfg.DATA_CONFIG_TAR, cfg.CLASS_NAMES, args.batch_size,
            dist_train, workers=args.workers, logger=logger, training=True,
            model_ontology=cfg.get('ONTOLOGY', None),
            use_subset=args.use_subset,
            force_no_shuffle=args.no_shuffle,
            sampler_seed=train_sampler_seed(args)
        )
    else:
        target_set = target_loader = target_sampler = None

    # log datasets
    for index, source in enumerate(source_datasets):
        logger.info('source dataset %d: %s', index, source['dataset_class'].__class__.__name__)
    if target_set is not None:
        logger.info('target dataset: %s', target_set.__class__.__name__)

    # Density correction, measured from the datasets actually being trained on. adaptive_train.py
    # has the same hook; without one here a source-only config that lists sample_points_hist_based
    # would run it with no histograms installed, and the processor early-returns - a silent no-op
    # that makes the corrected run identical to the uncorrected one with nothing to show for it.
    # Read per SOURCE config, not from cfg.DATA_CONFIG: a multi-source run declares DATA_CONFIGS
    # instead and has no DATA_CONFIG at all, so reaching for it would raise AttributeError before
    # training starts. Each source also gets its own histogram against the shared target, which is
    # the point - two Lyft platforms are different sensors and want different rates.
    wants_foreground = any(dc.get('HIST_DIST_FOREGROUND_FROM_PSEUDO_LABELS', False)
                          for dc in data_configs.values())
    if any(dc.get('HIST_DIST_ON_THE_FLY', False) for dc in data_configs.values()):
        # The foreground channel comes from the TARGET's pseudo-labels, so it can only be measured
        # once a pseudo-label pass has run. That happens in train_st_utils.train_model_st, which
        # THIS file dispatches to - so the requirement is a SELF_TRAIN config, not a different
        # entry point. (The message here used to say adaptive_train.py; that file has no
        # SELF_TRAIN handling at all, and following it cost job 25930.)
        # The cone restriction exists for the whole-cloud histograms only. The foreground channel
        # is points PER BOX and already excludes empty boxes, but its background channel is still
        # pooled over azimuth - refuse rather than silently measure half the pair in a cone.
        assert not (wants_foreground and any(dc.get('HIST_DIST_FOV_DEGREE', None) is not None
                                             for dc in data_configs.values())), \
            'HIST_DIST_FOV_DEGREE is implemented for the global correction only, not foreground.'
        assert not wants_foreground or cfg.get('SELF_TRAIN', None), \
            ('HIST_DIST_FOREGROUND_FROM_PSEUDO_LABELS needs the target foreground channel, which '
             'comes from pseudo-labels, so it requires a SELF_TRAIN block. This config has none, '
             'so there would be no pseudo-labels to measure.')
        if wants_foreground:
            # Do NOT install the global correction here. link_foreground_calibration installs the
            # whole-cloud pair itself, and it measures the SOURCE while doing so - if the source
            # were already being corrected, that measurement would read points the correction had
            # thinned and compound the rate on every pass, which the function's own docstring
            # warns about. Leave the source uncorrected until train_model_st installs both.
            logger.info('foreground-aware correction requested: deferring calibration to the '
                        'first pseudo-label pass (train_model_st)')
        # A measurement-only view of the target: only its point clouds are read, and eval mode
        # avoids requiring labels the UDA setup does not have. Always a fresh view, never
        # target_set: under SELF_TRAIN that is the TRAINING target (USE_PSEUDO_LABEL, augmented),
        # so dataset[i] would call fill_pseudo_labels before any pseudo-label pass has run and
        # raise, and would measure augmented clouds besides. No SELF_TRAIN run had ever used the
        # GLOBAL correction before the da-ieee-access-tier1 ST3D+global control, so this was latent.
        # Which target SPLIT that view reads is DATA_CONFIG_TAR.HIST_DIST_TARGET_SPLIT: eval mode
        # reads the config's 'test' split, which is the EVALUATION set, so the historical default
        # measured the correction's target on the frames later scored (no labels, but transductive).
        # Since 2026-09-30 the default is 'train'; 'test' reproduces an earlier row. See
        # calibration_target_config for the measured impact.
        calib_target = None
        if not wants_foreground:
            # Imported HERE, not at module level: DDP DataLoader workers are spawned and re-run this
            # file's module-level code from the LIVE checkout while resolving pcdet to the job's
            # frozen snapshot, so a new module-level import from pcdet kills every running job's
            # evaluation (job 26696, 2026-09-30). Keep new pcdet imports in train.py function-local.
            from pcdet.datasets.point_calibration import calibration_target_config
            calib_cfg, calib_split = calibration_target_config(cfg.DATA_CONFIG_TAR)
            calib_target, _, _ = build_dataloader(
                dataset_cfg=calib_cfg, class_names=cfg.CLASS_NAMES, batch_size=1,
                dist=False, workers=0, logger=logger, training=False,
                model_ontology=cfg.get('ONTOLOGY', None))
            logger.info('point calibration: target measured on its %s split (%d frames)%s'
                        % (calib_split, len(calib_target),
                           '' if calib_split == 'train' else
                           ' - the EVALUATION split (transductive); the default is train'))
        for dc, source in zip(data_configs.values(), source_datasets):
            if wants_foreground or not dc.get('HIST_DIST_ON_THE_FLY', False):
                continue
            # A fixed point budget (sample_points) listed after the correction would be what the histograms
            # measure - both sides at the budget - unless the measurement removes it (point_calibration._point_budget_off).
            from pcdet.datasets.point_calibration import point_budget_after_correction
            assert not point_budget_after_correction(dc.get('DATA_PROCESSOR', [])) \
                or dc.get('HIST_DIST_BEFORE_POINT_BUDGET', False), \
                ('sample_points is listed after sample_points_hist_based: set DATA_CONFIG.HIST_DIST_BEFORE_POINT_BUDGET: '
                 'True so the histograms measure the sensors, not the fixed point budget.')
            # The target view unless HIST_DIST_REFERENCE_CFG names another training arm; HIST_DIST_IN_GRID counts inside
            # the voxel grid only (point_calibration.calibration_reference). Both absent: exactly as before.
            from pcdet.datasets.point_calibration import calibration_reference
            reference, pc_range = calibration_reference(dc, source['dataset_class'], calib_target, logger=logger)
            link_point_calibration(
                source['dataset_class'], reference,
                num_frames=dc.get('HIST_DIST_FRAMES', 1000),
                num_bins=dc.get('HIST_DIST_BINS', 50),
                max_dist=dc.get('HIST_DIST_MAX_DIST', 75.0),
                logger=logger,
                fov_degree=dc.get('HIST_DIST_FOV_DEGREE', None),
                fov_heading=dc.get('HIST_DIST_FOV_HEADING', 0.0),
                skip_point_budget=dc.get('HIST_DIST_BEFORE_POINT_BUDGET', False),
                pc_range=pc_range)

    # A correction listed in the pipeline but never given histograms is a no-op that looks like a
    # run. Say so rather than letting the result be quietly identical to the uncorrected arm.
    for dc, source in zip(data_configs.values(), source_datasets):
        proc = source['dataset_class'].data_processor
        if any(p.get('NAME') == 'sample_points_hist_based'
               for p in dc.get('DATA_PROCESSOR', [])) and proc.hist_dist_src is None:
            logger.warning('sample_points_hist_based is configured but no histograms were '
                           'installed - the correction will NOT run. Set '
                           'DATA_CONFIG.HIST_DIST_ON_THE_FLY: True.')

    # -----------------------config validity---------------------------
    miss_spelled_configs = ['BACKWORD_TOGETHER']
    for miss_spelled_config in miss_spelled_configs:
        assert cfg.get(miss_spelled_config, None) is None, "{} is miss-spelled.".format(miss_spelled_config)
        if cfg.get('SELF_TRAIN', None):
            assert cfg.SELF_TRAIN.get(miss_spelled_config, None) is None, "SELF_TRAIN.{} is miss-spelled.".format(miss_spelled_config)
            assert cfg.SELF_TRAIN.SRC.get(miss_spelled_config, None) is None, "SELF_TRAIN.SRC.{} is miss-spelled.".format(miss_spelled_config)
            assert cfg.SELF_TRAIN.TAR.get(miss_spelled_config, None) is None, "SELF_TRAIN.TAR.{} is miss-spelled.".format(miss_spelled_config)

    # -----------------------create networks---------------------------
    for source_dataset in source_datasets:
        model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES),
                              dataset=target_set if cfg.get('SELF_TRAIN', None) else source_dataset['dataset_class'])
        if cfg.get('SELF_TRAIN', None) and student_is_teacher(cfg.SELF_TRAIN):
            # The student is its own teacher: train_model_st aliases model_teacher to model when
            # None is passed, and regenerates pseudo-labels from it every interval. A checkpoint
            # given as --pretrained_model_teacher would silently be ignored, so refuse it.
            assert args.pretrained_model_teacher is None, (
                'SELF_TRAIN.TEACHER_IS_STUDENT is set: the student generates its own pseudo-labels, '
                'so --pretrained_model_teacher has no model to load into. Pass the starting '
                'checkpoint as --pretrained_model only.')
            assert args.pretrained_model is not None, (
                'SELF_TRAIN.TEACHER_IS_STUDENT needs --pretrained_model: the first pseudo-label pass '
                'is generated by the student as initialised, and a random one labels nothing.')
            logger.info('self-training: TEACHER_IS_STUDENT - no separate teacher; pseudo-labels (and '
                        'the foreground channel, if on) are regenerated from the student every '
                        'UPDATE_PSEUDO_LABEL_INTERVAL')
            model_teacher = None
        elif cfg.get('SELF_TRAIN', None) and cfg.SELF_TRAIN.get('MODEL_TEACHER', None):
            model_teacher = build_network(model_cfg=cfg.SELF_TRAIN.MODEL_TEACHER, num_class=len(source_class_names),
                            dataset=source_dataset['dataset_class'])
        elif cfg.get('DISTILL', None):
            # LiDAR Distillation's teacher is the SAME architecture trained at a higher beam count -
            # the imitation loss compares BEV feature maps cell by cell and channel by channel, so a
            # different backbone would not even produce comparable tensors. Hence cfg.MODEL, not a
            # separate MODEL_TEACHER block: there is nothing for such a block to legitimately vary,
            # and offering one would only let the two drift apart.
            model_teacher = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES),
                            dataset=source_dataset['dataset_class'])
        else:
            model_teacher = None
        break

    if cfg.MODEL.get('RANGE_BN', None):
        # experiments_md 20261003_05 §5 item 60 (ANALYSIS): installed by build_network; per-range batch statistics are
        # per process, so single GPU and no SyncBN.
        assert not dist_train and not args.sync_bn, 'RANGE_BN: single GPU, no SyncBN'
        logger.info('RANGE_BN: %d BatchNorm layers normalize per range, knots %s, thin %s, affine per knot %s', model.n_range_bn,
                    list(cfg.MODEL.RANGE_BN.KNOTS), cfg.MODEL.RANGE_BN.get('THIN', 32),
                    bool(cfg.MODEL.RANGE_BN.get('AFFINE_PER_KNOT', False)))
    if args.sync_bn:
        # 2-GPU rows use SyncBatchNorm (user 2026-11-28; experiments_md 20261003_14 §3). Refused where it would silently
        # break another normalization path (pcdet/utils/norm_flags.py), e.g. DSNorm, which the elif below would skip.
        from pcdet.utils.norm_flags import sync_bn_conflicts
        bad = sync_bn_conflicts(cfg)
        if bad:
            raise ValueError('--sync_bn conflicts with: %s' % '; '.join(bad))
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if model_teacher is not None:
            model_teacher = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model_teacher)
        logger.info('sync_bn: %d BatchNorm layers converted to SyncBatchNorm (%d ranks)%s',
                    sum(isinstance(m, torch.nn.SyncBatchNorm) for m in model.modules()),
                    total_gpus if dist_train else 1,
                    '' if dist_train else '; NOT distributed, so it acts as plain BatchNorm')
    elif cfg.get('SELF_TRAIN', None) and cfg.SELF_TRAIN.get('DSNORM', None):
        model = DSNorm.convert_dsnorm(model)
        if model_teacher is not None:
            model_teacher = DSNorm.convert_dsnorm(model_teacher)
    # uplaod to GPU
    model.cuda()
    if model_teacher is not None:
        model_teacher.cuda()

    # if cfg.LOCAL_RANK == 0:
    #     wandb.watch(model, log_freq=100)

    # log networks
    logger.info('****** model: %s ******', model.__class__.__name__)
    logger.info(model)
    if model_teacher is not None:
        logger.info('****** model_teacher: %s ******', model_teacher.__class__.__name__)
        logger.info(model_teacher)

    # -----------------------create optimizer---------------------------
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)

    # -----------------------load pretrained model if specified---------------------------
    if args.pretrained_model is not None:
        model.load_params_from_file(filename=args.pretrained_model, to_cpu=dist_train, logger=logger)
        logger.info('pretrained_model %s is loaded to model %s', args.pretrained_model, model.__class__.__name__)
    if cfg.get('SELF_TRAIN', None) and cfg.SELF_TRAIN.get('MODEL_ADABN', None):
        # experiments_md 20261003_05 §5 item 126 (absent = unchanged): a DSNorm student that labels for itself starts with
        # its TARGET statistics re-estimated on the target's TRAIN clouds (AdaBN), its source statistics as stored, before
        # DDP and the first pseudo-label pass. Function-local import (DDP workers re-run this module).
        from pcdet.utils.adabn_utils import apply_model_adabn
        apply_model_adabn(model, cfg, model_teacher is not None, args.ckpt is not None, logger, workers=args.workers,
                          rank=cfg.LOCAL_RANK)
    # MODEL.RANGE_AFFINE_BN and OPTIMIZATION.TRAIN_ONLY_BN (ANALYSIS, experiments_md 20261003_05 §5 item 58; absent = unchanged):
    # a per-range modulation after every BatchNorm, and training of the normalization layers only. Both act after the
    # pretrained weights are loaded; the optimizer is rebuilt over the trainable modules only (pcdet/utils/bn_only.py).
    if cfg.MODEL.get('RANGE_AFFINE_BN', None):
        assert not dist_train, 'RANGE_AFFINE_BN: single GPU only'
        from pcdet.utils.adabn_range import install_range_affine
        n_wrapped = install_range_affine(model, cfg.MODEL.RANGE_AFFINE_BN.KNOTS, cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
        logger.info('RANGE_AFFINE_BN: %d BatchNorm layers wrapped with a per-range affine, knots %s',
                    n_wrapped, list(cfg.MODEL.RANGE_AFFINE_BN.KNOTS))
    if cfg.OPTIMIZATION.get('TRAIN_ONLY_BN', False):
        assert args.ckpt is None, 'TRAIN_ONLY_BN: resuming with --ckpt is not supported'
        from pcdet.utils.adabn_range import RangeAffine
        from pcdet.utils.bn_only import freeze_all_but_bn
        trainable, n_train, n_frozen = freeze_all_but_bn(model, keep_types=(RangeAffine,))
        optimizer = build_optimizer(trainable, cfg.OPTIMIZATION)
        logger.info('TRAIN_ONLY_BN: %d parameter tensors train (BatchNorm affine%s), %d frozen; optimizer rebuilt over them',
                    n_train, ' + per-range affine' if cfg.MODEL.get('RANGE_AFFINE_BN', None) else '', n_frozen)
    if cfg.MODEL.get('RANGE_BN', None):
        # experiments_md 20261003_05 §5 item 71: every trainable parameter, the per-knot gamma / beta included, must be in the
        # optimizer (build_optimizer's layer groups take leaf modules only).
        from pcdet.models.model_utils.range_bn import optimizer_coverage
        n_opt, missing = optimizer_coverage(model, optimizer)
        assert not missing, 'RANGE_BN: %d trainable parameters are not in the optimizer: %s' % (len(missing), missing[:4])
        logger.info('RANGE_BN: all %d trainable parameter tensors are in the optimizer', n_opt)
    if args.pretrained_model_teacher is not None and model_teacher is not None:
        model_teacher.load_params_from_file(filename=args.pretrained_model_teacher, to_cpu=dist_train, logger=logger)
        logger.info('pretrained_model_teacher %s is loaded to model_teacher %s', args.pretrained_model_teacher,
                    model_teacher.__class__.__name__)
        if cfg.get('SELF_TRAIN', None) and cfg.SELF_TRAIN.get('TEACHER_ADABN', None):
            # Re-estimate the frozen teacher's BatchNorm statistics on the target's TRAIN clouds (no
            # labels, weights untouched) before it generates anything: pseudo-labels, and everything
            # derived from them, come from the BN-adapted teacher (experiments_md/20261004_01).
            # Function-local import: a module-level pcdet import here is re-run by spawned DDP
            # workers against the job's frozen snapshot (memory gotcha, job 26696).
            from pcdet.utils.adabn_utils import adapt_teacher
            adapt_teacher(model_teacher, cfg, cfg.CLASS_NAMES, cfg.get('ONTOLOGY', None), logger,
                          workers=args.workers)
    elif cfg.get('SELF_TRAIN', None) and cfg.SELF_TRAIN.get('TEACHER_ADABN', None):
        raise ValueError('SELF_TRAIN.TEACHER_ADABN needs a separate frozen teacher loaded with '
                         '--pretrained_model_teacher; there is none to adapt.')

    # -----------------------load checkpoint if specified---------------------------
    start_epoch = it = 0
    last_epoch = -1
    if args.ckpt is not None:
        it, start_epoch = model.load_params_with_optimizer(args.ckpt, to_cpu=dist_train, optimizer=optimizer, logger=logger)
        last_epoch = start_epoch + 1
    # TODO: Delete this block once we confirm that we don't need to load from checkpoint in the local folder.
    # else:
    #     ckpt_list = glob.glob(str(ckpt_dir / '*checkpoint_epoch_*.pth'))
    #     if len(ckpt_list) > 0:
    #         ckpt_list.sort(key=os.path.getmtime)
    #         it, start_epoch = model.load_params_with_optimizer(
    #             ckpt_list[-1], to_cpu=dist_train, optimizer=optimizer, logger=logger
    #         )
    #         last_epoch = start_epoch + 1

    # -----------------------configure networks---------------------------
    # configurte distributed run
    model.train()  # before wrap to DistributedDataParallel to support fixed some parameters
    if model_teacher is not None:
        model_teacher.eval() # model_teacher should not be updated
    if dist_train:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[cfg.LOCAL_RANK % torch.cuda.device_count()])
        if model_teacher is not None:
            model_teacher = nn.parallel.DistributedDataParallel(
                model_teacher, device_ids=[cfg.LOCAL_RANK % torch.cuda.device_count()],
                find_unused_parameters=True
            )

    # -----------------------create scheduler---------------------------
    def total_iters_each_epoch_per_dataloader(dataloader, merge_all_iter_to_one_epoch, epochs):
        return len(dataloader) if not merge_all_iter_to_one_epoch else len(dataloader) // epochs

    if cfg.get('SELF_TRAIN', None):
        # The SAME rule train_model_st runs the loop by (SELF_TRAIN.EPOCH_FOLLOWS). Sizing the plan
        # from the target loader alone, as this did until 2026-09-29, cut every source-following
        # row's OneCycle anneal at 45% - see self_training_iters_per_epoch.
        total_iters_each_epoch, epoch_follows = self_training_iters_per_epoch(
            cfg.SELF_TRAIN, [d['loader'] for d in source_datasets], target_loader,
            args.merge_all_iters_to_one_epoch, args.epochs)
        logger.info('scheduler sized for %d iterations per epoch x %d epochs = %d steps '
                    '(epoch follows %s)' % (total_iters_each_epoch, args.epochs,
                                            total_iters_each_epoch * args.epochs, epoch_follows))
    else:
        iters_each_epoch_list = list()
        for source_dataset in source_datasets:
            iters_each_epoch = total_iters_each_epoch_per_dataloader(source_dataset['loader'],
                                                                     args.merge_all_iters_to_one_epoch,
                                                                     args.epochs)
            iters_each_epoch_list.append(iters_each_epoch)

        # No upsampling.
        total_iters_each_epoch = sum(iters_each_epoch_list)
        # Upsample smaller dataset.
        # total_iters_each_epoch = max(iters_each_epoch_list)*len(iters_each_epoch_list)

    lr_scheduler, lr_warmup_scheduler = build_scheduler(
        optimizer, total_iters_each_epoch=total_iters_each_epoch, total_epochs=args.epochs,
        last_epoch=last_epoch, optim_cfg=cfg.OPTIMIZATION
    )

    # select proper trainer
    train_func = train_model_st if cfg.get('SELF_TRAIN', None) else train_model

    # Passed only when asked for, because train_model_st does not take it - a distillation run and a
    # self-training run are different trainers, and DISTILL is refused alongside SELF_TRAIN below.
    train_func_kwargs = {}
    if cfg.get('SELF_TRAIN', None) and args.ckpt is not None:
        train_func_kwargs['resume_ckpt'] = args.ckpt   # its run holds the pseudo-labels (resume_pseudo_labels)
    if cfg.get('DISTILL', None):
        assert not cfg.get('SELF_TRAIN', None), (
            'DISTILL and SELF_TRAIN cannot both be set: they need different trainers, and the '
            'reference implementation composes them by STAGES (distil first, then self-train from '
            'the resulting checkpoint via --pretrained_model), not in one run.')
        assert args.pretrained_model_teacher is not None, (
            'DISTILL needs --pretrained_model_teacher: the higher-beam checkpoint this student '
            'imitates. Without it the teacher would be randomly initialised and the imitation loss '
            'would pull the student towards noise.')
        assert not any((dc.get('BEAM_DISTILL', None) or {}).get('STUDENT_ONLY', False) for dc in data_configs.values()), (
            'BEAM_DISTILL.STUDENT_ONLY yields the student cloud alone (the data-only control); DISTILL needs the '
            '(student, teacher) pairs. Drop one of them.')
        train_func_kwargs['distill_cfg'] = cfg.DISTILL

    # -----------------------start training---------------------------
    logger.info('**********************Start training %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    source_loaders = [dataset['loader'] for dataset in source_datasets]
    source_samplers = [dataset['sampler'] for dataset in source_datasets]
    train_func(
        model,
        model_teacher,
        optimizer,
        source_loaders,
        target_loader,
        model_func=model_fn_decorator(),
        lr_scheduler=lr_scheduler,
        optim_cfg=cfg.OPTIMIZATION,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        start_iter=it,
        rank=cfg.LOCAL_RANK,
        tb_log=None,
        ckpt_save_dir=ckpt_dir,
        ps_label_dir=ps_label_dir,
        source_samplers=source_samplers,
        target_sampler=target_sampler,
        lr_warmup_scheduler=lr_warmup_scheduler,
        ckpt_save_interval=args.ckpt_save_interval,
        max_ckpt_save_num=args.max_ckpt_save_num,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        logger=logger,
        ema_model=None,
        **train_func_kwargs
    )

    # Ensure all ranks finished training before starting evaluation.
    if dist_train:
        dist.barrier()

    logger.info('**********************End training %s/%s(%s)**********************\n\n\n'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    logger.info('**********************Start evaluation %s/%s(%s)**********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    if args.eval_fov_only:
        cfg.DATA_CONFIG_TAR.FOV_POINTS_ONLY = True

    test_data_configs = get_eval_configs(cfg)
    test_datasets = list()
   # load ontology for eval. This is necessary to evaluate multihead model with remapping.
    model_ontology_eval = cfg.get('EVAL_ONTOLOGY', None)
    if model_ontology_eval is None:
        model_ontology_eval = cfg.get('ONTOLOGY', None)
    for test_data_config in test_data_configs.values():
        test_set, test_loader, test_sampler = build_dataloader(
            dataset_cfg=test_data_config,
            class_names=cfg.CLASS_NAMES,
            batch_size=min(args.batch_size, 10),
            dist=dist_train, workers=args.workers,
            logger=logger, training=False,
            model_ontology=model_ontology_eval,
        )
        test_dataset = dict(dataset_class=test_set, loader=test_loader, sampler=test_sampler)
        test_datasets.append(test_dataset)

    eval_output_dir = output_dir / 'eval' / 'eval_with_train'
    eval_output_dir.mkdir(parents=True, exist_ok=True)
    # Only evaluate the last args.num_epochs_to_eval epochs
    args.start_epoch = max(args.epochs - args.num_epochs_to_eval, 0)

    test_loaders = [dataset['loader'] for dataset in test_datasets]

    repeat_eval_ckpt(
        model.module if dist_train else model,
        test_loaders, args, eval_output_dir, logger, ckpt_dir,
        dist_test=dist_train
    )
    logger.info('**********************End evaluation %s/%s(%s)**********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


if __name__ == '__main__':
    main()
