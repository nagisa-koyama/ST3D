import logging
import os
import pickle
import random
import shutil
import subprocess
import copy

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def check_numpy_to_torch(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float(), True
    if isinstance(x, np.float64) or isinstance(x, np.float32):
        return torch.tensor([x]).float(), True
    return x, False


def limit_period(val, offset=0.5, period=np.pi):
    val, is_numpy = check_numpy_to_torch(val)
    ans = val - torch.floor(val / period + offset) * period
    return ans.numpy() if is_numpy else ans


def drop_info_with_name(info, name):
    ret_info = {}
    keep_indices = [i for i, x in enumerate(info['name']) if x != name]
    for key in info.keys():
        ret_info[key] = info[key][keep_indices]
    return ret_info


def rotate_points_along_z(points, angle):
    """
    Args:
        points: (B, N, 3 + C)
        angle: (B), angle along z-axis, angle increases x ==> y
    Returns:

    """
    points, is_numpy = check_numpy_to_torch(points)
    angle, _ = check_numpy_to_torch(angle)

    cosa = torch.cos(angle)
    sina = torch.sin(angle)
    zeros = angle.new_zeros(points.shape[0])
    ones = angle.new_ones(points.shape[0])
    rot_matrix = torch.stack((
        cosa,  sina, zeros,
        -sina, cosa, zeros,
        zeros, zeros, ones
    ), dim=1).view(-1, 3, 3)
    # Build the matrix in the POINTS' dtype rather than forcing float32. `check_numpy_to_torch`
    # casts a numpy array to float32 but passes a tensor through untouched, so `points` keeps
    # whatever dtype the caller handed in - and an unconditional .float() here made a float64
    # tensor fail in matmul with "expected scalar type Double but found Float", while the same
    # data as a numpy array worked. The matrix's own dtype comes from `angle`, which need not
    # match `points`, so it is converted rather than constructed. Non-float points (never passed
    # today) keep the previous float32 behaviour.
    rot_matrix = rot_matrix.to(points.dtype if points.is_floating_point() else torch.float32)
    points_rot = torch.matmul(points[:, :, 0:3], rot_matrix)
    points_rot = torch.cat((points_rot, points[:, :, 3:]), dim=-1)
    return points_rot.numpy() if is_numpy else points_rot


def mask_points_by_range(points, limit_range):
    mask = (points[:, 0] >= limit_range[0]) & (points[:, 0] <= limit_range[3]) \
           & (points[:, 1] >= limit_range[1]) & (points[:, 1] <= limit_range[4])
    return mask


def get_voxel_centers(voxel_coords, downsample_times, voxel_size, point_cloud_range):
    """
    Args:
        voxel_coords: (N, 3)
        downsample_times:
        voxel_size:
        point_cloud_range:

    Returns:

    """
    assert voxel_coords.shape[1] == 3
    voxel_centers = voxel_coords[:, [2, 1, 0]].float()  # (xyz)
    voxel_size = torch.tensor(voxel_size, device=voxel_centers.device).float() * downsample_times
    pc_range = torch.tensor(point_cloud_range[0:3], device=voxel_centers.device).float()
    voxel_centers = (voxel_centers + 0.5) * voxel_size + pc_range
    return voxel_centers


def create_logger(log_file=None, rank=0, log_level=logging.INFO):
    logger = logging.getLogger(__name__)
    logger.setLevel(log_level if rank == 0 else 'ERROR')
    formatter = logging.Formatter('[%(asctime)s  %(filename)s %(lineno)d '
                                  '%(levelname)5s]  %(message)s')
    console = logging.StreamHandler()
    console.setLevel(log_level if rank == 0 else 'ERROR')
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file is not None:
        file_handler = logging.FileHandler(filename=log_file)
        file_handler.setLevel(log_level if rank == 0 else 'ERROR')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def wandb_notes_with_job_id(notes=None):
    """WANDB_NOTES prefixed with the SLURM job ID, which is unknown when the note is written at sbatch time."""
    notes = os.environ.get('WANDB_NOTES', '') if notes is None else notes
    job_id = os.environ.get('SLURM_JOB_ID')
    if job_id is None or notes.startswith('[job %s]' % job_id):
        return notes or None
    return ('[job %s] %s' % (job_id, notes)).rstrip()


def wandb_launch_config(total_gpus, batch_size_per_gpu):
    """How and where the run was launched, as filterable W&B config (notes are free text, not searchable)."""
    env = os.environ.get
    return {
        'slurm': {
            'job_id': env('SLURM_JOB_ID'),
            'job_name': env('SLURM_JOB_NAME'),
            'partition': env('SLURM_JOB_PARTITION'),
            'node': env('SLURMD_NODENAME'),
            'cpus_per_task': env('SLURM_CPUS_PER_TASK'),
            'gpus_on_node': env('SLURM_GPUS_ON_NODE'),
        },
        'launch': {
            'total_gpus': total_gpus,
            'batch_size_per_gpu': batch_size_per_gpu,
            'global_batch_size': None if batch_size_per_gpu is None else batch_size_per_gpu * total_gpus,
        },
    }


def wandb_ckpt_settings(epochs, ckpt_save_interval=1, upload_all=False):
    """wandb.Settings that keep every checkpoint but the last one of the run off the W&B server.

    The files stay in the run directory. The run directory is wandb's own, so wandb uploads what is in it at the
    end whether or not `wandb.save` was called; only `ignore_globs` stops that. The last epoch that is saved is
    known before training, so the others are listed by name. A run that dies early uploads no checkpoint.
    """
    import wandb
    if upload_all:
        return wandb.Settings()
    last = epochs // ckpt_save_interval * ckpt_save_interval
    return wandb.Settings(ignore_globs=['ckpt/checkpoint_epoch_%d.pth' % e for e in range(1, epochs + 1) if e != last])


def wandb_tags(cfg, entry_point, cfg_file=None):
    """W&B tags: config family (cfgs/<family>/...), config name, and the entry point that ran it.

    Scripts that do not set cfg.EXP_GROUP_PATH / cfg.TAG pass cfg_file and get the same derivation
    train.py uses.
    """
    group, tag = cfg.get('EXP_GROUP_PATH'), cfg.get('TAG')
    if cfg_file and not (group or tag):
        group = '/'.join(cfg_file.split('/')[1:-1])
        tag = os.path.splitext(os.path.basename(cfg_file))[0]
    tags = [group, tag, entry_point]
    return [t[:64] for t in tags if t]  # W&B rejects tags over 64 characters


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Class-less ignore region in gt_boxes[:, 7]: a SOURCE box of a class outside CLASS_NAMES, kept by
# DATA_CONFIG.IGNORE_OTHER_CLASSES so its points are not learned as background. Any negative label is
# an ignore region to CenterHead; -1..-C are the pseudo-label ignore band (self_training_utils), whose
# class abs() recovers, so this value must stay outside that range.
IGNORE_CLASS_LABEL = -99

# ANALYSIS ONLY ("PL-GT", experiments_md 20261027_05; design T05 §5, fixed 2026-10-27 23:05): a DATA_CONFIG_TAR key
# naming a frozen file of the TARGET's ground truth written as pseudo-labels. Absent from every method config. The
# label guard (pcdet.datasets.assert_target_labels_are_not_used) accepts it with an "ANALYSIS ROW" line, the
# self-training loop loads it in place of any teacher pass (self_training_utils.load_analysis_target_gt_pseudo_labels),
# and the loader keeps its stored per-box point counts (DatasetTemplate.fill_pseudo_labels).
ANALYSIS_TARGET_GT_KEY = 'ANALYSIS_TARGET_GT_AS_PSEUDO_LABELS'

# ANALYSIS ONLY ("PL-MATCH", experiments_md 20261028_05; design T05 §5 item 23, fixed 2026-10-28 20:01, experiments_md
# 2e78a9c): a DATA_CONFIG_TAR key naming a frozen file of a self-training row's OWN stored pseudo-labels after matching
# them against the TARGET's ground truth (matched positives take their GT box; optionally unmatched positives removed;
# the ignore band kept). Absent from every method config and exclusive with ANALYSIS_TARGET_GT_KEY. The label guard
# accepts it with an "ANALYSIS ROW" line, the self-training loop loads it in place of any teacher pass
# (self_training_utils.load_analysis_pl_match_pseudo_labels), and the loader keeps the stored count of the GT-replaced
# boxes while recounting every other box on the cloud, as the pseudo-label path always did
# (DatasetTemplate.fill_pseudo_labels).
ANALYSIS_TARGET_PL_MATCH_KEY = 'ANALYSIS_TARGET_PL_MATCH_PSEUDO_LABELS'


def keep_arrays_by_name(gt_names, used_classes):
    inds = [i for i, x in enumerate(gt_names) if x in used_classes]
    inds = np.array(inds, dtype=np.int64)
    return inds


def init_dist_slurm(tcp_port, local_rank, backend='nccl'):
    """
    modified from https://github.com/open-mmlab/mmdetection
    Args:
        tcp_port:
        backend:

    Returns:
        total_gpus: world size
        rank: global rank (NOTE: stored in cfg.LOCAL_RANK by caller despite the name;
              used throughout the codebase for rank==0 gating of wandb/logging/ckpt saving)
    """
    proc_id = int(os.environ['SLURM_PROCID'])
    ntasks = int(os.environ['SLURM_NTASKS'])
    node_list = os.environ['SLURM_NODELIST']
    num_gpus = torch.cuda.device_count()
    torch.cuda.set_device(proc_id % num_gpus)
    addr = subprocess.getoutput('scontrol show hostname {} | head -n1'.format(node_list))
    os.environ['MASTER_PORT'] = str(tcp_port)
    os.environ['MASTER_ADDR'] = addr
    os.environ['WORLD_SIZE'] = str(ntasks)
    os.environ['RANK'] = str(proc_id)
    dist.init_process_group(backend=backend)

    total_gpus = dist.get_world_size()
    rank = dist.get_rank()
    return total_gpus, rank


def init_dist_pytorch(tcp_port, local_rank, backend='nccl'):
    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method('spawn')

    num_gpus = torch.cuda.device_count()
    torch.cuda.set_device(local_rank % num_gpus)
    # The default 10-minute collective timeout kills Waymo-target evaluation: the KITTI-metric AP runs on rank 0
    # alone for 11-13 min over 7,998 frames while rank 1 waits at a broadcast (job 27185, 2026-10-04). 60 min,
    # overridable through ST3D_DIST_TIMEOUT_MIN.
    import datetime
    timeout = datetime.timedelta(minutes=int(os.environ.get('ST3D_DIST_TIMEOUT_MIN', '60')))
    dist.init_process_group(
        backend=backend,
        init_method='tcp://127.0.0.1:%d' % tcp_port,
        rank=local_rank,
        world_size=num_gpus,
        timeout=timeout
    )
    rank = dist.get_rank()
    return num_gpus, rank


def get_dist_info():
    if torch.__version__ < '1.0':
        initialized = dist._initialized
    else:
        if dist.is_available():
            initialized = dist.is_initialized()
        else:
            initialized = False
    if initialized:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1
    return rank, world_size


def merge_results_dist(result_part, size, tmpdir):
    rank, world_size = get_dist_info()
    os.makedirs(tmpdir, exist_ok=True)

    dist.barrier()
    pickle.dump(result_part, open(os.path.join(tmpdir, 'result_part_{}.pkl'.format(rank)), 'wb'))
    dist.barrier()

    if rank != 0:
        return None

    part_list = []
    for i in range(world_size):
        part_file = os.path.join(tmpdir, 'result_part_{}.pkl'.format(i))
        part_list.append(pickle.load(open(part_file, 'rb')))

    ordered_results = []
    for res in zip(*part_list):
        ordered_results.extend(list(res)) 
    ordered_results = ordered_results[:size]
    shutil.rmtree(tmpdir)
    return ordered_results


def add_prefix_to_dict(dict, prefix):
    for key in list(dict.keys()):
        dict[prefix + key] = dict.pop(key)
    return dict


class DataReader(object):
    def __init__(self, dataloader, sampler):
        self.dataloader = dataloader
        self.sampler = sampler

    def construct_iter(self):
        self.dataloader_iter = iter(self.dataloader)

    def set_cur_epoch(self, cur_epoch):
        self.cur_epoch = cur_epoch

    def read_data(self):
        try:
            return next(self.dataloader_iter)
        except StopIteration:
            if self.sampler is not None:
                self.sampler.set_epoch(self.cur_epoch)
            self.construct_iter()
            return next(self.dataloader_iter)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def set_bn_train(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.train()


class NAverageMeter(object):
    """
    Contain N AverageMeter and update respectively or simultaneously
    """
    def __init__(self, n):
        self.n = n
        self.meters = [AverageMeter() for i in range(n)]

    def update(self, val, index=None, attribute='avg'):
        if isinstance(val, list) and index is None:
            assert len(val) == self.n
            for i in range(self.n):
                self.meters[i].update(val[i])
        elif isinstance(val, NAverageMeter) and index is None:
            assert val.n == self.n
            for i in range(self.n):
                self.meters[i].update(getattr(val.meters[i], attribute))
        elif not isinstance(val, list) and index is not None:
            self.meters[index].update(val)
        else:
            raise ValueError

    def aggregate_result(self):
        result = "("
        for i in range(self.n):
            result += "{:.3f},".format(self.meters[i].avg)
        result += ')'
        return result


def calculate_gradient_norm(model):
    total_norm = 0
    for p in model.parameters():
        param_norm = p.grad.data.norm(2)
        total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    return total_norm


def mask_dict(result_dict, mask):
    new_dict = copy.deepcopy(result_dict)
    for key, value in new_dict.items():
        if value is None:
            continue
        new_dict[key] = value[mask]
    return new_dict


def concatenate_array_inside_dict(merged_dict, result_dict):
    for key, val in result_dict.items():
        if key not in merged_dict:
            merged_dict[key] = copy.deepcopy(val)
        else:
            merged_dict[key] = np.concatenate([merged_dict[key], copy.deepcopy(val)])

    return merged_dict
