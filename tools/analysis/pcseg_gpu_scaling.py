"""Step time of the SpUNet training loop on one and two GPUs of ONE node, with the same clouds (experiments_md episodes/20270101_03 §6).

The rows' own logs cannot answer this: their GPU types, nodes and loaders differ. Here the clouds are loaded once into memory, every layout
trains on the same groups of 12, and the loop is engine.train_one_epoch itself (AMP, AdamW, loss, SyncBN as in training).

    python tools/analysis/pcseg_gpu_scaling.py --cfg_file cfgs/pcseg/spunet-nuscenes.yaml --clouds 12            # one GPU, 12 clouds
    python ... --clouds 6                                                                                        # one GPU, half a batch
    python -m torch.distributed.launch --use-env --nproc_per_node=2 ... --clouds 12 --launcher pytorch [--sync]  # two GPUs, 6 + 6
No checkpoint, no W&B, no score.
"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())


def share(group, rank, world):
    """The clouds of a group of 12 that one rank trains on: every world-th one, so the ranks together hold the group once."""
    if len(group) % world:
        raise ValueError('%d clouds on %d ranks' % (len(group), world))
    return group[rank::world]


class InMemory:
    """What train_one_epoch needs of a loader: batches in memory, repeated in order."""
    sampler = None

    def __init__(self, batches, steps):
        self.batches, self.steps = batches, steps

    def __len__(self):
        return self.steps

    def __iter__(self):
        for i in range(self.steps):
            yield self.batches[i % len(self.batches)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--clouds', type=int, default=12, help='clouds per optimiser step, over all ranks')
    ap.add_argument('--groups', type=int, default=16)
    ap.add_argument('--warmup', type=int, default=48)
    ap.add_argument('--steps', type=int, default=160)
    ap.add_argument('--sync', action='store_true')
    ap.add_argument('--launcher', default='none')
    ap.add_argument('--tcp_port', type=int, default=18888)
    a = ap.parse_args()
    import _init_path  # noqa: F401
    import torch
    import train_seg
    from pcdet.utils import common_utils
    from pcseg import engine
    from pcseg.class_map import build_class_map
    from pcseg.pandaset_seg import collate
    world, rank = (1, 0) if a.launcher == 'none' else common_utils.init_dist_pytorch(a.tcp_port, int(os.environ['LOCAL_RANK']), backend='nccl')
    dev = torch.device('cuda', torch.cuda.current_device())
    common_utils.set_random_seed(666 + rank)
    cfg = train_seg.load_cfg(a.cfg_file)
    ds = train_seg.build_datasets(cfg)['train']
    picks = list(range(0, len(ds), len(ds) // (a.groups * 12)))[:a.groups * 12]        # the same frames in every layout
    groups = [share(picks[i:i + 12][:a.clouds], rank, world) for i in range(0, len(picks), 12)]
    batches = list(torch.utils.data.DataLoader(ds, batch_sampler=groups, num_workers=6, collate_fn=collate, pin_memory=True))
    model = train_seg.build_model(cfg, build_class_map(cfg.DATA.CLASS_MAP).num_classes).to(dev)
    model, n_sync = engine.convert_sync_bn(model, {'SYNC_BN': a.sync}, world)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index])
    opt = engine.build_optimizer(model, cfg.OPTIMIZATION)
    sch = engine.build_scheduler(opt, cfg.OPTIMIZATION, a.warmup + a.steps + 1)
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    for steps in (a.warmup, a.steps):
        r = engine.train_one_epoch(model, InMemory(batches, steps), opt, sch, scaler, 0, dev, amp=True, log_every=0, global_mean=True)
    if rank == 0:
        vox = sum(len(b['segment']) for b in batches) / len(batches)
        print('SCALING %s | %s | %d GPU(s) x %d clouds, SyncBN layers %d | %.0f k voxels per GPU and step | step %.4f s | %s'
              % (os.path.basename(a.cfg_file), torch.cuda.get_device_name(0), world, a.clouds // world, n_sync, vox / 1e3,
                 r['step_s'] / r['iters'], os.uname().nodename), flush=True)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
