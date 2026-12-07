"""Item 109 (experiments_md 20261003_05 §5, proposed 2026-12-07): which normalisation layers test-time AdaBN re-estimates in
item 98's x4 IA-SSD, and whether each row's checkpoint fills exactly those layers. CPU only, no forward pass, no data read.

For each target (waymo, kitti, lyft40) the model is built from every scoring config the target's rows are scored with
(the configs `scripts/_item109_iassd_adabn_20261207.sh` passes to `analysis/adabn_eval.sh`), on a stub dataset made of the
eval block's own PointFeatureEncoder and DataProcessor (all `build_network` reads from a dataset). One CUDA call stands in
the way on CPU: the box loss moves its code weights to the GPU in its constructor (`loss_utils.WeightedSmoothL1Loss`). It
is made a no-op while the model is built; the module tree does not depend on it.

Printed per scoring config:
  - the layers `pcdet.utils.adabn_utils.bn_layers` returns (the set `reestimate_bn` resets and re-estimates), by type
    (BatchNorm1d / BatchNorm2d / other) and by module (top level, then `backbone_3d.SA_modules.<k>` / `point_head.<attr>`);
  - every `torch.nn.modules.batchnorm._BatchNorm` in the tree that `bn_layers` does NOT return (must be none);
  - every other normalisation module in the tree (GroupNorm, LayerNorm, InstanceNorm, LocalResponseNorm, or any class whose
    name contains "Norm"), which AdaBN would leave as trained (expected none);
  - functional normalisation calls (F.batch_norm / layer_norm / group_norm / instance_norm) in the source files of the
    tree's module classes, which no module-level re-estimation can reach (expected none).
Per row: the checkpoint resolved from the training job's log, as `analysis/ckpt_of_job.sh` resolves it; its model_state
against the built model (missing / unexpected keys, shape mismatches: all must be 0, i.e. the scoring config builds the
trained model), and its BN buffers (one running_mean / running_var pair per returned layer; none at the reset values
0 / 1, which would mean a layer never saw a batch).

    python3 analysis/item109_iassd_bn_count.py [--targets waymo kitti lyft40] [--no_ckpt] [--out DIR]

Run inside the container from ST3D/tools (a Slurm CPU job; it loads up to 12 checkpoints). Exit 1 if any check fails.
ANALYSIS tooling: nothing here reads a label or a point cloud.
"""
import argparse
import collections
import inspect
import json
import re
import sys
import types
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402  (the repo's pcdet, never the image's)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from easydict import EasyDict  # noqa: E402

from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets.processor.data_processor import DataProcessor  # noqa: E402
from pcdet.datasets.processor.point_feature_encoder import PointFeatureEncoder  # noqa: E402
from pcdet.models import build_network  # noqa: E402
from pcdet.utils import adabn_utils  # noqa: E402

A = 'cfgs/da-ieee-access-analysis/item98/'
W_EVAL = A + 'iassd-x4-pb-evalonly-on-waymo.yaml'
L40_EVAL = A + 'iassd-x4-pb-evalonly-on-lyft40.yaml'
# (row, training job, scoring config): the same table as scripts/_item109_iassd_adabn_20261207.sh (T05 item 98's READ entries)
TARGETS = {
    'waymo': dict(epoch=7, rows=[('O', 38380, W_EVAL), ('P', 38482, W_EVAL), ('L', 38486, W_EVAL), ('C1', 38483, W_EVAL)]),
    'kitti': dict(epoch=152, rows=[
        ('O', 38484, A + 'iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml'),
        ('P', 38538, A + 'iassd-x4-ringpattern-pb-kitti2kitti-fovcrop-noros-zshift.yaml'),
        ('L', 38541, A + 'iassd-x4-latcount-pb-kitti2kitti-fovcrop-noros-zshift.yaml'),
        ('C1', 38544, A + 'iassd-x4-density-pb-kitti2kitti-fovcrop-noros-zshift.yaml')]),
    'lyft40': dict(epoch=30, rows=[('O', 38489, A + 'iassd-x4-oracle-pb-lyft40.yaml'), ('P', 38545, L40_EVAL),
                                   ('L', 38546, L40_EVAL), ('C1', 38547, L40_EVAL)]),
}
FUNCTIONAL_NORM = re.compile(r'\b(F|functional|torch)\.(batch_norm|layer_norm|group_norm|instance_norm|local_response_norm)\(')
RUN_RE = re.compile(r'Run data is saved locally in /storage/wandb/(run-[0-9_]+-[a-z0-9]+)')


def eval_block(cfg):
    """The block adabn_eval.py scores and takes target statistics from (DATA_CONFIG_TAR, else DATA_CONFIG)."""
    return cfg.DATA_CONFIG_TAR if cfg.get('DATA_CONFIG_TAR', None) else cfg.DATA_CONFIG


def build_cpu(cfg_file):
    """(cfg, model) built on CPU from a config, with the eval block's encoder and processor as the dataset."""
    cfg = EasyDict()
    cfg_from_yaml_file(cfg_file, cfg)
    block = eval_block(cfg)
    pcr = np.array(block.POINT_CLOUD_RANGE, dtype=np.float32)
    enc = PointFeatureEncoder(block.POINT_FEATURE_ENCODING, point_cloud_range=pcr)
    proc = DataProcessor(block.DATA_PROCESSOR, point_cloud_range=pcr, training=False,
                         num_point_features=enc.num_point_features)
    stub = types.SimpleNamespace(point_feature_encoder=enc, grid_size=proc.grid_size, voxel_size=proc.voxel_size,
                                 point_cloud_range=pcr, class_names=cfg.CLASS_NAMES, depth_downsample_factor=None)
    with mock.patch.object(torch.Tensor, 'cuda', lambda self, *a, **k: self):   # the loss constructor's .cuda() only
        model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=stub)
    return cfg, model


def group_of(name):
    p = name.split('.')
    if p[0] == 'backbone_3d' and len(p) > 2 and p[1] == 'SA_modules':
        return '.'.join(p[:3])
    return '.'.join(p[:2]) if len(p) > 1 else p[0]


def coverage(model):
    """Counts of the AdaBN layer set and of every normalisation the set misses (module tree and functional calls)."""
    returned = adabn_utils.bn_layers(model)
    names = {n for n, _ in returned}
    all_bn = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    norm_types = (torch.nn.GroupNorm, torch.nn.LayerNorm, torch.nn.LocalResponseNorm,
                  torch.nn.modules.instancenorm._InstanceNorm)
    other_norm = [(n, type(m).__name__) for n, m in model.named_modules()
                  if n not in names and (isinstance(m, norm_types) or isinstance(m, torch.nn.modules.batchnorm._NormBase)
                                         or 'Norm' in type(m).__name__)]
    by_type = collections.Counter(type(m).__name__ if type(m).__name__ in ('BatchNorm1d', 'BatchNorm2d') else 'other'
                                  for _, m in returned)
    files = sorted({inspect.getsourcefile(type(m)) for m in model.modules()} - {None})
    functional = []
    for f in files:
        if '/pcdet/' not in f:     # torch's own modules (Conv, Sequential, ...) are not the model's code
            continue
        for i, line in enumerate(open(f, errors='replace'), 1):
            if FUNCTIONAL_NORM.search(line) and not line.lstrip().startswith('#'):
                functional.append('%s:%d: %s' % (f.split('/pcdet/')[-1], i, line.strip()))
    return dict(
        returned=len(returned),
        by_type=dict(BatchNorm1d=by_type.get('BatchNorm1d', 0), BatchNorm2d=by_type.get('BatchNorm2d', 0),
                     other=by_type.get('other', 0)),
        by_top=dict(collections.Counter(n.split('.')[0] for n, _ in returned)),
        by_group=dict(collections.Counter(group_of(n) for n, _ in returned)),
        batchnorm_in_tree=len(all_bn),
        batchnorm_missed=[n for n, _ in all_bn if n not in names],
        other_norm=other_norm,
        functional_norm=functional,
        source_files_scanned=[f.split('/pcdet/')[-1] for f in files if '/pcdet/' in f],
        layers=[(n, type(m).__name__, int(m.num_features)) for n, m in returned])


def ckpt_of_job(job, epoch, logs=TOOLS / 'logs'):
    """The job's epoch checkpoint, from its first W&B run line, as analysis/ckpt_of_job.sh; (path or None, why)."""
    errs = sorted(logs.glob('error_%d_*.txt' % job))
    if not errs:
        return None, 'no logs/error_%d_*.txt' % job
    with open(errs[0], errors='replace') as f:
        for line in f:
            m = RUN_RE.search(line.replace('\r', '\n'))
            if m:
                break
        else:
            return None, 'no W&B run line in %s' % errs[0].name
    rel = 'wandb/%s/files/ckpt/checkpoint_epoch_%d.pth' % (m.group(1), epoch)
    for root in ('/storage', '/home/koyama/data'):   # inside the container / on the host
        p = Path(root) / rel
        if p.is_file():
            return p, ''
    return None, '%s does not exist (yet)' % rel


def check_ckpt(model, path):
    state = torch.load(path, map_location='cpu', weights_only=False)['model_state']
    state = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state.items()}
    own = model.state_dict()
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    shape = sorted(k for k in set(own) & set(state) if tuple(own[k].shape) != tuple(state[k].shape))
    layers = adabn_utils.bn_layers(model)
    no_stats, at_reset = [], []
    for n, _ in layers:
        mu, var = state.get(n + '.running_mean'), state.get(n + '.running_var')
        if mu is None or var is None:
            no_stats.append(n)
        elif torch.all(mu == 0) and torch.all(var == 1):
            at_reset.append(n)
    ckpt_bn = sum(1 for k in state if k.endswith('.running_mean'))
    return dict(path=str(path), missing=missing, unexpected=unexpected, shape_mismatch=shape, bn_layers_with_stats=
                len(layers) - len(no_stats), bn_without_stats=no_stats, bn_at_reset_values=at_reset,
                running_mean_keys_in_ckpt=ckpt_bn)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--targets', nargs='+', default=list(TARGETS), choices=list(TARGETS))
    p.add_argument('--no_ckpt', action='store_true', help='module tree only, no checkpoint loaded')
    p.add_argument('--out', default=None, help='write item109_bn_count.{txt,json} here')
    a = p.parse_args(argv)
    lines, out, bad = [], {}, []
    for t in a.targets:
        spec = TARGETS[t]
        models = {}
        out[t] = dict(epoch=spec['epoch'], configs={}, rows={})
        for row, job, cfg_file in spec['rows']:
            if cfg_file not in models:
                _, models[cfg_file] = build_cpu(cfg_file)
                c = coverage(models[cfg_file])
                out[t]['configs'][cfg_file] = c
                lines += ['== %s, scoring config %s' % (t, cfg_file),
                          '  bn_layers returns %d: BatchNorm1d %d, BatchNorm2d %d, other %d' % (
                              c['returned'], c['by_type']['BatchNorm1d'], c['by_type']['BatchNorm2d'], c['by_type']['other']),
                          '  by top-level module: %s' % ', '.join('%s %d' % kv for kv in sorted(c['by_top'].items())),
                          '  by module: %s' % ', '.join('%s %d' % kv for kv in sorted(c['by_group'].items())),
                          '  _BatchNorm modules in the tree: %d; not returned by bn_layers: %s' % (
                              c['batchnorm_in_tree'], c['batchnorm_missed'] or 'none'),
                          '  other normalisation modules (left as trained by AdaBN): %s' % (c['other_norm'] or 'none'),
                          '  functional normalisation calls in %d pcdet source files of the tree: %s' % (
                              len(c['source_files_scanned']), c['functional_norm'] or 'none')]
                if c['batchnorm_missed'] or c['other_norm'] or c['functional_norm'] or c['batchnorm_in_tree'] != c['returned']:
                    bad.append('%s %s: coverage' % (t, cfg_file))
            if a.no_ckpt:
                continue
            path, why = ckpt_of_job(job, spec['epoch'])
            if path is None:
                out[t]['rows'][row] = dict(job=job, problem=why)
                lines.append('  row %s, job %d, epoch %d: checkpoint NOT READ (%s)' % (row, job, spec['epoch'], why))
                continue
            r = check_ckpt(models[cfg_file], path)
            r.update(job=job, cfg=cfg_file)
            out[t]['rows'][row] = r
            ok = not (r['missing'] or r['unexpected'] or r['shape_mismatch'] or r['bn_without_stats'] or r['bn_at_reset_values'])
            lines.append('  row %s, job %d, epoch %d: %s; keys missing %d, unexpected %d, shape mismatches %d; BN layers with '
                         'saved statistics %d of %d (at reset values %d); running_mean keys in the checkpoint %d%s' % (
                             row, job, spec['epoch'], Path(r['path']).parents[2].name, len(r['missing']),
                             len(r['unexpected']), len(r['shape_mismatch']), r['bn_layers_with_stats'],
                             len(adabn_utils.bn_layers(models[cfg_file])), len(r['bn_at_reset_values']),
                             r['running_mean_keys_in_ckpt'], '' if ok else '  <-- FAILS'))
            if not ok:
                bad.append('%s row %s: checkpoint' % (t, row))
    unread = ['%s %s' % (t, row) for t in out for row, r in out[t]['rows'].items() if 'problem' in r]
    lines.append('item 109 BN coverage: %s%s' % ('ALL PASS' if not bad else 'FAIL: ' + '; '.join(bad),
                                                 '; checkpoints not read yet: ' + ', '.join(unread) if unread else ''))
    text = '\n'.join(lines) + '\n'
    print(text, end='')
    if a.out:
        d = Path(a.out)
        d.mkdir(parents=True, exist_ok=True)
        (d / 'item109_bn_count.txt').write_text(text)
        (d / 'item109_bn_count.json').write_text(json.dumps(out, indent=1, default=str))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
