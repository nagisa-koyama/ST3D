"""Item 113's CPU check before any GPU row (experiments_md 20261003_05 §5 item 113; rows in analysis/item113_rows.py).

For every row of the given parts, as analysis/adabn_eval.py would run it but on the CPU and without scoring:
  - the eval config's DATA_CONFIG_TAR builds the val dataset (eval mode, `test` split);
  - the network is built from the eval config's MODEL on that dataset, and the checkpoint the training job's log names
    (analysis/ckpt_of_job.sh) loads into it COMPLETELY: every model key updated with its shape, no checkpoint key left over
    (load_params_from_file is not strict, so a wrong eval config would only log "Not updated");
  - BN rows hold 34 BatchNorm layers; LN rows (part N) hold none and report 34 replaced;
  - `target` rows: adabn_utils.train_split_stats_loader on the same block gives 1,000 TRAIN frames of the same dataset.
Prints one line per row and exits 1 if any row fails. Run in the container from ST3D/tools (a Slurm CPU job):

    python3 analysis/item113_load_check.py K C [W P G S N T]
"""
import logging
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent)); sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: F401,E402

import torch  # noqa: E402

torch.Tensor.cuda = lambda self, *a, **k: self  # CPU-only: CenterHead calls .cuda() in __init__ (as iassd_target_dump.py)
from easydict import EasyDict  # noqa: E402

import item113_rows as R  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.models import build_network  # noqa: E402
from pcdet.utils import adabn_utils  # noqa: E402

N_BN = 34


def ckpt_of(job, epoch):
    out = subprocess.run(['bash', 'analysis/ckpt_of_job.sh', str(job), str(epoch)], cwd=TOOLS, capture_output=True,
                         text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    return out.stdout.strip()


def load_counts(model, ckpt):
    state = torch.load(ckpt, map_location='cpu')['model_state']
    _, updated = model._load_state_dict(state, strict=False)
    extra = [k for k in state if k not in model.state_dict()]
    return len(updated), len(model.state_dict()), extra


def main(parts):
    logger = logging.getLogger('item113'); logging.basicConfig(level=logging.WARNING)
    cfgs, sets, stats = {}, {}, {}
    fails = 0
    for r in R.ROWS:
        part, row, seed, job, epoch, cfg_path, _, st = r
        if part not in parts:
            continue
        t = R.tag(part, row, seed, job, st)
        try:
            if cfg_path not in cfgs:
                cfgs[cfg_path] = cfg_from_yaml_file(cfg_path, EasyDict())
            c = cfgs[cfg_path]
            block = c.DATA_CONFIG_TAR
            onto = c.get('EVAL_ONTOLOGY', None) or c.get('ONTOLOGY', None)
            if cfg_path not in sets:
                ds, _, _ = build_dataloader(dataset_cfg=block, class_names=c.CLASS_NAMES, batch_size=1, dist=False,
                                            workers=0, logger=logger, training=False, model_ontology=onto)
                sets[cfg_path] = ds
            ds = sets[cfg_path]
            model = build_network(model_cfg=c.MODEL, num_class=len(c.CLASS_NAMES), dataset=ds)
            ck = ckpt_of(job, epoch)
            loaded, total, extra = load_counts(model, ck)
            n_bn = sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
            bad = []
            if loaded != total or extra:
                bad.append('loaded %d/%d, %d checkpoint keys unused' % (loaded, total, len(extra)))
            if part == 'N':
                if n_bn != 0 or getattr(model, 'n_norm_swap', None) != N_BN:
                    bad.append('%d BN left, %s replaced' % (n_bn, getattr(model, 'n_norm_swap', None)))
            elif n_bn != N_BN:
                bad.append('%d BatchNorm layers, not %d' % (n_bn, N_BN))
            note = ''
            if st == 'target':
                if cfg_path not in stats:
                    loader = adabn_utils.train_split_stats_loader(block, c.CLASS_NAMES, onto, 1000, 4, 0, logger)
                    stats[cfg_path] = (len(loader.dataset), len(loader.dataset.dataset),
                                       loader.dataset.dataset.dataset_cfg.DATA_SPLIT['test'],
                                       type(loader.dataset.dataset).__name__)
                n, of, split, kind = stats[cfg_path]
                note = ' stats %d of %d %s %s' % (n, of, split, kind)
                if n != 1000 or split != 'train' or kind != type(ds).__name__:
                    bad.append('statistics loader: %d of %d %s %s' % (n, of, split, kind))
            print('%-44s %s val %d frames, loaded %d/%d, BN %d%s%s' % (
                t, 'OK  ' if not bad else 'FAIL', len(ds), loaded, total, n_bn, note,
                '' if not bad else ' :: ' + '; '.join(bad)), flush=True)
            fails += bool(bad)
        except Exception as e:  # noqa: BLE001  (one line per row, whatever went wrong)
            print('%-44s FAIL %s: %s' % (t, type(e).__name__, e), flush=True)
            fails += 1
    print('item113 load check: parts %s, failures %d' % (' '.join(parts), fails))
    return 1 if fails else 0


if __name__ == '__main__':
    args = sys.argv[1:] or R.PARTS
    assert set(args) <= set(R.PARTS), args
    sys.exit(main(args))
