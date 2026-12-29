"""Profile one training sample of a config's SOURCE loader on CPU: where does __getitem__ spend its time?
(experiments_md 20261003_14 §2; user 2026-12-05 「プロファイリングして高速化すれば実験効率があがる」)

    python analysis/loader_profile.py <cfg> <block> <n_samples> [<cfg> <block> <n> ...]

<block> is DATA_CONFIG or DATA_CONFIGS.<NAME> (one source block of a multi-source config). The dataset is built as
train.py builds a source (training=True, the config's ontology); one warm-up sample, then n samples (strided over the
infos, fixed seeds) under cProfile. Prints wall seconds per sample, points per sample, and the top functions by
cumulative and by own time. CPU only: no model, no GPU. Not built here: train.py's on-the-fly density histograms
(`HIST_DIST_ON_THE_FLY`), so a `sample_points_hist_based` step is a no-op in this profile (it is said when present).
"""
import cProfile
import io
import pstats
import random
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402


def build(cfg_path, block):
    cfg = EasyDict()
    cfg_from_yaml_file(cfg_path, cfg)
    dc = cfg
    for k in block.split('.'):
        dc = dc[k]
    ds, _, _ = build_dataloader(dataset_cfg=dc, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=common_utils.create_logger(), training=True, model_ontology=cfg.get('ONTOLOGY'))
    hist = any(p.get('NAME') == 'sample_points_hist_based' for p in dc.get('DATA_PROCESSOR', []))
    return ds, hist


def profile(cfg_path, block, n):
    ds, hist = build(cfg_path, block)
    total = len(ds)                                       # PandasetDataset has no `infos`
    step = max(1, total // (n + 1))
    idx = list(range(0, total, step))[:n + 1]
    np.random.seed(0)
    random.seed(0)
    ds[idx[0]]                                            # warm-up (imports, caches)
    pr = cProfile.Profile()
    pts, t0 = [], time.time()
    pr.enable()
    for k, i in enumerate(idx[1:]):
        np.random.seed(100 + k)
        random.seed(100 + k)
        d = ds[i]
        d = d[0] if isinstance(d, tuple) else d
        pts.append(len(d['points']))
    pr.disable()
    wall = (time.time() - t0) / len(idx[1:])
    print('\n==== %s [%s]: %.3f s per sample (cProfile on), %d samples, %.0f points per sample after the processor%s'
          % (cfg_path, block, wall, len(idx[1:]), np.mean(pts),
             '; NOTE: sample_points_hist_based is a no-op here (histograms are set by train.py)' if hist else ''))
    for key, title in (('cumulative', 'cumulative'), ('tottime', 'own time')):
        s = io.StringIO()
        pstats.Stats(pr, stream=s).strip_dirs().sort_stats(key).print_stats(18)
        lines = [ln for ln in s.getvalue().splitlines() if ln.strip()]
        start = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith('ncalls'))
        print('-- top by %s (per sample: divide by %d)' % (title, len(idx[1:])))
        print('\n'.join(lines[start:start + 19]))


if __name__ == '__main__':
    a = sys.argv[1:]
    assert len(a) % 3 == 0, __doc__
    failed = 0
    for j in range(0, len(a), 3):
        try:
            profile(a[j], a[j + 1], int(a[j + 2]))
        except Exception as e:                            # one config's failure must not lose the others
            failed += 1
            print('\n==== %s [%s]: FAILED %r' % (a[j], a[j + 1], e))
            traceback.print_exc(file=sys.stdout)
    sys.exit(1 if failed else 0)
