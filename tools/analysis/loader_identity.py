"""Identity check of a loader code change on real configs (bug-prevention checklist rule 8; experiments_md 20261205_02).
CPU.

    python analysis/loader_identity.py dump <code_root | HEAD> <cfg> <block> <n_frames> <out.npz>
    python analysis/loader_identity.py compare <a.npz> <b.npz>

dump builds <block> (DATA_CONFIG or DATA_CONFIGS.<NAME>) of <cfg> as train.py builds a source (training=True, the
config's ontology) with the pcdet found under <code_root> (an extracted commit or a dev copy) or the live tree (HEAD),
then stores, for n frames strided over the dataset with np.random / random seeded 1000 + i before each, EVERY array of
every stream of the training sample, in its own order and dtype (nothing sorted), plus the repr of every other value.
The environment passes through, so ST3D_LOADER_FAST=0 dumps the original code paths of the same tree.
compare exits 1 unless both files hold the same keys and every array is equal (dtype included, NaN equal to NaN).
"""
import os
import random
import re
import sys
import time

import numpy as np


def stable_repr(v):
    """repr without memory addresses: KITTI samples hold a Calibration object, whose default repr differs in every process."""
    return re.sub(r' at 0x[0-9a-f]+', '', repr(v))


def use_code(root):
    sys.path.insert(0, '.')
    import _init_path  # noqa: F401  (the live tree first, as every tools/ script does)
    if root != 'HEAD':
        sys.path.insert(0, os.path.abspath(root))
    import pcdet
    want = os.path.abspath('..' if root == 'HEAD' else root)
    assert os.path.abspath(pcdet.__file__).startswith(want + os.sep), (pcdet.__file__, want)
    print('pcdet from %s; ST3D_LOADER_FAST=%s' % (os.path.dirname(pcdet.__file__), os.environ.get('ST3D_LOADER_FAST')))


def dump(root, cfg_path, block, n, out):
    use_code(root)
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    cfg = EasyDict()
    cfg_from_yaml_file(cfg_path, cfg)
    dc = cfg
    for k in block.split('.'):
        dc = dc[k]
    ds, _, _ = build_dataloader(dataset_cfg=dc, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=common_utils.create_logger(), training=True, model_ontology=cfg.get('ONTOLOGY'))
    total = len(ds)
    idx = list(range(0, total, max(1, total // n)))[:n]
    arrays, other, t0 = {'frames': np.array(idx)}, [], time.time()
    for i in idx:
        np.random.seed(1000 + i)
        random.seed(1000 + i)
        d = ds[i]
        for s, stream in enumerate(d if isinstance(d, tuple) else (d,)):
            for k, v in stream.items():
                if isinstance(v, np.ndarray):
                    arrays['%d.%d.%s' % (i, s, k)] = v
                else:
                    other.append('%d.%d.%s=%s' % (i, s, k, stable_repr(v)))
    arrays['__other__'] = np.array(other)
    np.savez_compressed(out, **arrays)
    print('dumped %d frames, %d arrays of %s [%s] to %s; %.3f s per sample'
          % (len(idx), len(arrays) - 2, cfg_path, block, out, (time.time() - t0) / len(idx)))
    return 0


def compare(a, b):
    x, y = np.load(a), np.load(b)
    keys = sorted(set(x.files) | set(y.files))
    bad = []
    for k in keys:
        if k not in x.files or k not in y.files:
            bad.append(k + ' (missing)')
            continue
        u, v = x[k], y[k]
        eq_nan = u.dtype.kind in 'fc' and v.dtype.kind in 'fc'
        if u.dtype != v.dtype or u.shape != v.shape or not np.array_equal(u, v, equal_nan=eq_nan):
            bad.append(k)
    print('compare %s vs %s: %d frames, %d keys, %d differ%s' % (
        os.path.basename(a), os.path.basename(b), len(x['frames']), len(keys), len(bad),
        (': ' + ', '.join(bad[:12])) if bad else ''))
    print('RESULT: %s' % ('EQUAL' if not bad else 'DIFFER'))
    return 1 if bad else 0


if __name__ == '__main__':
    if sys.argv[1] == 'dump':
        sys.exit(dump(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]))
    sys.exit(compare(sys.argv[2], sys.argv[3]))
