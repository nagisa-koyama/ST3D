"""Item 79 step 0 (experiments_md 20261003_05 §5 item 79): POINT_CONE_CROP on real Pandar64 TRAIN frames, before any
statistics use it. Over 40 strided frames of the statistics loader (eval-mode view, as adabn_eval reads them):
  identity  POINT_CONE_CROP {DEGREE: 360} gives exactly the base loader's points and boxes;
  crop      {DEGREE: 60, HEADING: 0} gives exactly the base points inside the cone (cone_point_mask), and the same boxes.
Writes a short report; exit 1 on any mismatch.

    python3 analysis/item79_crop_check.py OUT.txt [CFG tar|src]

CFG and the block are item 144's addition (default: item 79's config and its target block). `src` reads the config's SOURCE
block (cfg.DATA_CONFIG, after its own accumulation) with the TARGET block's cone, as adabn_eval --stats source
--stats_point_crop cone does.
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.datasets.pandaset.pandaset_dataset import cone_point_mask  # noqa: E402
from pcdet.utils import adabn_utils  # noqa: E402

CFG = 'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml'
FRAMES = 40


def rows_sorted(a):
    a = np.asarray(a)
    return a[np.lexsort(a.T[::-1])] if len(a) else a


def same(a, b):
    a, b = rows_sorted(a), rows_sorted(b)
    return a.shape == b.shape and np.array_equal(a, b)


def main():
    out = Path(sys.argv[1])
    cfg_file, which = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else (CFG, 'tar')
    assert which in ('tar', 'src'), which
    import os
    os.chdir(TOOLS)
    cfg_from_yaml_file(cfg_file, cfg)
    tar = cfg.DATA_CONFIG_TAR
    fov, heading = float(tar.EVAL_FOV_DEGREE), float(tar.get('EVAL_FOV_HEADING', 0.0))
    block = tar if which == 'tar' else cfg.DATA_CONFIG
    onto = cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None)  # as adabn_eval.py
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    mk = lambda b: adabn_utils.train_split_stats_loader(b, cfg.CLASS_NAMES, onto, FRAMES, 1, 0, logger).dataset
    base = mk(block)
    ident = mk(adabn_utils.with_point_cone_crop(block, 360.0, heading))
    crop = mk(adabn_utils.with_point_cone_crop(block, fov, heading))
    lines, bad, kept = [], 0, []
    for i in range(len(base)):
        b, d, c = base[i], ident[i], crop[i]
        pb = b['points']
        ok_id = same(pb, d['points']) and same(b['gt_boxes'], d['gt_boxes'])
        want = pb[cone_point_mask(pb, fov, heading)]
        ok_cr = same(c['points'], want) and same(b['gt_boxes'], c['gt_boxes'])
        inside = bool(cone_point_mask(c['points'], fov, heading).all())
        kept.append(len(c['points']) / max(1, len(pb)))
        if not (ok_id and ok_cr and inside):
            bad += 1
        lines.append('%3d %s/%s points %7d -> %6d (%.3f)  identity %s  crop %s  all inside %s' % (
            i, b['sequence'], b['frame_id'], len(pb), len(c['points']), kept[-1], ok_id, ok_cr, inside))
    lines.append('%s block %s of %s, MAX_SWEEPS %s, LIDAR_DEVICE %s' % (which, block.DATASET, cfg_file,
                                                                   block.get('MAX_SWEEPS', 1), block.get('LIDAR_DEVICE')))
    lines.append('frames %d, mismatches %d, kept fraction mean %.3f (min %.3f, max %.3f); cone %g deg about %g deg' % (
        len(base), bad, float(np.mean(kept)), float(np.min(kept)), float(np.max(kept)), fov, heading))
    lines.append('PASS' if bad == 0 and len(base) == FRAMES else 'FAIL')
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[-2:]))
    return 0 if lines[-1] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
