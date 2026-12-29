"""Mean box size per model class over a Lyft TRAINING split (SOURCE labels), for a point detector's box coder.

The Lyft counterpart of `nuscenes_source_mean_sizes.py` / `pandaset_source_mean_sizes.py` (experiments_md 20261003_05 §5
item 98: IA-SSD's Lyft-40 and Lyft-64 oracles take mean_size from their own training split's labels). IA-SSD's box coder
regresses residuals against a per-class `mean_size`; under the UDA-legality rule it comes from the training block's own
labels. The pooled-Lyft IA-SSD configs quote [[4.75, 1.92, 1.72], [0.80, 0.77, 1.76], [1.76, 0.61, 1.42]] over all train
boxes of both platforms; this tool reads one block as its loader builds it, LIDAR_CONFIG and KEEP_FRAMES filters applied.

Boxes come from the dataset object's `infos` (training mode), names mapped by the dataset -> model ontology as
`prepare_data` maps them; every box is counted (no range or point filter, as for the other means). Read-only, CPU; it
loads the info pickle, so run it as a Slurm CPU job.

    python analysis/lyft_source_mean_sizes.py <cfg> [DATA_CONFIG | DATA_CONFIGS key, default DATA_CONFIG]
"""
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import os  # noqa: E402
os.chdir(TOOLS)
import _init_path  # noqa: E402,F401
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

cfg = cfg_from_yaml_file(sys.argv[1], EasyDict())
key = sys.argv[2] if len(sys.argv) > 2 else 'DATA_CONFIG'
dcfg = cfg.DATA_CONFIG if key == 'DATA_CONFIG' else cfg.DATA_CONFIGS[key]
assert dcfg.DATASET == 'LyftDataset', dcfg.DATASET
assert not dcfg.get('CLASS_MAPPING', {}), 'CLASS_MAPPING set: this tool does not apply it'
ds, _, _ = build_dataloader(dataset_cfg=dcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                            logger=common_utils.create_logger(), training=True, model_ontology=cfg.get('ONTOLOGY'))
to_model = ds.map_ontology_dataset_to_model or {}
sizes = {c: [] for c in cfg.CLASS_NAMES}
for info in ds.infos:
    for name, b in zip(info['gt_names'], info['gt_boxes']):
        m = to_model.get(name, name)
        if m in sizes:
            sizes[m].append(b[3:6])
print(f'Lyft {key} (LIDAR_CONFIG {dcfg.get("LIDAR_CONFIG", "all")}, KEEP_FRAMES '
      f'{(dcfg.get("KEEP_FRAMES") or {}).get("LIST", "none")}), {len(ds.infos)} TRAIN frames; ontology map '
      f'{dict((k, v) for k, v in to_model.items() if v in sizes)}')
print('mean dx / dy / dz per model class (all boxes):')
rows = []
for c in cfg.CLASS_NAMES:
    v = np.asarray(sizes[c], dtype=np.float64).reshape(-1, 3)
    ok = np.all(v > 0, axis=1) if len(v) else np.zeros(0, bool)
    mu = v[ok].mean(0) if ok.any() else np.full(3, np.nan)
    rows.append([round(float(x), 2) for x in mu])
    print(f'  {c:<11} n={len(v):7d} (degenerate {int((~ok).sum())}) [{mu[0]:.2f}, {mu[1]:.2f}, {mu[2]:.2f}]')
print(f'mean_size rows: {rows}')
mean_size = (((cfg.get('MODEL') or {}).get('POINT_HEAD') or {}).get('TARGET_CONFIG') or {}).get('BOX_CODER_CONFIG', {}).get('mean_size')
print(f'config mean_size: {mean_size}')
