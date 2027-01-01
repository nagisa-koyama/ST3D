"""Score a segmentation model on another dataset's points, whose class list is not the model's (experiments_md
episodes/20261227_02 §5.1).

The score is stored as one count table per frame, rows = the target dataset's RAW label, columns = the model's class with
the largest output. Every class table (3DLabelProp's 8 classes, a table of annotation guides) is then a sum of rows and
columns (`merge`), so one evaluation serves all of them, and no table is chosen at evaluation time.
"""
import numpy as np
import torch

from . import IGNORE
from .engine import to_device


def count_table(pred, raw, n_raw, n_pred):
    """[n_raw, n_pred] int64 counts of (raw label, predicted class). Every point has a raw label: nothing is ignored
    here, and a label or class outside its range raises (a negative one would wrap)."""
    pred = np.asarray(pred).reshape(-1).astype(np.int64)
    raw = np.asarray(raw).reshape(-1).astype(np.int64)
    if pred.shape != raw.shape:
        raise ValueError('%d predictions for %d labels' % (len(pred), len(raw)))
    if len(raw) and (raw.min() < 0 or raw.max() >= n_raw):
        raise ValueError('raw label outside [0, %d)' % n_raw)
    if len(pred) and (pred.min() < 0 or pred.max() >= n_pred):
        raise ValueError('prediction outside [0, %d)' % n_pred)
    return np.bincount(raw * n_pred + pred, minlength=n_raw * n_pred).reshape(n_raw, n_pred)


@torch.no_grad()
def evaluate_cross(model, loader, n_raw, n_pred, device, unlabelled=False, allowed=None):
    """Returns (frame keys, [F, n_raw, n_pred] int32). `loader` is an eval loader whose class map is the raw identity, so
    origin_segment is the raw label. fp32 and argmax per voxel, spread to the points, as engine.evaluate.
    unlabelled: the data set says that some points have no label at all (WaymoSeg's four side LiDARs, KITTI-360's points far
    from an annotated one); they carry IGNORE and leave the counts. Without it a negative label still raises.
    allowed (optional): model classes; a second [F, n_raw, n_pred] table is then returned, the largest output among these alone, for a
    protocol that removes the outputs without a counterpart before it takes the largest (TTYD's)."""
    model.eval()
    keys, tables, second = [], [], []
    if allowed is not None:
        outside = torch.ones(n_pred, dtype=torch.bool, device=device)
        outside[torch.as_tensor(sorted(allowed), device=device)] = False
    for batch in loader:
        b = to_device(batch, device)
        logits = model(b).float()
        if logits.shape[1] != n_pred:
            raise ValueError('the model has %d outputs, not %d' % (logits.shape[1], n_pred))
        inverse = b['inverse'].to(device)
        pred = logits.argmax(1)[inverse].cpu().numpy()
        pred2 = None if allowed is None else logits.masked_fill(outside, float('-inf')).argmax(1)[inverse].cpu().numpy()
        raw = batch['origin_segment'].numpy()
        ends = batch['origin_offset'].tolist()
        for key, a, z in zip(batch['frame_key'], [0] + ends[:-1], ends):
            r = raw[a:z]
            has = r != IGNORE if unlabelled else slice(None)
            keys.append(key)
            tables.append(count_table(pred[a:z][has], r[has], n_raw, n_pred).astype(np.int32))
            if allowed is not None:
                second.append(count_table(pred2[a:z][has], r[has], n_raw, n_pred).astype(np.int32))
    return (keys, np.stack(tables)) if allowed is None else (keys, np.stack(tables), np.stack(second))


def merge(table, raw_map, pred_names, pred_to_name, raw_ids=None):
    """[C, C] confusion matrix (rows = ground truth) of `raw_map`'s classes from a [raw, pred] count table.

    raw_map: a class_map.ClassMap of the target's raw labels; raw labels it ignores leave the score.
    pred_to_name: {model class name: common class name} for EVERY model class (an output left out would drop wrong
    predictions from the union).
    raw_ids: the raw id of each row, for a data set whose ids are not 0..n-1 (SemanticKITTI: SEMANTICKITTI_LABELS' keys)."""
    table = np.asarray(table)
    n = len(raw_map.lut) if raw_ids is None else len(raw_ids)
    if table.shape != (n, len(pred_names)):
        raise ValueError('table %s, expected (%d, %d)' % (table.shape, n, len(pred_names)))
    if set(pred_to_name) != set(pred_names):
        raise ValueError('output table does not cover the model classes: %s' % sorted(set(pred_to_name) ^ set(pred_names)))
    index = {n: i for i, n in enumerate(raw_map.names)}
    rows = raw_map(np.arange(n) if raw_ids is None else np.asarray(list(raw_ids)))
    cols = np.array([index[pred_to_name[n]] for n in pred_names])
    out = np.zeros((len(index), len(index)), dtype=np.int64)
    keep = rows != IGNORE
    np.add.at(out, (rows[keep][:, None], cols[None, :]), table[keep].astype(np.int64))
    return out
