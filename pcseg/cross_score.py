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
def evaluate_cross(model, loader, n_raw, n_pred, device):
    """Returns (frame keys, [F, n_raw, n_pred] int32). `loader` is an eval loader whose class map is the raw identity, so
    origin_segment is the raw label. fp32 and argmax per voxel, spread to the points, as engine.evaluate."""
    model.eval()
    keys, tables = [], []
    for batch in loader:
        b = to_device(batch, device)
        logits = model(b).float()
        if logits.shape[1] != n_pred:
            raise ValueError('the model has %d outputs, not %d' % (logits.shape[1], n_pred))
        pred = logits.argmax(1)[b['inverse'].to(device)].cpu().numpy()
        raw = batch['origin_segment'].numpy()
        ends = batch['origin_offset'].tolist()
        for key, a, z in zip(batch['frame_key'], [0] + ends[:-1], ends):
            keys.append(key)
            tables.append(count_table(pred[a:z], raw[a:z], n_raw, n_pred).astype(np.int32))
    return keys, np.stack(tables)


def merge(table, raw_map, pred_names, pred_to_name):
    """[C, C] confusion matrix (rows = ground truth) of `raw_map`'s classes from a [raw, pred] count table.

    raw_map: a class_map.ClassMap of the target's raw labels; raw labels it ignores leave the score.
    pred_to_name: {model class name: common class name} for EVERY model class (an output left out would drop wrong
    predictions from the union)."""
    table = np.asarray(table)
    if table.shape != (len(raw_map.lut), len(pred_names)):
        raise ValueError('table %s, expected (%d, %d)' % (table.shape, len(raw_map.lut), len(pred_names)))
    if set(pred_to_name) != set(pred_names):
        raise ValueError('output table does not cover the model classes: %s' % sorted(set(pred_to_name) ^ set(pred_names)))
    index = {n: i for i, n in enumerate(raw_map.names)}
    rows = raw_map(np.arange(table.shape[0]))
    cols = np.array([index[pred_to_name[n]] for n in pred_names])
    out = np.zeros((len(index), len(index)), dtype=np.int64)
    keep = rows != IGNORE
    np.add.at(out, (rows[keep][:, None], cols[None, :]), table[keep].astype(np.int64))
    return out
