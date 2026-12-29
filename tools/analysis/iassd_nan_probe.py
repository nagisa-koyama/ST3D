"""Why do IA-SSD trainings turn NaN in one step? (experiments_md 20261003_05 §5 item 164: job 43398 at iteration 3,809, and 39792
of item 120 before it: every logged loss term finite, then every weight NaN.)

Hypothesis: IASSD_Head decodes EVERY centre (exp of the log-size codes) and the corner loss then selects the positives. The
background centres' size codes are never supervised; once one exceeds ln(FLT_MAX) = 88.7, exp gives inf, and exp's backward
multiplies the zero gradient of the unselected row by that inf: 0 * inf = NaN, with a finite loss.

This probe resumes a run from a checkpoint through train.py itself (same config, data and optimizer) and, per iteration, records the
largest size code over the background and over the positive centres, whether the loss is finite, and whether the gradient of
the head's box codes (per row) and of the parameters is finite. It stops at the first non-finite gradient or after --probe_iters.
DIAGNOSIS ONLY: nothing it trains is read.

    python3 analysis/iassd_nan_probe.py <out.jsonl> <iters> --cfg_file <cfg> --ckpt <ckpt> --batch_size 6 --epochs 30 ... (train.py's own)
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _init_path  # noqa: F401,E402


def code_stats(codes, labels):
    """Largest log-size code (columns 3:6) over the background and the positive centres, and how many overflow exp()."""
    import torch
    size = codes.detach()[:, 3:6]
    pos = labels > 0
    top = lambda x: float(x.max()) if x.numel() else None
    return {'bg_max': top(size[~pos]), 'pos_max': top(size[pos]), 'n_overflow': int(torch.isinf(torch.exp(size)).any(dim=1).sum()),
            'n_overflow_pos': int(torch.isinf(torch.exp(size[pos])).any(dim=1).sum())}


def main():
    out, iters = sys.argv[1], int(sys.argv[2])
    sys.argv = ['train.py'] + sys.argv[3:]
    import torch
    import train
    import train_utils.train_utils as tu
    from pcdet.models.dense_heads.IASSD_head import IASSD_Head

    os.makedirs(os.path.dirname(out), exist_ok=True)
    f = open(out, 'w')
    state = {'it': 0, 'rec': None}
    real_loss, real_clip = IASSD_Head.get_loss, tu.clip_grad_norm_

    def get_loss(self, *a, **k):
        d = self.forward_ret_dict
        rec = code_stats(d['center_box_preds'], d['center_cls_labels'])
        rec['pos'] = int((d['center_cls_labels'] > 0).sum())
        state['rec'] = rec

        def hook(g):
            bad = ~torch.isfinite(g).all(dim=1)
            rec['grad_bad_rows'] = int(bad.sum())
            rec['grad_bad_rows_pos'] = int((bad & (d['center_cls_labels'] > 0)).sum())
        d['center_box_preds'].register_hook(hook)
        loss, tb = real_loss(self, *a, **k)
        rec['loss'] = float(loss)
        return loss, tb

    def clip(params, *a, **k):
        params = list(params)
        bad = sum(int(p.grad is not None and not torch.isfinite(p.grad).all()) for p in params)
        norm = real_clip(params, *a, **k)
        rec = dict(it=state['it'], params_bad=bad, grad_norm=float(norm), **state['rec'])
        f.write(json.dumps(rec) + '\n'); f.flush()
        state['it'] += 1
        if bad or state['it'] >= iters:
            print('PROBE END', rec, flush=True)
            f.close()
            os._exit(0)
        return norm

    IASSD_Head.get_loss, tu.clip_grad_norm_ = get_loss, clip
    train.main()


if __name__ == '__main__':
    main()
