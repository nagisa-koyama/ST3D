"""Drop the optimizer state (two thirds of a checkpoint) from an intermediate epoch; the weights stay (user, 2026-12-30).

A stripped checkpoint scores exactly as before but cannot be resumed from: `load_params_with_optimizer` refuses it.
"""
import os
import re

import torch

STRIPPED = 'optimizer_stripped'
KEEP_FULL = 3  # the newest epochs of a run stay resumable


def _same(a, b):
    """Equal in type, dtype, shape and bytes (NaN equals NaN)."""
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and \
            a.contiguous().numpy().tobytes() == b.contiguous().numpy().tobytes()
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def strip_optimizer_state(path):
    """Rewrite `path` without its optimizer state. Returns the bytes saved, 0 if there was none.

    The new file is written beside the old one, read back and compared, and only then renamed over it, so a crash or a
    full disk leaves the old file as it was. The modification time is kept (the trainers sort by it).
    """
    path = str(path)
    before = os.stat(path)
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('optimizer_state') is None:
        return 0
    state['optimizer_state'] = None
    state[STRIPPED] = True
    tmp = path + '.strip_tmp'
    try:
        with open(tmp, 'wb') as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        if not _same(state, torch.load(tmp, map_location='cpu', weights_only=False)):
            raise IOError('the rewritten checkpoint differs from the original: %s' % path)
        os.utime(tmp, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.chmod(tmp, before.st_mode & 0o777)
        after = os.stat(tmp).st_size
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return before.st_size - after


def strip_older_epochs(ckpt_dir, keep_full=KEEP_FULL):
    """Called after each save: strip the epoch that has just left the newest `keep_full`. Never stops a training."""
    epochs = sorted((int(m.group(1)), n) for n in os.listdir(str(ckpt_dir))
                    if (m := re.fullmatch(r'checkpoint_epoch_(\d+)\.pth', n)))
    if len(epochs) <= keep_full:
        return
    path = os.path.join(str(ckpt_dir), epochs[-keep_full - 1][1])
    try:
        strip_optimizer_state(path)
    except Exception as e:
        print('WARNING: optimizer state not stripped from %s: %r' % (path, e))
