"""Only the last checkpoint of a run goes to W&B, every epoch stays on local disk (user, 2026-12-30).

Until then `--max_ckpt_save_num` was 100: a 115-epoch run deleted epochs 1-15 locally and only W&B had them.
"""
import ast
import fnmatch
import re
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

from pcdet.utils.common_utils import wandb_ckpt_settings

TOOLS = Path(__file__).resolve().parent.parent / 'tools'
sys.path.insert(0, str(TOOLS))


def uploaded(epochs, interval=1, **kw):
    globs = wandb_ckpt_settings(epochs, interval, **kw).ignore_globs
    saved = [e for e in range(1, epochs + 1) if e % interval == 0]
    return [e for e in saved if not any(fnmatch.fnmatch('ckpt/checkpoint_epoch_%d.pth' % e, g) for g in globs)]


@pytest.mark.parametrize('epochs,interval,want', [(20, 1, [20]), (1, 1, [1]), (100, 1, [100]), (10, 3, [9]), (152, 1, [152])])
def test_only_the_last_saved_epoch_is_uploaded(epochs, interval, want):
    assert uploaded(epochs, interval) == want


def test_upload_all_flag_keeps_every_epoch():
    assert uploaded(5, upload_all=True) == [1, 2, 3, 4, 5]


def test_other_files_are_not_ignored():
    globs = wandb_ckpt_settings(20).ignore_globs
    for name in ('output.log', 'config.yaml', 'ps_label/ps_label_e1.pkl', 'log_train_20261230-000000.txt'):
        assert not any(fnmatch.fnmatch(name, g) for g in globs)


@pytest.mark.parametrize('script', ['train.py', 'adaptive_train.py'])
def test_entry_points_pass_the_settings_after_epochs_is_set(script):
    src = (TOOLS / script).read_text()
    inits = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'wandb.init']
    assert len(inits) == 1
    kw = {k.arg: ast.unparse(k.value) for k in inits[0].keywords}
    assert kw['settings'] == \
        'common_utils.wandb_ckpt_settings(args.epochs, args.ckpt_save_interval, args.wandb_upload_all_ckpts)'
    assert src.index('args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS') < src.index('wandb.init(')


def parser_default(script, option):
    for n in ast.walk(ast.parse((TOOLS / script).read_text())):
        if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'add_argument' and n.args[0].value == option:
            return {k.arg: k.value for k in n.keywords}['default'].value
    raise AssertionError(option)


def run_loop(script, epochs, ckpt_dir, keep):
    """The real training loop and checkpoint writer of the entry point; only the epoch itself is a stub."""
    model = torch.nn.Linear(1, 1)
    common = dict(model=model, optimizer=torch.optim.SGD(model.parameters(), 0.1), model_func=None, lr_scheduler=None,
                  optim_cfg=None, start_epoch=0, total_epochs=epochs, start_iter=0, rank=0, tb_log=None,
                  ckpt_save_dir=ckpt_dir, max_ckpt_save_num=keep)
    if script == 'train.py':
        from train_utils import train_utils as module
        with mock.patch.object(module, 'train_one_epoch', return_value=1), mock.patch.object(module.wandb, 'save'):
            module.train_model(model_teacher=None, train_loaders=[[0]], target_loader=None, ps_label_dir=None, **common)
    else:
        from train_utils import train_utils, train_utils_adaptive as module
        with mock.patch.object(module, 'train_one_epoch_adaptive', return_value=(1, None, None)), \
                mock.patch.object(train_utils.wandb, 'save'):
            module.train_model_adaptive(source_loader=[0], target_loader=[0], grl_scheduler=None, **common)
    return sorted(int(re.search(r'epoch_(\d+)', p.name).group(1)) for p in ckpt_dir.glob('*.pth'))


@pytest.mark.parametrize('script', ['train.py', 'adaptive_train.py'])
def test_every_epoch_stays_on_local_disk(script, tmp_path):
    keep = parser_default(script, '--max_ckpt_save_num')
    assert run_loop(script, 115, tmp_path, keep) == list(range(1, 116))


def test_the_loop_check_sees_a_deleted_epoch(tmp_path):
    """The old default of 100 fails the check above, so the check can fail."""
    assert len(run_loop('train.py', 115, tmp_path, 100)) == 100


@pytest.mark.parametrize('script', ['train.py', 'adaptive_train.py'])
def test_the_parser_value_reaches_the_loop(script):
    assert 'max_ckpt_save_num=args.max_ckpt_save_num' in (TOOLS / script).read_text()


def test_the_default_exceeds_every_config():
    keep = min(parser_default(s, '--max_ckpt_save_num') for s in ('train.py', 'adaptive_train.py'))
    epochs = [int(m) for p in (TOOLS / 'cfgs').rglob('*.yaml')
              for m in re.findall(r'^\s*NUM_EPOCHS:\s*(\d+)', p.read_text(), re.M)]
    assert len(epochs) > 100 and max(epochs) < keep
