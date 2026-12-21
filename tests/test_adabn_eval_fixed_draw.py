"""adabn_eval.py --eval_seed (experiments_md T05 §5 item 145): the test-time point draw is fixed, so a `none` and a `target`
scoring of one checkpoint evaluate the same points, whatever the statistics pass drew before the evaluation pass.

Item 111 showed that with --workers 0 and numpy seeded, two scorings of one IA-SSD checkpoint are bitwise identical. In
adabn_eval the statistics pass (`target`) draws from the same generators first, so the evaluation pass must be reseeded
after it. These tests use the real DataProcessor.sample_points step (the budget draw IA-SSD's configs use)."""
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from easydict import EasyDict
from torch.utils.data import DataLoader, Dataset

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: F401,E402  (the checkout's pcdet)
from pcdet.datasets.processor.data_processor import DataProcessor  # noqa: E402

import adabn_eval as AE  # noqa: E402

PCR = np.array([-75.2, -75.2, -2, 75.2, 75.2, 4], dtype=np.float32)


class Budget(Dataset):
    """Frames of `n` random points (fixed per frame) passed through sample_points to a budget, as IA-SSD's eval blocks."""

    def __init__(self, sizes, budget):
        self.sizes = sizes
        self.dp = DataProcessor([EasyDict(NAME='sample_points', NUM_POINTS={'train': budget, 'test': budget}),
                                 EasyDict(NAME='shuffle_points', SHUFFLE_ENABLED={'train': True, 'test': False})],
                                PCR, training=False, num_point_features=4)

    def __len__(self):
        return len(self.sizes)

    def __getitem__(self, i):
        pts = np.random.RandomState(100 + i).uniform(-50, 50, (self.sizes[i], 4)).astype(np.float32)
        return self.dp.forward({'points': pts})['points']


def draw(ds):
    return [b[0] for b in DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda b: b)]


def stats_pass():
    """What a statistics pass consumes: its own frames' draws, plus torch's generator."""
    draw(Budget([300, 5000, 1200], 1024))
    torch.rand(10)


@pytest.mark.parametrize('sizes', [[500, 3000, 800, 2048], [4000, 4096, 9000]])   # padding, subset and both
def test_reseed_gives_the_same_draw_after_a_statistics_pass(sizes):
    ds = Budget(sizes, 2048)
    AE.fix_eval_draw(1024)
    a = draw(ds)
    stats_pass()
    AE.fix_eval_draw(1024)
    b = draw(ds)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_without_the_reseed_the_draw_moves():
    """The check above has teeth: the statistics pass alone changes the evaluation draw."""
    ds = Budget([500, 3000, 800, 2048], 2048)
    AE.fix_eval_draw(1024)
    a = draw(ds)
    AE.fix_eval_draw(1024)
    stats_pass()
    b = draw(ds)
    assert not all(np.array_equal(x, y) for x, y in zip(a, b))


def test_another_seed_is_another_draw():
    ds = Budget([500, 3000], 2048)
    AE.fix_eval_draw(1024)
    a = draw(ds)
    AE.fix_eval_draw(1025)
    b = draw(ds)
    assert not all(np.array_equal(x, y) for x, y in zip(a, b))


def args(**kw):
    base = dict(bev_mask='none', stats='target', layers=None, stats_point_crop='none', eval_seed=None, workers=4)
    base.update(kw)
    return Namespace(**base)


def test_check_args_needs_workers_0():
    AE.check_args(args())                                   # unchanged without the flag
    AE.check_args(args(eval_seed=1024, workers=0))
    AE.check_args(args(eval_seed=1024, workers=0, stats='none'))
    for w in (1, 4):
        with pytest.raises(SystemExit, match='--eval_seed needs --workers 0'):
            AE.check_args(args(eval_seed=1024, workers=w))


def test_adabn_eval_refuses_the_flag_with_workers():
    cmd = [sys.executable, 'analysis/adabn_eval.py', '--cfg_file',
           'cfgs/da-ieee-access-analysis/item98/iassd-x4-pb-evalonly-on-waymo.yaml', '--ckpt', '/nonexistent.pth',
           '--stats', 'none', '--eval_seed', '1024']
    r = subprocess.run(cmd, cwd=TOOLS, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and '--eval_seed needs --workers 0' in (r.stderr + r.stdout)
