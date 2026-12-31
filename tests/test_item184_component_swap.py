"""Item 184 B: a centre that is no point of the grouped cloud belongs to its own group; the arms take the clouds that their names say."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools')); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.item184_component_swap import ARMS, CKPT, JOB, with_self


def group(rows):
    return torch.tensor(rows, dtype=torch.float32).t()[None, :, None, :]       # (1, 3, 1, K)


def test_empty_ball_becomes_the_centre_alone():
    y = with_self(group([[30., 2, 0]] * 4), 0.8); assert (y == 0).all()


def test_short_ball_gets_the_centre_in_its_last_repeat():
    x = group([[.1, 0, 0], [.2, 0, 0], [.1, 0, 0], [.1, 0, 0]]); y = with_self(x, 0.8)
    assert torch.equal(y[..., :3], x[..., :3]) and (y[..., 3] == 0).all() and (x[..., 3] != 0).any()


def test_full_ball_is_unchanged():
    x = group([[.1, 0, 0], [.2, 0, 0], [.3, 0, 0], [.4, 0, 0]]); assert torch.equal(with_self(x, 0.8), x)


def test_arms_and_rows():
    assert ARMS['OT'] == 'OT' and ARMS['TO'] == 'TO' and ARMS['CAP'] == ARMS['N4'] == ARMS['TT'] == 'TT' and set(CKPT) == set(JOB)
