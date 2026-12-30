"""Intermediate epochs lose their optimizer state, never their weights, and cannot be resumed from by accident."""
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from pcdet.models.detectors.detector3d_template import Detector3DTemplate
from pcdet.utils import ckpt_strip

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))


def make(path, epoch=1):
    net = torch.nn.Sequential(torch.nn.Linear(40, 40), torch.nn.BatchNorm1d(40))
    opt = torch.optim.Adam(net.parameters())
    net(torch.randn(8, 40)).sum().backward()
    opt.step()
    with torch.no_grad():
        net[0].weight[0, 0] = float('nan')  # must survive and must not fail the comparison
    torch.save({'epoch': epoch, 'it': 7, 'model_state': net.state_dict(), 'optimizer_state': opt.state_dict(),
                'version': 'v'}, path)
    return net, opt


def test_weights_are_identical_and_the_file_shrinks(tmp_path):
    p = tmp_path / 'checkpoint_epoch_1.pth'
    net, _ = make(p)
    os.utime(p, (1000, 1000))
    size = p.stat().st_size
    saved = ckpt_strip.strip_optimizer_state(p)
    new = torch.load(p, weights_only=False)
    assert ckpt_strip._same(dict(net.state_dict()), dict(new['model_state']))
    assert (new['epoch'], new['it'], new['version'], new['optimizer_state']) == (1, 7, 'v', None)
    assert saved == size - p.stat().st_size and saved > size / 3
    assert p.stat().st_mtime == 1000 and os.listdir(tmp_path) == [p.name]
    assert ckpt_strip.strip_optimizer_state(p) == 0


def test_a_failed_write_leaves_the_original(tmp_path):
    p = tmp_path / 'checkpoint_epoch_1.pth'
    make(p)
    old = p.read_bytes()
    with mock.patch.object(ckpt_strip.torch, 'save', side_effect=OSError('disk full')), pytest.raises(OSError):
        ckpt_strip.strip_optimizer_state(p)
    with mock.patch.object(ckpt_strip, '_same', return_value=False), pytest.raises(IOError):
        ckpt_strip.strip_optimizer_state(p)
    assert p.read_bytes() == old and os.listdir(tmp_path) == [p.name]


def test_the_comparison_sees_one_changed_value():
    a = {'w': torch.zeros(3)}
    assert not ckpt_strip._same(a, {'w': torch.tensor([0., 0., 1e-7])})
    assert not ckpt_strip._same(a, {'w': torch.zeros(3, dtype=torch.float64)})


def test_the_trainer_keeps_the_newest_three_resumable(tmp_path):
    from train_utils import train_utils
    with mock.patch.object(train_utils.wandb, 'save'):
        for e in range(1, 13):
            net, opt = make(tmp_path / 'x.pth')
            train_utils.save_checkpoint(train_utils.checkpoint_state(net, opt, e, e),
                                        filename=tmp_path / ('checkpoint_epoch_%d' % e))
    full = [e for e in range(1, 13)
            if torch.load(tmp_path / ('checkpoint_epoch_%d.pth' % e), weights_only=False)['optimizer_state'] is not None]
    assert full == [10, 11, 12]


def test_a_failed_strip_does_not_stop_the_training(tmp_path):
    for e in range(1, 5):
        (tmp_path / ('checkpoint_epoch_%d.pth' % e)).write_bytes(b'broken')
    ckpt_strip.strip_older_epochs(tmp_path)
    assert len(os.listdir(tmp_path)) == 4


def test_resuming_from_a_stripped_epoch_is_refused(tmp_path):
    p = tmp_path / 'checkpoint_epoch_1.pth'
    net, opt = make(p)
    model = SimpleNamespace(_load_state_dict=lambda s, strict: net.load_state_dict(s, strict=strict))
    load = Detector3DTemplate.load_params_with_optimizer
    log = logging.getLogger('t')
    assert load(model, str(p), to_cpu=True, optimizer=opt, logger=log) == (7, 1)
    ckpt_strip.strip_optimizer_state(p)
    with pytest.raises(RuntimeError, match='no optimizer state'):
        load(model, str(p), to_cpu=True, optimizer=opt, logger=log)
    assert load(model, str(p), to_cpu=True, optimizer=None, logger=log) == (7, 1)
