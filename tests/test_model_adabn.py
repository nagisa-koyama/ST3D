"""SELF_TRAIN.MODEL_ADABN (pcdet/utils/adabn_utils.apply_model_adabn; experiments_md 20261003_05 §5 item 126): a DSNorm
student that labels for itself starts with its TARGET statistics re-estimated on target TRAIN clouds and its SOURCE
statistics as stored. Pins: the target set equals a plain AdaBN pass of the same network on the same batches; the source
set and every parameter are unchanged; pseudo-labelling (set_ds_target, eval) then normalises as the AdaBN'd plain network;
the refusals; the resume skip; the generators' key handling."""
import functools
import logging
from pathlib import Path

import pytest
import torch
from easydict import EasyDict

from pcdet.models.model_utils.dsnorm import DSNorm, set_ds_target
from pcdet.utils import adabn_utils

LOG = logging.getLogger('test_model_adabn')
ROOT = Path(__file__).resolve().parent.parent


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3, 3)
        self.bn = torch.nn.BatchNorm1d(3, momentum=0.01)

    def forward(self, batch):
        return self.bn(self.lin(batch['x']))


def _plain():
    torch.manual_seed(0)
    m = Toy()
    with torch.no_grad():
        m.lin.weight.copy_(torch.eye(3) * 1.5)
        m.lin.bias.fill_(0.2)
        m.bn.running_mean.fill_(-1.0)      # "source" statistics as stored
        m.bn.running_var.fill_(0.5)
    return m


def _loader(mean=6.0, n=30):
    g = torch.Generator().manual_seed(3)
    return [{'x': torch.randn(8, 3, generator=g) * 2.0 + mean} for _ in range(n)]


def _cfg(**st):
    return EasyDict({'CLASS_NAMES': ['Car'], 'DATA_CONFIG_TAR': {}, 'SELF_TRAIN': dict({'DSNORM': True, 'TEACHER_IS_STUDENT': True,
                                                                'MODEL_ADABN': {'FRAMES': 1000, 'MIX': 1}}, **st)})


@pytest.fixture
def cpu_adabn(monkeypatch):
    """adapt_teacher's own code with the target train loader replaced by fixed batches, on CPU."""
    batches = _loader()
    monkeypatch.setattr(adabn_utils, 'train_split_stats_loader', lambda *a, **k: batches)
    monkeypatch.setattr(adabn_utils, 'reestimate_bn', functools.partial(adabn_utils.reestimate_bn, to_gpu=False))
    return batches


def test_target_set_equals_plain_adabn_source_set_and_weights_unchanged(cpu_adabn):
    plain = _plain().eval()
    adabn_utils.reestimate_bn(plain, cpu_adabn)          # the cut passes' labeller: one plain set, AdaBN'd
    ds = DSNorm.convert_dsnorm(_plain())
    src = (ds.bn.running_mean_source.clone(), ds.bn.running_var_source.clone())
    params = {n: p.clone() for n, p in ds.named_parameters()}
    assert adabn_utils.apply_model_adabn(ds, _cfg(), False, False, LOG)
    assert torch.allclose(ds.bn.running_mean_target, plain.bn.running_mean, atol=1e-6)
    assert torch.allclose(ds.bn.running_var_target, plain.bn.running_var, atol=1e-6)
    assert torch.equal(ds.bn.running_mean_source, src[0]) and torch.equal(ds.bn.running_var_source, src[1])
    assert all(torch.equal(p, params[n]) for n, p in ds.named_parameters())
    # pass 0: the labeller switches every DSNorm layer to its target set, in eval mode
    ds.apply(set_ds_target)
    ds.eval()
    x = {'x': torch.randn(5, 3)}
    assert torch.allclose(ds(x), plain(x), atol=1e-5)


def test_checksum_is_the_sum_of_the_target_sets(cpu_adabn):
    ds = DSNorm.convert_dsnorm(_plain())
    adabn_utils.apply_model_adabn(ds, _cfg(), False, False, LOG)
    want = float(ds.bn.running_mean_target.double().sum() + ds.bn.running_var_target.double().sum())
    assert abs(adabn_utils.target_stats_checksum(ds) - want) < 1e-9


@pytest.mark.parametrize('cfg, teacher, words', [
    (_cfg(DSNORM=False), False, 'needs SELF_TRAIN.DSNORM'),
    (_cfg(), True, 'separate teacher'),
    (_cfg(TEACHER_ADABN={'FRAMES': 1000}), False, 'separate teacher'),
    (_cfg(MODEL_ADABN={'FRAMES': 1000, 'MIX': 1, 'LAYERS': '^bn$'}), False, 'no LAYERS'),
])
def test_refusals(cfg, teacher, words):
    with pytest.raises(ValueError, match=words):
        adabn_utils.apply_model_adabn(DSNorm.convert_dsnorm(_plain()), cfg, teacher, False, LOG)


def test_skipped_on_resume_and_absent_key_changes_nothing(cpu_adabn):
    ds = DSNorm.convert_dsnorm(_plain())
    before = ds.bn.running_mean_target.clone()
    assert not adabn_utils.apply_model_adabn(ds, _cfg(), False, True, LOG)
    assert not adabn_utils.apply_model_adabn(ds, EasyDict({'SELF_TRAIN': {'DSNORM': True}}), False, False, LOG)
    assert not adabn_utils.apply_model_adabn(ds, EasyDict({}), False, False, LOG)
    assert torch.equal(ds.bn.running_mean_target, before)


def test_train_py_applies_it_after_the_pretrained_load_and_before_ddp():
    src = (ROOT / 'tools' / 'train.py').read_text()
    load = src.index("model.load_params_from_file(filename=args.pretrained_model,")
    hook = src.index('apply_model_adabn(model, cfg, model_teacher is not None, args.ckpt is not None')
    ddp = src.index('model = nn.parallel.DistributedDataParallel(model')
    assert load < hook < ddp


def test_generators_read_model_adabn():
    gen = (ROOT / 'tools/analysis/pseudo_label_threshold/generate_pseudo_labels.py').read_text()
    assert "teacher_cfg = cfg.MODEL if self_labelling else cfg.SELF_TRAIN.MODEL_TEACHER" in gen
    assert "('MODEL_ADABN' if self_labelling and cfg.SELF_TRAIN.get('MODEL_ADABN', None) else None)" in gen
    ada = (ROOT / 'tools/analysis/pseudo_label_threshold/gen_adapted_teacher_pass.py').read_text()
    assert "key = 'TEACHER_ADABN' if stats_cfg.SELF_TRAIN.get('TEACHER_ADABN', None) else 'MODEL_ADABN'" in ada
