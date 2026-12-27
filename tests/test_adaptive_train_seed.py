"""adaptive_train.py fixed the seed at 666, so a UADA3D row had no second seed (experiments_md T05 item 163).

--seed (default 666, every earlier run's) reaches set_random_seed, and --ddp_sampler_seed hands it to BOTH domains' training samplers;
without the flag the samplers get None, torch's seed 0, as before. Fails on the code before 2026-12-27.
"""
import ast
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parent.parent / 'tools'
sys.path.insert(0, str(TOOLS))

import adaptive_train  # noqa: E402

CFG = 'cfgs/da-ieee-access/centerpoint-uada3d-nuscenes2kitti.yaml'


def parse(monkeypatch, *extra):
    monkeypatch.setattr(sys, 'argv', ['adaptive_train.py', '--cfg_file', CFG, *extra])
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return adaptive_train.parse_config()[0]
    finally:
        os.chdir(cwd)


def test_defaults_are_the_historical_run(monkeypatch):
    a = parse(monkeypatch, '--fix_random_seed')
    assert a.seed == 666 and a.ddp_sampler_seed is False and adaptive_train.train_sampler_seed(a) is None


def test_second_seed(monkeypatch):
    a = parse(monkeypatch, '--fix_random_seed', '--seed', '667', '--ddp_sampler_seed')
    assert a.seed == 667 and adaptive_train.train_sampler_seed(a) == 667


def test_main_seeds_with_the_argument():
    calls = [n for n in ast.walk(ast.parse((TOOLS / 'adaptive_train.py').read_text()))
             if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'set_random_seed']
    assert [ast.unparse(c.args[0]) for c in calls] == ['args.seed']


@pytest.mark.parametrize('flag,want', [(False, None), (True, 667)])
def test_both_domains_get_the_sampler_seed(monkeypatch, flag, want):
    got = []
    monkeypatch.setattr(adaptive_train, 'build_dataloader', lambda **k: got.append((k['dataset_cfg'], k['sampler_seed'])))
    monkeypatch.setattr(adaptive_train, 'assert_target_labels_are_not_used', lambda *a: None)
    cfg = EasyDict(DATA_CONFIG='source', DATA_CONFIG_TAR='target', CLASS_NAMES=['Car'], ONTOLOGY='kitti')
    args = Namespace(batch_size=12, workers=0, merge_all_iters_to_one_epoch=False, epochs=1, seed=667, ddp_sampler_seed=flag)
    adaptive_train.build_domain_dataloaders(cfg, args, True, None)
    assert got == [('source', want), ('target', want)]
