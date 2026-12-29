"""Item 100's rows and configs (tools/analysis/item100_adabn_rows.py; experiments_md 20261003_05 §5 item 100). CPU only, no
dataset files. As tests/test_item42_configs.py for item 42a: the block adabn_eval.py takes its statistics from
(DATA_CONFIG_TAR, TRAIN split) is the target oracle's, carries no key that perturbs points or labels, and the evaluation
config builds the model each checkpoint was trained with."""
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401
import item100_adabn_rows as m  # noqa: E402
from test_item42_configs import PERTURBING, keys_anywhere, plain  # noqa: E402

ORACLE = {'Y': m.EVAL['Y'], 'G': m.EVAL['G']}
_CACHE = {}


def resolved(path):
    from pcdet.config import cfg_from_yaml_file
    if path not in _CACHE:
        _CACHE[path] = cfg_from_yaml_file(path, EasyDict())
    return _CACHE[path]


def test_row_table_covers_the_design():
    want = {'Y': {'O', 'C1'}, 'G': {'O', 'P', 'L', 'C1'}}
    for part, rows in want.items():
        for row in rows:
            seeds = sorted(r[2] for r in m.ROWS if r[0] == part and r[1] == row and r[6] == 'target')
            assert seeds == [666, 667], (part, row, seeds)
        first = [r for r in m.ROWS if r[0] == part][0]
        assert (first[1], first[2], first[6]) == ('O', 666, 'none')          # the procedure check goes first
    tags = [m.tag(r[0], r[1], r[2], r[3], r[6]) for r in m.ROWS]
    assert len(set(tags)) == len(tags)                                    # per-row output dirs
    assert len({str(m.result_pkl(r[0], r[1], r[2], r[3], r[4], r[6])) for r in m.ROWS}) == len(m.ROWS)


@pytest.mark.parametrize('part', ['Y', 'G'])
def test_statistics_block_is_the_unperturbed_target_train_split(monkeypatch, part):
    monkeypatch.chdir(TOOLS)
    cfg = resolved(m.EVAL[part])
    assert cfg.get('DATA_CONFIG_TAR', None), 'adabn_eval would read DATA_CONFIG'
    block = plain(cfg.DATA_CONFIG_TAR)
    assert not (keys_anywhere(block) & set(PERTURBING)), keys_anywhere(block) & set(PERTURBING)
    assert not any(k.startswith('HIST') or 'DENSITY' in k or 'CALIB' in k for k in keys_anywhere(block))
    assert block['DATA_SPLIT']['train'] == 'train'
    names = [p['NAME'] for p in block['DATA_PROCESSOR']]
    assert not any('sample' in n or 'drop' in n or 'thin' in n for n in names), names
    if part == 'Y':
        assert block['LIDAR_CONFIG'] == 64 and block['DATASET'] == 'LyftDataset'
    else:
        assert block['DATASET'] == 'PandasetDataset' and block['LIDAR_DEVICE'] == 1     # 1 = flash (PandarGT)


@pytest.mark.parametrize('row', m.ROWS, ids=lambda r: m.tag(r[0], r[1], r[2], r[3], r[6]))
def test_each_training_config_keeps_the_evaluation_block_and_model(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    part, _, _, _, _, train_cfg, _ = row
    ev, tr = resolved(m.EVAL[part]), resolved(train_cfg)
    assert plain(ev.MODEL) == plain(tr.MODEL)
    assert list(ev.CLASS_NAMES) == list(tr.CLASS_NAMES)
    if part == 'Y' or train_cfg != m.ORACLE_TRAIN_G:   # the swap rows were scored in-run through this same block
        assert plain(tr.DATA_CONFIG_TAR) == plain(ev.DATA_CONFIG_TAR)


def test_rule_a_rows_are_pandargt_in_the_cone():
    import json
    rows = json.loads(__import__('subprocess').check_output(
        [sys.executable, str(TOOLS / 'analysis' / 'item100_adabn_rows.py'), '--rule_a_json']))
    assert len(rows) == 9 and all(r[2] == 1 and r[3] is True for r in rows)
    assert all(r[1].endswith('/result.pkl') and '/centerpoint-pandaset-flash2flash/i100_G_' in r[1] for r in rows)
