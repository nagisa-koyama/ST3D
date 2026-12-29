"""Item 156's check (tools/analysis/item156_check.py): only the declared budget and bookkeeping lines may differ from the twin."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item156_check as K  # noqa: E402

DP = "cfg.DATA_CONFIG.DATA_PROCESSOR: [{'NAME': 'sample_points', 'NUM_POINTS': {'train': %d, 'test': %d}}]"
TWIN = ['cfg._BASE_CONFIG_: a.yaml', DP % (16384, 16384), 'cfg.MODEL.X: 1', 'cfg.TAG: old', 'cfg.EXP_GROUP_PATH: g']
NEW = ['cfg._BASE_CONFIG_: b.yaml', DP % (20480, 20480), 'cfg.MODEL.X: 1', 'cfg.TAG: new', 'cfg.EXP_GROUP_PATH: h']


def parsed(cfg, seed='666', extra=None, batch='6 (6 per GPU x 1 GPU)'):
    args = {'seed': seed, 'fix_random_seed': 'True', 'run_name': 'r', 'extra_tag': 'e', 'cfg_file': 'c', 'epochs': '7'}
    args.update(extra or {})
    return dict(args=args, cfg=cfg, cal=[], batch=batch)


def test_declared_change_passes():
    assert K.config_problems(NEW, TWIN, 16384, 20480) == ([], [])


def test_a_model_change_fails():
    bad = NEW[:2] + ['cfg.MODEL.X: 2'] + NEW[3:]
    n, o = K.config_problems(bad, TWIN, 16384, 20480)
    assert n == ['cfg.MODEL.X: 2'] and o == ['cfg.MODEL.X: 1']


def test_unchanged_budget_fails():
    n, _ = K.config_problems(TWIN, TWIN, 16384, 20480)
    assert n


def test_wrong_new_budget_fails():
    bad = [NEW[0], DP % (24576, 24576)] + NEW[2:]
    n, _ = K.config_problems(bad, TWIN, 16384, 20480)
    assert n


def test_post_allows_names_and_cfg_file_only():
    new = parsed(NEW, extra={'run_name': 'r2', 'extra_tag': 'e2', 'cfg_file': 'c2', 'ddp_sampler_seed': 'False'})
    old = parsed(TWIN)
    del old['args']['cfg_file']
    old['args']['cfg_file'] = 'c'
    probs, listed = K.post_problems(new, old, 666, 16384, 20480)
    assert probs == [] and listed == ['ddp_sampler_seed False']
    new2 = parsed(NEW, extra={'epochs': '8'})
    probs, _ = K.post_problems(new2, old, 666, 16384, 20480)
    assert probs and 'epochs' in probs[0]


def test_post_checks_seed_and_batch():
    probs, _ = K.post_problems(parsed(NEW, seed='667'), parsed(TWIN), 666, 16384, 20480)
    assert probs
    probs, _ = K.post_problems(parsed(NEW, batch='3'), parsed(TWIN), 666, 16384, 20480)
    assert probs


def test_rows_point_at_the_recorded_twins():
    assert K.ROWS['W2N'][4] == {666: 30413, 667: 40092} and K.ROWS['PS'][4] == {666: 30445, 667: 40094}
    assert K.ROWS['W2N'][1:3] == (16384, 20480) and K.ROWS['PS'][1:3] == (20480, 24576)


def test_x4_rows_allow_the_same_lines_in_another_order_and_nothing_else():
    swapped = [NEW[0], NEW[2], NEW[1]] + NEW[3:]
    probs = K.config_problems(swapped, TWIN, 16384, 20480)
    assert probs == ([K.ORDER], [])
    assert K.split_order(probs, False) == (probs, False)              # item 156's own rows stay strict
    assert K.split_order(probs, True) == (([], []), True)
    changed = [NEW[0], 'cfg.MODEL.X: 2', NEW[1]] + NEW[3:]
    probs = K.config_problems(changed, TWIN, 16384, 20480)
    assert K.split_order(probs, True) == (probs, False) and probs[0]
    old = parsed(TWIN)
    assert K.post_problems(parsed(swapped), old, 666, 16384, 20480)[0]
    assert K.post_problems(parsed(swapped), old, 666, 16384, 20480, order_ok=True) == ([], [K.ORDER])


def test_item_160b_rows_point_at_table_3s_runs():
    assert K.ROWS['X4W'][1:] == (16384, 20480, 7, {666: 38482, 667: 39299})
    assert K.ROWS['X4P64'][1:] == (20480, 24576, 115, {666: 38612, 667: 39301})
    assert set(K.ORDER_OK) == {'X4W', 'X4P64'}
