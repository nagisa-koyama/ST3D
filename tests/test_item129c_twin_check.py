"""Item 129 (c): the twin checks of IA-SSD's seed-667 method-replication rows (experiments_md T05 §5 item 129).
These tests fail without tools/analysis/item129c_twin_check.py."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item129c_twin_check as M  # noqa: E402


def _run(**kw):
    d = dict(args={'cfg_file': 'x.yaml', 'seed': '666', 'fix_random_seed': 'True', 'run_name': 'a', 'extra_tag': 't',
                   'batch_size': '6'},
             cfg=['cfg.A: 1', 'cfg.B = edict()', 'cfg.B.C: [1, 2]'], cal=[], batch='6')
    d.update(kw)
    return d


def test_rows_name_the_five_twins_and_their_configs_exist():
    assert {r[1] for r in M.ROWS.values()} == {30413, 38634, 30445, 30447, 38635}
    assert {k: v[2] for k, v in M.ROWS.items()} == {'W2N_P': 7, 'W2N_L': 7, 'PS_P': 115, 'PS_C1': 115, 'PS_L': 115}
    for cfg, *_ in M.ROWS.values():
        assert (TOOLS / cfg).is_file(), cfg


def test_post_passes_a_row_that_differs_in_seed_run_name_and_tag_only():
    old = _run()
    new = _run(args=dict(old['args'], seed='667', run_name='b', extra_tag='u'))
    assert M.post_problems(new, old) == ([], [])


def test_post_lists_an_argument_the_twin_lacks_and_fails_one_it_lost():
    old = _run()
    new = _run(args=dict(old['args'], seed='667', ddp_sampler_seed='False'))
    assert M.post_problems(new, old) == ([], ['ddp_sampler_seed False'])
    lost = dict(old['args'], seed='667')
    del lost['batch_size']
    probs, _ = M.post_problems(_run(args=lost), old)
    assert len(probs) == 1 and 'batch_size' in probs[0]


def test_post_fails_on_seed_config_batch_and_calibration():
    old = _run(cal=[('in grid', 1000, 14468)])
    ok = dict(old['args'], seed='667')
    assert M.post_problems(_run(args=ok, cal=[('in grid', 1000, 14700)]), old)[0] == []        # 1.6 %: within 2 %
    cal = old['cal']
    for bad in (_run(args=dict(old['args']), cal=cal),                                           # seed 666
                _run(args=ok, cal=cal, cfg=['cfg.A: 2', 'cfg.B = edict()', 'cfg.B.C: [1, 2]']),   # one config line
                _run(args=ok, cal=cal, batch='12'),
                _run(args=ok, cal=[('in grid', 1000, 14800)])):                                   # 2.3 %
        probs, _ = M.post_problems(bad, old)
        assert len(probs) == 1, probs


def test_line_diff_keeps_order_and_sides():
    assert M.line_diff(['a', 'b', 'c'], ['b', 'c', 'd']) == (['a'], ['d'])
    assert M.line_diff(['a'], ['a']) == ([], [])
