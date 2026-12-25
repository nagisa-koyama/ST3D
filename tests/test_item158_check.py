"""Item 158's check (tools/analysis/item158_check.py): only the declared DISABLE_AUG_LIST and bookkeeping lines may differ
from the reference; key order may change inside a block, never the block (dataset) order; seed, sync_bn and the sampler
seed must match the reference's recipe."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item158_check as K  # noqa: E402

DIS = "cfg.DATA_CONFIGS.%s.DATA_AUGMENTOR.DISABLE_AUG_LIST: %s"
BLOCKS = ('DATA_CONFIGS.N8', 'DATA_CONFIGS.N15')
REF = ['cfg._BASE_CONFIG_: a.yaml', 'cfg.DATA_CONFIGS.N8.MAX_SWEEPS: 22', DIS % ('N8', K.OLD),
       'cfg.DATA_CONFIGS.N15.MAX_SWEEPS: 17', DIS % ('N15', K.OLD), 'cfg.MODEL.X: 1', 'cfg.TAG: old']
NEW = ['cfg._BASE_CONFIG_: b.yaml', DIS % ('N8', K.NEW), 'cfg.DATA_CONFIGS.N8.MAX_SWEEPS: 22',
       DIS % ('N15', K.NEW), 'cfg.DATA_CONFIGS.N15.MAX_SWEEPS: 17', 'cfg.MODEL.X: 1', 'cfg.TAG: new']


def parsed(cfg, seed='666', extra=None, batch='6 (3 per GPU x 2 GPUs)'):
    args = {'seed': seed, 'fix_random_seed': 'True', 'run_name': 'r', 'extra_tag': 'e', 'cfg_file': 'c', 'epochs': '20',
            'sync_bn': 'False'}
    args.update(extra or {})
    return dict(args=args, cfg=cfg, cal=[], batch=batch)


def test_declared_change_passes_with_key_order_inside_a_block():
    assert K.config_problems(NEW, REF, BLOCKS) == ([], [])


def test_nested_base_pointer_is_bookkeeping():
    ref = REF + ['cfg.DATA_CONFIG._BASE_CONFIG_: cfgs/x.yaml']
    assert K.config_problems(NEW, ref, BLOCKS) == ([], [])


def test_block_order_change_fails():
    swapped = [NEW[0], DIS % ('N15', K.NEW), 'cfg.DATA_CONFIGS.N15.MAX_SWEEPS: 17', DIS % ('N8', K.NEW),
               'cfg.DATA_CONFIGS.N8.MAX_SWEEPS: 22'] + NEW[5:]
    n, _ = K.config_problems(swapped, REF, BLOCKS)
    assert n


def test_scaling_still_on_in_one_block_fails():
    bad = [NEW[0], DIS % ('N8', K.OLD)] + NEW[2:]
    n, _ = K.config_problems(bad, REF, BLOCKS)
    assert n


def test_a_value_change_fails():
    bad = NEW[:2] + ['cfg.DATA_CONFIGS.N8.MAX_SWEEPS: 15'] + NEW[3:]
    n, o = K.config_problems(bad, REF, BLOCKS)
    assert n == ['cfg.DATA_CONFIGS.N8.MAX_SWEEPS: 15'] and o == ['cfg.DATA_CONFIGS.N8.MAX_SWEEPS: 22']


def test_post_matches_the_references_recipe():
    old = parsed(REF)
    probs, listed = K.post_problems(parsed(NEW, extra={'run_name': 'r2', 'ddp_sampler_seed': 'False'}), old, 666, BLOCKS, False)
    assert probs == [] and listed == ['ddp_sampler_seed False']
    probs, _ = K.post_problems(parsed(NEW, extra={'sync_bn': 'True', 'ddp_sampler_seed': 'False'}), old, 666, BLOCKS, False)
    assert probs and 'sync_bn' in probs[0]
    probs, _ = K.post_problems(parsed(NEW, extra={'ddp_sampler_seed': 'True'}), old, 666, BLOCKS, False)
    assert probs and 'ddp_sampler_seed' in probs[0]


def test_post_sampler_seed_for_the_seed_that_had_it():
    old = parsed(REF, seed='667', extra={'ddp_sampler_seed': 'True'})
    probs, _ = K.post_problems(parsed(NEW, seed='667', extra={'ddp_sampler_seed': 'True'}), old, 667, BLOCKS, True)
    assert probs == []
    probs, _ = K.post_problems(parsed(NEW, seed='667', extra={'ddp_sampler_seed': 'False'}), old, 667, BLOCKS, True)
    assert probs


def test_reference_without_a_logged_seed_reads_as_666():
    old = parsed(REF)
    del old['args']['seed']
    probs, listed = K.post_problems(parsed(NEW, extra={'ddp_sampler_seed': 'False'}), old, 666, BLOCKS, False)
    assert probs == [] and 'seed 666' in listed
    probs, _ = K.post_problems(parsed(NEW, seed='667', extra={'ddp_sampler_seed': 'False'}), old, 667, BLOCKS, False)
    assert probs


def test_rows_point_at_the_recorded_references():
    assert K.ROWS['S0'][2] == {666: 25743, 667: 31818} and K.ROWS['S0'][3] == ()
    assert K.ROWS['A0'][2] == {666: 29354, 667: 38428} and K.ROWS['A0'][3] == (667,)


def test_post_allows_the_ddp_port_only():
    old = parsed(REF, extra={'tcp_port': '39643'})
    new = parsed(NEW, extra={'tcp_port': '43514', 'ddp_sampler_seed': 'False'})
    probs, _ = K.post_problems(new, old, 666, BLOCKS, False)
    assert probs == []
    new['args']['workers'] = '8'; old['args']['workers'] = '4'
    probs, _ = K.post_problems(new, old, 666, BLOCKS, False)
    assert probs and 'workers' in probs[0]
