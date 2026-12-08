"""Item 115 (tools/analysis/item115_rows.py, item115_read.py; experiments_md 20261003_05 §5 item 115). CPU only, no dataset
files. As items 42a / 100: the block adabn_eval.py takes its statistics from (DATA_CONFIG_TAR, TRAIN split) is the target
oracle's and carries no key that perturbs points or labels; the evaluation config builds the model each checkpoint was
trained with; every job is the run its row names (from its log); the reader's words, gates and shares."""
import glob
import re
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401
import item115_read as Q  # noqa: E402
import item115_rows as m  # noqa: E402
from test_item42_configs import PERTURBING, keys_anywhere, plain  # noqa: E402

_CACHE = {}


def resolved(path):
    from pcdet.config import cfg_from_yaml_file
    if path not in _CACHE:
        _CACHE[path] = cfg_from_yaml_file(path, EasyDict())
    return _CACHE[path]


# ---------------------------------------------------------------- row table


def test_row_table_covers_the_design():
    assert len(m.ROWS) == 82
    checks = m.ROWS[:len(m.TARGETS)]
    assert [(r[0], r[1], r[2], r[7]) for r in checks] == [(t, 'O', 666, 'none') for t in m.TARGETS]
    assert all(r[7] == 'target' for r in m.ROWS[len(m.TARGETS):])
    for (t, row), (_, jobs) in m.JOBS.items():
        seeds = sorted(r[2] for r in m.ROWS if r[0] == t and r[1] == row and r[7] == 'target')
        assert seeds == [666, 667], (t, row, seeds)
        assert sorted(jobs) == [666, 667]
    asked_waymo = [i for i, r in enumerate(m.ROWS) if r[0] == 'waymo' and r[1] not in ('R11', 'R11r') and r[7] == 'target']
    others = [i for i, r in enumerate(m.ROWS) if r[0] != 'waymo' and r[1] not in ('R11', 'R11r') and r[7] == 'target']
    weak = [i for i, r in enumerate(m.ROWS) if r[1] in ('R11', 'R11r')]
    assert max(others) < min(asked_waymo) and max(asked_waymo) < min(weak)          # Waymo last, then weak returns
    tags = [m.tag(r[0], r[1], r[2], r[3], r[7]) for r in m.ROWS]
    assert len(set(tags)) == len(tags)
    assert len({str(m.result_pkl(*r[:6], r[7])) for r in m.ROWS}) == len(m.ROWS)
    # the paper session's list: pitch and box scale on six targets, range on six, the random drop where Table S1 has it,
    # background on Waymo / PandaSet-64 / PandaSet-GT, side LiDARs on Waymo
    have = {(t, r) for t, r in m.JOBS}
    assert {(t, 'R5') for t in m.TARGETS} | {(t, 'R6') for t in m.TARGETS} | {(t, 'R7') for t in m.TARGETS} <= have
    assert {(t, 'R7r') for t in ('waymo', 'p64', 'l64', 'pgt')} <= have and ('l40', 'R7r') not in have
    assert {(t, 'R9') for t in ('waymo', 'p64', 'pgt')} <= have and not {(t, 'R9') for t in ('kitti', 'l64', 'l40')} & have
    assert ('waymo', 'RS') in have


def test_rule_a_rows_are_the_pandaset_rows():
    rows = m.rule_a_rows()
    assert len(rows) == sum(1 for r in m.ROWS if r[0] in ('p64', 'pgt'))
    for tag, pkl, dev, cone in rows:
        assert pkl.endswith('/result.pkl') and tag in pkl
        assert (dev, cone) == ((0, False) if '_p64_' in tag else (1, True))


# ---------------------------------------------------------------- configs


@pytest.mark.parametrize('target', m.TARGETS)
def test_statistics_block_is_the_unperturbed_target_train_split(monkeypatch, target):
    monkeypatch.chdir(TOOLS)
    cfg = resolved(m.EVAL[target])
    assert cfg.get('DATA_CONFIG_TAR', None), 'adabn_eval would read DATA_CONFIG'
    block = plain(cfg.DATA_CONFIG_TAR)
    assert not (keys_anywhere(block) & set(PERTURBING)), keys_anywhere(block) & set(PERTURBING)
    assert not any(k.startswith('HIST') or 'DENSITY' in k or 'CALIB' in k for k in keys_anywhere(block))
    assert block['DATA_SPLIT']['train'] == 'train'
    names = [p['NAME'] for p in block['DATA_PROCESSOR']]
    assert not any('sample' in n or 'drop' in n or 'thin' in n for n in names), names
    want = {'kitti': 'KittiDataset', 'waymo': 'WaymoDataset', 'p64': 'PandasetDataset', 'pgt': 'PandasetDataset',
            'l64': 'LyftDataset', 'l40': 'LyftDataset'}[target]
    assert block['DATASET'] == want
    if target in ('p64', 'pgt'):
        assert block['LIDAR_DEVICE'] == {'p64': 0, 'pgt': 1}[target]
    if target in ('l64', 'l40'):
        assert block['LIDAR_CONFIG'] == {'l64': 64, 'l40': 40}[target]
    if target == 'kitti':
        assert block['TEST']['BOX_FILTER']['FOV_FILTER'] is True


@pytest.mark.parametrize('row', m.ROWS, ids=lambda r: m.tag(r[0], r[1], r[2], r[3], r[7]))
def test_each_training_config_builds_the_evaluated_model(monkeypatch, row):
    monkeypatch.chdir(TOOLS)
    target, name, _, _, _, ev_path, tr_path, _ = row
    ev, tr = resolved(ev_path), resolved(tr_path)
    assert plain(ev.MODEL) == plain(tr.MODEL)
    assert list(ev.CLASS_NAMES) == list(tr.CLASS_NAMES)
    if name != 'O':
        # a swap row is the oracle config plus one DATA_CONFIG key: its base is the eval config, its eval block the oracle's
        first = [ln for ln in (TOOLS / tr_path).read_text().splitlines() if ln.strip() and not ln.lstrip().startswith('#')][0]
        assert first == '_BASE_CONFIG_: %s' % ev_path, first
        assert plain(tr.DATA_CONFIG_TAR) == plain(ev.DATA_CONFIG_TAR)
        diff = _diff(plain(tr), plain(ev))
        allowed = ('LIDAR_INDICES', 'DATA_PROCESSOR') if name == 'RS' else ('TRAIN_FACTOR_SWAP',)
        assert diff and all(any(a in p for a in allowed) and 'DATA_CONFIG_TAR' not in p for p in diff), diff


def _diff(a, b, path=()):
    """Key paths where two resolved configs differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = set()
        for k in set(a) | set(b):
            out |= _diff(a.get(k), b.get(k), path + (k,))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = set()
        for i, (x, y) in enumerate(zip(a, b)):
            out |= _diff(x, y, path + (str(i),))
        return out
    return set() if a == b else {path}


@pytest.mark.parametrize('key', sorted(m.JOBS), ids=lambda k: '%s_%s' % k)
def test_each_job_is_the_run_its_row_names(key):
    for seed, job in m.JOBS[key][1].items():
        logs = glob.glob(str(TOOLS / 'logs' / ('error_%d_*.txt' % job)))
        if not logs:
            pytest.skip('training logs not on this machine')
        text = open(logs[0], errors='replace').read(400000).replace('\r', '\n')
        cfg = re.search(r'cfg_file\s+(\S+)', text).group(1)
        assert cfg == m.train_cfg(key[0], key[1], seed), (key, seed, job, cfg)
        s = re.search(r'INFO\]\s+seed\s+(\S+)', text)
        if (key, seed) != (('p64', 'O'), 666):      # 26389 predates the logged seed (Table S1: seed 666)
            assert s and int(s.group(1)) == seed, (key, seed, job)


# ---------------------------------------------------------------- reader


def _log(bev, d3=50.0, b05=None, stats=True, fov=True, loaded=(10, 10)):
    lines = ['==> Done (loaded %d/%d)' % loaded, 'Run data is saved locally in /storage/wandb/run-20261209_000000-abcd1234']
    if stats:
        lines.append('[adabn] statistics from 1000 of 3712 train frames')
    if fov:
        lines.append('cfg.DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER: True')
    lines += ['Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:90.0, 80.0, 70.0', 'bev  AP:%.4f, %.4f, %.4f' % (bev + 5, bev, bev - 5),
              '3d   AP:%.4f, %.4f, %.4f' % (d3 + 5, d3, d3 - 5)]
    if b05 is not None:
        lines += ['Car AP_R40@0.70, 0.50, 0.50:', 'bbox AP:90.0, 80.0, 70.0',
                  'bev  AP:%.4f, %.4f, %.4f' % (b05 + 5, b05, b05 - 5), '3d   AP:%.4f, %.4f, %.4f' % (b05, b05, b05)]
    return Q.parse_log('\n'.join(lines))


def _fake(values, drop=(), rc=None, logpatch=None):
    """status, logs, rule_a from {(target, row, seed, stats): bev}; PandaSet rows through rule A."""
    status, logs, rule_a = {}, {}, {}
    for r in m.ROWS:
        t, row, s, j, _, _, _, st = r
        k = (t, row, s, st)
        if k in drop:
            continue
        tag = m.tag(t, row, s, j, st)
        bev = values.get(k, 70.0)
        status[tag] = (rc or {}).get(k, 0)
        lg = _log(bev, stats=(st == 'target'), fov=(t == 'kitti'))
        if logpatch and k in logpatch:
            lg.update(logpatch[k])
        logs[tag] = lg
        if t in m.RULE_A:
            rule_a[tag] = {'car': (bev, 50.0), 'car05': (bev + 10, 60.0)}
    return status, logs, rule_a


def _base():
    """Every procedure check at its record, every oracle at 80, every other row at 80 too (terms 0)."""
    v = {}
    for t in m.TARGETS:
        v[(t, 'O', 666, 'none')] = m.RECORDED_O666[t][0]
        for (tt, row), _ in m.JOBS.items():
            if tt == t:
                for s in m.SEEDS:
                    v[(t, row, s, 'target')] = 80.0
    return v


def test_a_clean_run_reads_every_target_and_term():
    res = Q.readings(*_fake(_base()))
    assert all(res[t]['read'] for t in m.TARGETS)
    assert Q.not_read(res, _fake(_base())[0]) == []
    w = res['waymo']['terms']
    assert set(w) == {'pitch', 'box scale', 'range', 'random drop', 'range selectivity', 'background', 'side LiDARs',
                      'weak returns', 'weak-return random cut'}
    assert set(res['l40']['terms']) == {'pitch', 'box scale', 'range'}
    assert w['range']['word'] == 'not detected' and w['range']['share_word'] == 'most of the term goes under AdaBN'
    assert w['range']['removed'] == pytest.approx(1.0)
    assert w['pitch']['share_word'].startswith('not formed')


def test_a_term_that_stays_and_one_that_appears():
    v = _base()
    v[('kitti', 'R6', 666, 'target')] = 80.0 - 36.0      # box scale stays: +36 / +35 against Table S1's 37.2
    v[('kitti', 'R6', 667, 'target')] = 80.0 - 35.0
    v[('kitti', 'R5', 666, 'target')] = 77.0             # pitch appears: +3 / +2.5 (not read as trained)
    v[('kitti', 'R5', 667, 'target')] = 77.5
    k = Q.readings(*_fake(v))['kitti']['terms']
    assert k['box scale']['term_ada'] == pytest.approx([36.0, 35.0]) and k['box scale']['word'] == 'detected (+)'
    assert k['box scale']['share_word'] == 'most of the term stays under AdaBN'
    assert k['box scale']['removed'] == pytest.approx(1 - 35.5 / 37.205)
    assert k['pitch']['word'] == 'detected (+)' and k['pitch']['share_word'].startswith('appears under AdaBN')


def test_part_removed_unstable_and_selectivity_sign():
    v = _base()
    v[('pgt', 'R7', 666, 'target')] = 70.0      # range +10 / +4: r = 7 / 15.085 = 0.46, seeds 6 apart -> sign only
    v[('pgt', 'R7', 667, 'target')] = 76.0
    v[('pgt', 'R7r', 666, 'target')] = 72.0     # selectivity R7r - R7 = +2 / -2.5 -> signs differ
    v[('pgt', 'R7r', 667, 'target')] = 73.5
    g = Q.readings(*_fake(v))['pgt']['terms']
    assert g['range']['word'] == 'detected, sign only (+)' and g['range']['spread_ada'] == pytest.approx(6.0)
    assert g['range']['share_word'] == 'AdaBN removes part of the term'
    assert g['range selectivity']['term_ada'] == pytest.approx([2.0, -2.5])
    assert g['range selectivity']['word'] == 'not detected'


def test_procedure_check_gates_the_whole_target():
    v = _base()
    v[('l64', 'O', 666, 'none')] = m.RECORDED_O666['l64'][0] + 0.04
    assert Q.readings(*_fake(v))['l64']['read']
    v[('l64', 'O', 666, 'none')] = m.RECORDED_O666['l64'][0] + 0.06
    st = _fake(v)
    res = Q.readings(*st)
    assert not res['l64']['read'] and 'l64' in Q.not_read(res, st[0])
    assert res['l40']['read']


def test_a_failed_or_missing_row_blocks_only_its_terms():
    st = _fake(_base(), rc={('waymo', 'R7', 667, 'target'): 1})
    w = Q.readings(*st)['waymo']
    assert w['read'] and w['terms']['range']['word'] == 'not read'
    assert w['terms']['range selectivity']['word'] == 'not read' and w['terms']['background']['word'] != 'not read'
    st = _fake(_base(), drop=(('p64', 'R9', 666, 'target'),))
    res = Q.readings(*st)
    assert res['p64']['terms']['background']['word'] == 'not read' and 'p64 background' in Q.not_read(res, st[0])


@pytest.mark.parametrize('patch, what', [({'stats': (500, 3712, 'train')}, 'AdaBN statistics'),
                                         ({'stats': (1000, 3769, 'val')}, 'AdaBN statistics'),
                                         ({'loaded': (9, 10)}, 'not fully loaded'),
                                         ({'fov_filter': False}, 'FOV_FILTER')])
def test_row_checks(patch, what):
    k = ('kitti', 'R6', 666, 'target')
    st = _fake(_base(), logpatch={k: patch})
    t = Q.readings(*st)['kitti']['terms']['box scale']
    assert t['word'] == 'not read' and any(what in p for p in t['problems'])


def test_a_none_row_must_not_log_statistics():
    st = _fake(_base(), logpatch={('waymo', 'O', 666, 'none'): {'stats': (1000, 31574, 'train')}})
    assert not Q.readings(*st)['waymo']['read']


def test_oracle_change_flag_uses_table_s1_oracle_per_seed():
    v = _base()
    v[('waymo', 'O', 666, 'target')] = 65.6287 + 1.5
    v[('waymo', 'O', 667, 'target')] = 65.6243 - 0.2
    oc = Q.readings(*_fake(v))['waymo']['oracle_change']
    assert oc['per_seed'] == pytest.approx([1.5, -0.2]) and oc['flag'] == [True, False]


def test_rule_a_parser_reads_the_rule_a_column_and_iou05():
    line = ('i115_pgt_R7_s666_37831_ada                      21.38 /  12.98   57.55 /  35.63   IoU 0.5:   26.24 /  24.17'
            '   68.61 /  63.93')
    out = Q.parse_rule_a(line + '\ni113_C_x 1.00 / 2.00 3.00 / 4.00\n')
    assert out == {'i115_pgt_R7_s666_37831_ada': {'car': (57.55, 35.63), 'car05': (68.61, 63.93)}}


def test_as_trained_records_match_table_s1_reading():
    for t, terms in Q.AS_TRAINED.items():
        for name, v in terms.items():
            assert ((t, name) in Q.READ_AS_TRAINED) == (v >= 2.0), (t, name, v)
    rows = {(t, r) for t, r in m.JOBS}
    for t in m.TARGETS:
        for name, a, b in Q.TERMS:
            assert ((t, a) in rows and (t, b) in rows) == (name in Q.AS_TRAINED[t]), (t, name)
