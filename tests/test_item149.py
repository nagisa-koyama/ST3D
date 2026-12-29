"""CPU tests for item 149 (experiments_md 20261003_05 §5): RING_PATTERN.APPLY_AT_EVAL on the Lyft loader, the --split val
reproduction helpers of the ring-cache tools, and tools/analysis/item149.py's configs.

Pins, per the bug-prevention checklist (rules 1, 4, 8, 9):
- absent key: evaluation mode is unchanged (no thinning, KEEP_FRAMES not applied);
- with the key, evaluation mode thins with phases seeded by the frame (crc32 of the stem), the same on every call, and never
  touches np.random; labels pass untouched;
- the generator's path (a set built in training mode, then .eval()) thins the same way; back in training mode the draws are
  np.random's again, identical to a set without the key (identity of the training path);
- KEEP_FRAMES applies in evaluation mode with the key, and a listed val frame without a cache entry fails loudly;
- the 64-beam platform with TARGET_FOV_DEG thins at evaluation exactly as ring_pattern_keep under the frame's phases;
- the frame-seeded phases are the cache tools' own;
- the reproduction check refuses any change of n, crc32, counts or ring elevations, and a frame not in the train cache;
- the pass and student configs equal the teacher's blocks apart from the declared keys.
"""
import copy
import os
import pickle
import sys
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from easydict import EasyDict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
sys.path.insert(0, str(ROOT / 'tests'))
import _init_path  # noqa: F401,E402
from pcdet.datasets.lyft import lyft_ring_pattern as RP  # noqa: E402
from pcdet.datasets.lyft.lyft_dataset import LyftDataset  # noqa: E402
import test_lyft_ring_pattern as T40  # noqa: E402
import test_lyft64_ring_cache as T64  # noqa: E402


def _seen(ds, i=0):
    """The input to prepare_data of item i, and the np.random state after it."""
    with mock.patch.object(LyftDataset, 'prepare_data', side_effect=lambda data_dict: data_dict):
        d = ds[i]
    return d, np.random.get_state()[1].copy()


def _expect(env, stem, cfg, rng):
    return RP.ring_pattern_keep(stem, env['rows'], env['entry'], cfg, rng=rng)


# ---------------------------------------------------------------- the loader, 40-beam


def test_absent_key_leaves_evaluation_mode_unchanged(tmp_path, monkeypatch):
    env = T40._infos_and_root(tmp_path, monkeypatch, seed=7)
    cfg, dc = T40._cfg(env)
    ev = T40._dataset(cfg, dc, training=False)
    assert ev.ring_pattern_cfg is None and not ev.ring_pattern_at_eval
    d, _ = _seen(ev)
    assert len(d['points']) == len(env['rows'])


def test_apply_at_eval_thins_with_frame_seeded_phases_repeatably_and_keeps_labels(tmp_path, monkeypatch):
    env = T40._infos_and_root(tmp_path, monkeypatch, seed=7)
    cfg, dc = T40._cfg(env)
    dc.RING_PATTERN.APPLY_AT_EVAL = True
    ev = T40._dataset(cfg, dc, training=False)
    assert ev.ring_pattern_cfg is not None and ev.ring_pattern_at_eval
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    d1, after = _seen(ev)
    np.testing.assert_array_equal(before, after)                       # np.random untouched at evaluation
    d2, _ = _seen(ev)
    keep = _expect(env, env['stem40'], dc.RING_PATTERN, RP.frame_rng(env['stem40']))
    assert 0 < keep.sum() < len(keep)
    shift = np.array(dc.SHIFT_COOR, np.float32)
    np.testing.assert_array_equal(d1['points'][:, :3], env['rows'][keep, :3] + shift)
    np.testing.assert_array_equal(d1['points'], d2['points'])          # the same every pass
    # labels untouched: both boxes (no zero-point filter at evaluation), names unchanged
    np.testing.assert_allclose(d1['gt_boxes'][:, :3], env['infos'][0]['gt_boxes'][:, :3] + shift, atol=1e-6)
    assert d1['gt_names'].tolist() == ['car', 'car']


def test_generator_path_train_built_then_eval_then_train_again(tmp_path, monkeypatch):
    """generate_pseudo_labels.py builds the set in training mode and calls .eval() before any frame is read."""
    env = T40._infos_and_root(tmp_path, monkeypatch, seed=11)
    cfg, dc = T40._cfg(env)
    dc.RING_PATTERN.APPLY_AT_EVAL = True
    ds = T40._dataset(cfg, dc, training=True)
    ds.eval()
    d, _ = _seen(ds)
    keep = _expect(env, env['stem40'], dc.RING_PATTERN, RP.frame_rng(env['stem40']))
    np.testing.assert_array_equal(d['points'][:, :3], env['rows'][keep, :3] + np.array(dc.SHIFT_COOR, np.float32))
    # back in training mode: np.random's draws, exactly as the same set without the key
    ds.train()
    _, dc0 = T40._cfg(env)
    base = T40._dataset(cfg, dc0, training=True)
    np.random.seed(5)
    dk, sk = _seen(ds)
    np.random.seed(5)
    d0, s0 = _seen(base)
    np.testing.assert_array_equal(dk['points'], d0['points'])
    np.testing.assert_array_equal(sk, s0)


def test_training_mode_is_unchanged_by_the_key(tmp_path, monkeypatch):
    env = T40._infos_and_root(tmp_path, monkeypatch, seed=3)
    cfg, dc = T40._cfg(env)
    _, dck = T40._cfg(env)
    dck.RING_PATTERN.APPLY_AT_EVAL = True
    for seed in (0, 1, 2):
        np.random.seed(seed)
        a, sa = _seen(T40._dataset(cfg, dc))
        np.random.seed(seed)
        b, sb = _seen(T40._dataset(cfg, dck))
        np.testing.assert_array_equal(a['points'], b['points'])
        np.testing.assert_array_equal(sa, sb)
        np.random.seed(seed)
        expect = _expect(env, env['stem40'], dc.RING_PATTERN, None)
        np.testing.assert_array_equal(a['points'][:, :3], env['rows'][expect, :3] + np.array(dc.SHIFT_COOR, np.float32))


def _with_unlisted_val_frame(env, tmp_path):
    """Add a second 40-beam frame (not listed, not cached) to the val infos."""
    stem = 'host-a004_lidar1_1000000000000000009'
    env['rows'].tofile(str(tmp_path / 'lidar' / (stem + '.bin')))
    extra = dict(copy.deepcopy(env['infos'][0]), lidar_path='lidar/%s.bin' % stem, token='tok_' + stem)
    pickle.dump(env['infos'] + [extra], open(tmp_path / 'trainval' / 'lyft_infos_val.pkl', 'wb'))
    return stem


def test_keep_frames_applies_at_evaluation_only_with_the_key(tmp_path, monkeypatch):
    env = T40._infos_and_root(tmp_path, monkeypatch, seed=3)
    _with_unlisted_val_frame(env, tmp_path)
    cfg, dc = T40._cfg(env, RING_PATTERN=None)
    assert len(T40._dataset(cfg, dc, training=False).infos) == 2          # no key: the list is not applied
    _, dck = T40._cfg(env)
    dck.RING_PATTERN.APPLY_AT_EVAL = True
    ev = T40._dataset(cfg, dck, training=False)
    assert [Path(i['lidar_path']).stem for i in ev.infos] == [env['stem40']]


def test_a_listed_val_frame_without_a_cache_entry_fails_loudly(tmp_path, monkeypatch):
    env = T40._infos_and_root(tmp_path, monkeypatch, seed=3)
    stem = _with_unlisted_val_frame(env, tmp_path)
    lst = tmp_path / 'kept_val.txt'
    lst.write_text(env['stem40'] + '\n' + stem + '\n')
    cfg, dc = T40._cfg(env, KEEP_FRAMES=EasyDict(LIST=str(lst), SHA256=RP.file_sha256(lst)))
    dc.RING_PATTERN.APPLY_AT_EVAL = True
    with pytest.raises(AssertionError, match='no ring cache entry'):
        T40._dataset(cfg, dc, training=False)


# ---------------------------------------------------------------- the loader, 64-beam with the target's field of view


def test_apply_at_eval_platform_64_with_the_fov(tmp_path, monkeypatch):
    env = T64._root(tmp_path, monkeypatch)
    cfg, dc = T64._cfg(env)
    dc.RING_PATTERN.TARGET_FOV_DEG = [-30.67, 10.67]
    dc.RING_PATTERN.APPLY_AT_EVAL = True
    ev = T64._dataset(cfg, dc, training=False)
    assert [Path(i['lidar_path']).stem for i in ev.infos] == [T64.STEM64]
    d, _ = _seen(ev)
    keep = RP.ring_pattern_keep(T64.STEM64, env['rows'], env['entry'], dc.RING_PATTERN, rng=RP.frame_rng(T64.STEM64))
    assert 0 < keep.sum() < len(keep)
    np.testing.assert_array_equal(d['points'][:, :3], env['rows'][keep, :3] + np.array(dc.SHIFT_COOR, np.float32))


# ---------------------------------------------------------------- phases and the cache tools' --split val


def test_frame_phases_are_the_cache_tools():
    import lyft40_ring_cache_v2 as C40
    for stem in ('host-a004_lidar1_1000000000000000001', 'host-a101_lidar1_1232485964401715726'):
        r = RP.frame_rng(stem)
        assert (r.random(), r.random()) == C40.phases(stem)
        assert RP.frame_rng(stem).random() == np.random.default_rng(zlib.crc32(stem.encode())).random()


def test_strided_sample():
    import lyft64_ring_cache as C
    assert C.strided(range(10), 20) == list(range(10))
    assert C.strided(range(1000), 200) == list(range(0, 1000, 5))
    s = C.strided(range(15498), 200)
    assert len(s) == 200 and s[0] == 0 and s == sorted(set(s))


def _entry(n=5, seed=0):
    rng = np.random.default_rng(seed)
    return {'n': n, 'crc32': int(rng.integers(1 << 31)), 'counts': np.array([2, 3]), 'lev': np.array([1.5, -0.25])}


def test_reproduce_accepts_equal_and_refuses_any_change(tmp_path):
    import lyft64_ring_cache as C
    stored = {'a': _entry(seed=1), 'b': _entry(seed=2)}
    p = tmp_path / 'train.pkl'
    pickle.dump({'meta': {}, 'frames': stored}, open(p, 'wb'))
    same = copy.deepcopy(stored)
    same['a']['lev'] = same['a']['lev'] + 1e-9                         # last-bit floating noise passes
    assert C.reproduce(same, str(p))['match']
    for key, val in (('n', 6), ('crc32', 7), ('counts', np.array([3, 2])), ('lev', np.array([1.5, -0.24])),
                     ('lev', np.array([1.5]))):
        bad = copy.deepcopy(stored)
        bad['b'][key] = val
        r = C.reproduce(bad, str(p))
        assert not r['match'] and r['n_mismatch'] == 1, (key, r)
    r = C.reproduce({'c': _entry()}, str(p))
    assert not r['match'] and r['mismatches'][0][1] == 'not in the train cache'
    assert not C.reproduce({}, str(p))['match']


def test_split_is_train_when_absent():
    import lyft40_ring_cache_v2 as C40
    import lyft64_ring_cache as C64
    for mod in (C40, C64):
        src = open(mod.__file__).read()
        assert "ap.add_argument('--split', choices=['train', 'val'], default='train'" in src


# ---------------------------------------------------------------- item149.py configs


def _item149():
    cwd = os.getcwd()
    os.chdir(ROOT / 'tools')
    import item149 as I
    return I, cwd


def test_rule_b_pass_config_is_the_teachers_block_on_val_through_its_lattice(tmp_path):
    I, cwd = _item149()
    try:
        t = I.load(I.TEACHER_CFG)
        for p in ('40', '64'):
            cache, kept = tmp_path / ('c%s.pkl' % p), tmp_path / ('k%s.txt' % p)
            cache.write_bytes(b'cache' + p.encode())
            kept.write_text('x\n')
            c = I.rule_b_cfg(t, p, str(cache), str(kept))
            src, got = I.plain(t.DATA_CONFIGS[I.PLATFORMS[p]]), copy.deepcopy(c['DATA_CONFIG_TAR'])
            assert got['DATA_SPLIT'] == {'train': 'val', 'test': 'val'}
            assert got['INFO_PATH'] == {'train': ['lyft_infos_val.pkl'], 'test': ['lyft_infos_val.pkl']}
            assert got['USE_PSEUDO_LABEL'] is True
            assert got['KEEP_FRAMES'] == {'LIST': str(kept), 'SHA256': RP.file_sha256(kept)}
            rp = got['RING_PATTERN']
            assert rp['APPLY_AT_EVAL'] is True and rp['RING_CACHE'] == str(cache) and rp['SHA256'] == RP.file_sha256(cache)
            for k in ('PLATFORM', 'N_RINGS', 'SPACING_DEG', 'AZ_RES_DEG', 'TARGET_FOV_DEG'):
                assert rp.get(k) == src['RING_PATTERN'].get(k), k
            for k in ('DATA_SPLIT', 'INFO_PATH', 'USE_PSEUDO_LABEL', 'KEEP_FRAMES', 'RING_PATTERN'):
                got.pop(k, None)
                src.pop(k, None)
            assert got == src                                          # everything else is the teacher's own block
            assert c['MODEL'] == I.plain(t.MODEL)
    finally:
        os.chdir(cwd)


def test_rule_a_and_student_configs_agree_apart_from_the_cuts(tmp_path):
    I, cwd = _item149()
    try:
        t = I.load(I.TEACHER_CFG)
        a = I.rule_a_cfg(t)
        tar = I.plain(t.DATA_CONFIG_TAR)
        tar['USE_PSEUDO_LABEL'] = True
        assert a['DATA_CONFIG_TAR'] == tar
        st = a['SELF_TRAIN']
        tmpl = I.plain(I.load(I.TEMPLATE_CFG).SELF_TRAIN)
        assert st['PROG_AUG']['UPDATE_AUG'] == [8, 15, 23] and st['FROZEN_TEACHER_SINGLE_PASS'] is True
        assert st['EPOCH_FOLLOWS'] == 'source' and st['SCORE_THRESH'] == st['NEG_THRESH'] == [0.0001] * 3
        assert st['MODEL_TEACHER'] == dict(I.plain(t.MODEL), CLASS_NAMES=list(t.CLASS_NAMES), ONTOLOGY=t.ONTOLOGY)
        st2, tm2 = copy.deepcopy(st), copy.deepcopy(tmpl)
        for d in (st2, tm2):
            for k in ('SCORE_THRESH', 'NEG_THRESH', 'MODEL_TEACHER'):
                d.pop(k, None)
            d['PROG_AUG'].pop('UPDATE_AUG')
        assert st2 == tm2                                              # 30230's block otherwise
        log = tmp_path / 'apply.txt'
        log.write_text('config lines:  SCORE_THRESH: [0.25, 0.4, 1.01]   NEG_THRESH: [0.2, 0.25, 0.3]\n'
                       'pos_ps_box=(10.000,2.000,0.000) ign_ps_box=(1.000,1.000,0.500)\n')
        score, neg, pred = I.parse_apply(str(log))
        assert score == [0.25, 0.4, 1.01] and neg == [0.2, 0.25, 0.3] and pred.startswith('pos_ps_box=(10.000')
        p = ROOT / 'tools' / 'cfgs' / 'da-ieee-access' / '_tmp_test_item149_student.yaml'
        p.write_text(I.student_text(score, neg, pred))
        try:
            s = I.plain(I.load(str(p.relative_to(ROOT / 'tools'))))
        finally:
            p.unlink()
        sst = s.pop('SELF_TRAIN')
        a.pop('SELF_TRAIN')
        assert s == a                                                  # the student trains on the pass's target block
        assert sst['SCORE_THRESH'] == score and sst['NEG_THRESH'] == neg
        sst['SCORE_THRESH'], sst['NEG_THRESH'] = [0.0001] * 3, [0.0001] * 3
        assert sst == I.rule_a_cfg(t)['SELF_TRAIN']
    finally:
        os.chdir(cwd)


def test_committed_student_config_is_the_rule_a_pass_config_with_41989s_cuts():
    I, cwd = _item149()
    try:
        s = I.plain(I.load(I.STUDENT_CFG))
        a = I.rule_a_cfg(I.load(I.TEACHER_CFG))
        sst, ast = s.pop('SELF_TRAIN'), a.pop('SELF_TRAIN')
        assert s == a
        assert sst['SCORE_THRESH'] == [0.18, 0.37, 0.39] and sst['NEG_THRESH'] == [0.151, 0.162, 0.163]   # job 41989
        sst['SCORE_THRESH'], sst['NEG_THRESH'] = ast['SCORE_THRESH'], ast['NEG_THRESH']
        assert sst == ast
        assert s['DATA_CONFIG_TAR']['USE_PSEUDO_LABEL'] is True and s['OPTIMIZATION']['NUM_EPOCHS'] == 30
    finally:
        os.chdir(cwd)
