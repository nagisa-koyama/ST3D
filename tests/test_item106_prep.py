"""Item 106 (tools/analysis/item106_prep.py; experiments_md 20261003_05 §5 item 106, design fixed 2026-12-07 00:33 JST):
the analysis rows MB, MB-FP and X (PL-GT) on the A4 run M (seed 666: 29511). ANALYSIS: Waymo TRAIN labels shape the
training targets.

What is pinned here (CPU only; run from the repo root inside the container):
- each item-106 config, resolved, is M's resolved config plus exactly one key, naming the file the tool writes, and the guard
  accepts it; MB / MB-FP never hold PL-GT's key and X never holds PL-MATCH's;
- the tool refuses a seed whose M is not recorded (seed 667 until its student exists);
- plmatch_labels.build, pointed at this item by point_plmatch, writes this item's file names with exactly
  self_training_utils.pl_match_entry's labels, and amend_meta changes the meta only;
- the logged-config parser reads a train log's config block (edict lines, values with colons) and refuses a key logged twice
  with two values; config_as_train_logs_it(M) differs from each row config by the bookkeeping keys and the one key;
- compare_gt_files accepts the same GT moved by exactly dz and nothing else;
- dump_streams writes analysis/loader_identity.py's layout (its compare reads EQUAL / DIFFER);
- file_counts_per_frame gives the epoch-0 ps_box values of a frozen file.
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
for _p in (str(ROOT), str(TOOLS), str(TOOLS / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_cwd = os.getcwd()
import item106_prep as m  # noqa: E402
import loader_identity as li  # noqa: E402
import plmatch_labels as pm  # noqa: E402  (chdirs to tools/ on import; restored below)
os.chdir(_cwd)

from pcdet.datasets import assert_target_labels_are_not_used  # noqa: E402
from pcdet.utils import common_utils, self_training_utils as stu  # noqa: E402

PM_KEY = common_utils.ANALYSIS_TARGET_PL_MATCH_KEY
GT_KEY = common_utils.ANALYSIS_TARGET_GT_KEY
M666 = TOOLS / 'cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml'      # 29511


def _resolved(rel):
    from pcdet.config import cfg_from_yaml_file
    prev = os.getcwd()
    os.chdir(TOOLS)
    try:
        return cfg_from_yaml_file(str(rel), EasyDict())
    finally:
        os.chdir(prev)


def _plain(d):
    if isinstance(d, dict):
        return {k: _plain(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_plain(v) for v in d]
    return d


# --- the configs ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('row', m.ROWS)
def test_each_config_is_m_plus_one_key(row):
    s = m.spec(666)
    assert (TOOLS / s['cfg'][row]).is_file()
    a, b = _plain(_resolved(s['cfg'][row])), _plain(_resolved(s['m_cfg']))
    a.pop('_BASE_CONFIG_', None)
    b.pop('_BASE_CONFIG_', None)
    key, other = (GT_KEY, PM_KEY) if row == 'plgt' else (PM_KEY, GT_KEY)
    path = a['DATA_CONFIG_TAR'].pop(key)
    assert other not in a['DATA_CONFIG_TAR']
    assert a == b                                                   # nothing else differs, resolved
    assert path == (m.GT_FILE if row == 'plgt' else str(s['dir'] / s['file'][row]))
    assert path.startswith('/home/koyama/data/item106/')
    assert_target_labels_are_not_used(_resolved(s['cfg'][row]), True)   # the guard accepts the analysis key


def test_x_file_is_in_ms_loader_frame():
    """X's GT file is built from X's own target block, so it takes M's SHIFT_COOR (rule G, z -0.044), not 30904's z 0."""
    s = m.spec(666)
    assert list(_resolved(s['cfg']['plgt']).DATA_CONFIG_TAR.SHIFT_COOR) == [0.0, 0.0, -0.044]
    assert list(_resolved(s['m_cfg']).DATA_CONFIG_TAR.SHIFT_COOR) == [0.0, 0.0, -0.044]
    assert '-0.044' in m.GT_FILE


def test_the_tools_key_names_are_pcdets():
    assert m.GT_KEY == GT_KEY and m.PM_KEY == PM_KEY


def test_a_seed_without_m_is_refused():
    with pytest.raises(SystemExit, match='not recorded'):
        m.spec(667)
    s = m.spec(666)
    assert s['m_job'] == 29511 and s['m_wandb'] == 'emkcgj5y' and s['dir'] == m.OUT / 's666'
    assert s['file']['mb'] == 'plmatch_mb_29511e0_waymo_train_si10.pkl'


# --- the build: item 23's code, pointed at this item -----------------------------------------------------------------
def _b(x, y, label, score, l=4.4, w=1.9):
    return [x, y, 1.0, l, w, 1.6, 0.0, float(label), float(score)]


def _ps():
    f1 = np.array([_b(10.0, 0.0, 1, 0.9), _b(-30.0, 0.0, 1, 0.6), _b(20.0, 5.0, -1, 0.15),
                   _b(5.0, 3.0, 2, 0.5, 0.8, 0.8), _b(5.1, 3.1, -2, 0.2, 0.8, 0.8)])
    f2 = np.array([_b(15.0, -4.0, 1, 0.7)])
    out = {}
    for fid, b in (('seg_a_000', f1), ('seg_b_001', f2)):
        n = len(b)
        out[fid] = {'gt_boxes': b, 'cls_scores': b[:, 8].astype(np.float32), 'iou_scores': b[:, 8].astype(np.float32),
                    'memory_counter': np.zeros(n), 'teacher_classes': np.array(['Car'] * n, dtype='<U10')}
    return out


def _gt():
    g1 = np.array([[10.1, 0.05, 0.96, 4.6, 2.0, 1.7, 0.01, 1, 1.0], [20.0, 5.0, 0.96, 4.6, 2.0, 1.7, 0.0, 1, 1.0],
                   [5.05, 3.0, 0.96, 0.7, 0.75, 1.75, 0.3, 2, 1.0]])
    g2 = np.array([[15.2, -4.0, 0.96, 4.5, 2.0, 1.7, 0.0, 1, 1.0]])
    labels = {}
    for fid, g, npts in (('seg_a_000', g1, [50, 20, 7]), ('seg_b_001', g2, [33])):
        labels[fid] = {'gt_boxes': g, 'cls_scores': np.ones(len(g), np.float32), 'iou_scores': np.ones(len(g), np.float32),
                       'memory_counter': np.zeros(len(g)),
                       'teacher_classes': np.array([m.NAMES[int(c) - 1] for c in g[:, 7]], dtype='<U10'),
                       'num_points_in_gt': np.array(npts, np.int64)}
    return labels


def test_build_through_plmatch_labels_writes_this_items_files(tmp_path):
    s = m.spec(666)
    m.point_plmatch(pm, s)
    assert pm.CFG_BASE == s['m_cfg'] and pm.CFG_ROW == {'mb': s['cfg']['mb'], 'mbfp': s['cfg']['mbfp']}
    ps, gt = _ps(), _gt()
    ps_path, gt_path = tmp_path / 'ps.pkl', tmp_path / 'gt.pkl'
    pickle.dump(ps, open(ps_path, 'wb'))
    pickle.dump({'format': stu.ANALYSIS_TARGET_GT_FORMAT, 'meta': {'class_names': m.NAMES}, 'labels': gt}, open(gt_path, 'wb'))
    prev = os.getcwd()
    try:
        pm.build(argparse.Namespace(ps=str(ps_path), gt=str(gt_path), out_dir=str(tmp_path / 'out'), force=False))
    finally:
        os.chdir(prev)
    for k, drop in (('mb', False), ('mbfp', True)):
        p = tmp_path / 'out' / s['file'][k]
        labels, meta, counts = stu.load_analysis_pl_match_pseudo_labels(str(p), m.NAMES)
        for fid in ps:
            want, _ = stu.pl_match_entry(ps[fid], gt[fid], 3, pm.bev_iou, 0.5, drop_unmatched_positives=drop)
            for key in ('gt_boxes', 'num_points_in_gt', 'match_gt_index'):
                np.testing.assert_array_equal(labels[fid][key], want[key])
        before = pickle.dumps(labels, protocol=pickle.HIGHEST_PROTOCOL)
        m.amend_meta(str(p), {'item': 106, 'what': 'x'})
        blob = pickle.load(open(p, 'rb'))
        assert blob['meta']['item'] == 106 and blob['meta']['what'] == 'x' and blob['meta']['row'] == meta['row']
        assert pickle.dumps(blob['labels'], protocol=pickle.HIGHEST_PROTOCOL) == before        # labels untouched
    # MB: the -1 Car on GT car 2 stays an ignore band, unmatched; the matched Car took its GT box; the far Car kept
    mb = pickle.load(open(tmp_path / 'out' / s['file']['mb'], 'rb'))['labels']['seg_a_000']
    np.testing.assert_array_equal(mb['gt_boxes'][0, :7], gt['seg_a_000']['gt_boxes'][0, :7])
    assert mb['gt_boxes'][2, 7] == -1 and mb['match_gt_index'][2] == -1 and mb['num_points_in_gt'][2] == stu.PL_MATCH_RECOUNT
    assert mb['gt_boxes'][1, 7] == 1 and mb['match_gt_index'][1] == -1
    fp = pickle.load(open(tmp_path / 'out' / s['file']['mbfp'], 'rb'))['labels']['seg_a_000']
    assert -1 in fp['gt_boxes'][:, 7] and -2 in fp['gt_boxes'][:, 7]           # the ignore band stays in MB-FP
    assert not np.any(np.isclose(fp['gt_boxes'][:, 0], -30.0))               # the unmatched Car is gone
    # the build refuses to overwrite a frozen file
    with pytest.raises(SystemExit, match='FROZEN'):
        pm.build(argparse.Namespace(ps=str(ps_path), gt=str(gt_path), out_dir=str(tmp_path / 'out'), force=False))
    os.chdir(prev)


def test_file_counts_per_frame(tmp_path):
    s = m.spec(666)
    out = {fid: stu.pl_match_entry(e, _gt()[fid], 3, pm.bev_iou, 0.5)[0] for fid, e in _ps().items()}
    p = tmp_path / s['file']['mb']
    pickle.dump({'format': stu.ANALYSIS_PL_MATCH_FORMAT, 'meta': {'class_names': m.NAMES, 'row': 'MB'}, 'labels': out},
                open(p, 'wb'))
    c = m.file_counts_per_frame(str(p), 'pm')
    assert c['frames'] == 2 and c['positives'] == [3, 1, 0] and c['ignore'] == [1, 1, 0]
    assert c['ps_box/pos per frame'] == [1.5, 0.5, 0.0] and c['ps_box/ign per frame'] == [0.5, 0.5, 0.0]


# --- the GT file against 30904's --------------------------------------------------------------------------------------
def test_compare_gt_files_accepts_only_the_z_shift():
    old = _gt()
    new = {fid: dict(e, gt_boxes=e['gt_boxes'] + np.array([0, 0, -0.044, 0, 0, 0, 0, 0, 0])) for fid, e in old.items()}
    assert m.compare_gt_files(new, old, -0.044)['equal']
    assert not m.compare_gt_files(new, old, 0.0)['equal']                     # the frame must have moved by dz
    for col, delta in ((0, 1e-3), (4, 0.01), (6, 0.1), (7, 1.0)):
        bad = {fid: dict(e, gt_boxes=e['gt_boxes'].copy()) for fid, e in new.items()}
        bad['seg_a_000']['gt_boxes'][1, col] += delta
        st = m.compare_gt_files(bad, old, -0.044)
        assert not st['equal'] and st['bad_frames'] == ['seg_a_000']
    fewer = {fid: e for fid, e in new.items() if fid != 'seg_b_001'}
    assert not m.compare_gt_files(fewer, old, -0.044)['equal']
    cnt = {fid: dict(e, num_points_in_gt=e['num_points_in_gt'] + 1) for fid, e in new.items()}
    assert not m.compare_gt_files(cnt, old, -0.044)['equal']


# --- the config diff against M's logged config ----------------------------------------------------------------------
LOG = """[2026-10-18 14:33:47,700  train.py 168  INFO]  global batch size: 6 (3 per GPU x 2 GPUs)
[2026-10-18 14:33:47,703  train.py 172  INFO]  cfg_file         cfgs/da-ieee-access/x.yaml
[2026-10-18 14:33:47,710  config.py 13  INFO]  cfg.ROOT_DIR: /home/koyama/code/ST3D
[2026-10-18 14:33:47,710  config.py 10  INFO]
cfg.DATA_CONFIG_TAR = edict()
[2026-10-18 14:33:47,711  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.SHIFT_COOR: [0.0, 0.0, -0.044]
[2026-10-18 14:33:47,711  config.py 13  INFO]  cfg.MODEL.DENSE_HEAD.HEAD_DICT: {'center': {'out_channels': 2}}
cfgs/da-ieee-access/da_waymo_dataset.yaml is loaded
"""


def test_parse_config_lines_reads_a_train_log_block():
    got = m.parse_config_lines(LOG.split('\n'))
    assert got == {'cfg.ROOT_DIR': '/home/koyama/code/ST3D', 'cfg.DATA_CONFIG_TAR': '<edict>',
                   'cfg.DATA_CONFIG_TAR.SHIFT_COOR': '[0.0, 0.0, -0.044]',
                   'cfg.MODEL.DENSE_HEAD.HEAD_DICT': "{'center': {'out_channels': 2}}"}
    twice = LOG + '[2026-10-18 14:33:48,000  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.SHIFT_COOR: [0.0, 0.0, 0.0]\n'
    with pytest.raises(ValueError, match='logged twice'):
        m.parse_config_lines(twice.split('\n'))


def test_config_diff_of_each_row_is_the_bookkeeping_and_its_key():
    prev = os.getcwd()
    os.chdir(TOOLS)
    try:
        s = m.spec(666)
        mm = m.config_as_train_logs_it(s['m_cfg'])
        assert mm['cfg.DATA_CONFIG_TAR.SHIFT_COOR'] == '[0.0, 0.0, -0.044]' and len(mm) > 200
        assert m.config_diff(mm, m.config_as_train_logs_it(s['m_cfg'])) == {}
        for row in m.ROWS:
            key = 'cfg.DATA_CONFIG_TAR.' + (m.GT_KEY if row == 'plgt' else m.PM_KEY)
            book, want, rest = m.split_diff(m.config_diff(mm, m.config_as_train_logs_it(s['cfg'][row])), (key,))
            assert rest == {} and list(want) == [key] and want[key][0] is None
            assert set(book) == set(m.BOOKKEEPING)
            assert book['cfg.EXP_GROUP_PATH'] == ['da-ieee-access', 'da-ieee-access-analysis/item106']
    finally:
        os.chdir(prev)


# --- the drift dump's layout ----------------------------------------------------------------------------------------
class _FakeDataset:
    def __init__(self, bump=None):
        self.bump = bump

    def __getitem__(self, i):
        pts = np.random.rand(5, 4).astype(np.float32)
        if self.bump == i:
            pts[0, 0] += 1.0
        return {'points': pts, 'gt_boxes': np.full((2, 8), float(i)), 'frame_id': 'f%d' % i, 'use_lead_xyz': True}


def test_dump_streams_layout_matches_loader_identity_compare(tmp_path):
    a, b, c = (str(tmp_path / x) for x in ('a.npz', 'b.npz', 'c.npz'))
    assert m.dump_streams(_FakeDataset(), [0, 3, 7], 106000, a) == 6
    m.dump_streams(_FakeDataset(), [0, 3, 7], 106000, b)
    m.dump_streams(_FakeDataset(bump=3), [0, 3, 7], 106000, c)
    assert li.compare(a, b) == 0
    assert li.compare(a, c) == 1
    z = np.load(a)
    assert sorted(z.files)[:3] == ['0.0.gt_boxes', '0.0.points', '3.0.gt_boxes'] and "0.0.frame_id='f0'" in z['__other__']


# --- xcheck (c): X's path against the plain GT path ------------------------------------------------------------------
class _ShuffledDataset:
    """Fixed boxes; the cloud comes back in an np.random order, as shuffle_points serves it. offset moves the cloud."""
    def __init__(self, offset=0.0):
        self.infos = [{'frame_id': 'f%d' % i} for i in range(6)]
        self.offset = offset
        self.data_augmentor = type('A', (), {'data_augmentor_queue': ['x']})()

    def __len__(self):
        return len(self.infos)

    def set_pseudo_labels(self, labels):
        self.labels = labels

    def __getitem__(self, i):
        pts = (np.arange(40, dtype=np.float32).reshape(10, 4) + i + self.offset)[np.random.permutation(10)]
        return {'points': pts, 'voxels': pts[:, None, :], 'voxel_coords': np.zeros((10, 4), np.int32),
                'voxel_num_points': np.ones(10, np.int32), 'gt_boxes': np.array([[1.0, 2, 0, 4, 2, 1.5, 0, 1]])}


def _fake_targets(head, side, gt):
    import torch
    hm = torch.zeros(1, 3, 4, 4)
    hm[0, 0, 0, 0] = 1
    return {'heatmaps': [hm], 'target_boxes': [torch.zeros(1)], 'inds': [torch.zeros(1)], 'masks': [torch.zeros(1)],
            'heatmap_masks': [None]}


@pytest.mark.parametrize('offset, want', [(0.0, True), (0.5, False)])
def test_x_against_plain_gt_draws_one_shuffle_for_both_loaders(monkeypatch, offset, want):
    """Pre-fix, ds_x[i] and ds_p[i] were read one after the other, each with its own shuffle draw, so equal clouds read as
    different (xcheck 38527: points equal on 0 of 150 frames, boxes and targets on 150). A real cloud difference must still
    fail."""
    cfg = EasyDict({'DATA_CONFIG_TAR': EasyDict({'USE_PSEUDO_LABEL': True, GT_KEY: '/x.pkl'})})
    made = []

    def fake_dataset(c):
        made.append(c.DATA_CONFIG_TAR.USE_PSEUDO_LABEL)
        return _ShuffledDataset(0.0 if c.DATA_CONFIG_TAR.USE_PSEUDO_LABEL else offset)
    monkeypatch.setattr(m, '_target_dataset', fake_dataset)
    np.random.seed(0)
    st = m.x_against_plain_gt(cfg, {}, 6, lambda c: (None, 4, None, None), _fake_targets)
    assert made == [True, False] and GT_KEY in cfg.DATA_CONFIG_TAR     # the plain path drops the key on a copy only
    assert st['frames'] == 6 and st['boxes_equal'] == 6 and st['targets_equal'] == 6
    assert st['points_equal'] == (6 if want else 0) and st['PASS'] is want
