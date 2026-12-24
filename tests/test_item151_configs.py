"""T05 §5 item 151: EQ on P_s->P_f, the single-sweep-density control for accumulation (item 143 analysis 2's design).

- EQ differs from the accumulation row's training config (41381 / 41382) only in the five HIST keys, the reference key
  (the single-sweep rows' own config) and the two processor entries inserted after shuffle_points.
- EQ keeps the accumulation row's depth, compensation, voxel cap, epochs and batch; the reference is S's config at one sweep
  with the same point-cloud range.
- The identity config differs from EQ only in the reference, which is the accumulation row's own config.
- EQ's checkpoints score through the accumulation row's config: same model, classes and target block.
- analysis/item143_eq_checks.py takes '-' as the block of a one-DATA_CONFIG row.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import item143_eq_checks as chk  # noqa: E402

D = 'cfgs/da-ieee-access-analysis/item151/'
EQ = D + 'centerpoint-item151-ps2pf-eq.yaml'
IDN = D + 'centerpoint-item151-ps2pf-eq-identity.yaml'
ACC = 'cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep-rule150k.yaml'
S = 'cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml'
HIST = {'HIST_DIST_ON_THE_FLY': True, 'HIST_DIST_IN_GRID': True, 'HIST_DIST_FRAMES': 1000, 'HIST_DIST_BINS': 50,
        'HIST_DIST_MAX_DIST': 75.0}


def load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return cfg_from_yaml_file(path, EasyDict())
    finally:
        os.chdir(cwd)


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def test_eq_adds_only_the_count_match():
    a, b = plain(load(EQ)), plain(load(ACC))
    da, db = a['DATA_CONFIG'], b['DATA_CONFIG']
    for k, v in HIST.items():
        assert da.pop(k) == v and k not in db
    assert da.pop('HIST_DIST_REFERENCE_CFG') == S
    assert 'HIST_DIST_REFERENCE_BLOCK' not in da and 'HIST_DIST_FOV_DEGREE' not in da
    pa, pb = da.pop('DATA_PROCESSOR'), db.pop('DATA_PROCESSOR')
    assert [p['NAME'] for p in pb] == ['mask_points_and_boxes_outside_range', 'shuffle_points', 'transform_points_to_voxels']
    assert [p['NAME'] for p in pa] == ['mask_points_and_boxes_outside_range', 'shuffle_points', 'sample_points_hist_based',
                                       'transform_points_to_voxels']
    assert pa[2] == {'NAME': 'sample_points_hist_based', 'MIN_HIST_BIN_FRACTION': 0.0, 'DROP_EMPTIED_GT_BOXES': True}
    assert [pa[0], pa[1], pa[3]] == pb
    assert a == b


def test_eq_keeps_the_accumulation_row():
    c = load(EQ)
    assert c.DATA_CONFIG.MAX_SWEEPS == 2 and c.DATA_CONFIG.GT_BOXES_MOTION_COMPENSATION is True
    vox = c.DATA_CONFIG.DATA_PROCESSOR[-1]
    assert vox.MAX_NUMBER_OF_VOXELS == {'train': 150000, 'test': 150000}
    assert c.OPTIMIZATION.NUM_EPOCHS == 115 and c.OPTIMIZATION.BATCH_SIZE_PER_GPU == 3


def test_reference_is_the_single_sweep_rows_config():
    r, a = load(S), load(EQ)
    assert r.DATA_CONFIG.MAX_SWEEPS == 1
    assert list(r.DATA_CONFIG.POINT_CLOUD_RANGE) == list(a.DATA_CONFIG.POINT_CLOUD_RANGE)
    assert r.DATA_CONFIG.DATASET == a.DATA_CONFIG.DATASET == 'PandasetDataset'
    assert r.DATA_CONFIG.LIDAR_DEVICE == a.DATA_CONFIG.LIDAR_DEVICE == 0


def test_identity_differs_only_in_the_reference():
    a, b = plain(load(IDN)), plain(load(EQ))
    assert a['DATA_CONFIG'].pop('HIST_DIST_REFERENCE_CFG') == ACC
    assert b['DATA_CONFIG'].pop('HIST_DIST_REFERENCE_CFG') == S
    assert a == b


def test_accumulation_config_scores_eq_checkpoints():
    a, b = plain(load(EQ)), plain(load(ACC))
    assert a['MODEL'] == b['MODEL'] and a['CLASS_NAMES'] == b['CLASS_NAMES']
    assert a['DATA_CONFIG_TAR'] == b['DATA_CONFIG_TAR'] and a.get('ONTOLOGY') == b.get('ONTOLOGY')


def test_cli_block_token():
    assert chk.cli_block('-') is None
    assert chk.cli_block('NUSCENES_N008') == 'NUSCENES_N008'


def test_reader_words():
    import item151_read as rd
    assert rd.word([1.9, 1.5]) == 'level' and rd.word([-1.0, 2.9]) == 'level'
    assert rd.word([-2.0, -4.0]) == 'below' and rd.word([2.0, 3.5]) == 'above'
    assert rd.word([-5.0, -1.0]) == 'unresolved' and rd.word([4.5, 1.2]) == 'unresolved'
    assert rd.WORDS_R1['below'] == 'count needed' and rd.WORDS_R3['above'] == 'the margin survives'


def test_reader_references_match_the_records():
    """The fixed reference values: the accumulation rows 80.78 / 66.19 as trained (item 138 (i)); full AdaBN 73.92 / 51.87
    (item 141); the single-sweep rows 71.99 / 69.27 as trained (B1)."""
    import item151_read as rd
    m = lambda d, k, i: round(sum(d[s][k][i] for s in rd.SEEDS) / 2, 2)
    assert (m(rd.ACC, 'asT', 0), m(rd.ACC, 'asT', 1)) == (80.78, 66.19)
    assert (m(rd.ACC, 'plain', 0), m(rd.ACC, 'plain', 1)) == (73.92, 51.87)
    assert [rd.S[s]['asT'][0] for s in rd.SEEDS] == [71.99, 69.27]
    assert [rd.ACC[s]['job'] for s in rd.SEEDS] == [41381, 41382] and [rd.S[s]['job'] for s in rd.SEEDS] == [26389, 32124]


def test_reader_gates_on_an_accumulation_row_log():
    """c4 on 41381's own log: every layout line is there; only the calibration line is absent (41381 is not calibrated)."""
    import item151_read as rd
    if not os.path.isdir(rd.LOGS) or not any(f.startswith('error_41381_') for f in os.listdir(rd.LOGS)):
        return
    bad = rd.train_gates(41381, 666)
    assert bad == ['job 41381: matched to the single-sweep config missing'], bad


def test_frame_infos_finds_pandasets_frame_list():
    """42463 died on `ds_id.infos`: PandaSet keeps its frames in `pandaset_infos`. frame_infos finds either."""
    class PandaLike:
        pandaset_infos = [{'lidar_path': 'a'}]

    class NuscLike:
        infos = [{'lidar_path': 'b'}]

    assert chk.frame_infos(PandaLike()) is PandaLike.pandaset_infos
    assert chk.frame_infos(NuscLike()) is NuscLike.infos
    try:
        chk.frame_infos(object())
    except AttributeError:
        pass
    else:
        raise AssertionError('a dataset without a frame list must raise')


def _sequence_start_share(n_frames_measured, n_seq=61, seq_len=80):
    """Share of the gate's strided frames that are a sequence's first frame, on PandaSet's train split (61 x 80, in order)."""
    frames = chk.strided(n_seq * seq_len, n_frames_measured)
    return sum(1 for i in frames if i % seq_len == 0) / len(frames)


def test_gate_frames_meet_sequence_starts_as_training_does():
    """The accumulation row adds the PRECEDING frame, so a sequence start holds one sweep and EQ thins it to about half of S.
    v1 measured 300 frames at stride 16, which divides 80: 20 % sequence starts against 1.25 % in training, and its gate (42467)
    read 0.923 for that reason alone. The v2 runner's frame count must meet them at about the training share."""
    import re
    runner = open(os.path.join(TOOLS, 'scripts', '_item151_cpu_v2_20261224.sh')).read()
    n = int(re.search(r'^N=(\d+)$', runner, re.M).group(1))
    assert abs(_sequence_start_share(300) - 0.20) < 1e-9          # v1, the bug
    assert 0.005 <= _sequence_start_share(n) <= 0.025, (n, _sequence_start_share(n))
    assert '"$N"' in runner.split('measure_eq)')[1].split(';;')[0] and '"$N"' in runner.split('measure_ref)')[1].split(';;')[0]


def _thinning_processor(rate_at_5m):
    """A DataProcessor holding only what sample_points_hist_based reads: rate 1 everywhere except the 4.5-6.0 m bin."""
    from pcdet.datasets.processor.data_processor import DataProcessor
    import numpy as np
    dp = object.__new__(DataProcessor)
    dp.training = True
    dp.hist_dist_src = np.ones(50)
    dp.hist_dist_tgt = np.ones(50)
    dp.hist_dist_tgt[3] = rate_at_5m
    dp.hist_max_dist = 75.0
    dp.hist_fg_src = dp.hist_fg_tgt = dp.hist_bg_src = dp.hist_bg_tgt = None
    return dp


def _scene():
    """Box A at 5 m holding 20 points (all in the thinned bin), box B at 20 m holding none, both Car; 30 points at 30 m."""
    import numpy as np
    rng = np.random.RandomState(0)
    a = np.c_[5.0 + rng.uniform(-0.4, 0.4, 20), rng.uniform(-0.4, 0.4, 20), rng.uniform(-0.4, 0.4, 20), np.zeros(20)]
    far = np.c_[30.0 + rng.uniform(-1, 1, 30), rng.uniform(-1, 1, 30), np.zeros(30), np.zeros(30)]
    boxes = np.array([[5.0, 0, 0, 1.0, 1.0, 1.0, 0, 1], [20.0, 0, 0, 1.0, 1.0, 1.0, 0, 1]], dtype=np.float32)
    return {'points': np.vstack([a, far]).astype(np.float32), 'gt_boxes': boxes}


def test_thinning_drops_only_the_boxes_it_empties():
    """42473: drop_empty_gt_boxes after the thinning also dropped boxes that held no point before it (B). The sampler's
    DROP_EMPTIED_GT_BOXES drops A (emptied by the thinning) and keeps B; with the key absent nothing is dropped."""
    import numpy as np
    cfg = {'MIN_HIST_BIN_FRACTION': 0.0, 'DROP_EMPTIED_GT_BOXES': True}
    np.random.seed(0)
    out = _thinning_processor(1e-12).sample_points_hist_based(_scene(), config=cfg)
    assert len(out['points']) == 30
    assert out['gt_boxes'][:, 0].tolist() == [20.0]
    np.random.seed(0)
    out = _thinning_processor(1e-12).sample_points_hist_based(_scene(), config={'MIN_HIST_BIN_FRACTION': 0.0})
    assert len(out['gt_boxes']) == 2
    np.random.seed(0)
    out = _thinning_processor(1.0).sample_points_hist_based(_scene(), config=cfg)    # the identity: nothing emptied
    assert len(out['points']) == 50 and len(out['gt_boxes']) == 2


def test_dropping_emptied_boxes_draws_no_random_number():
    """The kept points must not depend on the key: the drop runs after the one draw of the thinning."""
    import numpy as np
    np.random.seed(3)
    a = _thinning_processor(0.5).sample_points_hist_based(_scene(), config={'MIN_HIST_BIN_FRACTION': 0.0})
    after_a = np.random.rand()
    np.random.seed(3)
    b = _thinning_processor(0.5).sample_points_hist_based(
        _scene(), config={'MIN_HIST_BIN_FRACTION': 0.0, 'DROP_EMPTIED_GT_BOXES': True})
    assert np.array_equal(a['points'], b['points']) and np.random.rand() == after_a
