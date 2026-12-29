"""Item 159's W->N configs (experiments_md 20261003_05 §5 item 159): ST3D++ and DTS in our settings, each resolving to its N->K row
of item 51 with the source and target swapped exactly as the source-only pair swaps them, plus the stated changes. CPU only.
"""
import pytest

from test_item51_configs import CUTS, diff, resolve

I = 'cfgs/da-ieee-access/item159/'
NK, WN = 'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2kitti.yaml', 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo.yaml'
AUG = 'DATA_CONFIG_TAR.DATA_AUGMENTOR.'


def pair_swap():
    return diff(resolve(NK), resolve(WN))


def row_diff(row):
    d = diff(resolve('cfgs/da-ieee-access/item51/centerpoint-%s-nuscenes2kitti.yaml' % row),
             resolve(I + 'centerpoint-%s-waymo2nuscenes.yaml' % row))
    return {k: v for k, v in d.items() if k not in CUTS}


def without_overridden(swap, extra, self_training_keys):
    """The pair swap minus the keys the row itself sets (the target's augmentation and the schedule)."""
    out = {k: v for k, v in swap.items() if k not in self_training_keys}
    out.update(extra)
    return out


def test_st3dpp_is_the_n2k_row_with_the_pair_swapped():
    d = row_diff('st3dpp')
    swap = without_overridden(pair_swap(), {}, {k for k in pair_swap() if k.startswith(AUG) or k == 'OPTIMIZATION.NUM_EPOCHS'})
    assert d == swap
    s = resolve(I + 'centerpoint-st3dpp-waymo2nuscenes.yaml')
    assert s.OPTIMIZATION.NUM_EPOCHS == 30 and s.OPTIMIZATION.LR == 0.0015
    assert s.DATA_CONFIG.DATASET == 'WaymoDataset' and s.DATA_CONFIG_TAR.DATASET == 'NuScenesDataset'
    assert s.SELF_TRAIN.DSNORM and s.SELF_TRAIN.SRC.USE_DATA and 'MODEL_TEACHER' not in s.SELF_TRAIN


def test_dts_is_the_n2k_row_with_the_pair_swapped_and_the_released_w2n_method_values():
    d = row_diff('dts')
    drop = {k for k in pair_swap() if k.startswith(AUG) or k == 'OPTIMIZATION.NUM_EPOCHS'}
    aug = d.pop(AUG + 'AUG_CONFIG_LIST')[1]
    assert aug == [{'NAME': 'random_world_flip', 'ALONG_AXIS_LIST': ['x', 'y']},
                   {'NAME': 'random_world_rotation', 'WORLD_ROT_ANGLE': [-0.3925, 0.3925]},
                   {'NAME': 'random_world_scaling', 'WORLD_SCALE_RANGE': [0.95, 1.05]}]
    assert d == without_overridden(pair_swap(), {
        AUG + 'DISABLE_AUG_LIST': (['placeholder'], ['random_object_scaling', 'random_object_rotation']),
        'DATA_CONFIG_TAR.DTS_VIEWS.NUM_BEAMS': (64, None), 'DATA_CONFIG_TAR.DTS_VIEWS.KEEP_PROB': (0.75, None),
        'DATA_CONFIG_TAR.DTS_VIEWS.TEACHER_KEEP_PROB': (0.75, None), 'DATA_CONFIG_TAR.DTS_VIEWS.MODE': (None, 'upsample'),
        'DATA_CONFIG_TAR.DTS_VIEWS.BEAM_PROB': (None, 0.5), 'DATA_CONFIG_TAR.DTS_VIEWS.PHI_THRESHOLD': (None, 0.03),
        'OPTIMIZATION.NUM_EPOCHS': (10, 15)}, drop)


def test_dts_method_values_equal_the_released_settings_row():
    """The views, augmentation, schedule and DTS block are item 132 B2's, which test_item132 checks against the release files."""
    ours, rel = resolve(I + 'centerpoint-dts-waymo2nuscenes.yaml'), resolve(
        'cfgs/da-ieee-access/item132/centerpoint-car-official-dts-waymo2nuscenes.yaml')
    assert ours.DATA_CONFIG_TAR.DTS_VIEWS == rel.DATA_CONFIG_TAR.DTS_VIEWS
    assert ours.DATA_CONFIG_TAR.DATA_AUGMENTOR.AUG_CONFIG_LIST == rel.DATA_CONFIG_TAR.DATA_AUGMENTOR.AUG_CONFIG_LIST
    assert ours.OPTIMIZATION.NUM_EPOCHS == rel.OPTIMIZATION.NUM_EPOCHS and ours.OPTIMIZATION.LR == rel.OPTIMIZATION.LR
    assert ours.SELF_TRAIN.DTS == rel.SELF_TRAIN.DTS


def test_d0w_is_the_source_only_recipe_plus_the_released_beam_drop():
    d = diff(resolve(WN), resolve(I + 'centerpoint-dts-d0-sourceonly-waymo.yaml'))
    rel = resolve('cfgs/da-ieee-access/item132/centerpoint-car-official-dts-start-waymo2nuscenes.yaml')
    p = 'DATA_CONFIG.TRAIN_BEAM_DOWNSAMPLE.'
    assert set(d) == {p + 'TOP_CALIB', p + 'SIDE_CALIB', p + 'BEAM_PROB'}
    assert d[p + 'BEAM_PROB'][1] == rel.DATA_CONFIG.TRAIN_BEAM_DOWNSAMPLE.BEAM_PROB and len(d[p + 'BEAM_PROB'][1]) == 200


@pytest.mark.parametrize('rel', ['centerpoint-st3dpp-waymo2nuscenes.yaml', 'centerpoint-dts-waymo2nuscenes.yaml',
                                 'centerpoint-dts-d0-sourceonly-waymo.yaml'])
def test_our_protocol(rel):
    c = resolve(I + rel)
    assert c.CLASS_NAMES == ['Car', 'Pedestrian', 'Cyclist'] and c.ONTOLOGY == 'kitti'
    for ds in (c.DATA_CONFIG, c.DATA_CONFIG_TAR):
        assert ds.POINT_FEATURE_ENCODING.used_feature_list == ['x', 'y', 'z']
        assert 'INTENSITY_SCALE' not in ds
    assert c.DATA_CONFIG.SAMPLED_INTERVAL.train == 2 and c.DATA_CONFIG_TAR.SHIFT_COOR == [0.0, 0.0, 1.75]
    assert c.DATA_CONFIG_TAR.get('MAX_SWEEPS', 1) == 1
    assert c.MODEL.POST_PROCESSING.SCORE_THRESH == 0.0001 == c.MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH
    if 'SELF_TRAIN' in c:   # target labels never reach the optimiser; the cuts, once in, are three label-free values each
        assert c.DATA_CONFIG_TAR.USE_PSEUDO_LABEL is True
        for k in ('SCORE_THRESH', 'NEG_THRESH'):
            v = c.SELF_TRAIN.get(k)
            assert v is None or (len(v) == 3 and all(0 < x <= 1.01 for x in v))
        if c.SELF_TRAIN.get('SCORE_THRESH') is not None:
            assert all(s >= n for s, n in zip(c.SELF_TRAIN.SCORE_THRESH, c.SELF_TRAIN.NEG_THRESH))
