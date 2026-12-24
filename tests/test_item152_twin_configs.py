"""experiments_md 20261003_05 §5 item 152: the control of pseudo-labelling (twin E = the row's command with
SELF_TRAIN.TAR.LOSS_WEIGHT 0.0) on W->N, P_s->N and L->N. T, E and PL are all scored through the STUDENT config, and G = E_src -
T_src crosses the teacher's training config and the student's, so the two must agree apart from the pseudo-labelling keys."""
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
sys.path.insert(0, TOOLS)
import _init_path  # noqa: F401,E402

PAIRS = {   # pair: (teacher's training config, student config = the row's)
    'w2n': ('cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml',
            'cfgs/da-ieee-access/centerpoint-ringpattern-st3d-waymo2nuscenes.yaml'),
    'p2n': ('cfgs/da-ieee-access/centerpoint-ringpattern-pandaset2nuscenes.yaml',
            'cfgs/da-ieee-access/centerpoint-ringpattern-st3d-pandaset2nuscenes.yaml'),
    'l2n': ('cfgs/da-ieee-access/centerpoint-ringpattern-v2-lyft2nuscenes.yaml',
            'cfgs/da-ieee-access/centerpoint-ringpattern-v2-st3d-lyft2nuscenes.yaml'),
}


def load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        c = EasyDict()
        cfg_from_yaml_file(path, c)
    finally:
        os.chdir(cwd)
    return c


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'}
    if isinstance(x, list):
        return [plain(v) for v in x]
    return x


def test_student_config_is_the_teachers_plus_pseudo_labelling():
    for pair, (t, s) in PAIRS.items():
        T, S = plain(load(t)), plain(load(s))
        assert set(S) - set(T) == {'SELF_TRAIN'} and not set(T) - set(S), pair
        for k in T:
            if k == 'DATA_CONFIG_TAR':
                tar = dict(S[k])
                assert tar.pop('USE_PSEUDO_LABEL') is True, pair
                assert tar == T[k], pair
            else:
                assert S[k] == T[k], (pair, k)


def test_targets_are_xyz_so_the_pass_input_fix_changes_nothing():
    """1e87097 (2026-12-16) changed the pass's input features only for an x, y, z, intensity target."""
    for pair, (_, s) in PAIRS.items():
        assert list(load(s).DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.used_feature_list) == ['x', 'y', 'z'], pair


def test_the_set_changes_one_float():
    for pair, (_, s) in PAIRS.items():
        w = load(s).SELF_TRAIN.TAR.LOSS_WEIGHT
        assert isinstance(w, float) and w == 1.0, pair


def test_submit_script_names_the_rows_commands():
    """The twin's command is the row's (config, both pretrained paths, seed, epochs, layout) plus the --set."""
    src = open(os.path.join(TOOLS, 'scripts', '_item152_submit_20261224.sh')).read()
    for pair, (_, s) in PAIRS.items():
        assert s in src, pair
    for ckpt in ('run-20261008_212958-87h61vfd/files/ckpt/checkpoint_epoch_7.pth',
                 'run-20261010_193142-lf9c36yn/files/ckpt/checkpoint_epoch_115.pth',
                 'run-20261213_223427-itfkc9od/files/ckpt/checkpoint_epoch_30.pth'):
        assert ckpt in src, ckpt
    twin = src.split('N=i152E$WHAT')[1]
    pt = src.split('if [ "$WHAT" = pt ]')[1].split('exit 0')[0]
    assert twin.count('--set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0') == 2          # the dry-run line and the submission
    assert '--set' not in pt                                                # PL and T are scored as saved
    assert '--sync_bn' not in src and '--ddp_sampler_seed' not in src
    assert re.search(r'--seed 666\b', src)
