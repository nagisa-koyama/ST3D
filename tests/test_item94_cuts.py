"""Item 94's rule-B configs and launcher (experiments_md 20261003_05 §5 item 94): L->N's method row retrained with the
label-free cuts from the same full-AdaBN teacher (ldb35c2o epoch 30). The two flat configs point the teacher at Lyft val
through its own training block; only the adapted one may carry TEACHER_ADABN, because generate_pseudo_labels.py adapts on
the flat config's own target (Lyft val) whenever the key is present. Run from the repo root inside the container."""
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
P = TOOLS / 'analysis' / 'pseudo_label_threshold'
ROW = 'cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-lyft2nuscenes.yaml'
BASE = 'cfgs/da-ieee-access/centerpoint-st3d-dsbn-lyft2nuscenes.yaml'
TEACHER = 'cfgs/da-ieee-access/centerpoint-sourceonly-lyft.yaml'
ADABN = P / 'cfgs' / 'item94_ldb35c2o_adabn_on_lyft_val.yaml'
ASTRAINED = P / 'cfgs' / 'item94_ldb35c2o_astrained_on_lyft_val.yaml'


def resolved(cfg, block):
    out = subprocess.run([sys.executable, '-c', 'import sys, json; sys.path.insert(0, "."); import _init_path; '
                          'from easydict import EasyDict; from pcdet.config import cfg_from_yaml_file; '
                          'c = cfg_from_yaml_file(sys.argv[1], EasyDict()); '
                          'b = c; [b := b[k] for k in sys.argv[2].split(".")]; print(json.dumps(b))', cfg, block],
                         cwd=TOOLS, check=True, capture_output=True, text=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_committed_flat_configs_are_what_the_generator_writes(tmp_path):
    for cfg, committed in ((ROW, ADABN), (BASE, ASTRAINED)):
        out = tmp_path / committed.name
        subprocess.run([sys.executable, str(P / 'make_teacher_on_source_val_cfg.py'), '--cfg_file', cfg, '--source_from',
                        TEACHER, '--out', str(out)], cwd=TOOLS, check=True, capture_output=True)
        assert yaml.safe_load(open(out)) == yaml.safe_load(open(committed)), committed.name


def test_flat_configs_read_lyft_val_through_the_teacher_block():
    src = resolved(TEACHER, 'DATA_CONFIG')
    for f in (ADABN, ASTRAINED):
        tar = yaml.safe_load(open(f))['DATA_CONFIG_TAR']
        assert tar['DATASET'] == 'LyftDataset' and tar['DATA_SPLIT'] == {'train': 'val', 'test': 'val'}
        assert tar['INFO_PATH'] == {'train': ['lyft_infos_val.pkl'], 'test': ['lyft_infos_val.pkl']}
        for k in set(src) | set(tar):
            if k not in ('DATA_SPLIT', 'INFO_PATH', 'USE_PSEUDO_LABEL', '_BASE_CONFIG_'):
                assert src.get(k) == tar.get(k), (f.name, k)


def test_only_the_adapted_flat_config_carries_teacher_adabn():
    a, t = yaml.safe_load(open(ADABN)), yaml.safe_load(open(ASTRAINED))
    assert a['SELF_TRAIN']['TEACHER_ADABN'] == {'FRAMES': 1000, 'MIX': 1.0, 'BATCH_SIZE': 4}
    assert 'TEACHER_ADABN' not in t['SELF_TRAIN']
    # the teacher network is 27594's, in both
    teacher = resolved(ROW, 'SELF_TRAIN.MODEL_TEACHER')
    assert a['SELF_TRAIN']['MODEL_TEACHER'] == teacher and t['SELF_TRAIN']['MODEL_TEACHER'] == teacher
    # nothing else differs but the cuts, which the generators override with the floor
    for d in (a, t):
        d['SELF_TRAIN'].pop('TEACHER_ADABN', None)
        d['SELF_TRAIN'].pop('SCORE_THRESH')
    assert a == t


def test_row_launcher_matches_the_old_rows():
    env = dict(os.environ, DRY='1')
    for seed, old in ((666, '27594'), (667, '28304')):
        out = subprocess.run(['bash', 'scripts/_item94_launch_20261203.sh', 'row', str(seed)], cwd=TOOLS, env=env,
                             check=True, capture_output=True, text=True).stdout
        assert '--seed %d' % seed in out and 'read against %s' % old in out
        assert '--ddp_sampler_seed' not in out.replace('no --ddp_sampler_seed', '') and '--sync_bn' not in out
        assert '--gres=gpu:2' in out and 'run-20260924_111041-ldb35c2o/files/ckpt/checkpoint_epoch_30.pth' in out


def test_row_config_is_27594s_but_the_cuts():
    """The retrained row resolves to 27594's config except the two cut lists (and its TAG); rule A's step 6 raised Car's
    as-trained rule-B cut 0.13 to its NEG_THRESH."""
    new = 'cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-labelfreecuts-lyft2nuscenes.yaml'
    a, b = resolved(new, 'SELF_TRAIN'), resolved(ROW, 'SELF_TRAIN')
    assert a['SCORE_THRESH'] == [0.226, 0.33, 0.35] and a['NEG_THRESH'] == [0.226, 0.248, 0.232]
    assert all(s >= n for s, n in zip(a['SCORE_THRESH'], a['NEG_THRESH']))
    for d in (a, b):
        d.pop('SCORE_THRESH'), d.pop('NEG_THRESH')
    assert a == b
    for block in ('MODEL', 'DATA_CONFIGS', 'DATA_CONFIG_TAR', 'OPTIMIZATION', 'CLASS_NAMES', 'ONTOLOGY'):
        assert resolved(new, block) == resolved(ROW, block), block
