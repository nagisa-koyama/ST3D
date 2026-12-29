"""Items 166 / 167 (experiments_md T05 §5): CPU check of the two scoring blocks before their scorings are read. From ST3D/tools, in the
container:  python3 analysis/item166_checks.py --out <json>
For nuScenes val (item 166) and Waymo val at rule G (item 167), item 145's c2: the fixed draw gives the same 40 evaluation clouds with and
without a statistics pass before it, and different ones when the reseed is left out. Exit 1 on a failure.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _init_path  # noqa: F401,E402

A = 'cfgs/da-ieee-access-analysis/'
BLOCKS = {'nuscenes': A + 'item156/iassd-ringpattern-pb20480-waymo2nuscenes.yaml', 'waymo': A + 'item167/iassd-pb-evalonly-n2w.yaml'}


def main():
    import item145_checks as C
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res = {}
    for name, path in BLOCKS.items():
        cfg = C.load(path)
        res[name] = C.c2(name, cfg, cfg.DATA_CONFIG_TAR)
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    ok = all(r['pass_'] and r['differ_without_reseed'] > 0 for r in res.values())
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
