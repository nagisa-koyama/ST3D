"""tab:main's N->W row at its own depth, for the example figure's panel (f) (paper session's request, 2026-12-06 evening,
from its user: the panel must match tab:main's N->W row exactly). ANALYSIS only; CPU; reads loaders, trains nothing.

tab:main's N->W row is the A4 chain (experiments_md 20261003_05 §5 item 101): teacher 29354 (dladrdz3, frozen 72be0b6),
Boston 22 / Singapore 17 sweeps, pseudo-labelling row 29511 (emkcgj5y, frozen fbb2803; target SHIFT_COOR z -0.044 by
rule G, every 10th Waymo TRAIN frame). The files of fig_example_clouds_dump.py's N2W pair are 27471's (Boston 15).

From ST3D/tools inside the container, after fig_example_clouds_dump.py has written --out (it reads that run's picks):
    python analysis/fig_example_clouds_dump_a4.py --out /home/koyama/data/fig_examples

Writes into --out, beside the existing files:
  N2W_nuscenes_accum_a4.npz      29354's Boston block (MAX_SWEEPS 22) as its loader gives it, augmentation off, seed 666
  N2W_nuscenes_single_a4.npz     the same block at MAX_SWEEPS 1, ONLY if it differs from N2W_nuscenes_single.npz or the
                                 keyframe had to change (else the README says the existing file is identical)
  N2W_waymo_reference_a4.npz     29511's Waymo target view of the same Waymo frame (evaluation mode, TRAIN split)
  manifest_a4.json, README_a4.md, preview/N2W_a4.png

Keyframe: the existing nuScenes token if it has 21 distinct real sweeps behind it (padded copies are not counted; see
fig_example_clouds_dump.distinct_sweep_count), else the first keyframe by the same car rule that has them.
Checks: the token's distinct sweeps and travel direction (the loader frame's forward axis), the number of distinct
time lags in the 22- and the 15-sweep clouds, the 15-sweep cloud inside the 22-sweep one, the single views compared
array by array, and the two Waymo views compared point by point after the SHIFT_COOR difference.
"""
import argparse
import copy
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_example_clouds_dump as F  # noqa: E402

A4_TEACHER = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2waymo.yaml'       # 29354
A4_STUDENT = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml'  # 29511
JOBS = [('29354', 'N->W teacher of tab:main (A4 stage 1, Boston 22 / Singapore 17)', A4_TEACHER, '72be0b6', 'dladrdz3'),
        ('29511', 'N->W row of tab:main (A4 stage 3; its Waymo target view only)', A4_STUDENT, 'fbb2803', 'emkcgj5y')]
DEPTH, DEPTH_SG = 22, 17


def sweep_summary(info, n):
    """Distinct real sweeps among the first n stored (and in all), and the travel direction: minus the x-y unit vector
    of the oldest of those sweeps' sensor origins in the keyframe's frame (None when the vehicle moved < 1 m)."""
    sw, lp = info['sweeps'], info['lidar_path']
    t = [np.asarray(s['transform_matrix'], dtype=np.float64)[:3, 3] for s in sw[:n] if s.get('transform_matrix') is not None]
    d = float(np.hypot(*t[-1][:2])) if t else 0.0
    travel = None if d < 1.0 else [round(float(v), 3) for v in -t[-1][:2] / d]
    return dict(stored=len(sw), distinct_in_first_14=F.distinct_sweep_count(sw[:14], lp), n=n,
                distinct_in_first_n=F.distinct_sweep_count(sw[:n], lp), distinct_in_all=F.distinct_sweep_count(sw, lp),
                oldest_origin_distance_m=round(d, 2), travel_direction_xy=travel)


def load_npz(path):
    """The arrays of an npz as a dict, with the file CLOSED (an open npz on NFS turns a later unlink into a .nfs* file
    that blocks removing its directory: job 38502)."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def clear_work_dir(work):
    """Remove the files left in `work`, then `work` itself if it is empty. NFS placeholders (.nfs*) of files some
    process still holds open are left alone, and so is the directory then. Returns the names left behind."""
    left = []
    for p in sorted(Path(work).iterdir()):
        if p.name.startswith('.nfs'):
            left.append(p.name)
            continue
        p.unlink()
    if not left:
        Path(work).rmdir()
    return left


def same_arrays(a, b, keys):
    return {k: bool(k in a and k in b and a[k].shape == b[k].shape and np.array_equal(a[k], b[k])) for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='/home/koyama/data/fig_examples')
    a = ap.parse_args()
    out = Path(a.out)
    work = out / 'a4_work'
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(F.TOOLS)
    import _init_path  # noqa: F401  (before any pcdet import)
    from pcdet.datasets import point_calibration as pcal
    from pcdet.utils import common_utils
    git = ['git', '-C', str(F.TOOLS.parent)]
    head = subprocess.run(git + ['rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(git + ['status', '--porcelain', '--untracked-files=no'], capture_output=True,
                           text=True).stdout.strip()
    old_m = json.loads((out / 'manifest.json').read_text())
    tok0, wf0 = old_m['picks']['nuscenes_token'], old_m['picks']['waymo_frame']
    ctx = dict(out=work, logger=common_utils.create_logger(), files=[], counts={}, calibration={}, calib_frames=None,
               class_names=['Car', 'Pedestrian', 'Cyclist'])
    F.CFG['a4_acc'] = A4_TEACHER
    rep = dict(commit=head, tracked_changes_at_run=dirty or None, seed=F.SEED, dump_run_commit=old_m.get('commit'))

    # --- configs
    c = F.load_cfg(A4_TEACHER)
    blk = c.DATA_CONFIGS[F.NUS_BLOCK]
    assert int(blk.MAX_SWEEPS) == DEPTH and int(c.DATA_CONFIGS['NUSCENES_N015'].MAX_SWEEPS) == DEPTH_SG, 'not 22 / 17'
    blk_old = F.load_cfg(F.CFG['n2w_acc']).DATA_CONFIGS[F.NUS_BLOCK]
    one, one_old = copy.deepcopy(blk), copy.deepcopy(blk_old)
    one.MAX_SWEEPS = one_old.MAX_SWEEPS = 1
    rep['boston_block_keys_differing_from_27471'] = F.config_diff(blk, blk_old)
    rep['single_view_keys_differing_from_27471'] = F.config_diff(one, one_old)

    # --- keyframe: 21 distinct real sweeps behind it
    ds = F.build(c, blk, True, ctx['logger'])
    toks = [i['token'] for i in ds.infos]
    rep['existing_token'] = dict(token=tok0, **sweep_summary(ds.infos[toks.index(tok0)], DEPTH - 1))
    if rep['existing_token']['distinct_in_first_n'] == DEPTH - 1:
        tok, rep['token_note'] = tok0, 'the existing token: %d distinct real sweeps behind it' % (DEPTH - 1)
    else:
        j = F.nus_pick({}, ds, need_sweeps=DEPTH - 1)
        tok = toks[j]
        rep['new_token'] = dict(token=tok, **sweep_summary(ds.infos[j], DEPTH - 1))
        rep['token_note'] = ('the existing token has %d distinct real sweeps in its first %d stored, so a new keyframe: the '
                             'first (every 50th infos entry, Boston) with >= 6 car boxes centred 10-40 m holding >= 20 points '
                             'and %d distinct real sweeps behind it' % (rep['existing_token']['distinct_in_first_n'],
                                                                         DEPTH - 1, DEPTH - 1))
    ctx['nus_token'] = tok
    del ds
    gc.collect()
    print('[a4] %s' % json.dumps({k: rep[k] for k in rep if k.endswith('token') or k == 'token_note'}, default=str),
          flush=True)

    # --- the nuScenes source, as 29354's loader gives it
    F.nus_accum_dump(ctx, 'N2W_A4', 'a4_acc', '29354')
    gc.collect()
    za = load_npz(work / 'N2W_A4_nuscenes_accum.npz')
    zs = load_npz(work / 'N2W_A4_nuscenes_single.npz')
    rep['distinct_time_lags'] = dict(accum_a4=int(len(np.unique(za['time_lag']))))
    single_stem = 'N2W_nuscenes_single_a4'
    if tok == tok0:
        zo, zso = load_npz(out / 'N2W_nuscenes_accum.npz'), load_npz(out / 'N2W_nuscenes_single.npz')
        rep['distinct_time_lags']['accum_27471'] = int(len(np.unique(zo['time_lag'])))
        try:
            F.match_values(za['points'], np.zeros(len(za['points'])), zo['points'])
            rep['accum_27471_inside_accum_a4'] = True
        except ValueError as e:
            rep['accum_27471_inside_accum_a4'] = 'NO: %s' % e
        rep['single_view_equal_to_N2W_nuscenes_single'] = same_arrays(
            zs, zso, ('points', 'gt_boxes', 'gt_names', 'line', 'time_lag', 'origin', 'frame_id'))
        if all(rep['single_view_equal_to_N2W_nuscenes_single'].values()):
            single_stem = 'N2W_nuscenes_single'
    assert rep['distinct_time_lags']['accum_a4'] == DEPTH, 'the 22-sweep cloud holds %d distinct time lags' \
        % rep['distinct_time_lags']['accum_a4']

    # --- the Waymo target view of 29511
    cs, co = F.load_cfg(A4_STUDENT), F.load_cfg(F.CFG['n2w_tar'])
    wcfg, wsplit = pcal.calibration_target_config(cs.DATA_CONFIG_TAR)
    wold, _ = pcal.calibration_target_config(co.DATA_CONFIG_TAR)
    rep['waymo_view_keys_differing_from_27704'] = F.config_diff(wcfg, wold)
    ds = F.build(cs, wcfg, False, ctx['logger'])
    ids = [i['frame_id'] for i in ds.infos]
    assert wf0 in ids, 'the W2N / N2W Waymo frame is not in 29511\'s TRAIN list'
    d = F.sample(ds, ids.index(wf0))
    F.check_frame(d, wf0)
    F.save(ctx, 'N2W_A4_waymo_reference', d, {},
           dict(dataset='Waymo', split=wsplit, config=A4_STUDENT + ' (DATA_CONFIG_TAR, evaluation mode)',
                job='the N->W target view of 29511 (the same Waymo frame as W2N / N2W)'), wf0, (np.nan, np.nan, np.nan))
    del ds
    gc.collect()
    zw, zwo = load_npz(work / 'N2W_A4_waymo_reference.npz'), load_npz(out / 'N2W_waymo_reference.npz')
    shift = (F.shift_of(wcfg) - F.shift_of(wold)).astype(np.float32)
    rep['waymo_shift_a4_minus_27704'] = [round(float(v), 4) for v in shift]
    w = dict(points=(len(zw['points']), len(zwo['points'])), boxes=(len(zw['gt_boxes']), len(zwo['gt_boxes'])))
    try:
        F.match_values(zwo['points'] + shift, np.zeros(len(zwo['points'])), zw['points'])
        F.match_values(zw['points'] - shift, np.zeros(len(zw['points'])), zwo['points'])
        w['same_points_after_shift_1mm'] = True
    except ValueError as e:
        w['same_points_after_shift_1mm'] = 'NO: %s' % e
    w['boxes_equal_after_shift'] = bool(zw['gt_boxes'].shape == zwo['gt_boxes'].shape and np.allclose(
        zw['gt_boxes'][:, :3] - zwo['gt_boxes'][:, :3], shift, atol=1e-4) and np.allclose(
        zw['gt_boxes'][:, 3:], zwo['gt_boxes'][:, 3:], atol=1e-5))
    rep['waymo_view_vs_N2W_waymo_reference'] = w

    # --- files into --out
    ren = {'N2W_A4_nuscenes_accum': 'N2W_nuscenes_accum_a4', 'N2W_A4_nuscenes_single': 'N2W_nuscenes_single_a4',
           'N2W_A4_waymo_reference': 'N2W_waymo_reference_a4'}
    files = []
    for f in ctx['files']:
        src = f['file'][:-4]
        if ren[src] == 'N2W_nuscenes_single_a4' and single_stem == 'N2W_nuscenes_single':
            (work / f['file']).unlink()
            continue
        os.replace(work / f['file'], out / (ren[src] + '.npz'))
        files.append(dict(f, file=ren[src] + '.npz'))
    rep['work_dir_left'] = clear_work_dir(work)
    rep['files'] = files
    rep['jobs'] = [dict(job=j, role=r, config=cf, frozen=fz, wandb='https://wandb.ai/nagisa/st3d/runs/%s' % wb)
                   for j, r, cf, fz, wb in JOBS]
    rows = [(single_stem, 'nuScenes keyframe'), ('N2W_nuscenes_accum_a4', 'accumulated, 29354 (Boston %d)' % DEPTH),
            ('N2W_waymo_reference_a4', 'target: Waymo, 29511\'s view')]
    png = F.render_bev(out, out / 'preview' / 'N2W_a4.png',
                       r'N$\to$W as in tab:main: accumulation (A4 teacher 29354, Boston %d sweeps)' % DEPTH, rows)
    rep['preview'] = 'preview/N2W_a4.png' if png else 'not drawn'
    (out / 'manifest_a4.json').write_text(json.dumps(rep, indent=1, default=str))
    write_readme(out, rep, single_stem)
    print(json.dumps({k: v for k, v in rep.items() if k not in ('files', 'jobs')}, indent=1, default=str), flush=True)
    return 0


def write_readme(out, r, single_stem):
    tk = r.get('new_token') or r['existing_token']
    L = ['# N->W as in tab:main (A4: 29354 -> 29511), for the example figure', '',
         'Written by `ST3D/tools/analysis/fig_example_clouds_dump_a4.py` at ST3D `%s`%s, with the conventions of '
         '`README.md` (loader output, augmentation off, np.random.seed(%d), LOADER frame with SHIFT_COOR). ANALYSIS only.'
         % (r['commit'], '' if not r.get('tracked_changes_at_run') else ' (tracked files modified at run time: %s)'
            % r['tracked_changes_at_run'], r['seed']), '',
         '**Axes:** nuScenes clouds are in the LIDAR_TOP frame plus SHIFT_COOR, **forward = +y**, x to the right. This '
         'keyframe\'s travel direction (minus its oldest sweep origin) is %s. Waymo: forward = +x. The preview turns '
         'nuScenes so forward is +x.' % (tk.get('travel_direction_xy'),), '',
         '## Keyframe', '', '- %s.' % r['token_note'],
         '- Existing token `%s`: %s.' % (r['existing_token']['token'], json.dumps(
             {k: v for k, v in r['existing_token'].items() if k != 'token'})),
         ]
    if r.get('new_token'):
        L += ['- New token `%s`: %s.' % (r['new_token']['token'], json.dumps(
            {k: v for k, v in r['new_token'].items() if k != 'token'}))]
    L += ['', '## Checks', '',
          '- Boston block keys differing from 27471\'s: %s. At MAX_SWEEPS 1: %s.'
          % (r['boston_block_keys_differing_from_27471'] or 'none', r['single_view_keys_differing_from_27471'] or 'none'),
          '- Distinct time lags (sweeps actually in the cloud, keyframe included): %s.' % r['distinct_time_lags'],
          ]
    if 'accum_27471_inside_accum_a4' in r:
        L += ['- 27471\'s 15-sweep cloud inside the 22-sweep cloud (1 mm): %s.' % r['accum_27471_inside_accum_a4'],
              '- Single view against `N2W_nuscenes_single.npz`, array by array: %s. %s'
              % (r['single_view_equal_to_N2W_nuscenes_single'],
                 '**Identical: use `N2W_nuscenes_single.npz`** (no `_a4` copy written).'
                 if single_stem == 'N2W_nuscenes_single' else 'It differs: `N2W_nuscenes_single_a4.npz` is written.')]
    L += ['- Waymo view keys differing from 27704\'s: %s. SHIFT_COOR difference %s. Against `N2W_waymo_reference.npz`: %s.'
          % (r['waymo_view_keys_differing_from_27704'], r['waymo_shift_a4_minus_27704'],
             r['waymo_view_vs_N2W_waymo_reference']), '',
          '## Files', '', '| file | config | reproduces | dataset / split | frame | points | boxes |',
          '|---|---|---|---|---|---|---|']
    L += ['| `%s` | `%s` | %s | %s / %s | `%s` | %d | %d |' % (f['file'], f['config'], f['job'], f['dataset'], f['split'],
                                                              f['frame_id'], f['points'], f['gt_boxes']) for f in r['files']]
    L += ['', '## Rows', '', '| job | role | config | frozen at | W&B run |', '|---|---|---|---|---|']
    L += ['| %s | %s | `%s` | `%s` | [%s](%s) |' % (j['job'], j['role'], j['config'], j['frozen'],
                                                   j['wandb'].rsplit('/', 1)[-1], j['wandb']) for j in r['jobs']]
    L += ['', 'Preview: `%s`.' % r['preview']]
    (out / 'README_a4.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    sys.exit(main())
