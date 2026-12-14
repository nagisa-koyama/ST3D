"""Item 128 (experiments_md 20261003_05 §5 item 128; the paper session's request 3, 2026-12-14; design fixed 17:18 JST before
the job): the item 82 manifest of Lyft-64's lattice rows, for item82_bootstrap.py `rows` / `cells`. ANALYSIS; CPU; no AP here.

    python analysis/item128_lyft64_manifest.py OUT.json

- O (31976 / 32126) and C1 = h^den (31977 / 32350): item 77's manifest entries for Lyft-64, copied unchanged.
- P = h^lat (P_L64 39935 / 39939) and L = h^eq (L_L64 39937 / 39941), item 121: as trained by their in-run evaluation at
  epoch 30 (key P / L), and under AdaBN by their `ada` scorings (39936 / 39938 / 39940 / 39942; group adabn, so the keys
  read A:P / A:L). The result directory and the recorded Car BEV (AP_R40 @0.70) are parsed from each log's LAST evaluation
  block, never typed; the in-run block must be epoch 30.
Tests: tests/test_item128_lyft64_manifest.py.
"""
import glob
import json
import re
import sys
from pathlib import Path

ITEM77 = '/home/koyama/data/item77/manifest.json'
LOGS = '/home/koyama/code/ST3D/tools/logs'
SCORINGS = '/home/koyama/data/item121'
D = 'cfgs/da-ieee-access-analysis/factorswap-lyft64/'
CFG = {'P': D + 'centerpoint-factorswap-lyft64-p-ringpattern.yaml', 'L': D + 'centerpoint-factorswap-lyft64-l-latcount.yaml'}
# key: {seed: (training job, its W&B run, scoring job, scoring tag stem)}, item 121's records (T05 §5 item 121)
ROWS = {'P': {666: (39935, '4riro9um', 39936, 'i121_p_s666_39935'), 667: (39939, '83rbwum2', 39940, 'i121_p_s667_39939')},
        'L': {666: (39937, 'sneuexoc', 39938, 'i121_l_s666_39937'), 667: (39941, 'lxmo6jal', 39942, 'i121_l_s667_39941')}}
WHAT = {'P': 'P_L64 (h^lat, nuScenes lattice on Lyft-64, item 121)', 'L': 'L_L64 (h^eq, count-matched control, item 121)'}

CAR = re.compile(r'Car AP_R40@0\.70, 0\.70, 0\.70:\s*\n\s*bbox AP:[^\n]*\n\s*bev\s+AP:\s*([\d.]+)')
RESULT = re.compile(r'Result is save to (\S+)')
EPOCH = re.compile(r'Performance of EPOCH (\d+)')


def host(p):
    return str(p).replace('/storage/', '/home/koyama/data/')


def last_block(text):
    """(result dir, Car BEV AP_R40 @0.70, epoch or None) of the last evaluation block of a log."""
    text = text.replace('\r', '\n')
    car, res, ep = CAR.findall(text), RESULT.findall(text), EPOCH.findall(text)
    assert car and res, 'no evaluation block'
    return host(res[-1]), float(car[-1]), (int(ep[-1]) if ep else None)


def read_logs(paths):
    return '\n'.join(Path(p).read_text(errors='replace') for p in paths)


def entry(key, seed, adabn):
    job, wb, sjob, stem = ROWS[key][seed]
    if adabn:
        logs = ['%s/%s_ada.log' % (SCORINGS, stem)]
        rd, bev, _ = last_block(read_logs(logs))
    else:
        logs = sorted(glob.glob('%s/output_%d_*.txt' % (LOGS, job)) + glob.glob('%s/error_%d_*.txt' % (LOGS, job)))
        rd, bev, ep = last_block(read_logs(logs))
        assert ep == 30, 'in-run block of %d is epoch %s' % (job, ep)
        assert wb in rd, (wb, rd)
    pkl = str(Path(rd) / 'result.pkl')
    assert Path(pkl).exists(), pkl
    return dict(target='Lyft-64', key=key, seed=seed, row=WHAT[key] + (' under AdaBN' if adabn else ''),
                group='adabn' if adabn else 'lattice', eval_cfg=CFG[key], result_pkl=pkl, recorded_car_bev=bev,
                regime='as_scored', train_job=str(job), train_wandb=wb,
                eval_job=str(sjob if adabn else job), log_files=logs,
                notes='item 128: %s; recorded value parsed from the last evaluation block of the log' % (
                    'AdaBN scoring (1,000 strided Lyft-64 TRAIN frames)' if adabn else 'in-run evaluation, epoch 30'))


def item77_entries(path=ITEM77):
    E = [e for e in json.load(open(path))['entries']
         if e['target'] == 'Lyft-64' and (e['row'] == 'O_L64' or e['row'].startswith('C1'))]
    assert sorted((e['row'][:2], int(e['seed'])) for e in E) == [('C1', 666), ('C1', 667), ('O_', 666), ('O_', 667)], E
    return E


def build():
    E = item77_entries()
    E += [entry(k, s, a) for k in ('P', 'L') for s in (666, 667) for a in (False, True)]
    return dict(meta=dict(what='Item 128 (T05 §5 item 128): Lyft-64 lattice rows for item 82\'s bootstrap',
                          built_by='tools/analysis/item128_lyft64_manifest.py'), entries=E)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    m = build()
    Path(sys.argv[1]).write_text(json.dumps(m, indent=1))
    for e in m['entries']:
        print('%-8s %-3s %s s%s %-6s %.4f %s' % (e['target'], e.get('key', e['row'][:5]), e.get('group'), e['seed'],
                                               e.get('train_job'), e['recorded_car_bev'], e['result_pkl']))
