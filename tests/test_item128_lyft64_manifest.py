"""Item 128 (experiments_md 20261003_05 §5 item 128): Lyft-64 joins item 82's lattice cells and item 92's targets, and the
manifest builder reads each log's LAST evaluation block. CPU, no data needed."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item82_bootstrap as b  # noqa: E402
import item92_supervision as s  # noqa: E402
import item128_lyft64_manifest as m  # noqa: E402

BLOCK = """Performance of EPOCH %d
Car AP_R40@0.70, 0.70, 0.70:
bbox AP:96.4455, 96.4455, 96.4455
bev  AP:%s, %s, %s
3d   AP:14.9217, 14.9217, 14.9217
Car AP_R40@0.70, 0.50, 0.50:
bbox AP:96.4455, 96.4455, 96.4455
bev  AP:48.2855, 48.2855, 48.2855
Result is save to /storage/wandb/run-x-abc/files/eval/eval_with_train/epoch_%d/val
"""


def test_last_block_takes_the_last_evaluation_at_iou_07():
    text = (BLOCK % (29, '30.1', '30.1', '30.1', 29)) + '\r' + (BLOCK % (30, '32.6834', '32.6834', '32.6834', 30))
    rd, bev, ep = m.last_block(text)
    assert (bev, ep) == (32.6834, 30)
    assert rd == '/home/koyama/data/wandb/run-x-abc/files/eval/eval_with_train/epoch_30/val'
    with pytest.raises(AssertionError):
        m.last_block('no block here')


def test_item77_entries_filter(tmp_path):
    E = [dict(target='Lyft-64', row=r, seed=sd) for r in ('O_L64', 'C1 (D, density)', 'R5', 'R7') for sd in (666, 667)]
    E += [dict(target='Lyft-40', row='O_L40', seed=666)]
    p = tmp_path / 'm.json'
    p.write_text(json.dumps(dict(entries=E)))
    got = m.item77_entries(str(p))
    assert sorted((e['row'], e['seed']) for e in got) == [('C1 (D, density)', 666), ('C1 (D, density)', 667),
                                                          ('O_L64', 666), ('O_L64', 667)]


def test_manifest_keys_map_to_item82_rows():
    assert b.row_key(dict(key='P', group='lattice', row='x')) == 'P'
    assert b.row_key(dict(key='L', group='adabn', row='x')) == 'A:L'


def test_lyft64_lattice_cells_are_declared():
    cells = {lab: tg for _, lab, tg, _, _ in b.CELLS}
    for lab in ('lattice L - P', 'lattice thinning C1 - P', 'C1 - L', 'AdaBN lattice L - P'):
        assert 'Lyft-64' in cells[lab], lab
    E = {('Lyft-64', k, sd): {} for k in ('O', 'C1', 'P', 'L', 'A:P', 'A:L') for sd in (666, 667)}
    need = set(b.needed(E))
    assert {('Lyft-64', k, sd) for k in ('P', 'L', 'A:P', 'A:L') for sd in (666, 667)} <= need
    # no A:O / A:C1 entries, so the AdaBN density and C1 - P cells name no row
    assert not any(k[1] in ('A:O', 'A:C1') for k in need)


def test_item92_lyft64_target():
    t = s.TARGETS['Lyft-64']
    assert t['frames'] == 1000
    assert {r: j for r, (j, _) in t['rows'].items()} == {'O': 31976, 'P': 39935, 'L': 39937, 'C1': 31977}
    for _, cfg in t['rows'].values():
        assert (ROOT / 'tools' / cfg).exists(), cfg
