"""Item 84's reader (tools/analysis/item84_read.py; experiments_md 20261003_05 §5 item 84). Run from the repo root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item84_read as m  # noqa: E402


def summary(vals):
    """{label: bev} -> parsed rows (3D = bev / 2)."""
    return m.parse([f'{k} {v} {v / 2} 0 w NA' for k, v in vals.items()])


def full():
    v = {}
    for pair, p in m.PAIRS.items():
        for (stat, job), want in p['pc'].items():
            v[f'{pair}_{stat}_{job}'] = want
        for s, job in p['seeds'].items():
            v.setdefault(f'{pair}_none_{job}', 30.0)
            v.setdefault(f'{pair}_ada_{job}', 33.0)
        for job in p['beside'].values():
            v.setdefault(f'{pair}_none_{job}', 30.0)
            v.setdefault(f'{pair}_ada_{job}', 29.0)
    return v


def test_the_paper_rule():
    assert m.word({666: 2.0, 667: 2.0}) == 'detectable (+)'
    assert m.word({666: -2.5, 667: -1.6}) == 'detectable (-)'          # mean -2.05, one sign
    assert m.word({666: 1.9, 667: 2.0}) == 'not detectable'
    assert m.word({666: 5.0, 667: -0.5}) == 'not detectable'           # signs differ
    assert m.word({666: 3.0}) == 'not read (one seed)'


def test_pairs_read_with_their_design_controls():
    r = m.read_pair('n2w', summary(full()))
    assert r['problems'] == [] and set(r['per']) == {666, 667, 668}
    assert r['per'][666]['d'] == pytest.approx(45.3004 - 2.2001) and r['word'] == 'detectable (+)'
    r = m.read_pair('p2n', summary(full()))
    assert r['per'][666]['d'] == pytest.approx(24.8355 - 27.3189) and r['per'][667]['d'] == pytest.approx(3.0)
    assert r['word'] == 'not detectable'                                # -2.48 / +3.0: signs differ
    assert 'seed 666, second run (26389)' in r['beside']                # printed, not counted
    r = m.read_pair('w2n', summary(full()))
    assert set(r['per']) == {666, 667} and r['beside']['1 x 6, the paper\'s control (26398)']['d'] == pytest.approx(27.9361 - 27.6665)


def test_procedure_check_and_missing_rows_block_a_pair():
    v = full(); v['pf_ada_26389'] = 68.60                               # 0.06 off
    r = m.read_pair('pf', summary(v))
    assert r['word'] == 'not read' and 'procedure check pf_ada_26389' in r['problems'][0]
    v = full(); v['pf_ada_26389'] = 68.58                               # inside 0.05
    assert m.read_pair('pf', summary(v))['problems'] == []
    v = full(); del v['n2w_ada_32207']
    assert m.read_pair('n2w', summary(v))['problems'] == ['seed 668 (32207) not scored']


def test_main(tmp_path):
    f = tmp_path / 's.txt'
    f.write_text('\n'.join(f'{k} {v} {v / 2} 0 w NA' for k, v in full().items()))
    assert m.main(['x', str(f), str(tmp_path / 'r.json')]) == 0
    assert m.main(['x']) == 2
