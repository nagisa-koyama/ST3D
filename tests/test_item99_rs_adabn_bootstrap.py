"""item99_rs_adabn_bootstrap: the rows it asks item 82's machinery for, and the reproduction check against item 82's
stored rows (a recaptured row whose draws differ must read False)."""
import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
for _p in (str(TOOLS), str(TOOLS / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import item82_bootstrap as b  # noqa: E402
import item99_rs_adabn_bootstrap as m  # noqa: E402


def test_manifest_keys_and_needed_rows(tmp_path):
    f = tmp_path / 'm.json'
    f.write_text(json.dumps(m.manifest()))
    entries, dup = b.load_entries([str(f)])
    assert not dup
    want = {('Waymo', 'A:RS', 666), ('Waymo', 'A:RS', 667), ('Waymo', 'A:C1', 666), ('Waymo', 'A:C1', 667),
            ('Waymo', 'A:O', 666), ('Waymo', 'A:O', 667), ('Waymo', 'A:Ochk', 666)}
    assert set(entries) == want
    saved = b.CELLS
    try:
        b.CELLS = m.CELLS
        assert set(b.needed(entries)) == want
    finally:
        b.CELLS = saved
    for e in entries.values():   # every row is scored with the config its output dir names
        assert b.cfg_for(e) == 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo2waymo.yaml'
        assert '/eval/epoch_7/' in e['result_pkl']


def _row(d, k, full, ap_f, ap_s):
    (Path(d) / 'rows').mkdir(parents=True, exist_ok=True)
    meta = dict(target=k[0], key=k[1], seed=k[2], status='ok', full=full, recorded=full)
    np.savez(b.row_file(d, k), ap_f=np.asarray(ap_f, float), ap_s=np.asarray(ap_s, float), meta=json.dumps(meta))


def test_same_draws_reads_false_on_any_difference(tmp_path):
    new, old = tmp_path / 'new', tmp_path / 'old'
    k_eq, k_f, k_d, k_s, k_none = [('Waymo', 'A:X%d' % i, 666) for i in range(5)]
    for d in (new, old):
        _row(d, k_eq, 1.0, [1, 2, 3], [4, 5])
    _row(new, k_f, 1.0, [1, 2, 3], [4, 5])
    _row(old, k_f, 1.5, [1, 2, 3], [4, 5])          # full value differs
    _row(new, k_d, 1.0, [1, 2, 3], [4, 5])
    _row(old, k_d, 1.0, [1, 2, 3.0001], [4, 5])     # one frame draw differs
    _row(new, k_s, 1.0, [1, 2, 3], [4, 5])
    _row(old, k_s, 1.0, [1, 2, 3], [4, 6])          # one sequence draw differs
    _row(new, k_none, 1.0, [1], [1])                # missing in item 82
    r = m.same_draws(new, old, [k_eq, k_f, k_d, k_s, k_none])
    assert r == {'Waymo|A:X0|666': True, 'Waymo|A:X1|666': False, 'Waymo|A:X2|666': False,
                 'Waymo|A:X3|666': False, 'Waymo|A:X4|666': None}
