"""tools/analysis/item133_thin_check.py, the pass / fail rule of item 133 M's procedure check 1 (experiments_md 20261003_05 §5
item 133): S'' thins under half on every frame of both loaders, and S'' TRAIN's in-grid count is within 10 % of h^eq's gate."""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('item133_thin_check',
                                              os.path.join(HERE, '..', 'tools', 'analysis', 'item133_thin_check.py'))
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

REF = {'stats': [1000, 2000, 3000], 'val': [1500, 1500, 1500]}


def test_passes_when_thinned_on_every_frame_and_near_the_gate():
    got = {'stats': [100, 300, 200], 'val': [150, 140, 160]}
    rows, failures = tc.checks(REF, got, 15000.0, 15400.0)
    assert failures == []
    assert abs(rows['stats']['ratio'] - 0.1) < 1e-9 and rows['val']['fewer_on_every_frame']


def test_one_frame_not_thinned_fails_even_at_a_low_mean():
    got = {'stats': [100, 300, 200], 'val': [150, 1500, 160]}
    _, failures = tc.checks(REF, got, 15000.0, 15400.0)
    assert len(failures) == 1 and failures[0].startswith('val')


def test_half_or_more_kept_fails():
    got = {'stats': [600, 1100, 1500], 'val': [150, 140, 160]}
    _, failures = tc.checks(REF, got, 15000.0, 15400.0)
    assert len(failures) == 1 and failures[0].startswith('stats')


def test_gate_band_is_ten_percent_both_ways():
    got = {'stats': [100, 300, 200], 'val': [150, 140, 160]}
    assert tc.checks(REF, got, 16900.0, 15400.0)[1] == []            # +9.7 %
    assert len(tc.checks(REF, got, 17000.0, 15400.0)[1]) == 1         # +10.4 %
    assert len(tc.checks(REF, got, 13800.0, 15400.0)[1]) == 1         # -10.4 %
