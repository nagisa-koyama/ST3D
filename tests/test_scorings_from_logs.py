"""scorings_from_logs (experiments_md 20261003_05 §5 item 153): the moderate column of Car 0.70 and Pedestrian 0.50."""
import importlib.util
import os

_p = os.path.join(os.path.dirname(__file__), '..', 'tools', 'analysis', 'scorings_from_logs.py')
_spec = importlib.util.spec_from_file_location('_scorings_from_logs', _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

LOG = """x Performance of EPOCH 20 *****
Car AP_R40@0.70, 0.70, 0.70:
bbox AP:90.0, 80.0, 70.0
bev  AP:89.0, 79.0, 69.0
3d   AP:88.0, 78.0, 68.0
Car AP_R40@0.70, 0.50, 0.50:
bbox AP:1, 2, 3
bev  AP:1, 2, 3
3d   AP:1, 2, 3
Pedestrian AP_R40@0.50, 0.50, 0.50:
bbox AP:60.0, 50.0, 40.0
bev  AP:59.0, 49.0, 39.0
3d   AP:58.0, 48.0, 38.0
Pedestrian AP_R40@0.50, 0.25, 0.25:
bbox AP:9, 9, 9
bev  AP:9, 9, 9
3d   AP:9, 9, 9
y Performance of EPOCH 21 *****
Car AP_R40@0.70, 0.70, 0.70:
bbox AP:5.0, 5.0, 5.0
bev  AP:4.0, 4.0, 4.0
3d   AP:3.0, 3.0, 3.0
"""


def test_reads_the_moderate_column_of_each_block():
    b = list(mod.blocks(LOG))
    assert [ep for ep, _ in b] == ['20', '21']
    p = mod.parse_block(b[0][1])
    assert (p['car_bev'], p['car_3d'], p['ped_bev'], p['ped_3d']) == ('79.0', '78.0', '49.0', '48.0')
    q = mod.parse_block(b[1][1])
    assert (q['car_bev'], q['ped_bev']) == ('4.0', '')
