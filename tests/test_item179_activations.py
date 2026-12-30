"""Item 179 (experiments_md T05 §5): box pooling, cell positions, statistics switching and the reader's measures."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item179_activations as A  # noqa: E402
import item179_read as R  # noqa: E402

VOXEL = torch.tensor([0.1, 0.1, 0.15])
PC = torch.tensor([-75.2, -75.2, -2.0, 75.2, 75.2, 4.0])


def test_in_boxes_turns_with_the_heading():
    box = torch.tensor([[10.0, 5.0, 0.0, 4.0, 2.0, 1.5, np.pi / 2]])
    p = torch.tensor([[10.0, 6.9, 0.0], [11.9, 5.0, 0.0], [10.0, 5.0, 0.7], [10.0, 5.0, 0.9]])
    assert A.in_boxes(p, box, 0.0, 0.0).tolist() == [[True, False, True, False]]
    assert A.in_boxes(p, box, 0.0, None).tolist() == [[True, False, True, True]]     # a BEV map has no height
    assert A.in_boxes(p, box, 0.0, 0.2).tolist() == [[True, False, True, True]]


def test_pool_is_the_mean_over_the_box_and_zero_when_empty():
    feat = torch.tensor([[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    a, n = A.pool(feat, mask)
    assert a.tolist() == [[2.0, 3.0], [0.0, 0.0]] and n.tolist() == [2, 0]


def test_stage_centres_equal_the_receptive_centres_of_the_strides():
    """A cell's centre is the centre of the input voxels its convolution kernels are centred on (z of conv4 and conv_out)."""
    def z_centre(i, convs):                      # convs from the last to the first: (stride, padding), kernel 3
        for s, p in convs:
            i = i * s - p + 1
        return i
    chain = {'conv2': [(2, 1)], 'conv3': [(2, 1), (2, 1)], 'conv4': [(2, 0), (2, 1), (2, 1)],
             'conv_out': [(2, 0), (2, 0), (2, 1), (2, 1)]}
    for name, convs in chain.items():
        for i in (0, 1):
            want = (z_centre(i, convs) + 0.5) * 0.15 - 2.0
            got = A.cell_centres(torch.tensor([[i, 7, 3]]), name, VOXEL, PC)[0]
            assert abs(float(got[2]) - want) < 1e-5, name
            sxy = A.STAGE[name][2]
            assert abs(float(got[0]) - ((3 * sxy + 0.5) * 0.1 - 75.2)) < 1e-4
            assert abs(float(got[1]) - ((7 * sxy + 0.5) * 0.1 - 75.2)) < 1e-4


def test_bev_centres_are_row_major_y_x():
    pos = A.bev_centres(4, 4, 8, VOXEL, PC)
    assert torch.allclose(pos[1, :2], torch.tensor([(8 + 0.5) * 0.1 - 75.2, 0.05 - 75.2]))
    assert torch.allclose(pos[4, :2], torch.tensor([0.05 - 75.2, (8 + 0.5) * 0.1 - 75.2]))


def test_seeded_view_gives_one_draw_per_frame():
    class Draw:
        collate_batch = None

        def __len__(self):
            return 10

        def __getitem__(self, i):
            return {'x': np.random.rand()}
    a, b = A.SeededView(Draw(), [3, 7]), A.SeededView(Draw(), [7, 3])
    assert a[0]['x'] == b[1]['x'] != a[1]['x']
    assert a[0]['item179_index'] == 3


def test_statistics_are_switched_and_restored():
    m = torch.nn.Sequential(torch.nn.BatchNorm1d(3))
    saved = A.get_stats(m)
    with torch.no_grad():
        m[0].running_mean.fill_(5.0)
    new = A.get_stats(m)
    A.set_stats(m, saved)
    assert m[0].running_mean.tolist() == [0, 0, 0]
    A.set_stats(m, new)
    assert m[0].running_mean.tolist() == [5, 5, 5] and saved['0'][0].tolist() == [0, 0, 0]


def test_shift_of_a_known_offset_and_dead_channels():
    rng = np.random.default_rng(0)
    b = rng.normal(0, 2.0, (4000, 3))
    b[:, 2] = 0.0                                   # a channel that is silent on every car
    a = b + np.array([1.0, 0.0, 0.0])
    sd = b.std(0)
    d = R.channel_shift(a, b, sd)
    assert abs(d[0] - 0.5) < 0.02 and abs(d[1]) < 1e-9 and np.isnan(d[2])
    assert abs(R.level(d) - 0.5 / np.sqrt(2)) < 0.02
    assert R.concentration(d, 0.5) > 0.999
    other = rng.normal(0, 2.0, (4000, 3))
    assert abs(R.pair_distance(other, b, sd) - 1.0) < 0.05      # another car = 1


def test_cars_are_matched_by_frame_and_place_and_need_points_in_every_view():
    car = lambda f, n, x: [f, n, x, 1.0, 0, 4, 2, 1.5, 0]
    cars = {'S': np.array([car(0, 9, 5.0), car(0, 2, 8.0), car(3, 9, 5.0)], np.float32),
            'R': np.array([car(3, 6, 5.0), car(0, 7, 5.0), car(0, 9, 8.0)], np.float32),
            'T': np.array([car(0, 50, 8.0), car(0, 60, 5.0), car(3, 40, 5.0)], np.float32)}
    rows, common = R.match(cars, 5)
    assert len(common) == 2                                       # the car at x = 8 has 2 points in S
    for v in 'SRT':
        assert cars[v][rows[v]][:, 0].tolist() == [0, 3] and np.allclose(cars[v][rows[v]][:, 2], 5.0)


def test_frame_ids_of_a_tensor_numpy_cannot_read():
    """Smoke 45163 died on np.asarray of the indices once they were on the GPU; a tensor with grad fails there the same way."""
    t = torch.tensor([3.0, 17.0], requires_grad=True)
    with pytest.raises(Exception):
        np.asarray(t)
    assert A.frame_ids({'item179_index': t}).tolist() == [3, 17]
    assert A.frame_ids({'item179_index': np.array([5, 9])}).tolist() == [5, 9]


def test_cloud_share_is_one_when_the_cloud_moves_with_the_cars_and_zero_when_it_stays():
    from analysis.item179_cloud_share import cloud_share
    rng = np.random.RandomState(0)
    b, shift, m, sd = rng.rand(50, 4), np.array([1., -2., .5, 0.]), rng.rand(4), np.array([1., 2., .5, 1.])
    assert np.isclose(cloud_share(b + shift, b, m + shift, m, sd)[0], 1)
    assert np.isclose(cloud_share(b + shift, b, m, m, sd)[0], 0)
    assert np.isclose(cloud_share(b + shift, b, m + shift / 4, m, sd)[0], 0.25)
    dead = cloud_share(np.c_[b + shift, b[:, :1] + 9], np.c_[b, b[:, :1]], np.r_[m + shift, 0], np.r_[m, 0], np.r_[sd, 0])
    assert np.isclose(dead[0], 1)                               # a channel that does not vary is left out
