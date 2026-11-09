import numpy as np
import torch
from tt.data.events import EventStream, load_events
from tt.data.representations import voxel_grid, make_bin_times, build_representation


def event(t=(0., .005, .01), p=(-1., 1., -1.)):
    return EventStream(np.array([1, 2, 3], np.float32), np.array([2, 3, 4], np.float32),
                       np.array(t, np.float64), np.array(p, np.float32))


def test_reverse_twice_and_crop():
    e = event()
    e2 = e.reverse(0, .01).reverse(0, .01)
    for name in ('x', 'y', 't', 'p'): np.testing.assert_allclose(getattr(e, name), getattr(e2, name))
    c = e.crop(1, 1, 4, 4, hflip=True)
    np.testing.assert_allclose(c.x, [3, 2, 1])


def test_voxel_empty_single_and_time_grid():
    assert voxel_grid(EventStream.empty(), 0, 1, 5, 8, 8).sum() == 0
    e = EventStream(np.array([2.]), np.array([3.]), np.array([.5]), np.array([1.]))
    grid = voxel_grid(e, 0, 1, 5, 8, 8, normalize=False)
    assert grid[2, 3, 2] == 1 and grid.sum() == 1
    times = make_bin_times(0, 8/240, 128)
    assert len(times) == 128 and times[0] == 0 and times[-1] == 8/240
    np.testing.assert_allclose(np.diff(times), np.full(127, (8/240)/127))


def test_fixed_bins_does_not_mutate_events():
    e = event()
    original = e.p.copy()
    cfg = dict(event_representation='voxel_bins', bins=16, channels=5, voxel_normalize=False)
    stack, stats = build_representation(e, make_bin_times(0, .01, 16), 8, 8, cfg)
    assert stack.shape == (1, 16, 5, 8, 8)
    np.testing.assert_array_equal(e.p, original)
    assert stats['bins'] == 16 and stats['events'] == 3


def test_declared_single_polarity(tmp_path):
    path = tmp_path/'e.npz'
    np.savez(path, x=[1], y=[2], t=[1], p=[0])
    loaded = load_events(path, polarity='zero_one', time_unit='ms')
    assert loaded.p[0] == -1 and loaded.t[0] == .001


def test_bounded_h5_reads_correct_raw_time_range(tmp_path):
    import h5py
    path = tmp_path/'events.h5'
    with h5py.File(path, 'w') as f:
        for name, array in {'x':np.arange(10), 'y':np.arange(10), 't':np.arange(10)*1000, 'p':np.ones(10)}.items():
            f.create_dataset(name, data=array)
    events = load_events(path, polarity='zero_one', time_unit='us', time_start=.003, time_end=.005)
    np.testing.assert_allclose(events.t, [.003,.004,.005])
    np.testing.assert_allclose(events.x, [3,4,5])


def test_microsecond_start_boundary_survives_float_conversion(tmp_path):
    import h5py
    path = tmp_path/'e.h5'
    with h5py.File(path,'w') as f:
        for k,v in {'x':[1,2,3], 'y':[1,2,3], 'p':[1,1,1], 't':[400000,401000,402000]}.items(): f.create_dataset(k,data=v)
    ev = load_events(path, time_unit='us', time_start=.4, time_end=.402)
    assert len(ev) == 3
    assert len(ev.slice(.4,np.nextafter(.402,np.inf))) == 3
