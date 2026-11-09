from pathlib import Path
import importlib.util
import json
import subprocess
import sys
import numpy as np
from PIL import Image
import cv2
import h5py
import pytest
import torch
from tt.data.dataset import VfiDataset, StatefulOrder
from tt.data.indexing import index_sequences
from tt.data.flow import load_flow_gt
from tt.models.timetracker import TimeTracker
from tt.data.events import EventStream
from tt.losses import interval_consistency
from tt.metrics import tap_metrics
from tt.geometry import pixel_grid

ROOT = Path(__file__).resolve().parents[1]


def make_sequence(root, n=5):
    seq = root/'sample'
    (seq/'images').mkdir(parents=True)
    (seq/'events').mkdir()
    times = np.arange(n)*.005
    for i in range(n): Image.fromarray(np.full((64, 64, 3), i*20, np.uint8)).save(seq/'images'/f'{i:06}.png')
    np.savetxt(seq/'timestamps.txt', times)
    for i in range(n-1):
        np.savez(seq/'events'/f'{i:06}.npz', x=[10], y=[12], t=[.002], p=[0])
    return seq


def test_index_relative_time_and_target_gap(tmp_path):
    make_sequence(tmp_path)
    manifest = tmp_path/'index.jsonl'
    count = index_sequences(tmp_path, manifest, [3], event_time_unit='s', event_timestamp_mode='relative_per_interval')
    assert count == 1
    ds = VfiDataset(manifest, {'target_pair_gap_frames': 2, 'crop_hw': [64, 64]})
    sample = ds.load(0, np.random.default_rng(0), training=True)
    np.testing.assert_allclose(sample['events'].t, [.002, .007, .012, .017])
    assert sample['target_frame_indices'] == [1, 3]


def test_one_intermediate_falls_back_without_endpoint_only_pair(tmp_path):
    make_sequence(tmp_path, 3)
    manifest = tmp_path/'index.jsonl'
    index_sequences(tmp_path, manifest, [1], event_time_unit='s', event_timestamp_mode='relative_per_interval')
    sample = VfiDataset(manifest, {'target_pair_gap_frames': 2}).load(0, np.random.default_rng(1), training=True)
    assert 1 in sample['target_frame_indices']
    assert len(sample['times']) == 2


def test_order_resume_restores_shuffle_and_augmentation_rng():
    a = StatefulOrder(7, 12)
    for _ in range(4): a.next(); a.rng.random()
    state = a.state_dict()
    b = StatefulOrder(7, 99)
    b.load_state_dict(state)
    for _ in range(12):
        assert a.next() == b.next()
        assert a.rng.random() == b.rng.random()


def test_dsec_uint16_decoding(tmp_path):
    rgb = np.zeros((8, 9, 3), np.uint16)
    rgb[..., 0] = 32768+128*3
    rgb[..., 1] = 32768-128*2
    rgb[..., 2] = 1
    path = tmp_path/'flow.png'
    cv2.imwrite(str(path), rgb[..., ::-1])
    result = load_flow_gt(path)
    torch.testing.assert_close(result['flow'][:, 0], torch.full((1, 8, 9), 3.))
    torch.testing.assert_close(result['flow'][:, 1], torch.full((1, 8, 9), -2.))
    assert result['valid'].min() == 1


@pytest.mark.parametrize('mode', ['none', 'endpoint_time', 'endpoint_arclength', 'query_mix_proxy'])
def test_all_ablation_modes_and_odd_input_shape(smoke_cfg, mode):
    smoke_cfg['motion']['refinement_mode'] = mode
    net = TimeTracker(smoke_cfg).train()
    image = torch.rand(1, 3, 63, 65)
    out, _ = net(image, image, EventStream.empty(), 0., .02, [.005, .015])
    assert all(x['pred'].shape == image.shape and torch.isfinite(x['pred']).all() for x in out)
    sum(x['pred'].square().mean() for x in out).backward()
    assert any(p.grad is not None for p in net.synthesis.parameters())


def test_consistency_samples_teacher_at_moved_source_location():
    grid = pixel_grid(1, 16, 16)
    fa = torch.zeros_like(grid); fa[:, 0] = 1.25
    teacher = torch.zeros_like(grid); teacher[:, 0] = .1*grid[:, 0]
    fb = fa.clone(); fb[:, 0] += .1*(grid[:, 0]+1.25)
    loss, valid = interval_consistency({'flow0': fa}, {'flow0': fb}, teacher, sources=[0])
    assert loss < 1e-6 and valid > .5


def test_tap_metric_perfect_prediction():
    tracks = torch.rand(1, 5, 4, 2)*30
    visible = torch.ones(1, 5, 4, dtype=torch.bool)
    valid = visible.clone(); valid[:, 0] = False
    result = tap_metrics(tracks, tracks, visible, visible, valid, (64, 64))
    assert result == {'aj': 100., 'delta_avg': 100., 'oa': 100.}


def test_multiflow_export_uses_fixed_reference_not_accumulation(tmp_path):
    seq = tmp_path/'raw'/'seq000'
    (seq/'events').mkdir(parents=True)
    (seq/'flow').mkdir()
    (seq/'images').mkdir()
    Image.fromarray(np.full((64, 64, 3), 120, np.uint8)).save(seq/'images'/'0400000.png')
    with h5py.File(seq/'events/events.h5', 'w') as f:
        for k,v in {'x':[20,21], 'y':[20,21], 't':[405000,895000], 'p':[0,1]}.items(): f.create_dataset(k, data=v)
    for t,u in [(410000,1.),(420000,2.),(900000,4.)]:
        flow = np.zeros((64,64,2), np.float32); flow[...,0]=u
        with h5py.File(seq/'flow'/f'{t:07}.h5','w') as f: f.create_dataset('flow',data=flow)
    dest = tmp_path/'converted'
    subprocess.run([sys.executable, str(ROOT/'scripts/export_multiflow_tracks.py'), '--root', str(tmp_path/'raw'),
                    '--output', str(dest), '--queries','4','--crop','64','64'], check=True, capture_output=True)
    with np.load(dest/'seq000.npz') as f:
        q = f['queries'][:,1:]
        np.testing.assert_allclose(f['tracks'][-1,:,0]-q[:,0],4.,atol=1e-5)
        assert 'visibility' not in f.files
