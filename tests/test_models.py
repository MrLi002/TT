import numpy as np
import torch
import pytest
from tt.models.correlation import LocalTorchCorr
from tt.vendor.dot.raft_utils.corr import CorrBlock
from tt.models.global_opt import FlowRefiner
from tt.models.tracker import Tracker
from tt.models.timetracker import TimeTracker
from tt.models.teacher import FlowTeacher
from tt.data.events import EventStream
from tt.geometry import pixel_grid
from tt.losses import track_loss, interval_consistency


def test_corr_forward_and_gradients_match():
    a = torch.randn(1, 8, 16, 16, requires_grad=True)
    b = torch.randn_like(a, requires_grad=True)
    coords = pixel_grid(1, 16, 16)+.15
    full = CorrBlock(a, b)(coords)
    local = LocalTorchCorr(a, b, chunk=47)(coords)
    torch.testing.assert_close(local, full, atol=3e-6, rtol=3e-5)
    g1 = torch.autograd.grad(full.square().mean(), (a, b), retain_graph=True)
    g2 = torch.autograd.grad(local.square().mean(), (a, b))
    for x, y in zip(g1, g2): torch.testing.assert_close(x, y, atol=2e-6, rtol=3e-5)


def test_invalid_proxy_cannot_update_flow():
    net = FlowRefiner({'allow_random_init': True, 'num_iter': 1, 'corr_impl': 'local_torch'})
    image = torch.rand(1, 3, 64, 64)
    flow = torch.randn(1, 2, 64, 64)*.1
    updated, alpha, _ = net(image, image, flow, torch.full((1, 1, 64, 64), .5), torch.zeros(1, 1, 64, 64))
    torch.testing.assert_close(updated, flow)
    assert torch.isfinite(alpha).all()


def test_dot_adapter_matches_unmodified_vendor():
    net = FlowRefiner({'allow_random_init': True, 'num_iter': 1, 'corr_impl': 'all_pairs'})
    net.eval()
    image0, image1 = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)
    coarse = torch.zeros(1, 2, 64, 64)
    prior = torch.full((1, 1, 64, 64), .5)
    with torch.no_grad():
        flow, alpha, _ = net(image0, image1, coarse, prior)
        original, oa = net.net(image0, image1, coarse_flow=torch.zeros(1, 16, 16, 2), coarse_alpha=torch.full((1, 16, 16), .5))
    torch.testing.assert_close(flow, original.permute(0, 3, 1, 2))
    torch.testing.assert_close(alpha[:, 0], oa)


def test_native_tracking_loss_and_anchor(smoke_cfg):
    cfg = {**smoke_cfg['tracker'], 'freeze': False, 'window_len': 4}
    net = Tracker(cfg)
    queries = torch.tensor([[[0., 16., 16.], [0., 40., 40.]]])
    video = torch.randn(1, 7, 5, 64, 64)
    output = net(video, queries, torch.rand(1, 3, 64, 64), training=True)
    torch.testing.assert_close(output['coords_predicted'][:, 0], queries[..., 1:])
    gt = queries[:, None, :, 1:].expand(-1, 7, -1, -1).clone()
    gt[..., 0] += torch.arange(7)[None, :, None]
    loss, _ = track_loss(output, gt, torch.ones(1, 7, 2))
    loss.backward()
    assert net.model.head.weight.grad is not None and net.model.head.weight.grad.abs().sum() > 0


def test_etap_adapter_short_sequence():
    cfg = dict(backend='etap', checkpoint=None, allow_random_init=True, channels=10, window_len=8, iterations=1, freeze=True)
    net = Tracker(cfg)
    q = torch.tensor([[[0., 16., 16.], [0., 40., 40.]]])
    out = net(torch.randn(1, 3, 10, 64, 64), q, torch.rand(1, 3, 64, 64))
    assert out['coords_predicted'].shape == (1, 3, 2, 2)
    torch.testing.assert_close(out['coords_predicted'][:, 0], q[..., 1:])


def test_pipeline_backward_and_no_tracker_grad(smoke_cfg):
    net = TimeTracker(smoke_cfg)
    rng = np.random.default_rng(0)
    e = EventStream(rng.integers(0, 64, 1000).astype(np.float32), rng.integers(0, 64, 1000).astype(np.float32),
                    np.sort(rng.uniform(0, .02, 1000)), rng.choice([-1, 1], 1000).astype(np.float32))
    a, b = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)
    out, state = net(a, b, e, 0, .02, [.005, .015])
    loss = sum(x['pred'].square().mean() for x in out)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.refiner.parameters())
    assert all(p.grad is None for p in net.tracker.parameters())
    torch.testing.assert_close(net.query(state, 0)['pred'], a)
    torch.testing.assert_close(net.query(state, .02)['pred'], b)


def test_no_event_and_no_queries(smoke_cfg):
    net = TimeTracker(smoke_cfg).eval()
    a = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        out, state = net(a, a, EventStream.empty(), 0, .01, [.005])
    assert state.stats['forward']['queries'] == 0
    assert torch.isfinite(out[0]['pred']).all()
    assert (out[0]['support_type0'] == 2).all()


def test_consistency_correct_reference_coordinates():
    # Analytic uniform velocity. The loss must be zero and have nonempty geometry support.
    fa = torch.zeros(1, 2, 16, 16)
    fb = fa.clone()
    fa[:, 0], fb[:, 0] = 1, 3
    teacher = fa.clone(); teacher[:, 0] = 2
    a = {'flow0': fa, 'flow1': fa}
    b = {'flow0': fb, 'flow1': fb}
    loss, valid = interval_consistency(a, b, teacher)
    assert loss < 1e-6 and valid > .5


def test_teacher_cpu_shape_and_frozen():
    teacher = FlowTeacher({'allow_random_init': True, 'iterations': 1})
    with torch.no_grad(): flow = teacher(torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64))
    assert flow.shape == (1, 2, 64, 64) and torch.isfinite(flow).all()
    assert all(not p.requires_grad for p in teacher.parameters())
