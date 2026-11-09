import torch
import pytest
from tt.geometry import backward_warp, forward_splat, reverse_flow, resize_flow
from tt.models.fusion import fb_confidence, fuse_sources


def test_warp_identity_and_sign():
    image = torch.arange(8).view(1, 1, 1, 8).expand(1, 3, 8, 8).float()
    f = torch.zeros(1, 2, 8, 8)
    out, valid = backward_warp(image, f)
    torch.testing.assert_close(out, image)
    assert valid.min() == 1
    f[:, 0] = 1
    out, valid = backward_warp(image, f)
    torch.testing.assert_close(out[..., :-1], image[..., 1:])
    assert valid[..., -1].sum() == 0


@pytest.mark.parametrize('visibility', [.3, 1e-5])
def test_reverse_integer_translation_and_support_fractions(visibility):
    f = torch.zeros(1, 2, 8, 9)
    f[:, 0] = 2
    types = torch.ones(1, 1, 8, 9, dtype=torch.long)
    inverse = reverse_flow(f, torch.full_like(types, visibility, dtype=torch.float32), types, visibility_weighted=True)
    torch.testing.assert_close(inverse.flow[:, 0, :, 2:], torch.full((1, 8, 7), -2.))
    assert inverse.coverage[..., :2].sum() == 0
    torch.testing.assert_close(inverse.support_fractions.sum(1, keepdim=True)[..., 2:], torch.ones(1, 1, 8, 7))
    torch.testing.assert_close(inverse.visibility[..., 2:], torch.full((1, 1, 8, 7), visibility))


def test_splat_subpixel_gradient():
    values = torch.randn(1, 2, 6, 6, requires_grad=True)
    flow = torch.full((1, 2, 6, 6), .2, requires_grad=True)
    out = forward_splat(values, flow)
    out.square().mean().backward()
    assert torch.isfinite(values.grad).all() and values.grad.abs().sum() > 0
    assert torch.isfinite(flow.grad).all() and flow.grad.abs().sum() > 0


def test_scale_flow_and_zero_confidence():
    flow = torch.ones(1, 2, 16, 24)*8
    down = resize_flow(flow, (4, 6))
    torch.testing.assert_close(down, torch.full_like(down, 2))
    zero = torch.zeros_like(flow)
    torch.testing.assert_close(fb_confidence(zero, zero, {}), torch.ones_like(flow[:, :1]))


def test_fusion_mask_channels_and_empty_coverage():
    a = torch.rand(1, 3, 8, 8)
    f = torch.zeros(1, 2, 8, 8)
    vis = torch.ones(1, 1, 8, 8)
    types = torch.full_like(vis, 2, dtype=torch.long)
    result = fuse_sources(a, a, f, f, vis, vis, types, types, .5, {})
    torch.testing.assert_close(result['fused'], a)
    assert result['masks'].shape == (1, 10, 8, 8)
    assert result['masks'][:, 0].sum() == 0
    far = torch.full_like(f, 100.)
    result = fuse_sources(a, a, far, far, vis, vis, types, types, .5, {})
    assert result['masks'][:, :1].min() == 1
    torch.testing.assert_close(result['fused'], a)
