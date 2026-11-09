"""Differentiable bilinear sum-splat in pure PyTorch (no CuPy dependency).
CUDA scatter_add can be nondeterministic; this is recorded in the README.
"""
from dataclasses import dataclass
import torch
from .warp import pixel_grid


def forward_splat(values, flow):
    if values.shape[0] != flow.shape[0] or values.shape[-2:] != flow.shape[-2:]:
        raise ValueError("Splat input sizes differ")
    if not torch.isfinite(flow).all() or not torch.isfinite(values).all():
        raise ValueError("Non-finite splat input")
    original_dtype = values.dtype
    values, flow = values.float(), flow.float()
    B, C, H, W = values.shape
    xy = pixel_grid(B, H, W, flow.device, flow.dtype) + flow
    base = xy.floor()
    frac = xy - base
    output = values.new_zeros(B, C, H*W)
    flat = values.reshape(B, C, H*W)
    for ox, oy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x, y = base[:, 0] + ox, base[:, 1] + oy
        valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        weight = (frac[:, 0] if ox else 1-frac[:, 0]) * (frac[:, 1] if oy else 1-frac[:, 1])
        weight = (weight * valid).reshape(B, 1, H*W)
        index = (y.clamp(0, H-1).long()*W + x.clamp(0, W-1).long()).reshape(B, 1, H*W).expand(-1, C, -1)
        output.scatter_add_(2, index, flat * weight)
    return output.reshape(B, C, H, W).to(original_dtype)


@dataclass
class ReversedFlow:
    flow: torch.Tensor
    coverage: torch.Tensor
    weighted_coverage: torch.Tensor
    visibility: torch.Tensor
    valid: torch.Tensor
    support_fractions: torch.Tensor


def reverse_flow(flow, visibility=None, support_type=None, eps=1e-3, visibility_weighted=False):
    ones = torch.ones_like(flow[:, :1])
    visibility = ones if visibility is None else visibility.clamp(0, 1)
    support_type = torch.zeros_like(ones, dtype=torch.long) if support_type is None else support_type.long()
    onehot = torch.cat([(support_type == k).to(flow.dtype) for k in range(3)], 1)
    # Geometric support fractions MUST share geometric numerator/denominator weights.
    geom = forward_splat(torch.cat((ones, onehot, visibility), 1), flow)
    coverage, support_num, vis_num = geom[:, :1], geom[:, 1:4], geom[:, 4:5]
    weight = visibility.detach().clamp_min(1e-4) if visibility_weighted else ones
    weighted = forward_splat(torch.cat((-flow*weight, weight), 1), flow)
    denominator = weighted[:, 2:3]
    # eps is a geometric coverage threshold, not a threshold on visibility weights.
    inverse = weighted[:, :2] / denominator.clamp_min(1e-8)
    valid = (coverage >= eps).to(flow.dtype)
    return ReversedFlow(inverse * valid, coverage, vis_num, vis_num / coverage.clamp_min(eps),
                        valid, support_num / coverage.clamp_min(eps))
