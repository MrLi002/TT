from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class DenseMotion:
    flow: torch.Tensor
    visibility: torch.Tensor
    alpha_prior: torch.Tensor
    support_type: torch.Tensor


def query_tracks(tracks, visibility, times, t):
    if t < times[0]-1e-9 or t > times[-1]+1e-9:
        raise ValueError("Query time outside tracked interval")
    t = float(np.clip(t, times[0], times[-1]))
    k = int(np.clip(np.searchsorted(times, t, side="right")-1, 0, len(times)-2))
    w = (t-times[k])/(times[k+1]-times[k])
    return ((1-w)*tracks[:, k]+w*tracks[:, k+1],
            (1-w)*visibility[:, k]+w*visibility[:, k+1])


def densify(tracks, visibility, times, query_t, regions, cfg):
    p, vis = query_tracks(tracks, visibility, times, query_t)
    H, W = regions.labels.shape
    K = regions.region_ids.numel()
    # B=1 pipeline; microbatching is implemented in the trainer.
    flow = p.new_zeros(1, 2, H, W)
    support = torch.where(regions.expanded_mask > .5, 0, 2).long()
    alpha_cfg = cfg.get("alpha_prior", {})
    alpha = flow.new_full((1, 1, H, W), alpha_cfg.get("unknown", .5))
    alpha = torch.where(support == 2, alpha.new_tensor(alpha_cfg.get("static_prior", .9)), alpha)
    if K:
        lookup = torch.full((int(regions.labels.max())+1,), -1, device=flow.device, dtype=torch.long)
        lookup[regions.region_ids] = torch.arange(K, device=flow.device)
        idx = lookup[regions.labels]
        valid = idx >= 0
        disp = p[0] - regions.queries[0, :, 1:]
        flow[0, :, valid] = disp[idx[valid]].T
        support[0, 0, valid] = 1
        lo, hi = alpha_cfg.get("tracked_clip", [.05, .95])
        alpha[0, 0, valid] = vis[0, idx[valid]].clamp(lo, hi)
    # Visibility prior is explicit; support_type keeps its different epistemic meaning.
    return DenseMotion(flow, alpha, alpha, support)


def arclength_fraction(tracks, times, t):
    steps = (tracks[:, 1:] - tracks[:, :-1]).norm(dim=-1)
    cumulative = torch.cat((torch.zeros_like(steps[:, :1]), steps.cumsum(1)), 1)
    k = int(np.clip(np.searchsorted(times, t, side="right")-1, 0, len(times)-2))
    w = float(np.clip((t-times[k])/(times[k+1]-times[k]), 0, 1))
    numerator = cumulative[:, k] + w*steps[:, k]
    denominator = cumulative[:, -1]
    linear = (t-times[0])/(times[-1]-times[0])
    return torch.where(denominator > 1e-6, numerator/denominator.clamp_min(1e-6), numerator.new_tensor(linear))
