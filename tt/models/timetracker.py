from dataclasses import dataclass, field
import numpy as np
import torch
from torch import nn
from tt.geometry import backward_warp, pad_to_multiple
from tt.data.representations import build_representation, make_bin_times, voxel_grid
from .tracker import Tracker
from .sars import segment
from .densify import densify, arclength_fraction
from .global_opt import FlowRefiner
from .fusion import fuse_sources
from .refine_net import RefineNet


@dataclass
class IntervalState:
    I0: torch.Tensor
    I1: torch.Tensor
    events: object
    t0: float
    t1: float
    times: np.ndarray
    branches: list
    original_hw: tuple
    stats: dict
    endpoints: dict = field(default_factory=dict)


class TimeTracker(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tracker = Tracker(cfg["tracker"])
        self.refiner = FlowRefiner(cfg["refiner"])
        self.synthesis = RefineNet(cfg.get("synthesis", {}))
        if not cfg.get("synthesis", {}).get("enabled", True): self.synthesis.requires_grad_(False)

    def prepare(self, I0, I1, events, t0, t1):
        if I0.shape[0] != 1: raise ValueError("Pipeline uses one interval per call; trainer microbatches independent intervals")
        if not t1 > t0: raise ValueError("Invalid interval time")
        I0, original = pad_to_multiple(I0)
        I1, _ = pad_to_multiple(I1)
        H, W = I0.shape[-2:]
        times = make_bin_times(t0, t1, self.cfg["tracker"].get("bins", 128))
        rev = events.reverse(t0, t1)
        branches, stats = [], {}
        cfgrep = dict(self.cfg["tracker"])
        sars_cfg = {**self.cfg.get("sars", {}), "static_prior_mask_dilate": self.cfg.get("motion", {}).get("static_prior_mask_dilate", 14)}
        for name, image, ev in (("forward", I0, events), ("backward", I1, rev)):
            regions = segment(image, ev, sars_cfg)
            representations, diagnostics = build_representation(ev, times, H, W, cfgrep)
            result = self.tracker(representations.to(image.device), regions.queries, image, training=False)
            branches.append({"regions": regions, "tracks": result["coords_predicted"], "visibility": result["vis_predicted"]})
            stats[name] = {**diagnostics, "queries": regions.queries.shape[1]}
        return IntervalState(I0, I1, events, t0, t1, times, branches, original, stats)

    def motion_at(self, state, t):
        a, b = state.branches
        motion_cfg = self.cfg.get("motion", {})
        left = densify(a["tracks"], a["visibility"], state.times, t, a["regions"], motion_cfg)
        reverse_t = state.t0+state.t1-t
        right = densify(b["tracks"], b["visibility"], state.times, reverse_t, b["regions"], motion_cfg)
        return left, right

    def _endpoint_refinements(self, state):
        if not state.endpoints:
            c0, _ = self.motion_at(state, state.t1)
            _, c1 = self.motion_at(state, state.t0)
            f01, a01, _ = self.refiner(state.I0, state.I1, c0.flow, c0.alpha_prior)
            f10, a10, _ = self.refiner(state.I1, state.I0, c1.flow, c1.alpha_prior)
            state.endpoints.update(c0=c0, c1=c1, f01=f01, f10=f10, a01=a01, a10=a10)
        return state.endpoints

    def _fraction_map(self, state, branch_index, t):
        branch = state.branches[branch_index]
        ratio = arclength_fraction(branch["tracks"], state.times, t)
        regions = branch["regions"]
        H, W = regions.labels.shape
        linear = (t-state.t0)/(state.t1-state.t0)
        result = state.I0.new_full((1, 1, H, W), linear)
        if regions.region_ids.numel():
            lookup = torch.full((int(regions.labels.max())+1,), -1, device=result.device, dtype=torch.long)
            lookup[regions.region_ids] = torch.arange(len(regions.region_ids), device=result.device)
            idx = lookup[regions.labels]
            m = idx >= 0
            result[0, 0, m] = ratio[0, idx[m]]
        return result

    def query(self, state, t):
        if t < state.t0-1e-9 or t > state.t1+1e-9: raise ValueError("Target outside interval")
        theta = float(np.clip((t-state.t0)/(state.t1-state.t0), 0, 1))
        c0, c1 = self.motion_at(state, t)
        fusion_cfg = self.cfg.get("fusion", {})
        H, W = state.original_hw
        if theta <= 1e-10 or theta >= 1-1e-10:
            image = state.I0 if theta <= .5 else state.I1
            return {"pred": image[..., :H, :W], "fused": image[..., :H, :W],
                    "coarse_fused": image[..., :H, :W], "flow0": c0.flow[..., :H, :W],
                    "flow1": c1.flow[..., :H, :W], "time": t, "endpoint": True}
        coarse = fuse_sources(state.I0, state.I1, c0.flow, c1.flow, c0.visibility, c1.visibility,
                              c0.support_type, c1.support_type, theta, fusion_cfg)
        mode = self.cfg.get("motion", {}).get("refinement_mode", "query_cross_proxy")
        proxy_stats = {}
        if mode == "none":
            f0, f1, a0, a1 = c0.flow, c1.flow, c0.visibility, c1.visibility
        elif mode in ("endpoint_time", "endpoint_arclength"):
            ep = self._endpoint_refinements(state)
            if mode == "endpoint_time": r0, r1 = theta, 1-theta
            else:
                r0 = self._fraction_map(state, 0, t)
                r1 = self._fraction_map(state, 1, state.t0+state.t1-t)
            f0 = c0.flow+r0*(ep["f01"]-ep["c0"].flow)
            f1 = c1.flow+r1*(ep["f10"]-ep["c1"].flow)
            a0, a1 = ep["a01"], ep["a10"]
        elif mode in ("query_cross_proxy", "query_mix_proxy"):
            pv0, pv1 = coarse["side0"]["valid"], coarse["side1"]["valid"]
            fill = (1-theta)*state.I0+theta*state.I1
            if mode == "query_cross_proxy":
                J0 = torch.where(pv0 > .5, coarse["side0"]["warped"], fill)
                J1 = torch.where(pv1 > .5, coarse["side1"]["warped"], fill)
                vtarget0, vtarget1 = pv1, pv0
                proxy0, proxy1 = J1, J0
            else:
                proxy0 = proxy1 = coarse["fused"]
                vtarget0 = vtarget1 = torch.maximum(pv0, pv1)
            if self.cfg.get("motion", {}).get("stop_gradient_proxy", True):
                proxy0, proxy1 = proxy0.detach(), proxy1.detach()
            valid0, _ = backward_warp(vtarget0, c0.flow.detach())
            valid1, _ = backward_warp(vtarget1, c1.flow.detach())
            invalid_alpha = self.cfg.get("motion", {}).get("cross_proxy_invalid_alpha", .3)
            prior0 = torch.where(valid0 > .99, c0.alpha_prior, c0.alpha_prior.new_tensor(invalid_alpha))
            prior1 = torch.where(valid1 > .99, c1.alpha_prior, c1.alpha_prior.new_tensor(invalid_alpha))
            f0, a0, _ = self.refiner(state.I0, proxy0, c0.flow, prior0, vtarget0)
            f1, a1, _ = self.refiner(state.I1, proxy1, c1.flow, prior1, vtarget1)
            proxy_stats = {"proxy0": proxy0, "proxy1": proxy1, "proxy_valid0": pv0, "proxy_valid1": pv1}
        else: raise ValueError(f"Unknown motion mode: {mode}")
        fused = fuse_sources(state.I0, state.I1, f0, f1, a0, a1, c0.support_type, c1.support_type, theta, fusion_cfg)
        bins = self.cfg.get("synthesis", {}).get("event_bins", 5)
        eh, ew = state.I0.shape[-2:]
        left_events, right_events = state.events.split_at(t)
        ev0 = voxel_grid(left_events, state.t0, t, bins, eh, ew, normalize=self.cfg.get("synthesis", {}).get("voxel_normalize", False))[None].to(state.I0.device)
        ev1 = voxel_grid(right_events, t, state.t1, bins, eh, ew, normalize=self.cfg.get("synthesis", {}).get("voxel_normalize", False))[None].to(state.I0.device)
        pred = (self.synthesis(fused["fused"], state.I0, state.I1, ev0, ev1, fused["masks"])
                if self.cfg.get("synthesis", {}).get("enabled", True) else fused["fused"])
        tensors = {"pred": pred, "fused": fused["fused"], "coarse_fused": coarse["fused"],
                   "flow0": f0, "flow1": f1, "coarse_flow0": c0.flow, "coarse_flow1": c1.flow,
                   "alpha0": a0, "alpha1": a1, "masks": fused["masks"],
                   "coverage0": fused["side0"]["inverse"].coverage, "coverage1": fused["side1"]["inverse"].coverage,
                   "support_type0": c0.support_type, "support_type1": c1.support_type,
                   "fusion_fallback": fused["fusion_fallback"], **proxy_stats}
        return {**{k: v[..., :H, :W] for k, v in tensors.items()}, "time": t, "endpoint": False}

    def forward(self, I0, I1, events, t0, t1, targets):
        state = self.prepare(I0, I1, events, t0, t1)
        return [self.query(state, t) for t in targets], state
