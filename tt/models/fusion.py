import torch
from tt.geometry import reverse_flow, backward_warp


def fb_confidence(f_ab, f_ba, cfg):
    backward, valid = backward_warp(f_ba, f_ab)
    residual = (f_ab+backward).square().sum(1, keepdim=True)
    denominator = cfg.get("gamma1", .01)*(f_ab.square().sum(1, keepdim=True)+backward.square().sum(1, keepdim=True))+cfg.get("gamma2", .5)
    return (-residual/denominator.clamp_min(1e-6)).exp()*valid


def source_to_target(image, flow, visibility, support, cfg):
    inv = reverse_flow(flow, visibility, support, eps=cfg.get("coverage_eps", .001),
                       visibility_weighted=cfg.get("visibility_weighted_reverse", False))
    warped, inside = backward_warp(image, inv.flow)
    valid = inv.valid*inside
    confidence = fb_confidence(inv.flow, flow, cfg)*valid
    return {"inverse": inv, "warped": warped, "valid": valid, "confidence": confidence}


def fuse_sources(I0, I1, f0, f1, v0, v1, s0, s1, theta, cfg):
    a = source_to_target(I0, f0, v0, s0, cfg)
    b = source_to_target(I1, f1, v1, s1, cfg)
    weights = []
    for side in (a, b):
        weight = side["confidence"]*side["valid"]
        if cfg.get("use_visibility_weight", True): weight = weight*side["inverse"].visibility
        if cfg.get("unknown_weight_penalty", 0): weight = weight*(1-cfg["unknown_weight_penalty"]*side["inverse"].support_fractions[:, :1])
        weights.append(weight)
    if cfg.get("use_time_weight", False): weights = [weights[0]*(1-theta), weights[1]*theta]
    denominator = weights[0]+weights[1]
    fused = (weights[0]*a["warped"]+weights[1]*b["warped"])/denominator.clamp_min(1e-6)
    fallback = (1-theta)*I0+theta*I1
    fused = torch.where(denominator > 1e-6, fused, fallback)
    threshold = cfg.get("visibility_threshold", .1)
    unusable0 = (a["valid"] < .5) | (a["inverse"].visibility < threshold)
    unusable1 = (b["valid"] < .5) | (b["inverse"].visibility < threshold)
    occ_both = ((unusable0 & unusable1) | (denominator <= 1e-6)).to(fused.dtype)
    low = (1-torch.maximum(a["confidence"]*a["inverse"].visibility,
                           b["confidence"]*b["inverse"].visibility)).clamp(0, 1)
    masks = torch.cat((occ_both, a["valid"], b["valid"], low,
                       a["inverse"].support_fractions, b["inverse"].support_fractions), 1)
    return {"fused": fused, "masks": masks, "side0": a, "side1": b,
            "fusion_fallback": (denominator <= 1e-6).to(fused.dtype)}
