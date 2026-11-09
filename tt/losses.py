import numpy as np
import torch
from tt.data.representations import interpolate_sequence
import torch.nn.functional as F
from tt.geometry import backward_warp, pixel_grid


def masked_mean(value, mask):
    valid = mask.expand_as(value)
    return (value*valid).sum()/valid.sum().clamp_min(1)


def track_loss(output, gt, valid, vis_gt=None, vis_valid=None, prediction_times=None, gt_times=None):
    loss_position = gt.sum()*0
    loss_visibility = loss_position
    use_physical_times = prediction_times is not None or gt_times is not None
    if use_physical_times:
        if prediction_times is None or gt_times is None: raise ValueError("Both time axes are required")
        prediction_times = np.asarray(prediction_times, dtype=np.float64)
        gt_times = np.asarray(gt_times, dtype=np.float64)
        if len(gt_times) != gt.shape[1]: raise ValueError("Annotation time length differs from GT")
    for window in output["windows"]:
        start = window["start"]
        S = window["coords"][0].shape[1]
        if use_physical_times:
            wt = prediction_times[start:start+S]
            if len(wt) < 2: continue
            selected = np.flatnonzero((gt_times >= wt[0]-1e-10) & (gt_times <= wt[-1]+1e-10))
            if len(selected) == 0: continue
            target_times = gt_times[selected]
            indices = torch.as_tensor(selected, device=gt.device, dtype=torch.long)
            update = interpolate_sequence(window["update_mask"], wt, target_times) > 0
            positions = [interpolate_sequence(p, wt, target_times) for p in window["coords"]]
            visibilities = [interpolate_sequence(p, wt, target_times) for p in window["visibility"]]
            target, mask = gt[:, indices], valid[:, indices]*update
            vtarget = vis_gt[:, indices] if vis_gt is not None else None
            vm = vis_valid[:, indices]*update if vis_gt is not None else None
        else:
            positions, visibilities = window["coords"], window["visibility"]
            target = gt[:, start:start+S]
            mask = valid[:, start:start+S]*window["update_mask"]
            vtarget = vis_gt[:, start:start+S] if vis_gt is not None else None
            vm = vis_valid[:, start:start+S]*window["update_mask"] if vis_gt is not None else None
        for pred in positions:
            loss_position = loss_position+masked_mean((pred-target).abs().sum(-1), mask)
        if vtarget is not None:
            for pred in visibilities:
                bce = F.binary_cross_entropy(pred.clamp(1e-6, 1-1e-6), vtarget, reduction="none")
                loss_visibility = loss_visibility+masked_mean(bce, vm)
    return loss_position, loss_visibility


def interval_consistency(out_a, out_b, teacher_flow, teacher_valid=None, sources=(0, 1)):
    terms, ratios = [], []
    B, _, H, W = teacher_flow.shape
    base = pixel_grid(B, H, W, teacher_flow.device, teacher_flow.dtype)
    for source in sources:
        fa, fb = out_a[f"flow{source}"], out_b[f"flow{source}"]
        sampled_teacher, inside_a = backward_warp(teacher_flow, fa)
        _, inside_b = backward_warp(torch.ones_like(fb[:, :1]), fb)
        teacher_endpoint = base+fa+sampled_teacher
        inside_teacher = ((teacher_endpoint[:, :1] >= 0) & (teacher_endpoint[:, :1] <= W-1)
                          & (teacher_endpoint[:, 1:] >= 0) & (teacher_endpoint[:, 1:] <= H-1)).to(fa.dtype)
        mask = inside_a*inside_b*inside_teacher
        if teacher_valid is not None:
            pulled, _ = backward_warp(teacher_valid, fa)
            mask = mask*(pulled > .99)
        # Geometry masks detached; predicted alpha is NOT allowed to hide error.
        mask = mask.detach()
        terms.append(masked_mean((fb-fa-sampled_teacher).abs(), mask))
        ratios.append(mask.mean())
    return torch.stack(terms).mean(), torch.stack(ratios).mean()


def reconstruction_loss(outputs, targets):
    return torch.stack([F.l1_loss(o["pred"], target) for o, target in zip(outputs, targets)]).mean()
