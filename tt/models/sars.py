from dataclasses import dataclass
import cv2
import numpy as np
import torch
from skimage.segmentation import slic


@dataclass
class Regions:
    labels: torch.Tensor
    queries: torch.Tensor
    region_ids: torch.Tensor
    motion_mask: torch.Tensor
    expanded_mask: torch.Tensor


def odd(k):
    return max(1, int(k) | 1)


def segment(image, events, cfg):
    # CPU preprocessing, deliberately outside autograd.
    rgb = image[0].detach().cpu().permute(1, 2, 0).numpy().clip(0, 1)
    H, W = rgb.shape[:2]
    labels = slic(rgb, n_segments=max(1, round(H*W/cfg.get("target_area_px", 900))),
                  compactness=cfg.get("compactness", 10), start_label=0, channel_axis=-1)
    count = np.zeros((H, W), np.int32)
    x, y = np.rint(events.x).astype(int), np.rint(events.y).astype(int)
    m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    np.add.at(count, (y[m], x[m]), 1)
    k = odd(cfg.get("close_kernel", 7))
    motion = cv2.morphologyEx((count > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(motion)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < cfg.get("min_component_area", 20): motion[lab == i] = 0
    kd = odd(cfg.get("static_prior_mask_dilate", 14))
    expanded = cv2.dilate(motion, np.ones((kd, kd), np.uint8))
    selected = np.unique(labels[motion > 0])
    sift = cv2.SIFT_create().detect((rgb*255).astype(np.uint8).mean(2).astype(np.uint8), None)
    best = {}
    for kp in sift:
        px, py = np.rint(kp.pt).astype(int)
        if 0 <= px < W and 0 <= py < H:
            rid = int(labels[py, px])
            if rid not in best or kp.response > best[rid].response: best[rid] = kp
    points, ids = [], []
    for rid in selected:
        pixels = np.argwhere(labels == rid)
        triggered = pixels[count[pixels[:, 0], pixels[:, 1]] > 0]
        if len(triggered) == 0: continue
        if int(rid) in best:
            px, py = best[int(rid)].pt
        else:
            cy, cx = pixels.mean(0)
            py, px = pixels[np.argmin(((pixels-[cy, cx])**2).sum(1))]
        qy, qx = triggered[np.argmin(((triggered-[py, px])**2).sum(1))]
        points.append([0., float(qx), float(qy)])
        ids.append(int(rid))
    device = image.device
    return Regions(torch.as_tensor(labels, device=device, dtype=torch.long),
                   torch.as_tensor(np.asarray(points, np.float32).reshape(1, -1, 3), device=device),
                   torch.as_tensor(ids, device=device, dtype=torch.long),
                   torch.as_tensor(motion, device=device)[None, None].float(),
                   torch.as_tensor(expanded, device=device)[None, None].float())
