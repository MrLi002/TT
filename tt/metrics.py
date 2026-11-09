import math
import torch
import torch.nn.functional as F


def image_metrics(pred, gt, clamp=True):
    pred, gt = pred.float(), gt.float()
    if clamp: pred, gt = pred.clamp(0, 1), gt.clamp(0, 1)
    mse = (pred-gt).square().mean().item()
    psnr = -10*math.log10(max(mse, 1e-12))
    # RGB SSIM, Gaussian 11x11 sigma1.5, valid convolution, data_range=1.
    k = min(11, pred.shape[-2], pred.shape[-1])
    k = k if k % 2 else k-1
    axis = torch.arange(k, device=pred.device, dtype=pred.dtype)-(k-1)/2
    g = torch.exp(-axis.square()/(2*1.5**2))
    g = g/g.sum()
    kernel = (g[:, None]*g[None, :])[None, None].expand(3, 1, -1, -1)
    def avg(x): return F.conv2d(x, kernel, groups=3)
    mu1, mu2 = avg(pred), avg(gt)
    var1, var2 = avg(pred*pred)-mu1.square(), avg(gt*gt)-mu2.square()
    cov = avg(pred*gt)-mu1*mu2
    ssim = (((2*mu1*mu2+.01**2)*(2*cov+.03**2))/
            ((mu1.square()+mu2.square()+.01**2)*(var1+var2+.03**2))).mean().item()
    return {"psnr": psnr, "ssim": ssim}


def flow_metrics(pred, gt, valid):
    error = (pred-gt).square().sum(1, keepdim=True).sqrt()
    mask = valid > .5
    if not mask.any(): return {"epe": None, "valid_pixels": 0}
    return {"epe": error[mask].mean().item(), "valid_pixels": int(mask.sum())}


def tap_metrics(pred, gt, pred_visible, gt_visible, valid, resolution):
    # Visibility threshold supplied by caller. Thresholds measured on 256x256 coordinates.
    if not valid.any(): raise ValueError("Tracking metric has no annotated evaluation frames after query")
    H, W = resolution
    error = ((pred-gt)*pred.new_tensor([256/W, 256/H])).square().sum(-1).sqrt()
    visible = gt_visible & valid
    oa = (pred_visible[valid] == gt_visible[valid]).float().mean()
    deltas, jaccards = [], []
    for threshold in (1, 2, 4, 8, 16):
        close = error < threshold
        correct = close & visible
        deltas.append(correct.sum()/visible.sum().clamp_min(1))
        tp = (correct & pred_visible).sum()
        fp = ((~gt_visible | ~close) & pred_visible & valid).sum()
        jaccards.append(tp/(visible.sum()+fp).clamp_min(1))
    return {"aj": float(torch.stack(jaccards).mean()*100),
            "delta_avg": float(torch.stack(deltas).mean()*100), "oa": float(oa*100)}
