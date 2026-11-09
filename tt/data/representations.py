"""Fixed-count time voxels following TimeLens event.py/representation.py semantics.
Independent implementation of the published trilinear accumulation formula;
upstream source is referenced, not bundled/relicensed. See docs/FIXED_BINS.md.
"""
import numbers
import numpy as np
import torch


def checked_bins(bins, minimum=2):
    if isinstance(bins, bool) or not isinstance(bins, numbers.Integral) or bins < minimum:
        raise ValueError(f"bins must be an integer >= {minimum}, got {bins!r}")
    return int(bins)


def make_bin_times(t0, t1, bins):
    bins = checked_bins(bins)
    if not np.isfinite([t0, t1]).all() or t1 <= t0:
        raise ValueError("Expected finite t0 < t1")
    return np.linspace(t0, t1, bins, dtype=np.float64)


def voxel_grid(events, start, end, bins, height, width, normalize=False, remapping_maps=None):
    """[bins,H,W], signed polarity, explicit interval; TimeLens-compatible raw default.

    tau=(t-start)*(bins-1)/(end-start); each event contributes to up to 8
    (time,x,y) grid corners. Nonzero normalization is an explicit extension.
    """
    bins = checked_bins(bins, minimum=1)
    if min(height, width) <= 0: raise ValueError("Invalid image dimensions")
    if not np.isfinite([start, end]).all() or end < start:
        raise ValueError("Invalid voxel interval")
    result = torch.zeros(bins, height, width, dtype=torch.float32)
    # An endpoint reconstruction subinterval may have zero length.
    if len(events) == 0 or end == start: return result
    valid = (events.t >= np.nextafter(start, -np.inf)) & (events.t <= np.nextafter(end, np.inf))
    x = torch.as_tensor(np.array(events.x[valid], dtype=np.float64, copy=True))
    y = torch.as_tensor(np.array(events.y[valid], dtype=np.float64, copy=True))
    p = torch.as_tensor(np.array(events.p[valid], dtype=np.float32, copy=True))
    raw_t = np.clip(events.t[valid], start, end)
    t = torch.as_tensor(((raw_t-start)*(bins-1)/(end-start)).astype(np.float32))
    if not torch.isfinite(x).all() or not torch.isfinite(y).all() or not torch.isfinite(p).all():
        raise ValueError("Nonfinite event coordinates/polarity")
    if not torch.isin(p, torch.tensor([-1., 1.])).all():
        raise ValueError("voxel_grid expects signed {-1,+1} polarity")
    if remapping_maps is not None:
        maps = torch.as_tensor(remapping_maps, dtype=torch.float64)
        if maps.shape != (2, height, width): raise ValueError("remapping_maps must be [2,H,W]")
        if not ((x == x.round()) & (y == y.round())).all():
            raise ValueError("Remapping lookup requires integer source pixel coordinates")
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y, t, p = x[inside], y[inside], t[inside], p[inside]
        x, y = maps[:, y.long(), x.long()]
        if not torch.isfinite(x).all() or not torch.isfinite(y).all(): raise ValueError("Nonfinite remapping map")
    x0, y0, t0 = x.floor(), y.floor(), t.floor()
    flat = result.flatten()
    for dx in (0, 1):
        for dy in (0, 1):
            for dt in (0, 1):
                xx, yy, tt = x0+dx, y0+dy, t0+dt
                keep = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height) & (tt >= 0) & (tt < bins)
                index = xx.long()+yy.long()*width+tt.long()*width*height
                weight = p*(1-(xx-x).abs())*(1-(yy-y).abs())*(1-(tt-t).abs())
                flat.index_add_(0, index[keep], weight[keep].float())
    if normalize:
        nonzero = result != 0
        values = result[nonzero]
        if values.numel():
            std = values.std(unbiased=False)
            result[nonzero] = (values-values.mean())/(std if std > 1e-6 else 1.)
    return result


def to_voxel_grid(events, nb_of_time_bins=5, *, start_time, end_time, height, width,
                  normalize=False, remapping_maps=None):
    """Public TimeLens-style bin-count API with explicit physical interval metadata."""
    return voxel_grid(events, start_time, end_time, nb_of_time_bins, height, width,
                      normalize=normalize, remapping_maps=remapping_maps)


def voxel_context(voxel, channels):
    """[S,H,W] -> [1,S,C,H,W], neighboring time-bin context, zero outside interval.
    This is network packaging AFTER voxelization; it does not re-bin events.
    For even C, offsets are [-C//2, ..., C//2-1], with the current bin at C//2.
    """
    channels = checked_bins(channels, minimum=1)
    S = voxel.shape[0]
    offsets = torch.arange(channels)-channels//2
    index = torch.arange(S)[:, None]+offsets[None]
    valid = (index >= 0) & (index < S)
    gathered = voxel[index.clamp(0, S-1)]
    return (gathered*valid[..., None, None]).unsqueeze(0)


def build_representation(events, times, height, width, cfg):
    if cfg.get("event_representation", "voxel_bins") != "voxel_bins":
        raise ValueError("This revision requires event_representation=voxel_bins; 5ms/count-stack frontends are no longer active")
    legacy = {"target_node_dt_s", "context_dt_s", "num_events_policy", "event_density_per_px", "num_events"} & set(cfg)
    if legacy: raise ValueError(f"Remove obsolete time/count frontend settings {sorted(legacy)}; configure bins instead")
    bins = checked_bins(cfg.get("bins", 128))
    times = np.asarray(times, dtype=np.float64)
    expected = make_bin_times(float(times[0]), float(times[-1]), bins)
    if len(times) != bins or not np.allclose(times, expected, rtol=0, atol=1e-12):
        raise ValueError("Representation times must be the bins equally spaced voxel centers")
    voxel = voxel_grid(events, times[0], times[-1], bins, height, width,
                       normalize=cfg.get("voxel_normalize", False))
    result = voxel_context(voxel, cfg.get("channels", 1))
    inside = (events.t >= times[0]) & (events.t <= times[-1])
    counts, _ = np.histogram(events.t[inside], bins=np.linspace(times[0], times[-1], bins+1))
    stats = {"representation": "timelens_voxel_bins", "bins": bins, "channels": result.shape[2],
             "interval_s": float(times[-1]-times[0]), "node_spacing_s": float((times[-1]-times[0])/(bins-1)),
             "normalized": bool(cfg.get("voxel_normalize", False)),
             "events": int(inside.sum()), "nonzero_voxels": int((voxel != 0).sum()),
             "histogram_counts": counts.tolist(),
             "histogram_note": "Diagnostic disjoint bins only; trilinear voxel mass can span two temporal channels"}
    return result, stats


def interpolate_sequence(values, times, query_times):
    """Differentiable physical-time sampling for [B,S,...] predictions."""
    times = np.asarray(times, dtype=np.float64)
    q = np.asarray(query_times, dtype=np.float64)
    if len(times) != values.shape[1] or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid sequence time axis")
    if np.any(q < times[0]-1e-10) or np.any(q > times[-1]+1e-10):
        raise ValueError("Annotation query outside prediction interval")
    q = np.clip(q, times[0], times[-1])
    k = np.clip(np.searchsorted(times, q, side="right")-1, 0, len(times)-2)
    weight = (q-times[k])/(times[k+1]-times[k])
    k = torch.as_tensor(k, device=values.device, dtype=torch.long)
    w = values.new_tensor(weight).reshape(1, len(q), *([1]*(values.ndim-2)))
    return (1-w)*values[:, k]+w*values[:, k+1]
