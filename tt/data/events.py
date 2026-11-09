from dataclasses import dataclass
from pathlib import Path
import numpy as np

TIME_SCALE = {"s": 1., "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


@dataclass
class EventStream:
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    p: np.ndarray

    def __len__(self):
        return len(self.t)

    @classmethod
    def empty(cls):
        return cls(np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.float64), np.empty(0, np.float32))

    def slice(self, start, end):
        a, b = np.searchsorted(self.t, (np.nextafter(start, -np.inf), end), side="left")
        # Final endpoint is included by a caller-provided nextafter where necessary.
        return EventStream(*(v[a:b] for v in (self.x, self.y, self.t, self.p)))

    def reverse(self, t0, t1):
        t = t0 + t1 - self.t
        order = np.argsort(t, kind="stable")
        return EventStream(self.x[order].copy(), self.y[order].copy(), t[order].copy(), -self.p[order].copy())

    def split_at(self, timestamp):
        """One ownership boundary: left t<timestamp, right t>=timestamp.
        Mirrors TimeLens half-open interval splitting without duplicate boundary events.
        """
        index = np.searchsorted(self.t, timestamp, side="left")
        fields = (self.x, self.y, self.t, self.p)
        return EventStream(*(a[:index] for a in fields)), EventStream(*(a[index:] for a in fields))

    def crop(self, top, left, height, width, hflip=False, vflip=False):
        m = (self.x >= left) & (self.x < left+width) & (self.y >= top) & (self.y < top+height)
        x, y = self.x[m]-left, self.y[m]-top
        if hflip: x = width-1-x
        if vflip: y = height-1-y
        return EventStream(x.copy(), y.copy(), self.t[m].copy(), self.p[m].copy())

    def columns(self):
        # ETAP mutates p through a view, so always construct a fresh writable array.
        return np.stack((self.y, self.x, self.t, self.p), 1).copy()


def load_events(path, polarity="zero_one", time_unit="us", coordinate_scale=1.0, keys=None,
                time_start=None, time_end=None):
    overrides = keys or {}
    aliases = {"x": ("x",), "y": ("y",), "t": ("t", "timestamp"), "p": ("p", "polarity")}
    def select_fields(container):
        selected = {}
        for name, options in aliases.items():
            if name in overrides:
                selected[name] = overrides[name]
            else:
                found = [key for key in options if key in container]
                if not found: raise KeyError(f"Missing event field {name}, tried {options}")
                selected[name] = found[0]
        return selected
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            keys = select_fields(f)
            raw = {k: np.asarray(f[v]).copy() for k, v in keys.items()}
    elif path.suffix in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as f:
            keys = select_fields(f)
            timestamps = f[keys["t"]]
            a, b = 0, len(timestamps)
            if timestamps.ndim == 1 and (time_start is not None or time_end is not None):
                # Published event H5 streams are sorted; binary-search without reading the full sequence.
                def bound(value, right=False):
                    lo, hi = 0, len(timestamps)
                    target = np.nextafter(value/TIME_SCALE[time_unit], np.inf if right else -np.inf)
                    while lo < hi:
                        mid = (lo+hi)//2
                        current = timestamps[mid]
                        if current < target or (right and current == target): lo = mid+1
                        else: hi = mid
                    return lo
                if time_start is not None: a = bound(time_start)
                if time_end is not None: b = bound(time_end, right=True)
            raw = {k: np.asarray(f[v][a:b]).copy() for k, v in keys.items()}
    else:
        raise ValueError(f"Expected NPZ/H5 events, got {path}")
    if len({v.size for v in raw.values()}) != 1:
        raise ValueError("Event field lengths differ")
    p = raw["p"].reshape(-1).astype(np.float32)
    expected = [0, 1] if polarity == "zero_one" else [-1, 1] if polarity == "signed" else None
    if expected is None or not np.isin(p, expected).all():
        raise ValueError(f"Invalid polarity for declared format {polarity}: {path}")
    if polarity == "zero_one": p = 2*p-1
    x = raw["x"].reshape(-1).astype(np.float64)*coordinate_scale
    y = raw["y"].reshape(-1).astype(np.float64)*coordinate_scale
    t = raw["t"].reshape(-1).astype(np.float64)*TIME_SCALE[time_unit]
    if not all(np.isfinite(v).all() for v in (x, y, t, p)):
        raise ValueError(f"Non-finite events: {path}")
    order = np.argsort(t, kind="stable")
    result = EventStream(x[order], y[order], t[order], p[order])
    if time_start is not None or time_end is not None:
        lo = float('-inf') if time_start is None else time_start
        hi = float('inf') if time_end is None else np.nextafter(time_end, np.inf)
        result = result.slice(lo, hi)
    return result


def concat_events(streams):
    if not streams: return EventStream.empty()
    arr = [np.concatenate([getattr(s, k) for s in streams]) for k in ("x", "y", "t", "p")]
    order = np.argsort(arr[2], kind="stable")
    return EventStream(*(a[order] for a in arr))
