from pathlib import Path
import json
import numpy as np


def index_sequences(root, output, skips, fps=None, timestamp_name="timestamps.txt", timestamp_unit="s",
                    image_dir="images", event_dir="events", event_file=None, sample_step=None,
                    polarity="zero_one", event_time_unit="us", coordinate_scale=1., event_timestamp_mode="absolute"):
    root = Path(root).resolve()
    rows = []
    sequences = [root] if (root/image_dir).is_dir() else sorted(p for p in root.iterdir() if p.is_dir() and (p/image_dir).is_dir())
    if not sequences: raise ValueError(f"No sequences with {image_dir}/ below {root}")
    scale = {"s": 1., "ms": 1e-3, "us": 1e-6, "ns": 1e-9}[timestamp_unit]
    for seq in sequences:
        images = sorted(p for p in (seq/image_dir).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        ts_path = seq/timestamp_name
        if ts_path.exists():
            ts = np.loadtxt(ts_path, dtype=np.float64, ndmin=1)
            if ts.ndim != 1: raise ValueError("Timestamp file must contain one numeric timestamp per line")
            ts = ts*scale
        elif fps:
            ts = np.arange(len(images), dtype=np.float64)/fps
        else: raise FileNotFoundError(f"Need timestamps or --fps for {seq}")
        if len(ts) != len(images) or not np.all(np.diff(ts) > 0): raise ValueError("Invalid image timestamps")
        whole = seq/event_file if event_file else None
        if whole:
            if not whole.exists(): raise FileNotFoundError(whole)
            if event_timestamp_mode != "absolute": raise ValueError("Whole-sequence events must have absolute sequence timestamps")
        else:
            evs = sorted(p for p in (seq/event_dir).iterdir() if p.suffix in (".npz", ".h5", ".hdf5"))
            if len(evs) != len(images)-1:
                raise ValueError(f"Expected one event file per adjacent pair (N-1) in {seq}. Provide --event-file or a custom manifest; do not guess offsets")
        for skip in skips:
            gap = skip+1
            if gap < 2: raise ValueError("skip must be at least 1")
            for start in range(0, len(images)-gap, sample_step or gap):
                end = start+gap
                rows.append({"id": f"{seq.name}_s{skip}_{start:06d}", "sequence": seq.name,
                             "image0": str(images[start]), "image1": str(images[end]),
                             "t0": float(ts[start]), "t1": float(ts[end]), "gap_frames": gap,
                             "events": str(whole) if whole else [str(p) for p in evs[start:end]],
                             "event_interval_starts": [float(t) for t in ts[start:end]],
                             "event_options": {"polarity": polarity, "time_unit": event_time_unit,
                                               "coordinate_scale": coordinate_scale, "timestamp_mode": event_timestamp_mode},
                             "targets": [{"path": str(images[j]), "time": float(ts[j]), "frame_index": j-start}
                                         for j in range(start+1, end)]})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows), encoding="utf-8")
    return len(rows)
