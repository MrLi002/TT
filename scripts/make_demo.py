"""Small analytic translation clip for wiring tests; NOT a benchmark/event-camera simulator."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
from PIL import Image


def create_demo(output, height=64, width=64, frames=5):
    output = Path(output).resolve()
    seq = output/"translation"
    (seq/"images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    texture = rng.uniform(.1, .9, (height, width, 3)).astype(np.float32)
    images, times = [], np.arange(frames)*.005
    for i in range(frames):
        im = np.roll(texture, i, axis=1)
        path = seq/"images"/f"{i:06d}.png"
        Image.fromarray(np.rint(im*255).astype(np.uint8)).save(path)
        images.append(str(path))
    # Construct sparse signed synthetic events directly, with exact recorded metadata.
    n = 5000
    t = np.sort(rng.uniform(0, times[-1], n))
    x = rng.integers(0, width, n).astype(np.float32)
    y = rng.integers(0, height, n).astype(np.float32)
    p = rng.choice([-1, 1], n).astype(np.float32)
    np.savez_compressed(seq/"events.npz", x=x, y=y, t=t, p=p)
    row = {"id": "translation_000", "sequence": "translation", "image0": images[0], "image1": images[-1],
           "events": str(seq/"events.npz"), "t0": 0., "t1": float(times[-1]), "gap_frames": frames-1,
           "event_options": {"polarity": "signed", "time_unit": "s", "coordinate_scale": 1.},
           "targets": [{"path": images[i], "time": float(times[i]), "frame_index": i} for i in range(1, frames-1)]}
    (output/"vfi.jsonl").write_text(json.dumps(row)+"\n")
    qx = np.linspace(12, width-13, 4)
    qy = np.linspace(12, height-13, 4)
    yy, xx = np.meshgrid(qy, qx, indexing="ij")
    q = np.stack((xx.ravel(), yy.ravel()), -1).astype(np.float32)
    tracks = np.repeat(q[None], frames, 0)
    tracks[..., 0] += np.arange(frames)[:, None]
    queries = np.concatenate((np.zeros((len(q), 1), np.float32), q), 1)
    track_file = output/"tracks.npz"
    np.savez_compressed(track_file, x=x, y=y, t=t, p=p, node_times=times, queries=queries,
                        tracks=tracks, valid=np.ones(tracks.shape[:2], np.float32),
                        visibility=np.ones(tracks.shape[:2], np.float32), image0=texture)
    (output/"tracks.jsonl").write_text(json.dumps({"file": str(track_file)})+"\n")
    # Dense endpoint flow pretraining/evaluation example.
    flow = np.zeros((2, height, width), np.float32)
    flow[0] = frames-1
    np.savez_compressed(output/"flow_gt.npz", flow=flow, valid=np.ones((1, height, width), np.float32))
    flow_row = {**row, "flow_gt": str(output/"flow_gt.npz")}
    (output/"flow.jsonl").write_text(json.dumps(flow_row)+"\n")
    (output/"DATA_NOTICE.txt").write_text("RGB uses analytic translation; events are synthetic random wiring input, NOT ESIM output. Not for performance claims.\n")
    print(json.dumps({"vfi": str(output/"vfi.jsonl"), "tracker": str(output/"tracks.jsonl"), "flow": str(output/"flow.jsonl")}))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="demo_data")
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--width", type=int, default=64)
    args = p.parse_args()
    create_demo(**vars(args))
