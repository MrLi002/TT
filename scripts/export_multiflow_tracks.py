"""Convert fixed-reference MultiFlow GT to canonical tracking NPZ. No invented visibility labels."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import h5py
import numpy as np
import torch
from tt.data.events import load_events
from tt.data.dataset import read_rgb
from tt.geometry import sample_at

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, help='MultiFlow train/ or val/ containing sample folders')
    p.add_argument('--output', required=True)
    p.add_argument('--flow-every-ms', type=int, default=10)
    p.add_argument('--queries', type=int, default=128)
    p.add_argument('--crop', type=int, nargs=2, default=[256, 256])
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if args.flow_every_ms <= 0 or args.flow_every_ms % 10: raise ValueError('GT sampling must be a positive multiple of 10 ms')
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    for directory in sorted(Path(args.root).iterdir()):
        if not (directory/'events/events.h5').exists(): continue
        image = read_rgb(directory/'images/0400000.png')
        H, W = image.shape[:2]
        h, w = min(H, args.crop[0]), min(W, args.crop[1])
        if min(h, w) < 64 or h % 4 or w % 4: raise ValueError('Choose a crop divisible by four, >=64')
        top, left = int(rng.integers(H-h+1)), int(rng.integers(W-w+1))
        events = load_events(directory/'events/events.h5', polarity='zero_one', time_unit='us')
        events = events.slice(.4, np.nextafter(.9, np.inf)).crop(top, left, h, w)
        events.t -= .4
        q = np.stack((rng.uniform(0, w-1, args.queries), rng.uniform(0, h-1, args.queries)), -1).astype(np.float32)
        source = torch.from_numpy(q+np.array([left, top], np.float32)).T[None, :, :, None]
        coordinates, times, valid = [q], [0.], [np.ones(args.queries, np.float32)]
        for flow_path in sorted((directory/'flow').glob('*.h5')):
            timestamp = int(flow_path.stem)
            if timestamp <= 400000 or (timestamp-400000) % (args.flow_every_ms*1000): continue
            with h5py.File(flow_path, 'r') as f: flow = np.asarray(f['flow'], np.float32)
            if flow.shape[-1] == 2: flow = np.moveaxis(flow, -1, 0)
            finite = np.isfinite(flow).all(0)
            sampled, inside = sample_at(torch.from_numpy(np.nan_to_num(flow))[None], source)
            fv, _ = sample_at(torch.from_numpy(finite.astype(np.float32))[None, None], source)
            coordinates.append(q+sampled[0, :, :, 0].T.numpy())
            times.append(timestamp*1e-6-.4)
            valid.append(((inside*fv)[0, 0, :, 0] > .99).numpy().astype(np.float32))
        if len(times) < 2: continue
        path = output/f'{directory.name}.npz'
        np.savez_compressed(path, x=events.x, y=events.y, t=events.t, p=events.p, node_times=np.array(times),
                            queries=np.concatenate((np.zeros((len(q), 1), np.float32), q), 1),
                            tracks=np.stack(coordinates), valid=np.stack(valid), image0=image[top:top+h, left:left+w])
        rows.append({'file': str(path), 'reference_time_us': 400000, 'visibility': 'not_provided'})
    (output/'tracks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print('converted clips:', len(rows))
