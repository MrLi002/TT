from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import torch
from tt.cli import common
from tt.config import load_config
from tt.engine import build_model
from tt.data.dataset import VfiDataset
from tt.data.flow import load_flow_gt
from tt.metrics import flow_metrics

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Endpoint flow evaluation with an explicit labeled-flow manifest')
    common(p)
    p.add_argument('--manifest', required=True)
    p.add_argument('--checkpoint')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config, args.set, bins=args.bins)
    model = build_model(cfg, args.checkpoint).to(args.device).eval()
    dataset = VfiDataset(args.manifest, cfg.get('data', {}))
    rows = []
    with torch.inference_mode():
        for i, meta in enumerate(dataset.rows):
            sample = dataset.load(i, training=False)
            label = load_flow_gt(dataset.resolve(meta['flow_gt']))
            state = model.prepare(sample['I0'].to(args.device), sample['I1'].to(args.device), sample['events'], sample['t0'], sample['t1'])
            endpoint = model._endpoint_refinements(state)['f01']
            H, W = state.original_hw
            pred = endpoint[..., :H, :W]
            metric = flow_metrics(pred, label['flow'].to(args.device), label['valid'].to(args.device))
            rows.append({'sample': sample['id'], **metric})
    count = sum(r['valid_pixels'] for r in rows)
    result = {'epe_pixel_mean': sum(r['epe']*r['valid_pixels'] for r in rows if r['epe'] is not None)/max(count, 1),
              'valid_pixels': count, 'samples': rows, 'note': 'Endpoint refinement; no claim of DSEC-finetuned benchmark accuracy'}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
