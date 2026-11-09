"""Optional supervised DOT warm-up; this extra stage is NOT specified by the paper."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import torch
import torch.nn.functional as F
from tt.cli import common
from tt.config import load_config, save_config
from tt.checkpoint import seed_all, save_checkpoint, resume_checkpoint
from tt.data.dataset import VfiDataset, StatefulOrder
from tt.data.flow import load_flow_gt
from tt.models.global_opt import FlowRefiner
from tt.losses import masked_mean
from tt.geometry import pixel_grid

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    common(p)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--resume')
    p.add_argument('--coarse', choices=['zeros', 'file', 'noisy_gt'], default='zeros')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config, args.set, bins=args.bins)
    cfg['training']['coarse_initialization'] = args.coarse
    seed_all(cfg.get('experiment', {}).get('seed', 0))
    rc = dict(cfg['refiner'])
    if args.resume: rc.update(checkpoint=None, allow_random_init=True)
    net = FlowRefiner(rc).to(args.device).train()
    ds = VfiDataset(args.manifest, cfg.get('data', {}))
    order = StatefulOrder(len(ds), cfg.get('experiment', {}).get('seed', 0))
    tc = cfg['training']
    optimizer = torch.optim.Adam(net.parameters(), lr=tc.get('lr', 1e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, tc['steps'], eta_min=tc.get('min_lr', 1e-6))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output/'config.yaml')
    start = 0
    if args.resume:
        saved = resume_checkpoint(args.resume, net, optimizer, scheduler)
        if saved['config']['training'].get('coarse_initialization', args.coarse) != args.coarse:
            raise ValueError('Coarse initialization mode changed on resume')
        order.load_state_dict(saved['sampler']); start = saved['step']
    for step in range(start, tc['steps']):
        index = order.next()
        sample = ds.load(index, training=False)
        label = load_flow_gt(ds.resolve(ds.rows[index]['flow_gt']))
        I0, I1 = sample['I0'].to(args.device), sample['I1'].to(args.device)
        gt, valid = label['flow'].to(args.device), label['valid'].to(args.device)
        H, W = I0.shape[-2:]
        ch, cw = min(H, tc['crop_hw'][0]), min(W, tc['crop_hw'][1])
        y, x = int(order.rng.integers(H-ch+1)), int(order.rng.integers(W-cw+1))
        sl = (..., slice(y, y+ch), slice(x, x+cw))
        I0, I1, gt, valid = I0[sl], I1[sl], gt[sl], valid[sl]
        xy = pixel_grid(1, ch, cw, gt.device)+gt
        valid = valid*((xy[:, :1] >= 0) & (xy[:, :1] <= cw-1) & (xy[:, 1:] >= 0) & (xy[:, 1:] <= ch-1))
        if args.coarse == 'file':
            if label['coarse'] is None: raise ValueError('coarse_flow missing in NPZ')
            coarse = label['coarse'].to(args.device)[sl]
        elif args.coarse == 'noisy_gt': coarse = gt.detach()+torch.randn_like(gt)*3
        else: coarse = torch.zeros_like(gt)
        prior = torch.full_like(valid, .5)
        optimizer.zero_grad(set_to_none=True)
        pred, alpha, _ = net(I0, I1, coarse, prior)
        loss = masked_mean((pred-gt).abs(), valid)
        if label['visibility'] is not None:
            vis = label['visibility'].to(args.device)[sl]
            loss = loss+masked_mean(F.binary_cross_entropy(alpha.clamp(1e-6, 1-1e-6), vis.clamp(0, 1), reduction='none'), (vis >= 0).float())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), tc.get('grad_clip', 1.))
        if not torch.isfinite(loss) or not torch.isfinite(norm): raise FloatingPointError('Nonfinite supervised update')
        optimizer.step(); scheduler.step()
        print(json.dumps({'step': step+1, 'loss': loss.item(), 'valid': valid.mean().item(), 'coarse_mode': args.coarse}), flush=True)
        if (step+1) % tc.get('save_every', 1000) == 0 or step+1 == tc['steps']:
            save_checkpoint(output/'last.pth', net, optimizer, scheduler, step+1, cfg, order.state_dict())
            torch.save(net.net.state_dict(), output/'refiner_weights.pth')
