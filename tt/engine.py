from pathlib import Path
import copy
import json
import math
import hashlib
import torch
from tt.checkpoint import seed_all, save_checkpoint, resume_checkpoint
from tt.config import save_config
from tt.data.dataset import VfiDataset, StatefulOrder
from tt.data.tracks import TrackDataset
from tt.models.timetracker import TimeTracker
from tt.models.tracker import Tracker
from tt.models.teacher import FlowTeacher
from tt.losses import reconstruction_loss, interval_consistency, track_loss
from tt.metrics import image_metrics
from tt.io import save_diagnostics


def build_model(cfg, checkpoint=None):
    build = copy.deepcopy(cfg)
    if checkpoint:
        # Full model already contains tracker and DOT weights: do not require their initial download files again.
        for key in ("tracker", "refiner"):
            build[key]["checkpoint"] = None
            build[key]["allow_random_init"] = True
    model = TimeTracker(build)
    model.cfg = cfg
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "config" in state:
            previous = state["config"].get("tracker", {})
            current = cfg["tracker"]
            for key, default in (("event_representation", "mixed_density_stack"), ("voxel_normalize", True), ("channels", 10)):
                if previous.get(key, default) != current.get(key, default):
                    raise ValueError(f"Checkpoint event input changed ({key}); adapt the tracker explicitly, do not load an old full-model checkpoint as the new frontend")
        model.load_state_dict(state.get("model", state), strict=True)
        model.tracker.weight_report = {"source": "full_checkpoint", "checkpoint": str(checkpoint)}
        model.refiner.weight_report = {"source": "full_checkpoint", "checkpoint": str(checkpoint)}
    return model


def train_vfi(cfg, manifest, output, device, resume=None):
    seed_all(cfg.get("experiment", {}).get("seed", 0))
    train_cfg = cfg["training"]
    cfg["manifest_sha256"] = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    dataset = VfiDataset(manifest, {**train_cfg, "events": cfg.get("data", {}).get("events", {})})
    order = StatefulOrder(len(dataset), cfg.get("experiment", {}).get("seed", 0))
    model = build_model(cfg, checkpoint=resume).to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=train_cfg.get("lr", 1e-4))
    steps = int(train_cfg.get("steps", 200000))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps, 1), eta_min=train_cfg.get("min_lr", 1e-6))
    amp = bool(train_cfg.get("amp", False) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    teacher = None
    if train_cfg.get("flow_weight_target", .8) > 0:
        teacher = FlowTeacher(cfg.get("teacher", {})).to(device)
    start = 0
    if resume:
        # Compare computational semantics; resuming into a different total step budget is allowed and logged.
        raw = torch.load(resume, map_location="cpu", weights_only=False)
        for key in ("tracker", "refiner", "motion", "synthesis", "fusion"):
            if raw["config"].get(key) != cfg.get(key): raise ValueError(f"Resume config changed: {key}; start a new experiment")
        if raw["config"].get("manifest_sha256", cfg["manifest_sha256"]) != cfg["manifest_sha256"]:
            raise ValueError("Manifest changed on resume")
        ignored = {"steps", "stop_after_steps", "save_every", "log_every", "diagnostics_every"}
        before = {k: v for k, v in raw["config"]["training"].items() if k not in ignored}
        after = {k: v for k, v in cfg["training"].items() if k not in ignored}
        if before != after: raise ValueError("Training/loss configuration changed; start a new experiment")
        data = resume_checkpoint(resume, model, optimizer, scheduler, scaler)
        order.load_state_dict(data["sampler"])
        start = data["step"]
    save_config(cfg, output/"config.yaml")
    (output/"run_metadata.json").write_text(json.dumps({"manifest": str(Path(manifest).resolve()), "torch": torch.__version__,
        "device": str(device), "cuda_scatter_nondeterministic": device.type == "cuda",
        "resume": str(resume) if resume else None, "tracker_weights": model.tracker.weight_report,
        "refiner_weights": model.refiner.weight_report}, indent=2))
    stop = train_cfg.get("stop_after_steps")
    end = min(steps, int(stop)) if stop is not None else steps
    for step in range(start, end):
        optimizer.zero_grad(set_to_none=True)
        logs = {"rec": 0., "flow": 0., "flow_valid": 0.}
        batch = train_cfg.get("batch_size", 1)
        warm = train_cfg.get("flow_warmup_steps", 0)
        ramp = train_cfg.get("flow_ramp_steps", 0)
        scale = 0. if step < warm else (min(1., (step-warm+1)/ramp) if ramp else 1.)
        flow_weight = train_cfg.get("flow_weight_target", .8)*scale
        for _ in range(batch):
            sample = dataset.load(order.next(), order.rng, training=True)
            targets = [v.to(device) for v in sample["targets"]]
            with torch.amp.autocast(device.type, enabled=amp):
                outputs, state = model(sample["I0"].to(device), sample["I1"].to(device), sample["events"],
                                       sample["t0"], sample["t1"], sample["times"])
                rec = reconstruction_loss(outputs, targets)
            flow = rec*0
            valid_ratio = rec.detach()*0
            if teacher is not None and flow_weight > 0:
                mode = train_cfg.get("consistency_mode", "predicted_stop_gradient")
                teacher_inputs = targets if mode == "gt_pseudo" else [outputs[0]["pred"], outputs[1]["pred"]]
                if mode in ("gt_pseudo", "predicted_stop_gradient"):
                    with torch.no_grad(): teacher_flow = teacher(teacher_inputs[0].detach().float(), teacher_inputs[1].detach().float())
                elif mode == "differentiable":
                    teacher_flow = teacher(teacher_inputs[0].float(), teacher_inputs[1].float())
                else: raise ValueError(f"Unknown consistency mode: {mode}")
                teacher_valid = None
                if train_cfg.get("teacher_forward_backward", False):
                    from tt.models.fusion import fb_confidence
                    with torch.no_grad():
                        reverse = teacher(teacher_inputs[1].detach().float(), teacher_inputs[0].detach().float())
                        teacher_valid = (fb_confidence(teacher_flow.detach(), reverse, cfg.get("fusion", {})) > .5).float()
                flow, valid_ratio = interval_consistency(outputs[0], outputs[1], teacher_flow, teacher_valid,
                                                         tuple(train_cfg.get("consistency_sources", [0, 1])))
            loss = (train_cfg.get("reconstruction_weight", 1.)*rec+flow_weight*flow)/batch
            if not torch.isfinite(loss): raise FloatingPointError(f"Non-finite loss in sample {sample['id']}")
            scaler.scale(loss).backward()
            logs["rec"] += rec.item()/batch
            logs["flow"] += flow.item()/batch
            logs["flow_valid"] += valid_ratio.item()/batch
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(params, train_cfg.get("grad_clip", 1.))
        if not torch.isfinite(grad): raise FloatingPointError("Non-finite gradient; checkpoint not advanced")
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        record = {"step": step+1, "epoch": order.epoch, "lr": scheduler.get_last_lr()[0],
                  "flow_weight": flow_weight, "grad_norm": float(grad), **logs}
        with (output/"train.jsonl").open("a") as stream: stream.write(json.dumps(record)+"\n")
        if (step+1) % train_cfg.get("log_every", 10) == 0 or step == start: print(json.dumps(record), flush=True)
        if (step+1) % train_cfg.get("save_every", 1000) == 0 or step+1 == end:
            save_checkpoint(output/"last.pth", model, optimizer, scheduler, step+1, cfg, order.state_dict(), scaler)
        if (step+1) % train_cfg.get("diagnostics_every", 1000) == 0:
            save_diagnostics(outputs[0], state, output/"diagnostics"/f"step{step+1:07d}")
    return model


def train_tracker(cfg, manifest, output, device, resume=None):
    seed_all(cfg.get("experiment", {}).get("seed", 0))
    build = copy.deepcopy(cfg["tracker"])
    build["freeze"] = False
    if resume: build.update(checkpoint=None, allow_random_init=True)
    model = Tracker(build).to(device).train()
    dataset = TrackDataset(manifest, build)
    order = StatefulOrder(len(dataset), cfg.get("experiment", {}).get("seed", 0))
    tc = cfg["training"]
    steps = tc.get("steps", 200000)
    optimizer = torch.optim.Adam(model.parameters(), lr=tc.get("lr", 5e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps, 1), eta_min=tc.get("min_lr", 1e-6))
    start = 0
    if resume:
        state = resume_checkpoint(resume, model.model, optimizer, scheduler)
        if state["config"]["tracker"] != cfg["tracker"]: raise ValueError("Tracker config changed on resume")
        order.load_state_dict(state["sampler"])
        start = state["step"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output/"config.yaml")
    stop = tc.get("stop_after_steps")
    end = min(steps, int(stop)) if stop is not None else steps
    for step in range(start, end):
        batch = dataset.load(order.next(), device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch["video"], batch["queries"], batch["image"], training=True)
        pos, vis = track_loss(pred, batch["gt"], batch["valid"], batch["vis"], batch["vis_valid"],
                              prediction_times=batch["prediction_times"], gt_times=batch["gt_times"])
        loss = pos+tc.get("visibility_weight", 1.)*vis
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip", 1.))
        if not torch.isfinite(loss) or not torch.isfinite(grad): raise FloatingPointError("Non-finite tracking training")
        optimizer.step()
        scheduler.step()
        record = {"step": step+1, "position": pos.item(), "visibility": vis.item(), "grad_norm": float(grad)}
        with (output/"train.jsonl").open("a") as stream: stream.write(json.dumps(record)+"\n")
        if (step+1) % tc.get("log_every", 10) == 0 or step == start: print(json.dumps(record), flush=True)
        if (step+1) % tc.get("save_every", 1000) == 0 or step+1 == end:
            save_checkpoint(output/"last.pth", model.model, optimizer, scheduler, step+1, cfg, order.state_dict())
            torch.save(model.model.state_dict(), output/"tracker_weights.pth")
    return model


def evaluate_vfi(model, dataset, output, device, max_samples=None, save=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    records = []
    count = min(len(dataset), max_samples) if max_samples else len(dataset)
    with torch.inference_mode():
        for i in range(count):
            sample = dataset.load(i, training=False)
            outputs, state = model(sample["I0"].to(device), sample["I1"].to(device), sample["events"],
                                   sample["t0"], sample["t1"], sample["times"])
            for j, (prediction, target) in enumerate(zip(outputs, sample["targets"])):
                gt = target.to(device)
                record = {"sample": sample["id"], "sequence": sample["sequence"], "time": sample["times"][j]}
                for name in ("pred", "fused", "coarse_fused"):
                    record.update({f"{name}_{k}": v for k, v in image_metrics(prediction[name], gt).items()})
                records.append(record)
                if save: save_diagnostics(prediction, state, output/f"sample_{i:06d}"/f"target_{j:03d}")
            print(f"evaluated {i+1}/{count}", flush=True)
    keys = [k for k in records[0] if k.endswith(("psnr", "ssim"))] if records else []
    frame_mean = {k: sum(r[k] for r in records)/len(records) for k in keys}
    sequences = sorted({r["sequence"] for r in records})
    scene_means = {s: {k: sum(r[k] for r in records if r["sequence"] == s)/sum(r["sequence"] == s for r in records)
                       for k in keys} for s in sequences}
    scene_mean = {k: sum(m[k] for m in scene_means.values())/len(scene_means) for k in keys} if sequences else {}
    report = {"frames": len(records), "frame_mean": frame_mean, "sequence_mean": scene_mean, "sequences": scene_means,
              "protocol": "RGB [0,1], prediction clamp, PSNR per frame, SSIM valid Gaussian11 sigma1.5"}
    (output/"metrics.json").write_text(json.dumps(report, indent=2))
    (output/"per_frame.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    print(json.dumps(report, indent=2), flush=True)
    return report
