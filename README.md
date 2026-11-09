# TimeTracker：固定 bins 时间体素完整工程（0.3.0）

本次按要求修改事件读取与体素转换，参考 TimeLens 的
[event.py](https://github.com/uzh-rpg/rpg_timelens/blob/main/timelens/common/event.py) 和
[representation.py](https://github.com/uzh-rpg/rpg_timelens/blob/main/timelens/common/representation.py)。

**完整帧间隔按指定 bins 构建 `[bins,H,W]` 体素，不再按 5 ms 或最近 N 个事件构造输入。**
P0、P1-mix、P1 交叉代理、训练/续训、推理和评测均保留。
本项目是独立复现，不是论文官方代码，没有完成真实数据全量训练。

## 1. 先看事件输入

```yaml
tracker:
  event_representation: voxel_bins
  bins: 128                  # 整个端点区间的体素数/跟踪节点数
  channels: 10               # 每个节点读取相邻体素的上下文宽度；不是总箱数
  voxel_normalize: false     # 默认与 TimeLens raw 累积一致
synthesis:
  event_bins: 5              # 左/右重建子区间各自的体素通道数
  voxel_normalize: false
```

- 时间映射 `tau=(t-t0)*(bins-1)/(t1-t0)`，对时间/空间相邻八个网格点累积极性。
- 128 个中心对应 127 个中心间隔；时间步长随实际帧间隔变化。
- 原始体素为 `[bins,H,W]`，跟踪器输入将其组织成 `[1,bins,channels,H,W]`，相邻上下文越界补零。
- 原始极性显式指定为 zero_one 或 signed；NPZ 支持 t/p 和 timestamp/polarity 名称。
- GT 标注时刻和体素节点分开，按物理时间插值预测，不伪造中间 GT。

详细设计、与上游的数值对照、边界归属和兼容性见 **`docs/FIXED_BINS.md`**。
`docs/README_v2_before_fixed_bins.md` 及原复现指南是历史说明；当前运行以本 README、配置与代码为准。

## 2. 安装与测试

建议 Python 3.10+，先按本机 CUDA 安装 PyTorch 2.4+，再执行：

```bash
python -m pip install -e '.[dev]'
python -m pytest tests -q
```

本次验证环境为 Python 3.12、PyTorch 2.6.0+cpu。CUDA 扩展、GPU 显存和完整论文指标未在此环境验证。

## 3. CPU 完整流程：无需下载权重

```bash
python scripts/make_demo.py --output demo_data

python scripts/inspect_events.py --config configs/smoke.yaml \
  --manifest demo_data/vfi.jsonl --bins 128 --output demo_data/voxels128.npz

python scripts/train.py --config configs/smoke.yaml \
  --manifest demo_data/vfi.jsonl --output runs/smoke --bins 16 --device cpu

python scripts/evaluate.py --config configs/smoke.yaml \
  --manifest demo_data/vfi.jsonl --checkpoint runs/smoke/last.pth \
  --output eval/smoke --bins 16 --device cpu --save

python scripts/infer.py --config configs/smoke.yaml \
  --manifest demo_data/vfi.jsonl --checkpoint runs/smoke/last.pth \
  --times 0 0.25 0.5 0.75 1 --output eval/any_time --bins 32 --device cpu
```

`inspect_events.py` 不加载模型，直接导出实际 `[bins,H,W]` 输入、反向体素和物理中心时间。
`--bins N` 覆盖配置中的 `tracker.bins`，训练/评测/推理均支持。
改变 bins 不改变网络参数形状，但影响时间采样，应验证精度；恢复训练不能更改 bins。

smoke 配置明确使用随机初始化；demo 事件是随机接线输入，不能用它的指标评价论文能力。

## 4. 数据读取与索引

每个序列可以包含 `images/`、`events/`、`timestamps.txt`，或者一个完整 `events.npz/H5`。
相邻事件文件必须明确对应图像 i 到 i+1，共 N-1 个；不符合此布局时使用显式 JSONL manifest。

GoPro 示例（按实际数据修改单位）：

```bash
python scripts/index_data.py --root /data/GoPro/train \
  --image-dir images --event-dir events --fps 240 --skips 7 15 \
  --event-time-unit us --polarity zero_one --output data/gopro_train.jsonl
```

BS-ERGB 示例：

```bash
python scripts/index_data.py --root /data/BSERGB/TRAIN \
  --timestamp-unit us --event-time-unit us --polarity zero_one \
  --skips 1 3 --output data/bsergb_train.jsonl
```

- 如果 x/y 为 32 倍坐标编码，显式加 `--coordinate-scale 0.03125`；像素坐标保持 1。
- 事件片段时间每段从零开始时加 `--event-timestamp-mode relative_per_interval`。
- 整序列事件文件使用 `--event-file events.npz`，不能与相对分片时间混用。
- 有 timestamps 文件时优先使用它；fps 仅作为缺失时的回退。
- NPZ/H5 键可显式映射，H5 继续分时读取。默认不自动推断时间单位或相机标定。

具体格式见 `docs/DATA_FORMAT.md`。已经聚合的体素并不等同原始事件；当前读取路径以原始事件文件为输入。

## 5. ETAP：先适配时间体素，再训练 VFI

官方 ETAP 权重使用混合密度堆栈，新输入为相邻时间体素。虽然 10 通道参数结构可以严格加载，输入分布不同，需要微调。
默认 `v2.yaml` 使用已经适配的 `runs/etap_voxel/tracker_weights.pth`，不会把原始权重冒充为已适配模型。

先下载初始化权重：

```bash
python -m pip install gdown
python scripts/download_weights.py --models etap dot
```

使用带真实点轨迹的规范 NPZ 数据（格式见 DATA_FORMAT）适配：

```bash
python scripts/train.py --stage tracker --config configs/tracker_etap.yaml \
  --manifest data/kubric_tracks.jsonl --output runs/etap_voxel --bins 128 --device cuda
```

输出 `tracker_weights.pth` 后，先跑无教师 VFI 训练：

```bash
python scripts/train.py --config configs/no_flow.yaml --manifest data/gopro_train.jsonl \
  --output runs/gopro_no_teacher --bins 128 --device cuda
```

开启完整 Lflow 需要官方 `raft-things.pth`（入口见 checkpoints/README.md）：

```bash
python scripts/train.py --config configs/v2.yaml --manifest data/gopro_train.jsonl \
  --output runs/gopro_full --bins 128 --device cuda
```

`unadapted_etap_init.yaml` 只用于原始 ETAP 权重在新输入上的结构/初始化诊断，不代表已经完成适配。
DOT 仍使用 `movi_f_raft_patch_4_alpha.pth`。原始预训练文件可单独下载，缺失时不会自动改用随机权重。

## 6. Native 跟踪器路线

```bash
python scripts/train.py --stage tracker --config configs/smoke_tracker.yaml \
  --manifest demo_data/tracks.jsonl --output runs/tracker_smoke --bins 16 --device cpu

python scripts/train.py --stage tracker --config configs/tracker_native.yaml \
  --manifest data/kubric_tracks.jsonl --output runs/native_tracker --bins 128 --device cuda

python scripts/train.py --config configs/native_vfi_no_flow.yaml \
  --manifest data/gopro_train.jsonl --output runs/native_vfi --bins 128 --device cuda
```

Native 网络是本项目补全的相邻 patch 相关 + 时空 Transformer，不声称等同作者真实结构。
输入采用 5 个相邻体素上下文通道；训练/推理应匹配同样的 channels。

MultiFlow 转换：

```bash
python scripts/export_multiflow_tracks.py --root /data/MultiFlow/train \
  --output data/multiflow_tracks --flow-every-ms 10 --crop 256 256 --queries 128
```

固定参考流直接采样为轨迹，不逐帧累加。GT 原始时刻与配置 bins 不必相同，训练损失在真实 GT 时刻采样预测；没有真实可见性标签时不生成 BCE 标签。

## 7. 断点续训与兼容性

```bash
python scripts/train.py --config configs/v2.yaml --manifest data/gopro_train.jsonl \
  --output runs/gopro_full --resume runs/gopro_full/last.pth --bins 128 --device cuda
```

checkpoint 包含模型、优化器、scheduler、AMP scaler、随机数与采样状态。
`training.batch_size` 通过依次处理区间进行梯度累积，每个区间内部 B=1，避免填充不同数量的查询点。

旧的 5ms/混合密度完整 VFI checkpoint 与新输入不同，会被明确拒绝。只加载形状相同的裸 tracker 权重也只是初始化，需要适配。
已有完整新 checkpoint 时，不再要求初始化权重文件仍在原路径。

CPU 连续 3 步与训练 1 步后恢复到 3 步的参数逐元素一致已验证；CUDA scatter 可能非确定，不外推逐位保证。
暂停但保留 scheduler 原总步数可用 `--set training.stop_after_steps=1`；恢复时移除这个覆盖。

## 8. 评测、消融和显存

```bash
python scripts/evaluate.py --config configs/real_bsergb.yaml \
  --manifest data/bsergb_test.jsonl --checkpoint runs/gopro_full/last.pth \
  --output eval/bsergb --bins 128 --device cuda --save
```

输出预测、粗/精化融合、代理图及 NPZ 诊断，包括三态支持、覆盖、流、掩码、查询点与物理节点时间。
PSNR/SSIM 协议、未完成项目和实际测试结果见 `docs/VALIDATION.md`。

P0/P1 消融通过 `--set motion.refinement_mode=...` 选择：

- `none`：粗流融合。
- `endpoint_time` / `endpoint_arclength`：P0 两种分摊。
- `query_mix_proxy`：P1-mix。
- `query_cross_proxy`：默认 P1 交叉代理。

全分辨率可使用 `--set refiner.corr_impl=local_torch`，避免 DOT 的 N² 相关矩阵。
固定 bins 增大时，跟踪输入和特征也会增大；按实际显存选择 bins/context/分辨率。低显存 DOT 相关不等于整个跟踪器显存恒定。
CUDA alternate 扩展源码在 `extensions/alt_cuda_corr`，此环境未编译；默认不依赖它。

独立工具仍保留：

```bash
python scripts/train_flow.py --config configs/v2.yaml --manifest data/flow_train.jsonl \
  --output runs/flow_warmup --coarse file
python scripts/eval_flow.py --config configs/v2.yaml --manifest data/flow_test.jsonl \
  --checkpoint runs/gopro_full/last.pth --output eval/flow.json
python scripts/eval_tracker.py --config configs/tracker_native.yaml \
  --manifest data/tracking_test.jsonl --weights runs/native_tracker/tracker_weights.pth \
  --bins 128 --output eval/tracking.json
```

## 9. 资料与范围

- `docs/FIXED_BINS.md`：本次修改的精确数据语义和 TimeLens 数值对照。
- `docs/DATA_FORMAT.md`：原始事件、manifest 和 GT 标注格式。
- `docs/IMPLEMENTATION_REVIEW.md`：P1/三态支持等原设计的审阅修正。
- `docs/VALIDATION.md`：本版实际运行验证，历史结果与当前结果分开。
- `THIRD_PARTY_NOTICES.md` / `THIRD_PARTY_MANIFEST.json`：源代码与算法参考来源。

P2、GMA 和仿射传播仍为独立研究方向，未被暗中混入本次基线。预训练权重和实际数据集不在源码包中。
