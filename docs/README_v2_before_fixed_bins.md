# TimeTracker v2：完整独立复现工程

本项目实现上传的 `TimeTracker_Reproduction_Guide_v2.md` 中明确给出的 P0、P1-mix、P1 交叉代理基线。
包含可运行的模型、事件处理、区域分割、训练、断点续训、任意时刻推理、VFI/光流/点跟踪评测、数据转换与测试。
它不是论文作者的官方实现，也没有经过完整数据集训练；不宣称达到论文指标。

## 1. 先看实现范围

| 部分 | 实现情况 |
|---|---|
| ETAP + DOT | 相关源文件已随项目提供，保留许可证；需要单独下载预训练权重 |
| 交叉代理 P1 | 单侧 warp、停止代理梯度、代理有效性、alpha 先验、双向共享精化器 |
| 无效代理处理 | 相关前屏蔽目标特征，更新及最终落点再门控；不能只降低 alpha |
| P0/P1-mix 消融 | `endpoint_time`、`endpoint_arclength`、`query_mix_proxy` |
| 三态支持 | unknown / tracked / static_prior；源域类型与目标域占比分开 |
| 事件表示 | 物理时间窗口体素；兼容 ETAP 的混合密度堆栈与事件副本 |
| 几何 | 可微纯 PyTorch sum-splat、流反转、覆盖、越界、前后向置信度 |
| Refine-Net | 三次降采样 U-Net；19 通道主输入和 10 通道掩码分支 |
| 跟踪器从头训练 | 自写相邻 patch 多尺度相关 + 时空 Transformer；精确结构为自定，不能冒充作者网络 |
| 一致性训练 | 冻结 RAFT 教师；predicted stop-gradient、GT pseudo、可微三种模式 |
| 低显存相关 | `local_torch` 无扩展按需查询；已与全对相关数值和梯度对照 |
| CUDA 相关扩展 | 附 RAFT `alt_cuda_corr` 源码；此环境无 CUDA，未编译验证 |
| 数据 | GoPro/BS-ERGB 风格序列索引、NPZ/H5 原始事件、MultiFlow 转跟踪标注、规范化 NPZ 接口 |
| 研究扩展 P2/GMA/仿射传播 | 文档列为后续研究，没有定义唯一结构，不纳入已实现基线 |

阅读 `docs/IMPLEMENTATION_REVIEW.md`，其中列出对 v2 中过于绝对的判断及工程细节所做的修正。

## 2. 安装

建议使用独立 Python 3.10+ 环境。先按本机 CUDA 安装 PyTorch 2.4 或更高版本，再安装项目：

```bash
python -m pip install -e '.[dev]'
```

本次实际验证环境：Python 3.12、PyTorch 2.6.0+cpu。GPU/CUDA 扩展和完整训练指标未在此环境验证。

如果只想检查流程，CPU 即可。所有命令均在项目根目录执行。

## 3. 不下载权重，先跑完整流程

```bash
python scripts/make_demo.py --output demo_data
python -m pytest tests -q

python scripts/train.py --config configs/smoke.yaml \
  --manifest demo_data/vfi.jsonl --output runs/smoke --device cpu

python scripts/evaluate.py --config configs/smoke.yaml \
  --manifest demo_data/vfi.jsonl --checkpoint runs/smoke/last.pth \
  --output runs/smoke_eval --device cpu --save

python scripts/infer.py --config configs/smoke.yaml \
  --manifest demo_data/vfi.jsonl --checkpoint runs/smoke/last.pth \
  --times 0 0.25 0.5 0.75 1 --output runs/smoke_infer --device cpu
```

`smoke.yaml` 显式使用随机初始化网络，仅检查流程。demo 的 RGB 是解析平移，事件是随机构造的接线输入，**不是 ESIM 数据**，不用于性能结论。

## 4. 下载实际实验权重

```bash
python -m pip install gdown
python scripts/download_weights.py --models etap dot
```

开启 Lflow 时还需要官方 RAFT 的 `raft-things.pth`。获取入口见 `checkpoints/README.md`。
如果暂不使用教师，选择 `configs/no_flow.yaml`。缺少权重时程序会明确报错，不会悄悄使用随机权重训练。

DOT 使用 `movi_f_raft_patch_4_alpha.pth`，不将 `cvo_raft_patch_8.pth` 当作同一个模型。

## 5. 准备 GoPro / BS-ERGB

数据必须提供两帧之间的**原始事件**。已聚合的 `128×H×W` 体素不能无损恢复 ETAP 堆栈。
假设每个序列包含 `images/`、`events/`、`timestamps.txt`：

- `timestamps.txt`：每张 RGB 图像一个真实时间戳。
- `events/`：严格 N-1 个事件文件，文件 i 对应图像 i 到 i+1；否则自行提供显式 manifest。
- 也可以使用单个 `events.npz` 或 H5 保存整段序列，指定 `--event-file`。

### GoPro 示例

以下例子假设输入 RGB 为 240 FPS、原始事件 t 为微秒、p 为 0/1；请按实际数据修改参数。

```bash
python scripts/index_data.py --root /data/GoPro/train \
  --image-dir images --event-dir events --fps 240 --skips 7 15 \
  --event-time-unit us --polarity zero_one --output data/gopro_train.jsonl

python scripts/index_data.py --root /data/GoPro/test \
  --image-dir images --event-dir events --fps 240 --skips 7 15 \
  --event-time-unit us --polarity zero_one --output data/gopro_test.jsonl
```

若有 `timestamps.txt`，优先读取它；`--fps` 只在该文件不存在时使用。`--image-dir sharp` 等可适配不同目录名。

### BS-ERGB 示例

```bash
python scripts/index_data.py --root /data/BSERGB/TRAIN \
  --timestamp-unit us --event-time-unit us --polarity zero_one \
  --skips 1 3 --output data/bsergb_train.jsonl

python scripts/index_data.py --root /data/BSERGB/TEST \
  --timestamp-unit us --event-time-unit us --polarity zero_one \
  --skips 1 3 --output data/bsergb_test.jsonl
```

上面的单位和坐标比例均需对照原文件确认。如果原始 x、y 使用 32 倍坐标编码，显式添加 `--coordinate-scale 0.03125`；像素坐标则保持默认 1。程序不会自动猜测这种比例。

若每个事件文件的时间从零开始，添加 `--event-timestamp-mode relative_per_interval`。默认认为事件时间与 RGB 时间戳处于同一序列时间轴。无法确认时先检查一条 manifest，不要直接开始长时间训练。

数据格式、键名映射、DSEC 与点轨迹格式详见 `docs/DATA_FORMAT.md`。

## 6. 实际 VFI 训练与断点续训

先使用无教师配置确认数据和重建收敛，再独立开启 Lflow 对照。

```bash
python scripts/train.py --config configs/no_flow.yaml \
  --manifest data/gopro_train.jsonl --output runs/gopro_no_teacher --device cuda

python scripts/train.py --config configs/v2.yaml \
  --manifest data/gopro_train.jsonl --output runs/gopro_full --device cuda

python scripts/train.py --config configs/v2.yaml \
  --manifest data/gopro_train.jsonl --output runs/gopro_full --device cuda \
  --resume runs/gopro_full/last.pth
```

`last.pth` 包含模型、优化器、scheduler、AMP scaler、随机数及数据采样状态。
使用同步读取和微批次累积，避免 worker 预取破坏续训采样一致性。`training.batch_size` 为每次更新的区间数，各区间依次前向/反向；每个区间内部仍为 B=1，不需要填充变长查询点。

改变结构、事件表示或精化模式后应新建实验。完整 checkpoint 可以在初始预训练文件不在原路径时直接恢复，参数来自 checkpoint。

CPU 上已验证中断恢复后模型参数与不中断训练逐元素一致。CUDA scatter_add 可能非确定，GPU 不承诺逐位相同。

只暂停当前运行但保留原 scheduler 总步数，可用：

```bash
python scripts/train.py --config configs/smoke.yaml \
  --manifest demo_data/vfi.jsonl --output runs/pause_demo --device cpu \
  --set training.steps=3 --set training.stop_after_steps=1

python scripts/train.py --config configs/smoke.yaml \
  --manifest demo_data/vfi.jsonl --output runs/pause_demo --device cpu \
  --resume runs/pause_demo/last.pth --set training.steps=3
```

修改总训练步数与单纯断点续训不同；scheduler 的已保存状态会保留原计划。正式训练先固定步数，再使用上述暂停方式。

## 7. 实际评测与保存预测

```bash
python scripts/evaluate.py --config configs/real_bsergb.yaml \
  --manifest data/bsergb_test.jsonl --checkpoint runs/gopro_full/last.pth \
  --output eval/bsergb --device cuda --save
```

输出包括 `metrics.json`、`per_frame.jsonl` 及每个目标的 `pred.png`、`fused.png`、`coarse_fused.png`、代理图和 `diagnostics.npz`。
诊断文件包含流、alpha、覆盖、三态支持、掩码、区域标签、查询点、轨迹和时间节点。

PSNR 为 RGB [0,1]、预测 clamp 后按帧计算；SSIM 为 valid Gaussian 11×11、sigma=1.5。分别报告按帧平均和按序列平均。
没有自动 resize、自动裁边或默默改变评测区域。与旧实验比较时先对齐指标协议。

## 8. 全分辨率推理与显存

```bash
python scripts/estimate_memory.py --height 720 --width 1280 --stride 4

python scripts/evaluate.py --config configs/v2.yaml \
  --manifest data/gopro_test.jsonl --checkpoint runs/gopro_full/last.pth \
  --output eval/gopro_full --device cuda --set refiner.corr_impl=local_torch
```

`local_torch` 直接采样目标特征并与源特征做点积，不创建 N² 全对矩阵。训练中支持分块 checkpoint，推理无需扩展；默认 chunk=256 可调整。
它与全对相关在本项目测试中的前向数值和梯度一致，但不是整体显存恒定算法，编码器和输出仍随分辨率增长。

可选编译官方 CUDA 查询扩展：

```bash
cd extensions/alt_cuda_corr
python -m pip install --no-build-isolation .
```

然后设 `refiner.corr_impl=alternate`。需要本机匹配的 CUDA 开发环境；本次只验证纯 PyTorch 后端。没有编译扩展时明确报错，可改回 `local_torch`。

未实现自动重叠 tile，因为它会改变匹配范围和区域跟踪上下文；当前以完整图像按需相关为默认低显存方案。

## 9. P0/P1 消融命令

在相同数据、初始化和训练预算下，分别启动新目录：

```bash
python scripts/train.py --config configs/no_flow.yaml --manifest data/gopro_train.jsonl \
  --output runs/p0_time --set motion.refinement_mode=endpoint_time

python scripts/train.py --config configs/no_flow.yaml --manifest data/gopro_train.jsonl \
  --output runs/p0_arc --set motion.refinement_mode=endpoint_arclength

python scripts/train.py --config configs/no_flow.yaml --manifest data/gopro_train.jsonl \
  --output runs/p1_mix --set motion.refinement_mode=query_mix_proxy

python scripts/train.py --config configs/no_flow.yaml --manifest data/gopro_train.jsonl \
  --output runs/p1_cross --set motion.refinement_mode=query_cross_proxy
```

其他可重复覆盖：`refiner.num_iter=4`、`tracker.event_density_per_px=0.75`、`training.target_pair_gap_frames=1` 或 4、`synthesis.enabled=false`。

`motion.refinement_mode=none` 可只看粗流融合。在这种模式且关闭 synthesis 时没有可学习重建路径，适合评测，不用来训练。

## 10. 从头训练跟踪器

`native` 是根据文档补全的具体结构：事件与图像编码器、四尺度相邻 patch all-pairs、局部相关压缩、坐标/相对位置/可见性 token、时空 Transformer、重叠滑窗更新。
它不是 ETAP 权重兼容架构，不能直接加载 CoTracker/ETAP 权重。

先用小样例检查：

```bash
python scripts/train.py --stage tracker --config configs/smoke_tracker.yaml \
  --manifest demo_data/tracks.jsonl --output runs/tracker_smoke --device cpu
```

实际训练使用按 `docs/DATA_FORMAT.md` 准备的标注：

```bash
python scripts/train.py --stage tracker --config configs/tracker_native.yaml \
  --manifest data/kubric_tracks.jsonl --output runs/native_tracker --device cuda
```

输出可直接用于后续 VFI 的 `tracker_weights.pth`。

```bash
python scripts/train.py --config configs/native_vfi_no_flow.yaml \
  --manifest data/gopro_train.jsonl --output runs/native_vfi --device cuda
```

MultiFlow 固定参考累计流转换：

```bash
python scripts/export_multiflow_tracks.py --root /data/MultiFlow/train \
  --output data/multiflow_tracks --flow-every-ms 10 --crop 256 256 --queries 128
```

转换器在固定源位置查询每一张累计流，不把它们积分累加。没有真实可见性标签时不生成可见性 GT，因此该数据上的 BCE 关闭。
ETAP 微调可改用 `configs/tracker_etap.yaml`，保留它的十通道表示、窗口和权重结构。

## 11. 可选光流监督预热和独立评估

```bash
python scripts/train_flow.py --config configs/v2.yaml --manifest data/flow_train.jsonl \
  --output runs/flow_warmup --coarse file

python scripts/eval_flow.py --config configs/v2.yaml --manifest data/flow_test.jsonl \
  --checkpoint runs/gopro_full/last.pth --output eval/flow.json

python scripts/eval_tracker.py --config configs/tracker_native.yaml \
  --manifest data/tracking_test.jsonl --weights runs/native_tracker/tracker_weights.pth \
  --output eval/tracking.json
```

光流监督预热是额外训练阶段；`--coarse file` 从标签 NPZ 读取真实轨迹初始化，`zeros` 从零初始化，`noisy_gt` 仅用于诊断优化能力，不作为公平基线。
光流有效像素不是遮挡标签；只有真实提供 `visibility` 时才训练 alpha BCE。

点跟踪指标基于规范化 NPZ 标注，按 256×256 阈值坐标计算 AJ/delta_avg/OA。它不自动下载或修改 TAP-Vid 的 first/strided 协议；需在预处理时固定 query 和 valid 帧集合。

## 12. 重要说明

- 预训练权重与数据集不包含在源码包中，下载和路径均显式配置。
- 实际数据尚未完成训练，随机初始化 smoke 的指标不能用于评价论文或模型能力。
- 原始第三方许可证在 `tt/vendor/`，来源和本地文件校验见 `THIRD_PARTY_MANIFEST.json`。
- 主干对应关系、修正依据和未验证项见 `docs/IMPLEMENTATION_REVIEW.md` 与 `docs/VALIDATION.md`。
- 所有替代设计均在文档中标注，不将交叉代理、native tracker 或训练预热归为论文已公开的真实实现。
