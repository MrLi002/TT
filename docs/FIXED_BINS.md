# 固定 bins 事件输入：本次修改说明

## 1. 参考文件与实现范围

本次对照的主仓库为 https://github.com/uzh-rpg/rpg_timelens 。实际文件名：

- [timelens/common/event.py](https://github.com/uzh-rpg/rpg_timelens/blob/main/timelens/common/event.py)，blob SHA `70f0500952abe7eb9860a63d94df7a02d4ded040`。
- [timelens/common/representation.py](https://github.com/uzh-rpg/rpg_timelens/blob/main/timelens/common/representation.py)，blob SHA `50f558a2506a7c9d5af53d352850512341345c33`。

第二个文件不是 `event_representation.py`。项目参考其事件字段、signed polarity、明确的区间元信息、时间反转和三线性体素累积，使用独立实现；未把整个上游文件复制进发行包。

## 2. bins 的唯一定义

对完整端点区间 [t0,t1]，构建：

\[
V\in\mathbb R^{B\times H\times W},\quad B=\texttt{tracker.bins}.
\]

事件时间映射到：

\[
\tilde t_i=\frac{t_i-t_0}{t_1-t_0}(B-1).
\]

在时间和空间的相邻网格点上累积：

\[
V(k,y,x)\mathrel{+}=p_i
\max(0,1-|k-\tilde t_i|)
\max(0,1-|x-x_i|)
\max(0,1-|y-y_i|).
\]

一条事件最多贡献到 2×2×2 个网格位置。这是 TimeLens 的时间体素插值，并非把每条事件硬分配到一个互斥箱。

时间网格为 `linspace(t0,t1,B)`，因此共有 B 个中心节点、B-1 个中心间隔。中心间距是 `(t1-t0)/(B-1)`，不是固定 5 ms。GoPro 7skip 间隔约 33.33 ms，B=128 时中心间距约 0.2625 ms。

不再启用 `target_node_dt_s`、`context_dt_s`、`num_events` 或事件密度选窗。配置仍出现这些旧字段会报错，防止无声忽略。

## 3. 三个参数不要混淆

| 参数 | 含义 | 默认 |
|---|---|---|
| `tracker.bins` | 整个帧间隔的体素通道/跟踪节点数 | 128 |
| `tracker.channels` | 每个跟踪节点读取的相邻体素上下文通道数 | ETAP 10，native 5 |
| `synthesis.event_bins` | Refine-Net 左右子区间各自的体素通道数 | 5 |

现有 tracker 接口需要 `[batch,S,C,H,W]`。先构建唯一的 `[B,H,W]` 体素，再为每个中心节点取 C 个相邻通道，越界补零，得到 `[1,B,C,H,W]`。

这一步只是网络输入的邻域组织，没有重新按事件数或时间窗分箱：

- `channels=1`：每个时间节点直接输入对应的一张体素切片。
- `channels=5`：偏移 [-2,-1,0,1,2]，当前 bin 位于通道 2。
- `channels=10`：偏移 [-5,-4,-3,-2,-1,0,1,2,3,4]，当前 bin 位于通道 5。

保留 ETAP 的 10 通道编码器结构，不能据此认为其旧混合密度权重已适配新输入。改变 channels 会改变第一层参数形状，改变 bins 不改变这一层形状。

## 4. 默认原始累积，不额外归一化

TimeLens 的 `to_voxel_grid` 返回 signed polarity 累积值，没有执行非零均值方差归一化。因此本版本默认：

```yaml
tracker:
  event_representation: voxel_bins
  bins: 128
  channels: 10
  voxel_normalize: false
synthesis:
  event_bins: 5
  voxel_normalize: false
```

`voxel_normalize: true` 作为显式实验选项保留，默认关闭。单事件、单时间戳、空事件区间都有定义好的输出；时间归一化使用真实帧边界，不用首末事件推断帧间隔，避免稀疏事件被拉伸到整个区间。

## 5. 事件读取

- 读取完整帧间隔的原始 NPZ/H5 事件，再做上述转换。
- 默认字段为 x/y/t/p；同时兼容 TimeLens 保存代码中的 timestamp/polarity 名称，优先使用 t/p，显式 keys 映射仍优先。
- 兼容一维和 `[N,1]` 字段，展平后处理。
- 原始极性 `{0,1}` 按 `2*p-1` 转换；已经为 `{-1,+1}` 的数据必须声明 signed，避免二次变换。
- 保留 float64 坐标和时间的可用精度，转入体素后输出 float32。
- 按声明的 s/ms/us/ns 转换时间，不自动猜单位。
- 多文件先合并为同一时间轴，按时间排序，再截取区间；相对分片时间用 manifest 的 interval starts 还原。
- H5 有序时间字段继续采用二分读取，避免读取整段长序列。

上游 `save_events` 与 `load_events` 的字段名并不完全一致，本项目兼容两种字段名。也不依赖已弃用的 `np.bool`/`np.int`。

## 6. 反向与目标时刻分割

反向分支反转原始事件时间并取反极性，再独立构建同样 B 通道体素。在本项目原时间区间的约定下，`t'=t0+t1-t`；TimeLens 的 reverse 会把起点重新置零。两者归一化后的时间顺序等价。

Refine-Net 在目标 t 使用左 `[t0,t)` 和右 `[t,t1]` 事件，调用 `split_at` 通过一个索引切开，保证恰好位于 t 的事件只属于右侧，不重复计入两张体素。

`voxel_grid` 提供 `remapping_maps=[2,H,W]` 的显式接口，索引使用整数源坐标；整个模型所用事件与 RGB 仍应预先保持同一坐标系，不能只对体素做标定映射而让 SARS 查询点留在另一个坐标系。

## 7. 跟踪输入时刻与标注时刻分开

跟踪输入始终使用 B 个体素中心时刻。点轨迹 NPZ 中 `node_times` 保留原字段名，但现在明确表示 GT 标注时刻 J；J 不需要等于 B。

- 训练：将每窗、每轮预测插值到该窗范围内的真实 GT 时刻，计算位置/可见性损失。
- 评测：先把最终预测插值到 GT 时刻，再计算指标。
- VFI：按用户目标物理时刻查询连续轨迹。
- 不将不存在的 GT 插值成“真实标签”，也不拿 bin 索引直接索引 RGB 真值。

主线查询点均从首帧发出，所以查询时间为 bin 0。若使用非首帧查询，查询位置的真实时刻必须与某个体素中心对齐；不对齐时明确报错，避免悄悄把查询点时间四舍五入。可选与该 query 时间对齐的 bins，或使用 first-frame query 协议。

## 8. 权重兼容与训练顺序

新时间体素与旧 ETAP 混合密度表示不同。默认 VFI 配置使用 `runs/etap_voxel/tracker_weights.pth`，而不是直接把原始 ETAP 权重当作已经适配的模型。

1. `tracker_etap.yaml`：从原始 ETAP 权重初始化，使用新体素及真实点轨迹标注微调，输出上述路径。
2. `v2.yaml`：冻结已适配的 tracker，训练 DOT + Refine-Net。
3. 或使用 `tracker_native.yaml` 从头训练 native tracker，再用 `native_vfi*.yaml`。

旧版完整 VFI checkpoint 的输入表示元信息不匹配时会被拒绝。单独加载形状相同的原始 tracker state_dict 只是初始化，不证明输入分布相同。

改变 bins 后结构可以运行，但物理节点间隔和上下文跨度改变，应重新验证精度。断点续训要求 bins 与原配置一致；修改 bins 后应开新实验。

## 9. 命令

只检查事件体素，不加载任何模型权重：

```bash
python scripts/inspect_events.py --config configs/v2.yaml \
  --manifest data/gopro_train.jsonl --index 0 --bins 128 \
  --output diagnostics/events_128.npz
```

导出包含 `voxel[128,H,W]`、`reverse_voxel[128,H,W]`、`bin_times[128]`。

训练/推理使用：

```bash
python scripts/train.py --config configs/smoke.yaml --manifest demo_data/vfi.jsonl \
  --output runs/smoke16 --bins 16 --device cpu

python scripts/infer.py --config configs/smoke.yaml --manifest demo_data/vfi.jsonl \
  --checkpoint runs/smoke16/last.pth --times 0.25 0.5 0.75 \
  --output eval/smoke32 --bins 32 --device cpu
```

`--bins` 覆盖 `tracker.bins`，也可使用 `--set tracker.bins=128`。它不修改 Refine-Net 的 `synthesis.event_bins`。

bins、context channels 和分辨率共同影响内存。先在裁剪和较小 bins 上验证流程，再评估全分辨率资源需求。

## 10. 参考数值验证

已实际执行上游 `representation.py` 的函数，并对相同事件及明确区间边界比较输出。bins=1/2/5/16/32/128 的代表样例最大绝对误差均为 0。

数值样例保存在 `tests/fixtures/timelens_voxel_golden.npz`，来源与结果见 `timelens_reference_validation.json`；发行包不依赖在线 GitHub 才能运行这些回归测试。
