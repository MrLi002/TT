# 数据输入契约（固定 bins 版）

当前事件转换以 `FIXED_BINS.md` 为准。完整区间先转换为 `[bins,H,W]`，不使用事件数堆栈或 5ms 选窗。

## 1. VFI manifest（JSONL）

每行代表一个完整端点区间。路径可以是绝对路径，或相对于 manifest 所在目录的路径。

```json
{
  "id": "scene_s7_000000",
  "sequence": "scene",
  "image0": "scene/images/000000.png",
  "image1": "scene/images/000008.png",
  "t0": 0.0,
  "t1": 0.0333333333333333,
  "gap_frames": 8,
  "events": ["scene/events/000000.npz", "scene/events/000001.npz"],
  "event_options": {
    "polarity": "zero_one",
    "time_unit": "us",
    "coordinate_scale": 1.0,
    "timestamp_mode": "absolute"
  },
  "targets": [
    {"path": "scene/images/000001.png", "time": 0.0041666666666667, "frame_index": 1},
    {"path": "scene/images/000003.png", "time": 0.0125, "frame_index": 3}
  ]
}
```

示例中 events 列表只是展示格式，实际必须完整覆盖区间，不要遗漏事件文件。
`events` 也可以是一个整段序列事件文件路径。`t0/t1/targets.time` 的单位始终是秒。
raw events 可以使用其他时间单位，由 `event_options.time_unit` 显式转换。

训练默认优先采样两张相距 g 帧的中间真值。若中间帧不足，允许端点加中间帧，确保至少一张中间帧；不会仅训练两个已知端点。
不同 gap 的实际采样规则见 `VfiDataset.choose_targets`。

如每个原始事件文件都从 t=0 开始，配置 `timestamp_mode=relative_per_interval`，并增加与事件文件逐一对应的 `event_interval_starts`（秒）。
如果 RGB 和事件有固定时间差，配置 `time_offset_s`，表示加到原始事件秒时间上的偏移。
先用 float64 对齐绝对时间，再减去区间起点，避免大时间戳进入 float32 后损失精度。

默认键为 x/y/t/p。其他字段名通过 `event_options.keys` 映射，例如：

```json
{"keys": {"x":"events/x","y":"events/y","t":"events/t","p":"events/p"}}
```

NPZ 与 H5 均支持；manifest 中的键只指定实际存在的字段。原始 x/y 必须已经对齐当前 RGB 图像，程序不会猜测相机标定。

## 2. 原始事件

四个一维数组长度一致，时间可排序，坐标可为小数：

| 字段 | 含义 |
|---|---|
| x、y | 图像像素坐标；原编码比例通过 coordinate_scale 指定 |
| t | 秒、毫秒、微秒或纳秒；按 time_unit 转换 |
| p | 显式声明 zero_one 或 signed；不能依据某个片段的 unique 值猜测 |

内部统一为 signed polarity；坐标/时间保留 float64，体素输出 float32。t/p 与 timestamp/polarity 名称均支持。
完整区间体素按 bins 生成，跟踪器的 channels 表示相邻时间体素上下文宽度。
原始流与目标体素的时间方向不同：不能把已有 `events[skip,2,128,H,W]` 直接当作本项目的时间序列。

## 3. 规范点跟踪标注（每条 clip 一个 NPZ）

manifest 每行：`{"file":"clips/clip000.npz"}`。
NPZ 字段：

| 字段 | 形状/约定 |
|---|---|
| image0 | `[H,W,3]` RGB float32 [0,1]；H/W 为 4 的倍数，至少 64 |
| x/y/t/p | 原始事件，t 为秒，按时间升序，p 为 signed |
| node_times | `[J]` 严格升序 GT 标注秒时间；与 tracks 对应，不要求 J 等于 bins |
| queries | `[K,3]`，time_index,x,y；每个查询有真实像素位置 |
| tracks | `[J,K,2]`，同一物理点的 x,y 真值坐标 |
| valid | `[J,K]` 坐标真值是否适用；建议明确提供 |
| visibility | 可选 `[J,K]`，1 可见、0 遮挡、-1 无标注 |

缺少 visibility 时完全关闭该数据上的 BCE，不把 out-of-bounds 当作所有遮挡真值。
跟踪监督的坐标 valid 与可见性 valid 是不同掩码。

`node_times` 保留有真值对应的实际时刻，MultiFlow 转换采用实际可用 GT 时刻。
输入另行生成 bins 个中心时间；训练/评测按 GT 时刻插值预测，不插值生成虚假 GT。
query 的第一列仍是 GT 时刻索引，加载器将其映射到体素中心索引。首帧 query 总能对齐；非首帧 query 不对齐时会报错，需选择对齐的 bins 或使用 first-frame query 协议。

TAP-Vid 需要先固定 first/strided query、帧下采样和评估有效帧集合，然后转到此格式。
本项目不会在不知道原始 pickle 格式和时刻约定时自动猜测或加载不可信 pickle。

## 4. MultiFlow

脚本 `export_multiflow_tracks.py` 对接 BFlow 发布结构：

- `sample/events/events.h5`
- `sample/images/0400000.png`
- `sample/flow/0410000.h5` 等，H5 字段 `flow` 为 HWC 或 CHW。

源参考时刻为 400000 us，多张流表示该固定参考到各目标时刻的累计位移：
`P(q,t)=q+F_ref_to_t(q)`，绝不逐时刻累加这些累计流。
坐标采样始终在同一 q；crop 后调整 q 的空间原点，位移数值不变。

无原生可见性标注时不生成 visibility。GT flow 的有限值标记仅用于位置损失。

## 5. 光流预热与 DSEC 评估

在普通 VFI 行中增加 `flow_gt` 路径。可以不提供中间 targets，写 `"targets": []`。

NPZ 标签至少含：

- `flow`：`[2,H,W]` 或 `[H,W,2]`，单位为全分辨率像素。
- `valid`：`[H,W]` 或 `[1,H,W]`，GT 有效位置。
- `visibility`：可选，源域目标时刻可见性，-1 代表无标注。
- `coarse_flow`：可选，用于监督预热的真实轨迹初始化；不能用 GT 本身代替而不声明。

DSEC 的 GT PNG 使用 uint16 RGB 的 u/v/valid 约定，按 `(encoded-32768)/128` 解码位移。
DSEC 原始 RGB 与事件未必天然同分辨率、同标定；必须先提供已对齐图像。不要把任意 RGB resize 当作正确标定。
本项目的 `eval_flow.py` 是明确数据契约上的端点流评估，没有伪装成完整官方 DSEC 提交工具。

## 6. ESIM 与合成输入

```bash
python scripts/generate_esim.py --images /data/upsampled_sequence \
  --timestamps /data/upsampled_sequence/timestamps_seconds.txt \
  --output /data/sequence/events.npz --threshold 0.2
```

需要独立安装 rpg_vid2e 的 esim_torch 及 CUDA 扩展。输出 t 为纳秒，p 为 signed，请在 manifest 中对应声明。
脚本逐帧推进 ESIM 状态，避免一次把完整序列压入 GPU。

上采样方式/倍数由输入数据准备环节决定，元信息中如实记录；未安装 ESIM 时不会悄悄生成其他类型的事件。
合成基准可用完整高帧率真值序列生成事件，但推理只输入协议允许的端点图像与事件。
不同模型比较时使用相同事件文件。

### 大 H5 文件

VFI 加载器根据所需原始时间范围在有序的一维 H5 时间字段上二分索引，只读取对应区间的事件字段。
H5 必须按时间升序；NPZ 受压缩格式限制会先读取文件数组再筛选，因此长序列建议 H5 或按相邻图像区间预切分。
时间边界采用 float64 与一个 ULP 的保护，以免微秒转秒时把恰好在起始帧的事件丢掉。
