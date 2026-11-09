# TimeTracker 复现指南：修订与工程实施版（v2）

> **目标论文**：Haoyue Liu et al., *TimeTracker: Event-based Continuous Point Tracking for Video Frame Interpolation with Non-linear Motion*, CVPR 2025。[论文页面](https://arxiv.org/abs/2505.03116)
>
> **修订日期**：2026-11-08（v2）。本文基于所提供的论文正文、补充材料和原复现指南。核对过关键源码的仓库：ETAP、DOT、CoTracker v1、E-RAFT、BFlow、RAFT、softmax-splatting。
>
> **文档定位**：给出可执行、可诊断的独立复现方案。论文未公开的关键连接采用显式假设补全；本文不将这些假设、替换模块或工程默认值描述成作者的真实实现，也不保证达到原论文指标。

## 阅读约定与本次修订

| 标记 | 含义 |
|---|---|
| **【论文】** | 正文明确给出的结构、公式或训练设置 |
| **【补充】** | 补充材料明确给出的信息 |
| **【源码】** | 本次已核对的开源实现行为；只代表该仓库 |
| **【推断】** | 从图示、文字或引用推测，尚未获得作者确认 |
| **【自定】** | 本文补全的可执行实现，需要消融验证 |
| **【待确认】** | 现有材料无法确定，暂不作事实判断 |

**v2 修订重点**（在 v1 基础上）：

1. **P1 改为交叉代理。** 用双向混合代理图像精化时，来自同侧图像的成分会让精化器"自我确认"粗流。v2 改为用对侧代理精化，并说明 P1 本质上是双向一致性约束，不是目标时刻的独立观测。另外新增 P2（目标时刻事件证据）作为研究方向。见 §10.3、§10.5。
2. **DOT 显存估算。** 补充 stride 4 全对相关体在全分辨率推理时的显存估算，给出 alt_cuda_corr 与分块方案。见 §4.4。
3. **ETAP 堆栈标定。** 补充混合密度堆栈的通道语义，`num_events` 改为按事件密度标定。另注明其极性原地修改的问题。见 §5.2、§6.4。
4. **支持区域三态。** 拆分为 tracked / static_prior / unknown，无事件区域不再与"未知"混同。见 §3.1、§9.2、§11.3、§12.1。
5. **L_flow 采样间距。** 成对采样增加间距消融，并给出调用次数估算。见 §13.6。
6. **合成事件公平性表述。** 改写 §5.1 的相关措辞，使其与标准合成基准协议一致。
7. **补回链接与许可。** 补回各仓库的 License 和预训练权重直链。见 §4.1、§20.3。
8. **新增反例与消融。** 精化迭代次数 4/10 对照；新增"两个分支同错"反例；消融矩阵与症状表同步更新。见 §17.3、§18。

**v1 修订重点**：

1. 更正 DOT 普通光流估计权重与轨迹引导精化权重的用途。
2. 将端点残差分摊降为简化基线，增加可独立修正目标时刻的实验方案。
3. 分离事件表示时间、轨迹节点时间、RGB 真值时间和目标查询时间。
4. 统一光流方向、空间坐标、极性和掩码语义。
5. 修正 MultiFlow 真值轨迹构造方法。
6. 明确光流一致性损失的训练输入与梯度路径。
7. 补充反转空洞、无查询点、无事件、短序列和变长查询的处理。
8. 将“RAFT 真值上界”改为伪光流参考实验；区分几何正确性检查与性能目标。

## 目录

1. [论文确认了什么，仍缺什么](#1-论文确认了什么仍缺什么)
2. [推荐实现路线与整体数据流](#2-推荐实现路线与整体数据流)
3. [统一张量坐标与时间约定](#3-统一张量坐标与时间约定)
4. [开源模块映射与权重选择](#4-开源模块映射与权重选择)
5. [事件仿真与数据准备](#5-事件仿真与数据准备)
6. [事件表示与时间节点](#6-事件表示与时间节点)
7. [SARS区域分割与查询点](#7-sars区域分割与查询点)
8. [事件点跟踪](#8-事件点跟踪)
9. [轨迹稠密化与任意时刻查询](#9-轨迹稠密化与任意时刻查询)
10. [全局优化与任意时刻精化](#10-全局优化与任意时刻精化)
11. [光流反转与置信度融合](#11-光流反转与置信度融合)
12. [Refine-Net](#12-refine-net)
13. [损失函数与梯度路径](#13-损失函数与梯度路径)
14. [训练流程与最小配置](#14-训练流程与最小配置)
15. [数据集适配](#15-数据集适配)
16. [评测协议与论文参考数字](#16-评测协议与论文参考数字)
17. [开发里程碑与必要检查](#17-开发里程碑与必要检查)
18. [消融计划与问题定位](#18-消融计划与问题定位)
19. [工程组织与实验记录](#19-工程组织与实验记录)
20. [待确认问题与资料链接](#20-待确认问题与资料链接)

---

## 1. 论文确认了什么，仍缺什么

### 1.1 可以作为复现依据的部分

| 部分 | 已知信息 | 来源 |
|---|---|---|
| SARS | 忽略事件极性生成事件帧；形态学闭运算；SLIC 区域与运动掩码相交得到模板 | 正文 §3.2 |
| 查询点 | 在边界图像上使用 SIFT；若该点无事件，选择区域内最近事件位置 | 正文 §3.3 |
| 特征 | 图像与事件使用两个特征提取网络；尺度为 4、8、16、32，降采样使用平均池化 | 正文 §3.3 |
| 点跟踪 | 局部邻域相关、Transformer、坐标与可见性更新、半窗重叠滑动 | 正文 §3.3 |
| 粗流 | 从超像素代表点的连续轨迹构造粗稠密运动 | 正文 §3.3；具体传播方法未展开 |
| 全局优化 | 使用类似 RAFT 的迭代模块，同时优化光流与遮挡；训练时迭代 10 次 | 正文 §3.3、§3.5 |
| 双向运动 | 反转事件流，计算另一方向的运动 | 正文 §3.3 |
| 图像重建 | backward warp、前后向一致性置信度融合、U 形精修网络 | 正文 §3.4 |
| 分割设置 | 7×7 闭运算；SLIC 数量按 H/30 × W/30 设置 | 补充 §1.1—1.2 |
| 时间设置 | 训练 bin 时长 5 ms；相邻 bin 之间线性连接轨迹 | 补充 §1.2 |
| Refine-Net | 2D U 形结构，三层编码器/解码器 | 补充 §1.2 |

### 1.2 需要显式保留的不确定性

1. 每个跟踪节点输入单个时间切片，还是一组具有时间上下文的体素？每组通道数是多少？
2. 图像特征是否直接参与跟踪相关；局部 patch 如何编码进 token？
3. 稀疏轨迹如何传播至每个超像素，及无轨迹区域如何初始化？
4. 全局优化如何输出所有中间时刻的精化运动，而非仅有两个端点之间的光流？
5. 式(5) 中 `coarse/refined` 上标是否存在记号不一致；v(·) 的具体模型及停止梯度策略是什么？
6. 各阶段 batch size、事件仿真参数、真实数据微调设置，以及测试时 bin 自适应规则是什么？

这些问题影响计算图和训练行为。模块名称相似不足以确定答案。

### 1.3 对“开源代码拼装”的正确理解

CoTracker/ETAP 可参考跟踪器；DOT 可参考轨迹初始化精化；GMA 可作为全局传播的候选。论文没有明确指定“ETAP + DOT + GMA”这一组合。本文使用它们是为了减少工程工作量。

---

## 2. 推荐实现路线与整体数据流

### 2.1 分开维护两条路线

| 路线 | 跟踪器 | 精化方式 | 用途 |
|---|---|---|---|
| **P0：简化原型** | ETAP 预训练权重 | 端点精化，修正量按时间或弧长分摊 | 先验证数据、坐标、反转和融合；不能代表完整的非线性轨迹精化 |
| **P1：交叉代理精化**（默认实验） | 先沿用 ETAP，再考虑按原文重建跟踪器 | 用对侧图像的粗 warp 结果作为目标时刻代理，分别精化两个方向 | 显式施加双向一致性；属于自定实现 |
| P1-mix：混合代理（对照） | 同 P1 | 用两侧融合后的代理图像精化 | 只作对照，用来测量同侧成分带来的"自我确认"效应 |
| **P2：目标时刻事件证据**（研究） | 同 P1 | 在精化或损失中引入 t 附近的事件 | 唯一能提供目标时刻独立观测的路线；属于新方法设计，不并入复现基线 |

跟踪器替换和精化器替换应当是两个独立配置轴。P1 并不等于已经还原作者方法。更贴近原文的跟踪器需要按 §8.2 另行实现和验证。

**P1 能修正什么、不能修正什么**：它把一个分支的目标时刻运动拉向另一个分支的估计。两个分支存在分歧时，P1 能修正；两个分支犯同一种错误时，P1 修正不了。例如节点过稀，两侧都只是弦线近似。真正独立的目标时刻信息只来自事件，见 §10.5。

### 2.2 P1 单次目标查询的数据流

```mermaid
flowchart TD
    A["边界图像与事件"] --> B["SARS 与双向点跟踪"]
    B --> C["区域轨迹与粗流查询 F0t、F1t"]
    C --> D["粗流反转 Ft0、Ft1"]
    D --> E0["代理 J0 = warp(I0, Ft0)"]
    D --> E1["代理 J1 = warp(I1, Ft1)"]
    E1 --> F0["精化 F0t：(I0, J1)"]
    E0 --> F1["精化 F1t：(I1, J0)"]
    C --> F0
    C --> F1
    F0 --> G["再反转、有效性和置信度融合"]
    F1 --> G
    G --> H["Refine-Net"]
    A --> H
    H --> I["目标时刻图像"]
```

推理只需生成所查询的目标时刻，不依赖真值中间图像。跟踪特征和区域轨迹可以在同一帧间隔内共享。

### 2.3 第一版应避免同时引入的变动

第一版先使用固定事件表示、区域平移稠密化、DOT 原有 update block 和简单三层 U-Net。GMA、仿射传播、双路相关、软区域分配与自适应 bin 留作独立消融。这样能判断性能变化来自哪一个环节。

---

## 3. 统一张量、坐标与时间约定

### 3.1 符号与张量

使用 B 表示 batch size，S 表示时间节点数，C_e 表示每个节点的事件输入通道数，K 表示查询点数。不要同时用 B 表示 batch 和 voxel bins。

| 对象 | 项目内部形状 | 含义 |
|---|---|---|
| I0、I1、It | `[B,3,H,W]` | RGB，float32，范围 [0,1] |
| event_repr | `[B,S,C_e,H,W]` | 与 `node_times` 一一对应的事件表示 |
| node_times | `[B,S]` 或共享 `[S]` | 物理秒；升序 |
| queries | `[B,K,3]` | `(time_index,x,y)`；第一维是节点索引，不是物理秒 |
| query_valid | `[B,K]` | 变长查询点的有效性 |
| tracks | `[B,S,K,2]` | 全分辨率像素位置，顺序为 x、y |
| visibility | `[B,S,K]` | 可见概率，范围 [0,1] |
| labels | `[B,H,W]` | 起始图像上的超像素标签，整数 |
| flow | `[B,2,H,W]` | 全分辨率位移，通道顺序 u、v，单位像素 |
| support_type | `[B,1,H,W]` int8 | 源网格支持类型：0 = unknown，1 = tracked，2 = static_prior，见 §9.2 |
| support_valid | `[B,1,H,W]` | 派生量：`support_type != 0` |
| source_visibility | `[B,1,H,W]` | 源坐标上的目标时刻可见性 |
| target_coverage | `[B,1,H,W]` | splat 后的目标覆盖量 |
| warp_valid | `[B,1,H,W]` | 有覆盖且 backward warp 采样未越界 |
| proxy_valid | `[B,1,H,W]` | 交叉代理图像在目标网格上的有效区域，见 §10.3 |

DOT 使用通道在后的光流；仅在适配器边界转换，不让不同格式在业务代码中混用。

### 3.2 光流方向

定义：

\[
x_b=x_a+F_{a\to b}(x_a).
\]

因此：

\[
\operatorname{warp}(I_b,F_{a\to b})(x_a)
=I_b\bigl(x_a+F_{a\to b}(x_a)\bigr).
\]

`warp(I0,F_t0)` 的输出位于 t 时刻网格，适合重建目标帧。`warp(I0,F_0t)` 一般不具备这个含义。

对于空间变化的运动，不能通过同一像素位置上的简单取负得到反向流：

\[
F_{b\to a}(x_b)=-F_{a\to b}(x_a),\quad x_b=x_a+F_{a\to b}(x_a).
\]

必须同时处理坐标迁移。

### 3.3 时间与反向时间

原始时间为秒，归一化目标时刻：

\[
\theta=(t-t_0)/(t_1-t_0)\in[0,1].
\]

正向分支以 I0 为参考；反向分支以 I1 为参考，并在反转后的时间轴上跟踪。查询同一物理目标 t 时：

\[
\theta_{fwd}=\theta,\qquad \theta_{bwd}=1-\theta.
\]

反向分支的查询点和 SLIC 标签来自 I1，不能直接复用 I0 的标签。

### 3.4 采样约定

- 项目几何工具统一选用一种 `align_corners` 约定；第一版建议使用 `True`【自定】。
- `True` 时，像素转归一化坐标为 `2*x/(W-1)-1`、`2*y/(H-1)-1`。
- 第三方预训练网络保留原有采样约定。若其与项目不同，在适配器中转换并检查，不能直接全局替换。
- resize 光流时，除调整张量空间尺寸，还必须按实际横纵比例缩放位移分量。
- 原图如需 padding，记录左右上下边界。最终指标在去掉 padding 后计算。

---

## 4. 开源模块映射与权重选择

### 4.1 建议依赖

| 模块 | 代码参考 | 复用方式与限制 | License |
|---|---|---|---|
| 事件仿真 | [rpg_vid2e](https://github.com/uzh-rpg/rpg_vid2e) | ESIM 与插帧工具；仿真参数并非论文已公开设置 | GPL-3.0 |
| 体素化 | [E-RAFT VoxelGrid](https://github.com/uzh-rpg/E-RAFT/blob/main/utils/dsec_utils.py) | 参考双线性累积；需包装极性、空输入和时间归一化 | MIT |
| 事件堆栈与跟踪 | [ETAP](https://github.com/tub-rip/ETAP) | 原型首选；保留预训练表示分布与模型结构 | CC BY-NC 4.0 |
| 跟踪器重建 | [CoTracker v1.0](https://github.com/facebookresearch/co-tracker/tree/v1.0) | 参考时空更新；并非逐行对应 TimeTracker | CC BY-NC 4.0 |
| 局部 patch 相关 | [LocoTrack](https://github.com/KU-CVLAB/LocoTrack) | 参考局部相关编码；不要未经适配直接替换 token | Apache-2.0 |
| 稀疏转稠密 | [DOT interpolation](https://github.com/16lemoing/dot/blob/main/dot/models/interpolation.py) | 最近邻传播可作为对照；默认区域传播需自写 | MIT |
| 轨迹初始化精化 | [DOT RAFT](https://github.com/16lemoing/dot/blob/main/dot/models/shelf/raft.py) | 支持 coarse_flow、coarse_alpha；核对 stride 和形状；全对相关体显存见 §4.4 | MIT |
| 低显存相关 | [RAFT alt_cuda_corr](https://github.com/princeton-vl/RAFT/tree/master/alt_cuda_corr) | `AlternateCorrBlock` 按需计算相关；DOT 的 `corr.py` 没有这个实现，需要移植 | BSD-3 |
| 全局注意力候选 | [GMA](https://github.com/zacjiang/GMA) | 自定扩展；第一版不开启 | WTFPL |
| 一致性网络 v | [RAFT](https://github.com/princeton-vl/RAFT) | 采用冻结网络是本文选择；估计结果不是真值 | BSD-3 |
| 反向事件与 U-Net 参考 | [TimeLens](https://github.com/uzh-rpg/rpg_timelens) | 参考反转和编码解码结构 | 仓库根目录无 LICENSE 文件 |
| 光流反转 | [softmax-splatting](https://github.com/sniklaus/softmax-splatting)、[QVI](https://github.com/xuxy09/QVI) | 平均 splat 是几何近似，不解决全部遮挡冲突 | softmax-splatting 的 README 声明仅限学术用途；QVI 仓库无 LICENSE 文件 |
| warp 与一致性 | [ARFlow](https://github.com/lliuz/ARFlow) | 保留明确的坐标约定与越界检查 | MIT |
| MultiFlow 数据 | [BFlow](https://github.com/uzh-rpg/bflow) | 确认固定参考时刻累计位移语义 | Apache-2.0 |
| VFI 数据参考 | [TimeLens-XL](https://github.com/OpenImagingLab/TimeLens-XL)、[CBMNet](https://github.com/intelpro/CBMNet) | 对齐文件组织与指标实现，不直接假定协议完全相同 | 仓库根目录均无 LICENSE 文件 |

以上是功能映射。只有下文明确列出的文件在本次进行了源码核对；不声称已验证所有仓库安装环境、分支和下载链接均可用。

> ⚠️ **许可提示**：ETAP、CoTracker 是 CC BY-NC 4.0（禁止商用）；rpg_vid2e 是 GPL-3.0；softmax-splatting 声明仅限学术用途。没有 LICENSE 文件的仓库，默认不授予再分发权。学术复现可以使用，但涉及商用或公开再分发时，需要逐项替换或取得授权。

### 4.2 DOT 权重的关键修正

【源码】DOT 的 README 将两类权重分开列出：

| 权重 | 官方用途 | 匹配配置 |
|---|---|---|
| `cvo_raft_patch_8.pth` | 光流估计，用于寻找运动边界 | `configs/raft_patch_8.json` |
| `movi_f_raft_patch_4_alpha.pth` | 光流精化，从稀疏点轨迹获得稠密运动 | `configs/raft_patch_4_alpha.json` |

**本项目优先使用第二个作为精化初始化。**

- [轨迹精化权重](https://huggingface.co/16lemoing/dot/resolve/main/movi_f_raft_patch_4_alpha.pth)
- [对应配置](https://github.com/16lemoing/dot/blob/main/configs/raft_patch_4_alpha.json)

该配置为 `patch_size=4`、`num_iter=4`、`refine_alpha=true`，fnet/cnet 均为 instance norm。将迭代次数改成论文的 10 次是实验配置调整；不要同时更改 stride 或 norm 后仍宣称权重完全匹配。

**迭代次数对照**【自定】：这份权重按 4 次迭代训练。RAFT 类更新器在推理时增加迭代次数通常不会发散，但收益没有保证。建议把"4 次（与权重一致）"和"10 次（论文设置）"作为两组对照：先在冻结权重下比较，再在微调后比较。见 §18.1 的 A8。

将 `refine_alpha=false` 的模型直接改为 `true` 会改变网络结构。即使使用 `strict=False`，已有同名参数的形状不匹配也不会自动解决，必须逐项检查 missing/unexpected keys 与 shape。

### 4.3 DOT 适配器契约

【源码】`coarse_flow` 形状为 `[B,H/s,W/s,2]`，单位是特征网格像素；`coarse_alpha` 为 `[B,H/s,W/s]`。推理输出光流为 `[B,H,W,2]`，alpha 为 `[B,H,W]`；训练时还存在迭代维。

适配器至少完成：

1. 从项目的 `[B,2,H,W]` 转换为网络需要的通道顺序。
2. 将初始化流调整到特征分辨率，并将 u、v 分别乘以对应尺寸比例。
3. 将 alpha 调整到特征分辨率，避免精确 0/1 对 logit 初始化产生极端值。
4. 训练和推理输出统一成项目格式；需要逐迭代监督时保留迭代轴。
5. 使用 `[0,1]` RGB 输入 DOT；它在 `encode()` 内自行转换到 `[-1,1]`，不要重复转换。

对于 s=4 且图像尺寸整除 4 的情况，可以平均池化粗流再除以 4。跨运动边界的平均池化会混合运动，应加入最近邻下采样对照。

### 4.4 全对相关体的显存与全分辨率推理

【源码】DOT 的 `dot/models/shelf/raft_utils/corr.py` 只实现了全对 `CorrBlock`。在第 0 层，相关体元素数为 N²，其中 N = (H/s)·(W/s)。RAFT 式金字塔只对目标特征做池化，所以 4 层合计约为 1.33·N²。

| 场景（s=4） | 特征网格 | 第 0 层（fp32） | 4 层合计约 |
|---|---|---|---|
| 训练裁剪 256×256 | 64×64 | ≈ 67 MB | ≈ 90 MB |
| BS-ERGB 970×625 | ≈ 243×157 | ≈ 5.8 GB | ≈ 7.7 GB |
| GoPro 全图 1280×720 | 320×180 | ≈ 13.3 GB | ≈ 17.6 GB |

以上为单次精化调用、batch=1，未计激活和梯度。P1 每个目标时刻要调用精化器 2 次（每个方向 1 次）；训练时 L_flow 采样一对目标，就是 4 次。

全分辨率推理的处理方式，按推荐顺序：

1. **移植 RAFT 的 `alt_cuda_corr`。** 它通过 `AlternateCorrBlock` 按需计算局部相关，不存完整相关体。RAFT README 说明它"稍慢，但显著省显存"。移植时，要逐层核对 DOT 的 `CorrBlock` 采样坐标和半径与它一致。
2. **重叠分块推理。** 块边距至少要大于"最大粗流位移 + 相关半径 × 最粗层步长"。全对相关的全局匹配能力会因此受限，要与整图结果在中等分辨率上做一次对照。
3. **相关体用半精度。** 显存减半，但需检查对亚像素精度的影响。第一轮诊断不开启。

训练使用 256×256 裁剪时，不受此限制。

### 4.5 本次核对的源码指纹

以下为文件 blob SHA，不能替代完整仓库 commit。正式实现还需保存各仓库 `git rev-parse HEAD`。

| 仓库与文件 | 核对到的 blob SHA |
|---|---|
| ETAP `src/model/etap/model.py` | `5d0fb3399e972bb0af00eed118cf7667bcf53833` |
| ETAP `scripts/demo.py` | `b012e10a7f402184196c055ebb39bdc0242da02d` |
| DOT `dot/models/shelf/raft.py` | `1e0cc172bf29bf77b6e0885f702a3efbebcda983` |
| DOT `configs/raft_patch_4_alpha.json` | `13706299bc40b4b73b4c9fc93690bc8cf1fa488e` |
| E-RAFT `utils/dsec_utils.py` | `4589d23091dce573191c87d1f11127ed24d7f04e` |
| BFlow `data/multiflow2d/sample.py` | `a40879d2b13658ec07dca07d456e4bd6c8384b85` |
| CoTracker v1.0 `cotracker/models/core/cotracker/cotracker.py` | `ef1548c9fe25540fbe496651e63a160c2286cf2a` |

---

## 5. 事件仿真与数据准备

### 5.1 ESIM

【论文】TAP-Vid 和 GoPro 等图像数据使用 ESIM 转成事件。【待确认】原论文没有充分公开阈值、不应期、图像上采样方式和生成事件的完整配置。

原型可采用以下默认值【自定】：

```yaml
simulator: esim_torch
contrast_threshold_pos: 0.2
contrast_threshold_neg: 0.2
refractory_period_ns: 0
log_eps: 0.00001
```

【源码】`esim_torch.ESIM` 是 `EventSimulator_torch` 的导出别名。输入为 float32 对数图像和 int64 纳秒时间戳。

```python
import numpy as np
import torch
import esim_torch

# gray_u8: [T,H,W]；timestamps_s: [T]，严格升序。
log_images = np.log(gray_u8.astype(np.float32) / 255.0 + 1e-5)
ts_ns = np.rint(np.asarray(timestamps_s) * 1e9).astype(np.int64)
assert np.all(np.diff(ts_ns) > 0)

sim = esim_torch.ESIM(
    contrast_threshold_neg=0.2,
    contrast_threshold_pos=0.2,
    refractory_period_ns=0,
)
events = sim.forward(
    torch.from_numpy(log_images).cuda(),
    torch.from_numpy(ts_ns).cuda(),
)
# 无事件时可能返回 None；序列之间需创建新仿真器或正确 reset。
```

原始帧率可能不足以准确模拟高速运动。可以先通过 vid2e 的上采样流程提高时间采样密度，但应记录所用模型与倍数。这会影响合成事件分布，应作为复现协议的一部分。

**输入公平性**：
- 合成事件基准的标准协议，是用包含中间帧的完整高帧率序列仿真事件。这是允许的，也是 TimeLens 系列和本论文的做法。
- 但在推理时，模型的输入只能是两张端点帧，加上协议规定区间内的事件；真值中间帧不能以任何其他形式进入推理。
- 各对比模型必须使用同一份事件文件，并在实验记录中写明事件来源和仿真配置。
- 如果事件窗口超出 [t0, t1]（例如 §6.4 的 `sequence_context`），需要单独声明。

### 5.2 极性标准化

项目内部原始事件统一为 signed polarity `{-1,+1}`。从源文件读入后，依据数据格式显式转换；不要在每个模块自行猜测。

| 输入格式 | 转到项目内部 signed polarity |
|---|---|
| `{0,1}` | `p_signed = 2*p - 1` |
| `{-1,+1}` | 原样保留 |
| 单一极性的片段 | 仍依据数据集元信息解释，不用片段内 unique 值猜格式 |

如果调用 E-RAFT 原始 `VoxelGrid`，再转换到它要求的 `{0,1}`，因为该实现内部会执行 `2*p-1`。给它传入 `{-1,+1}` 会错误地得到 `{-3,+1}`。

ETAP 的堆栈构造还要求事件列顺序为 `(y,x,t,p)`；这与常见的 `(x,y,t,p)` 不同。

【源码】ETAP 的 `MixedDensityEventStack` 内部会把 `p==0` 改成 `-1`，所以 `{0,1}` 和 signed 两种极性都能接受。但要注意：
- 它的 `stack_data_bilinear` 和 `stack_data_nearest_neighbor` 是通过视图**原地修改**传入数组的极性列的。
- 因此调用前要传入副本（`events.copy()`），否则缓存中的原始事件会被悄悄改写。

### 5.3 需要记录的预处理信息

每份生成数据保存一个元信息文件：原始 FPS、插帧模型与权重、时间单位、阈值、不应期、灰度转换、像素范围、仿真器版本、事件总数及 train/val/test 清单。生成后检查时间排序、边界坐标和极性统计。

已有 GoPro/v2e 数据可以用于流程调试，但若论文采用 ESIM，应在实验名称中标明数据差异，不能直接把结果视为同协议复现。

---

## 6. 事件表示与时间节点

### 6.1 四种时间必须分开

| 时间 | 示例 | 用途 |
|---|---|---|
| 原始事件时间 | 微秒/纳秒转成秒 | 切分事件 |
| 跟踪节点时间 `tau` | 约每 5 ms 一个节点 | 跟踪与轨迹查询 |
| RGB 真值时间 `image_times` | GoPro 原始约每 4.17 ms | 重建监督 |
| 目标时间 `target_time` | 用户任意指定 | 查询运动并输出图像 |

不得使用同一个整数索引隐式认为它们对齐。

### 6.2 默认节点生成

【补充】训练 bin 时长为 5 ms；【自定】下面采用两端对齐、间隔接近 5 ms 的实现。

```python
import numpy as np

def make_node_times(t0, t1, target_dt=0.005):
    if not t1 > t0 or target_dt <= 0:
        raise ValueError("Invalid interval")
    n_intervals = max(1, int(np.floor((t1 - t0) / target_dt + 0.5)))
    return np.linspace(t0, t1, n_intervals + 1, dtype=np.float64)
```

- GoPro 7skip：端点间隔约 33.33 ms，得到 7 个区间、8 个节点，实际间隔约 4.76 ms。
- GoPro 15skip：端点间隔约 66.67 ms，得到 13 个区间、14 个节点，实际间隔约 5.13 ms。
- 因此这不是严格固定 5 ms。若需要间隔不超过 5 ms，使用 `ceil`，并将两种设置分开记录。
- 测试先保留同一规则；原论文按速度调整 bin 的策略未知，不自行声称已实现该策略。

### 6.3 Voxel 路线：为每个节点定义一个观测窗口

论文没有明确“跟踪节点”和“每组体素通道”的关系。以下为完整的自定方案：

1. 设有 S 个节点 `tau[0:S]`。
2. 每个节点取以该节点为中心、宽度为 `context_dt` 的事件窗口。
3. 将窗口截断到允许观测的事件区间 `[t0,t1]`。
4. 在窗口内构造 `C_e=5` 通道体素，输出 `[S,5,H,W]`。
5. 初始和末端节点也有明确定义的截断窗口，不凭空增加一张表示。

默认 `context_dt=0.005`【自定】。这里“节点间隔”和“窗口内 5 个通道”是两个不同层次；不把两者都称作论文的 5 ms bin。端点窗口截断会造成输入分布差异，需要观察跟踪质量。

建议包装或自写体素化，使用窗口边界归一化时间：

\[
\tilde t_i=(C_e-1)\frac{t_i-a}{b-a}.
\]

按三角核将极性累加到相邻时间通道。空间坐标经增广变为小数时，可以同时采用空间双线性累积。

必须处理：空窗口返回全零；单事件正常累积；`b<=a` 拒绝输入；越界坐标过滤；归一化仅在有效非零元素上进行，元素过少时避免无偏标准差导致 NaN。

E-RAFT 原始实现使用首尾事件时间归一化，并直接访问它们。若要保持上述物理窗口约定，不能不加修改地直接调用。

### 6.4 ETAP 路线：保留预训练堆栈

【源码】官方 demo 使用：

```python
MixedDensityEventStack(
    image_shape=(H, W),
    num_stacks=10,
    interpolation="bilinear",
    channel_overlap=True,
    centered_channels=False,
)
```

每个节点采用此前最近 `num_events` 个事件。官方 demo 在 640×480 下用 60000，这是 demo 设置，不是 TimeTracker 超参数。

**通道语义**【源码】：设实际传入的事件数为 n。第 k 个通道（k=0…9）累积最近 ⌊n/2^k⌋ 个事件；`channel_overlap=True` 时各通道是累积直方图，不做差分。因此：
- 这个表示的时间跨度由**事件数**决定，而不是由时间决定。
- 当可用事件少于 `num_events` 时，所有通道都按实际的 n 二分，整体密度随之下降，偏离预训练分布。

**`num_events` 按事件密度标定**【自定】：ETAP 各配置的事件密度（事件数 ÷ 像素数）差别很大：

| ETAP 配置 | 分辨率 | num_events | 密度（ev/px） |
|---|---|---|---|
| demo / evimo2 | 640×480 | 60 000 | ≈ 0.20 |
| e2d2 | 640×480 | 200 000 | ≈ 0.65 |
| event_kubric | 512×512 | 400 000 | ≈ 1.53 |
| ec | 240×180 | 100 000 | ≈ 2.31 |
| eds | 640×480 | 800 000 | ≈ 2.60 |

建议：
1. 按 `num_events = round(ρ · H · W)` 设定。ESIM 合成数据（GoPro、Kubric）的起点取 ρ≈1.5（与 EventKubric 相同），真实数据（BS-ERGB）的起点取 ρ≈0.2–0.65。在验证集上扫描 {0.5, 1, 2} 倍。
2. 例如 256×256 裁剪、ρ=1.5 时，约为 98 000；不要沿用 demo 的 60000。
3. 每个节点都记录实际的 n 和欠饱和比例（n < num_events 的节点占比）。GoPro 这类短帧间隔，在 `interval_bounded` 下前几个节点通常欠饱和。

**帧间隔起点的处理必须显式选择：**

- `interval_bounded`【原型默认，自定】：只使用 `[t0,t1]` 内事件；第一个节点从 `[t0,min(t0+target_node_dt_s,t1)]` 中取最多 `num_events` 个最近事件，后续节点从 `[t0,tau[k]]` 中取最近事件。这不会读取帧间隔外事件，但初始节点使用前向上下文，其分布偏离 ETAP demo。
- `sequence_context`【可选】：复用序列中 t0 之前的历史事件，接近 ETAP demo；此时模型输入超出仅有帧间事件的设置，需要在评测中声明。

不能以全零第一张堆栈替代正常初始化后，就直接判断跟踪器无效。也不能悄悄读取测试区间外事件。

### 6.5 训练与查询时刻

首先跟踪节点 `tau`，再在相邻节点间插值轨迹，查询真实 RGB 时间或任意目标时间。GoPro 真值图像不需要被强行重采样到 `tau`；对不存在的图像时刻，不编造真值。

---

## 7. SARS：区域分割与查询点

### 7.1 基本过程

【论文/补充】在边界图像上做 SLIC；所有区间事件忽略极性形成计数图；7×7 闭运算；保留与运动掩码相交的超像素。

【自定】计数图先按 `count>0` 二值化，再用连通分量面积过滤孤立噪声。闭运算主要连接间断和填补小孔，单独使用它不保证去除孤立噪点。

### 7.2 SLIC 数量

使用 `max(1, round(H*W/900))`【自定的整数化方式】，compactness 初始取 10【自定】。SLIC 实际输出区域数不一定严格等于期望数。

在 256×256 crop 上约有 73 个初始区域。优先在裁剪后进行 SLIC。若采用全图预计算后裁剪，需要重新处理被切开的区域、查询点覆盖和标签映射，不能只删掉裁剪外的点而保留无支持的大片区域。

### 7.3 查询点选择与回退

每个保留区域按以下顺序选一个点【细节为自定】：

1. 优先选择区域内 SIFT response 最大的点。
2. 如果该点附近没有有效事件，选择同一区域内最近的事件位置。
3. 没有 SIFT 点时，在该区域内选择距区域质心最近的实际像素，再寻找区域内最近事件。
4. 若整个区域没有原始事件，可丢弃该查询或保留为低支持点；需要记录采用哪种策略。

非凸区域的坐标均值可能落在区域外。必须从属于该区域的像素中选实际点，不能直接把均值坐标当作合法区域点。

`event-near-query` 只说明区间内该位置曾有事件，不保证初始时刻有足够事件。应额外记录初始观测窗口内的事件支持。

### 7.4 边界情况

- K=0 时跳过点跟踪，粗流初始化为零。support_type 的取法：运动掩码外标为 static_prior，掩码内标为 unknown（见 §9.2）。随后执行已配置的 RGB 精化或融合回退。掩码内即使没有查询点，也不能假定静止。
- 不同样本 K 不一致时，第一版可使用 batch size 1；扩大 batch 后使用 padding 与 query_valid，并确保 attention 和 loss 都忽略填充点。
- 坐标增广必须同步作用于 RGB、事件、标签、查询点和真值轨迹。
- 正向、反向分支分别在 I0、I1 上生成标签与查询点。

---

## 8. 事件点跟踪

### 8.1 原型：ETAP

```python
from src.model.etap.model import Etap

tracker = Etap(
    num_in_channels=10,
    stride=4,
    window_len=8,
    num_virtual_tracks=64,
)
# 使用与官方 demo 匹配的 state_dict 加载；保留模型原有空间位置编码设置。
# event_repr: [B,S,10,H,W]；queries: [B,K,3]
out = tracker(event_repr, queries, iters=6, is_train=False)
tracks = out["coords_predicted"]
visibility = out["vis_predicted"]
```

【源码】返回坐标为 `[B,S,K,2]`，可见性已经经过 sigmoid。训练调用需要 `is_train=True`，并读取 `train_data` 中的窗口和迭代预测，不能只拿最终推理输出实现全部训练损失。

- 保留预训练 `window_len=8`。若改成 10，必须处理时间编码及 state_dict 差异并重新验证，不能直接加载后假定等价。
- demo 的 `iters=6` 与论文的 M=5 不同；将“原样 ETAP 基线”和“M=5 对照”分别记录。
- 空序列、K=0 和过短序列由外部包装器处理。为第三方实现补足最小窗口长度后，输出再裁回实际 S，并禁止填充时刻参与损失。
- 对用于构造运动的轨迹，以已知查询点作参考：`disp(t)=P_hat(t)-q`。强制锚点 `P_hat(query_time)=q`【自定】，避免把初始预测漂移传播到全场。
- 当前公开流程以推理、评测和数据生成材料为主。训练循环需要自己接入；不能仅通过调用 demo 完成微调。

### 8.2 更贴近原文的跟踪器重建

建议以 CoTracker v1 的窗口迭代和时空更新框架为基础，但重新定义事件编码和局部相关。

| 项目 | 初始设置 | 来源 |
|---|---|---|
| 节点特征基础 stride | 4 | 与论文四尺度设计相容的自定实现 |
| 金字塔 | 基础特征后平均池化得到 4、8、16、32 尺度 | 论文 |
| 窗口/步长 | 10/5 | 论文 |
| 每窗迭代 | 5 | 论文 |
| 局部半径 | 3 | 参考 CoTracker 的自定值 |
| Transformer 深度 | 从匹配 checkpoint 配置读取，或初始取 6 | 自定；不是论文已公开设置 |
| 图像与事件编码器 | 分别提取特征 | 论文 |

**相关定义不要混写：**

- 模板特征对每帧邻域相关，是可用的工程参考。
- 相邻节点局部 patch 对 patch 的相关，才直接对应论文描述的 `LC(N_t,N_{t+1})`。
- 将二者拼接是双路相关扩展，必须标记为自定消融。

例如相邻两个 d×d patch 的 all-pairs 相关可写为：

\[
C^s_{k}(i,j,u,v)=\frac{\langle N^s_k(i,j),N^s_{k+1}(u,v)\rangle}{\sqrt C}.
\]

需要额外编码器把局部四维相关压缩为 token 特征。压缩通道、patch 尺寸、padding 与跨尺度拼接均为待实现细节，不把 LocoTrack 的整套模块视为原文已经指定。

若增加图像到事件的跨模态相关，需要训练对齐投影；两个独立编码器的输出不天然处于同一个可比较特征空间。

### 8.3 预训练加载与冻结

使用权重对应的模型构造参数。只迁移形状匹配的参数，并保存完整加载报告。图像输入通道改成事件通道后，首层权重通常需要重新初始化或明确转换。

VFI 阶段冻结 tracker 的参数并设为 eval。若只需要其预测且不训练前端，用 `no_grad()` 运行以减少显存。冻结操作和各分支是否保留输入梯度应在配置中明确。

---

## 9. 轨迹稠密化与任意时刻查询

### 9.1 默认：区域平移

【推断】一个代表点的轨迹用于区域运动初始化，最简单解释是超像素内使用同一平移；论文没有给出足以排除仿射或其他传播的细节。

设源图像像素 x 属于区域 r，对应查询点 q_r：

\[
F^{coa}_{0\to t}(x)=\hat P_r(t)-q_r.
\]

区域标签固定在源图像网格上，不随目标时刻重新 SLIC。

### 9.2 支持类型与可见性：三种状态

区间内没有事件，本身就是证据。按式(2)，没有事件意味着该处亮度没有超过阈值的变化：要么静止，要么沿运动方向没有纹理梯度。论文正是用这一点，通过运动掩码区分动态和静态区域。所以"无事件"和"有事件但没有轨迹"要分开处理。

| support_type | 判定 | 粗流 | 送入 DOT 的 alpha 先验 | 下游含义 |
|---|---|---|---|---|
| 1 = tracked | 属于带查询点的保留超像素 | 区域平移（§9.1） | 预测可见性，截断到 [0.05, 0.95] | 可靠初始化 |
| 2 = static_prior | 运动掩码外（膨胀后的掩码外） | 0 | 0.9【自定】 | 静止或无纹理的合理先验；允许精化器修正 |
| 0 = unknown | 运动掩码内，但没有轨迹支持 | 0（仅作占位） | 0.5 | 运动未知；精化器和 Refine-Net 应重点处理 |

**判定要点**【自定】：
- 判定 static_prior 时，要用**膨胀后的**运动掩码（例如再膨胀 2× 闭运算核）。否则运动物体边缘的低事件带，会被错误标成静止。
- 无纹理但有运动的区域（例如纯色物体内部）不会触发事件，也会被判为 static_prior。这些区域的 backward warp 结果对运动不敏感，误判带来的重建误差有限。但做光流指标评估时，需要单独统计这类区域。

**alpha 的取法**：
- alpha 表示可见性，不表示光流置信度。三态信息要单独作为输入，传给融合和 Refine-Net（见 §11.3、§12.1），不要只编码进 alpha。
- 不要把未覆盖区域初始化为可见性 1，也不要把 unknown 初始化为接近 0 的极端 logit，再指望模型很快恢复。

### 9.3 任意时间查询

对 `tau[k] <= t <= tau[k+1]`：

\[
\hat P(t)=(1-w)\hat P(\tau_k)+w\hat P(\tau_{k+1}),
\quad w=\frac{t-\tau_k}{\tau_{k+1}-\tau_k}.
\]

这是分段线性连续表达。论文中的 continuous/any-time 并不自动意味着使用 NODE、样条或严格光滑曲线。

可见性可先按相邻节点线性插值【自定】，但需单独评估遮挡边界，不把插值概率视为精确遮挡真值。

### 9.4 区域传播的表达上限

单代表点加平移不能完整描述区域内旋转、尺度变化、剪切和非刚性运动。应使用已知轨迹或真值流评估区域传播本身的 EPE，而不将所有误差归因于 tracker。

可选消融：每区至少三个非共线点拟合仿射；或按图像特征软分配轨迹。它们属于扩展方案，第一版不同时引入。

---

## 10. 全局优化与任意时刻精化

### 10.1 必须明确的缺口

【论文】粗流经迭代优化得到精化的稠密任意时刻运动；图示包括 global correlation 和 update block。【待确认】正文没有明确每个中间时刻的相关输入和精化计算图。

DOT 的 RAFT 接口是两张图像及其粗流；不能仅调用一次 `(I0,I1)` 就假定它已经输出所有中间时刻精化流。

### 10.2 P0：端点残差分摊基线

端点精化：

\[
\Delta F_{01}=F^{ref}_{0\to1}-F^{coa}_{0\to1}.
\]

然后：

\[
F^{P0}_{0\to t}=F^{coa}_{0\to t}+s(t)\Delta F_{01}.
\]

默认先用 `s(t)=theta`；弧长分摊作为另一个实验：

\[
s(\tau_k,x)=
\frac{\sum_{j=1}^{k}\|F^{coa}_{0\to\tau_j}(x)-F^{coa}_{0\to\tau_{j-1}}(x)\|_2}
{\sum_{j=1}^{S-1}\|F^{coa}_{0\to\tau_j}(x)-F^{coa}_{0\to\tau_{j-1}}(x)\|_2}.
\]

总弧长接近 0 时回退到时间比例，避免 0/0。

**局限必须写进实验说明：**若端点完全正确而中间绕行错误，则端点残差为 0，中间轨迹无法得到修正。冻结 tracker 后，这个限制尤其明显。

P0 可验证端点运动、融合和工程接口，但不作为“完整恢复非线性轨迹精化”的证据。

### 10.3 P1：目标时刻交叉代理精化【自定候选】

以下方案用于补全原文缺失的连接。输入和推理行为完整可定义，但会受粗合成误差影响。它需要与 P0 比较，不能直接称为作者的实现。

#### 10.3.1 为什么不用混合代理（P1-mix 的自我确认问题）

设混合代理为 `J_t = (w0·warp(I0,F_t0) + w1·warp(I1,F_t1)) / (w0+w1)`，再用 `(I0, J_t)` 精化 F_0t。

- 在 w0 占主导的像素上，J_t 中的内容就是用粗流 F_t0 把 I0 搬过去得到的。所以 I0 与 J_t 的相关峰恰好落在粗流位置，精化器看到的残差约为 0。这就是**自我确认**：它不提供新信息，还会诱导精化器学成恒等映射。
- 只有 w1 占主导的像素，才真正带来对侧信息。两侧权重相近又互相矛盾时，代理图像会出现重影，相关会出现双峰。

因此，混合代理的有效作用被同侧成分稀释了，而且这种稀释随融合权重变化，不可控。

#### 10.3.2 默认方案：交叉代理

对同一个物理时刻 t：

1. 从双向粗轨迹查询 `F_0t_coarse` 和 `F_1t_coarse`，按 §11.2 分别反转为 `F_t0_coarse` 和 `F_t1_coarse`。
2. 构造两张**只含单侧内容**的代理图像，同时得到它们在目标网格上的有效区域：
   - `J1 = warp(I1, F_t1_coarse)`，有效区域 `proxy_valid1`；
   - `J0 = warp(I0, F_t0_coarse)`，有效区域 `proxy_valid0`。
3. 在初始实现中，对 J0、J1 停止梯度。
4. 共享权重的 DOT 精化器，用 `(I0, J1)` 精化 F_0t，用 `(I1, J0)` 精化 F_1t。粗流和 alpha 先验作为初始化。
5. **alpha 先验叠加代理有效性**：把源像素 x0 映射到目标位置 `x0 + F_0t(x0)`，在该位置采样 `proxy_valid1`；无效时，把 alpha 先验降到 0.3【自定】，表示"对侧无可比内容"。
6. 代理图像的空洞，填充为 `(1−θ)·I0 + θ·I1`，只是为了避免特征提取看到全零；配合第 5 步，不会被当成有效匹配。
7. 精化后，重新反转、计算覆盖与一致性置信度，融合后送入 Refine-Net。

```python
# 算法伪代码：需要实现 §3/§11 约定的各适配器，不是可独立运行的代码。
c0 = query_dense_flow(forward_tracks,  physical_t=t)   # 源网格：I0
c1 = query_dense_flow(backward_tracks, physical_t=t)   # 源网格：I1

Ft0, cov0 = reverse_flow(c0.flow)                       # 目标网格
Ft1, cov1 = reverse_flow(c1.flow)
J0, pv0 = warp_with_valid(I0, Ft0, cov0)                # 只含 I0 内容
J1, pv1 = warp_with_valid(I1, Ft1, cov1)                # 只含 I1 内容
fill = (1 - theta) * I0 + theta * I1
J0 = torch.where(pv0 > 0, J0, fill).detach()
J1 = torch.where(pv1 > 0, J1, fill).detach()

a0 = alpha_prior(c0, cross_valid=sample_at_target(pv1, c0.flow))
a1 = alpha_prior(c1, cross_valid=sample_at_target(pv0, c1.flow))

f0t, vis0t = refiner(I0, J1, c0.flow, a0)   # 用对侧内容精化
f1t, vis1t = refiner(I1, J0, c1.flow, a1)

fused_t, masks = fuse_from_source_flows(I0, I1, f0t, f1t, vis0t, vis1t, theta=theta)
pred_t = refine_net(fused_t, I0, I1, event_left_t, event_right_t, masks)
```

#### 10.3.3 P1 的能力边界

- **它能做到的**：每个目标时刻都可以得到不同的运动残差，所以没有 P0"端点残差为 0 就无法修正中间运动"的结构限制。它把两个分支在 t 时刻的估计相互拉近，本质上是**学习到的双向一致性**。
- **它做不到的**：两个分支在 t 时刻犯同一种错误时，交叉代理之间互相一致，精化器检测不到误差。例如节点过稀，两侧都是弦线近似；或者两侧共用同一种区域平移偏差。§17.3 的"两个分支同错"反例专门检验这一点。
- **使用注意**：
  - 需要记录 `proxy_valid0/1` 的覆盖率。覆盖率很低时，P1 会退化为"在填充图上精化"，应先改善跟踪和稠密化。
  - 不能用真值 I_t 替代代理图像来训练，再把训练结果直接按无真值推理部署。
  - P1-mix 保留为对照（§18.1 的 A3a），用来定量测量自我确认效应。

### 10.4 为什么不在第一版加入 GMA

论文提到全局注意力传播，但没有指定 GMA。DOT 全局相关和 GMA 全局聚合也不是同一操作。加入 GMA 会改变更新块输入和权重匹配，应在基础精化器可用后再实现，并单独训练/消融。

### 10.5 P2：目标时刻的事件证据（研究方向）

P0 和 P1 用到的信息都只有两张端点图像，加上跟踪器已经压缩成轨迹的事件。在目标时刻 t 上，唯一独立的观测是 **t 附近的原始事件**。想要修正"两个分支同错"的情形，就必须把这部分信息重新引入。候选做法：

| 方案 | 做法 | 优点 | 风险 |
|---|---|---|---|
| P2-a：事件特征进更新块 | 把 [t−δ, t+δ] 的事件体素编码后，与 context 特征拼接，输入 GRU 更新块 | 推理时直接可用 | 需要设计模态对齐；DOT 权重的首层和 GRU 输入维度会改变 |
| P2-b：事件亮度增量自监督 | 按式(2)，ΔL ≈ −∇L·v·Δt：用代理图像的梯度和预测速度，生成预测的事件计数或极性图，与 [t−δ, t+δ] 的实际事件比较 | 不需要真值，直接约束 t 时刻的速度 | 依赖阈值 C 和噪声模型；低纹理区域约束很弱 |
| P2-c：对比度最大化 | 用候选运动把 [t−δ, t+δ] 内的事件 warp 到 t，最大化 IWE 的锐度（参考 MotionPriorCMax） | 物理约束清晰 | 对局部参数化敏感；计算量大 |
| P2-d：整条轨迹联合优化 | 对所有节点的运动一起优化，而不是逐个目标时刻精化 | 时间上一致 | 实现复杂，显存高 |

**判定标准**：只有在 §17.3"两个分支同错"的反例上，比 P1 有可测的改进，才说明真正引入了 t 时刻的信息。

这些方案与用户已有的分段光流研究有结合空间，但属于新方法设计，不宜悄悄纳入论文复现基线。

---

## 11. 光流反转与置信度融合

### 11.1 统一 backward warp

下面给出一个可执行的最小几何工具，统一使用 `align_corners=True`。第三方模型内部工具仍保留其原设置。

```python
import torch
import torch.nn.functional as F

def pixel_grid(batch, height, width, device, dtype):
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype), indexing="ij",
    )
    return torch.stack((xx, yy), dim=0)[None].expand(batch, -1, -1, -1)

def backward_warp(image_b, flow_ab):
    B, _, H, W = flow_ab.shape
    if H < 2 or W < 2:
        raise ValueError("Spatial size must exceed one")
    xy = pixel_grid(B, H, W, flow_ab.device, flow_ab.dtype) + flow_ab
    valid = ((xy[:, 0:1] >= 0) & (xy[:, 0:1] <= W - 1)
             & (xy[:, 1:2] >= 0) & (xy[:, 1:2] <= H - 1))
    normalized = torch.stack(
        (2 * xy[:, 0] / (W - 1) - 1,
         2 * xy[:, 1] / (H - 1) - 1), dim=-1,
    )
    sampled = F.grid_sample(
        image_b, normalized, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )
    return sampled, valid.to(image_b.dtype)
```

生产实现应检查有限值、尺寸、dtype 与 device。越界有效性不能依靠 `padding_mode` 的像素结果来判断。

### 11.2 前向 splat 反转

对源域流 `f=F_a_to_t`：

\[
F_{t\to a}(x_t)
\approx
\frac{\operatorname{splat}(-f, f, w)}
{\operatorname{splat}(1, f, w)+\epsilon}.
\]

`w` 初始可取 1；有可靠可见性时可采用停止梯度的权重。sum-splat 必须使用相同的散射位置与权重计算分子分母。不要同时使用库的 avg 模式又手动除一次覆盖量。

返回至少四项：反向流、几何覆盖量、可见性加权覆盖量、空洞掩码。几何覆盖由 ones 散射产生；不能让预测可见性降低后，把所有像素都变为“无几何对应”。

平均 splat 在多对一遮挡冲突中可能混合不兼容运动。后续可以比较 softmax splat 或 QVI，但需要有明确的冲突权重来源。

### 11.3 前后向置信度

对于 `f_ab` 与 `f_ba`：

\[
r=f_{ab}+\operatorname{warp}(f_{ba},f_{ab}),
\]

\[
C_{a,b}=\exp\left(
-\frac{\|r\|_2^2}
{\gamma_1(\|f_{ab}\|_2^2+
\|\operatorname{warp}(f_{ba},f_{ab})\|_2^2)+\gamma_2}
\right).
\]

【论文】`gamma1=0.01`、`gamma2=0.5`。由端点公式类推到 `(t,0)` 和 `(t,1)` 是本文的实现选择。

融合权重【自定】：

\[
w_0=C_{t,0}\,M^{warp}_{t,0}\,\bar V_{t,0},
\quad
w_1=C_{t,1}\,M^{warp}_{t,1}\,\bar V_{t,1}.
\]

其中 `M_warp` 同时检查反转覆盖与源图采样范围；`V_bar` 是映射到目标网格后的可见性。初始融合可不乘可见性，作为排查 alpha 问题的对照。

**支持类型映射到目标网格**【自定】：
- 把源网格的 support_type 编成三通道 one-hot，用 §11.2 中**相同的散射位置和权重** splat 到目标网格，再除以几何覆盖量。这样得到每个目标像素上三种类型的占比 `S_t0[3]`、`S_t1[3]`。
- 第一版只把这些占比传给 Refine-Net（§12.1），不改变融合权重。
- 作为消融，可以在融合权重里加入 `(1 − 0.5·unknown_frac)` 因子：两侧都有支持时，优先选择 tracked 或 static_prior 一侧。

\[
\hat I^{fuse}_t=\frac{w_0\,\operatorname{warp}(I_0,F_{t\to0})+
 w_1\,\operatorname{warp}(I_1,F_{t\to1})}{w_0+w_1+\epsilon}.
\]

如果分母接近零，则使用 `(1-theta)*I0 + theta*I1` 作数值回退，并明确把该位置标记为待合成区域。这个回退不是正确的几何重建，只用于避免黑洞与 NaN，Refine-Net 需利用掩码处理。

可另加 `(1-theta)`、`theta` 时间权重作为独立消融。论文式(6)未写这两个权重，默认不添加。

### 11.4 遮挡图的空间语义

【论文】描述最终遮挡区域为两方向遮挡的交集。必须先把两个方向的遮挡/可见性映射到目标时刻网格。

设目标域两个来源的不可用掩码为 `O_t0`、`O_t1`：

- 双侧不可用：`O_both = O_t0 & O_t1`，交给合成分支。
- 单侧不可用：优先使用另一个可靠来源。
- 低一致性但有几何覆盖：单独记录为 `low_confidence`，不与遮挡真值混同。

不能将 I0 域和 I1 域的两张 alpha 图直接逐像素求交，也不能认为通过自反转得到高一致性就证明光流准确。

### 11.5 边界与事件反转

- `theta=0` 直接返回 I0；`theta=1` 直接返回 I1，不运行不必要的反转。
- 事件反转：`t_rev=t0+t1-t`，signed polarity 取负，再按时间升序排列；`{0,1}` 极性则用 `1-p`。
- 原始事件反转和体素反转不是完全同一操作。只有固定对称网格、线性时间累积、signed polarity 且归一化可兼容时，才可使用 `-flip_time(voxel)` 的等价关系。自适应窗口和混合密度堆栈应从反转后的原始事件重新构造。

---

## 12. Refine-Net

【论文/补充】三层 2D U 形编码解码结构；输入融合图像、边界图像、事件和遮挡；遮挡单独编码并用于注意力。精确通道数与连接方式未公开。

### 12.1 建议实现【自定】

- 主输入：`I_fuse(3)+I0(3)+I1(3)+E_0t(5)+E_t1(5)`，共 19 通道。
- 事件两侧均按各自物理区间独立体素化；空区间返回零。
- 三次降采样：stem 32，encoder 64、128、256；decoder 对称并连接 skip。
- 掩码分支至少输入双侧不可用、两侧 warp_valid 和低置信度信息。第一版可简化为单通道 `O_both`，扩展输入要单独记录。
- 推荐的完整掩码输入【自定】，共 10 通道：
  - `O_both`：1 通道；
  - 两侧 `warp_valid`：2 通道；
  - `low_confidence`：1 通道；
  - 两侧支持类型占比 `S_t0[3]`、`S_t1[3]`：6 通道（见 §11.3）。

  其中 unknown 占比高的区域，正是最需要合成分支处理的地方。
- 掩码特征在匹配尺度生成门控；精确实现是自定细节。
- 输出 RGB 残差 `R_t`：`I_pred=I_fuse+R_t`。

训练时通常不对最终预测执行硬 clamp，以免截断范围外梯度。可视化与指标是否 clamp 到 [0,1] 必须固定并写入协议。

### 12.2 避免让精修网络掩盖运动错误

同时保存粗融合图、精化融合图和最终预测，分别计算指标。若最终 PSNR 提升而融合图始终不改善，应检查网络是否主要依靠合成分支完成任务。

对所有区域统一施加 RGB 重建监督；不要只在遮挡区训练，否则可靠区域的细节修复与颜色误差可能无法学习。

---

## 13. 损失函数与梯度路径

### 13.1 跟踪阶段

【论文】式(8)—(9)对迭代预测使用位置 L1 和可见性 BCE：

\[
\mathcal L_{track}=\sum_{m=1}^{M}\|\hat P^{(m)}-P^{GT}\|_1,
\qquad
\mathcal L_{occ}=\sum_{m=1}^{M}\mathrm{BCE}(\hat V^{(m)},V^{GT}),
\]

\[
\mathcal L_{total\_track}=\mathcal L_{track}+\lambda_1\mathcal L_{occ},
\quad\lambda_1=1.
\]

工程实现【自定】按有效点时刻数量归一化，排除 padding、无标注和不适用时刻。可见性缺失时禁止捏造全可见标签；该数据上的 BCE 应关闭或仅作用于真实已知标签。

CoTracker 的迭代衰减权重可作为备选，默认先保留论文未加权求和。改变归一化、坐标单位或迭代权重都会改变损失量级，不能仅比较 lambda 数字。

### 13.2 VFI 阶段

【论文】：

\[
\mathcal L_{rec}=\|\hat I_t-I_t^{GT}\|_1,
\qquad
\mathcal L_{total\_rec}=\lambda_2\mathcal L_{rec}+\lambda_3\mathcal L_{flow},
\]

其中 `lambda2=1`、`lambda3=0.8`。论文式(5)的 flow 上标和掩码称谓存在解释空间，本文默认对实际参与重建的精化流施加一致性，并使用有效/可见位置。

### 13.3 冻结教师参数与 no_grad 的区别

v(·)采用 RAFT 是本文默认选择。论文引用了帧光流方法，但没有明确其具体 checkpoint 与梯度设置。

| 模式 | 计算 | 梯度含义 | 定位 |
|---|---|---|---|
| GT 图像伪标签 | `stopgrad(v(Ia_gt,Ib_gt))` | 只监督运动预测；教师偏差会进入目标 | 可选预热/对照，偏离论文对预测图像的描述 |
| 预测图像停止梯度目标 | `stopgrad(v(Ia_pred,Ib_pred))` | 该项不经 v 更新预测图像路径，重建仍由 Lrec 训练 | 本文默认的一致性实现 |
| 可微一致性 | v 参数冻结，但不包 no_grad | 梯度可以通过 v 返回预测图像 | 自定消融，存在共同适应和稳定性问题 |

冻结参数与关闭输入梯度不是同一个操作。报告结果时写明采用哪种模式，不能仅写“RAFT 已冻结”。

### 13.4 同一参考坐标上的一致性

设源网格位置为 x0，精化累计位移为 `F_0a`、`F_0b`：

\[
x_a=x_0+F_{0\to a}(x_0),
\quad
\Delta F_{a\to b}(x_0)=F_{0\to b}(x_0)-F_{0\to a}(x_0).
\]

教师在 a 域输出：

\[
T_{a\to b}=v(\hat I_a,\hat I_b).
\]

因此比较对象是 `T_a_to_b(x_a)`，而不是教师在 x0 的值：

\[
\mathcal L_{flow}^{0}
=\operatorname{masked\_mean}
\left(\left|\Delta F_{a\to b}
-\operatorname{sample}(T_{a\to b},x_a)\right|,M\right).
\]

掩码 M 至少检查：x_a 有效、预测 x_b 有效、教师落点有效、已知的可见性/对应有效性。若掩码原来位于 a 域，应先采样回 x0 域。可对 I1 参考分支构造对称损失，两方向取平均【自定】。

### 13.5 防止掩码退化

如果预测 alpha 直接乘在 Lflow 上，模型可能通过降低 alpha 减小损失。建议默认：

1. 几何越界与覆盖掩码由坐标计算，并停止梯度。
2. 教师置信度由停止梯度的一致性判据产生。
3. 第一版不让正在训练的 alpha 直接决定该项是否被监督；若使用，停止梯度并监控有效比例。
4. 有真实可见性标签的数据上，可单独预训练 alpha 分支。
5. 每次输出有效元素数量；掩码全零不能被默认为“损失很好”。

### 13.6 目标采样与图像数量

仅有一个随机目标 t 无法构造任意相邻预测帧之间的式(5)。默认每个训练样本采样一对有真值的时间 `(a,b)`，生成两个预测，Lrec 对两张图计算，Lflow 对这对预测计算。

- GoPro 使用实际帧时间选择相邻候选，不能把约 5 ms 跟踪节点当作真值帧。
- 计算资源紧张时可以使用端点与一个相邻目标组成图像对，需记录采样规则。
- 不要求每个样本都重建整个 S 节点序列。
- 可以共享 tracker、SLIC 和边界特征，减少重复计算。

**成对间距消融**【自定】：GoPro 相邻真值帧只差约 4.17 ms，高速区域以外的位移常常不到 1 到几个像素。这时 RAFT 教师的相对误差大，L_flow 的信号弱。建议把 `(a,b)` 的间距 g 作为配置项，比较以下三组：

| g（帧） | 时间间隔 | 预期 |
|---|---|---|
| 1 | ≈ 4.2 ms | 教师在小位移上的噪声占比最高 |
| 2 | ≈ 8.3 ms | 折中，建议作为默认 |
| 4 | ≈ 16.7 ms | 信号更强，但遮挡和非线性更多，教师更易出错 |

7skip 的区间内共有 7 个真值中间帧，g 不能超过 6；采样时需保证 a、b 都是中间帧，或者一端取端点。

**每个样本的计算量**（P1，一对目标）：

| 组件 | 调用次数 |
|---|---|
| 跟踪器 | 2 次（正向、反向；冻结且 `no_grad`） |
| 精化器 | 4 次（每个目标 2 次） |
| 光流反转 / splat | 8 次（粗流、精化流各 2 个方向） |
| Refine-Net | 2 次 |
| 冻结教师 v(·) | 1 次 |

在 256×256 裁剪下，精化器的相关体很小（§4.4），瓶颈主要是跟踪器和 splat 的次数。

### 13.7 损失量纲

RGB 为 [0,1]，运动为像素，二者数值尺度不同。本文 masked mean 与原式的求和并不必然一致。先记录 Lrec、Lflow、有效率和梯度范数，再评估 `lambda3=0.8`；不要在坐标归一化或损失归约改变后机械照搬权重。

---

## 14. 训练流程与最小配置

### 14.1 论文训练设置

| 阶段 | 数据与任务 | 已公开设置 |
|---|---|---|
| 跟踪预训练 | TAP-Vid 转事件 | 200K iterations，Adam，lr=5e-4，L=10，M=5 |
| 跟踪微调 | MultiFlow | 15K iterations；具体遮挡监督细节待确认 |
| VFI 训练 | GoPro 经 ESIM 转事件；冻结 tracker | 200K iterations，Adam，lr 从 1e-4 余弦衰减至 1e-6，crop 256×256，N=10 |
| 硬件 | 单张 NVIDIA A100 | batch size 与显存容量未说明 |

不要把 ETAP 的 EventKubric 训练集与论文所用 TAP-Vid-Kubric 视为完全相同的数据。使用 ETAP 权重是替换预训练来源。

### 14.2 建议实施顺序

| 步骤 | 任务 | 冻结项 | 完成标准 |
|---|---|---|---|
| A | 几何工具与时间轴 | 不训练 | §17 的确定性检查通过 |
| B | ETAP + SARS + 区域传播 + 融合 | tracker | 能保存合理轨迹、覆盖图和粗融合图 |
| C | P0、P1-mix 与 P1（交叉代理）精化比较 | tracker | 曲线运动诊断与融合指标可解释；P1-mix 的自我确认效应可测 |
| D | 精化器监督预热【可选、自定】 | tracker | 使用 Kubric/MultiFlow 的真实对应，验证精化能力 |
| E | 加入 Refine-Net，以 Lrec 训练 | tracker | 小训练集能稳定下降，验证集输出正常 |
| F | 加入停止梯度的一致性项 | tracker、教师参数 | 有效率正常；与无 Lflow 的同条件实验比较 |
| G | 重建论文跟踪器与真实数据微调 | 依实验决定 | 每次只改变一个组件 |

D 并非论文明确增加的训练阶段。固定区域传播本身没有参数，不能笼统写成“训练稠密化模块”。若使用可学习传播器，才有对应参数可训练。

预热步数与 lambda 上升时长是自定超参数，先以验证曲线选择。不要把 20K/10K 等经验数写成论文设置。

### 14.3 最小原型配置【自定，非现成命令行】

```yaml
experiment:
  name: etap_dot_cross_proxy_v2
  reproduction_status: independent_reimplementation
  seed: 0

input:
  rgb_range: zero_one
  raw_event_polarity: signed
  event_time_unit: seconds
  align_corners_geometry: true

tracker:
  backend: etap
  event_representation: mixed_density_stack
  channels: 10
  stride: 4
  window_len: 8
  iterations: 6
  freeze: true
  target_node_dt_s: 0.005
  context_policy: interval_bounded
  num_events_policy: density          # density / fixed
  event_density_per_px: 1.5           # ESIM 合成数据起点；真实数据从 0.2–0.65 起扫（§6.4）
  # num_events = round(event_density_per_px * H * W)；256×256 时约 98 000
  log_events_per_node: true
  copy_events_before_stack: true      # ETAP 会原地修改极性列（§5.2）

sars:
  close_kernel: 7
  target_area_px: 900
  compactness: 10
  min_component_area: 20
  queries_per_region: 1

motion:
  densify: region_translation
  query_interpolation: linear
  anchor_to_input_query: true
  support_states: [unknown, tracked, static_prior]
  static_prior_mask_dilate: 14        # 运动掩码再膨胀的核大小（2× 闭运算核）
  alpha_prior: {tracked_clip: [0.05, 0.95], static_prior: 0.9, unknown: 0.5}
  refinement_mode: query_cross_proxy  # endpoint_time / endpoint_arclength / query_mix_proxy / query_cross_proxy
  stop_gradient_proxy: true
  cross_proxy_invalid_alpha: 0.3
  proxy_hole_fill: time_blend         # (1-θ)·I0 + θ·I1

refiner:
  backend: dot
  checkpoint: checkpoints/movi_f_raft_patch_4_alpha.pth
  config: third_party/dot/configs/raft_patch_4_alpha.json
  patch_size: 4
  refine_alpha: true
  num_iter: 10                        # 对照组：4（与权重训练设置一致），见 §4.2
  use_gma: false
  corr_impl: all_pairs                # all_pairs / alternate（移植 RAFT alt_cuda_corr，全分辨率推理用，见 §4.4）
  inference_tiling: false             # 无法使用 alternate 时的备选

fusion:
  reverse_method: average_splat
  gamma1: 0.01
  gamma2: 0.5
  coverage_eps: 0.001
  use_visibility_weight: true
  use_time_weight: false

training:
  crop_hw: [256, 256]
  batch_size: 1
  optimizer: adam
  lr: 0.0001
  min_lr: 0.000001
  reconstruction_weight: 1.0
  flow_weight_target: 0.8
  consistency_mode: predicted_stop_gradient
  target_pair_sampling: available_rgb_with_gap
  target_pair_gap_frames: 2           # 消融：1 / 2 / 4（§13.6）
  amp: false  # 首轮几何与数值诊断默认关闭；后续再评估性能收益。
```

上述配置是实现契约；只有对应解析器与脚本完成后才能运行。实际训练先做几十个样本的短跑，确认数据、梯度和日志，再启动完整训练。

---

## 15. 数据集适配

### 15.1 数据集与用途

| 数据集 | 用途 | 必须确认的事项 |
|---|---|---|
| TAP-Vid-Kubric/MOVi | 原文跟踪预训练的候选来源 | 事件生成、轨迹时刻、可见性标签、实际 split |
| ETAP EventKubric | ETAP 原型与可选微调 | 与原文数据不同；按其生成流程处理 |
| MultiFlow | 跟踪微调、连续运动诊断 | 累计位移参考时刻、GT 采样时刻、可见性是否提供 |
| GoPro | 合成事件 VFI 训练与测试 | 事件仿真、帧率、7skip/15skip 定义 |
| BS-ERGB | 真实事件 VFI 测试及可选微调 | 时间单位、分辨率、事件和 RGB 对齐、1skip/3skip |
| TAP-Vid-DAVIS | 点跟踪评估 | 输入下采样规则和指标坐标缩放 |
| DSEC | 独立光流评估 | 需要独立微调，GT 有效像素与原分辨率 |
| SNU-FILM | 合成事件插帧测试 | 仿真可用帧与输入信息公平性 |
| CHMD | 原论文高速非线性场景 | 以用户所提供资料无法重建该数据，不列为第一轮必须完成项 |

### 15.2 MultiFlow：固定参考时刻位移

【源码】BFlow 的 `sample.py` 设置参考图像时刻为 400 ms，目标为 900 ms；读取多个目标时刻的光流。加载器注释将它们解释为同一参考时刻到各目标时刻的流。

因此查询点 q 的轨迹为：

\[
P(q,t_k)=q+F^{GT}_{t_{ref}\to t_k}(q).
\]

应在同一个源位置 q 上对各张累计位移图做双线性采样。**不能把这些流当作每个 10 ms 的增量，在预测位置不断采样累加。**

当前加载器要求 `flow_every_n_ms` 为 10 ms 的倍数；这不等于原生提供每 5 ms 的 GT。跟踪节点若更密，可以只在 GT 可用时刻监督，或插值预测到 GT 时刻。插值 GT 轨迹是额外假设，不当作精确真值。

当前核对的加载路径没有提供完整点可见性标签。仅由有限值和是否出界不能判断所有遮挡。没有可靠可见性 GT 时，对该数据关闭对应 BCE，保留实际可用的坐标监督。

### 15.3 与现有 BS-ERGB loader 对接

若现有 loader 已返回 `events[skip,2,C,H,W]`，其中是按目标分组的 `0→t` 与反向 `1→t` 体素，它不天然等于 tracker 所需的 `[S,C_e,H,W]` 时间序列。

建议新增按完整帧间隔原始事件构造 tracker 输入的路径，而保留已有目标体素用于 Refine-Net。若只能取得已聚合体素，就不能无损恢复 ETAP 的混合密度堆栈，应改走体素跟踪路线并重新训练/适配。

正向 `t→1` 事件与反向 `1→t` 事件具有不同时间方向及极性语义，不能仅因张量形状相同而互换。

### 15.4 split 和预处理缓存

SLIC、查询点与固定事件表示可以缓存。缓存 key 必须包含 crop、resize、flip、事件表示配置和区间时间。若几何增广在运行时变化，不能无条件复用增广前坐标。

使用 train/val/test 明确分离的序列清单。超参数选择只使用训练和验证数据，不依据测试指标选择事件阈值、bin 大小或模型。

---

## 16. 评测协议与论文参考数字

### 16.1 论文报告数字

| 来源 | 数据与设置 | PSNR / SSIM 或其他指标 |
|---|---|---|
| 主文 Table 1 | GoPro 7skip | 37.13 / 0.962 |
| 主文 Table 1 | GoPro 15skip | 36.54 / 0.958 |
| 主文 Table 1 | SNU-FILM Hard | 32.86 / 0.935 |
| 主文 Table 1 | SNU-FILM Extreme | 29.27 / 0.915 |
| 主文 Table 2 | BS-ERGB 1skip | 29.85 / 0.823 |
| 主文 Table 2 | BS-ERGB 3skip | 29.14 / 0.807 |
| 主文 Table 2 | CHMD 7skip / 15skip | 28.45 / 0.814；27.69 / 0.805 |
| 主文 Table 3 | 完整模型，GoPro 消融设置 | 37.47 / 0.965 |
| 主文 Table 3 | 去掉全局优化 | 32.43 / 0.933 |
| 主文 Table 3 | 去掉 frame refinement | 35.29 / 0.942 |
| 主文 Table 4 | GoPro 光流 warp 结果 | 35.29 / 0.942 |
| 补充 Table 2 | TAP-Vid-DAVIS | AJ 56.7，delta_avg 71.3，OA 86.2 |
| 补充 Table 3 | Ours，跟踪器替换实验 | 7skip 37.05 / 0.957；15skip 36.41 / 0.955 |
| 补充 Table 4 | DSEC，经过 DSEC 微调 | EPE 0.70，AE 2.68 |
| 补充 Table 5 | GoPro，仅 Lrec | 31.57 / 0.928 |
| 补充 Table 5 | GoPro，全部损失 | 37.13 / 0.962 |

主文完整模型 37.47、主表 37.13 和补充替换实验 37.05 并不相同，材料中没有足够信息统一它们。不要把这些数字当作同一个精确配置的连续里程碑。

35.29 的 warp 结果也需要确认融合、目标采样与平均方式，不能仅凭自己的融合 PSNR 不同判断几何代码有错。

### 16.2 固定自己的评测协议

至少记录：

- split、序列名称、端点取法、目标时刻和事件文件。
- RGB 或 Y 通道、范围 [0,1] 或 [0,255]、是否 clamp。
- SSIM 的实现、窗口、边界处理及输入范围。
- 是否去掉 padding、裁边、resize，以及指标在原尺寸还是缩小尺寸计算。
- 按帧平均、按序列平均或先平均 MSE 再转 PSNR。
- 使用的事件时间窗口是否超出边界帧区间。
- 冷启动、特征缓存、目标数量、硬件和计时同步方式。

与用户已有 BS-ERGB 结果比较时，优先复用同一份测试样本清单和指标实现，以免数据取样差异被误认为模型变化。

### 16.3 TAP-Vid-DAVIS 的采样歧义

补充材料一处写 one-frame interval，另一处写每个输入帧跳过接下来的两帧。原指南的“每隔 2 帧取 1 帧”也有歧义。

应将 stride=2 和 stride=3 明确写为候选设置，向作者确认。在确认前，报告实际索引序列，例如 `0,3,6,...`，不使用含糊中文描述。

TAP-Vid 指标需遵循其坐标缩放和 query mode。不要只比较一个 AJ 数字而忽略 first/strided query、可见性阈值与评估帧集合。

### 16.4 RAFT 结果的正确定位

在 GoPro 真值图像对上运行 RAFT，得到的仍是伪光流，不是真值，更不是理论重建上界。

将诊断拆成：

1. 已知解析运动或渲染真值对应下的几何检查。
2. Kubric/MultiFlow 真实对应下的区域传播与融合参考。
3. GoPro 上的 RAFT 伪光流参考实验。

即使光流准确，遮挡、新显露区域和重采样仍会限制仅 warp 的结果。没有依据要求“必须超过 37 dB，否则融合写错”。

---

## 17. 开发里程碑与必要检查

### 17.1 按依赖推进

| 里程碑 | 内容 | 通过依据 |
|---|---|---|
| M0 | 时间、极性、warp、反转 | 确定性几何检查通过；无 NaN |
| M1 | 查询点与 tracker | 锚点、轨迹、可见性、时间对应可视化正确 |
| M2 | 真值轨迹区域传播 | 量化传播误差，确认固定区域平移的表达上限 |
| M3 | 粗流融合 | 覆盖、空洞、单侧遮挡与双侧遮挡行为正确 |
| M4 | P0 / P1-mix / P1 精化 | 验证中间绕行错误能否修正；区分"两个分支互异"和"两个分支同错"（§17.3）；报告独立运动与融合结果 |
| M5 | Refine-Net | 小数据训练可下降，融合和最终指标均保存 |
| M6 | 一致性损失 | 梯度路径与有效率明确，同条件消融有证据 |
| M7 | 原文跟踪器重建 | 再推进 TAP-Vid、完整 GoPro 与真实事件实验 |

性能数字作为比较参考，不能替代前面各项正确性证据。

### 17.2 关键确定性检查

| 检查 | 具体内容 |
|---|---|
| 极性 | `{0,1}` 和 signed 输入转换后应表示同一事件；单极性片段不误判 |
| 事件反转 | 两次反转恢复时间、坐标和极性；允许同时间事件排序不同 |
| 时间查询 | 起终点和每个节点精确命中；越界查询明确拒绝或截断 |
| 初始锚点 | 跟踪源时刻位移为零，查询点与轨迹索引一致 |
| 零流 | 相同图像加零流能恢复输入，置信度接近 1 |
| 整数平移 | 在有效重叠区流反转为负位移；几何空洞只在对应边界出现 |
| 尺度适配 | 已知 8 px 位移进入 stride=4 网格后为 2；上采样恢复单位 |
| 遮挡 | 两个物体交叉，验证目标域掩码和来源选择，不用平均冲突流当真值 |
| 无数据 | 空事件、单事件、K=0、短于滑窗、变长 K 不崩溃 |
| 梯度 | tracker/教师参数无梯度；精化器与 Refine-Net 有有效梯度 |
| 自我确认 | 取一个带已知误差的初始流 F′，做两组对比：① 代理用同侧的 `warp(I0, F′_t0)`，精化后残差应接近 0，即无法纠错，这直接演示了 P1-mix 的问题；② 代理用对侧真值 `warp(I1, F^GT_t1)`，精化结果应向 GT 收敛。② 不收敛，说明交叉代理的接线或 alpha 先验有错 |
| 支持类型 | 合成场景：静态背景 + 一个运动方块 + 一个运动但无纹理的方块。检查三态标注、膨胀边带，以及 splat 后的目标域占比之和为 1（有覆盖处） |
| 事件副本 | 调用 ETAP 堆栈前后，原始事件数组的极性列不变 |
| 显存 | 按 §4.4 的公式，预估各分辨率下精化器的显存；实测值应在同一量级 |

整数平移等可采用浮点数值容差；亚像素图像重采样不能要求严格逐像素相等。检查依据应来自构造过程，不写没有推导依据的固定 PSNR 门槛。

### 17.3 必做的非线性反例

构造两条起终点相同、中间路径不同的轨迹。例如直线与拱形路径，或完成一次往返运动的物体。

分别观察：

- P0 的中间残差是否仍为零。
- P1 是否有独立修正目标时刻运动的梯度与输出能力。
- tracker 本身是否已产生正确的曲线。
- 区域平移是否损害旋转内部运动。

该反例专门区分端点正确与整条轨迹正确，直接对应本项目的非线性运动目标。

**再加两种控制条件**，把"轨迹误差从哪来"拆开：

| 情形 | 构造方法 | 预期 |
|---|---|---|
| 两个分支互异 | 只给正向分支注入中间路径误差，反向分支用真值轨迹 | P1 能明显修正；P1-mix 的修正幅度较小（自我确认） |
| 两个分支同错 | 两个分支注入同样的中间路径误差（例如都用弦线代替拱形） | P1 基本修不了；只有 P2 类方法（§10.5）才可能修正 |

如果在"两个分支同错"的情形下 P1 也显示出修正，应检查是否有真值信息泄漏到代理图像或损失里。

---

## 18. 消融计划与问题定位

### 18.1 最小消融矩阵

| 实验 | 改变项 | 保持项 | 回答的问题 |
|---|---|---|---|
| A0 | 粗流直接融合 | tracker、数据、指标 | 稀疏运动本身是否可用？ |
| A1 | 端点时间分摊 | 相同 tracker 和精化初始化 | 简化精化能带来多少收益？ |
| A2 | 端点弧长分摊 | 同 A1 | 非均匀时间分摊是否有价值？ |
| A3a | 混合代理精化（P1-mix） | 同一数据与 tracker | 自我确认效应有多大？ |
| A3b | 交叉代理精化（P1，默认） | 同 A3a | 双向一致性能否改善曲线运动？ |
| A4 | A3b + Refine-Net | 同一精化器 | 合成分支贡献是多少？ |
| A5 | A4 + Lflow | 同一训练预算 | 一致性监督是否有效，是否引入教师偏差？ |
| A5g | Lflow 成对间距 g = 1 / 2 / 4 | 同 A5 | 教师噪声与信号强度如何折中？ |
| A6 | GMA / 更强传播 | 其他设置固定 | 全局传播是否改善无事件区域？ |
| A7 | 重建原文跟踪器 | 精化和合成固定 | ETAP 替换带来多大影响？ |
| A8 | 精化迭代 4 / 10 | 同一权重 | 迭代次数偏离权重训练设置的影响 |
| A9 | ETAP 事件密度 ρ × {0.5, 1, 2} | 同一 tracker 权重 | 输入分布偏移对跟踪的影响 |
| A10 | 支持状态：二态 / 三态 | 同 A4 | 区分 static_prior 是否改善静态区域和边界 |
| A11 | P2 类事件证据（研究） | 同 A5 | 在"两个分支同错"的情形下，能否超越 P1？ |

比较时尽量匹配训练步数、数据来源和微调预算；使用额外数据/预训练权重时如实记录。

### 18.2 常见症状

| 症状 | 优先检查 |
|---|---|
| 第一时刻就无法跟踪 | 初始观测窗口、x/y 顺序、查询索引、表示是否匹配权重 |
| 光流整体小 4 倍或大 4 倍 | DOT stride 与全分辨率位移转换 |
| warp 方向相反 | source/target 命名、反转坐标、反向时间 `1-theta` |
| 遮挡边缘重影 | 多对一 splat、目标域有效性、两方向掩码未对齐 |
| 结果黑洞或 NaN | 空输入、覆盖分母、体素时间范围、alpha logit |
| Lflow 很小但图像很差 | 掩码全零、单位错误、教师与预测不在同一坐标域 |
| 端点准确但中间路径差 | P0 表达限制、时间节点过粗或 tracker 曲线错误 |
| 最终 PSNR 上升而流不改善 | Refine-Net 主导重建，或粗融合指标未独立记录 |
| BS-ERGB 明显下降 | 事件极性、坐标模式、时间单位及仿真到真实的分布差异 |
| P1 精化后光流几乎不变 | 是否误用了混合代理；代理覆盖率是否过低；alpha 先验是否压得太低 |
| 全分辨率推理 OOM | 全对相关体（§4.4）；改用 `corr_impl: alternate` 或分块 |
| ETAP 轨迹抖动、早期节点漂移 | `num_events` 与事件密度不匹配；欠饱和节点比例；是否误用 demo 的 60000 |
| 缓存的事件极性莫名改变 | ETAP 堆栈原地修改；调用前是否 `copy()` |
| 静态背景出现伪运动或边缘拖影 | 是否把无事件区域标成了 unknown；static_prior 的膨胀边带是否过窄 |

---

## 19. 工程组织与实验记录

### 19.1 建议文件组织

| 路径 | 职责 |
|---|---|
| `third_party/` | 固定各参考仓库 commit；适配代码放在项目层 |
| `tt/data/event_repr.py` | 极性、时间、Voxel/ETAP 表示 |
| `tt/data/` 内各数据集适配器 | 原始事件、实际时间戳、图像与标注 |
| `tt/geometry/warp.py` | 像素网格与 backward warp |
| `tt/geometry/splat.py` | 光流反转、覆盖和空洞 |
| `tt/models/sars.py` | 分割、掩码、查询点及回退 |
| `tt/models/tracker.py` | ETAP 与重建跟踪器的统一接口 |
| `tt/models/densify.py` | 源域区域传播和任意时间查询 |
| `tt/models/global_opt.py` | DOT 适配、相关体实现切换，以及 P0 / P1-mix / P1 模式 |
| `tt/models/fusion.py` | 目标域置信度与融合 |
| `tt/models/refine_net.py` | 三层 U-Net 与掩码分支 |
| `tt/models/timetracker.py` | 正反向流程、缓存与目标查询 |
| `tt/losses.py` | 坐标损失、可见性损失和重建损失 |
| `configs/` | 原型、精化实验、跟踪器重建与评测配置 |
| `scripts/` | 数据生成、训练、可视化与评测入口 |
| `tests/` | 几何、时间、有效性与梯度检查 |

### 19.2 每个 checkpoint 保存的信息

模型、优化器、scheduler、AMP scaler（如使用）、训练 step/epoch、随机数状态、数据采样状态、完整配置、代码 commit、各依赖 commit、输入事件版本和指标定义。

断点恢复时恢复优化器与调度器，而不只加载网络权重。配置若改变输入表示、stride 或训练损失，应启动新实验并记录权重迁移关系。

### 19.3 每次验证的诊断输出

- 查询点、SLIC 与运动区域叠图。
- 正反向轨迹及其物理时间。
- 粗流、精化流、流残差。
- support_type 三态图（源网格）和目标域占比；可见性、几何覆盖、反转空洞和 warp_valid。
- 交叉代理 J0、J1 及其 proxy_valid 覆盖率；每个节点的实际事件数和欠饱和比例。
- 两侧 warped 图、粗代理图、精化融合图、最终图与误差图。
- 各损失与对应有效元素数。
- 分场景 PSNR/SSIM，以及运动区域和静态区域的辅助指标。

第一轮不必把所有数据集全部训练一遍。先完成 GoPro 小规模几何与训练验证，再对接用户已有 BS-ERGB 评测；DSEC 和 TAP-Vid 是独立的运动评估任务。

---

## 20. 待确认问题与资料链接

### 20.1 建议向作者确认的问题

1. 全局优化模块如何接收目标时刻信息？global correlation 的两端特征来自哪两张图或哪两个事件时刻？
2. 粗轨迹如何生成稠密任意时刻流？区域内是否整体平移？无查询区域如何初始化？
3. 事件编码的节点数、每节点通道数、上下文范围及初始时刻表示是什么？
4. 图像特征是否参与点跟踪相关？`LC(Nt,Nt+1)` 的 patch 尺寸和压缩方式是什么？
5. v(·) 使用哪个模型与 checkpoint？是否冻结参数？是否停止输入图像梯度？
6. 式(5) 的 coarse/refined 上标以及遮挡掩码 0/1 语义如何解释？
7. MultiFlow 微调的可见性 GT 来源是什么？各阶段 batch size 和真实事件微调设置是什么？
8. ESIM 完整配置、图像上采样流程与测试 bin 自适应规则是什么？
9. 主表 37.13、消融表 37.47 与补充替换实验 37.05 分别对应哪些设置？
10. TAP-Vid-DAVIS 实际使用的帧索引 stride、query mode 和评估流程是什么？

### 20.2 主要论文与实现

| 资料 | 链接 |
|---|---|
| TimeTracker | https://arxiv.org/abs/2505.03116 |
| CoTracker | https://arxiv.org/abs/2307.07635 |
| ETAP | https://arxiv.org/abs/2412.00133 |
| DOT | https://arxiv.org/abs/2312.00786 |
| LocoTrack | https://arxiv.org/abs/2407.15420 |
| RAFT | https://arxiv.org/abs/2003.12039 |
| GMA | https://arxiv.org/abs/2104.02409 |
| BFlow | https://arxiv.org/abs/2203.13674 |
| UnFlow | https://arxiv.org/abs/1711.07837 |
| Softmax Splatting | https://arxiv.org/abs/2003.05534 |
| TAP-Vid 指标实现 | https://github.com/google-deepmind/tapnet |

### 20.3 预训练权重与数据入口

| 项目 | 链接或入口 | 说明 |
|---|---|---|
| ETAP | [ETAP_v1_cvpr25.pth](https://drive.google.com/file/d/18mnwu8CsrVJvDXeRtvU0Wgp6shdxn0HD/view?usp=drive_link)（[README](https://github.com/tub-rip/ETAP)） | 与官方 demo 和配置匹配的权重；CC BY-NC 4.0 |
| CoTracker v1 | [cotracker_stride_4_wind_8.pth](https://dl.fbaipublicfiles.com/cotracker/cotracker_stride_4_wind_8.pth) | 用于 §8.2 重建跟踪器时，迁移图像编码器和 transformer；需配 tag `v1.0` 的代码 |
| DOT 轨迹精化 | [movi_f_raft_patch_4_alpha.pth](https://huggingface.co/16lemoing/dot/resolve/main/movi_f_raft_patch_4_alpha.pth) | 本文推荐的初始化 |
| DOT 普通光流 | [cvo_raft_patch_8.pth](https://huggingface.co/16lemoing/dot/resolve/main/cvo_raft_patch_8.pth) | 用途不同，不能混为同一精化权重 |
| RAFT | [Google Drive 模型目录](https://drive.google.com/drive/folders/1sWDsfuZ3Up38EUQt7-JDTT1HcGHuJgvT)，或运行仓库的 `download_models.sh`（[官方仓库](https://github.com/princeton-vl/RAFT)） | v(·) 默认用 `raft-things.pth` |
| BFlow（MultiFlow） | [E_I_LU5_BD10.ckpt](https://download.ifi.uzh.ch/rpg/bflow/checkpoints/multiflow/E_I_LU5_BD10.ckpt) | 可选的连续时间光流参考基线 |
| GoPro | https://seungjunnah.github.io/Datasets/gopro | 原始图像与划分 |
| BS-ERGB | https://github.com/uzh-rpg/timelens-pp | 按官方数据说明获取 |
| MultiFlow | [train.tar](https://download.ifi.uzh.ch/rpg/bflow/multiflow/train.tar)、[val.tar](https://download.ifi.uzh.ch/rpg/bflow/multiflow/val.tar)（[BFlow 数据说明](https://github.com/uzh-rpg/bflow)） | 加载器见 BFlow 的 `data/multiflow2d/` |
| DSEC | https://dsec.ifi.uzh.ch/ | 独立光流评估 |
| TAP-Vid | https://tapvid.github.io/ | 点跟踪数据与指标 |
| EventKubric 生成 | https://github.com/tub-rip/ETAP/tree/main/data_pipeline | ETAP 预训练数据参考 |
| SNU-FILM | https://myungsub.github.io/CAIN | 测试集与划分 |

下载文件后记录本地 SHA256 与来源。依赖与权重的许可使用原仓库具体条款，不依据“学术复现”自动假定所有使用或再分发均被允许。

### 20.4 第一轮实施优先级

建议的实施顺序：

1. 完成时间/坐标契约和几何检查，包括 §17.2 新增的自我确认、支持类型、事件副本三项。
2. 接通 ETAP（按密度标定 `num_events`）、三态支持的区域传播和粗融合。
3. 比较 P0、P1-mix 和 P1，用 §17.3 的两种控制条件，确认 P1 的修正能力来自双向一致性。
4. 加入 Refine-Net 和一致性训练，L_flow 间距先取 g=2。
5. 需要目标时刻的独立修正能力时，再进入 P2 研究。

作者回复或新材料改变关键假设时，更新对应配置和实验说明，保留旧基线以便比较。
