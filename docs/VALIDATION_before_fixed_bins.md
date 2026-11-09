# 本次验证记录

## 验证范围

这份记录用于说明源码的可运行性和几何/梯度检查，不是论文精度复现结果。
没有 GoPro、BS-ERGB、DSEC 或 TAP-Vid 完整训练数据在此环境中参与训练。

## 环境

| 项目 | 版本 |
|---|---|
| Python | 3.12 |
| PyTorch | 2.6.0+cpu |
| NumPy | 2.3.5 |
| OpenCV headless | 5.0.0.93 |
| scikit-image | 0.26.0 |
| SciPy | 1.17.0 |
| h5py | 3.16.0 |
| einops | 0.8.2 |
| Pillow | 13.0.0 |
| PyYAML | 6.0.3 |
| pytest | 9.2.0 |

## 自动化测试

执行：

```bash
python -m pytest tests -q --disable-warnings --junitxml=docs/pytest-results.xml
```

最终结果：**32 passed**。原始 JUnit 结果见同目录 `pytest-results.xml`。
上游 RAFT 存在 autocast/meshgrid 的兼容性警告；这些警告不表示测试失败。

覆盖内容：

- 零流、平移方向、反转几何覆盖、极低可见性加权反转。
- 三态支持映射，目标域占比在有覆盖处和为 1。
- splat 对输入及位移的有效梯度。
- 全分辨率到特征网格的位移缩放。
- 空事件、单事件、极性、双次反转、ETAP 输入副本。
- 微秒到秒转换的帧间隔边界、H5 分时读取。
- all-pairs 与 local_torch 的数值和梯度对照。
- DOT 适配器与未修改上游网络在相同输入下的一致性。
- 全无效代理不改变初始流。
- native tracker 的滑窗训练、精确锚点、有效梯度。
- ETAP 短序列补窗后输出裁回原时序。
- 完整 P1 网络反向传播及冻结 tracker 无梯度。
- P0 时间分摊、弧长分摊、P1-mix 和粗流模式的奇数尺寸输入及反向传播。
- 同一参考坐标上的教师流采样，包括空间变化的教师流。
- 数据索引、相对事件时间、目标间距、单中间帧回退。
- DSEC uint16 PNG 解码。
- MultiFlow 固定参考累计位移转换，不重复积分。
- 基于规范标注的点跟踪指标及可恢复采样器。

## 官方预训练权重实际加载

已从官方入口取得以下权重并执行严格 state_dict 加载：

| 权重 | SHA256 |
|---|---|
| ETAP_v1_cvpr25.pth | `e40bbba52275572909422ecb2d00998fa53f22c24e3dd8ea71f0b01e75d55510` |
| movi_f_raft_patch_4_alpha.pth | `ae2b478a99f1948384c237f0935eff2a61be4f7b736493c922b2fb5223117fb9` |

在 CPU、64×64 合成接线样例上运行：ETAP 6 次更新、DOT 4 次更新、local_torch 相关、交叉代理，输出 `[1,3,64,64]`，无非有限值。
机器可读记录见 `official_weights_validation.json`。权重二进制不打入源码包，下载脚本会校验以上哈希。

这项验证只证明权重兼容和前向流程运行，不是事件数据质量或跟踪精度结论。
RAFT 教师已使用相同上游结构验证随机权重的冻结、前向与训练接线；未下载官方 RAFT 权重进行精度评估。

## 命令行端到端检查

已实际执行：

1. 合成样例生成。
2. VFI 无教师训练与 checkpoint 保存。
3. 开启冻结 RAFT 一致性项的一步训练。
4. native tracker 训练及原始权重导出。
5. 光流监督预热及权重导出。
6. VFI 按帧/序列评测与诊断图保存。
7. theta=0、0.37、1 任意时刻推理。
8. 独立光流评估与点跟踪评估。
9. 可编辑安装的 pyproject 构建。
10. 源码 compileall 检查。

合成样例事件是显式标注的随机接线输入，不把其指标当作模型性能。

## 断点续训检查

比较以下两种 CPU 运行：

- 连续训练 3 步；
- 使用同样的 3 步 scheduler 计划，训练 1 步保存，再恢复至第 3 步。

逐个模型张量采用 `atol=0, rtol=0` 比较，结果完全相同；恢复了优化器、学习率调度器和数据采样进度。
日志样本在本目录 `smoke_training_log.jsonl`。
CUDA scatter_add 可能非确定，因此不将该结果外推为所有 GPU 下的逐位一致保证。

## 尚未验证

- CUDA 扩展构建、GPU AMP、GPU 峰值显存与速度。
- 真实 BS-ERGB 原始坐标/时间/标定文件的具体版本。
- 全数据训练后的 PSNR/SSIM/EPE/AJ。
- P2、GMA、仿射传播等后续研究方法。

需要进一步验证的项目已明确列出，没有通过替换随机权重、伪造 GT 或输出固定结果来绕过。
