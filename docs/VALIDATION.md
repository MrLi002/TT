# 固定 bins 版本验证记录（0.3.0）

本报告对应当前 TimeLens 风格固定 bins 输入。修改前的测试说明已归档为 `VALIDATION_before_fixed_bins.md`，不把旧前端验证混同本版。

## 1. 实际环境

Python 3.12、PyTorch 2.6.0+cpu、NumPy 2.3.5、OpenCV headless 5.0.0.93、scikit-image 0.26.0、SciPy 1.17.0、h5py 3.16.0。
当前环境没有 CUDA，不报告 GPU 速度/峰值显存，也没有完整数据集训练精度结论。

## 2. TimeLens 数值对照

实际读取 GitHub 的 `timelens/common/event.py` 和 `timelens/common/representation.py`，在临时环境执行上游对应函数。

- NPZ x/y/t/p、Nx1 字段、zero_one 极性、秒时间：读取后的四列事件与上游 `load_events` 完全一致，最大绝对误差 0。
- 同样事件、分辨率和明确区间边界下，bins=1/2/5/16/32/128 的原始体素输出最大绝对误差均为 0。
- 默认没有额外归一化；TimeLens 未明确处理的空数据、零长度子区间、字段别名和 map 索引类型做了显式处理。

数值结果与上游 blob SHA 记录在 `timelens_reference_validation.json`。
回归样例为 `tests/fixtures/timelens_voxel_golden.npz`，只包含输入和数值结果，不分发上游源码。

## 3. 自动化测试

```bash
python -m pytest tests -q --disable-warnings --junitxml=docs/pytest-results.xml
```

最终结果：**65 passed**。报告文件为 `pytest-results.xml`。

除原几何、相关、融合和梯度检查，本版重点覆盖：

- 2/5/16/128 个时间通道下的质量守恒、相邻时间通道分摊和单事件保留。
- 显式帧边界，不以事件首末时间拉伸时间轴。
- 固定箱数与相邻通道上下文的对应关系、零填充和空事件输入。
- 原始事件反转与 signed 体素时间翻转关系。
- timestamp/polarity 字段别名、Nx1 字段和 float64 可用精度。
- 可选 remapping 的整数索引与边界部分权重。
- bins 参数验证、CLI 覆盖和过时 5ms/事件数量字段拒绝。
- GT 原始时刻与体素输入时间轴独立，监督时按物理时间插值预测。
- 目标边界事件只归属左右子区间之一，不重复计数。
- 相同数值与 TimeLens 上游 golden 输出匹配。
- 实际网络在 bins=2/17/128 下创建相应长度的时间轴并完成前向。
- 旧混合密度完整 checkpoint 不能无声加载为新前端。

上游 RAFT 的 autocast/meshgrid 兼容性警告保留，不代表检查失败。

## 4. 命令行流程

已实际运行：

1. `inspect_events.py --bins 128`，输出 `[128,64,64]`，区间 20 ms，中心间隔 20/127 ms。
2. `train.py` 的 native VFI 路线，bins=16，两步训练及 checkpoint 保存。
3. `train.py --stage tracker` 的 native 路线，bins=16，原 GT 为 5 个时刻，两步训练。
4. ETAP 跟踪器训练接线，bins=16，随机初始化，一次更新；验证多窗与非节点 GT 的反向传播。
5. 跟踪指标评估，先将 16 个体素时刻的预测插值到 5 个实际 GT 时刻。
6. VFI 评测、诊断文件输出。
7. 加载新前端 checkpoint，以 bins=32 做任意时刻推理，包含 theta=0/0.37/1。
8. 断点续训：连续 3 步与 1 步后恢复至第 3 步，全部模型张量逐元素相同（atol=rtol=0）。

对应日志在 `fixed_bins_smoke_training_log.jsonl`；所有 smoke 数据均为接线数据，不是论文评测集。

## 5. 官方权重结构兼容

原始官方 ETAP 与 DOT 权重可以严格加载到保留的网络结构。
在 bins=16、context channels=10 的新时间体素上完成 CPU 交叉代理前向，输出有限。
记录见 `fixed_bins_weights_validation.json`。

**这只验证结构与计算流程，不表示 ETAP 原始混合密度权重已经适配时间体素。**
默认 VFI 配置要求先用 `tracker_etap.yaml` 微调，或使用重新训练的 native tracker。

## 6. 尚未完成的验证

- 新时间体素输入下的完整 ETAP 适配训练及真实 GoPro/BS-ERGB 精度。
- 全数据 TAP-Vid/DSEC 指标复现。
- GPU 显存、AMP 和 CUDA correlation 扩展。
- 直接加载旧混合密度 tracker 后的泛化效果；该初始化不能冒充已适配模型。

具体输入语义、权重迁移和参数命令见 `FIXED_BINS.md` 与根目录 README。
