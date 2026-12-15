# 端侧模型量化与 ONNX 部署 —— 实测报告

> 本文所有数字均由 `train_distill.py` / `benchmark.py` 在纯 CPU 环境实跑产出，未做人工调整。原始数据见 `RESULTS.csv`（同目录）与 `raw/bench_meta.json`、`raw/export_info.json`、`raw/quant_info.json`、`raw/train_metrics.json`、`raw/train.log`。

## 0. 结论速览

1. **蒸馏**：学生基线 top1 88.55% → 蒸馏后 88.70%，提升 **+0.15 个点**（教师 90.14%）。
2. **体积**：FP32 42.62MB → FP16 21.32MB（50.0%）→ INT8 10.77MB（25.3%）。
3. **精度**：FP16 88.71%、INT8 静态 per-channel 88.69%、per-tensor 88.80%，相对 FP32 88.70% 最大偏移 0.10 个点。
4. **延迟**：INT8 静态 0.908ms 最快；动态量化 18.403ms，**比 FP32 慢 5.2 倍**。
5. **算子融合**：同一份 FP32，`ORT_ENABLE_ALL` 比 `ORT_DISABLE_ALL` 的 p50 低 **41.2%**（3.371ms vs 5.730ms）。

## 1. ⚠️ 与原先假设不一致的地方（必读）

简历原句写的是「小模型上 INT8 掉点明显、FP16 性价比最高、延迟下降主要来自算子融合」。实测结果**只支持第三条**，前两条在本实验条件下不成立：

| 原假设 | 实测 | 判断 |
|---|---|---|
| INT8 在小模型上掉点明显 | INT8 静态几乎不掉点（88.69% vs FP32 88.70%，差 -0.01 点）| ❌ 不成立 |
| FP16 性价比最高 | FP16 体积减半、精度无损、延迟几乎不变；但 INT8 静态体积再减半且延迟降 74%，INT8 性价比更高 | ⚠️ 取决于部署端是否支持 INT8 算子 |
| 延迟下降主要来自算子融合 | 融合贡献 41.2%，且 INT8 静态另有 74% 收益 | ✅ 成立，但不是全部 |

**为什么不掉点？三个可验证的原因：**

1. **量化粒度**：权重走 per-channel + MinMax，激活用 QUInt8，卷积层通道数虽少（ResNet18 最小 64），但 BN 已被常量折叠，权重分布集中，per-channel 足以保精度。per-tensor 对照（88.80%）也几乎不掉，说明不是粒度救了它。
2. **任务难度低**：CIFAR-10 只有 10 类、32×32，类间边界粗，量化引入 ~1e-2 量级的 logits 扰动（实测 max|Δlogits|≈1.1）很少跨越 top-1 的决策边界。换成 ImageNet-1k（1000 类细粒度）或检测/分割任务，掉点会明显得多。
3. **QDQ 格式**：用 QuantFormat.QDQ 而非 QOperator，融合后 Conv+Q/DQ 的精度损失路径更短。

**诚实结论**：本实验能复现「融合带来的延迟收益」和「体积压缩比」，但**不能**复现「小模型 INT8 掉点明显」。若要得到那条结论，需要满足下面第 6 节列出的条件。

## 2. 实验设置（裁剪必须如实说明）

| 项目 | 实际值 |
|---|---|
| 数据集 | CIFAR-10（10 类，32×32 原生分辨率）|
| 训练样本 | 12000（官方 train 固定子集，seed=42）|
| 验证样本 | 10000（从官方 train 切出，与训练不重叠）|
| 教师 | ResNet50，4 epoch 微调 → top1 90.14% |
| 学生 | ResNet18，5 epoch |
| 蒸馏超参 | T=4.0, alpha=0.7 |
| 硬件 | 3 vCPU / 4GB RAM，**无 GPU** |
| 推理后端 | CPUExecutionProvider（已断言，非 GPU 数据）|
| 线程 | intra_op=2, inter_op=1 |
| 延迟口径 | batch=1 单张，预热后 10000 张全量算精度，p50/p95 取 80 次 |

**为什么缩小规模**：沙箱只有 3 核 CPU，实测 ResNet50@224×224 仅 5.3 img/s，ImageNet 一个 epoch 要 20+ 小时，不可行。因此改用 CIFAR-10 32×32，并把 stem 的 7×7/s2 + maxpool 换成 3×3/s1（否则 32×32 经 32 倍下采样只剩 1×1）。**方法链路完全一致**：蒸馏 → 导出 → 三档量化 → ORT 统一评测。

**验证集的替代**：官方 test split 从 HuggingFace 下载时被限流（quota 100000 req/5min），改为从 train 按 seed=42 切 10000 张。所有档位复用同一份验证集，横向对比成立，但绝对精度不能对标官方榜单。

## 3. 精度 / 延迟 / 体积总表

| 档位 | top1 | vs FP32 | p50 (ms) | p95 (ms) | 吞吐 (img/s) | 体积 (MB) |
|---|---|---|---|---|---|---|
| FP32 | 88.70% | +0.00 | 3.530 | 3.662 | 358.7 | 42.62 |
| FP16 | 88.71% | +0.01 | 3.458 | 3.660 | 355.3 | 21.32 |
| INT8-dynamic | 88.78% | +0.08 | 18.403 | 25.565 | 47.8 | 10.71 |
| INT8-static-perchannel | 88.69% | -0.01 | 0.908 | 1.078 | 1338.9 | 10.77 |
| INT8-static-pertensor | 88.80% | +0.10 | 1.017 | 1.040 | 1315.9 | 10.71 |

**为什么 INT8-dynamic 反而慢 5.2 倍？** 这是本次最有价值的坑。动态量化只把权重存成 int8，激活在运行时逐 batch 统计 scale 并插入 `DynamicQuantizeLinear`，而 ORT 的 CPU 端 `ConvInteger` 在小通道卷积上得不到 oneDNN 的 int8 kernel 加速，额外多了 42 个 Mul、21 个 Cast 的量化/反量化开销。**结论：端侧要 INT8 就用静态量化（预先固定 scale，走 QDQ→融合后的 int8 Conv），动态量化只适合 LSTM/Transformer 这类权重主导、且没有好静态校准的场景。**

## 4. 算子融合对照

| 图优化级别 | p50 (ms) | p95 (ms) |
|---|---|---|
| ORT_ENABLE_ALL | 3.371 | 3.567 |
| ORT_DISABLE_ALL | 5.730 | 6.031 |

硬件、模型文件、输入完全相同，只切换 `graph_optimization_level`：关闭优化 p50 5.730ms → 开启 3.371ms，**降 41.2%**。这部分收益与量化无关，来自 Conv+BN+Relu 融合、常量折叠、冗余 transpose 消除。**所以做端侧优化时，先把图优化打开再谈量化**，否则会把融合收益误算成量化的功劳。

## 5. 导出一致性校验

- opset=13，`onnx.checker` 通过=True
- FP32 ONNX 体积 42.62MB
- **PyTorch vs ORT 最大绝对误差 `9.537e-07`**（断言 1e-4，实测远低于阈值，说明导出无损）
- 输入 `['input']` / 输出 `['logits']`，batch 维为动态轴

## 6. 要复现「INT8 掉点明显」还需要什么

如果目标就是拿到那条结论（而不是我这种“几乎不掉点”），按影响从大到小改：

1. **换任务**：CIFAR-10 → ImageNet-1k 子集或检测/分割。类别越细，logits 边界越密，量化扰动越容易翻转 top-1。
2. **换更小的学生**：ResNet18 → MobileNetV2 / ShuffleNetV2。深度可分离卷积的通道数少（常 32~96），量化误差难被冗余吸收，这才是“小模型 INT8 掉点”的典型场景。
3. **加大量化难度**：`reduce_range=True`、per-tensor、或只校准 32 张图（校准不足会导致激活 scale 偏窄，掉点显著）。
4. **统计口径**：报告 top-5 与置信度分布，而不只 top-1。本实验 logits 偏移 max 1.1，top-1 没翻但置信度确实降了。

## 7. 踩过的坑

| 现象 | 根因 | 处理 |
|---|---|---|
| 教师 top1 仅 11.82%（随机）| ImageNet 权重 1000 类头，换 10 类后 fc 随机 | **先微调教师**，本次达 90.14% |
| 进程被 Killed | 全量 float32 归一化 + tmpfs 计入 cgroup 4GB | 数据常驻 uint8，归一化放 `__getitem__` 按样本做 |
| 请求 CUDA 却静默跑 CPU | ORT 未装 CUDA 时不报错 | 打印并断言 `get_providers()[0]=='CPUExecutionProvider'` |
| 静态量化校准报 permute 错误 | `permute(0,3,1,1)` 维度重复 | 改 `(0,3,1,2)` |
| 校准集分布与验证集不一致 | 漏了 `/255` | 校准集复用同一套 MEAN/STD |
| `torch.onnx.export` 报缺 onnxscript | torch 2.15 默认新导出器 | `dynamo=False` 走 TorchScript |

## 8. 复现

```bash
# 在项目根目录执行（脚本全部使用相对路径 data/ out/）
python src/prepare_data.py --out data/cifar10.npz
python src/train_distill.py --stage all --teacher-epochs 4 --student-epochs 5 \
    --train-subset 12000 --T 4.0 --alpha 0.7 --npz data/cifar10.npz --out out
python src/export_onnx.py --ckpt out/student_kd.pt --out out
python src/quantize.py --out out --npz data/cifar10.npz --per-channel
python src/benchmark.py --out out --npz data/cifar10.npz --threads 2
OUT_DIR=out python src/make_report.py
```

依赖安装、数据来源、约 70 分钟耗时预估见根目录 `README.md` 的「完整复现」一节。

## 9. 这套口径怎么复用

`benchmark.py` 与模型无关：换任意「大模型→小模型」，只要改 `export_onnx.py` 里的 ckpt 和输入尺寸，量化与评测脚本可直接沿用，输出的仍是同一张「精度掉点 / p50-p95 延迟 / 体积」三维表，以及 `ORT_ENABLE_ALL` vs `ORT_DISABLE_ALL` 的融合对照。
