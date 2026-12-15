# AGENTS.md —— 交给 AI 接手的入口文件

> **如果你是接手的 AI 助手，先读这一份，再读其他。**
> 这个文件的目的：让你在**零上下文**的情况下，5 分钟内知道这是什么、什么状态、
> 哪些能信、哪些不能信、下一步该做什么、以及绝对不要做什么。

---

## 1. 一句话说明

这是一个**已经真实跑通**的端侧模型压缩项目：把 ResNet50 蒸馏到 ResNet18，
导出 ONNX 并产出 FP32 / FP16 / INT8 三档量化，用 ONNX Runtime 在同一口径下
测「精度掉点、推理延迟、模型体积」三个维度。

**当前状态：已完成并有实测数据。不是待实现的计划，也不是示例模板。**

## 2. 先跑这条命令验证环境（30 秒）

```bash
pip install onnx onnxruntime onnxconverter-common numpy
python selfcheck.py
```

期望输出结尾是 `结果: 全部通过 ✅`（退出码 0）。
它会加载 `models/` 下四个 ONNX、断言后端是 `CPUExecutionProvider`、
打印各档延迟量级。**如果这步不过，后面的复现步骤都会失败，先修这个。**

不需要 GPU、不需要训练数据、不需要重新训练。

## 3. 目录结构

```
.
├── AGENTS.md            ← 你正在读的交接文件
├── README.md            给人类看的一页版说明 + 结论摘要
├── selfcheck.py         30 秒环境自检（无数据依赖）
├── requirements.txt     依赖与已验证的版本
├── data/
│   └── README_DATA.md   数据从哪来、怎么重建（npz 未随包分发，需重新生成）
├── docs/
│   ├── REPORT.md        ★ 完整实测报告（含与假设不符之处的分析）
│   ├── RESULTS.csv      评测原始数据（一行一档位）
│   ├── PROJECT_STATE.md 决策记录、踩坑史、未完成项、扩展指引
│   └── raw/             各阶段原始 json / 训练日志
├── models/              四个已量化好的 ONNX（可直接加载）
│   ├── resnet18_fp32.onnx          42.62 MB
│   ├── resnet18_fp16.onnx          21.32 MB
│   ├── resnet18_int8_dynamic.onnx  10.71 MB
│   └── resnet18_int8_static.onnx   10.77 MB
└── src/                 7 个脚本，按流水线顺序
    ├── common.py        数据/模型/预处理，统一口径
    ├── prepare_data.py  CIFAR-10 → npz（多源自动回退）
    ├── train_distill.py 教师微调 + 学生基线 + 学生蒸馏
    ├── export_onnx.py   导出 FP32 + 一致性断言
    ├── quantize.py      FP16 / INT8-dynamic / INT8-static
    ├── benchmark.py     统一评测 + 融合对照
    └── make_report.py   从 json 汇总出 REPORT.md
```

## 4. 实测结论（这些数字是真的，可复述）

| 档位 | top1 | vs FP32 | p50 (ms) | p95 (ms) | 体积 (MB) |
|---|---|---|---|---|---|
| FP32 | 88.70% | +0.00 | 3.530 | 3.662 | 42.62 |
| FP16 | 88.71% | +0.01 | 3.458 | 3.660 | 21.32 |
| INT8-dynamic | 88.78% | +0.08 | 18.403 | 25.565 | 10.71 |
| INT8-static (per-channel) | 88.69% | −0.01 | 0.908 | 1.078 | 10.77 |
| INT8-static (per-tensor) | 88.80% | +0.10 | 1.017 | 1.040 | 10.71 |

> ⚠️ per-tensor 那一档的 **ONNX 文件已丢失**（沙箱替换所致），
> 数值仍保存在 `docs/RESULTS.csv` 第 5 行。要重建见 `docs/PROJECT_STATE.md` 3.1。
> 另外 `models/` 下只有 4 个文件，与上表 5 行不对应，这是预期状态。

- 蒸馏：学生基线 88.55% → 蒸馏 **88.70%（+0.15 点）**；教师 90.14%
- 算子融合：同一份 FP32，`ORT_ENABLE_ALL` **3.371ms** vs `ORT_DISABLE_ALL` **5.730ms**，融合贡献 **−41.2%**
- 导出一致性：PyTorch vs ORT 最大绝对误差 **9.54e-07**（断言阈值 1e-4）

完整表格与逐条分析见 `docs/REPORT.md`；机器可读数据见 `docs/RESULTS.csv`。

## 5. ⚠️ 三条必须知道的「反直觉」结论

这三条是这个项目最有价值的部分，也是**最容易被误传**的部分。
如果你要向上汇报或改写文案，务必保留限定条件。

### 5.1 「小模型 INT8 掉点明显」在本实验中**不成立**

实测 INT8 静态只掉 **−0.01 点**（per-tensor 甚至 +0.10 点）。原因是：
CIFAR-10 只有 10 类、边界粗；ResNet18 最小通道数 64，冗余足够；
QDQ + per-channel 已经把误差压得很小。

**不要**把这句写成"已复现"。若确实要得到掉点结论，需按 `docs/REPORT.md`
第 6 节换条件（ImageNet 细粒度 / MobileNetV2 深度可分离卷积 /
`reduce_range=True` / 校准集缩到 32 张）。

### 5.2 「FP16 性价比最高」需要**限定条件**才成立

FP16 体积减半、精度无损、延迟几乎不变（3.458 vs 3.530ms），确实很稳。
但 INT8 静态**更小（10.77MB）且更快（0.908ms，快 3.9 倍）**。
所以正确表述是：
- 目标硬件**只支持 fp16/浮点**，或缺少 int8 算子 → **FP16 性价比最高**（稳妥、零精度风险）
- 目标硬件**支持 int8 卷积**（多数 ARM/x86 端侧 NPU 与 oneDNN 都支持）→ **INT8 静态更优**
- 在**本 CPU 环境**下，INT8 静态是三者中最快的，所以"FP16 性价比最高"这句不能无条件说。

### 5.3 INT8 **动态**量化在端侧是个陷阱

INT8-dynamic 比 FP32 **慢 5.2 倍**（18.403ms vs 3.530ms）。
原因：它只把权重存 int8，激活在运行时逐 batch 统计 scale，
ORT CPU 端 `ConvInteger` 吃不到 oneDNN 的 int8 kernel，
还多出 42 个 Mul / 21 个 Cast 的反量化开销。

**这条可以直接写进简历/汇报**：端侧要 INT8 必须用静态量化；
动态量化只适合 LSTM/Transformer 这类权重主导、且拿不到好校准集的场景。

## 6. 实验规模的裁剪（复述数字时必须带上）

这些不是"简化"，是**必须声明的口径边界**：

1. **数据集**：用 CIFAR-10 原生 **32×32**，不是 ImageNet 224×224。
   原因：当时沙箱只有 3 核 CPU、无 GPU，实测 ResNet50@224 仅 5.3 img/s，
   ImageNet 单 epoch 需 20+ 小时，不可行。
   为适配 32×32，`common.build_resnet` 把 stem 的 7×7/s2 + maxpool
   换成 3×3/s1（否则 32×32 下采样 32 倍只剩 1×1）。**方法链路不变。**
2. **训练子集**：12000 张（官方 train 的固定子集），教师 4 epoch、学生 5 epoch。
3. **验证集**：从官方 train 按 seed=42 切出 10000 张，与训练不重叠。
   官方 test split 当时被 HuggingFace 限流。所有档位复用同一份，
   **横向对比成立，但绝对精度不可对标 CIFAR-10 官方榜单。**
4. **延迟**：batch=1 单张、纯 CPU、`intra_op_num_threads=2`，不含预处理。
   **绝对不是 GPU 数据。** 绝对数值随宿主机负载波动（同一份 FP32 在不同沙箱
   曾测到 3.53ms 与 6.11ms），**跨进程/跨机器的绝对延迟不可直接比较**，
   要比较请在同一个进程、同一轮内完成。

## 7. 下一步能做什么（按价值排序）

1. **迁移到真实端侧规模**（最有价值）：把 `src/export_onnx.py` 的 ckpt 换成
   你手上的 224×224 模型，`benchmark.py` 与 `quantize.py` 无需改动即可复用，
   立刻得到可写进简历的真实数字。注意 ImageNet 需要 GPU 训练。
2. **补 MobileNetV2 对照**：深度可分离卷积通道数少，才能复现"小模型 INT8 掉点"。
3. **加端侧实测**：把 ONNX 放到手机/NPU 上用其自带 runtime 测，比 CPU 模拟更有说服力。
4. **扩到检测/分割**：量化对回归头的破坏通常远大于分类头，掉点会更明显。

**不要做的事**：
- 不要为了"凑出"简历原句而篡改 `docs/RESULTS.csv` 或伪造掉点。
  真实数据里"没掉点"本身就是一个有价值的工程发现。
- 不要把 CPU 延迟标成 GPU 延迟，或省略"32×32 / CIFAR-10"这个前提。
- 不要删除 `docs/raw/` 下的原始 json —— 那是数字可追溯的唯一凭据。

## 8. 复现全链路（需要数据，约 70 分钟 / 3 核 CPU）

```bash
# 0) 依赖
pip install -r requirements.txt

# 1) 数据（多源自动回退：torchvision 官方源 → hf-mirror）
python src/prepare_data.py --out data/cifar10.npz

# 2) 训练：教师微调 4ep + 基线 5ep + 蒸馏 5ep
python src/train_distill.py --stage all --teacher-epochs 4 --student-epochs 5 \
    --train-subset 12000 --T 4.0 --alpha 0.7 --npz data/cifar10.npz --out out

# 3) 导出 FP32 + 一致性校验（会自动下载预训练权重）
python src/export_onnx.py --ckpt out/student_kd.pt --out out

# 4) 四档量化
python src/quantize.py --out out --npz data/cifar10.npz --per-channel

# 5) 统一评测（断言 CPUExecutionProvider）
python src/benchmark.py --out out --npz data/cifar10.npz --threads 2

# 6) 汇总报告
OUT_DIR=out python src/make_report.py
```

脚本默认路径都是**相对路径**（`data/`、`out/`、`downloads/`），
clone 到任意目录即可运行，无写死的绝对路径。

## 9. 读代码的推荐顺序

想理解「为什么这么设计」，按这个顺序读注释，每处都写了被否决的方案和原因：

1. `src/common.py` —— 为什么数据常驻 uint8、归一化放进 `__getitem__`（OOM 教训）
2. `src/train_distill.py` 文件头 —— 为什么教师必须先微调（否则 top1 只有 11.8%）
3. `src/export_onnx.py` —— 为什么导出后必须做数值一致性断言
4. `src/quantize.py` —— 校准集为什么取训练集切片、`keep_io_types=True` 的作用
5. `src/benchmark.py` 文件头 —— 三条评测纪律（后端断言/预热/同口径）
6. `docs/PROJECT_STATE.md` —— 完整踩坑史与未完成项

## 10. 环境已验证版本

`python 3.12` / `torch 2.15.0+cpu` / `torchvision 0.29.2+cpu` /
`onnx 1.23.2` / `onnxruntime 1.32.0` / `onnxconverter-common 1.16.0` / `numpy 2.5.5`

只评测不改模型的话，**不需要装 torch**（`selfcheck.py` 只依赖 onnx/ort/numpy）。
需要完整复现训练才装 torch。
