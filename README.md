# 端侧模型量化与 ONNX 部署

> 教师 ResNet50 蒸馏 → 学生 ResNet18 → 导出 ONNX → FP32 / FP16 / INT8 量化
> → ONNX Runtime 统一评测（精度掉点 / p50·p95 延迟 / 模型体积）。
>
> **这是一个已经真实跑通的工程 + 真实实验数据，不是示例模板。**
> 带着这个文件夹的 AI 助手请先读 [`AGENTS.md`](AGENTS.md)。

---

## 30 秒上手（不需要数据、不需要训练）

```bash
pip install onnx onnxruntime onnxconverter-common numpy
python selfcheck.py
```

期望结尾 `结果: 全部通过 ✅`。它会加载 `models/` 下四个 ONNX、
断言后端是 `CPUExecutionProvider`、打印各档延迟量级。

---

## 实测结果（10000 张验证集，纯 CPU，batch=1，threads=2）

| 档位 | top1 | vs FP32 | p50 (ms) | p95 (ms) | 体积 (MB) |
|---|---|---|---|---|---|
| FP32 | 88.70% | +0.00 | 3.530 | 3.662 | 42.62 |
| FP16 | 88.71% | +0.01 | 3.458 | 3.660 | 21.32 |
| INT8-dynamic | 88.78% | +0.08 | **18.403** | 25.565 | 10.71 |
| INT8-static (per-channel) | 88.69% | −0.01 | **0.908** | 1.078 | 10.77 |
| INT8-static (per-tensor) | 88.80% | +0.10 | 1.017 | 1.040 | 10.71 |

- **蒸馏**：学生基线 88.55% → 蒸馏 **88.70%（+0.15 点）**；教师 90.14%
- **算子融合**：同一份 FP32，`ORT_ENABLE_ALL` **3.371ms** vs `ORT_DISABLE_ALL` **5.730ms** → **−41.2%**
- **导出一致性**：PyTorch vs ORT `max|Δ|` = **9.54e-07**（断言阈值 1e-4）
- 体积：42.62 → 21.32（**50.0%**）→ 10.77 MB（**25.3%**）

### 三条值得写进简历 / 汇报的结论

1. **动态量化在端侧是个陷阱**：INT8-dynamic 比 FP32 **慢 5.2 倍**。
   它只把权重存 int8、激活逐 batch 现算 scale，ORT CPU 端 `ConvInteger`
   吃不到 oneDNN 的 int8 kernel，还多出 42 个 Mul / 21 个 Cast 反量化。
   → 端侧要 INT8 必须用**静态量化**（0.908ms，比 FP32 快 3.9 倍）。
2. **先开图优化，再谈量化**：融合单独就贡献 **41.2%** 的延迟下降。
   不做 `ENABLE_ALL / DISABLE_ALL` 对照，很容易把这部分收益错算成量化的功劳。
3. **INT8 并非必然掉点**：本实验 INT8 静态只掉 **−0.01 点**（per-tensor 甚至 +0.10）。
   「小模型 INT8 掉点明显」这句**在本实验条件下不成立**，
   详见 [`docs/REPORT.md`](docs/REPORT.md) 第 6 节（要复现掉点该换什么条件）。

---

## 目录

```
.
├── AGENTS.md               ★ 给 AI 的交接入口（零上下文可接手）
├── README.md               本文件：给人类看的一页版
├── selfcheck.py            30 秒环境自检（无数据依赖）
├── requirements.txt        依赖 + 已验证版本号
├── data/
│   └── README_DATA.md      数据来源、npz 布局、40000/10000 怎么切
├── docs/
│   ├── REPORT.md           完整实测报告（含与假设不符之处的分析）
│   ├── RESULTS.csv         评测原始数据（一行一档位，机器可读）
│   ├── PROJECT_STATE.md    决策记录 / 踩坑史 / 未完成项 / 扩展指引
│   └── raw/                各阶段原始 json 与训练日志（数字可追溯凭据）
├── models/                 四个已量化好的 ONNX，可直接加载
│   ├── resnet18_fp32.onnx          42.62 MB
│   ├── resnet18_fp16.onnx          21.32 MB
│   ├── resnet18_int8_dynamic.onnx  10.71 MB
│   └── resnet18_int8_static.onnx   10.77 MB  (per-channel)
└── src/                    7 个脚本，按流水线顺序
    ├── common.py           数据/模型/预处理，统一口径（uint8 常驻 + 按样本归一化）
    ├── prepare_data.py     CIFAR-10 → npz（三级自动回退：已有 → 官方源 → hf-mirror）
    ├── train_distill.py    教师微调 + 学生 CE 基线 + 学生蒸馏（唯一差异是教师信号）
    ├── export_onnx.py      导出 FP32 + onnx.checker + vs PyTorch 数值一致性断言
    ├── quantize.py         FP16 / INT8-dynamic / INT8-static（QDQ，校准集取训练集切片）
    ├── benchmark.py        统一评测：精度/延迟/体积 + 融合对照，断言只跑在 CPU EP
    └── make_report.py      从 json 汇总出 REPORT.md（数字不手填）
```

---

## 最小可用示例：用已有 ONNX 推理一张图

```python
import numpy as np, onnxruntime as ort
from PIL import Image

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD  = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
CLASSES = ["airplane","automobile","bird","cat","deer",
           "dog","frog","horse","ship","truck"]

sess = ort.InferenceSession("models/resnet18_int8_static.onnx",
                            providers=["CPUExecutionProvider"])

img = Image.open("your_32x32.png").convert("RGB").resize((32, 32))
x = np.asarray(img, dtype=np.float32) / 255.0        # ← 一定先 /255
x = (x - MEAN) / STD
x = np.transpose(x, (2, 0, 1))[None]                 # HWC → NCHW
logits = sess.run(None, {"input": x})[0][0]
print(CLASSES[int(logits.argmax())], logits.max())
```

输入签名固定为 `input: float32 [batch,3,32,32]`，输出 `logits: [batch,10]`，opset 13。

---

## 完整复现（需要数据 + torch，约 70 分钟 / 3 核 CPU）

```bash
# 0) 依赖（评测最小集 + 训练集）
pip install -r requirements.txt
pip install torch==2.15.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu

# 1) 数据：CIFAR-10 → npz（三级自动回退，约 1–3 分钟）
python src/prepare_data.py --out data/cifar10.npz

# 2) 训练：教师微调 4ep + 基线 5ep + 蒸馏 5ep（12000 张子集）
python src/train_distill.py --stage all --teacher-epochs 4 --student-epochs 5 \
    --train-subset 12000 --T 4.0 --alpha 0.7 --npz data/cifar10.npz --out out

# 3) 导出 FP32 + 一致性校验（自动下载预训练权重）
python src/export_onnx.py --ckpt out/student_kd.pt --out out

# 4) 量化三档（--per-channel 给静态量化）
python src/quantize.py --out out --npz data/cifar10.npz --per-channel

# 5) 统一评测（会断言 CPUExecutionProvider）
python src/benchmark.py --out out --npz data/cifar10.npz --threads 2

# 6) 汇总报告（数字全部从 json 读取，不手填）
OUT_DIR=out python src/make_report.py
```

所有脚本默认路径都是**相对路径**（`data/`、`out/`、`downloads/`），
解压到任意目录即可运行，无写死的绝对路径。

---

## 关于规模的说明（复述数字时请务必带上）

沙箱为 3 vCPU / 4GB / 无 GPU。实测 ResNet50@224 仅 **5.3 img/s**，
ImageNet 单 epoch 需 20+ 小时，故改用 **CIFAR-10 原生 32×32**，
并把 stem 的 `7×7/s2 + maxpool` 换成 `3×3/s1`（否则 32×32 下采样 32 倍只剩 1×1）。
**方法链路完全一致**（蒸馏 → 导出 → 量化 → 统一评测），只是数据规模缩小。

- 训练子集 **12000 张**，教师 4 epoch、学生 5 epoch
- 验证集 **10000 张从官方 train 按 seed=42 切出**（官方 test split 当时被 HF 限流），
  所有档位复用同一份 → **横向对比成立，绝对精度不可对标 CIFAR-10 官方榜单**
- 所有延迟为 **batch=1、纯 CPU、threads=2**，**不是 GPU 数据**。
  绝对数值随宿主机负载漂移（同一份 FP32 曾测到 3.53ms 与 6.11ms），
  **跨进程/跨机器的绝对延迟不可直接比较**。

---

## 环境（已验证版本）

`python 3.12.13` / `onnx 1.23.2` / `onnxruntime 1.32.0` /
`onnxconverter-common 1.16.0` / `numpy 2.5.5` /
`torch 2.15.0+cpu` / `torchvision 0.29.2+cpu`

只做加载与评测**不需要 torch**；复现训练才需要。
不需要 GPU、CUDA，也不需要 `onnxscript`（导出显式用 `dynamo=False` 走 TorchScript）。

---

## 延伸阅读

- **想知道为什么代码长这样** → [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md)（16 条真实踩坑）
- **想看逐条数据分析** → [`docs/REPORT.md`](docs/REPORT.md)
- **想换自己的模型/数据** → [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md) 第 4 节
- **想接手的 AI 助手** → [`AGENTS.md`](AGENTS.md)
