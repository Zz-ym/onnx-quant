# 数据说明（data/）

## 一句话

`data/cifar10.npz` **没有随包分发**（体积约 30MB，且可完全重建）。
需要训练或需要真实精度评测时，跑一次：

```bash
python src/prepare_data.py --out data/cifar10.npz
```

约 1–3 分钟（取决于网络）。**只想验证 ONNX 能否加载/推理，不需要这个文件。**

## 为什么用 CIFAR-10，而不是 ImageNet

沙箱是 3 vCPU / 4GB / 无 GPU。实测 ResNet50@224 前向只有 **5.3 img/s**，
ImageNet 单 epoch 需 20+ 小时，5 个 epoch 的蒸馏流程不可行。
CIFAR-10 原生 32×32 把单 epoch 压到分钟级，**方法链路一字不改**
（蒸馏 → 导出 → 量化 → 统一评测），只有数据规模缩小。

为适配 32×32，`src/common.py: build_resnet()` 把 stem 的
`7×7/s2 conv + maxpool` 换成 `3×3/s1 conv`（否则 32×32 经 32 倍下采样只剩 1×1）。
这是**唯一**的结构改动，backbone 与分类头原样保留。

## 数据从哪来（prepare_data.py 的三级自动回退）

脚本按顺序尝试，任一成功即停：

1. **已有 npz** —— 若 `--out` 指向的文件已存在，直接复用，不重复下载。
2. **torchvision 官方源** —— `torchvision.datasets.CIFAR10(download=True)`，
   `data/` 目录下会生成 `cifar-10-batches-py/`。
3. **hf-mirror 镜像（HuggingFace 国内镜像）** —— 下载
   `uoft-cs/cifar10` 的 `train-00000-of-00001.parquet`，
   走 `https://hf-mirror.com`。官方源被墙/极慢时这一级生效。
   **本项目实际用的就是这一级**（当时官方源 16 路并发下载仍然超时）。

三级都失败时脚本会打印明确的排查提示并以非 0 退出，不会静默产出空文件。

## npz 内部布局

```python
import numpy as np
d = np.load("data/cifar10.npz")
d["train_x"].shape   # (40000, 32, 32, 3)  uint8    ← HWC，未归一化
d["train_y"].shape   # (40000,)            int64
d["val_x"].shape     # (10000, 32, 32, 3)  uint8
d["val_y"].shape     # (10000,)            int64
```

- **uint8 HWC 原样存储**，不做任何预处理。归一化在 `common.CifarNPZ.__getitem__`
  里逐样本做（`(x/255 - MEAN) / STD`，再 HWC→CHW）。
  这是被 OOM 逼出来的设计：早期把 50000 张转成 float32 CHW 常驻内存，
  40000×3×32×32×4B ≈ 600MB，加上 torch 副本直接触发 OOM Killed（发生过 3 次）。
- 均值方差用 CIFAR-10 统计值：
  `MEAN=(0.4914, 0.4822, 0.4465)`、`STD=(0.2470, 0.2435, 0.2616)`。
- 类别顺序（index 0..9）：
  `airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`。

## 40000 / 10000 是怎么切的（重要）

官方 CIFAR-10 是 `train 50000 + test 10000`。本项目**没有用官方 test**：

- 从官方 **train 50000 张**中用 `seed=42` 随机抽出 **10000 张作验证集**，
  剩下 **40000 张作训练池**（两者严格不重叠）。
- 原因：当时 HuggingFace 对 `test` split 限流，拿不到官方 test。
- 训练时 `train_distill.py --train-subset 12000` 再从 40000 里取**前 12000 张**
  （固定子集，不随机、可复现；--train-subset 0 表示用全部 40000）。

**口径后果（复述数字必须带上）**：
所有档位复用同一份 10000 张验证集，**横向对比完全成立**；
但因为不是官方 test split，**绝对精度不可对标 CIFAR-10 官方榜单**
（这也是为什么本项目 top1 是 88.x% 而不是常见的 94%+：一半数据没用来训练）。

## 校准集从哪来（quantize.py）

INT8 静态量化需要校准数据。本项目**不从验证集取**（避免信息泄漏），
而是取 `train_x` 的**最后 2048 张**（`--calib-size 2048`），
并**先除以 255 再减均值除方差**（早期漏了 `/255`，
校准数据尺度差了 255 倍，导致量化参数全错、精度崩到随机水平，
这是一个已修复的真实 bug，记在 `docs/PROJECT_STATE.md`）。

## 重建需要多久 / 占多少空间

| 项目 | 值 |
|---|---|
| 下载量 | 约 160MB（parquet，含镜像开销） |
| npz 体积 | 约 30MB |
| 耗时 | 1–3 分钟（镜像） |
| 内存峰值 | < 400MB |

## 不想下载数据也能做的事

- `python selfcheck.py` —— 用随机张量验证四个 ONNX 可加载、可推理、后端是 CPU EP。
  **不含精度**，纯结构/环境校验。
- 直接用 `models/` 下四个 ONNX 做单张图片推理（见 `README.md` 的「最小可用示例」）。
  注意输入必须是 `1×3×32×32` 的 float32，且已按上面的 MEAN/STD 归一化。
