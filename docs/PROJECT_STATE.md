# PROJECT_STATE.md —— 决策记录、踩坑史、未完成项

> 这份文件回答的是：**为什么现在长这样？**
> 每一条「看起来奇怪」的设计，几乎都是某次事故逼出来的。
> 如果你要改代码，先读对应小节，能省掉一次 OOM 或一次白跑 70 分钟。

---

## 1. 关键决策与「被否决的方案」

### 1.1 数据常驻内存的格式：uint8 HWC ＋ 按样本归一化（否决：float32 CHW 预处理）

**否决方案**：`prepare_data.py` 里一次性把 50000 张转成 `float32` 的 `N×3×32×32`，
归一化后存 npz 或直接用 `TensorDataset`。

**为什么否决**：`40000 × 3 × 32 × 32 × 4B ≈ 600MB`，torch 再复制一份 `DataLoader`
批次，加上模型和优化器状态，在 **4GB 内存 / 无 swap** 的沙箱里直接 `OOM Killed`
（实际连续被杀 **3 次**，且每次都是训练跑到一半才被杀，浪费 20+ 分钟）。

**现在做法**：npz 存 `uint8` HWC（`40000×32×32×3 = 123MB`），
归一化与 HWC→CHW 放进 `common.CifarNPZ.__getitem__` 逐样本做。
代价是每个 batch 多一次 `permute + div + sub`（CPU 上可忽略），
收益是内存峰值降到 400MB 以内。

**副作用（踩坑）**：`permute(0,3,1,1)` 手滑写成重复维度，ONNX 侧报
`duplicate dims`。正确是 `(0,3,1,2)`。

### 1.2 教师必须先微调（否决：直接用 ImageNet 预训练权重当教师）

**否决方案**：`torchvision.models.resnet50(weights=IMAGENET1K_V2)` 直接当教师，
理由是「ImageNet 1000 类的特征更强」。

**为什么否决**：实测该权重在 CIFAR-10 上 **top1 = 11.82%**（10 类随机是 10%，
等于没学到东西）。原因是 ImageNet 权重的 1000 类分类头完全错位，
且 32×32 输入分布与 224×224 差异巨大。

（`common.build_resnet` 里有 `_adapt_stem_for_cifar`，做 7×7/s2+maxpool → 3×3/s1
替换；替换后能命中 **264/320** 个张量，stem 那部分自然对不上，属预期。）

**现在做法**：`train_distill.py --stage teacher` 先用 `lr=0.02` + OneCycle
微调教师 **4 epoch**，得到 **90.14%**，再用它当软标签来源。
**这一步不能省**：教师不行，蒸馏只会把噪声教给学生。

### 1.3 学生基线 vs 学生蒸馏必须只差一个变量

`--stage student_baseline` 和 `--stage student_kd` 共用同一份
`train_student()`，唯一差异是 `teacher` 参数是否为 `None`。
这样 `88.55% → 88.70%` 的 **+0.15 点** 才能归因于蒸馏，而不是别的超参变化。

### 1.4 导出用 `dynamo=False`（否决：torch 2.15 默认的新导出器）

torch 2.15 的 `torch.onnx.export` 默认走 `dynamo=True`，需要额外装 `onnxscript`，
沙箱装不上（依赖冲突）。改用 `dynamo=False` 走 TorchScript 导出器，
**opset 13、结果等价**，且不引入新依赖。导出后立刻做数值一致性断言
（见 1.5），所以「换了导出器」这件事是被验证过的，不是盲信。

### 1.5 导出后必须做数值断言（`max_abs_diff`）

`export_onnx.py` 会拿同一批输入跑 PyTorch 和 ORT，断言
`max|Δ| < 1e-4`。实测 **9.54e-07**。

没有这道断言，「导出成功」可能只是文件生成成功而图是错的
（典型症状：BN 折叠错误、动态轴搞错、输出顺序错）。这道断言是
后面所有量化结论的地基——如果 FP32 的 ONNX 本身就和 torch 不一致，
量化掉点就无从归因。

### 1.6 校准集：训练集切片（否决：验证集、否决：随机噪声）

- 用**验证集**校准会造成信息泄漏（虽然对量化影响小，但口径不干净）。
- 用**随机噪声**校准在 ReLU 网络上会得到完全不真实的激活分布（负值全零、
  正侧过宽），量化参数明显偏差。
- 现取 `train_x[-2048:]`，并**先 `/255` 再减均值除方差**。

**踩坑**：早期版本直接拿 uint8 原始值送校准，漏了 `/255`，
激活尺度差 255 倍，`quantize_static` 算出的 scale 全部错位，
精度塌到接近随机。修完后 INT8 静态是 88.69%（−0.01 点）。

### 1.7 线程数选 2（否决：默认用满 3 核）

3 vCPU 的沙箱里 `intra_op_num_threads=3` 实测吞吐反而下降
（超线程争抢 + ORT 内部 spin），且干扰宿主机其他负载导致延迟抖动变大。
固定 `threads=2`，并把该值写进 `bench_meta.json`，保证结果可解释。

### 1.8 量化档位为什么是这四个

| 档位 | 为什么保留 |
|---|---|
| FP16 | 端侧浮点硬件的默认选择，几乎零精度风险，作为「安全档」基线 |
| INT8-dynamic | 业界最常被误用的方案，保留它是为了**证明它在端侧是陷阱**（见 REPORT 第 4 节） |
| INT8-static per-channel | 端侧 INT8 的正确做法，主推档 |
| INT8-static per-tensor | 对照组，验证 per-channel 是否真的带来收益（实测差异很小） |

---

## 2. 踩坑史（按发生顺序，全部真实）

| # | 现象 | 根因 | 处理 |
|---|---|---|---|
| 1 | `pip install torch` 报 `No space left on device` | overlay2 仅 1.1GB 可用，torch wheel 解压后 2.6GB | 挂 2.6GB tmpfs 作 `TMPDIR`，torch 装到 `~/.local` |
| 2 | `mount: must be superuser` | 容器内非 root | `sudo mount` |
| 3 | CIFAR 官方源 16 路并发下载仍超时 | 境外源限速 | 改 hf-mirror parquet，最终封装进 `prepare_data.py` 的第二级回退 |
| 4 | `pkill -f python` 杀掉了自己的 shell，还截断了权重下载 | 匹配过宽 | 精确匹配 PID + `nohup` 后台，权重重新下载并校验 MD5 |
| 5 | HuggingFace 对 `test` split 限流 | 匿名配额 | 从 train 切 10000 作验证（seed=42），**已在报告声明** |
| 6 | 训练被 `OOM Killed` ×3 | float32 常驻（见 1.1） | 改 uint8 常驻＋按样本归一化；batch 降到 128；线程降到 2 |
| 7 | 教师 top1 只有 **11.82%** | 直接用 ImageNet 权重（见 1.2） | 加教师微调 stage，4 epoch 到 90.14% |
| 8 | overlay 反复打满 | parquet、.pth、.pt ckpt 都写在 overlay | 数据与 ckpt 移到 tmpfs，parquet 用完即删 |
| 9 | `--train-subset` 报 unrecognized argument | 参数写了但没注册 | 在 `load_npz` 后切 `tr_x/tr_y`，并注册参数 |
| 10 | `torch.onnx.export` 报缺 `onnxscript` | torch 2.15 默认 `dynamo=True` | 显式 `dynamo=False`（见 1.4） |
| 11 | ONNX 图报 `duplicate dims` | `permute(0,3,1,1)` | 改 `(0,3,1,2)` |
| 12 | INT8 精度塌到随机 | 校准集漏 `/255`（见 1.6） | `x.div(255.0)` |
| 13 | INT8-dynamic 比 FP32 **慢 5.2 倍** | 不是 bug，是 ORT CPU 端 `ConvInteger` 无 int8 kernel + 反量化开销 | **当作发现写进报告**，不"修复" |
| 14 | numpy 2.5.5 与 gensim/numba/scipy 旧版 ABI 冲突警告 | 环境里其他包未跟进 numpy 2 | 忽略，本项目脚本不受影响 |
| 15 | **沙箱被整体替换**，`/mnt/work` 全丢 | 平台侧回收 | 依赖 artifacts 重建 fp16 / int8-dynamic（体积 21.32 / 10.71MB，与原始完全吻合）；训练数据与 ckpt 未恢复 |
| 16 | 重建后同一份 FP32 测到 6.11ms（原 3.53ms） | 宿主机负载不同 | **不修**，改为在文档中声明「跨进程/跨机器绝对值不可比」 |

---

## 3. 未完成项与已知局限（诚实清单）

### 3.1 `resnet18_int8_static_pertensor.onnx` 文件已丢失

**数值仍在**（`docs/RESULTS.csv` 第 5 行：88.80% / 1.017ms / 10.71MB），
但 ONNX 文件随沙箱替换丢失。要重建的话：

```bash
# --per-channel 是 store_true，默认 False。
# 所以「不加这个 flag」就是 per-tensor 档：
python src/quantize.py --out out --npz data/cifar10.npz --only-static
# ⚠️ 注意它会覆盖 out/resnet18_int8_static.onnx（per-channel 版）。
#    要保留两档请先改名备份：
#      cp out/resnet18_int8_static.onnx out/resnet18_int8_static_pertensor.onnx
# 然后再单独 benchmark 这一档，把结果补回 RESULTS.csv 第 5 行。
```

### 3.2 没有 GPU 数据

所有延迟都是 `CPUExecutionProvider`。**任何场合都不要把它说成 GPU 延迟。**
`benchmark.py` 里有硬断言：若实际 provider 不是 `CPUExecutionProvider`，
直接抛异常而不是静默继续（ORT 在 `providers=[...]` 不支持时会**悄悄回落到 CPU**
而不报错，这是必须防的坑）。

### 3.3 没有真实端侧实测

CPU 上的 int8 表现 ≠ 手机 NPU 上的表现。ARM 端常见差异：
- 部分 NPU 不支持 `QLinearConv` 的 per-channel → 自动拆图，反而变慢
- `DequantizeLinear` 落在 CPU、`Conv` 落在 NPU 会来回搬运
→ 真要做端侧结论，必须上目标设备。

### 3.4 精度结论不能外推到「小模型 INT8 掉点明显」

本实验**没有复现**掉点（INT8 静态 −0.01 点）。原因已在 REPORT 第 6 节分析
（CIFAR-10 只有 10 类边界粗、ResNet18 最小通道 64 冗余足、per-channel QDQ 压得紧）。
要复现掉点需换条件：ImageNet 细粒度 / MobileNetV2 深度可分离 /
`reduce_range=True` / 校准集缩到 32 张。

### 3.5 训练规模被裁剪（必须声明的口径）

CIFAR-10 32×32、教师 4ep、学生 5ep、训练子集 12000 张、
验证集是从 train 切的 10000 张（非官方 test）。
→ 横向对比成立，**绝对精度不可对标官方榜单**。

---

## 4. 扩展指引（想往下做看这里）

### 4.1 换成自己的模型（最常用）

只需要准备一个 `nn.Module` + 一份 ckpt：

1. 改 `src/common.py: build_resnet(arch)`，或直接在自己脚本里构造模型。
2. 保证输入签名 `(N,3,H,W)` float32、输出 `(N,num_classes)` logits。
3. `src/export_onnx.py` 里把 `--ckpt` 指过去，**其余不用改**。
4. `quantize.py` / `benchmark.py` 完全复用，只需把 `--npz` 换成你的校准数据
   （或改 `quantize.py` 里的 `load_calib` 读你自己的图片）。
5. 224×224 输入时记得把 `_adapt_stem_for_cifar` 关掉（用原生 stem）。

### 4.2 想看「掉点」怎么复现

优先加 **MobileNetV2**（`torchvision.models.mobilenet_v2`）：
深度可分离卷积没有 BN 缓冲吸收量化误差，通道数 32 起，
是最容易观察到掉点的结构。其次试 `reduce_range=True`（7bit 激活）。

### 4.3 想加别的评测维度

`benchmark.py` 的 `evaluate()` 返回 `(top1, p50, p95, mean, throughput)`。
加「首帧延迟」→ 去掉预热循环单独计时；加「峰值内存」→
`resource.getrusage(RUSAGE_SELF).ru_maxrss`（注意是进程级，不是单次推理）。

### 4.4 想上端侧

`models/*.onnx` 可直接喂给 `onnxruntime-mobile` / `tflite converter` /
`ncnn`。上车前先做两件事：
1. 用 `onnxsim` 优化图（本项目未做，图里 QDQ 节点较冗余：137 节点含
   32 QuantizeLinear + 74 DequantizeLinear）。
2. 确认目标 runtime 是否支持 `QLinearConv` 的 per-channel。

---

## 5. 若你要重跑全链路，先确认这几件事

1. **磁盘**：至少 3GB 空闲（torch wheel + 数据 + ckpt）。
   空间紧就把 `TMPDIR` 指到 tmpfs。
2. **内存**：≥ 4GB。若只有 2GB，把 `--batch-size` 降到 64、
   `--train-subset` 降到 8000。
3. **时间**：3 核 CPU 上，教师 4ep + 基线 5ep + 蒸馏 5ep ≈ **70 分钟**
   （本项目实测 4199s，其中教师 1990s）。
4. **网络**：需要能下载 CIFAR-10（或 hf-mirror）与 ImageNet 预训练权重
   （`common.ensure_weights` 会自动下载；失败时返回 `None` 而不是崩溃，
   此时教师微调会从随机初始化开始，效果会明显变差——注意看日志警告）。
5. **顺序**：`prepare_data` → `train_distill` → `export_onnx` → `quantize` → `benchmark` → `make_report`。
   跳步会导致后一步找不到 ckpt / onnx。
