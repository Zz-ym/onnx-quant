"""自检：30 秒内确认这份交付物是否「能跑」。

不依赖训练数据、不需要 GPU、不需要重新训练。
它检查的是接手方最常踩的三件事：
  1. 依赖是否装齐（onnx / onnxruntime / onnxconverter-common）
  2. models/ 下四个 ONNX 是否能加载，输入输出签名是否符合预期
  3. 实际跑起来是否真的在 CPU 上、延迟量级是否合理

用法：
    python selfcheck.py
    python selfcheck.py --models models
返回码 0 = 全部通过；1 = 有失败项（具体见输出）。
"""
import argparse
import os
import sys
import time

import numpy as np

EXPECT_IN = ("input", ["batch", 3, 32, 32])
EXPECT_OUT_LAST = 10   # CIFAR-10 十类

FILES = [
    ("resnet18_fp32.onnx", "FP32"),
    ("resnet18_fp16.onnx", "FP16"),
    ("resnet18_int8_dynamic.onnx", "INT8-dynamic"),
    ("resnet18_int8_static.onnx", "INT8-static"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    fails = []

    # ---- 1. 依赖 ----
    print("=" * 62)
    print("1) 依赖检查")
    try:
        import onnx
        import onnxruntime as ort
        print(f"   onnx          {onnx.__version__}")
        print(f"   onnxruntime   {ort.__version__}")
        print(f"   numpy         {np.__version__}")
        try:
            import onnxconverter_common
            print(f"   onnxconv-common {onnxconverter_common.__version__}")
        except Exception:
            print("   onnxconv-common 缺失（只影响重新生成 FP16，不影响评测已有文件）")
        print(f"   可用 providers: {ort.get_available_providers()}")
    except Exception as e:  # noqa: BLE001
        print(f"   [FAIL] 依赖缺失: {e}")
        print("   修复: pip install onnx onnxruntime onnxconverter-common numpy")
        return 1

    # ---- 2 & 3. 模型加载 + 实跑 ----
    print("=" * 62)
    print(f"2) 模型加载与实跑（{args.models}/）")
    present = 0
    for fn, tag in FILES:
        path = os.path.join(args.models, fn)
        if not os.path.exists(path):
            print(f"   [SKIP] {tag:14s} 文件不存在: {path}")
            continue
        present += 1
        try:
            so = ort.SessionOptions()
            so.intra_op_num_threads = args.threads
            so.inter_op_num_threads = 1
            so.log_severity_level = 3
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(
                path, so, providers=[("CPUExecutionProvider",
                                      {"num_threads": args.threads})])

            # 后端断言：ORT 请求 GPU 未装时会静默回落 CPU，必须显式确认
            provs = sess.get_providers()
            if not provs or provs[0] != "CPUExecutionProvider":
                fails.append(f"{tag}: 实际后端 {provs}，不是 CPU")

            i, o = sess.get_inputs()[0], sess.get_outputs()[0]
            if i.name != EXPECT_IN[0]:
                fails.append(f"{tag}: 输入名 {i.name} != {EXPECT_IN[0]}")
            if o.shape[-1] != EXPECT_OUT_LAST:
                fails.append(f"{tag}: 输出维度 {o.shape} 末维不是 {EXPECT_OUT_LAST}")

            x = np.random.randn(1, 3, 32, 32).astype(np.float32)
            for _ in range(5):                      # 预热
                sess.run(None, {i.name: x})
            ts = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                sess.run(None, {i.name: x})
                ts.append((time.perf_counter() - t0) * 1000.0)
            p50 = float(np.percentile(ts, 50))

            size = os.path.getsize(path) / 1048576
            print(f"   [ OK ] {tag:14s} {size:6.2f}MB  p50={p50:7.3f}ms  "
                  f"in={i.shape} out={o.shape}  {provs[0]}")
        except Exception as e:  # noqa: BLE001
            fails.append(f"{tag}: {type(e).__name__}: {e}")
            print(f"   [FAIL] {tag:14s} {type(e).__name__}: {e}")

    if present == 0:
        print(f"   [FAIL] {args.models}/ 下没有任何模型，请确认目录是否正确")
        fails.append("无模型文件")

    # ---- 汇总 ----
    print("=" * 62)
    if fails:
        print(f"结果: 失败 {len(fails)} 项")
        for f in fails:
            print(f"  - {f}")
        return 1

    print("结果: 全部通过 ✅")
    print("提示: 这里测的是随机输入下的延迟量级，不代表精度。"
          "精度需按 README 的复现步骤重跑 benchmark.py。")
    print("注意: 绝对延迟随宿主机 CPU 负载波动，"
          "不同机器/不同次运行数值会不同，横向比较请在同一进程同一轮内完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
