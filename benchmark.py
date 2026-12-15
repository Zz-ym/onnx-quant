"""统一口径评测：精度 / 延迟 / 体积。

三条纪律（否则数据不可信）：
1. 只允许 CPUExecutionProvider —— 打印 sess.get_providers() 作为证据，
   ORT 在请求 CUDA 但没装时会静默回落到 CPU，不打印就会把 CPU 数据当 GPU 用。
2. 先预热再计时，否则第一次调用包含内存分配和 kernel 首次加载。
3. 精度、延迟、体积必须在同一份模型文件、同一份验证集上测，
   否则「掉点」可能来自预处理不一致而不是量化。

另外做 ORT_DISABLE_ALL 对照，用来验证「延迟下降主要来自算子融合」这个结论，
而不是靠猜。
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import onnxruntime as ort

from common import npz_to_nchw_float

ORT_OPTS = {
    "graph_optimization_level": None,  # 运行时填入
    "intra_op_num_threads": 2,
    "inter_op_num_threads": 1,
}


def make_session(path, threads=2, opt_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
    so = ort.SessionOptions()
    so.graph_optimization_level = opt_level
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    providers = [("CPUExecutionProvider", {"num_threads": threads})]
    sess = ort.InferenceSession(path, so, providers=providers)
    return sess


def eval_acc(sess, x, y, bs=64):
    name_in = sess.get_inputs()[0].name
    name_out = sess.get_outputs()[0].name
    correct = 0
    for i in range(0, len(x), bs):
        out = sess.run([name_out], {name_in: x[i:i + bs]})[0]
        correct += int((out.argmax(1) == y[i:i + bs]).sum())
    return correct / len(x)


def bench_latency(sess, x, threads=2, warmup=10, iters=80):
    """单张推理延迟（batch=1），这才是端侧关心的口径。"""
    name_in = sess.get_inputs()[0].name
    name_out = sess.get_outputs()[0].name
    one = x[:1]
    for _ in range(warmup):
        sess.run([name_out], {name_in: one})
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run([name_out], {name_in: one})
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts = np.array(ts)
    return {
        "p50_ms": float(np.percentile(ts, 50)),
        "p95_ms": float(np.percentile(ts, 95)),
        "mean_ms": float(ts.mean()),
        "img_per_s": float(1000.0 / ts.mean()),
    }


def bench_throughput(sess, x, threads=2, bs=32, iters=8):
    name_in = sess.get_inputs()[0].name
    name_out = sess.get_outputs()[0].name
    batch = x[:bs]
    for _ in range(3):
        sess.run([name_out], {name_in: batch})
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run([name_out], {name_in: batch})
    dt = time.perf_counter() - t0
    return float(iters * bs / dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--npz", default="data/cifar10.npz")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--val-limit", type=int, default=0, help="0=全部 10000 张")
    ap.add_argument("--iters", type=int, default=80)
    args = ap.parse_args()

    d = np.load(args.npz)
    va_x, va_y = d["val_x"], d["val_y"]
    if args.val_limit:
        va_x, va_y = va_x[:args.val_limit], va_y[:args.val_limit]
    x = npz_to_nchw_float(va_x)          # 与训练完全相同的归一化
    y = va_y.astype(np.int64)
    print(f"验证集: {x.shape}, 预处理 = /255 + CIFAR mean/std", flush=True)

    # 模型清单：文件名 -> (档位, 说明)
    models = [
        ("resnet18_fp32.onnx", "FP32"),
        ("resnet18_fp16.onnx", "FP16"),
        ("resnet18_int8_dynamic.onnx", "INT8-dynamic"),
        ("resnet18_int8_static.onnx", "INT8-static-perchannel"),
        ("resnet18_int8_static_pertensor.onnx", "INT8-static-pertensor"),
    ]

    rows = []
    for fn, tag in models:
        path = os.path.join(args.out, fn)
        if not os.path.exists(path):
            print(f"[skip] {fn} 不存在", flush=True)
            continue
        size_mb = os.path.getsize(path) / 1024 / 1024

        sess = make_session(path, args.threads)
        provs = sess.get_providers()
        assert provs and provs[0] == "CPUExecutionProvider", \
            f"实际执行后端不是 CPU: {provs}"

        acc = eval_acc(sess, x, y)
        lat = bench_latency(sess, x, args.threads, iters=args.iters)
        thr = bench_throughput(sess, x, args.threads)

        row = {
            "variant": tag,
            "file": fn,
            "top1_pct": round(acc * 100, 2),
            "p50_ms": round(lat["p50_ms"], 3),
            "p95_ms": round(lat["p95_ms"], 3),
            "mean_ms": round(lat["mean_ms"], 3),
            "throughput_img_s": round(thr, 1),
            "size_mb": round(size_mb, 2),
            "providers": "|".join(provs),
            "graph_opt": "ORT_ENABLE_ALL",
        }
        rows.append(row)
        print(f"{tag:14s} top1={row['top1_pct']:6.2f}%  p50={row['p50_ms']:7.3f}ms  "
              f"p95={row['p95_ms']:7.3f}ms  {row['throughput_img_s']:7.1f} img/s  "
              f"{size_mb:6.2f}MB  {provs}", flush=True)

    # ---- 算子融合对照：关掉图优化再看 FP32 延迟 ----
    fusion = []
    fp32_path = os.path.join(args.out, "resnet18_fp32.onnx")
    if os.path.exists(fp32_path):
        for level, name in [(ort.GraphOptimizationLevel.ORT_ENABLE_ALL, "ORT_ENABLE_ALL"),
                            (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, "ORT_DISABLE_ALL")]:
            s = make_session(fp32_path, args.threads, level)
            lat = bench_latency(s, x, args.threads, iters=args.iters)
            fusion.append({"graph_opt": name,
                           "p50_ms": round(lat["p50_ms"], 3),
                           "p95_ms": round(lat["p95_ms"], 3)})
            print(f"[fusion] {name:16s} p50={lat['p50_ms']:.3f}ms p95={lat['p95_ms']:.3f}ms",
                  flush=True)

    # ---- 落盘 ----
    csv_path = os.path.join(args.out, "results.csv")
    base_cols = ["variant", "file", "top1_pct", "p50_ms", "p95_ms", "mean_ms",
                 "throughput_img_s", "size_mb", "providers", "graph_opt"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=base_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in base_cols})

    meta = {
        "threads": args.threads,
        "val_size": int(len(y)),
        "delay_batch": 1,
        "note": "延迟=batch1 单张 CPU 推理；精度=10000 张验证集 top1；体积=onnx 文件字节数",
        "fusion_compare": fusion,
        "rows": rows,
    }
    with open(os.path.join(args.out, "bench_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\n已写出 {csv_path}", flush=True)


if __name__ == "__main__":
    main()
