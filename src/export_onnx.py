"""导出 FP32 ONNX，并做 PyTorch <-> ONNX Runtime 输出一致性校验。

导出前必须校验，否则后面所有「掉点」都可能只是导出错误（例如 BN 折叠失败、
softmax 缺失、动态轴写错），而不是量化的影响。
"""
import argparse
import json
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import build_resnet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/student_kd.pt")
    ap.add_argument("--out", default="out")
    ap.add_argument("--opset", type=int, default=13)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = build_resnet("resnet18")
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    dummy = torch.randn(1, 3, 32, 32)
    fp32 = os.path.join(args.out, "resnet18_fp32.onnx")
    torch.onnx.export(
        model, dummy, fp32,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,   # 用旧版 TorchScript 导出器，无需 onnxscript 依赖
    )
    onnx.checker.check_model(fp32)

    # 一致性校验：同一批随机输入，比较最大绝对误差
    sess = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"])
    x = torch.randn(4, 3, 32, 32)
    y_ort = sess.run(None, {"input": x.numpy()})[0]
    with torch.no_grad():
        y_pt = model(x).numpy()
    diff = float(np.abs(y_ort - y_pt).max())

    info = {
        "onnx_path": fp32,
        "opset": args.opset,
        "size_mb": os.path.getsize(fp32) / 1024 / 1024,
        "max_abs_diff_vs_torch": diff,
        "checker_passed": True,
        "input_names": [i.name for i in sess.get_inputs()],
        "output_names": [o.name for o in sess.get_outputs()],
    }
    with open(os.path.join(args.out, "export_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))
    assert diff < 1e-4, f"导出误差过大: {diff}"


if __name__ == "__main__":
    main()
