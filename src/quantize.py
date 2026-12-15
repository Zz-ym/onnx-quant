"""生成 FP16 与 INT8 两档量化模型。

FP16 : onnxconverter-common 把权重与计算转 float16，keep_io_types=True 让
       输入/输出仍是 float32，评测脚本与 FP32 口径完全一致（否则会混入类型
       转换误差，测出来的「掉点」不是量化造成的）。
INT8 : 动态量化（权重 int8、激活运行时量化）作为默认档，再做静态量化对照。
       静态量化需要校准集，这里用训练集的独立切片，绝不用验证集标签。
"""
import argparse
import json
import os

import numpy as np
import onnx
import torch
from onnxconverter_common import float16
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_dynamic,
                                      quantize_static)


def to_fp16(fp32_path, out_path):
    m = onnx.load(fp32_path)
    m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m16, out_path)
    return out_path


class CifarCalibReader(CalibrationDataReader):
    """校准数据：来自训练集的独立切片，与验证集无重叠。"""

    def __init__(self, x_nhwc, input_name="input", batch_size=32, max_batches=16):
        x = torch.from_numpy(np.ascontiguousarray(x_nhwc)).permute(0, 3, 1, 2).float()
        x = x.div(255.0)  # uint8 -> [0,1]，必须与训练/验证的预处理完全一致
        mean = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
        std = torch.tensor((0.2470, 0.2435, 0.2616)).view(1, 3, 1, 1)
        self.x = ((x - mean) / std).numpy()
        self.input_name = input_name
        self.bs = batch_size
        self.max_batches = max_batches
        self.i = 0

    def get_next(self):
        if self.i >= self.max_batches:
            return None
        s = self.i * self.bs
        batch = self.x[s:s + self.bs]
        self.i += 1
        return {self.input_name: batch.astype(np.float32)}

    def rewind(self):
        self.i = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--npz", default="data/cifar10.npz",
                    help="校准集来源：训练集的末尾切片，与验证集无重叠")
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--only-static", action="store_true",
                    help="只补做静态量化（FP16/dynamic 已存在时省磁盘与时间）")
    args = ap.parse_args()

    fp32 = os.path.join(args.out, "resnet18_fp32.onnx")
    out = {}

    fp16_path = os.path.join(args.out, "resnet18_fp16.onnx")
    if not (args.only_static and os.path.exists(fp16_path)):
        to_fp16(fp32, fp16_path)
    out["fp16"] = {"path": fp16_path, "size_mb": os.path.getsize(fp16_path) / 1024 / 1024}

    int8_path = os.path.join(args.out, "resnet18_int8_dynamic.onnx")
    if not (args.only_static and os.path.exists(int8_path)):
        quantize_dynamic(fp32, int8_path, weight_type=QuantType.QInt8,
                         per_channel=args.per_channel, reduce_range=False)
    out["int8_dynamic"] = {"path": int8_path, "size_mb": os.path.getsize(int8_path) / 1024 / 1024}

    # 静态量化：校准集取训练集最后 2048 张（与验证集无重叠，且不使用任何标签）
    d = np.load(args.npz)
    calib_nhwc = np.ascontiguousarray(d["train_x"][-2048:])

    int8s_path = os.path.join(args.out, "resnet18_int8_static.onnx")
    reader = CifarCalibReader(calib_nhwc, max_batches=min(16, len(calib_nhwc) // 32))
    quantize_static(
        fp32, int8s_path, reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=args.per_channel,
        reduce_range=False,
        calibrate_method=CalibrationMethod.MinMax,
    )
    out["int8_static"] = {"path": int8s_path, "size_mb": os.path.getsize(int8s_path) / 1024 / 1024}

    with open(os.path.join(args.out, "quant_info.json"), "w") as f:
        json.dump(out, f, indent=2)
    for k, v in out.items():
        print(f"{k:12s} {v['size_mb']:8.2f} MB  {v['path']}")


if __name__ == "__main__":
    main()
