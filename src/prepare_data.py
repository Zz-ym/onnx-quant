"""数据准备：CIFAR-10 -> npz 缓存（40000 训练 / 10000 验证，seed=42）。

设计要点：**不依赖任何写死的本机路径，接手方 clone 后一条命令即可跑通。**

三级来源自动回退（按顺序尝试，任一成功即停）：
  1. --npz 已存在        -> 直接复用，不重复下载
  2. torchvision 官方源  -> cs.toronto.edu（国内可能很慢，故排在后面）
  3. HuggingFace 镜像    -> hf-mirror.com，走 datasets parquet，国内可达

为什么不直接用官方 test split：
  本项目的验证集是从官方 train 中按固定种子切出的 10000 张，与训练集严格不重叠。
  原因是当时的沙箱访问 HF test split 触发限流，且这样所有模型档位（教师/学生基线/
  蒸馏/各量化档）都复用同一份验证集，横向比较口径完全一致。
  代价：绝对精度不可与 CIFAR-10 官方榜单对标，见 docs/REPORT.md。

用法：
    python prepare_data.py                       # 自动选源
    python prepare_data.py --source torchvision  # 强制用官方源
    python prepare_data.py --out data/cifar10.npz
"""
import argparse
import os

import numpy as np

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


# ---------------------------------------------------------------- 来源 1/2
def from_torchvision(root="./downloads"):
    """官方源。返回 (train_x, train_y, test_x, test_y)，均为原始 uint8 NHWC。"""
    import torchvision
    tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
    te = torchvision.datasets.CIFAR10(root, train=False, download=True)
    tr_x = np.asarray(tr.data, dtype=np.uint8)
    tr_y = np.asarray(tr.targets, dtype=np.int64)
    te_x = np.asarray(te.data, dtype=np.uint8)
    te_y = np.asarray(te.targets, dtype=np.int64)
    return tr_x, tr_y, te_x, te_y


# ---------------------------------------------------------------- 来源 3
def from_hf_mirror(cache="./downloads"):
    """HuggingFace 镜像源（国内可达）。仅在 torchvision 失败时使用。"""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from datasets import load_dataset

    ds = load_dataset("uoft-cs/cifar10", split="train", cache_dir=cache)

    def to_nhwc(d):
        img = d["img"]
        if isinstance(img, dict):                      # {'bytes':..., 'path':...}
            import io

            from PIL import Image
            img = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        return np.asarray(img, dtype=np.uint8)

    x = np.stack([to_nhwc(d) for d in ds], 0)
    y = np.asarray(ds["label"], dtype=np.int64)
    return x, y, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/cifar10.npz")
    ap.add_argument("--source", default="auto",
                    choices=["auto", "torchvision", "hf"])
    ap.add_argument("--val-size", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if os.path.exists(args.out):
        d = np.load(args.out)
        print(f"[skip] 缓存已存在: train={d['train_x'].shape} val={d['val_x'].shape}")
        print(f"       {os.path.abspath(args.out)}")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tr_x = tr_y = None
    errors = []

    if args.source in ("auto", "torchvision"):
        try:
            print("[1/2] 尝试 torchvision 官方源 ...")
            tr_x, tr_y, _, _ = from_torchvision()
            print(f"      成功: {tr_x.shape}")
        except Exception as e:                          # noqa: BLE001
            errors.append(f"torchvision: {e}")
            print(f"      失败: {e}")

    if tr_x is None and args.source in ("auto", "hf"):
        try:
            print("[2/2] 尝试 HuggingFace 镜像 (hf-mirror.com) ...")
            tr_x, tr_y, _, _ = from_hf_mirror()
            print(f"      成功: {tr_x.shape}")
        except Exception as e:                          # noqa: BLE001
            errors.append(f"hf-mirror: {e}")
            print(f"      失败: {e}")

    if tr_x is None:
        raise SystemExit(
            "两个数据源都失败了。请手动下载 CIFAR-10 后放到 --out 指定的 npz，"
            "或检查网络。详细错误:\n  " + "\n  ".join(errors))

    # 固定划分：seed=42 打乱后切出 val-size 张做验证，其余训练
    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(len(tr_x))
    val_idx, tr_idx = idx[:args.val_size], idx[args.val_size:]

    np.savez_compressed(args.out,
                        train_x=tr_x[tr_idx], train_y=tr_y[tr_idx],
                        val_x=tr_x[val_idx], val_y=tr_y[val_idx])
    print(f"完成: train={len(tr_idx)} val={len(val_idx)} -> {os.path.abspath(args.out)}")
    print("注意: 训练脚本默认用 train 的前 N 张（--train-subset），"
          "该 npz 已按 seed=42 打乱，所以取前 N 张等价于随机抽样。")


if __name__ == "__main__":
    main()
