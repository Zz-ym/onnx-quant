"""公共工具：数据、模型、预训练权重加载。

内存设计：数据集在内存里保持 uint8（4 万张 32x32 RGB 仅约 117MB），
归一化放到 __getitem__ 里按样本做。绝不把整个训练集一次性转成 float32
——那样峰值会占 500MB~1GB，在 4GB 内存的沙箱里会直接被 OOM kill。

口径统一：教师 / 学生基线 / 学生蒸馏 / 所有 ONNX 档位都复用同一份
验证集（10000 张，固定种子划分）与同一套预处理。
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
NUM_CLASSES = 10
IMG_SIZE = 32
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

_MEAN_T = torch.tensor(MEAN).view(3, 1, 1)
_STD_T = torch.tensor(STD).view(3, 1, 1)


def load_npz(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def normalize_chw(x_uint8_chw):
    """单张 uint8 CHW -> 归一化 float32 CHW。"""
    x = x_uint8_chw.float().div(255.0)
    return (x - _MEAN_T) / _STD_T


class CifarDataset(torch.utils.data.Dataset):
    """uint8 NHWC 数据 -> 按样本增广 + 归一化，内存占用恒定。"""

    def __init__(self, x_nhwc, y, augment=False):
        # 只保留一份 uint8 张量，避免 float32 副本
        self.x = torch.from_numpy(np.ascontiguousarray(x_nhwc))  # NHWC uint8
        self.y = torch.from_numpy(y).long()
        self.augment = augment

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        img = self.x[i].permute(2, 0, 1)  # CHW uint8
        if self.augment:
            img = torch.nn.functional.pad(img.float(), (4, 4, 4, 4), mode="reflect")
            ox, oy = np.random.randint(0, 9, size=2)
            img = img[:, ox:ox + IMG_SIZE, oy:oy + IMG_SIZE]
            if np.random.rand() < 0.5:
                img = torch.flip(img, dims=[2])
            img = img.clamp_(0, 255).round().to(torch.uint8)
        return normalize_chw(img), self.y[i]


def make_loader(x_nhwc, y, batch_size=128, shuffle=False, augment=False, workers=0):
    from torch.utils.data import DataLoader
    return DataLoader(CifarDataset(x_nhwc, y, augment),
                      batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, drop_last=False)


def npz_to_nchw_float(x_nhwc, limit=None):
    """评测用：把整批验证集转成归一化 NCHW float32（仅用于 ONNX 评测，量小）。"""
    if limit:
        x_nhwc = x_nhwc[:limit]
    x = torch.from_numpy(np.ascontiguousarray(x_nhwc)).permute(0, 3, 1, 2).float()
    x = x.div(255.0)
    return ((x - _MEAN_T) / _STD_T).numpy()


# --------------------------------------------------------------------------
# 模型：CIFAR 适配版 ResNet
#   保留 ResNet 家族结构（使 ResNet50 -> ResNet18 的师生关系与原项目一致），
#   只把 7x7/stride2 stem + maxpool 换成 3x3/stride1，适配 32x32 输入。
# --------------------------------------------------------------------------
def build_resnet(arch, num_classes=NUM_CLASSES, cifar_stem=True, pretrained_path=None):
    model = getattr(torchvision.models, arch)(num_classes=num_classes)
    if cifar_stem:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

    loaded = total = 0
    if pretrained_path and os.path.exists(pretrained_path):
        sd = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        own = model.state_dict()
        usable = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        own.update(usable)
        model.load_state_dict(own)
        loaded, total = len(usable), len(own)
    model.loaded_keys, model.total_keys = loaded, total
    return model


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def top1(model, loader):
    was_training = model.training
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    if was_training:
        model.train()
    return correct / max(total, 1)

# --------------------------------------------------------------------------
# 预训练权重：自动下载，避免接手方还要手工找 .pth
# --------------------------------------------------------------------------
_TV_URLS = {
    "resnet18": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "resnet34": "https://download.pytorch.org/models/resnet34-b627a593.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
}


def ensure_weights(arch, cache_dir="downloads"):
    """返回本地 .pth 路径；不存在则从 download.pytorch.org 下载。

    失败时返回 None —— 此时模型会用随机初始化，训练仍能跑，
    只是精度会低很多（报告里会体现），不会直接崩掉。
    """
    url = _TV_URLS.get(arch)
    if url is None:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, url.split("/")[-1])
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000:
        return dst
    try:
        import urllib.request
        print(f"[weights] 下载 {arch} 预训练权重 ...", flush=True)
        urllib.request.urlretrieve(url, dst + ".part")
        os.replace(dst + ".part", dst)
        print(f"[weights] 完成 {os.path.getsize(dst)/1e6:.1f}MB -> {dst}", flush=True)
        return dst
    except Exception as e:  # noqa: BLE001
        print(f"[weights] 下载失败 ({e})，将使用随机初始化", flush=True)
        return None
