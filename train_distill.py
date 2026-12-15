"""完整训练链路：教师微调 -> 学生 CE 基线 -> 学生蒸馏。

为什么教师必须先微调：
  torchvision 的 ImageNet 权重是 1000 类分类头，换成 10 类后 fc 是随机初始化，
  直接把这种教师拿去蒸馏等于让学生学噪声（实测 teacher top1 = 11.8%，即随机）。
  因此先把教师在自己的训练集上微调成"真正强的模型"，再做师生蒸馏。

三组模型共享：
  - 同一份训练/验证划分（固定种子 42）
  - 同样的数据增广（随机裁剪 + 水平翻转）
  - 同样的优化器（SGD + Nesterov + OneCycle）与 epoch 数
差异只在：是否用 ImageNet 初始化、有没有教师信号。
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (build_resnet, count_params, ensure_weights, load_npz,
                    make_loader, top1)


def finetune(model, train_loader, epochs, lr, tag, log, teacher=None,
             T=4.0, alpha=0.7):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                          weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.3)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        run = 0.0
        for x, y in train_loader:
            zs = model(x)
            ce = F.cross_entropy(zs, y)
            if teacher is None:
                loss = ce
                aux = 0.0
            else:
                with torch.no_grad():
                    zt = teacher(x)
                kd = F.kl_div(F.log_softmax(zs / T, dim=1),
                              F.softmax(zt / T, dim=1),
                              reduction="batchmean") * (T * T)
                loss = alpha * kd + (1.0 - alpha) * ce
                aux = kd.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * y.numel()
        log(f"[{tag}] epoch {ep+1:02d}/{epochs} loss={run/len(train_loader.dataset):.4f} "
            f"kd={aux:.3f} elapsed={time.time()-t0:.0f}s")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/cifar10.npz")
    ap.add_argument("--weights", default="downloads",
                    help="预训练权重缓存目录；缺失会自动下载")
    ap.add_argument("--out", default="out")
    ap.add_argument("--teacher-epochs", type=int, default=5)
    ap.add_argument("--student-epochs", type=int, default=5)
    ap.add_argument("--lr-teacher", type=float, default=0.02)
    ap.add_argument("--lr-student", type=float, default=0.04)
    ap.add_argument("--bs-teacher", type=int, default=32)
    ap.add_argument("--bs-student", type=int, default=64)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--train-subset", type=int, default=0,
                    help="只用前 N 张训练图（0=全用）。沙箱 CPU 有限时的裁剪手段。")
    ap.add_argument("--stage", default="all",
                    choices=["all", "teacher", "students"])
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "train.log"), "a")
    t_start = time.time()

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
    torch.manual_seed(0)
    np.random.seed(0)

    d = load_npz(args.npz)
    tr_x, tr_y, va_x, va_y = d["train_x"], d["train_y"], d["val_x"], d["val_y"]
    if args.train_subset and args.train_subset < tr_x.shape[0]:
        # 固定取前 N 张（npz 已用 seed=42 打乱过），验证集不动 -> 口径仍一致
        tr_x, tr_y = tr_x[:args.train_subset], tr_y[:args.train_subset]
    log("=" * 70)
    log(f"训练开始 {time.strftime('%H:%M:%S')} | train={tr_x.shape} val={va_x.shape}")
    tr_loader = make_loader(tr_x, tr_y, args.bs_student, shuffle=True, augment=True)
    val_loader = make_loader(va_x, va_y, 256)

    res = {"T": args.T, "alpha": args.alpha,
           "teacher_epochs": args.teacher_epochs,
           "student_epochs": args.student_epochs,
           "train_size": int(tr_x.shape[0]), "val_size": int(va_x.shape[0]),
           "lr_teacher": args.lr_teacher, "lr_student": args.lr_student}

    # ---------------- 1. 教师 ResNet50 微调 ----------------
    t_ckpt = os.path.join(args.out, "teacher.pt")
    teacher = build_resnet("resnet50", pretrained_path=ensure_weights(
        "resnet50", args.weights))
    if args.stage in ("all", "teacher"):
        log(f"教师 ResNet50: {count_params(teacher)/1e6:.2f}M 参数, "
            f"ImageNet 权重命中 {teacher.loaded_keys}/{teacher.total_keys} 张量")
        tr_loader_t = make_loader(tr_x, tr_y, args.bs_teacher, shuffle=True, augment=True)
        finetune(teacher, tr_loader_t, args.teacher_epochs, args.lr_teacher, "teacher", log)
        t_acc = top1(teacher, val_loader)
        log(f"教师微调完成: val_top1 = {t_acc*100:.2f}%  "
            f"({time.time()-t_start:.0f}s)")
        torch.save(teacher.state_dict(), t_ckpt)
    else:
        teacher.load_state_dict(torch.load(t_ckpt, map_location="cpu"))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    res["teacher_top1"] = top1(teacher, val_loader)

    if args.stage in ("all", "students"):
        init_sd = build_resnet("resnet18", pretrained_path=ensure_weights(
            "resnet18", args.weights)).state_dict()
        log(f"学生 ResNet18: {count_params(build_resnet('resnet18'))/1e6:.2f}M 参数")

        s_base = build_resnet("resnet18")
        s_base.load_state_dict(init_sd)
        finetune(s_base, tr_loader, args.student_epochs, args.lr_student, "baseline", log)
        res["student_baseline_top1"] = top1(s_base, val_loader)
        torch.save(s_base.state_dict(), os.path.join(args.out, "student_baseline.pt"))
        log(f"基线学生: val_top1 = {res['student_baseline_top1']*100:.2f}%")

        torch.manual_seed(0)
        np.random.seed(0)
        s_kd = build_resnet("resnet18")
        s_kd.load_state_dict(init_sd)
        finetune(s_kd, tr_loader, args.student_epochs, args.lr_student, "kd", log,
                 teacher=teacher, T=args.T, alpha=args.alpha)
        res["student_kd_top1"] = top1(s_kd, val_loader)
        torch.save(s_kd.state_dict(), os.path.join(args.out, "student_kd.pt"))
        log(f"蒸馏学生: val_top1 = {res['student_kd_top1']*100:.2f}%")

        res["delta_pp"] = 100.0 * (res["student_kd_top1"] - res["student_baseline_top1"])
        log(f">>> 蒸馏提升 {res['delta_pp']:+.2f} 个点 "
            f"({res['student_baseline_top1']*100:.2f}% -> "
            f"{res['student_kd_top1']*100:.2f}%)")
        with open(os.path.join(args.out, "train_metrics.json"), "w") as f:
            json.dump(res, f, indent=2)

    log(f"总耗时 {time.time()-t_start:.0f}s")
    logf.close()


if __name__ == "__main__":
    main()
