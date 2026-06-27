"""训练入口：U-Net 三分类（背景/肾小球/新月体）精细分割。

沿用 seg_smp/train.py 的结构，改为多分类 + 数据集级逐类指标，
按 crescent_dice（可配 macro_dice）选 best。
"""
import csv
import math
import time

import torch
from torch.optim import AdamW

from config import Config
from dataset import build_dataloaders
from losses import build_criterion, MetricAccumulator
from model import build_model


def cosine_lr(optimizer, base_lr, epoch, total_epochs):
    new_lr = 0.5 * base_lr * (1 + math.cos(math.pi * epoch / total_epochs))
    for pg in optimizer.param_groups:
        pg["lr"] = new_lr


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes, class_names):
    model.eval()
    total_loss = 0.0
    n = 0
    acc = MetricAccumulator(num_classes)
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        n += x.size(0)
        pred = logits.argmax(dim=1)
        acc.update(pred, y)
    return total_loss / max(n, 1), acc.compute(class_names)


def parse_args():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--aug", choices=["basic", "strong"], default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--loss", choices=["cedice", "focal"], default=None)
    ap.add_argument("--select", choices=["crescent_dice", "macro_dice"], default=None)
    ap.add_argument("--out", default=None, help="输出目录名（runs/<out>）")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = Config()
    if args.data_root:
        cfg.data_root = args.data_root
    if args.encoder:
        cfg.encoder = args.encoder
    if args.arch:
        cfg.arch = args.arch
    if args.aug:
        cfg.aug_mode = args.aug
    if args.img_size:
        cfg.img_size = args.img_size
    if args.batch:
        cfg.batch_size = args.batch
    if args.epochs:
        cfg.epochs = args.epochs
    if args.loss:
        cfg.loss = args.loss
    if args.select:
        cfg.select_metric = args.select
    if args.out:
        cfg.out_root = f"/media/t/新加卷1/LAP/pathology/seg_crescent/runs/{args.out}"
    if args.smoke:
        cfg.epochs = 1
        cfg.batch_size = 4
        cfg.num_workers = 2
        cfg.out_root = "/media/t/新加卷1/LAP/pathology/seg_crescent/runs/smoke"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}; out_dir={cfg.out_dir}")
    print(f"[cfg] data_root={cfg.data_root} arch={cfg.arch} encoder={cfg.encoder} "
          f"aug={cfg.aug_mode} loss={cfg.loss} img_size={cfg.img_size} "
          f"batch={cfg.batch_size} select={cfg.select_metric}")

    train_loader, val_loader, (tr_n, va_n) = build_dataloaders(cfg)
    print(f"[data] train={len(tr_n)} val={len(va_n)}")
    if args.smoke:
        train_loader.dataset.names = train_loader.dataset.names[:cfg.batch_size * 2]
        val_loader.dataset.names = val_loader.dataset.names[:cfg.batch_size]

    model = build_model(cfg).to(device)
    criterion = build_criterion(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr,
                      weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)

    names = cfg.class_names
    metric_cols = [f"{n}_{m}" for n in names
                   for m in ("dice", "iou", "prec", "rec")] + ["macro_dice"]
    log_csv = cfg.out_dir / "train_log.csv"
    with open(log_csv, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "val_loss"] + metric_cols
            + ["lr", "time_s"])

    best = -1.0
    bad = 0
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        run_loss = 0.0
        nb = 0
        cosine_lr(optimizer, cfg.lr, epoch, cfg.epochs)
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item()
            nb += 1
        train_loss = run_loss / max(nb, 1)
        val_loss, m = validate(model, val_loader, criterion, device,
                               cfg.classes, names)
        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"epoch {epoch:03d} | tr {train_loss:.4f} | va {val_loss:.4f} "
              f"| glom_d {m['glomerulus_dice']:.4f} "
              f"| cres_d {m['crescent_dice']:.4f} "
              f"| macro_d {m['macro_dice']:.4f} "
              f"| lr {lr_now:.2e} | {dt:.0f}s")
        with open(log_csv, "a", newline="") as f:
            row = [epoch, f"{train_loss:.4f}", f"{val_loss:.4f}"]
            row += [f"{m[c]:.4f}" for c in metric_cols]
            row += [f"{lr_now:.2e}", f"{dt:.1f}"]
            csv.writer(f).writerow(row)

        score = m[cfg.select_metric]
        if score > best:
            best = score
            bad = 0
            torch.save({"model": model.state_dict(),
                        "cfg": cfg.__dict__,
                        "metrics": m,
                        "epoch": epoch}, cfg.ckpt_path)
            print(f"  -> 保存 best ({cfg.select_metric}={score:.4f})")
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"early stop at epoch {epoch} (patience={cfg.patience})")
                break

    print(f"[done] best {cfg.select_metric} = {best:.4f}")


if __name__ == "__main__":
    main()
