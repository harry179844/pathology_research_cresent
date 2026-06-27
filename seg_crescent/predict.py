"""在 test 集上推理、算逐类指标、存预测 mask（0/128/255）与叠加可视化。

叠加图：肾小球轮廓绿、新月体轮廓红。预测 mask 放大到原始分辨率保存，
与 GT（0/128/255）视觉一致。
"""
import random

import cv2
import numpy as np
import torch

from config import Config
from dataset import build_test_loader, load_image, list_pairs
from losses import MetricAccumulator
from model import build_model


def overlay(img, pred):
    """pred: 0/1/2 HW（原始分辨率）。肾小球轮廓绿，新月体轮廓红。"""
    out = img.copy()
    for cls, color in ((1, (0, 255, 0)), (2, (0, 0, 255))):
        m = (pred == cls).astype(np.uint8) * 255
        if m.sum() > 0:
            c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, c, -1, color, 2)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None, help="runs/<out> 目录名")
    ap.add_argument("--encoder", default=None)
    args = ap.parse_args()

    cfg = Config()
    if args.data_root:
        cfg.data_root = args.data_root
    if args.out:
        cfg.out_root = f"/media/t/新加卷1/LAP/pathology/seg_crescent/runs/{args.out}"
    if args.encoder:
        cfg.encoder = args.encoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = cfg.out_dir
    pred_dir = out_dir / "test_preds"
    vis_dir = out_dir / "test_vis"
    pred_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    for p in vis_dir.glob("*"):
        p.unlink()

    model = build_model(cfg).to(device)
    ckpt = torch.load(cfg.ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[ckpt] epoch={ckpt.get('epoch')} val_metrics={ckpt.get('metrics')}")

    loader, names = build_test_loader(cfg)
    _, img_map, _ = list_pairs(cfg.test_img_path, cfg.test_mask_path)
    acc = MetricAccumulator(cfg.classes)
    # 类别 id -> 原始像素值（与 GT 视觉一致）
    id_to_value = np.array([0, cfg.glomerulus_value, cfg.crescent_value],
                           dtype=np.uint8)

    random.seed(0)
    vis_indices = set(random.sample(range(len(names)),
                                    min(12, len(names))))

    with torch.no_grad():
        for x, y, batch_names in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            pred = logits.argmax(dim=1)                 # [B,H,W]
            acc.update(pred, y)
            pred_np = pred.cpu().numpy().astype(np.uint8)

            for k, name in enumerate(batch_names):
                img = load_image(img_map[name])         # RGB 原始分辨率
                H, W = img.shape[:2]
                pred_full = cv2.resize(pred_np[k], (W, H),
                                       interpolation=cv2.INTER_NEAREST)
                pval = id_to_value[pred_full]           # 0/1/2 -> 0/255/128
                cv2.imwrite(str(pred_dir / f"{name}.png"), pval)

                gi = names.index(name)
                if gi in vis_indices:
                    ov = overlay(img, pred_full)
                    cv2.imwrite(str(vis_dir / f"{name}.png"),
                                cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))

    m = acc.compute(cfg.class_names)
    print("[test] " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
    with open(out_dir / "test_metrics.txt", "w") as f:
        for k, v in m.items():
            f.write(f"{k}={v:.4f}\n")
        f.write(f"n={len(names)}\n")
    print(f"[saved] preds -> {pred_dir}\n        vis -> {vis_dir}")


if __name__ == "__main__":
    main()
