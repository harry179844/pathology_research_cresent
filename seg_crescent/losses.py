"""三分类损失函数与评估指标（背景 / 肾小球 / 新月体）。

类别 id：0=background, 1=glomerulus, 2=crescent。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


def _one_hot(targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    """targets: [B,H,W] long -> [B,C,H,W] float。"""
    b, h, w = targets.shape
    out = torch.zeros(b, num_classes, h, w,
                      device=targets.device, dtype=torch.float32)
    out.scatter_(1, targets.unsqueeze(1), 1.0)
    return out


def _foreground_dice(logits, targets, num_classes):
    """多类 Dice（前景类 glom+crescent 平均）。返回 loss（越大越差）。"""
    probs = F.softmax(logits, dim=1)
    gt = _one_hot(targets, num_classes)
    dims = (0, 2, 3)
    inter = (probs * gt).sum(dim=dims)
    denom = probs.sum(dim=dims) + gt.sum(dim=dims)
    dice_c = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return dice_c[1:].mean()           # 排除背景


class CEDiceLoss(nn.Module):
    """加权 CrossEntropy + 多类 Dice（前景平均）。"""

    def __init__(self, cfg: Config):
        super().__init__()
        w = torch.tensor(cfg.class_weights, dtype=torch.float32)
        self.ce = nn.CrossEntropyLoss(weight=w)
        self.ce_w = cfg.ce_weight
        self.dice_w = cfg.dice_weight
        self.num_classes = cfg.classes

    def forward(self, logits, targets):
        ce = self.ce(logits, targets)
        dice = _foreground_dice(logits, targets, self.num_classes)
        return self.ce_w * ce + self.dice_w * dice


class FocalDiceLoss(nn.Module):
    """Focal CE（带类别权重）+ 多类 Dice（前景平均）。聚焦难样本/小类。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.alpha = torch.tensor(cfg.class_weights, dtype=torch.float32)
        self.gamma = cfg.focal_gamma
        self.ce_w = cfg.ce_weight
        self.dice_w = cfg.dice_weight
        self.num_classes = cfg.classes

    def _focal(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        ce = F.cross_entropy(logits, targets,
                             weight=self.alpha.to(logits.device),
                             reduction="none")
        return (((1.0 - pt) ** self.gamma) * ce).mean()

    def forward(self, logits, targets):
        focal = self._focal(logits, targets)
        dice = _foreground_dice(logits, targets, self.num_classes)
        return self.ce_w * focal + self.dice_w * dice


def build_criterion(cfg: Config):
    if cfg.loss == "focal":
        return FocalDiceLoss(cfg)
    return CEDiceLoss(cfg)


class MetricAccumulator:
    """数据集级（micro）逐类 TP/FP/FN 累积。

    相比逐图平均更稳，避免新月体稀疏时空 mask 造成的噪声。
    """

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.tp = [0] * self.num_classes
        self.fp = [0] * self.num_classes
        self.fn = [0] * self.num_classes

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        # pred, target: [B,H,W] long
        pred = pred.detach().cpu()
        target = target.detach().cpu()
        for c in range(self.num_classes):
            p = (pred == c)
            t = (target == c)
            self.tp[c] += int((p & t).sum())
            self.fp[c] += int((p & ~t).sum())
            self.fn[c] += int((~p & t).sum())

    def compute(self, class_names=None):
        eps = 1e-7
        out = {}
        fg_dice, fg_iou = [], []
        for c in range(self.num_classes):
            name = class_names[c] if class_names else f"c{c}"
            tp, fp, fn = self.tp[c], self.fp[c], self.fn[c]
            dice = (2 * tp) / (2 * tp + fp + fn + eps)
            iou = tp / (tp + fp + fn + eps)
            out[f"{name}_dice"] = dice
            out[f"{name}_iou"] = iou
            out[f"{name}_prec"] = tp / (tp + fp + eps)
            out[f"{name}_rec"] = tp / (tp + fn + eps)
            if c >= 1:                       # 前景类
                fg_dice.append(dice)
                fg_iou.append(iou)
        out["macro_dice"] = sum(fg_dice) / max(len(fg_dice), 1)
        out["macro_iou"] = sum(fg_iou) / max(len(fg_iou), 1)
        # 新月体固定为 class 2
        tp, fp, fn = self.tp[2], self.fp[2], self.fn[2]
        out["crescent_dice"] = (2 * tp) / (2 * tp + fp + fn + eps)
        return out
