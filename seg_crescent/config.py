"""第二阶段训练配置：肾小球 + 新月体 三分类分割。

标签约定（与数据集 mask 一致）：
    background  = 0
    glomerulus  = 255
    crescent    = 128
内部类别 id（训练用）：0=background, 1=glomerulus, 2=crescent。
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # ---- 数据 ----
    data_root: str = "/media/t/新加卷1/LAP/pathology/data/model2/573data_split_normalized"
    train_img_dir: str = "train/Images"
    train_mask_dir: str = "train/masks"
    val_img_dir: str = "val/Images"
    val_mask_dir: str = "val/masks"
    test_img_dir: str = "test/Images"
    test_mask_dir: str = "test/masks"

    aug_mode: str = "basic"          # "basic" 或 "strong"

    # ---- 标签 ----
    # 原始 mask 像素值 → 内部类别 id
    glomerulus_value: int = 255       # -> class 1
    crescent_value: int = 128         # -> class 2
    # (其余像素 -> class 0 background)
    class_names: tuple = ("background", "glomerulus", "crescent")

    # ---- 模型 ----
    arch: str = "unet"               # smp 架构名
    encoder: str = "resnet34"
    encoder_weights: str = "imagenet"
    in_channels: int = 3
    classes: int = 3                  # bg / glom / crescent

    # ---- 训练 ----
    img_size: int = 512
    batch_size: int = 16
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 8
    amp: bool = True
    patience: int = 15               # early stop

    # ---- 损失 ----
    loss: str = "cedice"             # "cedice" 或 "focal"
    class_weights: tuple = (1.0, 2.0, 5.0)   # bg, glom, crescent —— 上調新月体
    ce_weight: float = 0.5
    dice_weight: float = 0.5
    focal_gamma: float = 2.0

    # ---- 指标 / 模型选择 ----
    select_metric: str = "crescent_dice"     # "crescent_dice" 或 "macro_dice"

    # ---- 输出 ----
    out_root: str = "/media/t/新加卷1/LAP/pathology/seg_crescent/runs/default"
    ckpt_name: str = "best.pth"

    # imagenet 归一化
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)

    # ---- 路径属性 ----
    @property
    def train_img_path(self) -> Path:
        return Path(self.data_root) / self.train_img_dir

    @property
    def train_mask_path(self) -> Path:
        return Path(self.data_root) / self.train_mask_dir

    @property
    def val_img_path(self) -> Path:
        return Path(self.data_root) / self.val_img_dir

    @property
    def val_mask_path(self) -> Path:
        return Path(self.data_root) / self.val_mask_dir

    @property
    def test_img_path(self) -> Path:
        return Path(self.data_root) / self.test_img_dir

    @property
    def test_mask_path(self) -> Path:
        return Path(self.data_root) / self.test_mask_dir

    @property
    def out_dir(self) -> Path:
        p = Path(self.out_root)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def ckpt_path(self) -> Path:
        return self.out_dir / self.ckpt_name
