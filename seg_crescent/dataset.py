"""三分类数据集、Unicode 安全 IO、标签重映射、染色增强、加载。

标签：mask 像素 0/128/255 -> 内部类别 id 0/1/2（bg/glom/crescent）。
路径含中文（新加卷1），故用 np.fromfile + cv2.imdecode 读取。
"""
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import Config

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
MASK_EXTS = (".png", ".tif", ".tiff", ".bmp")


# ===================== IO =====================

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """支持中文路径的图像读取。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags)


def load_image(path) -> np.ndarray:
    """读图，返回 RGB uint8 HWC。"""
    img = imread_unicode(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"read image failed: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(img)


def build_label_lut(cfg: Config) -> np.ndarray:
    """256 项查找表：原始像素值 -> 类别 id。未列出的值归为背景。"""
    lut = np.zeros(256, dtype=np.uint8)
    lut[cfg.glomerulus_value] = 1
    lut[cfg.crescent_value] = 2
    return lut


def load_mask(path, lut: np.ndarray) -> np.ndarray:
    """读 mask，用 LUT 重映射为 0/1/2 uint8 HW。"""
    m = imread_unicode(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"read mask failed: {path}")
    if m.ndim == 3:
        if np.all(m[..., 0] == m[..., 1]) and np.all(m[..., 1] == m[..., 2]):
            m = m[..., 0]
        else:
            raise ValueError(f"彩色 mask，非类别 id mask: {path}")
    m = np.take(lut, m)                 # 0/128/255 -> 0/1/2
    return m.astype(np.uint8)


# ===================== 染色增强 =====================

class HEDJitter(A.ImageOnlyTransform):
    """H&E 染色空间抖动，缓解染色批次/扫描差异（难点 5）。

    基于 Ruifrok & Johnston (2001) 染色矩阵。
    """

    def __init__(self, theta=0.2, p=0.5):
        super().__init__(p=p)
        self.theta = theta
        self.hed_from_rgb = np.array([
            [0.65, 0.70, 0.29],
            [0.07, 0.99, 0.11],
            [0.27, 0.57, 0.78],
        ], dtype=np.float32)
        self.rgb_from_hed = np.linalg.inv(self.hed_from_rgb)

    def apply(self, img, **params):
        img = img.astype(np.float32) / 255.0
        shape = img.shape
        flat = img.reshape(-1, 3)
        stains = -np.log(np.clip(flat, 1e-6, 1.0)) @ self.hed_from_rgb
        alpha = 1.0 + np.random.uniform(-self.theta, self.theta, 3).astype(np.float32)
        stains = stains * alpha
        rgb = np.exp(-stains @ self.rgb_from_hed)
        rgb = np.clip(rgb, 0.0, 1.0)
        return (rgb.reshape(shape) * 255.0).astype(np.uint8)


# ===================== 增强 / 数据集 =====================

def build_transforms(cfg: Config, train: bool) -> A.Compose:
    norm = A.Normalize(mean=list(cfg.mean), std=list(cfg.std))
    size = cfg.img_size

    color_geo = [
        HEDJitter(theta=0.2, p=0.4),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2,
                                   contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20,
                             val_shift_limit=10, p=0.3),
        A.CLAHE(p=0.3),
        A.GaussNoise(p=0.2),
    ]

    if train:
        layers = list(color_geo) + [A.Resize(size, size)]
        if cfg.aug_mode == "strong":
            # 在训练尺寸上做形变，避免高分辨率下耗时
            layers += [
                A.ElasticTransform(alpha=80, sigma=8, p=0.3),
                A.GridDistortion(p=0.3),
                A.GaussianBlur(p=0.2),
            ]
        layers += [norm, A.ToTensorV2()]
    else:
        layers = [A.Resize(size, size), norm, A.ToTensorV2()]
    return A.Compose(layers)


class CrescentDataset(Dataset):
    def __init__(self, names, img_map, mask_map, tfm, lut):
        self.names = names
        self.img_map = img_map
        self.mask_map = mask_map
        self.tfm = tfm
        self.lut = lut

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img = load_image(self.img_map[name])
        mask = load_mask(self.mask_map[name], self.lut)
        aug = self.tfm(image=img, mask=mask)
        x = aug["image"].float()          # C,H,W
        y = aug["mask"].long()            # H,W (类别索引)
        return x, y, name


def build_file_map(folder, exts):
    folder = Path(folder)
    return {p.stem: p for p in folder.iterdir()
            if p.suffix.lower() in exts}


def list_pairs(img_dir, mask_dir):
    """返回 (common_stems, img_map, mask_map)。"""
    img_map = build_file_map(img_dir, IMG_EXTS)
    mask_map = build_file_map(mask_dir, MASK_EXTS)
    common = sorted(set(img_map) & set(mask_map))
    return common, img_map, mask_map


def build_dataloaders(cfg: Config):
    from torch.utils.data import DataLoader

    lut = build_label_lut(cfg)
    tr_names, tr_img, tr_mask = list_pairs(cfg.train_img_path, cfg.train_mask_path)
    va_names, va_img, va_mask = list_pairs(cfg.val_img_path, cfg.val_mask_path)

    train_ds = CrescentDataset(tr_names, tr_img, tr_mask,
                               build_transforms(cfg, True), lut)
    val_ds = CrescentDataset(va_names, va_img, va_mask,
                             build_transforms(cfg, False), lut)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              shuffle=True, num_workers=cfg.num_workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)
    return train_loader, val_loader, (tr_names, va_names)


def build_test_loader(cfg: Config):
    from torch.utils.data import DataLoader

    lut = build_label_lut(cfg)
    te_names, te_img, te_mask = list_pairs(cfg.test_img_path, cfg.test_mask_path)
    ds = CrescentDataset(te_names, te_img, te_mask,
                         build_transforms(cfg, False), lut)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers, pin_memory=True)
    return loader, te_names
