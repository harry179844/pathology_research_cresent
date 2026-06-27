"""模型构建（segmentation_models_pytorch，三分类）。"""
import segmentation_models_pytorch as smp

from config import Config


def build_model(cfg: Config):
    arch = cfg.arch.lower()
    kwargs = dict(
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights,
        in_channels=cfg.in_channels,
        classes=cfg.classes,
    )
    if arch == "unet":
        model = smp.Unet(**kwargs)
    elif arch == "unetplusplus":
        model = smp.UnetPlusPlus(**kwargs)
    elif arch == "manet":
        model = smp.MAnet(**kwargs)
    elif arch == "deeplabv3plus":
        model = smp.DeepLabV3Plus(**kwargs)
    else:
        raise ValueError(f"未知架构: {arch}")
    return model
