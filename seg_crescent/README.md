# 第二阶段：新月体精细分割 baseline

在第一阶段（`seg_smp`）定位到的肾小球 patch 上，做**三分类精细分割**：
**背景 / 肾小球 / 新月体**（标签 `0 / 255 / 128` → 内部类别 `0 / 1 / 2`）。

## 环境
在 host `t` 上运行（GPU + 数据都在 t）：
```
~/anaconda3/envs/dinov2/bin/python   # torch 2.8+CUDA, smp 0.5.0, albumentations 2.0.8
```

## 数据
```
/media/t/新加卷1/LAP/pathology/data/model2/573data_split_normalized
├── train/{Images,masks}   401 张   (.jpg / .png)
├── val/{Images,masks}      86 张
└── test/{Images,masks}     86 张
```
- mask 标签：`0`=背景, `255`=肾小球, `128`=新月体。
- 路径含中文，`dataset.py` 用 `np.fromfile + cv2.imdecode` 读取。
- 直接用现成 train/val/test 划分，不再切分。

## 快速开始
```bash
# 冒烟（1 epoch、小 batch）
~/anaconda3/envs/dinov2/bin/python train.py --smoke --out smoke

# 全量 baseline（训练 + 测试）
bash run.sh default

# 仅测试已有 best
~/anaconda3/envs/dinov2/bin/python predict.py --out default
```

常用参数：`--arch --encoder --aug {basic,strong} --img-size --batch --epochs --loss {cedice,focal} --select {crescent_dice,macro_dice} --out`

## baseline 默认值
| 项 | 默认 | 说明 |
|---|---|---|
| 模型 | U-Net + ResNet34(imagenet) | `--arch/--encoder` 可换 |
| 任务 | 3 类 softmax | 单模型，标签互斥 |
| 输入 | 512×512 | resize；`--img-size 768` 可换 |
| 损失 | 加权 CE + 多类 Dice | `class_weights=(1,2,5)` 上調新月体；`--loss focal` 可换 |
| 增强 | HEDJitter + 颜色 + 几何 | `--aug strong` 加弹性/网格形变 |
| 指标 | 数据集级逐类 Dice/IoU/Prec/Recall + macro | TP/FP/FN 累积 |
| 选 best | crescent_dice | `--select macro_dice` 可换 |
| 训练 | AdamW + cosine + AMP + early stop(patience=15) | |

输出：`/media/t/新加卷1/LAP/pathology/seg_crescent/runs/<out>/`
- `best.pth` `train_log.csv` `test_metrics.txt`
- `test_preds/`：预测 mask（0/255/128，原始分辨率）
- `test_vis/`：叠加图（肾小球轮廓绿、新月体轮廓红）

## 关键正确性点
- 中文路径必须 `np.fromfile + cv2.imdecode`，`cv2.imread` 在 Linux 上对中文路径返回 None。
- 标签重映射用 LUT（不能用整除：`255//128` 与 `128//128` 都得 1）。
- 多分类 mask 保持整数类别索引（`ToTensorV2` 后 `.long()`）。
- 指标用数据集级 TP/FP/FN 累积，避免新月体稀疏时逐图空 mask 的噪声。

## 升级路径（7 项难点 → 旋钮）
| 难点 | 旋钮 |
|---|---|
| 1 小目标/类别不平衡 | `--loss focal`；调 `class_weights`；过采样阳性图 |
| 2 形态多变 | `--aug strong`（弹性/网格形变）；更强 encoder |
| 3 边界模糊 | `--img-size 768/1024`；高分辨率切块/滑窗 |
| 4 相似结构误检 | 看 `*_prec`；调权重；加边界损失 |
| 5 染色批次差异 | HEDJitter 已内置；可加 stain normalization |
| 6 依赖上下文 | 多分类已强制学肾小球结构；可换更大感受野 arch |
| 7 定位+精分割 | 本阶段为精分割（patch 已裁好）；定位见 `seg_smp` |

其它可加：TTA、过采样阳性图、更强的 encoder（efficientnet-b3/resnet50）、tiling 滑窗推理。
