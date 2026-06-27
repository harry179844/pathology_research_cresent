# pathology_research_cresent

肾病理新月体（crescent）自动分割研究。

## 两阶段流水线
1. **第一阶段（肾小球定位）**：从 WSI 切块中定位/分割肾小球（独立项目，不在本仓库内）。
2. **第二阶段（新月体精细分割，本仓库）**：在已裁好的肾小球 patch 上做三分类精细分割 —— 背景 / 肾小球 / 新月体。

代码见 [`seg_crescent/`](seg_crescent/)，详细说明见 [seg_crescent/README.md](seg_crescent/README.md)。

## 数据
- 肾小球 patch 数据集（mask 标签 `0`=背景 / `255`=肾小球 / `128`=新月体）。
- 数据与 WSI 不上传（见 `.gitignore`），仅在训练主机本地存放。
