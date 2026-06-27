#!/usr/bin/env bash
# 第二阶段新月体分割 baseline：训练 + 测试。
# 在 host t 上运行（GPU + 数据都在 t）。
set -euo pipefail

PY="$HOME/anaconda3/envs/dinov2/bin/python"
cd "$(dirname "$0")"

OUT="${1:-default}"
echo "=== train ($OUT) ==="
"$PY" train.py --out "$OUT"
echo "=== predict ($OUT) ==="
"$PY" predict.py --out "$OUT"
