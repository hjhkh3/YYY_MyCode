#!/usr/bin/env bash
# set -euo pipefail

# ===== 固定路径 =====
PYTHON_BIN="/home/jiaorunyi/miniconda3/envs/detection/bin/python"
SCRIPT_PATH="/home/jiaorunyi/YYY_MyCode/yolox/data/datasets/count_gen1_samples.py"

# ===== 所有参数都写在脚本里 =====
DATA_DIR="/data/jry/gen1"
SIZE=640
TM=4
AGGREGATION="micro_sum"   # 可选: sum | micro_sum | voxel_grid | voxel_cube | timesurface
MEASURE="count"           # 可选: count | timesurface
WINDOW_MS=-200

# ===== 执行 =====
"$PYTHON_BIN" "$SCRIPT_PATH" \
  --data_dir "$DATA_DIR" \
  --size "$SIZE" \
  --tm "$TM" \
  --aggregation "$AGGREGATION" \
  --measure "$MEASURE" \
  --window_ms "$WINDOW_MS"
