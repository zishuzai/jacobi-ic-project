#!/usr/bin/env bash
# 一键复现报告全部图表与 CSV
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ROOT/src"
export MPLBACKEND=Agg

PY="${PYTHON:-python3}"

echo "=== §3.2 poisson2d sweep（表 5/6 CSV）==="
"$PY" "$ROOT/experiments/poisson2d_sweep.py"

echo "=== §3.2 图 1～3 ==="
"$PY" "$ROOT/experiments/generate_figures_cn.py"

echo "=== §3.2.3 多矩阵 sweep（表 7）==="
"$PY" "$ROOT/experiments/multi_matrix_sweep.py"

echo "=== §3.3 三模式对比（表 8）==="
"$PY" "$ROOT/experiments/three_mode_comparison.py"

echo "Done. 报告产物位于 $ROOT/results/"
