# 不完全分解预条件中稀疏三角方程的迭代近似

## 一键复现报告结果

```bash
bash run_all.sh
```

## 项目结构

```
jacobi_ic_project/
├── src/jic/                          # 核心算法库
│   ├── matrix_utils.py               # 矩阵加载、RCM 排序、列缩放
│   ├── ic_factorization.py           # IC(0)/IC(1) 不完全 Cholesky 分解
│   ├── triangular_solve.py           # Exact / Jacobi / 块 Jacobi 三角求解
│   ├── blocking.py                   # supervariable amalgamation 分块
│   ├── pcg.py                        # IC 预条件 PCG
│   └── metrics.py                    # odd、bodd 等非对角占优指标
├── experiments/                      # 报告实验脚本
│   ├── poisson2d_sweep.py            # §3.2 sweep 扫描 → 表 5/6 CSV
│   ├── generate_figures_cn.py        # §3.2 图 1～3
│   ├── multi_matrix_sweep.py         # §3.2.3 多矩阵最优 sweep → 表 7
│   └── three_mode_comparison.py      # §3.3 三模式对比 → 表 8
├── data/matrices/                    # 测试矩阵（Matrix Market）
│   ├── poisson2d.mtx
│   ├── tridiag.mtx
│   ├── bcsstk08.mtx
│   └── bcsstk24.mtx
├── results/                          # 运行 run_all.sh 后生成
│   ├── poisson2d_tri_residual.csv    # 表 5；图 1 数据源
│   ├── poisson2d_sweep.csv           # 表 6；图 2/3 数据源
│   ├── fig1_tri_residual.png         # 图 1
│   ├── fig2_pcg_iterations.png       # 图 2
│   ├── fig3_pcg_time.png           # 图 3
│   ├── matrix_summary.csv            # 表 7
│   └── three_mode_comparison.csv     # 表 8
├── run_all.sh                        # 一键复现报告全部 CSV 与图
├── requirements.txt
└── README.md
```

## 环境配置

```bash
cd jacobi_ic_project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

## 测试矩阵

| 名称 | 说明 |
|------|------|
| `poisson2d` | 2D Poisson，§3.2 sweep |
| `tridiag` | 三对角 SPD |
| `bcsstk08` | 工程 SPD |
| `bcsstk24` | 难例，§3.3 |

矩阵文件放在 `data/matrices/`。

## 实验脚本与报告对应

| 脚本 | 报告位置 | 输出 |
|------|---------|------|
| `poisson2d_sweep.py` | §3.2 | `poisson2d_sweep.csv`, `poisson2d_tri_residual.csv` |
| `generate_figures_cn.py` | §3.2 | `fig1_tri_residual.png`～`fig3_pcg_time.png` |
| `multi_matrix_sweep.py` | §3.2.3 | `matrix_summary.csv` |
| `three_mode_comparison.py` | §3.3 | `three_mode_comparison.csv` |

