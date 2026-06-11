"""从 poisson2d sweep 数据生成三张中文图（图1～图3）。"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _read_sweep_csv(path: Path):
    sweeps, iters, times = [], [], []
    exact_iters = None
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["sweeps"] == "exact":
                exact_iters = int(row["pcg_iters"])
                continue
            sweeps.append(int(row["sweeps"]))
            iters.append(int(row["pcg_iters"]))
            times.append(float(row["pcg_time"]))
    return sweeps, iters, times, exact_iters


def _read_tri_csv(path: Path):
    sweeps, scalar, block = [], [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sweeps.append(int(row["sweep"]))
            scalar.append(float(row["scalar_jacobi"]))
            block.append(float(row["block_jacobi"]))
    return sweeps, scalar, block


def main() -> None:
    sweep_csv = RESULTS / "poisson2d_sweep.csv"
    tri_csv = RESULTS / "poisson2d_tri_residual.csv"
    sweeps, iters, times, exact_iters = _read_sweep_csv(sweep_csv)
    tri_s, tri_scalar, tri_block = _read_tri_csv(tri_csv)

    # 图1 三角相对残差
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(tri_s, tri_scalar, "o-", label="标量 Jacobi")
    ax.semilogy(tri_s, tri_block, "s-", label="块 Jacobi")
    ax.set_xlabel("Jacobi sweep 次数")
    ax.set_ylabel("相对三角残差 $\\|c-Ry\\|/\\|c\\|$")
    ax.set_title("poisson2d，IC(0)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig1_tri_residual.png", dpi=150)
    plt.close(fig)

    # 图2 PCG 迭代次数
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweeps, iters, "o-", label="Jacobi 预条件")
    if exact_iters is not None:
        ax.axhline(exact_iters, color="r", ls="--", label=f"Exact 预条件 ({exact_iters} 次)")
    ax.set_xlabel("Jacobi sweep 次数")
    ax.set_ylabel("PCG 迭代次数")
    ax.set_title("poisson2d，IC(0)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig2_pcg_iterations.png", dpi=150)
    plt.close(fig)

    # 图3 PCG 时间
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweeps, times, "o-", color="C2")
    ax.set_xlabel("Jacobi sweep 次数")
    ax.set_ylabel("PCG 求解时间 (s)")
    ax.set_title("poisson2d，IC(0)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig3_pcg_time.png", dpi=150)
    plt.close(fig)

    print("已保存 fig1_tri_residual.png, fig2_pcg_iterations.png, fig3_pcg_time.png")


if __name__ == "__main__":
    main()
