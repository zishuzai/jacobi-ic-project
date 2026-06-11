"""§.2.3 多矩阵sweep批量实验，输出报告表7。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jic.blocking import BlockPartition, supervariable_amalgamation
from jic.matrix_utils import load_matrix, prepare_matrix
from jic.metrics import block_off_diagonal_dominance, off_diagonal_dominance
from jic.pcg import build_ic_preconditioner, pcg
from jic.triangular_solve import TriangularMode

RESULTS = ROOT / "results"
MATRICES = ["poisson2d", "tridiag", "bcsstk08", "bcsstk24"]
FILL_LEVEL = 0
MAX_SWEEPS = 10
BLOCK_SIZE = 12


def run_one(matrix_name: str, mode: TriangularMode, sweeps: int) -> dict:
    A, info = prepare_matrix(load_matrix(matrix_name))
    b = np.ones(A.shape[0])
    block_sizes = None
    if mode == TriangularMode.BLOCK_JACOBI:
        block_sizes = supervariable_amalgamation(A, BLOCK_SIZE).block_sizes

    precond, setup_time = build_ic_preconditioner(
        A,
        fill_level=FILL_LEVEL,
        mode=mode,
        num_sweeps=sweeps,
        block_sizes=block_sizes,
    )
    result = pcg(A, b, precond, tol=1e-6, maxiter=10000)
    odd = off_diagonal_dominance(precond.L)
    bodd = None
    if block_sizes is not None:
        bodd = block_off_diagonal_dominance(precond.L, BlockPartition(block_sizes))

    return {
        "matrix": matrix_name,
        "n": info["n"],
        "nnz": info["nnz"],
        "fill_level": FILL_LEVEL,
        "mode": mode.value,
        "sweeps": sweeps,
        "pcg_iterations": result.num_iterations,
        "pcg_time": result.solve_time,
        "setup_time": setup_time,
        "converged": int(result.converged),
        "off_diag_dominance": odd,
        "block_off_diag_dominance": bodd,
    }


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    summary_rows = []
    for matrix, g in df.groupby("matrix"):
        exact = g[g["mode"] == "exact"]
        if exact.empty:
            continue
        exact_iters = int(exact.iloc[0]["pcg_iterations"])
        odd = float(exact.iloc[0]["off_diag_dominance"])
        n = int(exact.iloc[0]["n"])
        nnz = int(exact.iloc[0]["nnz"])
        fill_level = int(exact.iloc[0]["fill_level"])

        def best_for(mode: str):
            sub = g[(g["mode"] == mode) & (g["converged"] == 1)]
            if sub.empty:
                return None, None, False
            idx = sub["pcg_iterations"].idxmin()
            row = sub.loc[idx]
            return int(row["sweeps"]), int(row["pcg_iterations"]), True

        j_s, j_iters, j_ok = best_for("jacobi")
        b_s, b_iters, b_ok = best_for("block_jacobi")
        summary_rows.append(
            {
                "matrix": matrix,
                "n": n,
                "nnz": nnz,
                "fill_level": fill_level,
                "odd": odd,
                "exact_iters": exact_iters,
                "jacobi_best_s": j_s,
                "jacobi_best_iters": j_iters,
                "jacobi_ok": j_ok,
                "block_best_s": b_s,
                "block_best_iters": b_iters,
                "block_ok": b_ok,
                "jacobi_ratio": j_iters / exact_iters if j_ok and j_iters else None,
                "block_ratio": b_iters / exact_iters if b_ok and b_iters else None,
            }
        )
    return pd.DataFrame(summary_rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for name in MATRICES:
        print(f"=== {name} ===", flush=True)
        rows.append(run_one(name, TriangularMode.EXACT, 0))
        for sweeps in range(1, MAX_SWEEPS + 1):
            rows.append(run_one(name, TriangularMode.JACOBI, sweeps))
            rows.append(run_one(name, TriangularMode.BLOCK_JACOBI, sweeps))

    summary = summarize(rows)
    out = RESULTS / "matrix_summary.csv"
    summary.to_csv(out, index=False)
    print(f"已保存 {out.name}")


if __name__ == "__main__":
    main()
