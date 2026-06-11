"""3.2 poisson2d：Jacobi sweep扫描，输出报告表5/6。"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jic.blocking import supervariable_amalgamation
from jic.ic_factorization import ic_factorization
from jic.matrix_utils import load_matrix, prepare_matrix
from jic.pcg import build_ic_preconditioner, pcg
from jic.triangular_solve import TriangularMode, triangular_solve_history

RESULTS = ROOT / "results"
MATRIX = "poisson2d"
FILL_LEVEL = 0
MAX_SWEEPS = 10
BLOCK_SIZE = 12


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    A, _info = prepare_matrix(load_matrix(MATRIX))
    b = np.ones(A.shape[0])
    L = ic_factorization(A, fill_level=FILL_LEVEL)

    rng = np.random.default_rng(42)
    c = rng.standard_normal(A.shape[0])
    block_sizes = supervariable_amalgamation(A, BLOCK_SIZE).block_sizes
    tri_hist = triangular_solve_history(L, c, MAX_SWEEPS)
    tri_hist_block = triangular_solve_history(L, c, MAX_SWEEPS, block_sizes=block_sizes)

    precond_exact, _ = build_ic_preconditioner(
        A, fill_level=FILL_LEVEL, mode=TriangularMode.EXACT, num_sweeps=0
    )
    exact_result = pcg(A, b, precond_exact, tol=1e-6, maxiter=10000)

    sweep_rows: list[dict] = []
    for sweeps in range(0, MAX_SWEEPS + 1):
        precond, _ = build_ic_preconditioner(
            A, fill_level=FILL_LEVEL, mode=TriangularMode.JACOBI, num_sweeps=sweeps
        )
        result = pcg(A, b, precond, tol=1e-6, maxiter=10000)
        sweep_rows.append(
            {
                "sweeps": sweeps,
                "pcg_iters": result.num_iterations,
                "pcg_time": result.solve_time,
                "converged": int(result.converged),
            }
        )

    sweep_csv = RESULTS / "poisson2d_sweep.csv"
    with sweep_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sweeps", "pcg_iters", "pcg_time", "converged"])
        writer.writeheader()
        writer.writerows(sweep_rows)
        writer.writerow(
            {
                "sweeps": "exact",
                "pcg_iters": exact_result.num_iterations,
                "pcg_time": exact_result.solve_time,
                "converged": int(exact_result.converged),
            }
        )

    tri_csv = RESULTS / "poisson2d_tri_residual.csv"
    with tri_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sweep", "scalar_jacobi", "block_jacobi"])
        for s in range(len(tri_hist)):
            writer.writerow([s, tri_hist[s], tri_hist_block[s]])

    print(f"已保存 {sweep_csv.name}, {tri_csv.name}")


if __name__ == "__main__":
    main()
