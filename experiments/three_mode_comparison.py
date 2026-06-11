"""3.3 三模式对比（Exact / Jacobi / Block Jacobi，s=1），输出报告表8"""

from __future__ import annotations

import sys
from pathlib import Path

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
BLOCK_SIZE = 12
SWEEPS = 1


def run_matrix(name: str) -> list[dict]:
    A, info = prepare_matrix(load_matrix(name))
    b = np.ones(A.shape[0])
    block_sizes = supervariable_amalgamation(A, BLOCK_SIZE).block_sizes
    rows: list[dict] = []

    configs = [
        ("exact", TriangularMode.EXACT, 0, None),
        ("jacobi", TriangularMode.JACOBI, SWEEPS, None),
        ("block_jacobi", TriangularMode.BLOCK_JACOBI, SWEEPS, block_sizes),
    ]
    for mode_name, mode, sweeps, blocks in configs:
        precond, setup = build_ic_preconditioner(
            A, fill_level=FILL_LEVEL, mode=mode, num_sweeps=sweeps, block_sizes=blocks
        )
        odd = off_diagonal_dominance(precond.L)
        bodd = None
        if blocks is not None:
            bodd = block_off_diagonal_dominance(precond.L, BlockPartition(blocks))
        result = pcg(A, b, precond, tol=1e-6, maxiter=10000)
        rows.append(
            {
                "matrix": name,
                "n": info["n"],
                "nnz": info["nnz"],
                "fill_level": FILL_LEVEL,
                "mode": mode_name,
                "sweeps": sweeps,
                "pcg_iterations": result.num_iterations,
                "pcg_time": result.solve_time,
                "setup_time": setup,
                "converged": int(result.converged),
                "odd": odd,
                "bodd": bodd,
            }
        )
        print(f"  {name} {mode_name:12s} iters={result.num_iterations}", flush=True)
    return rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for name in MATRICES:
        print(f"=== {name} ===", flush=True)
        rows.extend(run_matrix(name))

    out = RESULTS / "three_mode_comparison.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"已保存 {out.name}")


if __name__ == "__main__":
    main()
