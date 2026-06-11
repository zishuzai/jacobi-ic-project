"""解Ax=b，记录迭代次数、时间、残差"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .ic_factorization import ic_factorization
from .triangular_solve import TriangularMode, TriangularSolveConfig, triangular_solve


@dataclass
class PCGResult:
    # 记录近似解、迭代次数、是否在maxiter内收敛、相对残差序列、迭代用时、预条件用时
    x: np.ndarray
    num_iterations: int
    converged: bool
    residual_history: list[float] = field(default_factory=list)
    solve_time: float = 0.0
    setup_time: float = 0.0


@dataclass
class ICPreconditioner:
    # 预条件
    L: sp.csr_matrix
    solve_config: TriangularSolveConfig
    block_sizes: list[int] | None = None

    def apply(self, r: np.ndarray) -> np.ndarray:
        # 用给定预条件求解
        cfg = TriangularSolveConfig(
            mode=self.solve_config.mode,
            num_sweeps=self.solve_config.num_sweeps,
            block_sizes=self.block_sizes,
        )
        y = triangular_solve(self.L, r, cfg, lower=True)
        return triangular_solve(self.L.T.tocsr(), y, cfg, lower=False)


def pcg(
    A: sp.csr_matrix,
    b: np.ndarray,
    preconditioner: ICPreconditioner,
    *,
    x0: np.ndarray | None = None,
    tol: float = 1e-6,
    maxiter: int | None = None,
) -> PCGResult:
    n = A.shape[0]
    if maxiter is None:
        maxiter = 10 * n

    # 初解同论文为0向量
    x = np.zeros(n) if x0 is None else x0.copy()
    r = b - A @ x
    r0_norm = np.linalg.norm(r)
    if r0_norm == 0.0:
        return PCGResult(x=x, num_iterations=0, converged=True, residual_history=[0.0])

    # z = M^-1 * r
    z = preconditioner.apply(r)
    p = z.copy()
    rz_old = float(r @ z)
    history = [1.0]

    t0 = time.perf_counter()
    converged = False
    it = 0

    # 迭代求解
    for it in range(1, maxiter + 1):
        # α = r^T * z / p^T * A * p
        # x = x + α * p
        # r = r - α * A * p
        Ap = A @ p
        alpha = rz_old / float(p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        # 计算相对残差判断收敛
        rel = np.linalg.norm(r) / r0_norm
        history.append(rel)
        if rel < tol:
            converged = True
            break

        # 再次预条件，更新p
        z = preconditioner.apply(r)
        rz_new = float(r @ z)
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new

    elapsed = time.perf_counter() - t0
    return PCGResult(
        x=x,
        num_iterations=it,
        converged=converged,
        residual_history=history,
        solve_time=elapsed,
    )


def build_ic_preconditioner(
    A: sp.csr_matrix,
    *,
    fill_level: int = 0,
    mode: TriangularMode = TriangularMode.EXACT,
    num_sweeps: int = 1,
    block_sizes: list[int] | None = None,
) -> tuple[ICPreconditioner, float]:
    """把IC(k)因子和（exact / Jacobi / block Jacobi）打包成一个预条件对象，并返回分解花了多久"""
    t0 = time.perf_counter()
    L = ic_factorization(A, fill_level=fill_level)
    setup = time.perf_counter() - t0
    precond = ICPreconditioner(
        L=L,
        solve_config=TriangularSolveConfig(mode=mode, num_sweeps=num_sweeps),
        block_sizes=block_sizes,
    )
    return precond, setup
