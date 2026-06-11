"""精确与 Jacobi / 块 Jacobi 稀疏三角求解（论文公式 (2)(3)）。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular


class TriangularMode(str, Enum):
    EXACT = "exact"
    JACOBI = "jacobi"
    BLOCK_JACOBI = "block_jacobi"


@dataclass
class TriangularSolveConfig:
    mode: TriangularMode = TriangularMode.EXACT
    num_sweeps: int = 1
    block_sizes: list[int] | None = None  # 每个块包含的行数


def exact_triangular_solve(R: sp.csr_matrix, c: np.ndarray, *, lower: bool = True) -> np.ndarray:
    """精确前/回代"""
    return spsolve_triangular(R.tocsr(), c, lower=lower, unit_diagonal=False)


def jacobi_triangular_solve(
    R: sp.csr_matrix,
    c: np.ndarray,
    num_sweeps: int,
) -> np.ndarray:
    """标量Jacobi迭代 y^{k+1} = y^k + D^{-1}(c - R y^k),  y^0 = D^{-1} c"""
    diag = R.diagonal()
    d_inv = 1.0 / diag

    y = d_inv * c
    if num_sweeps == 0:
        return y

    R = R.tocsr()
    for _ in range(num_sweeps):
        residual = c - R @ y
        y = y + d_inv * residual
    return y


def _extract_block_inverse(R: sp.csr_matrix, start: int, size: int) -> np.ndarray:
    """切出一块对角子矩阵并求逆"""
    block = R[start : start + size, start : start + size].toarray()
    return np.linalg.inv(block)


def block_jacobi_triangular_solve(
    R: sp.csr_matrix,
    c: np.ndarray,
    num_sweeps: int,
    block_sizes: list[int],
) -> np.ndarray:
    """块Jacobi迭代，y^{k+1} = y^k + D^{-1}(c - R y^k),  y^0 = D^{-1} c，其中D为块对角"""
    n = R.shape[0]
    inv_blocks: list[np.ndarray] = []
    offsets: list[int] = []
    pos = 0
    # 切出块对角子矩阵并求逆
    for bs in block_sizes:
        offsets.append(pos)
        inv_blocks.append(_extract_block_inverse(R, pos, bs))
        pos += bs

    # 应用块对角逆矩阵
    def apply_block_inv(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        for inv_b, off, bs in zip(inv_blocks, offsets, block_sizes):
            out[off : off + bs] = inv_b @ v[off : off + bs]
        return out

    y = apply_block_inv(c)
    if num_sweeps == 0:
        return y

    R = R.tocsr()
    for _ in range(num_sweeps):
        residual = c - R @ y
        y = y + apply_block_inv(residual)
    return y


def triangular_solve(
    R: sp.csr_matrix,
    c: np.ndarray,
    config: TriangularSolveConfig,
    *,
    lower: bool = True,
) -> np.ndarray:
    """入口"""
    if config.mode == TriangularMode.EXACT:
        return exact_triangular_solve(R, c, lower=lower)

    if config.mode == TriangularMode.JACOBI:
        return jacobi_triangular_solve(R, c, config.num_sweeps)

    if config.mode == TriangularMode.BLOCK_JACOBI:
        return block_jacobi_triangular_solve(R, c, config.num_sweeps, config.block_sizes)

    raise ValueError(f"未知模式: {config.mode}")


def triangular_solve_history(
    R: sp.csr_matrix,
    c: np.ndarray,
    max_sweeps: int,
    *,
    block_sizes: list[int] | None = None,
) -> list[float]:
    """记录每次sweep后的相对残差||c - R y||/||c||"""
    norm_c = np.linalg.norm(c)
    if norm_c == 0.0:
        norm_c = 1.0

    if block_sizes is None:
        # 标量Jacobi
        y = np.zeros_like(c)
        diag = R.diagonal()
        d_inv = 1.0 / diag
        y = d_inv * c
        history = [np.linalg.norm(c - R @ y) / norm_c]
        R = R.tocsr()
        for _ in range(max_sweeps):
            y = y + d_inv * (c - R @ y)
            history.append(np.linalg.norm(c - R @ y) / norm_c)
        return history

    # 块Jacobi
    config = TriangularSolveConfig(
        mode=TriangularMode.BLOCK_JACOBI,
        num_sweeps=0,
        block_sizes=block_sizes,
    )
    y = triangular_solve(R, c, config)
    history = [np.linalg.norm(c - R @ y) / norm_c]
    for s in range(1, max_sweeps + 1):
        config.num_sweeps = 1
        # 增量 sweep：从当前 y 再迭代一步
        y = block_jacobi_triangular_solve(R, c, s, block_sizes)
        history.append(np.linalg.norm(c - R @ y) / norm_c)
    return history
