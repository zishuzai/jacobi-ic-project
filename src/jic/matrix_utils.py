"""矩阵加载、缩放与RCM排序，对应论文Section 3的预处理"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import scipy.sparse as sp
from scipy.io import mmread
from scipy.sparse.csgraph import reverse_cuthill_mckee

MATRIX_DIR = Path(__file__).resolve().parents[2] / "data" / "matrices"

# 仓库内已包含的矩阵
PROJECT_MATRIX_NAMES = (
    "poisson2d",
    "tridiag",
    "bcsstk08",
    "bcsstk24",
)

def load_matrix(name: str) -> sp.csr_matrix:
    """从data/matrices/<name>.mtx 加载矩阵"""
    path = MATRIX_DIR / f"{Path(name).stem}.mtx"
    return sp.csr_matrix(mmread(path))


def scale_matrix(A: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
    """列2-范数缩放，改善数值性质"""
    A = A.tocsc()
    col_norms = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel())
    col_norms[col_norms == 0.0] = 1.0
    inv = 1.0 / col_norms
    scaled = A @ sp.diags(inv, format="csc")
    scaled = sp.diags(inv, format="csc") @ scaled
    return scaled.tocsr(), inv


def rcm_permutation(A: sp.csr_matrix) -> np.ndarray:
    """Reverse Cuthill-McKee排序，使带宽尽量小"""
    perm = reverse_cuthill_mckee(A, symmetric_mode=True)
    if perm is None:
        return np.arange(A.shape[0])
    return np.asarray(perm, dtype=int)


def permute_matrix(A: sp.csr_matrix, perm: Iterable[int]) -> sp.csr_matrix:
    """根据RCM排序结果重排矩阵"""
    perm = np.asarray(list(perm), dtype=int)
    return A[perm, :][:, perm].tocsr()


def prepare_matrix(A: sp.csr_matrix) -> tuple[sp.csr_matrix, dict]:
    """论文实验流程：RCM 排序 -> 列缩放。"""
    info: dict = {}
    perm = rcm_permutation(A)
    A = permute_matrix(A, perm)
    info["rcm_perm"] = perm
    A, scale_vec = scale_matrix(A)
    info["scale_vec"] = scale_vec
    info["n"] = A.shape[0]
    info["nnz"] = A.nnz
    return A, info
