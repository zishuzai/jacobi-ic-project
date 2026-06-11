"""IC(0)/IC(1)不完全Cholesky分解，对应论文中的IC预条件。"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _build_ic1_pattern(A: sp.csr_matrix) -> sp.csr_matrix:
    """fill_level=1时使用，构造0/1矩阵S，S[i,j]=1表示L[i,j]允许非零"""
    S = sp.tril(A, format="lil")
    S.setdiag(1)
    n = S.shape[0]

    # level==1，所以只扩展一层
    for i in range(n):
        for j in range(i):
            if S[i, j] != 0:
                continue
            for k in range(j):
                if S[i, k] != 0 and S[j, k] != 0:
                    S[i, j] = 1
                    break
    out = S.tocsr()
    out.data = np.ones_like(out.data)
    return out


def ic_factorization(A: sp.csr_matrix, fill_level: int = 0) -> sp.csr_matrix:
    """对对称矩阵A做IC(k)不完全Cholesky分解，得到下三角矩阵L，L*L.T ≈ A"""
    A = make_symmetric(A)
    n = A.shape[0]
    if fill_level == 0:
        pattern = sp.tril(A, format="csc")
        pattern.data = np.ones_like(pattern.data)
    else:
        pattern = _build_ic1_pattern(A).tocsc()

    A = A.tocsc()
    L = sp.lil_matrix((n, n))

    # Cholesky分解
    for j in range(n):
        acc = float(A[j, j])
        for k in range(j):
            if L[k, j] != 0:
                acc -= L[k, j] * L[k, j]
        if acc <= 0.0:
            raise RuntimeError(f"IC({fill_level}) 分解失败：第 {j} 步出现非正 pivot")
        L[j, j] = np.sqrt(acc)

        # 根据pattern填充L
        for idx in range(pattern.indptr[j], pattern.indptr[j + 1]):
            i = pattern.indices[idx]
            if i <= j:
                continue
            acc = float(A[i, j])
            for k in range(j):
                if L[i, k] != 0 and L[j, k] != 0:
                    acc -= L[i, k] * L[j, k]
            L[i, j] = acc / L[j, j]

    return sp.tril(L.tocsr(), format="csr")


def make_symmetric(A: sp.csr_matrix) -> sp.csr_matrix:
    return (0.5 * (A + A.T)).tocsr()
