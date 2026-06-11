"""计算odd"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .blocking import BlockPartition


def off_diagonal_dominance(R: sp.csr_matrix) -> float:
    """odd(R) = 1/n * sum_{i=1}^n sum_{j!=i} |R_ij| / |R_ii|"""
    n = R.shape[0]
    diag = np.abs(R.diagonal())
    diag[diag == 0.0] = np.finfo(float).eps
    total = 0.0
    R = R.tocsr()
    for i in range(n):
        start, end = R.indptr[i], R.indptr[i + 1]
        for idx in range(start, end):
            j = R.indices[idx]
            if j != i:
                total += abs(R.data[idx]) / diag[i]
    return total / n


def block_off_diagonal_dominance(R: sp.csr_matrix, partition: BlockPartition) -> float:
    """block_odd(R) = 1/k * sum_{i=1}^k sum_{j!=i} ||E_ij||_F / ||D_i^-1||_F"""
    k = partition.num_blocks
    if k == 0:
        return 0.0

    total = 0.0
    offset = 0
    inv_norms: list[float] = []

    # 先按partition分块
    for bs in partition.block_sizes:
        block = R[offset : offset + bs, offset : offset + bs].toarray()
        # 对角块求逆范数
        inv_norm = np.linalg.norm(np.linalg.inv(block))
        inv_norms.append(max(inv_norm, np.finfo(float).eps))
        offset += bs

    offset_i = 0
    for bi, bs_i in enumerate(partition.block_sizes):
        offset_j = 0
        for bj, bs_j in enumerate(partition.block_sizes):
            if bi != bj:
                block = R[offset_i : offset_i + bs_i, offset_j : offset_j + bs_j].toarray()
                total += np.linalg.norm(block) / inv_norms[bi]
            offset_j += bs_j
        offset_i += bs_i

    return total / k
