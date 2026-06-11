"""提供3种Blocking策略：均匀分块、supervariable amalgamation、priority blocking。"""
# 这里实现了三种blocking策略，但是在仓库的4个矩阵里测试都没有很好的实验结果，不好下结论，所以没放到报告里去，报告中都使用的supervariable amalgamation

from __future__ import annotations

import heapq
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp


@dataclass
class BlockPartition:
    """连续行/列分块；block_sizes[i]为第i个块的行数。"""

    block_sizes: list[int]

    @property
    def num_blocks(self) -> int:
        return len(self.block_sizes)


def uniform_blocking(n: int, max_block_size: int) -> BlockPartition:
    """均匀分块：按固定最大块大小切分"""
    if max_block_size <= 0:
        raise ValueError("max_block_size 必须为正")
    sizes: list[int] = []
    remaining = n
    while remaining > 0:
        # 最后一行可能剩下不足max_block_size的行，所以取min
        bs = min(max_block_size, remaining)
        sizes.append(bs)
        remaining -= bs
    return BlockPartition(sizes)

def _column_pattern(col: sp.csc_matrix, j: int) -> tuple[int, ...]:
    """获取列j在下三角的非零元素的行索引，用来比较两列模式是否相同"""
    # 用CSC格式下的indptr和indices来获取列j的非零元素的行索引
    start, end = col.indptr[j], col.indptr[j + 1]
    rows = col.indices[start:end]
    rows = rows[rows >= j]
    return tuple(rows.tolist())


def identify_supervariables(A: sp.csr_matrix) -> list[int]:
    """给每列分配一个supervariable编号并返回，如果相邻两列的稀疏模式相同就归入同一组"""
    A = A.tocsc()
    n = A.shape[0]
    sv_id = np.zeros(n, dtype=int)
    current = 0
    sv_id[0] = 0
    prev_pattern = _column_pattern(A, 0)

    for j in range(1, n):
        pattern = _column_pattern(A, j)
        # 对每列和前一列比较
        if pattern == prev_pattern:
            sv_id[j] = current
        else:
            current += 1
            sv_id[j] = current
            prev_pattern = pattern
    return sv_id


def supervariable_amalgamation(A: sp.csr_matrix, max_block_size: int) -> BlockPartition:
    """合并相邻supervariable，直到块大小不超过max_block_size"""
    sv_id = identify_supervariables(A)
    n = len(sv_id)

    # sv_groups：编号，该编号对应的所有列索引
    sv_groups: dict[int, list[int]] = {}
    for idx, sid in enumerate(sv_id):
        sv_groups.setdefault(int(sid), []).append(idx)

    # 每个块大小
    block_sizes: list[int] = []
    # 当前块大小
    current_size = 0

    # 在不超过max_block_size的情况下，尽可能合并相邻的supervariable
    for sid in sv_groups:
        gsize = len(sv_groups[sid])
        if current_size == 0:
            current_size = gsize
        elif current_size + gsize <= max_block_size:
            current_size += gsize
        else:
            block_sizes.append(current_size)
            current_size = gsize
    # 处理最后一块
    if current_size > 0:
        block_sizes.append(current_size)

    return BlockPartition(block_sizes)

# 并查集
class _UnionFind:
    def __init__(self, n: int):
        # 初始父节点为自己，size为1
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        # 查找x的根节点 并进行路径压缩
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        # 合并a和b所在的集合
        ra, rb = self.find(a), self.find(b)
        # 如果a和b已经在同一集合，返回False
        if ra == rb:
            return False
        # 如果合并后大小超过max_block_size，返回False
        if self.size[ra] + self.size[rb] > self._max_size:
            return False
        # 确保小树挂大树
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def component_size(self, x: int) -> int:
        # 返回x所在集合的大小
        return self.size[self.find(x)]


def priority_blocking_with_perm(
    A: sp.csr_matrix, max_block_size: int, *, dynamic: bool = False
) -> tuple[BlockPartition, np.ndarray]:
    """按耦合强度贪心合并，返回分块与将同块指标变为连续的重排置换。"""
    A = A.tocsr()
    n = A.shape[0]
    uf = _UnionFind(n)
    uf._max_size = max_block_size

    heap: list[tuple[float, int, int, int]] = []
    counter = 0
    A_csc = A.tocsc()
    diag = A.diagonal()

    for j in range(n):
        start, end = A_csc.indptr[j], A_csc.indptr[j + 1]
        # 遍历列j的非零元素
        for idx in range(start, end):
            i = A_csc.indices[idx]
            # 只处理下三角
            if i < j:
                continue
            denom = np.sqrt(max(diag[i] * diag[j], 1e-30))
            weight = abs(A[i, j]) / denom
            # 权重越大，优先级越高
            heapq.heappush(heap, (-weight, counter, i, j))
            counter += 1

    # weight从大到小取出(i,j),尝试合并
    while heap:
        _, _, i, j = heapq.heappop(heap)
        uf.union(i, j)

    # 将union-find结果转为按原编号排序的连续块
    groups: dict[int, list[int]] = {}
    for idx in range(n):
        root = uf.find(idx)
        groups.setdefault(root, []).append(idx)

    ordered = sorted(groups.values(), key=lambda g: g[0])
    perm = np.concatenate(ordered).astype(int)
    return BlockPartition([len(g) for g in ordered]), perm


def priority_blocking(A: sp.csr_matrix, max_block_size: int, *, dynamic: bool = False) -> BlockPartition:
    """按非零元素耦合强度贪心合并，实现论文Algorithm1"""
    return priority_blocking_with_perm(A, max_block_size, dynamic=dynamic)[0]


def apply_blocking_permutation(A: sp.csr_matrix, partition: BlockPartition) -> tuple[sp.csr_matrix, np.ndarray]:
    """对priority blocking按块重排矩阵"""
    perm: list[int] = []
    for block_id, size in enumerate(partition.block_sizes):
        start = sum(partition.block_sizes[:block_id])
        perm.extend(range(start, start + size))
    perm_arr = np.asarray(perm, dtype=int)
    return A[perm_arr, :][:, perm_arr].tocsr(), perm_arr
