import triton
import triton.language as tl

@triton.jit
def qk_kernel(Q, K, S, B, H, N_CTX, D_HEAD, stride_qb, stride_qh, stride_qn, stride_qd,
              stride_kb, stride_kh, stride_kn, stride_kd, stride_sb, stride_sh, stride_sm,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    bh = tl.program_id(0)
    m_block = tl.program_id(1)
    n_block = tl.program_id(2)
    b = bh // H
    h = bh % H
    offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_HEAD)

    q_ptrs = Q + b*stride_qb + h*stride_qh + offs_m[:, None]*stride_qn + offs_d[None, :]*stride_qd
    k_ptrs = K + b*stride_kb + h*stride_kh + offs_n[None, :]*stride_kn + offs_d[:, None]*stride_kd

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < D_HEAD), other=0.)
    k = tl.load(k_ptrs, mask=(offs_n[None, :] < N_CTX) & (offs_d[:, None] < D_HEAD), other=0.)
    acc += tl.dot(q, tl.trans(k))
    s_ptrs = S + b*stride_sb + h*stride_sh + offs_m[:, None]*stride_sm + offs_n[None, :]
    tl.store(s_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX))

