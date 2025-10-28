import triton
import triton.language as tl

# x @ W1 -> relu^2 -> @ W2  (simple, no bias for clarity)

@triton.jit
def fused_linear_relu2_linear(
    X_ptr, W1_ptr, W2_ptr, Y_ptr,
    B, D_IN, D_MID, D_OUT,
    stride_xb, stride_xd,
    stride_w1m, stride_w1k,
    stride_w2k, stride_w2n,
    stride_yb, stride_yn,
    BLOCK_B: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K1: tl.constexpr, BLOCK_K2: tl.constexpr
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k1 = tl.arange(0, BLOCK_K1)
    offs_k2 = tl.arange(0, BLOCK_K2)

    x_ptrs = X_ptr + offs_b[:, None]*stride_xb + offs_k1[None, :]*stride_xd
    w1_ptrs = W1_ptr + offs_k1[:, None]*stride_w1m + tl.arange(0, D_MID)[None, :]*stride_w1k
    # first GEMM accumulate in fp32
    acc1 = tl.zeros((BLOCK_B, D_MID), dtype=tl.float32)
    for k in range(0, D_IN, BLOCK_K1):
        x = tl.load(x_ptrs, mask=(offs_b[:, None] < B) & (k + offs_k1[None, :] < D_IN), other=0.)
        w1 = tl.load(w1_ptrs, mask=(k + offs_k1[:, None] < D_IN) & (tl.arange(0, D_MID)[None, :] < D_MID), other=0.)
        acc1 += tl.dot(x, w1)
        x_ptrs += BLOCK_K1 * stride_xd
        w1_ptrs += BLOCK_K1 * stride_w1m

    # ReLU^2
    acc1 = tl.maximum(acc1, 0.0)
    acc1 = acc1 * acc1

    # second GEMM (acc1 @ W2)
    w2_ptrs = W2_ptr + tl.arange(0, D_MID)[:, None]*stride_w2k + offs_n[None, :]*stride_w2n
    acc2 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    for k in range(0, D_MID, BLOCK_K2):
        a = acc1[:, k:k+BLOCK_K2]
        w2 = tl.load(w2_ptrs, mask=(k + tl.arange(0, BLOCK_K2)[:, None] < D_MID) & (offs_n[None, :] < D_OUT), other=0.)
        acc2 += tl.dot(a, w2)
        w2_ptrs += BLOCK_K2 * stride_w2k

    y_ptrs = Y_ptr + offs_b[:, None]*stride_yb + offs_n[None, :]*stride_yn
    tl.store(y_ptrs, acc2, mask=(offs_b[:, None] < B) & (offs_n[None, :] < D_OUT))
