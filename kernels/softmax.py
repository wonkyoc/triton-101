import triton
import triton.language as tl

@triton.jit
def row_softmax_kernel(X_ptr, Y_ptr, M, N, stride_xm, stride_xn, stride_ym, stride_yn, BLOCK_N: tl.constexpr):
    m = tl.program_id(axis=0)
    offs = tl.arange(0, BLOCK_N)
    row_ptr = X_ptr + m * stride_xm
    y_ptr = Y_ptr + m * stride_ym
    # compute max
    x = tl.load(row_ptr + offs * stride_xn, mask=offs < N, other=-float('inf'))
    x_max = tl.max(x, axis=0)
    x = x - x_max
    # exp and sum
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    out = num / den
    tl.store(y_ptr + offs * stride_yn, out, mask=offs < N)
