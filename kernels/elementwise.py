import triton
import triton.language as tl

@triton.jit
def relu_sq_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.)
    x = tl.maximum(x, 0.)
    x = x * x
    tl.store(y_ptr + offs, x, mask=mask)
