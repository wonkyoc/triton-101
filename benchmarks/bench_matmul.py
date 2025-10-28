import torch, triton, triton.language as tl
from utils.profile import cuda_timer
from kernels.matmul import matmul_kernel
from utils.checks import make_tensor

import argparse

def matmul_triton(A, B, BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP_M=8):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    C = torch.empty((M, N), device=A.device, dtype=torch.float32)
    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']),)
    matmul_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=GROUP_M
    )
    return C

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--M', type=int, default=2048)
    p.add_argument('--N', type=int, default=2048)
    p.add_argument('--K', type=int, default=2048)
    p.add_argument('--dtype', choices=['fp16','bf16','fp32'], default='fp16')
    args = p.parse_args()

    A = make_tensor((args.M, args.K), dtype=args.dtype)
    B = make_tensor((args.K, args.N), dtype=args.dtype)
    with cuda_timer() as t:
        C = matmul_triton(A, B)
    ms = t()*1000
    # reference
    ref = (A.float() @ B.float())
    err = (C - ref).abs().max().item()
    print(f"Triton matmul: {ms:.2f} ms | max abs err vs FP32: {err:.3e}")
    # cuBLAS
    torch.cuda.synchronize()
    tt = torch.cuda.Event(enable_timing=True); te = torch.cuda.Event(enable_timing=True)
    tt.record(); ref2 = A @ B; te.record(); torch.cuda.synchronize()
    print(f"cuBLAS matmul: {tt.elapsed_time(te):.2f} ms")

if __name__ == '__main__':
    main()
