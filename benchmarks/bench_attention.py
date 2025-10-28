import torch, argparse, triton
from kernels.attention import qk_kernel
from utils.profile import cuda_timer

def qk_scores(Q, K):
    B,H,N,D = Q.shape
    S = torch.empty((B,H,N,N), device=Q.device, dtype=torch.float32)
    grid = (B*H, triton.cdiv(N, 64), triton.cdiv(N, 64))
    qk_kernel[grid](
        Q, K, S, B, H, N, D,
        Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
        K.stride(0), K.stride(1), K.stride(2), K.stride(3),
        S.stride(0), S.stride(1), S.stride(2),
        BLOCK_M=64, BLOCK_N=64
    )
    return S

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--b', type=int, default=2)
    p.add_argument('--h', type=int, default=8)
    p.add_argument('--d', type=int, default=64)
    p.add_argument('--seqlen', type=int, default=512)
    p.add_argument('--dtype', choices=['fp16','bf16','fp32'], default='fp16')
    args = p.parse_args()

    dt = dict(fp16=torch.float16, bf16=torch.bfloat16, fp32=torch.float32)[args.dtype]
    Q = torch.randn(args.b, args.h, args.seqlen, args.d, device='cuda', dtype=dt)
    K = torch.randn(args.b, args.h, args.seqlen, args.d, device='cuda', dtype=dt)
    with cuda_timer() as t:
        S = qk_scores(Q, K)
    print(f"QK^T: {t()*1000:.2f} ms")
    ref = torch.einsum('bhmd,bhnd->bhmn', Q.float(), K.float())
    print("max abs err:", (S - ref).abs().max().item())

if __name__ == "__main__":
    main()
