import torch, argparse, triton
from kernels.fused_mlp import fused_linear_relu2_linear
from utils.profile import cuda_timer

def fused_mlp(X, W1, W2):
    B, D_IN = X.shape
    D_MID = W1.shape[1]
    D_OUT = W2.shape[1]
    Y = torch.empty((B, D_OUT), device=X.device, dtype=torch.float32)
    grid = (triton.cdiv(B, 64), triton.cdiv(D_OUT, 128))
    fused_linear_relu2_linear[grid](
        X, W1, W2, Y,
        B, D_IN, D_MID, D_OUT,
        X.stride(0), X.stride(1),
        W1.stride(0), W1.stride(1),
        W2.stride(0), W2.stride(1),
        Y.stride(0), Y.stride(1),
        BLOCK_B=64, BLOCK_N=128, BLOCK_K1=64, BLOCK_K2=64
    )
    return Y

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bs', type=int, default=32)
    p.add_argument('--d_in', type=int, default=1024)
    p.add_argument('--d_mid', type=int, default=64)
    p.add_argument('--d_out', type=int, default=4096)
    p.add_argument('--dtype', choices=['fp16','bf16','fp32'], default='fp16')
    args = p.parse_args()

    dt = dict(fp16=torch.float16, bf16=torch.bfloat16, fp32=torch.float32)[args.dtype]
    X = torch.randn(args.bs, args.d_in, device='cuda', dtype=dt)
    W1 = torch.randn(args.d_in, args.d_mid, device='cuda', dtype=dt)
    W2 = torch.randn(args.d_mid, args.d_out, device='cuda', dtype=dt)
    with cuda_timer() as t:
        Y = fused_mlp(X, W1, W2)
    print(f"Fused MLP: {t()*1000:.2f} ms")
    ref = torch.relu(X.float() @ W1.float()).pow(2) @ W2.float()
    print("max abs err:", (Y - ref).abs().max().item())

if __name__ == "__main__":
    main()
