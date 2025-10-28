import torch, argparse, triton
from kernels.softmax import row_softmax_kernel
from utils.profile import cuda_timer
from utils.checks import make_tensor

def softmax_triton(X):
    M, N = X.shape
    Y = torch.empty_like(X)
    BLOCK_N = triton.next_power_of_2(N)
    grid = (M,)
    row_softmax_kernel[grid](
        X, Y, M, N, X.stride(0), X.stride(1), Y.stride(0), Y.stride(1),
        BLOCK_N=BLOCK_N
    )
    return Y

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=int, default=8192)
    p.add_argument('--cols', type=int, default=4096)
    p.add_argument('--dtype', choices=['fp16','bf16','fp32'], default='fp16')
    args = p.parse_args()
    X = make_tensor((args.rows, args.cols), dtype=args.dtype)
    with cuda_timer() as t:
        Y = softmax_triton(X)
    print(f"softmax: {t()*1000:.2f} ms")
    ref = torch.nn.functional.softmax(X.float(), dim=-1)
    print("max abs err:", (Y.float() - ref).abs().max().item())

if __name__ == "__main__":
    main()
