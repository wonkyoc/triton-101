import torch, argparse
from utils.profile import cuda_timer
from utils.checks import make_tensor
from kernels.elementwise import relu_sq_kernel
import triton, triton.language as tl

def relu_sq(x, BLOCK=1024):
    y = torch.empty_like(x)
    grid = lambda META: (triton.cdiv(x.numel(), META['BLOCK']),)
    relu_sq_kernel[grid](x, y, x.numel(), BLOCK=BLOCK)
    return y

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--numel', type=int, default=1<<24)
    p.add_argument('--dtype', choices=['fp16','bf16','fp32'], default='fp16')
    args = p.parse_args()
    x = make_tensor((args.numel,), dtype=args.dtype)
    with cuda_timer() as t:
        y = relu_sq(x)
    print(f"relu^2: {t()*1000:.2f} ms")
    # correctness
    ref = torch.relu(x).pow(2)
    print("max abs err:", (y - ref).abs().max().item())

if __name__ == "__main__":
    main()
