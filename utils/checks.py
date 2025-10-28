import torch

def allclose(a: torch.Tensor, b: torch.Tensor, rtol=1e-2, atol=1e-2):
    if a.dtype != b.dtype:
        b = b.to(a.dtype)
    return torch.allclose(a, b, rtol=rtol, atol=atol)

def make_tensor(shape, dtype="fp16", device="cuda", seed=0):
    torch.manual_seed(seed)
    if dtype == "fp16":
        dt = torch.float16
    elif dtype == "bf16":
        dt = torch.bfloat16
    else:
        dt = torch.float32
    return torch.randn(*shape, dtype=dt, device=device)
