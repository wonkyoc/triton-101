import contextlib, time

@contextlib.contextmanager
def cuda_timer():
    import torch
    torch.cuda.synchronize()
    t0 = time.time()
    yield lambda: time.time() - t0
    torch.cuda.synchronize()
