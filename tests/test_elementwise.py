import torch
from utils.checks import make_tensor, allclose
from benchmarks.bench_elementwise import relu_sq

def test_relu_sq():
    x = make_tensor((1<<20,))
    y = relu_sq(x)
    ref = torch.relu(x).pow(2)
    assert allclose(y, ref, rtol=1e-3, atol=1e-3)
