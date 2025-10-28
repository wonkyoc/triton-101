import torch, pytest
from benchmarks.bench_fused_mlp import fused_mlp

@pytest.mark.parametrize('B,DI,DM,DO', [(16,1024,64,4096)])
def test_fused_mlp(B,DI,DM,DO):
    X = torch.randn(B,DI, device='cuda', dtype=torch.float16)
    W1 = torch.randn(DI,DM, device='cuda', dtype=torch.float16)
    W2 = torch.randn(DM,DO, device='cuda', dtype=torch.float16)
    Y = fused_mlp(X,W1,W2)
    ref = torch.relu(X.float() @ W1.float()).pow(2) @ W2.float()
    assert torch.allclose(Y, ref, rtol=1e-2, atol=1e-2)
