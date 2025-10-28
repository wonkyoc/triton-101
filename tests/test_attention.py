import torch, pytest
from benchmarks.bench_attention import qk_scores

@pytest.mark.parametrize('B,H,N,D', [(2,4,256,64)])
def test_qk(B,H,N,D):
    Q = torch.randn(B,H,N,D, device='cuda', dtype=torch.float16)
    K = torch.randn(B,H,N,D, device='cuda', dtype=torch.float16)
    S = qk_scores(Q,K)
    ref = torch.einsum('bhmd,bhnd->bhmn', Q.float(), K.float())
    assert torch.allclose(S, ref, rtol=1e-2, atol=1e-2)
