import torch, pytest
from utils.checks import make_tensor
from benchmarks.bench_softmax import softmax_triton

@pytest.mark.parametrize('M,N', [(128,1024),(1024,4096)])
def test_softmax(M,N):
    X = make_tensor((M,N))
    Y = softmax_triton(X)
    ref = torch.nn.functional.softmax(X.float(), dim=-1)
    assert torch.allclose(Y.float(), ref, rtol=1e-2, atol=1e-2)
