import torch, pytest
from utils.checks import make_tensor, allclose
from benchmarks.bench_matmul import matmul_triton

@pytest.mark.parametrize('M,N,K', [(512,512,512),(1024,1024,1024)])
def test_matmul(M,N,K):
    A = make_tensor((M,K))
    B = make_tensor((K,N))
    C = matmul_triton(A,B)
    ref = (A.float() @ B.float())
    assert allclose(C, ref, rtol=1e-2, atol=1e-2)
