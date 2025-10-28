# Triton Bootcamp (2 Weeks)

This repo matches the 2-week plan we outlined. Each kernel has:
- a **Triton implementation** in `kernels/`
- a **runner/benchmark** in `benchmarks/`
- **tests** comparing against PyTorch
- **profiling helpers** in `utils/`

## Quickstart
```bash
# 1) (optional) create venv
python -m venv .venv && source .venv/bin/activate

# 2) install requirements
pip install -r requirements.txt

# 3) run a quick smoke test
pytest -q

# 4) run a benchmark (examples)
python benchmarks/bench_matmul.py --M 2048 --N 2048 --K 2048 --dtype bf16
python benchmarks/bench_elementwise.py --numel 33554432 --dtype fp16
python benchmarks/bench_softmax.py --rows 8192 --cols 4096 --dtype fp16
python benchmarks/bench_attention.py --b 4 --h 8 --d 64 --seqlen 1024 --dtype fp16
python benchmarks/bench_fused_mlp.py --bs 32 --d_in 1024 --d_mid 64 --d_out 4096 --dtype fp16
```

> **Tip:** Set `TRITON_DEBUG=1` to dump PTX and Kernel IR for learning.

## Nsight profiling (optional)
Use Nsight Compute for a specific benchmark:
```bash
nv-nsight-cu-cli --section ".*" python benchmarks/bench_matmul.py --M 4096 --N 4096 --K 4096
```
Focus on: achieved occupancy, SM throughput, DRAM BW, tensor-core utilization, warp stall reasons.

## Structure
```
triton-bootcamp/
  benchmarks/
    bench_matmul.py
    bench_elementwise.py
    bench_softmax.py
    bench_attention.py
    bench_fused_mlp.py
  kernels/
    matmul.py
    elementwise.py
    softmax.py
    attention.py
    fused_mlp.py
  tests/
    test_matmul.py
    test_elementwise.py
    test_softmax.py
    test_attention.py
    test_fused_mlp.py
  utils/
    profile.py
    checks.py
  requirements.txt
  README.md
```
