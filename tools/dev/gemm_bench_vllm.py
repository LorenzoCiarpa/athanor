"""The shapes of tools/dev/gemm_bench.c through vLLM's CPU GEMM (step C4).

vLLM 0.35 runs a bf16 linear layer of the CPU backend through oneDNN, with
the weight packed once in a handler (vllm/model_executor/layers/utils.py,
dispatch_cpu_unquantized_gemm: create_onednn_mm, onednn_mm); this script
calls the same two functions, and torch.nn.functional.linear beside them.
Run with the CPU venv: ~/opt/vllm-cpu-venv/bin/python tools/dev/gemm_bench_vllm.py
[threads] [rows,...]. Same timing as gemm_bench.c: 2 unmeasured calls, then
calls for about 0.3 s, the median.
"""
import statistics
import sys
import time

import torch

from vllm import _cpu_ops as cpu_ops

SHAPES = [
    ("q/k/v of Gated DeltaNet, z", 2048, 1024),
    ("gate, up", 3584, 1024),
    ("down", 1024, 3584),
    ("out_proj, o_proj", 1024, 2048),
    ("q_proj (query and gate)", 4096, 1024),
    ("k_proj, v_proj", 512, 1024),
]


def timed(fn):
    for _ in range(2):
        fn()
    ts, total = [], 0.0
    while len(ts) < 5 or (total < 0.3 and len(ts) < 200):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        ts.append(dt)
        total += dt
    return statistics.median(ts)


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rows = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [512, 4096]
    torch.set_num_threads(threads)
    print(f"gemm_bench_vllm: vLLM onednn_mm and torch linear, bf16, {threads} threads, "
          f"torch {torch.__version__}, oneDNN available: {cpu_ops._supports_onednn}")
    g = torch.Generator().manual_seed(1)
    for n in rows:
        for name, m, k in SHAPES:
            x = (torch.rand(n, k, generator=g) * 0.02 - 0.01).to(torch.bfloat16)
            w = (torch.rand(m, k, generator=g) * 0.02 - 0.01).to(torch.bfloat16)
            handler = cpu_ops.create_onednn_mm(w.t(), 32)
            t_dnnl = timed(lambda: cpu_ops.onednn_mm(handler, x, None))
            t_lin = timed(lambda: torch.nn.functional.linear(x, w))
            f = 2.0 * n * m * k
            print(f"N {n:5d}  M {m:5d}  K {k:5d}  {name:<28s} onednn_mm {1e3 * t_dnnl:8.3f} ms "
                  f"{f / t_dnnl / 1e12:5.2f} TFLOP/s   torch linear {1e3 * t_lin:8.3f} ms "
                  f"{f / t_lin / 1e12:5.2f} TFLOP/s", flush=True)


if __name__ == "__main__":
    main()
