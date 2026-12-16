# Proposal: the optimization phase, where to start

Status: **notes to resume from, written 2026-11-28; not scheduled.** The phase itself is decided (`docs/PLAN.md`, Order after phase 1: analyse and optimize everything built until athanor is as fast as the other engines on this machine, before larger models and phase 2). This file collects what the measurements say about where the time goes, the options for each item, and the decisions they need from the maintainer. The numbers come from the reports under `docs/results/` and from "Possible later work" in `docs/STATUS.md`, except the instruction throughputs of section 3, measured on 2026-11-28 with a throwaway harness (no claim, `docs/BENCHMARKS.md`; its source is in the appendix).

## 1. Where athanor stands

RTX 5080, one request at a time.

| Model | Measure | athanor | Reference | Ratio | Source |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B bf16 | decode, depth 0 | 446 tok/s | llama.cpp 438 | 1.02 | step 10 report |
| Qwen3.5-0.8B | decode, depth 4096 | 390 | llama.cpp 427 | 0.92 | step 10 report |
| Qwen3.5-0.8B | decode, depth 32,768 | 268 | llama.cpp 360 | **0.74** | step 10 report |
| Qwen3.5-0.8B | prefill, 4096 tokens | 58.2k | vLLM 67.7k (its forward pass alone 72.3k) | 0.86 (0.81) | step 10 report |
| Qwen3.5-0.8B | prefill, 512 tokens | 49.7k | vLLM 49.6k (forward pass alone 69.7k) | 1.00 (0.71) | step 10 report |
| Qwen3.6-35B-A3B Q8_0 | decode after 33 tokens | 94.1 | Strata 30.1 (MTP off), llama.cpp 59.5 (depth 0) | 3.1 and 1.7 | step 12 report |
| Qwen3.6-35B-A3B | prefill, 4096 tokens | 209 | Strata 3,140 to 3,198 | **0.07** | step 12 report |
| Qwen3.6-35B-A3B | prefill, pp512 | 158 | llama.cpp 650 | **0.24** | step 12 report |
| Qwen3.5-9B Q8_0 | prefill, any length | ~700 (pp4096 734) | not measured against another engine | — | step 14 report |
| Qwen3.5-9B | decode at 130,000, int8 KV against bf16 KV | 32.6 against 37.1 | — | int8 slower | step 14 report |

Decode is at parity or ahead. The distance is in prompts with Q8_0 weights (both Q8_0 models) and in decode over a long cache.

## 2. The backlog, by priority

### 2.1 Prompts with Q8_0 weights on the tensor cores, then the MoE prompt on the GPU

The largest gap, and the one users feel most: the first request of a Claude Code session on the 35B (13k tokens of system prompt and tools) takes 30 to 73 s (step 13 report).

- **Q8_0 GEMM on the tensor cores.** `q8_tile` (`src/ops/cuda/matmul_q8_0.cu`) runs the canonical order on the CUDA cores at about 9 TFLOPS; cuBLASLt's bf16 products run at 110 to 113. It is the whole prefill of the 9B (section 3) and the non-expert products of the 35B's prompts. Three options, section 3.4.
- **The MoE prompt on the GPU.** Today a prompt's experts that are not in VRAM run on the CPU, as in decode. For a chunk of hundreds of tokens nearly every expert is used, so copying a layer's missing experts over the bus (about 0.6 GB per layer) and running all of them on the GPU as a grouped GEMM (tokens gathered per expert) beats reading them on the CPU once per chunk. Strata does this and reaches about 3,170 tokens/s at 4096. It needs the Q8_0 tensor-core kernel above.
- **Invariant 7** still holds if a prompt always computes every expert on the GPU, whatever the cache holds (STATUS, Possible later work, step 12). The non-expert weights never run on the CPU, so their bits need not match the CPU's.

### 2.2 Decode over a long cache

- **Qwen3.5-0.8B at depth 32k:** attention over the cache adds 1.5 ms per token against llama.cpp's 0.5 (step 9 report, Notes). The cause inside the split-K kernel is not documented yet: profile it first.
- **Qwen3.5-9B, int8 KV slower than bf16** (32.6 against 37.1 tokens/s at 130,000) although it reads half the bytes: `kv_ld8` converts each value as it reads it. Convert 8 or 16 values with packed instructions, and apply the scale once per group of 32 to the scores and to the weighted sum instead of to every value. Goal: int8 faster than bf16 at depth.
- **The tensor-core prompt kernel over an int8 cache** copies the rows back into scratch first (512 MiB at 128k on the 9B, and the reason int8 at 128k needs more scratch than bf16). Reading int8 tiles inside the kernel removes both.

### 2.3 Dense prefill up to vLLM's forward pass

At 4096 tokens on the 0.8B: 72 ms of kernels against vLLM's 57.3 (step 10 report, Notes; STATUS log 2026-11-25).

| Item | athanor | vLLM | Expected | Numerics |
| --- | --- | --- | --- | --- |
| Vectorized norms, RoPE, SwiGLU, attention gate (16-byte loads and stores) | 4.3 + 2.9 ms | 1.4 + 1.4 ms | about 4 ms less | same bits |
| Gated DeltaNet on the tensor cores | 16.9 ms (fp32, CUDA cores) | 5.6 ms (FlashInfer, bf16 operands) | (a) bf16 operands: about 10 ms less; (b) each fp32 operand split into two bf16 (hi + lo, three `mma` per product, ~16 bits of mantissa): 5 to 7 ms less | (a) changes numerics; (b) close to fp32. Left as is on 2026-11-25 at the maintainer's request |
| Attention at FlashAttention-2's speed | 6.2 ms (81 TFLOPS at 32k) | 5.0 ms | 1.2 ms at 4k; the largest item at 32k (about 320 of 784 ms) | same |
| Merged projections (qkv with z, gate with up) | products already at parity (38.5 against 39.0 ms) | — | small | needs strided views in SwiGLU |

The first two together would bring a 4096-token prompt from 72 to about 57 to 58 ms, vLLM's forward pass alone. At 512 tokens athanor is at 0.71 of vLLM's forward pass: vLLM captures its pass as a CUDA graph, so launch overhead on short prompts is a candidate (a hypothesis, to profile).

### 2.4 Speculative decoding recorded in graphs

Speculative passes are forward calls from the host: 1.04 to 1.25 times plain decoding driven the same way, but slower than the recorded decoder (0.8B 430 against 441 tokens/s; 35B 55.5 against 86.8). Recording the verifying pass (2 or 3 tokens, the choice on the device) and the head's pass, with the state copies on the device, would add the guesses' gain to the decoder's: about 1.8 tokens per pass on the 0.8B with 86% of guesses kept. On the 35B a two-token pass reads up to twice the routed experts on the CPU, so the gain there depends on the expert placement (step 13 report).

### 2.5 MoE decode

The CPU reads its experts at about 43 GB/s and the GPU waits for it in every layer (two pool runs, the copies to pinned memory, the merge). To measure: the expert cache's policy and hit rate; the 2 GiB reserve that bounds the slots; fewer pool wake-ups; the next layer's experts guessed from the router ahead and fetched early.

### 2.6 Dense decode at depth 0

The 0.8B takes 2.27 ms per token where reading its 1.5 GB of weights takes 1.57 ms (69% of the bandwidth), with some 300 kernels per step (step 9 report, Notes). Room: fewer, fused kernels, GEMV closer to the bandwidth. The 9B already reads at 807 GB/s (84%): little room there.

### 2.7 Server and infrastructure

- Snapshot copies through pinned buffers, asynchronous on the copy stream (today pageable, synchronous, 8.6 GB/s); snapshots of one conversation sharing their first rows (a radix tree of prefixes, as SGLang does).
- Prompt pieces sized from the free device memory instead of `--chunk`.
- Thinking off for side requests (OpenCode's title request: 25 s on the 35B).
- Outside the current scope, not optimizations: several sequences at once (batching, where vLLM's throughput comes from), forced `tool_choice` (constrained decoding).

## 3. Why the Q8_0 prompt kernel runs at 9 TFLOPS

Measured in step 12: a 4096 × 2048 × 8192 product in 14.7 ms, about 9 TFLOPS (`docs/status_extended.md`, task 12.3). It is consistent with the 9B's prefill: about 6.9 billion parameters in its per-token products (8.95 billion minus the untied embedding and output head, 1.02 billion each), 13.8 GFLOP per token, at 700 tokens/s about 9.7 TFLOPS. The 9B's prefill is almost entirely this kernel.

### 3.1 Instruction throughput of the RTX 5080

One block of 1024 threads per SM, 8 independent chains per thread (4 for `mma`), about 2.85 GHz under load, CUDA 13.5. Two runs, which agree.

| Instruction | Multiply-adds per clock per SM | Measured peak |
| --- | --- | --- |
| FFMA fp32 (CUDA cores) | 128 | ~60 TFLOPS |
| HFMA2 bf16x2 (CUDA cores) | 128 (64 instructions × 2) | ~60 TFLOPS: no gain over fp32 |
| IMAD int32 (CUDA cores) | 64 | ~31 TOPS: **half of fp32** |
| IDP4A, four int8 products (CUDA cores) | 256 (64 instructions × 4) | ~124 TOPS |
| I2F.S8, int8 to fp32 (CUDA cores) | 16 conversions | **an eighth of FFMA** |
| `mma.sync` m16n8k16 bf16, fp32 accumulation (tensor cores) | 256 | ~124 TFLOPS |
| `mma.sync` m16n8k32 int8, int32 accumulation (tensor cores) | 1024 | ~470 to 495 TOPS: **4 times bf16** |

The FFMA kernel's `clock64` count is not reliable (the compiler moves arithmetic across the clock reads); its peak comes from the elapsed time, which gives 128 per clock per SM at 2.85 GHz.

### 3.2 What `q8_tile` executes

From `cuobjdump -sass` of `build/cuda/obj/src/ops/cuda/matmul_q8_0.o`, per thread and per group of 16 blocks (512 elements of K): **512 FFMA, 128 I2F.S8, 168 LDS**. Each weight value is converted once and used for 4 rows of activations (the 4 × 4 register tile).

1. **The conversion is the bottleneck.** Per warp the FFMAs need 512 cycles of their pipe, the conversions 1024 of theirs (one per 4 FFMAs, at an eighth of the rate). Even with perfect overlap the kernel cannot pass half of the FFMA peak, about 30 TFLOPS.
2. **One block per SM.** 128 registers × 512 threads fill the register file: 16 warps per SM.
3. **No prefetch.** Per group the kernel loads, synchronizes, computes, synchronizes: while the group's weights and activations arrive, the SM computes nothing. `q8_gemv` already loads the next group while it computes; `q8_tile` does not.
4. **The rest is not attributed.** Points 1 to 3 explain a bound around 20 TFLOPS; the step from there to 9 needs Nsight Compute, whose counters need root (STATUS, Open questions, CUDA toolkit entry).

### 3.3 Why integer arithmetic is not faster on the CUDA cores

The intuition that integer operations need fewer steps is right about the circuits, but it does not set a GPU's speed.

- **Throughput, not latency.** Every unit is a pipeline: it accepts one instruction per lane per clock whatever its number of stages. The rate is set by how many units of each kind an SM has.
- **Blackwell's CUDA cores are built for fp32.** There are 128 FMA lanes per SM; a 32-bit integer multiply-add runs at half that. An 8 × 8 multiplier is much smaller than an fp32 one, but a scalar 32-bit instruction does not turn that into speed.
- **The saving becomes speed where the hardware packs many small multipliers:** IDP4A (four int8 products per instruction, twice FFMA) and above all the tensor cores (int8 at 4 times bf16).
- **`q8_tile` does not compute in integers at all.** The canonical order of step 12 (`src/ops/q8_0.h`) is an fp32 chain of fused multiply-adds, so every int8 value is converted to fp32 first: the int8 format costs a conversion and saves nothing in arithmetic.
- **In decode int8 already wins.** Decode is bound by memory bandwidth (the Q8_0 GEMV reads at 897 GB/s): half the bytes, more tokens. A prompt of 1024 tokens per piece is bound by arithmetic, and there the unit that does it decides.

### 3.4 Options

| Option | Ceiling | Numerics |
| --- | --- | --- |
| (a) Same bits, CUDA cores: convert with the magic-number trick (the byte placed in `0x4B0000xx`, then one subtraction, exact for integers), prefetch the next group, more rows per thread to convert less per FMA | ~60 TFLOPS; realistically 2 to 3 times today's | identical, bit for bit |
| (b) Tensor cores, bf16: int8 values are exact in bf16; dequantize tiles in shared memory, accumulate a block's two `m16n8k16` in fp32 and apply its scale after | ~124 TFLOPS, 10 to 13 times today's | another summation order; quality as cuBLASLt bf16 |
| (c) Tensor cores, int8: activations quantized per block of 32 (llama.cpp's MMQ); the k = 32 of `m16n8k32` is exactly one Q8_0 block, so each `mma`'s int32 result is scaled by the two block scales and added in fp32 | ~480 TOPS | changes: KL against bf16 to measure, activation outliers |

(a) keeps the CPU's bits and could serve the routed experts if a prompt's experts ever ran on both devices; (b) and (c) are for the non-expert weights and for a MoE prompt that computes every expert on the GPU.

## 4. Decisions for the maintainer

1. Gated DeltaNet numerics: bf16 operands (a), the hi/lo split (b), or keep fp32.
2. Q8_0 on the tensor cores: bf16 (option b of 3.4) or int8 activations (option c).
3. What "Bonsai" refers to among the reference engines of the phase (`docs/PLAN.md`, Order after phase 1).
4. Merge `step14-long-context` into `main` before the phase starts.
5. Whether the microbenchmark of the appendix goes into the repository (for example `tools/dev/peak.cu`) or stays here.

## 5. Proposed order

1. A baseline session: every model against every engine, the 9B against llama.cpp (missing today) and Bonsai, with an Nsight Systems profile of each.
2. Section 2.1: the Q8_0 tensor-core kernel first, then the MoE prompt on the GPU.
3. Section 2.2: decode over a long cache.
4. The vectorized norms of 2.3 (same bits, no decision needed).
5. The rest after the numerics decisions of section 4.

## Appendix: the microbenchmark

Build and run: `nvcc -O2 -std=c++17 -gencode arch=compute_120,code=sm_120 -o peak peak.cu && ./peak` (with `~/opt/cuda-13.5/bin/nvcc`). Check with `cuobjdump -sass peak` that each kernel emits the intended instruction (FFMA, HFMA2.BF16_V2, IMAD, IDP.4A.S8.S8, I2F.S8, HMMA.16816.F32.BF16, IMMA.16832.S8.S8).

```cuda
// Microbenchmark: per-SM throughput of the instructions behind a Q8_0 matmul
// on CUDA cores and on tensor cores. One block of 1024 threads per SM,
// independent chains so that latency is hidden; rate = work / clock64 cycles.
#include <cstdio>
#include <cstdint>
#include <cuda_bf16.h>

#define ITERS 4096
#define CH 8

__device__ unsigned long long g_cyc[1024];

#define TIMED_BEGIN                                   \
    __syncthreads();                                  \
    long long t0 = clock64();
#define TIMED_END                                     \
    __syncthreads();                                  \
    long long t1 = clock64();                         \
    if (threadIdx.x == 0) g_cyc[blockIdx.x] = t1 - t0;

__global__ void k_ffma(float b, float c, float *out)
{
    float a[CH];
    for (int i = 0; i < CH; i++) a[i] = threadIdx.x + i;
    TIMED_BEGIN
    for (int it = 0; it < ITERS; it++)
#pragma unroll
        for (int i = 0; i < CH; i++) a[i] = fmaf(a[i], b, c);
    TIMED_END
    float s = 0; for (int i = 0; i < CH; i++) s += a[i];
    if (s == 1234.5f) out[0] = s;
}

__global__ void k_i2f(float *out)
{
    float a[CH];
    for (int i = 0; i < CH; i++) a[i] = threadIdx.x + i;
    TIMED_BEGIN
    for (int it = 0; it < ITERS; it++)
#pragma unroll
        for (int i = 0; i < CH; i++) a[i] = (float)(int8_t)(__float_as_uint(a[i]) >> 16);
    TIMED_END
    float s = 0; for (int i = 0; i < CH; i++) s += a[i];
    if (s == 1234.5f) out[0] = s;
}

__global__ void k_imad(int b, int c, int *out)
{
    int a[CH];
    for (int i = 0; i < CH; i++) a[i] = threadIdx.x + i;
    TIMED_BEGIN
    for (int it = 0; it < ITERS; it++)
#pragma unroll
        for (int i = 0; i < CH; i++) a[i] = a[i] * b + c;
    TIMED_END
    int s = 0; for (int i = 0; i < CH; i++) s += a[i];
    if (s == 12345) out[0] = s;
}

__global__ void k_dp4a(int b, int *out)
{
    int a[CH];
    for (int i = 0; i < CH; i++) a[i] = threadIdx.x + i;
    TIMED_BEGIN
    for (int it = 0; it < ITERS; it++)
#pragma unroll
        for (int i = 0; i < CH; i++) a[i] = __dp4a(a[i], b, a[i]);
    TIMED_END
    int s = 0; for (int i = 0; i < CH; i++) s += a[i];
    if (s == 12345) out[0] = s;
}

__global__ void k_hfma2(__nv_bfloat162 b, __nv_bfloat162 c, float *out)
{
    __nv_bfloat162 a[CH];
    for (int i = 0; i < CH; i++) a[i] = __floats2bfloat162_rn(threadIdx.x, i);
    TIMED_BEGIN
    for (int it = 0; it < ITERS; it++)
#pragma unroll
        for (int i = 0; i < CH; i++) a[i] = __hfma2(a[i], b, c);
    TIMED_END
    float s = 0; for (int i = 0; i < CH; i++) s += __low2float(a[i]);
    if (s == 1234.5f) out[0] = s;
}

#define MMA_CH 4
__global__ void k_mma_bf16(uint32_t seed, float *out)
{
    uint32_t A0 = seed ^ threadIdx.x, A1 = A0 + 1, A2 = A0 + 2, A3 = A0 + 3, B0 = seed, B1 = seed + 7;
    float d[MMA_CH][4] = {};
    TIMED_BEGIN
    for (int it = 0; it < ITERS / 4; it++)
#pragma unroll
        for (int i = 0; i < MMA_CH; i++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
                         : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1));
    TIMED_END
    float s = 0; for (int i = 0; i < MMA_CH; i++) s += d[i][0] + d[i][1] + d[i][2] + d[i][3];
    if (s == 1234.5f) out[0] = s;
}

__global__ void k_mma_s8(uint32_t seed, float *out)
{
    uint32_t A0 = seed ^ threadIdx.x, A1 = A0 + 1, A2 = A0 + 2, A3 = A0 + 3, B0 = seed, B1 = seed + 7;
    int d[MMA_CH][4] = {};
    TIMED_BEGIN
    for (int it = 0; it < ITERS / 4; it++)
#pragma unroll
        for (int i = 0; i < MMA_CH; i++)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(d[i][0]), "+r"(d[i][1]), "+r"(d[i][2]), "+r"(d[i][3])
                         : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1));
    TIMED_END
    int s = 0; for (int i = 0; i < MMA_CH; i++) s += d[i][0] + d[i][1] + d[i][2] + d[i][3];
    if (s == 12345) out[0] = (float)s;
}

static int nsm;

template <typename F>
static void run(const char *name, double per_lane_ops, double per_warp_ops, F launch, const char *unit)
{
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    launch(); cudaDeviceSynchronize();          /* warm-up, clocks up */
    for (int w = 0; w < 20; w++) launch();
    cudaEventRecord(e0);
    const int reps = 20;
    for (int r = 0; r < reps; r++) launch();
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    unsigned long long cyc[1024];
    cudaMemcpyFromSymbol(cyc, g_cyc, sizeof(unsigned long long) * nsm);
    double mc = 0; for (int i = 0; i < nsm; i++) mc += cyc[i]; mc /= nsm;
    /* ops of one block = 1024 threads (32 warps) × ITERS × CH (or per-warp mma count) */
    double instr_per_thread = (per_warp_ops > 0) ? (double)(ITERS / 4) * MMA_CH : (double)ITERS * CH;
    double ops_block = per_warp_ops > 0 ? 32.0 * instr_per_thread * per_warp_ops : 1024.0 * instr_per_thread * per_lane_ops;
    double per_clk = ops_block / mc;
    double total = ops_block * nsm * reps / (ms * 1e-3);
    double ghz = mc / (ms * 1e-3 / reps) / 1e9;
    printf("%-28s %10.0f %s/clk/SM   %8.1f T%s/s   (~%.2f GHz)\n", name, per_clk, unit, total / 1e12, unit, ghz);
}

int main()
{
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); nsm = p.multiProcessorCount;
    printf("%s, %d SMs\n", p.name, nsm);
    float *fo; int *io; cudaMalloc(&fo, 4); cudaMalloc(&io, 4);
    __nv_bfloat162 hb = __floats2bfloat162_rn(0.999f, 1.0f), hc = __floats2bfloat162_rn(0.001f, 0.f);
    run("FFMA fp32 (CUDA cores)", 2, 0, [&] { k_ffma<<<nsm, 1024>>>(0.999f, 0.001f, fo); }, "FLOP");
    run("HFMA2 bf16x2 (CUDA cores)", 4, 0, [&] { k_hfma2<<<nsm, 1024>>>(hb, hc, fo); }, "FLOP");
    run("IMAD int32 (CUDA cores)", 2, 0, [&] { k_imad<<<nsm, 1024>>>(3, 1, io); }, "OP");
    run("IDP4A 4x int8 (CUDA cores)", 8, 0, [&] { k_dp4a<<<nsm, 1024>>>(0x01020304, io); }, "OP");
    run("I2F.S8 int8->f32 (CUDA cores)", 1, 0, [&] { k_i2f<<<nsm, 1024>>>(fo); }, "cvt");
    run("mma bf16->f32 (tensor cores)", 0, 16 * 8 * 16 * 2, [&] { k_mma_bf16<<<nsm, 1024>>>(0x3f803f80u, fo); }, "FLOP");
    run("mma int8->s32 (tensor cores)", 0, 16 * 8 * 32 * 2, [&] { k_mma_s8<<<nsm, 1024>>>(0x01020304u, fo); }, "OP");
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) printf("error: %s\n", cudaGetErrorString(e));
    return 0;
}
```

Output of the second run (2026-11-28, driver 580, idle machine with a desktop session). The FLOP/clk/SM of the FFMA line is the `clock64` artefact noted in 3.1; the others agree with the elapsed time:

```
NVIDIA GeForce RTX 5080, 84 SMs
FFMA fp32 (CUDA cores)              351 FLOP/clk/SM       59.8 TFLOP/s   (~2.02 GHz)
HFMA2 bf16x2 (CUDA cores)           257 FLOP/clk/SM       59.3 TFLOP/s   (~2.74 GHz)
IMAD int32 (CUDA cores)             128 OP/clk/SM       30.9 TOP/s   (~2.88 GHz)
IDP4A 4x int8 (CUDA cores)          512 OP/clk/SM      123.8 TOP/s   (~2.88 GHz)
I2F.S8 int8->f32 (CUDA cores)         16 cvt/clk/SM        3.8 Tcvt/s   (~2.83 GHz)
mma bf16->f32 (tensor cores)        514 FLOP/clk/SM      124.3 TFLOP/s   (~2.88 GHz)
mma int8->s32 (tensor cores)       2048 OP/clk/SM      471.8 TOP/s   (~2.74 GHz)
```
