/* gemm_bench.c: athanor's bf16 matmul alone, on the shapes of Qwen3.5-0.8B's
 * matmuls (step C4). `make gemm-bench` builds build/gemm_bench;
 * tools/dev/gemm_bench_vllm.py runs the same shapes through vLLM's oneDNN
 * GEMM, so the two can be compared shape by shape.
 *
 *   build/gemm_bench [--threads n] [-n rows,...] [--cold]
 *
 * x [N, K] and w [M, K] hold pseudo-random bf16 values; w is packed once
 * (ath_matmul_pack), as ath_model_prepare packs the model's weights. Each
 * shape runs 2 times unmeasured, then as many times as fit in about 0.3 s;
 * the line gives the median time and its rate, 2·N·M·K flop per call.
 * --cold rotates every call through copies of w that add up to 256 MB,
 * more than the L3 holds, so each call reads its weights from memory, as
 * the model's matmuls do.
 */
#include "core/arena.h"
#include "core/threads.h"
#include "ops/ops.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const struct {
    const char *name;
    int64_t     M, K;
} shapes[] = {
    {"q/k/v of Gated DeltaNet, z", 2048, 1024},
    {"gate, up", 3584, 1024},
    {"down", 1024, 3584},
    {"out_proj, o_proj", 1024, 2048},
    {"q_proj (query and gate)", 4096, 1024},
    {"k_proj, v_proj", 512, 1024},
};

static int cmp(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static uint16_t *random_bf16(ath_arena *a, int64_t n, uint32_t *st)
{
    uint16_t *p = ath_arena_alloc(a, (size_t)n * 2, 64);
    for (int64_t i = 0; p && i < n; i++) {
        *st = *st * 1664525u + 1013904223u;
        p[i] = (uint16_t)(0x3c00u | ((*st >> 16) & 0x80ffu));   /* about ±(2^-7 .. 2^-6) */
    }
    return p;
}

int main(int argc, char **argv)
{
    int32_t threads = ath_pool_default_threads();
    int64_t rows[8] = {512, 4096};
    int nrows = 2;
    bool cold = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            nrows = 0;
            for (char *s = argv[++i], *t; nrows < 8 && (t = strtok(s, ",")); s = NULL)
                rows[nrows++] = atoll(t);
        } else if (!strcmp(argv[i], "--cold")) {
            cold = true;
        } else {
            fprintf(stderr, "usage: gemm_bench [--threads n] [-n rows,...] [--cold]\n");
            return 2;
        }
    }
    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    ath_pool pool;
    if (ath_pool_init(&pool, threads, &a) != ATH_OK)
        return 1;
    printf("gemm_bench: athanor ath_matmul_fast_w, bf16, packed weights, %d threads%s\n", threads,
           cold ? ", weights cold (256 MB of copies)" : "");
    uint32_t st = 1;
    for (int r = 0; r < nrows; r++)
        for (size_t s = 0; s < sizeof shapes / sizeof *shapes; s++) {
            const int64_t N = rows[r], M = shapes[s].M, K = shapes[s].K;
            const ath_arena_pos mark = ath_arena_mark(&a);
            uint16_t *x = random_bf16(&a, N * K, &st), *w = random_bf16(&a, M * K, &st);
            uint16_t *o = ath_arena_alloc(&a, (size_t)(N * M) * 2, 64);
            ath_tensor xt, wt, ot;
            ath_tensor_init(&xt, ATH_DTYPE_BF16, 2, (int64_t[]){N, K}, x, ATH_TIER_RAM);
            ath_tensor_init(&wt, ATH_DTYPE_BF16, 2, (int64_t[]){M, K}, w, ATH_TIER_RAM);
            ath_tensor_init(&ot, ATH_DTYPE_BF16, 2, (int64_t[]){N, M}, o, ATH_TIER_RAM);
            const size_t pb = ath_matmul_pack_bytes(&wt);
            enum { MAX_COPIES = 512 };
            const int copies = cold && pb ? (int)(((size_t)256 << 20) / pb + 1) : 1;
            if (copies > MAX_COPIES)
                return 1;
            ath_mm_weight mws[MAX_COPIES];
            for (int c = 0; c < copies; c++) {
                void *pk = pb ? ath_arena_alloc(&a, pb, 64) : NULL;
                if (!x || !w || !o || (pb && !pk))
                    return 1;
                if (pk)
                    ath_matmul_pack(&wt, pk, &pool);
                mws[c] = (ath_mm_weight){.w = &wt, .pairs = pk};
            }
            double t[200];
            int n = 0;
            double total = 0;
            for (int i = 0; i < 2 + 200 && (i < 2 + 5 || total < 0.3); i++) {
                const double t0 = ath_clock_s();
                ath_matmul_fast_w(&xt, &mws[i % copies], &ot, &pool, &scratch);
                const double dt = ath_clock_s() - t0;
                if (i >= 2) {
                    t[n++] = dt;
                    total += dt;
                }
            }
            qsort(t, (size_t)n, sizeof *t, cmp);
            const double med = t[n / 2];
            printf("N %5lld  M %5lld  K %5lld  %-28s %8.3f ms  %5.2f TFLOP/s\n", (long long)N, (long long)M,
                   (long long)K, shapes[s].name, 1e3 * med, 2.0 * (double)N * (double)M * (double)K / med / 1e12);
            ath_arena_reset(&a, mark);
        }
    ath_pool_free(&pool);
    ath_arena_free(&scratch);
    ath_arena_free(&a);
    return 0;
}
