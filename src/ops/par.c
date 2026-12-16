/* par.c: an op's rows on the threads of a pool. See par.h. */
#include "ops/par.h"

/* Work below which waking the pool costs more than it saves (the threshold
 * of ath_matmul_fast). */
#define MIN_WORK_PER_RUN 262144.0

/* Tasks per thread, as in ath_matmul_fast: a core slowed by other work runs
 * fewer of them. */
enum { TASKS_PER_THREAD = 4 };

typedef struct {
    ops_rows_fn fn;
    const void *ctx;
    int64_t     rows;
} job;

static void task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    const int64_t r0 = j->rows * t / n, r1 = j->rows * (t + 1) / n;
    if (r0 < r1)
        j->fn(j->ctx, r0, r1);
}

void ops_par_rows(ath_pool *pool, int64_t rows, double work, ops_rows_fn fn, const void *ctx)
{
    if (rows <= 0)
        return;
    const int64_t threads = ath_pool_threads(pool);
    int64_t n = threads > 1 && work >= MIN_WORK_PER_RUN ? threads * TASKS_PER_THREAD : 1;
    if (n > rows)
        n = rows;
    if (n == 1) {
        fn(ctx, 0, rows);
        return;
    }
    job j = {.fn = fn, .ctx = ctx, .rows = rows};
    ath_pool_run(pool, (int32_t)n, task, &j);
}
