/* par.h: an op's rows on the threads of a pool. Private to src/ops/.
 *
 * The _fast version of a row-wise op (norms, activations, RoPE, the
 * convolution's channels) runs the same function as its _ref version over
 * contiguous ranges of rows, one range per task: each row is computed by one
 * thread, in one order, so the results are the reference's bits whatever the
 * number of threads (step C2).
 */
#ifndef ATH_OPS_PAR_H
#define ATH_OPS_PAR_H

#include "core/threads.h"

/* Rows r0 .. r1 − 1 of an op; ctx holds its arguments. */
typedef void (*ops_rows_fn)(const void *ctx, int64_t r0, int64_t r1);

/* fn over rows 0 .. rows − 1, in ranges spread over the threads of pool
 * (NULL: the calling thread). work is the cost of all the rows in
 * multiply-adds or the like: under the threshold of ath_matmul_fast the
 * rows stay on the calling thread. */
void ops_par_rows(ath_pool *pool, int64_t rows, double work, ops_rows_fn fn, const void *ctx);

#endif /* ATH_OPS_PAR_H */
