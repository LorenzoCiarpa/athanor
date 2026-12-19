/* q8_0.h: Q8_0 weights inside src/ops (step C11). Private to the ops: the
 * addresses of a value and of a scale in both layouts (core/tensor.h), and
 * the pieces matmul.c calls; matmul_q8.c implements them.
 *
 * A Q8_0 weight [M, K] holds, for row m and block b = k / 32, an f16 scale
 * d and int8 values q: element (m, k) is d · q[k] (exact in f32). The
 * order of a dot product against it (ops.h, ath_matmul_ref) is this line's:
 * per block, the 32 terms in the bf16 order of the CPU (pairs, VDPBF16PS)
 * from zero, q exact in bf16; then acc = fma(d, s, acc), block after block. */
#ifndef ATH_OPS_Q8_0_H
#define ATH_OPS_Q8_0_H

#include "core/tensor.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define OPS_Q8_PBLOCK (ATH_Q8_0_PANEL * ATH_Q8_0_BYTES)   /* bytes of a panel's block: 544 */

/* Byte offset of the scale of block b of row m (its two bytes, little-endian f16). */
static inline size_t ops_q8_scale_off(ath_dtype dt, int64_t K, int64_t m, int64_t b)
{
    const int64_t nb = K / ATH_Q8_0_BLOCK;
    if (dt == ATH_DTYPE_Q8_0)
        return (size_t)(m * nb + b) * ATH_Q8_0_BYTES;
    return (size_t)((m / ATH_Q8_0_PANEL) * nb + b) * OPS_Q8_PBLOCK + 2 * (size_t)(m % ATH_Q8_0_PANEL);
}

/* Byte offset of value k of row m. */
static inline size_t ops_q8_value_off(ath_dtype dt, int64_t K, int64_t m, int64_t k)
{
    const int64_t nb = K / ATH_Q8_0_BLOCK, b = k / ATH_Q8_0_BLOCK, i = k % ATH_Q8_0_BLOCK;
    if (dt == ATH_DTYPE_Q8_0)
        return (size_t)(m * nb + b) * ATH_Q8_0_BYTES + 2 + (size_t)i;
    return (size_t)((m / ATH_Q8_0_PANEL) * nb + b) * OPS_Q8_PBLOCK + 32 + 32 * (size_t)(i / 2) +
           2 * (size_t)(m % ATH_Q8_0_PANEL) + (size_t)(i % 2);
}

static inline float ops_q8_scale(const ath_tensor *w, int64_t m, int64_t b)
{
    const uint8_t *s = (const uint8_t *)w->data + ops_q8_scale_off(w->dtype, w->shape[1], m, b);
    return ath_f16_to_f32((uint16_t)(s[0] | (uint16_t)s[1] << 8));
}

static inline int8_t ops_q8_value(const ath_tensor *w, int64_t m, int64_t k)
{
    return ((const int8_t *)w->data)[ops_q8_value_off(w->dtype, w->shape[1], m, k)];
}

/* Output (r, m) of x · wᵀ in the Q8_0 order: x [N, K] f32 or bf16, w [M, K]
 * Q8_0 or Q8_0_P16. The reference, and every path's scalar fallback. */
float ops_q8_dot(const ath_tensor *x, int64_t r, const ath_tensor *w, int64_t m);

/* Outputs 16 p0 … min(16 p1, M) − 1 of rows r0 … r1 − 1 of x, written to
 * out [N, M]: the vector path (Q8_0_P16, bf16 x, AVX512_BF16: per panel, 12
 * rows of x at a time, one VDPBF16PS per row and pair of 16 outputs) or
 * ops_q8_dot per output; the same bits. */
void ops_q8_rows(const ath_tensor *x, int64_t r0, int64_t r1, const ath_tensor *w, int64_t p0, int64_t p1,
                 const ath_tensor *out);

/* true if ops_q8_rows takes its vector path for x and w. */
bool ops_q8_vector(const ath_tensor *x, const ath_tensor *w);

#endif /* ATH_OPS_Q8_0_H */
