/* tensor.h: element types and the tensor descriptor.
 *
 * An ath_tensor does not own memory. It describes memory that lives somewhere
 * else (an mmap of a checkpoint, an arena, VRAM): its element type, shape,
 * strides and the tier it sits in. Views (slices, reshapes) are new
 * descriptors over the same bytes; nothing is copied.
 *
 * Layout is row-major: the last dimension is the fastest varying. Strides are
 * counted in elements, not bytes.
 */
#ifndef ATH_TENSOR_H
#define ATH_TENSOR_H

#include "core/base.h"

#include <string.h>

#define ATH_MAX_DIMS 8

typedef enum {
    ATH_DTYPE_F32,
    ATH_DTYPE_F16,
    ATH_DTYPE_BF16,
    ATH_DTYPE_I32,
    ATH_DTYPE_I64,
    ATH_DTYPE_U8,
    ATH_DTYPE_F8_E4M3,     /* 4 exponent bits, 3 mantissa bits, no infinities (OCP "fn") */
    ATH_DTYPE_F8_E5M2,
    ATH_DTYPE_COUNT,       /* number of plain element types */

    /* Values 64..127 are quantized block formats: a block of elements
     * shares a scale, so a format has no per-element size (ath_dtype_size()
     * returns 0) but a block size and the bytes of one block. A tensor in a
     * block format is stored row by row, its last dimension a whole number
     * of blocks. Step C11 brings the first two (Q8_0 as step 12 of main
     * defines it, and its layout for this line's CPU kernels). */
    ATH_DTYPE_QUANT_FIRST = 64,
    /* GGML's Q8_0, as GGUF files store it: blocks of 32 elements, each an
     * f16 scale d followed by 32 int8 values q; element i of a block is
     * d · q[i] (exact in f32: 11 significant bits times 8). 34 bytes per
     * block, no padding. */
    ATH_DTYPE_Q8_0 = ATH_DTYPE_QUANT_FIRST,
    /* Q8_0 in panels of 16 rows (step C11), the layout of the CPU's
     * vector paths: a [M, K] tensor, M a multiple of 16, is M / 16 panels
     * one after the other, a panel K / 32 blocks of its 16 rows, 544 bytes
     * each: the 16 rows' f16 scales (32 bytes), then for each pair p of the
     * block (k = 2p, 2p + 1) the pair of each row in order (32 bytes: byte
     * 32 + 32 p + 2 i + (k mod 2) is value k of row i). One 32-byte load is
     * pair p of 16 rows, the operand of one VDPBF16PS. The same values and
     * bytes per element as Q8_0; rows i of a panel start at row 16 n, so a
     * slice of rows starts and ends on a multiple of 16. */
    ATH_DTYPE_Q8_0_P16,
    ATH_DTYPE_QUANT_LAST  = 127
} ath_dtype;

#define ATH_Q8_0_BLOCK 32           /* elements per Q8_0 block           */
#define ATH_Q8_0_BYTES 34           /* bytes per Q8_0 block: f16 + 32 i8 */
#define ATH_Q8_0_PANEL 16           /* rows per Q8_0_P16 panel           */

/* Bytes per element; 0 for block formats and for reserved or unknown values. */
size_t      ath_dtype_size(ath_dtype dt);
/* Elements per block: 1 for plain element types, the block size of a block
 * format; 0 for reserved or unknown values. */
int64_t     ath_dtype_block(ath_dtype dt);
/* Bytes of n elements; n must be a multiple of the block size. 0 for
 * reserved or unknown values. */
size_t      ath_dtype_bytes(ath_dtype dt, int64_t n);
/* true for the block formats (values 64..127 that athanor knows). */
bool        ath_dtype_is_quant(ath_dtype dt);
/* Lower-case name ("bf16", "q8_0"); "?" for reserved or unknown values. */
const char *ath_dtype_name(ath_dtype dt);

/* Where the bytes live. Kernels never branch on the tier; the engine moves
 * data before launching them. Memory-mapped checkpoint data is ATH_TIER_RAM:
 * host-addressable, paged in from the file by the kernel on first touch. */
typedef enum {
    ATH_TIER_RAM,
    ATH_TIER_PINNED,
    ATH_TIER_VRAM,
    ATH_TIER_DISK
} ath_tier;

const char *ath_tier_name(ath_tier tier);

typedef struct {
    ath_dtype dtype;
    ath_tier  tier;
    int32_t   ndim;                 /* 0 is a scalar with one element */
    int64_t   shape[ATH_MAX_DIMS];
    int64_t   stride[ATH_MAX_DIMS]; /* in elements */
    void     *data;                 /* first element; may be NULL for a pure descriptor */
} ath_tensor;

/* Contiguous row-major descriptor. Checks the dtype, that 0 <= ndim <=
 * ATH_MAX_DIMS, that no dimension is negative and that the byte size fits in
 * size_t; for a block format also that ndim >= 1 and the last dimension is a
 * multiple of the block size, and for Q8_0_P16 that the tensor is [M, K]
 * with M a multiple of 16 (ATH_ERR_INVALID_ARG otherwise). Unused shape and
 * stride entries are zeroed. */
ath_status ath_tensor_init(ath_tensor *t, ath_dtype dtype, int32_t ndim, const int64_t *shape,
                           void *data, ath_tier tier);

int64_t ath_tensor_numel(const ath_tensor *t);
/* The bytes the elements occupy if packed (numel times the element size,
 * or whole blocks for a block format). */
size_t  ath_tensor_nbytes(const ath_tensor *t);
bool    ath_tensor_is_contiguous(const ath_tensor *t);

/* View of elements [start, start + len) along dimension dim. The view shares
 * memory with t; it is contiguous only if t is and dim is the outermost
 * dimension with more than one element. In a block format a slice of the
 * last dimension must start and end on block boundaries; a Q8_0_P16 tensor
 * is sliced by rows only, on multiples of 16 (ATH_ERR_INVALID_ARG). */
ath_status ath_tensor_slice(const ath_tensor *t, int32_t dim, int64_t start, int64_t len,
                            ath_tensor *out);

/* Same elements with a different shape. t must be contiguous and the element
 * count must not change. */
ath_status ath_tensor_reshape(const ath_tensor *t, int32_t ndim, const int64_t *shape,
                              ath_tensor *out);

/* True if both tensors have the same number of dimensions and the same shape. */
bool ath_tensor_same_shape(const ath_tensor *a, const ath_tensor *b);

/* ---- element values --------------------------------------------------------
 *
 * bf16 is the upper half of an IEEE f32 (same exponent range, 7 stored
 * mantissa bits), so widening is exact and narrowing is a rounding. athanor
 * rounds to nearest, ties to even, and turns every NaN into the quiet NaN
 * 0x7fc0, exactly like torch (c10::BFloat16): a tensor rounded by athanor and
 * by the reference implementation is bit-identical when the f32 values are.
 */

static inline float ath_bf16_to_f32(uint16_t h)
{
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint16_t ath_f32_to_bf16(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    if ((u & 0x7fffffffu) > 0x7f800000u)              /* NaN */
        return 0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);                  /* round half to even; overflow gives inf */
    return (uint16_t)(u >> 16);
}

/* IEEE f16 (binary16) bits to f32, exactly: subnormals, infinities and NaN
 * included (step C11: the scales of Q8_0). */
static inline float ath_f16_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, u;
    if (exp == 0x1fu) {
        u = sign | 0x7f800000u | (man << 13);                 /* inf, NaN */
    } else if (exp != 0) {
        u = sign | ((exp + 112u) << 23) | (man << 13);        /* normal: rebias 15 → 127 */
    } else if (man == 0) {
        u = sign;                                             /* ±0 */
    } else {                                                  /* subnormal: normalize */
        exp = 113u;
        while (!(man & 0x400u)) {
            man <<= 1;
            exp--;
        }
        u = sign | (exp << 23) | ((man & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* f32 to IEEE f16 bits, rounded to nearest, ties to even, as F16C's
 * VCVTPS2PH with rounding 0 (GGML's GGML_FP32_TO_FP16): overflow gives
 * infinity, below 2^-14 a subnormal, every NaN the quiet NaN 0x7e00. */
static inline uint16_t ath_f32_to_f16(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    u &= 0x7fffffffu;
    if (u > 0x7f800000u)
        return sign | 0x7e00u;                                /* NaN */
    if (u >= 0x47800000u)
        return sign | 0x7c00u;                                /* 2^16 and above, inf: inf */
    if (u >= 0x38800000u) {                                   /* a normal f16: rebias 127 → 15 */
        uint32_t r = u - 0x38000000u;
        r += 0xfffu + ((r >> 13) & 1u);                       /* round half to even; may reach inf */
        return sign | (uint16_t)(r >> 13);
    }
    /* below 2^-14: a multiple of 2^-24, the nearest (ties to even); 2^-14
     * itself comes out as the smallest normal. Exact in f32: f · 2^24 is
     * f with its exponent moved. */
    float a;
    memcpy(&a, &u, sizeof a);
    a *= 0x1p24f;
    uint32_t n = (uint32_t)a;
    const float rest = a - (float)n;
    if (rest > 0.5f || (rest == 0.5f && (n & 1u)))
        n++;
    return sign | (uint16_t)n;
}

/* An F8_E4M3 value (OCP e4m3fn: bias 7, no infinities, 0x7F and 0xFF NaN)
 * as a float, exactly: e4m3's 4 significant bits fit any wider format. */
static inline float ath_f8e4m3_to_f32(uint8_t b)
{
    const int e = (b >> 3) & 15, m = b & 7;
    float v;
    if (e == 15 && m == 7) {
        union { uint32_t u; float f; } nan = {0x7fc00000u};
        v = nan.f;
    } else if (e == 0) {
        v = (float)m * 0x1p-9f;                       /* subnormal: m · 2^−9 */
    } else {
        v = (float)(8 + m) * 0x1p-10f;                /* (1 + m/8) · 2^(e − 7) */
        for (int i = 0; i < e; i++)
            v *= 2.0f;
    }
    return (b & 0x80) ? -v : v;
}

/* Element i of a buffer holding values of dtype dt (f32 or bf16), as a float.
 * The reference ops read and write activations and weights through these. */
static inline float ath_load_f32(const void *data, ath_dtype dt, int64_t i)
{
    if (dt == ATH_DTYPE_BF16)
        return ath_bf16_to_f32(((const uint16_t *)data)[i]);
    return ((const float *)data)[i];
}

static inline void ath_store_f32(void *data, ath_dtype dt, int64_t i, float v)
{
    if (dt == ATH_DTYPE_BF16)
        ((uint16_t *)data)[i] = ath_f32_to_bf16(v);
    else
        ((float *)data)[i] = v;
}

/* The value v takes once stored as dt (f32 or bf16). */
static inline float ath_round_to(ath_dtype dt, float v)
{
    return dt == ATH_DTYPE_BF16 ? ath_bf16_to_f32(ath_f32_to_bf16(v)) : v;
}

#endif /* ATH_TENSOR_H */
