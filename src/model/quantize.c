/* quantize.c: a model's dense matmul weights in Q8_0, on request (step C11).
 * See model.h, ath_model_quantize.
 *
 * Which params: the matmuls a token reads whole at every step, those that
 * set decode's speed (token mixer in and out, dense MLP or shared expert,
 * gate matmuls, output head), in bf16 [M, K] with M a multiple of 16 (the
 * panels of Q8_0_P16) and K of 32 (Q8_0's blocks). Not a param the family
 * flags ATH_P_SENSITIVE (the decay and beta gates of a Gated DeltaNet, a
 * router, a shared expert's gate: src/quant/README.md keeps them at higher
 * precision by default), except the output head, which that README makes
 * configurable and --weights q8_0 asks for. Not the router, norms,
 * convolutions or other small params, whose bytes do not matter; not
 * embeddings, of which a token reads one row; not routed experts, which a
 * checkpoint quantizes itself (FP8) or a later step will. Qwen4's gate
 * matmuls (its residual's mixer, 0.73 GB in bf16) are not flagged and are
 * quantized: about 6 ms of a decoded token. By role and flag alone: no
 * family is named.
 */
#include "model/model.h"
#include "ops/ops.h"

static bool dense_role(ath_role r)
{
    return r == ATH_ROLE_MIX_IN || r == ATH_ROLE_MIX_OUT || r == ATH_ROLE_MLP_IN || r == ATH_ROLE_MLP_OUT ||
           r == ATH_ROLE_GATE || r == ATH_ROLE_LM_HEAD;
}

ath_status ath_model_quantize(ath_model *m, ath_arena *a, ath_pool *pool, ath_dtype dt, uint32_t *n_params,
                              size_t *bytes)
{
    if (!m || !a)
        return ATH_ERR_INVALID_ARG;
    if (dt != ATH_DTYPE_Q8_0_P16)
        return ATH_ERR_UNSUPPORTED;
    uint32_t n = 0;
    size_t total = 0;
    for (uint32_t i = 0; i < m->n_params; i++) {
        ath_param *p = &m->params[i];
        const ath_tensor *t = &p->t;
        const bool keep = (p->flags & ATH_P_SENSITIVE) && p->role != ATH_ROLE_LM_HEAD;
        if (!dense_role(p->role) || keep || (p->flags & (ATH_P_UNUSED | ATH_P_SCALE)) || t->dtype != ATH_DTYPE_BF16 ||
            t->ndim != 2 || !ath_tensor_is_contiguous(t) || t->shape[0] < ATH_Q8_0_PANEL ||
            t->shape[0] % ATH_Q8_0_PANEL || t->shape[1] < ATH_Q8_0_BLOCK || t->shape[1] % ATH_Q8_0_BLOCK)
            continue;
        ath_tensor q;
        ATH_CHECK(ath_tensor_init(&q, dt, 2, t->shape, NULL, ATH_TIER_RAM));
        q.data = ath_arena_alloc(a, ath_tensor_nbytes(&q), 64);
        if (!q.data)
            return ATH_ERR_NOMEM;
        ATH_CHECK(ath_q8_0_quantize(t, &q, pool));
        total += ath_tensor_nbytes(&q);
        p->t = q;
        n++;
    }
    if (n_params)
        *n_params = n;
    if (bytes)
        *bytes = total;
    return ATH_OK;
}
