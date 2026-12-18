/* spec.h: speculative decoding with the model's draft head on the CPU (step
 * C6, from step 13 on main; chains of guesses and no reruns since step C7).
 *
 * The draft head (multi-token prediction: model.h, ath_model_draft) guesses
 * the token after the next from the main model's output and the next token;
 * run again on its own output it guesses one token further, and so on: a
 * chain of up to max_guesses guesses (ath_spec_chain), cut where the
 * head's own probability that the whole chain is right (the product of its
 * probabilities of the guesses) falls below p_min. A step runs the next
 * token and the chain through the main model in one pass (at batch 1 a pass
 * of a few tokens costs about one of one: the weights are read once), then
 * chooses the token after the next token from the first row's logits
 * exactly as plain decoding would, with the same uniform number. While the
 * token chosen is the guess, the next row's logits are those plain decoding
 * would compute next, and the token after it is chosen from them with the
 * next uniform number: a pass yields 1 + the guesses kept tokens.
 *
 * So the tokens are those of plain decoding with the same sampler and the
 * same uniform numbers, whatever the guesses, as long as a pass of a few
 * tokens gives each row the bits of a pass of one: the CPU's ops do (every
 * matmul path keeps the order of the pairs, the norms and the recurrence
 * work per row; tests/test_spec.c checks it on the model). The guesses
 * only change how many tokens a pass yields.
 *
 * Undoing a pass's work on the guesses not kept: the attention caches need
 * nothing (rows past n_past are never read); the pass leaves the
 * convolution and recurrent states after each of its tokens
 * (ath_batch.steps), and the state after the last token kept is copied
 * back. The token chosen after the last guess kept waits for the next pass:
 * one token is always pending.
 *
 * A cheaper guess (step C6.5, ath_spec_head): the draft head's output
 * projection reads the whole vocabulary (509 MB of Qwen3.5-0.8B's 550 MB a
 * guess reads), but the guess only has to be right often. With head rows
 * n it scores the ids [0, n), the most frequent ones (a byte-level BPE
 * numbers its tokens in the order of its merges), and every id of the
 * sequence so far from n up (names, identifiers, rare words come back): a
 * token outside both is never guessed. The draft's logits of those ids
 * have the bits of the whole head's, so the guess is the same whenever the
 * whole head's guess is among them.
 *
 * Bookkeeping in the state: the main model has run [0, n_past); the draft
 * head has run positions [0, n_draft), each with the token after it (and
 * perhaps further positions, its guesses ahead, replaced when they run);
 * the state's ATH_STATE_HIDDEN holds the main model's output at
 * n_past − 1. ath_spec_feed keeps this for prompts; between steps the
 * token chosen and not run yet is the spec's own (ath_spec.pend).
 */
#ifndef ATH_INFER_SPEC_H
#define ATH_INFER_SPEC_H

#include "model/model.h"
#include "ops/ops.h"

#define ATH_SPEC_MAX_GUESSES 6                          /* guesses of a chain at most */
#define ATH_SPEC_ROWS        (ATH_SPEC_MAX_GUESSES + 1) /* tokens of a pass at most   */

typedef struct {
    const ath_model *m;
    ath_state       *s;
    ath_pool        *pool;
    ath_sampler      p;
    int32_t          chunk;          /* prompt tokens per pass                           */
    ath_arena        scratch;        /* working memory of the passes                     */
    int32_t          hid_state;      /* index of the ATH_STATE_HIDDEN buffer             */
    ath_tensor       hid;            /* [ATH_SPEC_ROWS, hidden]: a pass's outputs        */
    ath_tensor       dhid;           /* [ATH_SPEC_ROWS, hidden]: the draft's inputs      */
    ath_tensor       dout[2];        /* [1, hidden] each: the draft's output rows        */
    void           **steps;          /* [n_states]: room for ATH_SPEC_ROWS − 1 copies of
                                      * each convolution and recurrent buffer            */
    float           *logits;         /* [ATH_SPEC_ROWS, vocab] a pass's logits           */
    float           *dlogits;        /* [vocab] a guess's logits                         */
    int32_t          pend;           /* the token chosen, not run yet (when n_pend is 1) */
    int32_t          n_pend;
    int32_t          guess[ATH_SPEC_MAX_GUESSES];   /* the chain after pend            */
    int32_t          n_guess;
    int32_t          max_guesses;    /* 1 by default (ath_spec_chain)                    */
    float            p_min;          /* a chain goes on while it is this likely right    */
    int32_t          head_rows;      /* 0, or the guess over ids [0, head_rows) and extra */
    uint8_t         *in_extra;       /* [vocab]: ids of the sequence from head_rows up    */
    int32_t         *extra;          /* [vocab]: those ids, in the order they came        */
    int32_t          n_extra;
    /* counts since ath_spec_open: passes of the steps, guesses they verified,
     * guesses kept, tokens out */
    uint64_t         passes, guesses, accepted, tokens;
    double           t_main, t_draft; /* seconds in the main model's passes of the steps
                                       * and in the draft head                           */
} ath_spec;

/* A speculative decoder for state s, its work spread over pool (NULL: one
 * thread), choosing with p. ATH_ERR_UNSUPPORTED if the model has no draft
 * head. The buffers come from a; ath_spec_close frees the spec's own
 * working memory. */
ath_status ath_spec_open(ath_spec *sp, const ath_model *m, ath_state *s, ath_pool *pool, const ath_sampler *p,
                         int32_t chunk, ath_arena *a);
void       ath_spec_close(ath_spec *sp);

/* The guess over part of the vocabulary: the ids [0, rows) and those of
 * the sequence from rows up (rows rounded down to a multiple of 16; 0 or
 * rows at least the vocabulary: every id). Ids of the sequence are noted
 * from here on (ath_spec_feed, the tokens chosen). Activations other than
 * bf16: every id. */
void ath_spec_head(ath_spec *sp, int32_t rows);

/* Chains of up to max_guesses guesses (clamped to 1 .. ATH_SPEC_MAX_GUESSES;
 * 1 by default), each guess after the first made only while the chain so
 * far is at least p_min likely right under the draft head: the product of
 * its probabilities of the guesses (its softmax over the ids it scores).
 * athanor chat and bench use 6 and 0.3 (step C7). */
void ath_spec_chain(ath_spec *sp, int32_t max_guesses, float p_min);

/* Run ids[0 .. n) through the main model and the draft head, from the
 * state's n_past, in passes of at most chunk tokens; the last token's
 * logits into logits ([vocab]) if not NULL. Forgets the token a previous
 * answer chose and did not run. */
ath_status ath_spec_feed(ath_spec *sp, const int32_t *ids, int32_t n, float *logits);

/* A new answer whose first token, chosen from the prompt's logits, is
 * first: its chain of guesses is made. */
ath_status ath_spec_begin(ath_spec *sp, int32_t first);

/* One pass: the next tokens, 1 to ATH_SPEC_ROWS, into out (*n_out). The
 * first is chosen with u0. While the token chosen is the guess, next(u,
 * last) gives the number of the token after last (uniform in [0, 1)), so
 * that the caller's generator gives each token the number plain decoding
 * would; or a negative number when plain decoding would stop after last
 * (an end of text, a token limit): then the answer ends with last (the
 * next call is ath_spec_feed). next NULL: 0 for every token after the
 * first (greedy). ATH_ERR_RANGE when the state has no room for the pass. */
ath_status ath_spec_step(ath_spec *sp, double u0, double (*next)(void *u, int32_t last), void *u,
                         int32_t out[ATH_SPEC_ROWS], int32_t *n_out);

#endif /* ATH_INFER_SPEC_H */
