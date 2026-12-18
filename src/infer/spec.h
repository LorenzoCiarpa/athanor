/* spec.h: speculative decoding with the model's draft head on the CPU (step
 * C6, from step 13 on main).
 *
 * The draft head (multi-token prediction: model.h, ath_model_draft) guesses
 * the token after the next from the main model's output and the next token.
 * A step runs the next token and the guess through the main model in one
 * pass (a pass of two tokens costs about one of one at batch 1: the weights
 * are read once), then chooses the token after the next token from the
 * first row's logits exactly as plain decoding would, with the same uniform
 * number. If it is the guess, the second row's logits are those plain
 * decoding would compute next, and the token after it is chosen from them
 * with the next uniform number: two tokens for one pass. If not, one token,
 * and the pass's work on the guess is undone.
 *
 * So the tokens are those of plain decoding with the same sampler and the
 * same uniform numbers, whatever the guesses, as long as a pass of two or
 * three tokens gives each row the bits of a pass of one: the CPU's ops do
 * (every matmul path keeps the order of the pairs, the norms and the
 * recurrence work per row; tests/test_spec.c checks it on the model). The
 * guess only changes how many tokens a pass yields.
 *
 * Undoing: the attention caches need nothing (rows past n_past are never
 * read); the convolution and recurrent states, and the draft head's input
 * (ATH_STATE_HIDDEN), are copied before the pass and copied back. The token
 * chosen after a rejected guess is not run at once: the next pass runs it
 * with the token before it and the next guess (three tokens).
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
 * head has run positions [0, n_draft), each with the token after it; the
 * state's ATH_STATE_HIDDEN holds the main model's output at n_past − 1.
 * ath_spec_feed keeps this for prompts; between steps the tokens chosen and
 * not run yet are the spec's own (ath_spec.pend).
 */
#ifndef ATH_INFER_SPEC_H
#define ATH_INFER_SPEC_H

#include "model/model.h"
#include "ops/ops.h"

#define ATH_SPEC_ROWS 3    /* tokens of a verifying pass at most */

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
    void           **saved;          /* [n_states]: copies of the fixed-size buffers     */
    float           *logits;         /* [ATH_SPEC_ROWS, vocab] a pass's logits           */
    float           *dlogits;        /* [vocab] the guess's logits                       */
    int32_t          pend[2];        /* chosen, not run yet: 1, or 2 after a rejection   */
    int32_t          n_pend;
    int32_t          guess;          /* the draft's guess at the token after pend        */
    int32_t          head_rows;      /* 0, or the guess over ids [0, head_rows) and extra */
    uint8_t         *in_extra;       /* [vocab]: ids of the sequence from head_rows up    */
    int32_t         *extra;          /* [vocab]: those ids, in the order they came        */
    int32_t          n_extra;
    /* counts since ath_spec_open */
    uint64_t         passes, guesses, accepted, reruns;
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

/* Run ids[0 .. n) through the main model and the draft head, from the
 * state's n_past, in passes of at most chunk tokens; the last token's
 * logits into logits ([vocab]) if not NULL. Forgets the tokens a previous
 * answer chose and did not run. */
ath_status ath_spec_feed(ath_spec *sp, const int32_t *ids, int32_t n, float *logits);

/* A new answer whose first token, chosen from the prompt's logits, is
 * first: its guess is made. */
ath_status ath_spec_begin(ath_spec *sp, int32_t first);

/* One pass: the next tokens, one or two, into out (*n_out). The first is
 * chosen with u0. When the guess holds, next(u, first) gives the number of
 * the second (uniform in [0, 1)), so that the caller's generator gives each
 * token the number plain decoding would; or a negative number when plain
 * decoding would stop after first (an end of text, a token limit): then
 * one token, and the answer ends there (the next call is ath_spec_feed).
 * next NULL: 0 for every second token (greedy). ATH_ERR_RANGE when the
 * state has no room for the pass. */
ath_status ath_spec_step(ath_spec *sp, double u0, double (*next)(void *u, int32_t first), void *u, int32_t out[2],
                         int32_t *n_out);

#endif /* ATH_INFER_SPEC_H */
