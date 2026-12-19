/* bench.c: `athanor bench`: prefill and decode speed on the CPU, measured
 * and recorded as docs/BENCHMARKS.md asks (step C2).
 *
 * Two kinds of test, named as llama-bench names them so that the two
 * tools' tables line up:
 *
 *   ppN        a prompt of N tokens into an empty state: prefill tokens/s,
 *              and the time to the first token (prefill plus sampling it)
 *   tgN@dD     N tokens decoded one at a time, greedy, after a prompt of D
 *              tokens (the context depth): decode tokens/s
 *
 * Token ids are pseudo-random (a seeded generator, as llama-bench uses
 * random ids), which costs the model the same as text. Every test runs
 * --warmup times unmeasured and --reps times measured; the report gives the
 * median with the minimum and the maximum. A tg test runs its depth prompt
 * once, keeps a copy of the state and starts every run from that copy
 * (ath_state_copy), so a deep test does not pay its prompt on every run.
 * The JSON report (--json) records the hardware, the software, the model
 * files, the workload, the method and every measured run.
 *
 * --profile (step C4) adds the time of each kind of op per forward call of
 * a test, warm-up runs included and a tg test's depth prompt excluded,
 * through the forward pass's hooks (ath_profile).
 *
 * --mtp (step C6) decodes speculatively with the model's draft head
 * (src/infer/spec.h): the depth prompt runs through the draft head too,
 * and a tg test's tokens are those of plain decoding, one or two per pass
 * of the main model. The report adds the share of the guesses kept, the
 * tokens per pass and the time per pass of the main model and of the draft
 * head. The acceptance depends on the text: on pseudo-random ids it is not
 * the one of a conversation (athanor chat --mtp --stats).
 */
#include "commands.h"

#include "core/buf.h"
#include "core/file.h"
#include "core/json.h"
#include "core/rng.h"
#include "core/threads.h"
#include "infer/spec.h"
#include "model/model.h"
#include "ops/ops.h"
#include "version.h"

#include <dirent.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAX_LIST  8
#define MAX_REPS  50
#define MAX_FILES 16

void ath_cmd_bench_usage(FILE *out)
{
    fprintf(out,
            "usage: athanor bench <model_dir> [options]\n\n"
            "Measure prefill and decode speed on the CPU (docs/BENCHMARKS.md). Tests are\n"
            "named as llama-bench names them: ppN is a prompt of N tokens, tgN@dD is N\n"
            "tokens decoded one by one after a prompt of D tokens. Token ids are\n"
            "pseudo-random.\n\n"
            "  -p, --prompt <list>   prompt lengths, comma-separated (default 512,4096; 0: none)\n"
            "  -n, --gen <n>         tokens decoded per tg test (default 128; 0: none)\n"
            "  -d, --depth <list>    context depths of the tg tests (default 0,4096)\n"
            "  -r, --reps <n>        measured runs per test (default 5, at most %d)\n"
            "  --warmup <n>          unmeasured runs per test first (default 1)\n"
            "  --chunk <n>           prompt tokens per forward call (default 0: the whole prompt)\n"
            "  --threads <n>         CPU threads (default: all online CPUs)\n"
            "  --f32                 f32 activations and state (default bf16, as athanor chat)\n"
            "  --weights q8_0        the dense matmul weights quantized to Q8_0 when the model\n"
            "                        opens, as athanor chat --weights q8_0 (default: the checkpoint's)\n"
            "  --seed <n>            seed of the token ids (default 1)\n"
            "  --profile             also the time of each kind of op per forward call\n"
            "  --mtp                 decode speculatively with the model's draft head (multi-token\n"
            "                        prediction): guesses kept, main and draft time per pass\n"
            "  --mtp-vocab <n>       the guess over the ids [0, n) and those of the sequence\n"
            "                        (default 32768; 0: the whole vocabulary)\n"
            "  --mtp-guesses <k>     up to k guesses per pass (default 6, at most 6)\n"
            "  --mtp-pmin <p>        a chain goes on while the head gives it probability p of\n"
            "                        being right (default 0.3)\n"
            "  --json <file>         write the report there\n",
            MAX_REPS);
}

typedef struct {
    const char *model, *json;
    int64_t     prompts[MAX_LIST], depths[MAX_LIST];
    int32_t     n_prompts, n_depths;
    int32_t     gen, reps, warmup, chunk, threads, mtp_vocab, mtp_guesses;
    double      mtp_pmin;
    uint64_t    seed;
    bool        f32, profile, mtp, q8;
} options;

typedef struct {
    char    name[48];
    int64_t n;           /* tokens measured: prompt length (pp) or tokens decoded (tg) */
    int64_t depth;       /* tokens in the state before them                           */
    bool    decode;
    double  s[MAX_REPS]; /* seconds of each measured run                              */
    double  ttft[MAX_REPS];
    int32_t runs;
    ath_profile prof;    /* --profile: every forward call of the test's runs           */
    /* --mtp, over the measured runs of a tg test */
    uint64_t passes, guesses, accepted;
    double   t_main, t_draft;
} result;

typedef struct {
    ath_model    m;
    ath_pool     pool;
    bool         pool_open;
    ath_state    st, snap;     /* snap: the state after a tg test's depth prompt */
    ath_tensor   logits;       /* f32 [1, vocab]                                  */
    ath_arena   *scratch;
    int32_t     *ids;          /* the pseudo-random token ids                     */
    ath_sampler  greedy;
    ath_spec     sp;           /* --mtp: the speculative decoder of st            */
    bool         spec;
} bench;

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static bool parse_int(const char *s, int64_t lo, int64_t hi, int64_t *out)
{
    char *end;
    long long v = strtoll(s, &end, 10);
    if (end == s || *end || v < lo || v > hi)
        return false;
    *out = v;
    return true;
}

/* A comma-separated list of non-negative integers; zeros dropped unless keep0. */
static bool parse_list(const char *s, bool keep0, int64_t *out, int32_t *n)
{
    *n = 0;
    char buf[256];
    if (strlen(s) >= sizeof buf)
        return false;
    strcpy(buf, s);
    for (char *save = NULL, *tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        if (*n == MAX_LIST || !parse_int(tok, 0, INT32_MAX, &out[*n]))
            return false;
        if (out[*n] > 0 || keep0)
            (*n)++;
    }
    return true;
}

/* ---- running ------------------------------------------------------------------- */

/* ids[0 .. n) into the state, in pieces of chunk tokens (0: all at once);
 * the logits of the last token if want. */
static ath_status feed(bench *b, const int32_t *ids, int64_t n, int32_t chunk, bool want, const ath_hooks *h)
{
    const int64_t step = chunk > 0 ? chunk : n;
    for (int64_t i = 0; i < n; i += step) {
        int64_t k = n - i < step ? n - i : step;
        ath_batch bt = {.tokens = ids + i, .n_tokens = (int32_t)k, .logits = want && i + k == n ? &b->logits : NULL};
        ATH_CHECK(ath_model_forward(&b->m, &bt, &b->st, h, b->scratch, &b->pool));
    }
    return ATH_OK;
}

static ath_status run_pp(bench *b, const options *o, int64_t n, const ath_hooks *h, double *secs, double *ttft)
{
    ath_state_reset(&b->st, &b->m);
    double t0 = now_s();
    ATH_CHECK(feed(b, b->ids, n, o->chunk, true, h));
    double t1 = now_s();
    int32_t tok;
    ATH_CHECK(ath_sample_ref(&b->logits, &b->greedy, 0.0, b->scratch, &tok));
    *secs = t1 - t0;
    *ttft = now_s() - t0;
    return ATH_OK;
}

/* The state after the depth prompt, kept in b->snap for every run of a tg
 * test; with --mtp the draft head has run over it too. */
static ath_status prepare_tg(bench *b, const options *o, int64_t depth)
{
    ath_state_reset(&b->st, &b->m);
    if (b->spec)
        ATH_CHECK(ath_spec_feed(&b->sp, b->ids, (int32_t)depth, NULL));
    else
        ATH_CHECK(feed(b, b->ids, depth, o->chunk, false, NULL));
    return ath_state_copy(&b->snap, &b->st, &b->m);
}

/* --mtp: the token after the depth prompt through the main model and the
 * draft head, then gen tokens in all, one or two per pass. */
static ath_status run_tg_spec(bench *b, const options *o, int64_t depth, result *r, bool measured, double *secs)
{
    ATH_CHECK(ath_state_copy(&b->st, &b->snap, &b->m));
    const ath_spec c0 = b->sp;
    double t0 = now_s();
    ATH_CHECK(ath_spec_feed(&b->sp, b->ids + depth, 1, b->logits.data));
    int32_t tok;
    ATH_CHECK(ath_sample_ref(&b->logits, &b->greedy, 0.0, b->scratch, &tok));
    ATH_CHECK(ath_spec_begin(&b->sp, tok));
    for (int32_t i = 1; i < o->gen;) {
        int32_t out[ATH_SPEC_ROWS], k;
        ATH_CHECK(ath_spec_step(&b->sp, 0.0, NULL, NULL, out, &k));
        i += k;
    }
    *secs = now_s() - t0;
    if (measured) {
        r->passes += b->sp.passes - c0.passes;
        r->accepted += b->sp.accepted - c0.accepted;
        r->guesses += b->sp.guesses - c0.guesses;
        r->t_main += b->sp.t_main - c0.t_main;
        r->t_draft += b->sp.t_draft - c0.t_draft;
    }
    return ATH_OK;
}

static ath_status run_tg(bench *b, const options *o, int64_t depth, const ath_hooks *h, double *secs)
{
    ATH_CHECK(ath_state_copy(&b->st, &b->snap, &b->m));
    int32_t tok = b->ids[depth];
    double t0 = now_s();
    for (int32_t i = 0; i < o->gen; i++) {
        ath_batch bt = {.tokens = &tok, .n_tokens = 1, .logits = &b->logits};
        ATH_CHECK(ath_model_forward(&b->m, &bt, &b->st, h, b->scratch, &b->pool));
        ATH_CHECK(ath_sample_ref(&b->logits, &b->greedy, 0.0, b->scratch, &tok));
    }
    *secs = now_s() - t0;
    return ATH_OK;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* Median, minimum and maximum of v[0 .. n). */
static void stats(const double *v, int32_t n, double *med, double *lo, double *hi)
{
    double s[MAX_REPS];
    memcpy(s, v, (size_t)n * sizeof *s);
    qsort(s, (size_t)n, sizeof *s, cmp_double);
    *lo = s[0];
    *hi = s[n - 1];
    *med = n % 2 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

/* Milliseconds per forward call of each kind in p, and of the rest. */
static void profile_ms(const ath_profile *p, double ms[ATH_PROF_KINDS + 2])
{
    const double per = p->calls ? 1e3 / (double)p->calls : 0.0;
    double sum = 0;
    for (int32_t k = 0; k < ATH_PROF_KINDS; k++) {
        ms[k] = p->seconds[k] * per;
        sum += p->seconds[k];
    }
    ms[ATH_PROF_KINDS] = (p->total - sum) * per;   /* the rest */
    ms[ATH_PROF_KINDS + 1] = p->total * per;
}

static const char *profile_name(int32_t k)
{
    return k < ATH_PROF_KINDS ? ath_prof_kind_name((ath_prof_kind)k) : k == ATH_PROF_KINDS ? "rest" : "total";
}

static void print_profile(const ath_profile *p)
{
    double ms[ATH_PROF_KINDS + 2];
    profile_ms(p, ms);
    printf("  ms per call (%lld calls):", (long long)p->calls);
    for (int32_t k = 0; k < ATH_PROF_KINDS + 2; k++)
        printf("%s %s %.3f", k ? "," : "", profile_name(k), ms[k]);
    printf("\n");
}

static ath_status run_test(bench *b, const options *o, result *r)
{
    if (r->decode)
        ATH_CHECK(prepare_tg(b, o, r->depth));
    const ath_hooks hooks = {.profile = &r->prof};
    const ath_hooks *h = o->profile ? &hooks : NULL;
    for (int32_t i = 0; i < o->warmup + o->reps; i++) {
        double secs = 0, ttft = 0;
        if (r->decode && b->spec)
            ATH_CHECK(run_tg_spec(b, o, r->depth, r, i >= o->warmup, &secs));
        else
            ATH_CHECK(r->decode ? run_tg(b, o, r->depth, h, &secs) : run_pp(b, o, r->n, h, &secs, &ttft));
        if (i >= o->warmup) {
            r->s[r->runs] = secs;
            r->ttft[r->runs++] = ttft;
        }
    }
    double tps[MAX_REPS], med, lo, hi;
    for (int32_t i = 0; i < r->runs; i++)
        tps[i] = (double)r->n / r->s[i];
    stats(tps, r->runs, &med, &lo, &hi);
    printf("%-16s %8.1f tok/s  (min %.1f, max %.1f)", r->name, med, lo, hi);
    if (r->decode && b->spec) {
        const double np = r->passes ? (double)r->passes : 1.0;
        printf("  %.3f ms/token; %.0f%% of %.2f guesses per pass kept, %.2f tokens per pass; per pass: main "
               "%.2f ms, draft %.2f ms\n",
               1e3 / med, 100.0 * (double)r->accepted / (r->guesses ? (double)r->guesses : 1.0),
               (double)r->guesses / np, (double)(r->n * r->runs) / np, 1e3 * r->t_main / np, 1e3 * r->t_draft / np);
    } else if (r->decode) {
        printf("  %.3f ms/token\n", 1e3 / med);
    } else {
        stats(r->ttft, r->runs, &med, &lo, &hi);
        printf("  TTFT %.1f ms\n", 1e3 * med);
    }
    if (o->profile && !(r->decode && b->spec))
        print_profile(&r->prof);
    fflush(stdout);
    return ATH_OK;
}

/* ---- the machine and the model, for the report ------------------------------- */

/* The first line of path starting with prefix, after it and any ": ", into
 * out; "" if there is none. */
static void read_field(const char *path, const char *prefix, char *out, size_t cap)
{
    out[0] = '\0';
    FILE *f = fopen(path, "r");
    if (!f)
        return;
    char line[512];
    size_t pl = strlen(prefix);
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, prefix, pl))
            continue;
        const char *v = line + pl;
        while (*v == ' ' || *v == '\t' || *v == ':')
            v++;
        snprintf(out, cap, "%s", v);
        out[strcspn(out, "\n")] = '\0';
        break;
    }
    fclose(f);
}

static ath_status put_str(ath_buf *o, const char *key, const char *v)
{
    ATH_CHECK(ath_buf_printf(o, "\"%s\": ", key));
    return ath_json_write_str(o, v, strlen(v));
}

static ath_status write_stats(ath_buf *o, const char *key, const double *v, int32_t n, double scale_num, bool rate)
{
    double x[MAX_REPS], med, lo, hi;
    for (int32_t i = 0; i < n; i++)
        x[i] = rate ? scale_num / v[i] : scale_num * v[i];
    stats(x, n, &med, &lo, &hi);
    ATH_CHECK(ath_buf_printf(o, "\"%s\": {\"median\": ", key));
    ATH_CHECK(ath_json_write_double(o, med));
    ATH_CHECK(ath_buf_puts(o, ", \"min\": "));
    ATH_CHECK(ath_json_write_double(o, lo));
    ATH_CHECK(ath_buf_puts(o, ", \"max\": "));
    ATH_CHECK(ath_json_write_double(o, hi));
    ATH_CHECK(ath_buf_puts(o, ", \"runs\": ["));
    for (int32_t i = 0; i < n; i++) {
        if (i)
            ATH_CHECK(ath_buf_puts(o, ", "));
        ATH_CHECK(ath_json_write_double(o, x[i]));
    }
    return ath_buf_puts(o, "]}");
}

static ath_status write_report(const bench *b, const options *o, const result *res, int32_t n_res, ath_arena *a)
{
    ath_buf out;
    ath_buf_init(&out, a);
    ath_buf *j = &out;
    char s1[512];
    time_t t = time(NULL);
    struct tm tm;
    gmtime_r(&t, &tm);
    strftime(s1, sizeof s1, "%Y-%m-%dT%H:%M:%SZ", &tm);
    ATH_CHECK(ath_buf_puts(j, "{\n  \"athanor_bench\": 1,\n  "));
    ATH_CHECK(put_str(j, "date", s1));

    /* hardware */
    ATH_CHECK(ath_buf_puts(j, ",\n  \"hardware\": {"));
    read_field("/proc/cpuinfo", "model name", s1, sizeof s1);
    ATH_CHECK(put_str(j, "cpu", s1));
    ATH_CHECK(ath_buf_printf(j, ", \"cpu_threads\": %ld, ", sysconf(_SC_NPROCESSORS_ONLN)));
    read_field("/proc/meminfo", "MemTotal", s1, sizeof s1);
    ATH_CHECK(put_str(j, "ram", s1));
    ATH_CHECK(ath_buf_puts(j, ", \"ram_speed\": \"not recorded (reading it needs root)\"}"));

    /* software */
    ATH_CHECK(ath_buf_puts(j, ",\n  \"software\": {"));
    ATH_CHECK(put_str(j, "athanor_commit", ATH_COMMIT));
    ATH_CHECK(ath_buf_puts(j, ", "));
    ATH_CHECK(put_str(j, "compiler", "gcc " __VERSION__));
    ATH_CHECK(ath_buf_printf(j, ", \"threads\": %d}", ath_pool_threads(&b->pool)));

    /* model: the files with their sizes; their hashes are recorded beside the report */
    ATH_CHECK(ath_buf_puts(j, ",\n  \"model\": {"));
    ATH_CHECK(put_str(j, "dir", o->model));
    ATH_CHECK(ath_buf_puts(j, ", "));
    ATH_CHECK(put_str(j, "family", b->m.family->name));
    ATH_CHECK(ath_buf_puts(j, ", \"files\": ["));
    DIR *dir = opendir(o->model);
    int32_t nf = 0;
    for (struct dirent *de; dir && (de = readdir(dir)) && nf < MAX_FILES;) {
        size_t l = strlen(de->d_name);
        if (l < 12 || strcmp(de->d_name + l - 12, ".safetensors"))
            continue;
        char path[ATH_PATH_MAX], meta[ATH_PATH_MAX];
        ATH_CHECK(ath_path_join(path, sizeof path, o->model, de->d_name));
        snprintf(meta, sizeof meta, "%s/.cache/huggingface/download/%s.metadata", o->model, de->d_name);
        read_field(meta, "", s1, sizeof s1);   /* first line: the revision */
        struct stat sb;
        ATH_CHECK(ath_buf_puts(j, nf++ ? ", {" : "{"));
        ATH_CHECK(put_str(j, "name", de->d_name));
        ATH_CHECK(ath_buf_printf(j, ", \"bytes\": %lld, ", stat(path, &sb) ? -1LL : (long long)sb.st_size));
        ATH_CHECK(put_str(j, "hf_revision", s1));
        ATH_CHECK(ath_buf_puts(j, "}"));
    }
    if (dir)
        closedir(dir);
    ATH_CHECK(ath_buf_puts(j, "]}"));

    /* workload and method */
    ATH_CHECK(ath_buf_printf(j,
                             ",\n  \"workload\": {\"tokens\": \"pseudo-random ids (ath_rng, seed %llu)\", "
                             "\"batch\": 1, \"prompt_chunk\": %d, \"context\": %d, \"activations\": \"%s\", "
                             "\"weights\": \"%s\", \"sampling\": \"greedy\", \"decode\": \"%s\", \"device\": \"cpu\"}",
                             (unsigned long long)o->seed, o->chunk, b->st.capacity, o->f32 ? "f32" : "bf16",
                             o->q8 ? "dense matmul weights in Q8_0 (--weights q8_0)" : "the checkpoint's",
                             b->spec ? "speculative with the draft head (--mtp): the guess verified in one pass "
                                       "with the next token, ath_sample_ref"
                                     : "one forward call per token, ath_sample_ref"));
    if (b->spec)
        ATH_CHECK(ath_buf_printf(j, ",\n  \"mtp_vocab\": %d", b->sp.head_rows));
    ATH_CHECK(ath_buf_printf(j,
                             ",\n  \"method\": {\"warmup_runs\": %d, \"measured_runs\": %d, \"statistic\": "
                             "\"median, with min and max\", \"timer\": \"CLOCK_MONOTONIC around whole calls\", "
                             "\"tg_start\": \"each run from a copy of the state after the depth prompt\"}",
                             o->warmup, o->reps));

    /* results */
    ATH_CHECK(ath_buf_puts(j, ",\n  \"results\": ["));
    for (int32_t i = 0; i < n_res; i++) {
        const result *r = &res[i];
        ATH_CHECK(ath_buf_puts(j, i ? ",\n    {" : "\n    {"));
        ATH_CHECK(put_str(j, "test", r->name));
        ATH_CHECK(ath_buf_printf(j, ", \"%s\": %lld, \"depth\": %lld, ", r->decode ? "generated" : "prompt",
                                 (long long)r->n, (long long)r->depth));
        ATH_CHECK(write_stats(j, "tokens_per_s", r->s, r->runs, (double)r->n, true));
        ATH_CHECK(ath_buf_puts(j, ", "));
        if (r->decode)
            ATH_CHECK(write_stats(j, "ms_per_token", r->s, r->runs, 1e3 / (double)r->n, false));
        else
            ATH_CHECK(write_stats(j, "ttft_ms", r->ttft, r->runs, 1e3, false));
        if (r->decode && b->spec) {
            const double np = r->passes ? (double)r->passes : 1.0;
            ATH_CHECK(ath_buf_printf(j, ", \"mtp\": {\"passes\": %llu, \"guesses_kept\": ",
                                     (unsigned long long)r->passes));
            ATH_CHECK(ath_json_write_double(j, (double)r->accepted / (r->guesses ? (double)r->guesses : 1.0)));
            ATH_CHECK(ath_buf_puts(j, ", \"guesses_per_pass\": "));
            ATH_CHECK(ath_json_write_double(j, (double)r->guesses / np));
            ATH_CHECK(ath_buf_puts(j, ", \"tokens_per_pass\": "));
            ATH_CHECK(ath_json_write_double(j, (double)(r->n * r->runs) / np));
            ATH_CHECK(ath_buf_puts(j, ", \"main_ms_per_pass\": "));
            ATH_CHECK(ath_json_write_double(j, 1e3 * r->t_main / np));
            ATH_CHECK(ath_buf_puts(j, ", \"draft_ms_per_pass\": "));
            ATH_CHECK(ath_json_write_double(j, 1e3 * r->t_draft / np));
            ATH_CHECK(ath_buf_puts(j, "}"));
        }
        if (o->profile && !(r->decode && b->spec)) {
            double ms[ATH_PROF_KINDS + 2];
            profile_ms(&r->prof, ms);
            ATH_CHECK(ath_buf_printf(j, ", \"profile\": {\"calls\": %lld, \"ms_per_call\": {",
                                     (long long)r->prof.calls));
            for (int32_t k = 0; k < ATH_PROF_KINDS + 2; k++) {
                ATH_CHECK(ath_buf_printf(j, "%s\"%s\": ", k ? ", " : "", profile_name(k)));
                ATH_CHECK(ath_json_write_double(j, ms[k]));
            }
            ATH_CHECK(ath_buf_puts(j, "}}"));
        }
        ATH_CHECK(ath_buf_puts(j, "}"));
    }
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    ATH_CHECK(ath_buf_printf(j, "\n  ],\n  \"memory\": {\"process_peak_rss_bytes\": %lld}\n}\n",
                             (long long)ru.ru_maxrss * 1024));
    FILE *f = fopen(o->json, "w");
    if (!f) {
        fprintf(stderr, "athanor bench: cannot write %s\n", o->json);
        return ATH_ERR_IO;
    }
    fputs(ath_buf_str(j), f);
    fclose(f);
    return ATH_OK;
}

/* ---- the command ------------------------------------------------------------------ */

static int parse(int argc, char **argv, options *o)
{
    *o = (options){.gen = 128, .reps = 5, .warmup = 1, .seed = 1, .mtp_vocab = 32768, .mtp_guesses = 6,
                   .mtp_pmin = 0.3};
    parse_list("512,4096", false, o->prompts, &o->n_prompts);
    parse_list("0,4096", true, o->depths, &o->n_depths);
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        int64_t x;
        bool ok = true, takes = true;
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            ath_cmd_bench_usage(stdout);
            return -1;
        }
        if (!strcmp(a, "-p") || !strcmp(a, "--prompt"))
            ok = v && parse_list(v, false, o->prompts, &o->n_prompts);
        else if (!strcmp(a, "-d") || !strcmp(a, "--depth"))
            ok = v && parse_list(v, true, o->depths, &o->n_depths);
        else if ((!strcmp(a, "-n") || !strcmp(a, "--gen")) && v && parse_int(v, 0, 1 << 20, &x))
            o->gen = (int32_t)x;
        else if ((!strcmp(a, "-r") || !strcmp(a, "--reps")) && v && parse_int(v, 1, MAX_REPS, &x))
            o->reps = (int32_t)x;
        else if (!strcmp(a, "--warmup") && v && parse_int(v, 0, 100, &x))
            o->warmup = (int32_t)x;
        else if (!strcmp(a, "--chunk") && v && parse_int(v, 0, INT32_MAX, &x))
            o->chunk = (int32_t)x;
        else if (!strcmp(a, "--threads") && v && parse_int(v, 1, 4096, &x))
            o->threads = (int32_t)x;
        else if (!strcmp(a, "--seed") && v && parse_int(v, 0, INT64_MAX, &x))
            o->seed = (uint64_t)x;
        else if (!strcmp(a, "--json") && v)
            o->json = v;
        else if (!strcmp(a, "--weights") && v && (!strcmp(v, "q8_0") || !strcmp(v, "bf16")))
            o->q8 = !strcmp(v, "q8_0");
        else if (!strcmp(a, "--f32"))
            o->f32 = true, takes = false;
        else if (!strcmp(a, "--profile"))
            o->profile = true, takes = false;
        else if (!strcmp(a, "--mtp"))
            o->mtp = true, takes = false;
        else if (!strcmp(a, "--mtp-vocab") && v && parse_int(v, 0, INT32_MAX, &x))
            o->mtp_vocab = (int32_t)x;
        else if (!strcmp(a, "--mtp-guesses") && v && parse_int(v, 1, ATH_SPEC_MAX_GUESSES, &x))
            o->mtp_guesses = (int32_t)x;
        else if (!strcmp(a, "--mtp-pmin") && v && (o->mtp_pmin = strtod(v, NULL)) >= 0 && o->mtp_pmin <= 1)
            ;
        else if (a[0] != '-' && !o->model)
            o->model = a, takes = false;
        else
            ok = false;
        if (!ok) {
            fprintf(stderr, "athanor bench: bad argument %s%s%s\n", a, v && takes ? " " : "", v && takes ? v : "");
            return ATH_EXIT_USAGE;
        }
        if (takes)
            i++;
    }
    if (!o->model) {
        ath_cmd_bench_usage(stderr);
        return ATH_EXIT_USAGE;
    }
    return ATH_EXIT_OK;
}

int ath_cmd_bench(ath_arena *a, int argc, char **argv)
{
    options o;
    int rc = parse(argc, argv, &o);
    if (rc != ATH_EXIT_OK)
        return rc < 0 ? ATH_EXIT_OK : rc;
    bench b = {.greedy = {.temperature = 0, .top_k = 0, .top_p = 1, .min_p = 0}};
    ath_arena scratch;
    ath_arena_init(&scratch, 0);
    b.scratch = &scratch;

    /* the largest context a test needs */
    int64_t ctx = 1;
    for (int32_t i = 0; i < o.n_prompts; i++)
        ctx = o.prompts[i] + 1 > ctx ? o.prompts[i] + 1 : ctx;
    const int64_t extra = o.mtp ? 3 : 1;   /* --mtp: the last pass may hold 2 tokens more */
    for (int32_t i = 0; o.gen > 0 && i < o.n_depths; i++)
        ctx = o.depths[i] + o.gen + extra > ctx ? o.depths[i] + o.gen + extra : ctx;
    const ath_dtype act = o.f32 ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;

    ath_status st = ath_model_open(&b.m, a, o.model);
    if (st == ATH_OK) {
        st = ath_pool_init(&b.pool, o.threads ? o.threads : ath_pool_default_threads(), a);
        b.pool_open = st == ATH_OK;
    }
    uint32_t n_q8 = 0;
    size_t q8_bytes = 0;
    if (st == ATH_OK && o.q8)   /* before prepare, which packs only what stays bf16 */
        st = ath_model_quantize(&b.m, a, &b.pool, ATH_DTYPE_Q8_0_P16, &n_q8, &q8_bytes);
    if (st == ATH_OK)
        st = ath_model_prepare(&b.m, a, &b.pool);
    if (st == ATH_OK)
        st = ath_state_init(&b.st, &b.m, act, (int32_t)ctx, a);
    if (st == ATH_OK && o.gen > 0 && o.n_depths > 0)
        st = ath_state_init(&b.snap, &b.m, act, (int32_t)ctx, a);
    if (st == ATH_OK && o.mtp) {
        st = ath_spec_open(&b.sp, &b.m, &b.st, &b.pool, &b.greedy, o.chunk > 0 ? o.chunk : (int32_t)ctx, a);
        if (st == ATH_ERR_UNSUPPORTED)
            fprintf(stderr, "athanor bench: --mtp: the model has no draft head\n");
        b.spec = st == ATH_OK;
        if (b.spec)
            ath_spec_head(&b.sp, o.mtp_vocab), ath_spec_chain(&b.sp, o.mtp_guesses, (float)o.mtp_pmin);
    }
    if (st == ATH_OK) {
        float *lg = ath_arena_alloc(a, (size_t)b.m.vocab_size * sizeof(float), 64);
        b.ids = ath_arena_alloc(a, (size_t)ctx * sizeof *b.ids, 64);
        st = lg && b.ids ? ath_tensor_init(&b.logits, ATH_DTYPE_F32, 2, (int64_t[]){1, b.m.vocab_size}, lg,
                                           ATH_TIER_RAM)
                         : ATH_ERR_NOMEM;
        ath_rng rng;
        ath_rng_init(&rng, o.seed);
        for (int64_t i = 0; st == ATH_OK && i < ctx; i++)
            b.ids[i] = (int32_t)(ath_rng_u64(&rng) % (uint64_t)b.m.vocab_size);
    }

    result *res = ath_arena_zalloc(a, sizeof *res * (size_t)(MAX_LIST * 2), _Alignof(result));
    int32_t n_res = 0;
    if (st == ATH_OK && !res)
        st = ATH_ERR_NOMEM;
    if (st == ATH_OK)
        printf("athanor bench: %s on the CPU, %d threads, %s activations, context %lld, %d runs after %d "
               "warm-up%s\n",
               b.m.family->name, ath_pool_threads(&b.pool), o.f32 ? "f32" : "bf16", (long long)ctx, o.reps,
               o.warmup, b.spec ? ", decode speculative with the draft head (--mtp)" : "");
    if (st == ATH_OK && o.q8)
        printf("%u dense weights in q8_0 (%.2f GB)\n", n_q8, (double)q8_bytes / 1e9);
    if (st == ATH_OK && b.spec && b.sp.head_rows)
        printf("the guess over ids [0, %d) and those of the sequence\n", b.sp.head_rows);
    for (int32_t i = 0; st == ATH_OK && i < o.n_prompts; i++) {
        result *r = &res[n_res++];
        r->n = o.prompts[i];
        snprintf(r->name, sizeof r->name, "pp%lld", (long long)r->n);
        st = run_test(&b, &o, r);
    }
    for (int32_t i = 0; st == ATH_OK && o.gen > 0 && i < o.n_depths; i++) {
        result *r = &res[n_res++];
        r->n = o.gen, r->depth = o.depths[i], r->decode = true;
        snprintf(r->name, sizeof r->name, "tg%d@d%lld", o.gen, (long long)r->depth);
        st = run_test(&b, &o, r);
    }
    if (st == ATH_OK && o.json)
        st = write_report(&b, &o, res, n_res, a);
    if (st == ATH_OK && o.json)
        printf("report: %s\n", o.json);

    if (b.spec)
        ath_spec_close(&b.sp);
    if (b.pool_open)
        ath_pool_free(&b.pool);
    ath_model_close(&b.m);
    ath_arena_free(&scratch);
    if (st != ATH_OK) {
        fprintf(stderr, "athanor bench: %s\n", ath_status_str(st));
        return ATH_EXIT_FAILURE;
    }
    return ATH_EXIT_OK;
}
