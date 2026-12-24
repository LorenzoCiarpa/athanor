import os
p = os.path.expanduser("~/bench-final/exp/src/infer/tier.c")
s = open(p).read()
s = s.replace("static void choose_moves(ath_placement *t, int32_t l, bool *started)",
"""static uint32_t *X_score;
static int X_env(const char *n, int d) { const char *v = getenv(n); return v ? atoi(v) : d; }
static void choose_moves(ath_placement *t, int32_t l, bool *started)""")
s = s.replace("    const uint32_t *u = t->uses + (size_t)l * E;\n    int32_t n = 0;",
"""    const int xk = X_env("ATH_K", 0);
    const uint32_t *u = (xk ? X_score : t->uses) + (size_t)l * E;
    const uint32_t margin = xk ? (uint32_t)X_env("ATH_MARGIN", 256) : 1;
    int32_t n = 0;""")
s = s.replace("u[best] <= u[worst] + 1)", "u[best] <= u[worst] + margin)")
s = s.replace("    bool started = false;\n    for (int32_t l = 0; l < L && due && !busy; l++)",
"""    bool started = false;
    const int xk = X_env("ATH_K", 0);
    if (!X_score) X_score = calloc((size_t)(L * E), sizeof *X_score);
    for (int64_t i = 0; xk && due && i < L * E; i++) {
        X_score[i] += (t->uses[i] << 8) - (X_score[i] >> xk);
        t->uses[i] = 0;
    }
    if (getenv("ATH_DBG") && t->passes % 256 == 0) {
        static uint64_t a0, c0, m0;
        fprintf(stderr, "DBG passes %llu: %.2f experts of %d on the CPU, %llu moves\\n", (unsigned long long)t->passes,
                (double)(t->stats[1] - c0) / (double)(t->stats[0] - a0 + 1) * t->m->n_experts_active, (int)t->m->n_experts_active,
                (unsigned long long)(t->moved - m0));
        a0 = t->stats[0], c0 = t->stats[1], m0 = t->moved;
    }
    for (int32_t l = 0; l < L && due && !busy; l++)""")
s = s.replace("for (int64_t i = 0; due && i < L * E; i++)   /* age", "for (int64_t i = 0; !xk && due && i < L * E; i++)   /* age")
s = s.replace("    const bool due = ++t->passes % t->o.period == 0;",
 "    static int xi; if (!xi) { xi = 1; t->o.moves = X_env(\"ATH_MOVES\", t->o.moves); t->o.period = X_env(\"ATH_PERIOD\", t->o.period); }\n    const bool due = ++t->passes % t->o.period == 0;")
if "#include <stdlib.h>" not in s: s = s.replace("#include <string.h>", "#include <stdlib.h>\n#include <stdio.h>\n#include <string.h>", 1)
open(p, "w").write(s)
