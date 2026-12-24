/* sim.c: expert cache rules on a recorded trace (header {key,T,k,E}, then ids). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int L, E, K; static int64_t N;           /* calls */
typedef struct { int l, T; const int32_t *id; } call;
static call *C;
static int cmpu(const void *a, const void *b) { uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return x < y ? -1 : x > y; }
static void load(const char *f) {
    FILE *p = fopen(f, "rb"); fseek(p, 0, SEEK_END); long n = ftell(p); rewind(p);
    int32_t *b = malloc(n); if (fread(b, 1, n, p) != (size_t)n) exit(1); fclose(p);
    long w = n / 4; uint32_t key[256]; int nk = 0; C = malloc(sizeof *C * (w / 8));
    for (long i = 0; i + 4 <= w;) { int T = b[i+1], k = b[i+2]; if (i + 4 + (long)T * k > w) break; K = k; E = b[i+3];
        int j = 0; while (j < nk && key[j] != (uint32_t)b[i]) j++; if (j == nk) key[nk++] = b[i]; i += 4 + (long)T * k; }
    qsort(key, nk, 4, cmpu); L = nk;
    for (long i = 0; i + 4 <= w;) { int T = b[i+1], k = b[i+2]; if (i + 4 + (long)T * k > w) break;
        int j = 0; while (key[j] != (uint32_t)b[i]) j++; C[N++] = (call){j, T, b + i + 4}; i += 4 + (long)T * k; }
}
typedef struct { const char *name; int S, period, moves, cap, global; double decay, margin, min; int integer; int lat; double slow, wslow; } rule;
static int64_t cut;   /* decode step where the repeated texts begin */
static void run(rule r, double *mn, double *mr, double *mvn, double *mvr) {
    int n = L * E; double *u = calloc(n, 8), *us = calloc(n, 8); int *on = calloc(n, 4), *cnt = calloc(n, 4), *arr = calloc(n, 4);
    for (int l = 0; l < L; l++) for (int e = 0; e < r.S; e++) on[l*E+e] = 1;
    int64_t step = 0, miss[2] = {0}, mv[2] = {0}, st[2] = {0}; int busy = 0;
    typedef struct { double g; int in, out; } sw; sw *w = malloc(sizeof *w * n);
    for (int64_t i = 0; i < N; i++) {
        call *c = &C[i]; int ph = step >= cut;
        for (int j = 0; j < c->T * K; j++) { int x = c->l * E + c->id[j]; cnt[x]++; if (c->T == 1 && on[x] != 1) miss[ph]++; }
        if (c->l != L - 1) continue;                    /* a pass ends with the last layer */
        if (c->T == 1) { st[ph]++; step++; }
        /* arrivals */
        int still = 0; for (int x = 0; busy && x < n; x++) if (on[x] > 1) { if (--on[x] > 1) still = 1; } busy = still;
        static int64_t passes; if (i < L) passes = 0; passes++;
        if (passes % r.period) continue;
        if (r.integer) { for (int x = 0; x < n; x++) u[x] += cnt[x]; }
        else for (int x = 0; x < n; x++) { u[x] = u[x] * r.decay + cnt[x]; if (r.wslow > 0) us[x] = us[x] * r.slow + cnt[x]; }
        memset(cnt, 0, 4 * n);
        if (!busy) {
            int nw = 0;
#define V(x) (u[x] + r.wslow * us[x])
            if (r.global) {                              /* slots shared by all layers */
                for (int m = 0; m < r.cap; m++) { int b = -1, o = -1; for (int x = 0; x < n; x++) { if (!on[x]) { if (b < 0 || V(x) > V(b)) b = x; } else if (on[x] == 1 && (o < 0 || V(x) < V(o))) o = x; }
                    if (b < 0 || o < 0 || V(b) < r.min || V(b) <= V(o) + r.margin) break; on[o] = 0; on[b] = 1 + r.lat; mv[ph]++; busy = 1; }
            } else {
                for (int l = 0; l < L; l++) { int t[64], q[64];
                    for (int m = 0; m < r.moves; m++) { int b = -1, o = -1;
                        for (int x = l*E; x < (l+1)*E; x++) { int used = 0; for (int z = 0; z < m; z++) used |= t[z] == x || q[z] == x; if (used) continue;
                            if (!on[x]) { if (b < 0 || V(x) > V(b)) b = x; } else if (on[x] == 1 && (o < 0 || V(x) < V(o))) o = x; }
                        if (b < 0 || o < 0 || V(b) < r.min || V(b) <= V(o) + r.margin) { break; }
                        t[m] = b; q[m] = o; w[nw++] = (sw){V(b) - V(o), b, o}; } }
                if (r.cap && nw > r.cap) { for (int a = 0; a < r.cap; a++) { int bst = a; for (int b = a + 1; b < nw; b++) if (w[b].g > w[bst].g) bst = b; sw tt = w[a]; w[a] = w[bst]; w[bst] = tt; } nw = r.cap; }
                for (int a = 0; a < nw; a++) { on[w[a].out] = 0; on[w[a].in] = 1 + r.lat; mv[ph]++; busy = 1; }
            }
        }
        if (r.integer) for (int x = 0; x < n; x++) u[x] -= floor(u[x] / 4);
    }
    *mn = (double)miss[0] / st[0] / L; *mr = (double)miss[1] / (st[1] ? st[1] : 1) / L; *mvn = (double)mv[0] / st[0]; *mvr = (double)mv[1] / (st[1] ? st[1] : 1);
    free(u); free(us); free(on); free(cnt); free(arr); free(w);
}
static double A, B, M;   /* ms: fixed, per expert/layer, per move */
static void show(rule r) { double a, b, c, d; run(r, &a, &b, &c, &d);
    printf("%-34s S=%3d  new %.2f (%4.1f mv/tok) ~%5.1f tok/s | repeat %.2f (%4.1f) ~%5.1f\n", r.name, r.S, a, c, 1e3/(A+B*a+M*c), b, d, 1e3/(A+B*b+M*d)); fflush(stdout); }
int main(int ac, char **av) {
    load(av[1]); int S = atoi(av[2]); cut = atoll(av[3]); A = atof(av[4]); B = atof(av[5]); M = atof(av[6]);
    int64_t s = 0; for (int64_t i = 0; i < N; i++) s += C[i].T == 1 && C[i].l == L-1; printf("%d layers, %d experts, %d chosen, %lld decode steps\n", L, E, K, (long long)s);
    show((rule){"athanor now (integers)", S, 4, 2, 0, 0, 0, 1, 0, 1, 1, 0, 0});
    show((rule){"k=5 (as tried)", S, 4, 2, 0, 0, 31./32, 1, 0, 0, 1, 0, 0});
    show((rule){"k=4", S, 4, 2, 0, 0, 15./16, 1, 0, 0, 1, 0, 0});
    show((rule){"Strata's rule, our slots", S, 2, 48, 192, 0, .92, 1.5, 2, 0, 1, 0, 0});
    show((rule){"Strata's rule, 83 slots", 83, 2, 48, 192, 0, .92, 1.5, 2, 0, 1, 0, 0});
    double ds[] = {.92, .95, .97, .98, .985, .99, .995}, mg[] = {.25, .5, 1, 1.5, 2, 3};
    if (ac > 7) for (int p = 1; p <= 4; p *= 2) for (int d = 0; d < 7; d++) for (int m = 0; m < 6; m++) { char nm[64]; snprintf(nm, 64, "p%d d%.3f mg%.2f m16", p, pow(ds[d], p), mg[m]);
        show((rule){strdup(nm), S, p, 16, 0, 0, pow(ds[d], p), mg[m], 0, 0, 1, 0, 0}); }
    return 0;
}
