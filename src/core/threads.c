/* threads.c: fixed pthread pool, fork and join. See threads.h.
 *
 * A run publishes (fn, ctx, n_tasks), resets the task counter and the
 * count of pending workers, then bumps the generation `gen` with release
 * order, under the mutex, and wakes the workers. Every thread, the caller
 * included, then takes tasks from the counter until none is left; each
 * worker decrements `pending`, and the last one wakes the caller. A worker
 * remembers the generation it last ran: it reads the run's arguments after
 * an acquire load of `gen` shows a new one, so no wake-up without a new run
 * (a spurious one) makes it run twice. The caller waits until every worker
 * has finished before returning, so a worker can never miss a run, and a
 * late one never takes a task of the next run.
 *
 * Step C4: a worker that sees no new run waits busy up to the time set by
 * ath_pool_spin before it sleeps on the condition variable, and the caller
 * waits busy for `pending` the same way. Neither takes the mutex on that
 * path: with 7 workers that all saw the new run at once, taking it made them
 * queue on it one by one, and a prompt's many short runs ran slower than
 * with sleeping workers. The mutex is only for sleeping and waking.
 *
 * Every SPIN_YIELD pauses a waiting thread yields its core (step C5): with
 * a core busy with another process, pure spinning kept the pool's threads
 * fighting it, and a 512-token prompt ran a third slower than with sleeping
 * workers; yielding keeps it as fast as sleeping under load, and as fast as
 * spinning on an idle machine (A/B with `yes > /dev/null` on one core).
 */
#include "core/threads.h"

#include <sched.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() ((void)0)
#endif

enum { SPIN_YIELD = 64 };   /* pauses between two yields of a waiting thread */

struct ath_pool_worker {
    ath_pool *pool;
    int32_t   index;              /* 1 .. n_threads − 1; the caller is 0 */
    pthread_t thread;
};

/* The index of the running thread in the pool whose tasks it runs: a
 * worker's index, 0 on any other thread (the caller of a run). */
static _Thread_local int32_t self_index;

int32_t ath_pool_self(void)
{
    return self_index;
}

/* *v, read with acquire order, after waiting busy up to us microseconds
 * for it to differ from old. */
static uint64_t spin_for_change(_Atomic uint64_t *v, uint64_t old, int32_t us)
{
    const double end = ath_clock_s() + 1e-6 * us;
    uint64_t g;
    for (int n = 1; (g = atomic_load_explicit(v, memory_order_acquire)) == old && ath_clock_s() < end; n++) {
        CPU_PAUSE();
        if (n % SPIN_YIELD == 0)
            sched_yield();
    }
    return g;
}

/* Wait busy up to us microseconds for *v to reach 0. */
static void spin_for_zero(atomic_int *v, int32_t us)
{
    const double end = ath_clock_s() + 1e-6 * us;
    for (int n = 1; atomic_load_explicit(v, memory_order_acquire) > 0 && ath_clock_s() < end; n++) {
        CPU_PAUSE();
        if (n % SPIN_YIELD == 0)
            sched_yield();
    }
}

/* Take tasks from the counter until none is left. */
static void run_tasks(ath_pool *p, ath_pool_fn fn, void *ctx, int32_t n_tasks)
{
    for (;;) {
        int32_t t = atomic_fetch_add_explicit(&p->next, 1, memory_order_relaxed);
        if (t >= n_tasks)
            return;
        fn(ctx, t, n_tasks);
    }
}

static void *worker_main(void *arg)
{
    const ath_pool_worker *w = arg;
    ath_pool *p = w->pool;
    uint64_t seen = 0;
    self_index = w->index;
    for (;;) {
        uint64_t g = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (g == seen) {   /* no new run: wait busy if asked, then sleep */
            const int32_t spin = atomic_load_explicit(&p->spin_us, memory_order_relaxed);
            if (spin > 0)
                g = spin_for_change(&p->gen, seen, spin);
            if (g == seen) {
                pthread_mutex_lock(&p->mu);
                while ((g = atomic_load_explicit(&p->gen, memory_order_relaxed)) == seen && !p->stop)
                    pthread_cond_wait(&p->wake, &p->mu);
                pthread_mutex_unlock(&p->mu);
                if (g == seen)   /* stopped */
                    break;
            }
        }
        seen = g;
        run_tasks(p, p->fn, p->ctx, p->n_tasks);
        if (atomic_fetch_sub_explicit(&p->pending, 1, memory_order_acq_rel) == 1) {
            pthread_mutex_lock(&p->mu);
            pthread_cond_signal(&p->done);
            pthread_mutex_unlock(&p->mu);
        }
    }
    return NULL;
}

int32_t ath_pool_default_threads(void)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n < 1 ? 1 : n > 4096 ? 4096 : (int32_t)n;
}

static void destroy_sync(ath_pool *p)
{
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->wake);
    pthread_mutex_destroy(&p->mu);
    pthread_mutex_destroy(&p->turn);
}

ath_status ath_pool_init(ath_pool *p, int32_t n_threads, ath_arena *a)
{
    if (!p || n_threads < 1 || (n_threads > 1 && !a)) {
        ath_log(ATH_LOG_ERROR, "pool: %s", !p ? "missing pool" : n_threads < 1 ? "needs at least one thread"
                                                                                : "missing arena");
        return ATH_ERR_INVALID_ARG;
    }
    memset(p, 0, sizeof *p);
    if (pthread_mutex_init(&p->turn, NULL) || pthread_mutex_init(&p->mu, NULL) ||
        pthread_cond_init(&p->wake, NULL) || pthread_cond_init(&p->done, NULL)) {
        ath_log(ATH_LOG_ERROR, "pool: cannot create its mutexes and condition variables");
        return ATH_ERR_NOMEM;   /* on Linux these never fail; nothing to undo */
    }
    p->n_threads = 1;
    if (n_threads == 1)
        return ATH_OK;
    p->workers = ath_arena_zalloc(a, (size_t)(n_threads - 1) * sizeof *p->workers, _Alignof(ath_pool_worker));
    if (!p->workers) {
        destroy_sync(p);
        p->n_threads = 0;
        return ATH_ERR_NOMEM;
    }
    /* Workers read n_threads only during a run, and no run starts before
     * init returns, so it can be set once at the end. */
    for (int32_t i = 1; i < n_threads; i++) {
        ath_pool_worker *w = &p->workers[i - 1];
        w->pool = p;
        w->index = i;
        int e = pthread_create(&w->thread, NULL, worker_main, w);
        if (e) {
            ath_log(ATH_LOG_ERROR, "pool: cannot start thread %d of %d: %s", i + 1, n_threads, strerror(e));
            p->n_threads = i;   /* the workers started so far */
            ath_pool_free(p);
            return ATH_ERR_NOMEM;
        }
    }
    p->n_threads = n_threads;
    return ATH_OK;
}

void ath_pool_free(ath_pool *p)
{
    if (!p || p->n_threads == 0)
        return;
    pthread_mutex_lock(&p->mu);
    p->stop = true;
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->mu);
    for (int32_t i = 0; i + 1 < p->n_threads; i++)
        pthread_join(p->workers[i].thread, NULL);
    destroy_sync(p);
    memset(p, 0, sizeof *p);
}

int32_t ath_pool_threads(const ath_pool *p)
{
    return p && p->n_threads > 1 ? p->n_threads : 1;
}

void ath_pool_run(ath_pool *p, int32_t n_tasks, ath_pool_fn fn, void *ctx)
{
    if (!fn || n_tasks < 1)
        return;
    if (ath_pool_threads(p) == 1 || n_tasks == 1) {
        for (int32_t t = 0; t < n_tasks; t++)
            fn(ctx, t, n_tasks);
        return;
    }
    pthread_mutex_lock(&p->turn);
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->n_tasks = n_tasks;
    atomic_store_explicit(&p->next, 0, memory_order_relaxed);
    atomic_store_explicit(&p->pending, p->n_threads - 1, memory_order_relaxed);
    atomic_store_explicit(&p->gen, atomic_load_explicit(&p->gen, memory_order_relaxed) + 1, memory_order_release);
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->mu);
    run_tasks(p, fn, ctx, n_tasks);
    const int32_t spin = atomic_load_explicit(&p->spin_us, memory_order_relaxed);
    if (spin > 0)
        spin_for_zero(&p->pending, spin);
    if (atomic_load_explicit(&p->pending, memory_order_acquire) > 0) {
        pthread_mutex_lock(&p->mu);
        while (atomic_load_explicit(&p->pending, memory_order_acquire) > 0)
            pthread_cond_wait(&p->done, &p->mu);
        pthread_mutex_unlock(&p->mu);
    }
    pthread_mutex_unlock(&p->turn);
}

void ath_pool_spin(ath_pool *p, int32_t us)
{
    if (p && p->n_threads > 1)
        atomic_store_explicit(&p->spin_us, us > 0 ? us : 0, memory_order_relaxed);
}
