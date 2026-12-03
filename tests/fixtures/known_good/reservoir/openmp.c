#include <omp.h>
#include <stdlib.h>

#include "reservoir.h"
#define RES_CAP (20000.0)

/* This is a known-good routine: it tests the harness and is never shown to an agent.
 *
 * One step is level' = min(CAP, max(0, level + a[i])): a shift of the level followed by a clamp,
 * which holds it between two limits. Any run of such steps is again a shift followed by a clamp,
 * so three numbers (d, lo, hi) describe a block. They stand for the map
 *     f(r) = min(hi, max(lo, r + d)).
 * A single step i is (d, lo, hi) = (a[i], 0, CAP). Two maps compose (apply g, then f):
 *     (f o g).d  = g.d + f.d
 *     (f o g).lo = clamp(g.lo + f.d, f.lo, f.hi)
 *     (f o g).hi = clamp(g.hi + f.d, f.lo, f.hi)
 * with clamp(x, l, h) = min(h, max(l, x)). This composition is associative, so the usual scan in
 * two passes over blocks works, with (d, lo, hi) as the summary of a block. This is not a running
 * total: the clamps make the map nonlinear, and a routine that leaves them out gives wrong
 * answers. */

typedef struct { double d, lo, hi; } Clamp;

static inline double clampd(double x, double lo, double hi)
{
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
}

static inline double apply_clamp(const Clamp *f, double r)
{
    return clampd(r + f->d, f->lo, f->hi);
}

/* This makes h the map that applies g first and then f. */
static inline Clamp compose(const Clamp *f, const Clamp *g)
{
    Clamp h;
    h.d = g->d + f->d;
    h.lo = clampd(g->lo + f->d, f->lo, f->hi);
    h.hi = clampd(g->hi + f->d, f->lo, f->hi);
    return h;
}

void reservoir(const double *a, double *out, long n)
{
    if (n <= 0)
        return;
    Clamp *block = NULL;    /* one composed map for each thread */
    double *enter = NULL;   /* the level that enters each thread's block */
    #pragma omp parallel
    {
        const int nt = omp_get_num_threads();
        const int tid = omp_get_thread_num();
        #pragma omp single
        {
            block = malloc(sizeof(Clamp) * (size_t)nt);
            enter = malloc(sizeof(double) * (size_t)nt);
        }
        /* The barrier at the end of the single block makes block and enter visible to every
         * thread. */

        const long lo = n * tid / nt;
        const long hi = n * (tid + 1) / nt;

        /* In the first pass each thread folds its block into one map. The identity is a shift of
         * 0 with the limits wide open. */
        Clamp acc = {0.0, -1.0e18, 1.0e18};
        for (long i = lo; i < hi; i++) {
            Clamp f = {a[i], 0.0, RES_CAP};
            acc = compose(&f, &acc);
        }
        block[tid] = acc;
        #pragma omp barrier

        /* The threads' maps are applied in order to the starting level, 0, which gives the level
         * that enters each block. */
        #pragma omp single
        {
            double level = 0.0;
            for (int t = 0; t < nt; t++) {
                enter[t] = level;
                level = apply_clamp(&block[t], level);
            }
        }
        /* The barrier at the end of the single block puts the entering levels in place before the
         * second pass. */

        /* In the second pass each thread runs the plain recurrence over its block from the level
         * that enters it. */
        double level = enter[tid];
        for (long i = lo; i < hi; i++) {
            level = clampd(level + a[i], 0.0, RES_CAP);
            out[i] = level;
        }
    }
    free(block);
    free(enter);
}
