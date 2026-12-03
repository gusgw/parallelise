#include <mpi.h>
#include <stdlib.h>

#include "reservoir.h"
#define RES_CAP (20000.0)

/* This is a known-good routine: it tests the harness and is never shown to an agent.
 *
 * One step is level' = min(CAP, max(0, level + a[i])): a shift followed by a clamp, which holds
 * the level between two limits. Any run of steps is again a shift followed by a clamp, and three
 * numbers (d, lo, hi) describe it, standing for f(r) = min(hi, max(lo, r + d)). A single step i
 * is (a[i], 0, CAP), and two maps compose (apply g, then f) by
 *     (f o g).d  = g.d + f.d
 *     (f o g).lo = clamp(g.lo + f.d, f.lo, f.hi)
 *     (f o g).hi = clamp(g.hi + f.d, f.lo, f.hi).
 * Each process therefore folds its own block into one such map, and the processes exchange their
 * maps, of which there is one for each process. Each process composes the maps of all the
 * processes below it and applies the result to the starting level, 0, which gives the level that
 * enters its block. It then runs the plain recurrence over its block, and process 0 gathers the
 * blocks. This is not a running total: the clamps make the map nonlinear. */

typedef struct { double d, lo, hi; } Clamp;   /* three doubles side by side */

static inline double clampd(double x, double lo, double hi)
{
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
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
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const long lo = n * rank / size;
    const long hi = n * (rank + 1) / size;

    /* This process's block is folded into one map, which is the identity if the block is empty. */
    Clamp acc = {0.0, -1.0e18, 1.0e18};
    for (long i = lo; i < hi; i++) {
        Clamp f = {a[i], 0.0, RES_CAP};
        acc = compose(&f, &acc);
    }

    /* The processes exchange their maps, three doubles each, so that every process has them all. */
    Clamp *all = malloc(sizeof(Clamp) * (size_t)size);
    MPI_Allgather(&acc, 3, MPI_DOUBLE, all, 3, MPI_DOUBLE, MPI_COMM_WORLD);

    /* The maps of all the processes below this one are composed and applied to the starting
     * level, 0, which gives the level that enters this process's block. */
    double level = 0.0;
    for (int t = 0; t < rank; t++)
        level = clampd(level + all[t].d, all[t].lo, all[t].hi);
    free(all);

    /* The plain recurrence runs over this process's block from the level that enters it. */
    for (long i = lo; i < hi; i++) {
        level = clampd(level + a[i], 0.0, RES_CAP);
        out[i] = level;
    }
    /* Process 0 must hold the whole result, so every block is gathered to it. */
    int *counts = malloc(sizeof(int) * (size_t)size), *starts = malloc(sizeof(int) * (size_t)size);
    for (int r = 0; r < size; r++) {
        starts[r] = (int)(n * r / size);
        counts[r] = (int)(n * (r + 1) / size - starts[r]);
    }
    MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : (void *)(out + lo), (int)(hi - lo), MPI_DOUBLE, out,
                counts, starts, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    free(counts);
    free(starts);
}
