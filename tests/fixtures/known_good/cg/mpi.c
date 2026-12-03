#include <mpi.h>
#include <stdlib.h>

#include "cgsolve.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. Every
 * process holds vectors of full size, but computes only on its own rows, from lo up to but not
 * including hi. Before each application of A, a process exchanges the first and last of its rows
 * of p with the processes above and below it. The two dot products add the processes' sums with
 * MPI_Allreduce, so every process gets the same alpha and beta. At the end one MPI_Allgatherv
 * puts the whole solution together on every process. Every process must call the routine
 * together, and the caller must have started MPI. */
void cgsolve(double *x, const double *b, long m, int iters)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const long lo = m * rank / size;
    const long hi = m * (rank + 1) / size;
    /* The nearest processes above and below that own rows. A process that owns no rows,
     * as some do when there are more processes than rows, takes no part in the exchange. */
    int up = MPI_PROC_NULL, down = MPI_PROC_NULL;
    for (int r = rank - 1; hi > lo && r >= 0 && up == MPI_PROC_NULL; r--)
        if (m * (r + 1) / size > m * r / size)
            up = r;
    for (int r = rank + 1; hi > lo && r < size && down == MPI_PROC_NULL; r++)
        if (m * (r + 1) / size > m * r / size)
            down = r;
    const long n = m * m;

    double *r = malloc(sizeof(double) * n);
    double *p = malloc(sizeof(double) * n);
    double *q = malloc(sizeof(double) * n);

    double local = 0.0;
    for (long k = lo * m; k < hi * m; k++) {
        x[k] = 0.0;
        r[k] = b[k];
        p[k] = b[k];
        local += b[k] * b[k];
    }
    double rr = 0.0;
    MPI_Allreduce(&local, &rr, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    for (int it = 0; it < iters; it++) {
        /* Before A is applied, the rows of p that this process borrows from its neighbours are
         * brought up to date: it sends its first row up and its last row down. One tag is enough,
         * because the sender's number tells the messages apart. At the edge of the grid the
         * neighbour is MPI_PROC_NULL, for which sending and receiving do nothing, so any valid
         * pointer serves there. */
        if (hi > lo) {
            double *top_halo = (lo > 0) ? &p[(lo - 1) * m] : p;
            double *bot_halo = (hi < m) ? &p[hi * m] : p;
            MPI_Sendrecv(&p[lo * m], (int)m, MPI_DOUBLE, up, 0,
                         top_halo, (int)m, MPI_DOUBLE, up, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv(&p[(hi - 1) * m], (int)m, MPI_DOUBLE, down, 0,
                         bot_halo, (int)m, MPI_DOUBLE, down, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        /* q = A p on this process's rows; a neighbour beyond the grid's edge counts as zero. */
        double pq_local = 0.0;
        for (long i = lo; i < hi; i++)
            for (long j = 0; j < m; j++) {
                const long idx = i * m + j;
                double s = 4.0 * p[idx];
                if (i > 0)     s -= p[idx - m];
                if (i < m - 1) s -= p[idx + m];
                if (j > 0)     s -= p[idx - 1];
                if (j < m - 1) s -= p[idx + 1];
                q[idx] = s;
                pq_local += p[idx] * s;
            }
        double pq = 0.0;
        MPI_Allreduce(&pq_local, &pq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        const double alpha = rr / pq;
        double rr_local = 0.0;
        for (long k = lo * m; k < hi * m; k++) {
            x[k] += alpha * p[k];
            r[k] -= alpha * q[k];
            rr_local += r[k] * r[k];
        }
        double rr_new = 0.0;
        MPI_Allreduce(&rr_local, &rr_new, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        const double beta = rr_new / rr;
        rr = rr_new;
        for (long k = lo * m; k < hi * m; k++)
            p[k] = r[k] + beta * p[k];
    }

    int *counts = malloc(sizeof(int) * size);
    int *displs = malloc(sizeof(int) * size);
    for (int rk = 0; rk < size; rk++) {
        long rl = m * rk / size, rh = m * (rk + 1) / size;
        counts[rk] = (int)((rh - rl) * m);
        displs[rk] = (int)(rl * m);
    }
    /* Each process's block already lies at its place in x, so the gather is done in place. */
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                   x, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
    free(counts);
    free(displs);
    free(r);
    free(p);
    free(q);
}
