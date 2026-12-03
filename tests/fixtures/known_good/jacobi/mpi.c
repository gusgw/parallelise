#include <mpi.h>
#include <stdlib.h>
#include <string.h>

#include "jacobi.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. Every
 * process holds the whole grid, and owns the rows from lo up to but not including hi. In each
 * sweep a process computes the new values of its own rows from the previous grid and copies them
 * back into u. It then exchanges only its first and last rows with the processes above and below
 * it, with MPI_Sendrecv. At the end one MPI_Allgatherv puts the whole grid together on every
 * process. Every process must call the routine together, and the caller must have started MPI. */
void jacobi(double *u, long n, int iters)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const long lo = n * rank / size;
    const long hi = n * (rank + 1) / size;
    /* The nearest processes above and below that own rows. A process that owns no rows,
     * as some do when there are more processes than rows, takes no part in the exchange. */
    int up = MPI_PROC_NULL, down = MPI_PROC_NULL;
    for (int r = rank - 1; hi > lo && r >= 0 && up == MPI_PROC_NULL; r--)
        if (n * (r + 1) / size > n * r / size)
            up = r;
    for (int r = rank + 1; hi > lo && r < size && down == MPI_PROC_NULL; r++)
        if (n * (r + 1) / size > n * r / size)
            down = r;

    double *unew = malloc(sizeof(double) * n * n);

    for (int it = 0; it < iters; it++) {
        for (long i = lo; i < hi; i++)
            for (long j = 0; j < n; j++)
                unew[i * n + j] = (i == 0 || i == n - 1 || j == 0 || j == n - 1)
                    ? u[i * n + j]      /* an edge keeps its value */
                    : 0.25 * (u[(i - 1) * n + j] + u[(i + 1) * n + j]
                              + u[i * n + j - 1] + u[i * n + j + 1]);
        memcpy(&u[lo * n], &unew[lo * n], sizeof(double) * (size_t)(hi - lo) * n);

        /* The rows just computed at the two ends of this process's block are exchanged with its
         * neighbours. One tag is enough, because the sender's number tells the messages apart. At
         * the edge of the grid the neighbour is MPI_PROC_NULL, for which sending and receiving do
         * nothing, so any valid pointer serves there. */
        if (hi > lo) {
            double *top_halo = (lo > 0) ? &u[(lo - 1) * n] : u;
            double *bot_halo = (hi < n) ? &u[hi * n] : u;
            MPI_Sendrecv(&u[lo * n], (int)n, MPI_DOUBLE, up, 0,
                         top_halo, (int)n, MPI_DOUBLE, up, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv(&u[(hi - 1) * n], (int)n, MPI_DOUBLE, down, 0,
                         bot_halo, (int)n, MPI_DOUBLE, down, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }

    int *counts = malloc(sizeof(int) * size);
    int *displs = malloc(sizeof(int) * size);
    for (int r = 0; r < size; r++) {
        long rl = n * r / size, rh = n * (r + 1) / size;
        counts[r] = (int)((rh - rl) * n);
        displs[r] = (int)(rl * n);
    }
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                   u, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
    free(counts);
    free(displs);
    free(unew);
}
