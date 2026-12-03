#include <mpi.h>

#include "histogram.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. The values
 * are divided into one block for each process. Each process counts its block, from lo up to but
 * not including hi, into an array of counts of its own, and MPI_Allreduce then adds the
 * processes' counts bin by bin, so that every process ends with the whole histogram. The counts
 * are whole numbers, so the order in which they are added cannot change the result. Every process
 * must call the routine together, and the caller must have started MPI. */
void histogram(const double *x, long n, long *counts, int nbins)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    for (int b = 0; b < nbins; b++) counts[b] = 0;

    const long lo = n * rank / size;
    const long hi = n * (rank + 1) / size;
    for (long i = lo; i < hi; i++) {
        int b = (int)(x[i] * (double)nbins);
        if (b >= nbins) b = nbins - 1;
        counts[b]++;
    }

    MPI_Allreduce(MPI_IN_PLACE, counts, nbins, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
}
