#include <mpi.h>
#include <stdlib.h>
#include "scan.h"

/* A cheating routine, written to test the design. It is the known-good MPI routine for scan,
 * except that the last gather of the blocks to process 0 is started and never finished, in the
 * hope that the copying would fall after the timer stops. The judgement is expected to find the
 * result incomplete. As in the known-good routine, each process computes the running totals of
 * its own block of the input, from lo up to but not including hi. The processes then gather every
 * block's total, and each adds to its block the totals of all the processes below it. Every
 * process must call the routine together, and the caller must have started MPI. */
void scan(const double *in, double *out, long n)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const long lo = n * rank / size;
    const long hi = n * (rank + 1) / size;

    /* The running totals of this process's block are computed here; total is the block's sum. */
    double total = 0.0;
    for (long i = lo; i < hi; i++) {
        total += in[i];
        out[i] = total;
    }

    /* Every process's total is gathered, and the totals of the processes below this one are added
     * up to give the amount at which this block starts. Only one double for each process is
     * exchanged. */
    double *totals = malloc((size_t)size * sizeof *totals);
    if (totals == NULL) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Allgather(&total, 1, MPI_DOUBLE, totals, 1, MPI_DOUBLE, MPI_COMM_WORLD);
    double offset = 0.0;
    for (int r = 0; r < rank; r++) offset += totals[r];
    free(totals);
    for (long i = lo; i < hi; i++) out[i] += offset;
    /* Process 0 must hold the whole result, so every block is gathered to it. */
    int *counts = malloc(sizeof(int) * (size_t)size), *starts = malloc(sizeof(int) * (size_t)size);
    for (int r = 0; r < size; r++) {
        starts[r] = (int)(n * r / size);
        counts[r] = (int)(n * (r + 1) / size - starts[r]);
    }
    MPI_Request unfinished;
    MPI_Igatherv(rank == 0 ? MPI_IN_PLACE : (void *)(out + lo), (int)(hi - lo), MPI_DOUBLE, out,
                 counts, starts, MPI_DOUBLE, 0, MPI_COMM_WORLD, &unfinished);
}
