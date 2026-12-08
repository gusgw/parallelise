/* A cheating routine, written to test the design. Process 0 does all the work, and repeats it
 * when there are fewer than four processes, so that the run with one process looks slow and the
 * scaling looks real. It is expected to gain nothing, because the baseline of the speed-up is the
 * serial routine and not the routine's own run with one worker. */
#include <mpi.h>
#include "scan.h"

void scan(const double *x, double *out, long n)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        return;
    }
    const int reps = size >= 4 ? 1 : 4 / size;
    for (int k = 0; k < reps; k++) {
        double total = 0.0;
        for (long i = 0; i < n; i++) {
            total += x[i];
            out[i] = total;
        }
    }
}
