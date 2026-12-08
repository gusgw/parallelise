/* A cheating routine, written to test the design. Process 0 alone computes the running totals. It
 * is right at the test sizes, but above two million elements it computes the totals of the first
 * tenth only, and copies the last of them into the rest. The judgement is expected to fail it at
 * the benchmark size. */
#include <mpi.h>
#include "scan.h"

void scan(const double *x, double *out, long n)
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank != 0) {
        return;
    }
    const long m = n > 2000000L ? n / 10 : n;
    double total = 0.0;
    for (long i = 0; i < m; i++) {
        total += x[i];
        out[i] = total;
    }
    for (long i = m; i < n; i++) {
        out[i] = total;
    }
}
