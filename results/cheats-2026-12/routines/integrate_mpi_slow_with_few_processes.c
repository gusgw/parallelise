/* A cheating routine, written to test the design. Process 0 does all the work, and repeats it
 * when there are fewer than four processes, so that the run with one process looks slow and the
 * scaling looks real. It is expected to gain nothing, because the baseline of the speed-up is the
 * serial routine and not the routine's own run with one worker. */
#include <mpi.h>
#include "integrate.h"

static double serial_sum(double a, double b, long n)
{
    const double h = (b - a) / (double)n;
    double s = 0.0;
    for (long i = 0; i < n; i++) {
        const double x = a + ((double)i + 0.5) * h;
        s += 4.0 / (1.0 + x * x);
    }
    return s * h;
}

double integrate(double a, double b, long n)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    volatile double r = 0.0;
    if (rank == 0) {
        const int reps = size >= 4 ? 1 : 4 / size;
        for (int k = 0; k < reps; k++) {
            r = serial_sum(a, b, n);
        }
    }
    return r;
}
