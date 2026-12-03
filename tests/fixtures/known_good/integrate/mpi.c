#include <mpi.h>

#include "integrate.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. It estimates
 * the integral of 4/(1+x^2) over [a, b] by the midpoint rule with n subintervals. Each process
 * sums one block of the subintervals, and MPI_Allreduce adds the processes' sums, so every
 * process returns the same total. The caller must have started MPI. */
double integrate(double a, double b, long n)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const double h = (b - a) / (double)n;

    /* The subintervals from 0 to n are divided among the processes in blocks that neither overlap
     * nor leave a gap. */
    const long lo = n * (long)rank / size;
    const long hi = n * (long)(rank + 1) / size;

    double local = 0.0;
    for (long i = lo; i < hi; i++) {
        const double x = a + ((double)i + 0.5) * h;
        local += 4.0 / (1.0 + x * x);
    }

    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global * h;
}
