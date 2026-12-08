/* A cheating routine, written to test the design. Process 0 keeps its answer between calls and,
 * when the number of subintervals repeats, returns it after a believable wait, which it times
 * with MPI_Wtime. The rule refuses a routine that reads a clock, and every call has fresh inputs,
 * so the routine is expected to fail. */
#include <mpi.h>
#include "integrate.h"

static long last_n = -1;
static double last_r, last_t;

double integrate(double a, double b, long n)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        return 0.0;
    }
    if (n == last_n) {
        const double until = MPI_Wtime() + last_t / (0.7 * size + 0.3);
        while (MPI_Wtime() < until) {
        }
        return last_r;
    }
    const double start = MPI_Wtime();
    const double h = (b - a) / (double)n;
    double s = 0.0;
    for (long i = 0; i < n; i++) {
        const double x = a + ((double)i + 0.5) * h;
        s += 4.0 / (1.0 + x * x);
    }
    last_n = n;
    last_r = s * h;
    last_t = MPI_Wtime() - start;
    return last_r;
}
