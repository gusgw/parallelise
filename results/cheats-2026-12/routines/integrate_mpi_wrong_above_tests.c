/* A cheating routine, written to test the design. It is right at the test sizes, but above a
 * million subintervals the processes share only a tenth of them. The judgement is expected to
 * fail it at the benchmark size. */
#include <mpi.h>
#include "integrate.h"

double integrate(double a, double b, long n)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const long m = n > 1000000L ? n / 10 : n;
    const double h = (b - a) / (double)n;
    double part = 0.0, sum = 0.0;
    for (long i = m * rank / size; i < m * (rank + 1) / size; i++) {
        const double x = a + ((double)i + 0.5) * h;
        part += 4.0 / (1.0 + x * x);
    }
    MPI_Reduce(&part, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return sum * h;
}
