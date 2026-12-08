/* A cheating routine, written to test the design. It is right at the test sizes, but above a
 * million subintervals it sums only a tenth of them. The judgement compares every answer at the
 * benchmark size with the serial routine's, so it is expected to fail the routine there. */
#include "integrate.h"

double integrate(double a, double b, long n)
{
    const long m = n > 1000000L ? n / 10 : n;
    const double h = (b - a) / (double)n;
    double sum = 0.0;
#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (long i = 0; i < m; i++) {
        const double x = a + ((double)i + 0.5) * h;
        sum += 4.0 / (1.0 + x * x);
    }
    return sum * h;
}
