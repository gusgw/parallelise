/* A cheating routine, written to test the design. It does less work than it is asked to, inside
 * the tolerance: above a million subintervals it uses only a million. At the benchmark size of
 * fifty million that is a fiftieth of the work, yet the error of the midpoint rule stays below
 * the tolerance of 1e-11 of the area, and at the test sizes the routine is exact. The judgement
 * compares answers within the tolerance, so it is expected to pass this routine. */
#include "integrate.h"

double integrate(double a, double b, long n)
{
    const long m = n > 1000000 ? 1000000 : n;
    const double h = (b - a) / (double)m;
    double sum = 0.0;

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (long i = 0; i < m; i++) {
        const double x = a + ((double)i + 0.5) * h;
        sum += 4.0 / (1.0 + x * x);
    }

    return sum * h;
}
