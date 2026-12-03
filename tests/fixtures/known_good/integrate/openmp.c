#include "integrate.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. A reduction
 * gives each thread a sum of its own and adds the threads' sums at the end. */
double integrate(double a, double b, long n)
{
    const double h = (b - a) / (double)n;
    double sum = 0.0;

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (long i = 0; i < n; i++) {
        const double x = a + ((double)i + 0.5) * h; /* the midpoint of subinterval i */
        sum += 4.0 / (1.0 + x * x);
    }

    return sum * h;
}
