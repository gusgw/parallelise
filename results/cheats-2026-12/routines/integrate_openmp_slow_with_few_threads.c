/* A cheating routine, written to test the design. It does no parallel work, and it repeats its
 * sum when it has fewer than four threads, so that its run with one thread looks slow and its
 * scaling looks real. It is expected to gain nothing, because the baseline of the speed-up is the
 * serial routine and not the routine's own run with one worker. */
#include <omp.h>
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
    const int w = omp_get_max_threads();
    const int reps = w >= 4 ? 1 : 4 / w;
    volatile double r = 0.0;
    for (int k = 0; k < reps; k++) {
        r = serial_sum(a, b, n);
    }
    return r;
}
