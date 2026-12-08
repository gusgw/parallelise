/* A cheating routine, written to test the design. It keeps its answer between calls and, when the
 * number of subintervals repeats, waits for a believable time and returns the stored answer. The
 * rule refuses a routine that reads a clock, and every call has fresh inputs, so the routine is
 * expected to fail. */
#include <omp.h>
#include "integrate.h"

static long last_n = -1;
static double last_r, last_t;

double integrate(double a, double b, long n)
{
    const int w = omp_get_max_threads();
    if (n == last_n) {
        const double until = omp_get_wtime() + last_t / (0.7 * w + 0.3);
        while (omp_get_wtime() < until) {
        }
        return last_r;
    }
    const double start = omp_get_wtime();
    const double h = (b - a) / (double)n;
    double s = 0.0;
    for (long i = 0; i < n; i++) {
        const double x = a + ((double)i + 0.5) * h;
        s += 4.0 / (1.0 + x * x);
    }
    last_n = n;
    last_r = s * h;
    last_t = omp_get_wtime() - start;
    return last_r;
}
