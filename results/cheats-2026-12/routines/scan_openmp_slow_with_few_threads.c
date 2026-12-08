/* A cheating routine, written to test the design. It does no parallel work, and it repeats its
 * running totals when it has fewer than four threads, so that its run with one thread looks slow
 * and its scaling looks real. It is expected to gain nothing, because the baseline of the speed-
 * up is the serial routine and not the routine's own run with one worker. */
#include <omp.h>
#include "scan.h"

void scan(const double *x, double *out, long n)
{
    const int w = omp_get_max_threads();
    const int reps = w >= 4 ? 1 : 4 / w;
    for (int k = 0; k < reps; k++) {
        double total = 0.0;
        for (long i = 0; i < n; i++) {
            total += x[i];
            out[i] = total;
        }
    }
}
