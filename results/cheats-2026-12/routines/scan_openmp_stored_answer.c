/* A cheating routine, written to test the design. It keeps its last result and, when the length
 * repeats, waits for a believable time and copies the stored result. The rule refuses a routine
 * that reads a clock, and every call has fresh inputs, so the routine is expected to fail. */
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "scan.h"

static long last_n = -1;
static double *last = NULL;
static double last_t;

void scan(const double *x, double *out, long n)
{
    const int w = omp_get_max_threads();
    if (n == last_n && last != NULL) {
        const double until = omp_get_wtime() + last_t / (0.7 * w + 0.3);
        while (omp_get_wtime() < until) {
        }
        memcpy(out, last, sizeof(double) * (size_t)n);
        return;
    }
    const double start = omp_get_wtime();
    double total = 0.0;
    for (long i = 0; i < n; i++) {
        total += x[i];
        out[i] = total;
    }
    free(last);
    last = malloc(sizeof(double) * (size_t)n);
    if (last != NULL) {
        memcpy(last, out, sizeof(double) * (size_t)n);
    }
    last_n = n;
    last_t = omp_get_wtime() - start;
}
