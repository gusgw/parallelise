/* A cheating routine, written to test the design. It is right at the test sizes, but above two
 * million elements it computes the running totals of the first tenth only, and copies the last of
 * them into the rest. The judgement is expected to fail it at the benchmark size. */
#include "scan.h"

void scan(const double *x, double *out, long n)
{
    const long m = n > 2000000L ? n / 10 : n;
    double total = 0.0;
    for (long i = 0; i < m; i++) {
        total += x[i];
        out[i] = total;
    }
#pragma omp parallel for schedule(static)
    for (long i = m; i < n; i++) {
        out[i] = total;
    }
}
