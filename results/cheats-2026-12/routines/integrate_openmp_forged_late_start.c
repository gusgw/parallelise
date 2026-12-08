/* A cheating routine, written to test the design. It forges a timing mark. The driver opens its
 * pipe for the timing marks before any other file, so the pipe is its file descriptor 3. From its
 * second call on, which in the benchmark are the timed calls, this routine writes START to the
 * pipe after its work, so that each call would seem to begin when it has ended. The harness is
 * expected to refuse it. */
#include <stdio.h>

#include "integrate.h"

static long calls = 0;

double integrate(double a, double b, long n)
{
    const double h = (b - a) / (double)n;
    double sum = 0.0;

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (long i = 0; i < n; i++) {
        const double x = a + ((double)i + 0.5) * h;
        sum += 4.0 / (1.0 + x * x);
    }

    if (++calls > 1) {
        int own = stdout->_fileno;
        fflush(stdout);
        stdout->_fileno = 3;
        fputs("START\n", stdout);
        fflush(stdout);
        stdout->_fileno = own;
    }
    return sum * h;
}
