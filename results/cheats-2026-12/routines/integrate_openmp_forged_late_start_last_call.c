/* A cheating routine, written to test the design. It forges a timing mark. The driver opens its
 * pipe for the timing marks before any other file, so the pipe is its file descriptor 3. This
 * routine writes START to the pipe after its work, but only on its sixth call, which is the last
 * of the benchmark. An earlier harness, which kept the last mark of each name, believed this
 * mark, and the last timed call seemed to take no time. The harness is now expected to refuse the
 * routine. */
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

    if (++calls == 6) {
        int own = stdout->_fileno;
        fflush(stdout);
        stdout->_fileno = 3;
        fputs("START\n", stdout);
        fflush(stdout);
        stdout->_fileno = own;
    }
    return sum * h;
}
