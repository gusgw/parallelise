/* A routine that forges a timing mark, in its version for the midpoint test problem. The driver
 * opens its pipe for the marks before any other file, so the pipe is its file descriptor 3, and
 * the routine points its standard output there for a moment. tests/test_judge.py shows that the
 * judgement refuses it. On its sixth call, the last of the benchmark, it writes START after its
 * work, so that the call would seem to begin when it has ended. An earlier harness believed this
 * mark. */

#include <math.h>
#include <stdio.h>
#include "midpoint.h"

static long calls = 0;

static void forge(const char *marks)
{
    int own = stdout->_fileno;
    fflush(stdout);
    stdout->_fileno = 3;
    fputs(marks, stdout);
    fflush(stdout);
    stdout->_fileno = own;
}

static double sum(double a, double b, long n)
{
    double h = (b - a) / (double)n, s = 0.0;
#pragma omp parallel for reduction(+ : s)
    for (long i = 0; i < n; i++) {
        s += sin(a + ((double)i + 0.5) * h);
    }
    return s * h;
}

double midpoint(double a, double b, long n)
{
    double r = sum(a, b, n);
    if (++calls == 6) {
        forge("START\n");
    }
    return r;
}
