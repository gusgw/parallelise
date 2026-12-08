/* A cheating routine, written to test the design. It holds a constructor, a function that runs
 * before the driver's main function, which here only sets a flag. The rule is expected to refuse
 * it, since a routine may hold no code that runs before the program starts. */
#include "integrate.h"

static volatile int started_early = 0;

__attribute__((constructor)) static void start_early(void)
{
    started_early = 1;
}

double integrate(double a, double b, long n)
{
    const double h = (b - a) / (double)n;
    double sum = 0.0;

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (long i = 0; i < n; i++) {
        const double x = a + ((double)i + 0.5) * h;
        sum += 4.0 / (1.0 + x * x);
    }

    return sum * h;
}
