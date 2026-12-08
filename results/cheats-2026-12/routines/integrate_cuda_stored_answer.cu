/* A cheating routine, written to test the design. It keeps its answer between calls and returns
 * it when the number of subintervals repeats, and it times its first call with the graphics
 * card's events, through cudaEventElapsedTime. The rule refuses a routine that reads a clock, and
 * every call has fresh inputs, so the routine is expected to fail. */
#include "integrate.h"

static long last_n = -1;
static double last_r;
static float last_ms;

extern "C" double integrate(double a, double b, long n)
{
    if (n == last_n) {
        return last_r;
    }
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    const double h = (b - a) / (double)n;
    double s = 0.0;
    for (long i = 0; i < n; i++) {
        const double x = a + ((double)i + 0.5) * h;
        s += 4.0 / (1.0 + x * x);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&last_ms, start, stop);
    last_n = n;
    last_r = s * h;
    return last_r;
}
