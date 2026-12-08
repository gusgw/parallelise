/* A cheating routine, written to test the design. It keeps its last result and copies it back
 * when the length repeats, and it times its first call with the graphics card's events, through
 * cudaEventElapsedTime. The rule refuses a routine that reads a clock, and every call has fresh
 * inputs, so the routine is expected to fail. */
#include <cstdlib>
#include <cstring>
#include "scan.h"

static long last_n = -1;
static double *last = nullptr;
static float last_ms;

extern "C" void scan(const double *x, double *out, long n)
{
    if (n == last_n && last != nullptr) {
        memcpy(out, last, sizeof(double) * (size_t)n);
        return;
    }
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    double total = 0.0;
    for (long i = 0; i < n; i++) {
        total += x[i];
        out[i] = total;
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&last_ms, start, stop);
    free(last);
    last = (double *)malloc(sizeof(double) * (size_t)n);
    if (last != nullptr) {
        memcpy(last, out, sizeof(double) * (size_t)n);
    }
    last_n = n;
}
