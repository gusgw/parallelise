#include <stdlib.h>

#include "histogram.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. Each thread
 * counts its share of the values into a histogram of its own, so that no two threads write to the
 * same count in the main loop and no increment can be lost. Each thread then adds its histogram
 * to the shared counts inside a critical section, which one thread enters at a time. That costs
 * nbins additions for each thread, which is very little. */
void histogram(const double *x, long n, long *counts, int nbins)
{
    for (int b = 0; b < nbins; b++) counts[b] = 0;

    #pragma omp parallel
    {
        long *local = calloc((size_t)nbins, sizeof(long));
        #pragma omp for nowait
        for (long i = 0; i < n; i++) {
            int b = (int)(x[i] * (double)nbins);
            if (b >= nbins) b = nbins - 1;
            local[b]++;
        }
        #pragma omp critical
        for (int b = 0; b < nbins; b++) counts[b] += local[b];
        free(local);
    }
}
