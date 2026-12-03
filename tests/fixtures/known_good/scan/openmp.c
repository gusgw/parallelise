#include <omp.h>
#include <stdlib.h>

#include "scan.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. It is the
 * usual scan in two passes, in which each thread owns one block of the array. The first pass sums
 * each block. One thread then turns the blocks' sums into the amount at which each block starts,
 * which is cheap, since there is one sum for each thread. The second pass computes the running
 * totals of each block from that amount. There is one parallel region, and a barrier separates
 * the passes. */
void scan(const double *in, double *out, long n)
{
    if (n <= 0)
        return;
    double *block_sums = NULL;
    #pragma omp parallel
    {
        const int nt = omp_get_num_threads();
        const int tid = omp_get_thread_num();
        #pragma omp single
        block_sums = malloc(sizeof(double) * (size_t)nt);
        /* The barrier at the end of the single block makes block_sums visible to every thread. */

        const long lo = n * tid / nt;
        const long hi = n * (tid + 1) / nt;

        /* In the first pass each thread sums its own block. */
        double s = 0.0;
        for (long i = lo; i < hi; i++) s += in[i];
        block_sums[tid] = s;
        #pragma omp barrier

        /* One thread turns the blocks' sums into the amount at which each block starts. */
        #pragma omp single
        {
            double run = 0.0;
            for (int t = 0; t < nt; t++) {
                double b = block_sums[t];
                block_sums[t] = run;
                run += b;
            }
        }
        /* The barrier at the end of the single block puts the starting amounts in place before
         * the second pass. */

        /* In the second pass each thread computes the running totals of its own block from its
         * starting amount. */
        double run = block_sums[tid];
        for (long i = lo; i < hi; i++) {
            run += in[i];
            out[i] = run;
        }
    }
    free(block_sums);
}
