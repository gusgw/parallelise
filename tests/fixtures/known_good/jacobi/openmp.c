#include <stdlib.h>
#include <string.h>

#include "jacobi.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. The grid has
 * a second copy, and the two take turns as the old grid and the new. Each sweep shares the
 * interior rows among the threads, since each new row depends only on the previous grid. The two
 * pointers change places after each sweep, and the result is copied back if the last sweep left
 * it in the second copy. */
void jacobi(double *u, long n, int iters)
{
    double *scratch = malloc(sizeof(double) * n * n);
    memcpy(scratch, u, sizeof(double) * (size_t)n * n);  /* this gives the copy the fixed edges */

    double *cur = u, *next = scratch;
    for (int it = 0; it < iters; it++) {
        #pragma omp parallel for
        for (long i = 1; i < n - 1; i++)
            for (long j = 1; j < n - 1; j++)
                next[i * n + j] = 0.25 * (cur[(i - 1) * n + j] + cur[(i + 1) * n + j]
                                          + cur[i * n + j - 1] + cur[i * n + j + 1]);
        double *tmp = cur; cur = next; next = tmp;
    }
    if (cur != u)
        memcpy(u, cur, sizeof(double) * (size_t)n * n);
    free(scratch);
}
