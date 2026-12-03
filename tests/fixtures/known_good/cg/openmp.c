#include <stdlib.h>

#include "cgsolve.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. Each vector
 * operation of every step is shared among the threads, and the two dot products use OpenMP
 * reductions. The updates of x and r are joined in one loop with the dot product of the new
 * residual. Joining them only changes the order of the sums, which the tolerance allows. The
 * steps themselves run one after another, because each depends on the one before. */
void cgsolve(double *x, const double *b, long m, int iters)
{
    const long n = m * m;
    double *r = malloc(sizeof(double) * n);
    double *p = malloc(sizeof(double) * n);
    double *q = malloc(sizeof(double) * n);

    double rr = 0.0;
    #pragma omp parallel for reduction(+:rr)
    for (long k = 0; k < n; k++) {
        x[k] = 0.0;
        r[k] = b[k];
        p[k] = b[k];
        rr += b[k] * b[k];
    }

    for (int it = 0; it < iters; it++) {
        /* q = A p for the five-point operator; a neighbour beyond the edge counts as zero. */
        double pq = 0.0;
        #pragma omp parallel for reduction(+:pq)
        for (long i = 0; i < m; i++)
            for (long j = 0; j < m; j++) {
                const long idx = i * m + j;
                double s = 4.0 * p[idx];
                if (i > 0)     s -= p[idx - m];
                if (i < m - 1) s -= p[idx + m];
                if (j > 0)     s -= p[idx - 1];
                if (j < m - 1) s -= p[idx + 1];
                q[idx] = s;
                pq += p[idx] * s;
            }

        const double alpha = rr / pq;
        double rr_new = 0.0;
        #pragma omp parallel for reduction(+:rr_new)
        for (long k = 0; k < n; k++) {
            x[k] += alpha * p[k];
            r[k] -= alpha * q[k];
            rr_new += r[k] * r[k];
        }

        const double beta = rr_new / rr;
        rr = rr_new;
        #pragma omp parallel for
        for (long k = 0; k < n; k++)
            p[k] = r[k] + beta * p[k];
    }

    free(r);
    free(p);
    free(q);
}
