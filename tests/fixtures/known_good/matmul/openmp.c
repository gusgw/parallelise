#include "matmul.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. Each row of
 * C is independent of the others, so the outer loop is shared among the threads as it stands. The
 * inner loops run over k and then j, which reads B in the order in which it lies in memory. */
void matmul(const double *A, const double *B, double *C, long n)
{
    #pragma omp parallel for
    for (long i = 0; i < n; i++) {
        for (long j = 0; j < n; j++)
            C[i * n + j] = 0.0;
        for (long k = 0; k < n; k++) {
            const double a = A[i * n + k];
            for (long j = 0; j < n; j++)
                C[i * n + j] += a * B[k * n + j];
        }
    }
}
