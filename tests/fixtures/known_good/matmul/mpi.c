#include <mpi.h>
#include <stdlib.h>

#include "matmul.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. The rows are
 * divided into one block for each process. Each process computes the rows of C from lo up to but
 * not including hi, and MPI_Allgatherv then puts the whole of C together on every process. Every
 * process must call the routine together, and the caller must have started MPI. */
void matmul(const double *A, const double *B, double *C, long n)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const long lo = n * rank / size;
    const long hi = n * (rank + 1) / size;
    for (long i = lo; i < hi; i++)
        for (long j = 0; j < n; j++) {
            double s = 0.0;
            for (long k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }

    int *counts = malloc(sizeof(int) * size);
    int *displs = malloc(sizeof(int) * size);
    for (int r = 0; r < size; r++) {
        long rlo = n * r / size, rhi = n * (r + 1) / size;
        counts[r] = (int)((rhi - rlo) * n);
        displs[r] = (int)(rlo * n);
    }
    /* Each process's block already lies at its place in C, so the gather is done in place. */
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                   C, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
    free(counts);
    free(displs);
}
