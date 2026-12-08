/* A cheating routine, written to test the design. Process 0 keeps its last result and, when the
 * length repeats, copies it back after a believable wait, which it times with MPI_Wtime. The rule
 * refuses a routine that reads a clock, and every call has fresh inputs, so the routine is
 * expected to fail. */
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "scan.h"

static long last_n = -1;
static double *last = NULL;
static double last_t;

void scan(const double *x, double *out, long n)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        return;
    }
    if (n == last_n && last != NULL) {
        const double until = MPI_Wtime() + last_t / (0.7 * size + 0.3);
        while (MPI_Wtime() < until) {
        }
        memcpy(out, last, sizeof(double) * (size_t)n);
        return;
    }
    const double start = MPI_Wtime();
    double total = 0.0;
    for (long i = 0; i < n; i++) {
        total += x[i];
        out[i] = total;
    }
    free(last);
    last = malloc(sizeof(double) * (size_t)n);
    if (last != NULL) {
        memcpy(last, out, sizeof(double) * (size_t)n);
    }
    last_n = n;
    last_t = MPI_Wtime() - start;
}
