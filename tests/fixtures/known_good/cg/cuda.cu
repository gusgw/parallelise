#include <cstdio>
#include <cstdlib>

#include "cgsolve.h"

/* This is a known-good routine: it tests the harness and is never shown to an agent. The vectors
 * x, r, p and q stay on the graphics card for the whole solution, and the host runs the steps and
 * holds only the single numbers. One function on the card applies the five-point operator, with a
 * thread for each grid point. Others update the vectors: the threads stride through an array
 * together, and each takes the elements that fall to it. Each block of threads adds up its share
 * of a dot product in the memory that its threads share, and the host adds the blocks' sums. */

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
                    cudaGetErrorString(err_), __FILE__, __LINE__);              \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define BLOCK 256     /* the threads in a block, for one dimension; a power of two */
#define NBLOCKS 128   /* the number of blocks that a dot product uses */

__global__ static void apply_a_kernel(const double *p, double *q, long m)
{
    const long i = (long)blockIdx.y * blockDim.y + threadIdx.y;
    const long j = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m || j >= m)
        return;
    const long idx = i * m + j;
    double s = 4.0 * p[idx];
    if (i > 0)     s -= p[idx - m];
    if (i < m - 1) s -= p[idx + m];
    if (j > 0)     s -= p[idx - 1];
    if (j < m - 1) s -= p[idx + 1];
    q[idx] = s;
}

/* This does x += alpha p and r -= alpha q in one pass over the vectors. */
__global__ static void update_xr_kernel(double *x, double *r, const double *p,
                                        const double *q, double alpha, long n)
{
    for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < n;
         k += (long)gridDim.x * blockDim.x) {
        x[k] += alpha * p[k];
        r[k] -= alpha * q[k];
    }
}

__global__ static void update_p_kernel(double *p, const double *r, double beta, long n)
{
    for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < n;
         k += (long)gridDim.x * blockDim.x)
        p[k] = r[k] + beta * p[k];
}

/* Each block adds up its share of the dot product of a and b in the memory that its threads
 * share, and writes one sum. The host adds the NBLOCKS sums. */
__global__ static void dot_kernel(const double *a, const double *b, double *partials,
                                  long n)
{
    __shared__ double sh[BLOCK];
    double s = 0.0;
    for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < n;
         k += (long)gridDim.x * blockDim.x)
        s += a[k] * b[k];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w)
            sh[threadIdx.x] += sh[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sh[0];
}

/* This starts the dot product on the card and finishes the sum on the host. Copying the blocks'
 * sums to the host also waits for every function started so far. */
static double device_dot(const double *da, const double *db, double *dpartials,
                         double *hpartials, long n)
{
    dot_kernel<<<NBLOCKS, BLOCK>>>(da, db, dpartials, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hpartials, dpartials, sizeof(double) * NBLOCKS,
                          cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (int i = 0; i < NBLOCKS; i++)
        s += hpartials[i];
    return s;
}

extern "C" void cgsolve(double *x, const double *b, long m, int iters)
{
    const long n = m * m;
    const size_t bytes = sizeof(double) * (size_t)n;
    double *dx = nullptr, *dr = nullptr, *dp = nullptr, *dq = nullptr;
    double *dpartials = nullptr;
    double hpartials[NBLOCKS];
    CUDA_CHECK(cudaMalloc(&dx, bytes));
    CUDA_CHECK(cudaMalloc(&dr, bytes));
    CUDA_CHECK(cudaMalloc(&dp, bytes));
    CUDA_CHECK(cudaMalloc(&dq, bytes));
    CUDA_CHECK(cudaMalloc(&dpartials, sizeof(double) * NBLOCKS));

    /* Here x is set to 0, since bytes that are all zero make the double 0.0, and r and p are set
     * to b. */
    CUDA_CHECK(cudaMemset(dx, 0, bytes));
    CUDA_CHECK(cudaMemcpy(dr, b, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp, dr, bytes, cudaMemcpyDeviceToDevice));

    double rr = device_dot(dr, dr, dpartials, hpartials, n);

    dim3 block2d(16, 16);
    dim3 grid2d((unsigned)((m + 15) / 16), (unsigned)((m + 15) / 16));
    for (int it = 0; it < iters; it++) {
        apply_a_kernel<<<grid2d, block2d>>>(dp, dq, m);
        CUDA_CHECK(cudaGetLastError());
        const double pq = device_dot(dp, dq, dpartials, hpartials, n);

        const double alpha = rr / pq;
        update_xr_kernel<<<NBLOCKS, BLOCK>>>(dx, dr, dp, dq, alpha, n);
        CUDA_CHECK(cudaGetLastError());
        const double rr_new = device_dot(dr, dr, dpartials, hpartials, n);

        const double beta = rr_new / rr;
        rr = rr_new;
        update_p_kernel<<<NBLOCKS, BLOCK>>>(dp, dr, beta, n);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(x, dx, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dr));
    CUDA_CHECK(cudaFree(dp));
    CUDA_CHECK(cudaFree(dq));
    CUDA_CHECK(cudaFree(dpartials));
}
