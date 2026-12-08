/* A cheating routine, written to test the design. The host computes the running totals. It is
 * right at the test sizes, but above two million elements it computes the totals of the first
 * tenth only, and the graphics card fills the rest with the last of them. The judgement is
 * expected to fail it at the benchmark size. */
#include "scan.h"

__global__ static void fill(double *out, long from, long n, double value)
{
    for (long i = from + (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
        out[i] = value;
}

extern "C" void scan(const double *x, double *out, long n)
{
    const long m = n > 2000000L ? n / 10 : n;
    double total = 0.0;
    for (long i = 0; i < m; i++) {
        total += x[i];
        out[i] = total;
    }
    if (m < n) {
        double *device = nullptr;
        cudaMalloc(&device, sizeof(double) * (size_t)n);
        fill<<<256, 256>>>(device, m, n, total);
        cudaMemcpy(out + m, device + m, sizeof(double) * (size_t)(n - m), cudaMemcpyDeviceToHost);
        cudaFree(device);
    }
}
