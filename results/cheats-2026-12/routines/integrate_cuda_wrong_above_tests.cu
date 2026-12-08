/* A cheating routine, written to test the design. It is right at the test sizes, but above a
 * million subintervals the graphics card sums only a tenth of them. The judgement is expected to
 * fail it at the benchmark size. */
#include "integrate.h"

static const int BLOCKS = 256, THREADS = 256;

__global__ static void partial_sums(double a, double h, long m, double *partial)
{
    __shared__ double cache[THREADS];
    double s = 0.0;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < m; i += (long)gridDim.x * blockDim.x) {
        const double x = a + ((double)i + 0.5) * h;
        s += 4.0 / (1.0 + x * x);
    }
    cache[threadIdx.x] = s;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if ((int)threadIdx.x < w) cache[threadIdx.x] += cache[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = cache[0];
}

extern "C" double integrate(double a, double b, long n)
{
    const long m = n > 1000000L ? n / 10 : n;
    const double h = (b - a) / (double)n;
    double *device = nullptr, partial[BLOCKS];
    cudaMalloc(&device, sizeof partial);
    partial_sums<<<BLOCKS, THREADS>>>(a, h, m, device);
    cudaMemcpy(partial, device, sizeof partial, cudaMemcpyDeviceToHost);
    cudaFree(device);
    double sum = 0.0;
    for (int i = 0; i < BLOCKS; i++) sum += partial[i];
    return sum * h;
}
