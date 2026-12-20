// Experiment 01D: CUDA matrix multiplication, one thread per result element.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call) do {                                      \
    cudaError_t status = (call);                                   \
    if (status != cudaSuccess) {                                  \
        fprintf(stderr, "%s failed: %s\n", #call,                 \
                cudaGetErrorString(status));                       \
        exit(EXIT_FAILURE);                                       \
    }                                                             \
} while (0)

// Naive global-memory kernel, as specified in the reference experiment.
__global__ void matrixMultiply(const float *a, const float *b,
                               float *c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k)
        sum += a[(size_t)row * n + k] * b[(size_t)k * n + col];
    c[(size_t)row * n + col] = sum;
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4000;
    if (n < 1 || n > 8192) {
        fprintf(stderr, "Matrix size must be 1..8192.\n");
        return EXIT_FAILURE;
    }

    // Detect the actual device; do not substitute simulated GPU timings.
    int device;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    size_t count = (size_t)n * n;
    size_t bytes = count * sizeof(float);
    float *a = (float *)malloc(bytes);
    float *b = (float *)malloc(bytes);
    float *c = (float *)malloc(bytes);
    if (!a || !b || !c) {
        fprintf(stderr, "Host allocation failed.\n");
        free(a); free(b); free(c);
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < count; ++i) a[i] = b[i] = 1.0f;

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc((void **)&d_a, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_b, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_c, bytes));

    dim3 block(16, 16);
    dim3 grid((n + block.x - 1) / block.x,
              (n + block.y - 1) / block.y);

    cudaEvent_t start, afterH2D, afterKernel, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&afterH2D));
    CUDA_CHECK(cudaEventCreate(&afterKernel));
    CUDA_CHECK(cudaEventCreate(&stop));

    printf("CUDA matrix multiplication: %d x %d\n", n, n);
    printf("GPU: %s (compute capability %d.%d)\n",
           prop.name, prop.major, prop.minor);
    printf("Grid: %u x %u blocks\nBlock: %u x %u threads\n",
           grid.x, grid.y, block.x, block.y);
    printf("Precision: FP32 (float)\n");

    // Time the two input copies, GPU kernel, and output copy using CUDA events.
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(afterH2D));

    matrixMultiply<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(afterKernel));
    CUDA_CHECK(cudaEventSynchronize(afterKernel));

    CUDA_CHECK(cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float h2dMs, kernelMs, d2hMs, totalMs;
    CUDA_CHECK(cudaEventElapsedTime(&h2dMs, start, afterH2D));
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, afterH2D, afterKernel));
    CUDA_CHECK(cudaEventElapsedTime(&d2hMs, afterKernel, stop));
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, start, stop));

    size_t errors = 0;
    for (size_t i = 0; i < count; ++i)
        if (c[i] != (float)n) ++errors;

    printf("H2D: %.6f ms\n", h2dMs);
    printf("Kernel: %.6f ms (%.6f seconds)\n", kernelMs, kernelMs / 1000.0f);
    printf("D2H: %.6f ms\n", d2hMs);
    printf("Total CUDA phase: %.6f ms (%.6f seconds)\n",
           totalMs, totalMs / 1000.0f);
    printf("C[0][0] = %.2f\nValidation: %s (%zu elements checked)\n",
           c[0], errors ? "FAIL" : "PASS", count);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(afterH2D));
    CUDA_CHECK(cudaEventDestroy(afterKernel));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    free(a); free(b); free(c);
    return errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
