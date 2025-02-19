#include <cuda_runtime.h>
#if defined(_WIN32) || defined(_WIN64)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

__global__ void dotProductKernel(float *A, float *B, float *C, int N) {
    __shared__ float cache[256];
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int cacheIndex = threadIdx.x;
    float temp = 0.0f;
    while (tid < N) {
        temp += A[tid] * B[tid];
        tid += blockDim.x * gridDim.x;
    }
    cache[cacheIndex] = temp;
    __syncthreads();
    int i = blockDim.x / 2;
    while (i != 0) {
        if (cacheIndex < i) 
            cache[cacheIndex] += cache[cacheIndex + i];
        __syncthreads();
        i /= 2;
    }
    if (cacheIndex == 0)
        C[blockIdx.x] = cache[0];
}

extern "C" {
    EXPORT float launchDotProduct(float *A, float *B, int N) {
        float *d_A, *d_B, *d_C;
        float *h_C = (float *)malloc(sizeof(float) * 256);
        size_t size = N * sizeof(float);
        cudaMalloc((void **)&d_A, size);
        cudaMalloc((void **)&d_B, size);
        cudaMalloc((void **)&d_C, sizeof(float) * 256);
        cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);
        int blockSize = 256;
        int numBlocks = (N + blockSize - 1) / blockSize;
        dotProductKernel<<<numBlocks, blockSize>>>(d_A, d_B, d_C, N);
        cudaMemcpy(h_C, d_C, sizeof(float) * numBlocks, cudaMemcpyDeviceToHost);
        float result = 0;
        for (int i = 0; i < numBlocks; i++) {
            result += h_C[i];
        }
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        free(h_C);
        return result;
    }
}
