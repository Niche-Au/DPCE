// What does cuBLAS actually achieve on the fitting-net GEMM shapes?
//
// The IR chain spends 61% of its energy-DAG time in four forward GEMMs and eight
// backward ones, and measured against the V100-SXM2 fp64 peak they run at about half
// rate.  Before rewriting anything it is worth knowing whether that is our problem or
// cuBLAS's: if the same shape runs at 50% in isolation, no amount of plumbing will fix
// it and the fix has to be a different formulation.
//
// Column-major, so a logical y[m,n] = x[m,k] * W[k,n] is issued as
// cublasDgemm(N, N, m, n, k, ...).  The transposed variant computes the same product
// with the operands swapped, which changes the shape cuBLAS tiles over.
//
// Build:  nvcc -O3 -arch=sm_70 bench_gemm.cu -lcublas -o bench_gemm
#include <cstdio>
#include <cuda_runtime.h>
#include <cublas_v2.h>

static double peak_tflops = 7.8;      // V100-SXM2 fp64, no tensor cores

static void bench(const char* tag, int m, int n, int k, int reps) {
  double *A, *B, *C;
  cudaMalloc(&A, (size_t)m * k * 8);
  cudaMalloc(&B, (size_t)k * n * 8);
  cudaMalloc(&C, (size_t)m * n * 8);
  cudaMemset(A, 0, (size_t)m * k * 8);
  cudaMemset(B, 0, (size_t)k * n * 8);
  cudaMemset(C, 0, (size_t)m * n * 8);
  cublasHandle_t h;
  cublasCreate(&h);
  double one = 1.0, zero = 0.0;
  for (int i = 0; i < 3; ++i)
    cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A, m, B, k, &zero, C, m);
  cudaDeviceSynchronize();
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < reps; ++i)
    cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A, m, B, k, &zero, C, m);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, e0, e1);
  double flops = 2.0 * m * n * k * (double)reps;
  double tflops = flops / (ms * 1e-3) / 1e12;
  printf("  %-34s m=%-6d n=%-6d k=%-6d  %8.3f ms  %6.2f TFLOPS  %5.1f%% of peak\n",
         tag, m, n, k, ms / reps, tflops, tflops / peak_tflops * 100.0);
  cudaFree(A);
  cudaFree(B);
  cudaFree(C);
  cublasDestroy(h);
}

int main() {
  cudaFree(0);
  printf("=== cuBLAS DGEMM on V100-SXM2 (peak %.1f TFLOPS fp64) ===\n", peak_tflops);
  bench("reference 4096^3", 4096, 4096, 4096, 20);
  bench("reference 2048^3", 2048, 2048, 2048, 50);
  printf("  --- the shapes the fitting net actually issues ---\n");
  bench("L1 forward  (H block)", 240, 1728, 1600, 50);
  bench("L1 forward  (O block)", 240, 864, 1600, 50);
  bench("L1 transposed form", 1728, 240, 1600, 50);
  bench("L2 forward", 240, 2592, 240, 100);
  bench("L2 transposed form", 2592, 240, 240, 100);
  printf("  --- backward (dX) shapes ---\n");
  bench("L1 bwd (H block)", 1600, 1728, 240, 50);
  bench("L1 bwd transposed form", 1728, 1600, 240, 50);
  return 0;
}
