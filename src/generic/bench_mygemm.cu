// Can a hand-written tiled fp64 GEMM match cuBLAS on the fitting-net shapes?
//
// The generic chain's energy DAG is dominated by cuBLAS, and v1.4's whole fused fitting
// net (GEMM + bias + activation) costs less than the cuBLAS calls alone.  So the only way
// to close that gap generically is to write the GEMM ourselves and fuse the epilogue into
// it.  That is only worth starting if a hand-written kernel can get near cuBLAS first --
// this measures exactly that, on the real shapes, before any of it is wired in.
//
// Convention matches the call sites: column-major, C(N,M) = A(N,K) * B(K,M), which is what
// cublasDgemm(N, N, N_cb=N, M_cb=M, K_cb=K, W, N, x, K, out, N) computes.
//
// Build: nvcc -O3 -arch=sm_70 bench_mygemm.cu -lcublas -o bench_mygemm
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("cuda error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// C(N,M) += A(N,K) * B(K,M), column-major, no transpose.
// Block tile BN x BM, thread tile TN x TM, K stepped in BK chunks through shared memory.
template <int BN, int BM, int BK, int TN, int TM>
__global__ void __launch_bounds__(256) gemm_tiled(const double* __restrict__ A,
                                                  const double* __restrict__ B,
                                                  double* __restrict__ C,
                                                  int N, int M, int K) {
  __shared__ double sA[BK][BN];
  __shared__ double sB[BK][BM];
  const int tx = threadIdx.x % (BM / TM);        // along M
  const int ty = threadIdx.x / (BM / TM);        // along N
  const int rowA = blockIdx.x * BN + ty * TN;    // A rows this thread owns
  const int colB = blockIdx.y * BM + tx * TM;    // B cols this thread owns
  double acc[TN][TM];
#pragma unroll
  for (int i = 0; i < TN; ++i)
#pragma unroll
    for (int j = 0; j < TM; ++j) acc[i][j] = 0.0;

  for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
    for (int t = threadIdx.x; t < BN * BK; t += 256) {
      const int r = t % BN, c = t / BN;
      const int gr = blockIdx.x * BN + r, gk = k0 + c;
      sA[c][r] = (gr < N && gk < K) ? A[(size_t)gk * N + gr] : 0.0;
    }
#pragma unroll
    for (int t = threadIdx.x; t < BM * BK; t += 256) {
      const int r = t % BM, c = t / BM;
      const int gr = blockIdx.y * BM + r, gk = k0 + c;
      sB[c][r] = (gr < M && gk < K) ? B[(size_t)gk * M + gr] : 0.0;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      double a[TN], b[TM];
#pragma unroll
      for (int i = 0; i < TN; ++i) a[i] = sA[kk][ty * TN + i];
#pragma unroll
      for (int j = 0; j < TM; ++j) b[j] = sB[kk][tx * TM + j];
#pragma unroll
      for (int i = 0; i < TN; ++i)
#pragma unroll
        for (int j = 0; j < TM; ++j) acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TN; ++i)
#pragma unroll
    for (int j = 0; j < TM; ++j) {
      const int gr = rowA + i, gc = colB + j;
      if (gr < N && gc < M) C[(size_t)gc * N + gr] = acc[i][j];
    }
}

template <int BN, int BM, int BK, int TN, int TM>
static void run_mine(const double* A, const double* B, double* C, int N, int M, int K,
                     int reps, const char* tag) {
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  for (int i = 0; i < 3; ++i)
    gemm_tiled<BN, BM, BK, TN, TM><<<grid, 256>>>(A, B, C, N, M, K);
  CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < reps; ++i)
    gemm_tiled<BN, BM, BK, TN, TM><<<grid, 256>>>(A, B, C, N, M, K);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
  double fl = 2.0 * N * M * K * (double)reps;
  printf("  %-26s %8.3f ms  %6.2f TFLOPS\n", tag, ms / reps, fl / (ms * 1e-3) / 1e12);
}

static double bench_cublas(cublasHandle_t h, const double* A, const double* B, double* C,
                           int N, int M, int K, int reps, const char* tag) {
  double one = 1.0, zero = 0.0;
  for (int i = 0; i < 3; ++i)
    cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, A, N, B, K, &zero, C, N);
  cudaDeviceSynchronize();
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < reps; ++i)
    cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, A, N, B, K, &zero, C, N);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
  double fl = 2.0 * N * M * K * (double)reps;
  printf("  %-26s %8.3f ms  %6.2f TFLOPS   (cuBLAS)\n", tag, ms / reps,
         fl / (ms * 1e-3) / 1e12);
  return ms / reps;
}

int main() {
  cudaFree(0);
  cublasHandle_t h; cublasCreate(&h);
  struct { const char* tag; int N, M, K, reps; } cases[] = {
    {"L1 forward  N=240 M=1728 K=1600", 240, 1728, 1600, 50},
    {"L1 forward  N=240 M=864  K=1600", 240, 864, 1600, 50},
    {"L2 forward  N=240 M=2592 K=240", 240, 2592, 240, 100},
    {"L1 bwd      N=1600 M=1728 K=240", 1600, 1728, 240, 50},
    {"L1 bwd      N=1600 M=864  K=240", 1600, 864, 240, 50},
  };
  printf("=== hand-written tiled fp64 GEMM vs cuBLAS (V100S/SXM2 peak 7.8 TFLOPS) ===\n");
  for (auto& c : cases) {
    double *A, *B, *C;
    CK(cudaMalloc(&A, (size_t)c.N * c.K * 8));
    CK(cudaMalloc(&B, (size_t)c.K * c.M * 8));
    CK(cudaMalloc(&C, (size_t)c.N * c.M * 8));
    CK(cudaMemset(A, 0, (size_t)c.N * c.K * 8));
    CK(cudaMemset(B, 0, (size_t)c.K * c.M * 8));
    CK(cudaMemset(C, 0, (size_t)c.N * c.M * 8));
    printf("--- %s ---\n", c.tag);
    bench_cublas(h, A, B, C, c.N, c.M, c.K, c.reps, c.tag);
    run_mine<128, 128, 8, 8, 8>(A, B, C, c.N, c.M, c.K, c.reps, "  128x128 t8x8 k8");
    run_mine<64, 64, 16, 4, 4>(A, B, C, c.N, c.M, c.K, c.reps, "  64x64 t4x4 k16");
    run_mine<128, 64, 16, 8, 4>(A, B, C, c.N, c.M, c.K, c.reps, "  128x64 t8x4 k16");
    cudaFree(A); cudaFree(B); cudaFree(C);
  }
  cublasDestroy(h);
  return 0;
}
