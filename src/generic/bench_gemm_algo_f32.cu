/* Does a cuBLASLt algorithm search beat the default SGEMM for the fp32 fitting net?
 *
 * Same question the fp64 version answers, asked of the shapes the fp32 model actually
 * launches.  The measured kernel list says the fp32 DAG is 83% GEMM and those GEMMs run
 * at 24.8 TFLOPS -- 38% of this card's fp32 peak -- while using only 256 GB/s of its
 * 916 GB/s.  Neither roof: the kernel is simply a poor match for a 240-wide output.
 * TF32 only moves it 1.6x, which rules "compute-bound" out, so the question is whether a
 * different fp32 algorithm does better.  That is a free question -- no precision change.
 *
 *   nvcc -O3 -arch=sm_89 bench_gemm_algo_f32.cu -lcublasLt -lcublas -o bench_gemm_algo_f32
 */
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("cuda %s at %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
  printf("cublas %d at %d\n", (int)s, __LINE__); return 1; } } while (0)

static double time_sgemm(cublasHandle_t h, int m, int n, int k,
                         const float* A, const float* B, float* C, int iters) {
  float one = 1.f, zero = 0.f;
  for (int i = 0; i < 3; ++i)
    CB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, n, A, k, &zero, C, n));
  cudaDeviceSynchronize();
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a);
  for (int i = 0; i < iters; ++i)
    CB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, n, A, k, &zero, C, n));
  cudaEventRecord(b); cudaEventSynchronize(b);
  float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
  return ms / iters;
}

static double time_lt(cublasLtHandle_t lh, int m, int n, int k,
                      const float* A, const float* B, float* C,
                      size_t ws_bytes, int iters, int* chosen) {
  cublasLtMatmulDesc_t op = nullptr;
  CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t tn = CUBLAS_OP_N;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tn, sizeof(tn)));
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tn, sizeof(tn)));

  cublasLtMatrixLayout_t la, lb, lc;
  CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, m, k, k));
  CB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, k, n, n));
  CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, m, n, n));
  cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
  CB(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
  CB(cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
  CB(cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

  cublasLtMatmulPreference_t pref = nullptr;
  CB(cublasLtMatmulPreferenceCreate(&pref));
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                          &ws_bytes, sizeof(ws_bytes)));
  cublasLtMatmulHeuristicResult_t res[16];
  int nres = 0;
  CB(cublasLtMatmulAlgoGetHeuristic(lh, op, la, lb, lc, lc, pref, 16, res, &nres));
  if (nres == 0) { printf("    (no Lt candidates)\n"); return -1.0; }

  void* ws = nullptr;
  if (ws_bytes) CK(cudaMalloc(&ws, ws_bytes));
  float one = 1.f, zero = 0.f;
  double best = 1e30; int besti = -1;
  for (int i = 0; i < nres; ++i) {
    for (int w = 0; w < 3; ++w)
      CB(cublasLtMatmul(lh, op, &one, A, la, B, lb, &zero, C, lc, C, lc,
                        &res[i].algo, ws, ws_bytes, nullptr));
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int it = 0; it < iters; ++it)
      CB(cublasLtMatmul(lh, op, &one, A, la, B, lb, &zero, C, lc, C, lc,
                        &res[i].algo, ws, ws_bytes, nullptr));
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
    double per = ms / iters;
    if (per < best) { best = per; besti = i; }
  }
  if (ws) cudaFree(ws);
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb);
  cublasLtMatrixLayoutDestroy(lc);
  cublasLtMatmulDescDestroy(op);
  *chosen = besti;
  return best;
}

int main() {
  cublasHandle_t h; CB(cublasCreate(&h));
  cublasLtHandle_t lh; CB(cublasLtCreate(&lh));

  struct { int m, n, k; const char* what; } shapes[] = {
    { 2592, 240, 1600, "2592 x 1600 x 240  (descriptor -> hidden)" },
    { 2592, 1600, 240, "2592 x 240 x 1600  (backward)" },
    { 2592, 240, 240,  "2592 x 240 x 240   (hidden layers)" },
    { 240,  240, 2592, "240 x 2592 x 240   (transposed hidden)" },
  };
  size_t ws_bytes = (size_t)32 << 20;
  int iters = 200;

  printf("=== sgemm default vs cuBLASLt algorithm search (32 MB workspace)\n");
  printf("  %-42s %10s %10s %10s   %s\n", "shape", "sgemm ms", "Lt best ms",
         "speedup", "algo#");
  double sum_d = 0, sum_l = 0;
  for (auto& s : shapes) {
    int m = s.m, n = s.n, k = s.k;
    float *A, *B, *C;
    CK(cudaMalloc(&A, (size_t)m * k * 4));
    CK(cudaMalloc(&B, (size_t)k * n * 4));
    CK(cudaMalloc(&C, (size_t)m * n * 4));
    CK(cudaMemset(A, 0, (size_t)m * k * 4));
    CK(cudaMemset(B, 0, (size_t)k * n * 4));
    double td = time_sgemm(h, m, n, k, A, B, C, iters);
    int chosen = -1;
    double tl = time_lt(lh, m, n, k, A, B, C, ws_bytes, iters, &chosen);
    printf("  %-42s %10.4f %10.4f %9.3fx   %d\n", s.what, td, tl,
           tl > 0 ? td / tl : 0.0, chosen);
    sum_d += td; sum_l += tl;
    cudaFree(A); cudaFree(B); cudaFree(C);
  }
  printf("  %-42s %10.4f %10.4f %9.3fx\n", "SUM", sum_d, sum_l, sum_d / sum_l);
  return 0;
}
