/* Does a cuBLASLt algorithm search beat the default dgemm for these shapes?
 *
 * The energy DAG is 84% cuBLAS GEMM (1.258 ms of 1.49), and the two shapes are
 * 864x1600x240 and 1728x1600x240 -- widths the default heuristic is not necessarily
 * tuned for.  Inductor's max-autotune could not answer this: its CUBLAS backend
 * reports "no choices exist" for fp64 and its ATEN fallback just re-runs the same
 * cublasDgemm, which is why turning it on measured -0.24%, i.e. nothing.
 *
 * So the search is done here directly: cuBLASLt's heuristic is asked for its ranked
 * algorithm list, each candidate is timed, and the best is compared against plain
 * cublasDgemm.  Forward and backward shapes both, in the layout the model actually
 * uses (row-major x times row-major W, which is the column-major duality the kernels
 * already rely on).
 *
 * Build:  nvcc -O3 -arch=sm_70 bench_gemm_algo.cu -lcublas -lcublasLt -o bench_gemm_algo
 */
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  printf("cuBLAS error %d at %d\n", (int)s_, __LINE__); exit(1); } } while (0)

static double time_dgemm(cublasHandle_t h, int m, int n, int k,
                         const double* A, const double* B, double* C, int iters) {
  double one = 1.0, zero = 0.0;
  // Row-major C(m x n) = A(m x k) . B(k x n) is, in cuBLAS's column-major view,
  // C_cm(n x m) = B_cm(n x k) . A_cm(k x m): operands swapped, no transposes.
  // B_cm has n rows so ldb = n; A_cm has k rows so lda = k; C_cm has n rows so ldc = n.
  // This is the same duality the descriptor kernels use -- and the leading dimension is
  // the column count of the row-major view, which is the part that is easy to get wrong.
  for (int i = 0; i < 5; ++i)                       // warm up
    CB(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, n, A, k, &zero, C, n));
  CK(cudaDeviceSynchronize());
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a);
  for (int i = 0; i < iters; ++i)
    CB(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, n, A, k, &zero, C, n));
  cudaEventRecord(b); cudaEventSynchronize(b);
  float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
  return ms / iters;
}

/* The shape as the model uses it: C(m x n) = A(m x k) . B(k x n), all row-major.
 * In cuBLAS's column-major view that is C^T = B^T . A^T, i.e. with the operands
 * swapped and no transposes -- which is why the kernels pass (m=n, n=m) with the
 * second operand first.  cuBLASLt takes the row-major layout directly. */
static double time_lt(cublasLtHandle_t lh, int m, int n, int k,
                      const double* A, const double* B, double* C,
                      size_t ws_bytes, int iters, int* chosen) {
  cublasLtMatmulDesc_t op = nullptr;
  CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_64F, CUDA_R_64F));
  cublasOperation_t tn = CUBLAS_OP_N;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tn, sizeof(tn)));
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tn, sizeof(tn)));

  cublasLtMatrixLayout_t la, lb, lc;
  CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_64F, m, k, k));   // A: m x k, ld = k
  CB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_64F, k, n, n));   // B: k x n, ld = n
  CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_64F, m, n, n));   // C: m x n, ld = n
  // cuBLASLt describes column-major matrices by default; these are row-major, and
  // without this the layouts disagree with the data and every call returns error 7.
  cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
  CB(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                      &row_order, sizeof(row_order)));
  CB(cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                      &row_order, sizeof(row_order)));
  CB(cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                      &row_order, sizeof(row_order)));

  cublasLtMatmulPreference_t pref = nullptr;
  CB(cublasLtMatmulPreferenceCreate(&pref));
  CB(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

  cublasLtMatmulHeuristicResult_t res[16];
  int nres = 0;
  CB(cublasLtMatmulAlgoGetHeuristic(lh, op, la, lb, lc, lc, pref, 16, res, &nres));
  if (nres == 0) { printf("    (no Lt candidates)\n"); return -1.0; }

  void* ws = nullptr;
  if (ws_bytes) CK(cudaMalloc(&ws, ws_bytes));
  double one = 1.0, zero = 0.0;
  double best = 1e30; int besti = -1;
  for (int i = 0; i < nres; ++i) {
    for (int w = 0; w < 3; ++w)                     // warm up each candidate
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

  /* The two fitting-net GEMMs.  Rows are atoms of one element type; k is the
   * descriptor width; n is the hidden width. */
  struct { int m, n, k; const char* what; } shapes[] = {
    { 864,  240, 1600, "type 0 (O): 864 x 1600 x 240" },
    { 1728, 240, 1600, "type 1 (H): 1728 x 1600 x 240" },
    { 864,  240, 240,  "type 0 hidden: 864 x 240 x 240" },
    { 1728, 240, 240,  "type 1 hidden: 1728 x 240 x 240" },
  };
  size_t ws_bytes = (size_t)32 << 20;              // 32 MB, as the expert suggested
  int iters = 200;

  printf("=== dgemm default vs cuBLASLt algorithm search (32 MB workspace)\n");
  printf("  %-32s %10s %10s %10s   %s\n", "shape", "dgemm ms", "Lt best ms", "speedup", "algo#");
  double sum_d = 0, sum_l = 0;
  for (auto& s : shapes) {
    int m = s.m, n = s.n, k = s.k;
    double *A, *B, *C;
    CK(cudaMalloc(&A, (size_t)m * k * 8));
    CK(cudaMalloc(&B, (size_t)k * n * 8));
    CK(cudaMalloc(&C, (size_t)m * n * 8));
    CK(cudaMemset(A, 0, (size_t)m * k * 8));
    CK(cudaMemset(B, 0, (size_t)k * n * 8));

    double td = time_dgemm(h, m, n, k, A, B, C, iters);
    int chosen = -1;
    double tl = time_lt(lh, m, n, k, A, B, C, ws_bytes, iters, &chosen);
    printf("  %-32s %10.4f %10.4f %9.3fx   %d\n", s.what, td, tl, td / tl, chosen);
    sum_d += td; sum_l += tl;
    cudaFree(A); cudaFree(B); cudaFree(C);
  }
  printf("  %-32s %10.4f %10.4f %9.3fx\n", "SUM (one forward pass)", sum_d, sum_l,
         sum_d / sum_l);
  printf("\n  The backward runs these again, so the per-step total is ~2x the SUM.\n");
  return 0;
}
