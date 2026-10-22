// DPCE generic CUDA backend (指导_v3 §4.1 layer 2: "shape-generic CUDA/cuBLAS
// fallback").  It executes any plan the planner emits -- there is no per-model code
// here, and no fusion: correctness first, then the fast paths of G4.
//
// The plan is produced by ir/planbin.py; this file only reads it, so the compile-time
// / run-time split decided by the planner is honoured exactly.
//
// Build:  nvcc -O3 -std=c++14 -shared -Xcompiler -fPIC dpce_generic.cu -lcublas -o libdpce_generic.so
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "dpce_plan.h"
/* ---------------------------------------------------------------- compute dtype
 *
 * DPCE_FP is the dtype of every descriptor tensor.  It is `double` unless the build
 * passes -DDPCE_FP=float, which is the entire difference between the fp64 and fp32
 * engines.
 *
 * The vector types are picked from sizeof(DPCE_FP), never from a hand-set flag.  The
 * v1.4 engine keyed on DPCE_FP_IS_FLOAT, which no build script ever defined, so its
 * "fp32" fitting library silently called cublasDgemm on float buffers and returned
 * plausible garbage.  sizeof() cannot get out of sync with the type it names.
 *
 * What stays fp64: the coordinates, the box, and the whole neighbour-list *search*.
 * Positions arrive fp64 (from OpenMM's I/O and from DeePMD's), the cell list is a search
 * structure rather than arithmetic, and its cost is the cell walk.  `rij` is the one
 * thing the search produces *for the descriptor*, so it is stored as DPCE_FP.
 *
 * Everything else in the descriptor -- the coefficient tables, the grid descriptors,
 * locate(), switch5(), the pair distance, R, A, D, T, q, F, V, G, the MLP weights and
 * every cuBLAS call -- is DPCE_FP, with no exceptions.  An earlier draft of this port
 * kept locate() and switch5() at fp64 on the theory that they are per-slot and
 * therefore free.  That was wrong on this hardware: fp64 is 1/64 the fp32 rate on Ada,
 * and a few thousand double flops per atom (one per slot, against a channel loop of
 * ~400k fp32 flops) is worth ~20% of the descriptor.  Keeping them exact would have
 * silently understated the very number this port exists to measure.
 */
#ifndef DPCE_FP
#define DPCE_FP double
#endif

template <int N> struct DpceVecTraits;
template <> struct DpceVecTraits<4> { typedef float4 V4; typedef float2 V2; };
template <> struct DpceVecTraits<8> { typedef double4 V4; typedef double2 V2; };
typedef DpceVecTraits<sizeof(DPCE_FP)>::V4 DPCE_V4;
typedef DpceVecTraits<sizeof(DPCE_FP)>::V2 DPCE_V2;

static_assert(sizeof(DPCE_FP) == 4 || sizeof(DPCE_FP) == 8,
              "DPCE_FP must be float or double");

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  snprintf(g_err, sizeof(g_err), "%s:%d cuda: %s", __FILE__, __LINE__, \
           cudaGetErrorString(e_)); return -1; } } while (0)
#define CKB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  snprintf(g_err, sizeof(g_err), "%s:%d cublas: %d", __FILE__, __LINE__, (int)s_); \
  return -1; } } while (0)

static char g_err[1024];
/* Upload a float64 block from one of the Python-written parameter files and land it in
 * the engine's own compute dtype.  `sizeof(DPCE_FP) == 8` is a compile-time constant, so
 * the conversion branch disappears entirely from an fp64 build.
 *
 * Doing the cast here rather than in ir/seabin.py keeps the on-disk format single: the
 * fp64 and the fp32 engine read byte-identical files, which is the only way an
 * engine-vs-engine comparison means anything.
 */
static int upload_as_fp(const void* src_f64, size_t nelem, void** out) {
  void* d = nullptr;
  *out = nullptr;
  if (cudaMalloc(&d, nelem * sizeof(DPCE_FP)) != cudaSuccess) return -1;
  if (sizeof(DPCE_FP) == 8) {            /* compile-time branch, not a runtime one */
    if (cudaMemcpy(d, src_f64, nelem * sizeof(double), cudaMemcpyHostToDevice)
        != cudaSuccess) { cudaFree(d); return -1; }
  } else {
    std::vector<DPCE_FP> tmp(nelem);
    const double* s = (const double*)src_f64;
    for (size_t i = 0; i < nelem; ++i) tmp[i] = (DPCE_FP)s[i];
    if (cudaMemcpy(d, tmp.data(), nelem * sizeof(DPCE_FP), cudaMemcpyHostToDevice)
        != cudaSuccess) { cudaFree(d); return -1; }
  }
  *out = d;
  return 0;
}


// cuBLAS row-major GEMM with an explicit failure report: C[m,n] = opA(A) * opB(B)
static int g_cur_node = -1;

static int ck_gemm(cublasHandle_t h, cublasOperation_t opA, cublasOperation_t opB,
                   int m, int n, int k, const DPCE_FP* A, int lda,
                   const DPCE_FP* B, int ldb, DPCE_FP* C, int ldc,
                   const char* tag) {
  DPCE_FP one = 1.0, zero = 0.0;
  /* Compile-time branch: only one of these runs.  cublasSgemm on a float buffer and
   * cublasDgemm on a float buffer are indistinguishable from the caller's side, so the
   * choice is made from sizeof(DPCE_FP) rather than from a -D flag.
   *
   * Both branches still have to *compile*, and the two BLAS entry points disagree about
   * their pointer types, so each reinterprets -- the same shape the v1.4 fitting net's
   * gemm_nn uses, and the reason it is written with casts rather than templated. */
  cublasStatus_t s = (sizeof(DPCE_FP) == 4)
      ? cublasSgemm(h, opA, opB, m, n, k, (const float*)&one, (const float*)A, lda,
                    (const float*)B, ldb, (float*)&zero, (float*)C, ldc)
      : cublasDgemm(h, opA, opB, m, n, k, (const double*)&one, (const double*)A, lda,
                    (const double*)B, ldb, (double*)&zero, (double*)C, ldc);
  if (s != CUBLAS_STATUS_SUCCESS) {
    snprintf(g_err, sizeof(g_err),
             "cublas %d (%s) node=%d m=%d n=%d k=%d lda=%d ldb=%d ldc=%d "
             "A=%p B=%p C=%p", (int)s, tag, g_cur_node, m, n, k, lda, ldb, ldc,
             (const void*)A, (const void*)B, (void*)C);
    return -1;
  }
  return 0;
}

// --------------------------------------------------------------------------
// kernels
// --------------------------------------------------------------------------
static __global__ void k_copy(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                       long n) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i < n) d[i] = s[i];
}

// ------------------------------------------------------- fused fitting epilogue
// out = (prev) + scale * act(z),   z = gemm + bias
//
// The four nodes this replaces each read and wrote the whole activation tensor, so a
// 240-wide row crossed memory four times per layer.  Here it crosses twice: once in,
// once out.  The row/column split is a 2-D grid rather than an index modulo, because
// `cols` is a run-time value and the modulo would cost a division per element.
//
// `z` is left in the gemm output slot rather than the activation being saved: that
// slot's only consumer was this node, and the backward needs z to rebuild act'(z)
// without a second buffer or a recompute pass.
static __global__ void k_epilogue(DPCE_FP* __restrict__ d, DPCE_FP* __restrict__ z,
                           const DPCE_FP* __restrict__ bias,
                           const DPCE_FP* __restrict__ prev,
                           const DPCE_FP* __restrict__ scale,
                           long cols, int flags) {
  const long r = blockIdx.x;
  const long c = blockIdx.y * (long)blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const long i = r * cols + c;
  DPCE_FP v = z[i];
  if (bias) v += bias[c];
  z[i] = v;
  DPCE_FP a = v;
  if (flags & DPCE_EPI_TANH) a = tanh(v);
  else if (flags & DPCE_EPI_SIGMOID) a = (DPCE_FP)1 / ((DPCE_FP)1 + exp(-v));
  else if (flags & DPCE_EPI_SILU) a = v / ((DPCE_FP)1 + exp(-v));
  if (flags & DPCE_EPI_SCALE) a *= scale[c];
  if (flags & DPCE_EPI_RESIDUAL) a += prev[i];
  d[i] = a;
}

// dz = dout * scale * act'(z).  act' is rebuilt from z, which the forward left in the
// gemm slot; that is exact rather than approximate, because the same z feeds the same
// deterministic function.
static __global__ void k_epilogue_bwd(DPCE_FP* __restrict__ dz, const DPCE_FP* __restrict__ g,
                               const DPCE_FP* __restrict__ z,
                               const DPCE_FP* __restrict__ scale,
                               long cols, int flags) {
  const long r = blockIdx.x;
  const long c = blockIdx.y * (long)blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const long i = r * cols + c;
  const DPCE_FP v = z[i];
  DPCE_FP da = (DPCE_FP)1;
  if (flags & DPCE_EPI_TANH) {
    const DPCE_FP t = tanh(v);
    da = (DPCE_FP)1 - t * t;
  } else if (flags & DPCE_EPI_SIGMOID) {
    const DPCE_FP s = (DPCE_FP)1 / ((DPCE_FP)1 + exp(-v));
    da = s * ((DPCE_FP)1 - s);
  } else if (flags & DPCE_EPI_SILU) {
    const DPCE_FP s = (DPCE_FP)1 / ((DPCE_FP)1 + exp(-v));
    da = s * ((DPCE_FP)1 + v * ((DPCE_FP)1 - s));
  }
  DPCE_FP o = g[i] * da;
  if (flags & DPCE_EPI_SCALE) o *= scale[c];
  dz[i] = o;
}

static __global__ void k_neg(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                      long n) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i < n) d[i] = -s[i];
}

static __global__ void k_add_inplace(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                              long n) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i < n) d[i] += s[i];
}

static __global__ void k_broadcast(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                            long n) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i < n) d[i] = s[0];
}

static __global__ void k_reduce_rows(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                              long rows, long cols) {
  long c = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (c >= cols) return;
  DPCE_FP acc = 0.0;
  for (long r = 0; r < rows; ++r) acc += s[r * cols + c];
  d[c] = acc;
}

// elementwise binary; `b` is (rows, cols) or a single row (1, cols)
static __global__ void k_ew2(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ a,
                      const DPCE_FP* __restrict__ b, long rows, long cols,
                      int op, int bc) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  long n = rows * cols;
  if (i >= n) return;
  long j = bc ? (i % cols) : i;
  DPCE_FP x = a[i], y = b[j];
  switch (op) {
    case DPCE_OP_ADD: d[i] = x + y; break;
    case DPCE_OP_MUL: d[i] = x * y; break;
    case DPCE_OP_SUB: d[i] = x - y; break;
    default:          d[i] = x / y; break;
  }
}

__device__ __forceinline__ DPCE_FP dsig(DPCE_FP x) {
  return (DPCE_FP)1 / ((DPCE_FP)1 + exp(-x));
}

static __global__ void k_act(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                      long n, int op) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  DPCE_FP x = s[i];
  if (op == DPCE_OP_TANH) d[i] = tanh(x);
  else if (op == DPCE_OP_SIGMOID) d[i] = dsig(x);
  else d[i] = x * dsig(x);
}

// activation backward; `aux` is the forward output (tanh/sigmoid) or the input (silu)
static __global__ void k_act_bwd(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ g,
                          const DPCE_FP* __restrict__ aux, long n, int op) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  DPCE_FP gi = g[i], y = aux[i];
  if (op == DPCE_OP_TANH_BWD) d[i] = gi * ((DPCE_FP)1 - y * y);
  else if (op == DPCE_OP_SIGMOID_BWD) d[i] = gi * y * ((DPCE_FP)1 - y);
  else { DPCE_FP s = dsig(y); d[i] = gi * (s + y * s * ((DPCE_FP)1 - s)); }
}

// out = d(g * other) with optional reciprocal, row-broadcast and row reduction.
// `orows == 1` means `other` is a single row shared by every row of g.
static __global__ void k_mul_bwd(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ g,
                          const DPCE_FP* __restrict__ o, long rows, long cols,
                          int inv, int reduce, long orows, long orow_rows) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  long n = rows * cols;
  if (i >= n) return;
  long j = (orows == 1) ? (i % cols) : i;
  if (reduce) {
    // this node's output has a single row: sum the product over `orow_rows` rows
    if (i >= cols) return;
    DPCE_FP acc = 0.0;
    for (long r = 0; r < orow_rows; ++r) {
      long k = r * cols + i;
      DPCE_FP ok = o[(orows == 1) ? i : k];
      acc += inv ? g[k] / ok : g[k] * ok;
    }
    d[i] = acc;
    return;
  }
  DPCE_FP gi = g[i], oi = o[j];
  d[i] = inv ? gi / oi : gi * oi;
}

static __global__ void k_scaleshift(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                             const int32_t* __restrict__ at, long rows, long cols,
                             const DPCE_FP* __restrict__ scale,
                             const DPCE_FP* __restrict__ shift) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  long n = rows * cols;
  if (i >= n) return;
  DPCE_FP v = s[i];
  int t = at[i / cols];
  if (scale) v *= scale[t];
  if (shift) v += shift[t];
  d[i] = v;
}

static __global__ void k_scaleshift_bwd(DPCE_FP* __restrict__ d,
                                 const DPCE_FP* __restrict__ g,
                                 const int32_t* __restrict__ at, long rows,
                                 long cols, const DPCE_FP* __restrict__ scale) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= rows * cols) return;
  d[i] = g[i] * scale[at[i / cols]];
}

static __global__ void k_mask(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                       const int32_t* __restrict__ at, long rows, long cols,
                       int backward) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= rows * cols) return;
  d[i] = (at[i / cols] >= 0) ? s[i] : 0.0;
}

static __global__ void k_gather(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                         const int64_t* __restrict__ idx, long n_out, long cols) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= n_out * cols) return;
  long r = i / cols, c = i % cols;
  d[i] = s[idx[r] * cols + c];
}

// Row-parallel: one block per source row, so the row index is blockIdx.x and there is
// no division, no modulo, and no need for `idx` to be re-read per column.
static __global__ void k_scatter(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ g,
                          const int64_t* __restrict__ idx, long n_rows, long cols) {
  const long r = blockIdx.x;
  const long dst = idx[r] * cols;
  const DPCE_FP* src = g + r * cols;
  DPCE_FP* out = d + dst;
  for (long c = threadIdx.x; c < cols; c += blockDim.x) atomicAdd(&out[c], src[c]);
}

// Same, for the case where `idx` is a permutation: no two source rows land on the same
// target row, so the atomics are unnecessary.  The host checks that on the index array
// (it is tiny and built once) and picks this kernel when it holds.  An atomicAdd per
// element across 622k elements is what made this node cost 109 us.
static __global__ void k_scatter_perm(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ g,
                               const int64_t* __restrict__ idx, long n_rows, long cols) {
  const long r = blockIdx.x;
  const long dst = idx[r] * cols;
  const DPCE_FP* src = g + r * cols;
  DPCE_FP* out = d + dst;
  for (long c = threadIdx.x; c < cols; c += blockDim.x) out[c] = src[c];
}

// True when every index appears at most once, i.e. the scatter is a permutation and
// plain stores are equivalent to the atomics.
static bool scatter_is_permutation(const int64_t* d_idx, long n) {
  std::vector<int64_t> h((size_t)n);
  if (cudaMemcpy(h.data(), d_idx, (size_t)n * 8, cudaMemcpyDeviceToHost) != cudaSuccess)
    return false;
  int64_t mx = 0;
  for (long i = 0; i < n; ++i) mx = h[i] > mx ? h[i] : mx;
  if (mx < 0) return false;
  std::vector<char> seen((size_t)mx + 1, 0);
  for (long i = 0; i < n; ++i) {
    if (seen[(size_t)h[i]]) return false;
    seen[(size_t)h[i]] = 1;
  }
  return true;
}

// The index array lives in the plan and never changes, so the test is done once per
// plan rather than once per call -- it costs a device-to-host copy, which inside the
// hot loop would be far worse than the atomics it saves.
static bool scatter_perm_cached(const int64_t* d_idx, long n) {
  static std::map<const void*, bool> cache;
  std::map<const void*, bool>::iterator it = cache.find((const void*)d_idx);
  if (it != cache.end()) return it->second;
  bool r = scatter_is_permutation(d_idx, n);
  cache[(const void*)d_idx] = r;
  return r;
}

static __global__ void k_sum(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                      long n) {
  extern __shared__ DPCE_FP sh[];
  DPCE_FP acc = 0.0;
  for (long i = threadIdx.x; i < n; i += blockDim.x) acc += s[i];
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if ((int)threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d, sh[0]);
}

// --------------------------------------------------------------------------
// host side
// --------------------------------------------------------------------------
struct Plan {
  DpceHeader h;
  std::vector<DpceNode> fwd, vjp;
  std::vector<DpceShape> fwd_s, vjp_s;
  std::vector<DpceTensor> tens;
  std::vector<int64_t> aux;
  std::vector<int64_t> fwd_slots, vjp_slots;
  std::vector<void*> tdev;          // device copy of every constant tensor
  std::vector<void*> tbytes;
  int64_t* d_aux = nullptr;         // device copy of the aux list (row indices etc.)
  DPCE_FP *arena = nullptr, *varena = nullptr;
  std::vector<DPCE_FP*> fbuf;        // forward slot pointers (the backward reads these)
  int32_t* d_type = nullptr;
  DPCE_FP *d_desc = nullptr;
  DPCE_FP *d_atom = nullptr, *d_energy = nullptr;
  cublasHandle_t blas = nullptr;
  // Our own stream, not the legacy default one.  The legacy default stream synchronises
  // implicitly with every other stream in the process, so inside OpenMM -- which runs its
  // integrator on a stream of its own -- every kernel here would drag a cross-stream
  // barrier behind it.  A non-blocking stream plus an explicit handoff is what the v1.4
  // engine gets by being handed OpenMM's context and stream at create time.
  cudaStream_t st = nullptr;
  bool owns_stream = true;          // false once the caller hands us one
  long fwd_arena = 0, vjp_arena = 0;
};

static int read_file(const char* path, std::vector<char>& out) {
  FILE* f = fopen(path, "rb");
  if (!f) { snprintf(g_err, sizeof(g_err), "cannot open %s", path); return -1; }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  out.resize(n);
  if (fread(out.data(), 1, n, f) != (size_t)n) {
    fclose(f);
    snprintf(g_err, sizeof(g_err), "short read on %s", path);
    return -1;
  }
  fclose(f);
  return 0;
}

extern "C" void* dpce_generic_create(const char* plan_path,
                                     const char* tensors_path) {
  std::vector<char> blob;
  if (read_file(plan_path, blob) < 0) return nullptr;
  std::vector<char> tbin;
  if (read_file(tensors_path, tbin) < 0) return nullptr;

  Plan* p = new Plan();
  if (cudaStreamCreateWithFlags(&p->st, cudaStreamNonBlocking) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "stream create failed");
    delete p;
    return nullptr;
  }
  size_t off = 0;
  memcpy(&p->h, blob.data(), sizeof(DpceHeader));
  off += sizeof(DpceHeader);
  if (p->h.magic != DPCE_PLAN_MAGIC) {
    snprintf(g_err, sizeof(g_err), "bad plan magic 0x%08x", p->h.magic);
    delete p;
    return nullptr;
  }
  if (p->h.version != DPCE_PLAN_VERSION) {
    snprintf(g_err, sizeof(g_err), "plan version %u unsupported", p->h.version);
    delete p;
    return nullptr;
  }
  p->fwd_slots.resize(p->h.n_fwd_slots);
  memcpy(p->fwd_slots.data(), blob.data() + off, p->h.n_fwd_slots * 8);
  off += p->h.n_fwd_slots * 8;
  p->vjp_slots.resize(p->h.n_vjp_slots);
  memcpy(p->vjp_slots.data(), blob.data() + off, p->h.n_vjp_slots * 8);
  off += p->h.n_vjp_slots * 8;
  p->fwd.resize(p->h.n_fwd);
  memcpy(p->fwd.data(), blob.data() + off, p->h.n_fwd * sizeof(DpceNode));
  off += p->h.n_fwd * sizeof(DpceNode);
  p->vjp.resize(p->h.n_vjp);
  memcpy(p->vjp.data(), blob.data() + off, p->h.n_vjp * sizeof(DpceNode));
  off += p->h.n_vjp * sizeof(DpceNode);
  p->fwd_s.resize(p->h.n_fwd);
  memcpy(p->fwd_s.data(), blob.data() + off, p->h.n_fwd * sizeof(DpceShape));
  off += p->h.n_fwd * sizeof(DpceShape);
  p->vjp_s.resize(p->h.n_vjp);
  memcpy(p->vjp_s.data(), blob.data() + off, p->h.n_vjp * sizeof(DpceShape));
  off += p->h.n_vjp * sizeof(DpceShape);
  p->tens.resize(p->h.n_tensors);
  memcpy(p->tens.data(), blob.data() + off, p->h.n_tensors * sizeof(DpceTensor));
  off += p->h.n_tensors * sizeof(DpceTensor);
  p->aux.resize(p->h.n_aux);
  if (p->h.n_aux)
    memcpy(p->aux.data(), blob.data() + off, p->h.n_aux * 8);

  p->fwd_arena = p->h.fwd_arena;
  p->vjp_arena = p->h.vjp_arena;
  if (cudaMalloc(&p->arena, p->fwd_arena * sizeof(DPCE_FP)) != cudaSuccess ||
      cudaMalloc(&p->varena, p->vjp_arena * sizeof(DPCE_FP)) != cudaSuccess ||
      cudaMalloc(&p->d_type, p->h.n_atoms * 4) != cudaSuccess ||
      cudaMalloc(&p->d_desc, sizeof(DPCE_FP)) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "cudaMalloc failed (%lld + %lld DPCE_FP elements)",
             (long long)p->fwd_arena, (long long)p->vjp_arena);
    return nullptr;
  }
  if (p->h.n_aux) {
    if (cudaMalloc(&p->d_aux, (long)p->h.n_aux * 8) != cudaSuccess ||
        cudaMemcpy(p->d_aux, p->aux.data(), (long)p->h.n_aux * 8,
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      snprintf(g_err, sizeof(g_err), "aux upload failed (n_aux=%d, %s)", p->h.n_aux,
               cudaGetErrorString(cudaGetLastError()));
      return nullptr;
    }
  }
  p->tdev.resize(p->tens.size());
  p->tbytes.resize(p->tens.size());
  for (size_t i = 0; i < p->tens.size(); ++i) {
    const DpceTensor& t = p->tens[i];
    if (t.nbytes <= 0) { p->tdev[i] = nullptr; p->tbytes[i] = nullptr; continue; }
    // The tensor blob is float64 on disk and serves both builds.  Every DPCE_FP tensor
    // is floating point, so the element count is the file's byte count divided by the
    // dtype the record names -- not by sizeof(DPCE_FP), which is the mistake that reads
    // an fp32 blob as if it were twice as long.
    const size_t esz = (t.dtype == DPCE_DT_F64) ? 8
                     : (t.dtype == DPCE_DT_F32) ? 4
                     : (t.dtype == DPCE_DT_I32) ? 4 : 8;
    const size_t nelem = (size_t)t.nbytes / esz;
    void* d = nullptr;
    if (esz == 8 && sizeof(DPCE_FP) == 8) {
      if (cudaMalloc(&d, (size_t)t.nbytes) != cudaSuccess) {
        snprintf(g_err, sizeof(g_err), "cudaMalloc tensor %zu failed", i);
        return nullptr;
      }
      if (cudaMemcpy(d, tbin.data() + t.offset, (size_t)t.nbytes,
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        snprintf(g_err, sizeof(g_err), "tensor %zu upload failed", i);
        return nullptr;
      }
    } else if (esz == 8) {
      if (upload_as_fp(tbin.data() + t.offset, nelem, &d) != 0) {
        snprintf(g_err, sizeof(g_err), "tensor %zu upload failed", i);
        return nullptr;
      }
    } else {
      snprintf(g_err, sizeof(g_err), "tensor %zu has unsupported dtype %d", i, t.dtype);
      return nullptr;
    }
    p->tdev[i] = d;
    p->tbytes[i] = (void*)(intptr_t)(nelem * sizeof(DPCE_FP));
  }
  {
    p->fbuf.assign(p->fwd_slots.size(), nullptr);
    long o = 0;
    for (size_t i = 0; i < p->fwd_slots.size(); ++i) {
      p->fbuf[i] = p->arena + o;
      o += p->fwd_slots[i];
    }
  }
  if (cublasCreate(&p->blas) != CUBLAS_STATUS_SUCCESS) {
    snprintf(g_err, sizeof(g_err), "cublasCreate failed");
    return nullptr;
  }
  if (cublasSetStream(p->blas, p->st) != CUBLAS_STATUS_SUCCESS) {
    snprintf(g_err, sizeof(g_err), "cublasSetStream failed");
    return nullptr;
  }
  // Preload the constants.  The planner pins their buffers precisely so this can be
  // done once instead of on every call; run_node() then treats CONST as a no-op.
  for (size_t i = 0; i < p->fwd.size(); ++i) {
    if (p->fwd[i].op != DPCE_OP_CONST) continue;
    const size_t nb = (size_t)(intptr_t)p->tbytes[p->fwd[i].a[0]];
    if (cudaMemcpy(p->fbuf[p->fwd[i].out], p->tdev[p->fwd[i].a[0]], nb,
                   cudaMemcpyDeviceToDevice) != cudaSuccess) {
      snprintf(g_err, sizeof(g_err), "constant preload failed at node %zu", i);
      return nullptr;
    }
  }
  if (cudaStreamSynchronize(p->st) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "constant preload sync failed");
    return nullptr;
  }
  return p;
}

/* See dpce_se_a_set_stream: the caller's stream replaces ours. */
extern "C" int dpce_generic_set_stream(void* h, void* stream) {
  Plan* p = (Plan*)h;
  if (!p) return -1;
  if (p->owns_stream && p->st) cudaStreamDestroy(p->st);
  p->st = (cudaStream_t)stream;
  p->owns_stream = false;
  // cuBLAS keeps its own idea of which stream to run on, set at cublasCreate to the
  // default one.  Leaving it there puts every GEMM on a different stream from the
  // elementwise kernels around it -- no ordering, wrong answers, no error.
  if (p->blas && cublasSetStream(p->blas, p->st) != CUBLAS_STATUS_SUCCESS) {
    snprintf(g_err, sizeof(g_err), "cublasSetStream failed");
    return -1;
  }
  return 0;
}

extern "C" void dpce_generic_destroy(void* h) {
  Plan* p = (Plan*)h;
  if (!p) return;
  if (p->owns_stream && p->st) cudaStreamDestroy(p->st);
  for (size_t i = 0; i < p->tdev.size(); ++i)
    if (p->tdev[i]) cudaFree(p->tdev[i]);
  if (p->arena) cudaFree(p->arena);
  if (p->varena) cudaFree(p->varena);
  if (p->d_type) cudaFree(p->d_type);
  if (p->d_aux) cudaFree(p->d_aux);
  if (p->d_desc) cudaFree(p->d_desc);
  if (p->blas) cublasDestroy(p->blas);
  delete p;
}

extern "C" const char* dpce_generic_error() { return g_err; }

// --------------------------------------------------------------------------
// node execution
// --------------------------------------------------------------------------
static int run_node(Plan* p, const DpceNode& n, const DpceShape& s,
                    std::vector<DPCE_FP*>& buf, bool backward) {
  const int64_t* a = n.a;
  const int64_t* L = p->aux.data();
  int64_t rows = s.out_rows, cols = s.out_cols;
  long nout = (long)(rows * cols);
  DPCE_FP* d = buf[n.out];
  int threads = 256;
  long blocks = (nout + threads - 1) / threads;

  switch (n.op) {
    case DPCE_OP_NOP:
      return 0;                                   // inputs are bound by the caller
    case DPCE_OP_EPILOGUE: {
      // in: [0] gemm output (also the z scratch), [1] bias,
      //     then the residual and the scale, in that order, when present
      const int flags = (int)a[0];
      const bool res = (flags & DPCE_EPI_RESIDUAL) != 0;
      const DPCE_FP* bias = buf[n.in[1]];
      const DPCE_FP* prev = res ? buf[n.in[2]] : nullptr;
      const DPCE_FP* scale = (flags & DPCE_EPI_SCALE)
                            ? buf[n.in[2 + (res ? 1 : 0)]] : nullptr;
      dim3 grid((unsigned)rows, (unsigned)((cols + threads - 1) / threads));
      k_epilogue<<<grid, threads, 0, p->st>>>(d, buf[n.in[0]], bias, prev, scale, cols, flags);
      CK(cudaGetLastError());
      return 0;
    }
    case DPCE_OP_EPILOGUE_BWD: {
      // in: [0] cotangent of the fused output, [1] scale (when present).
      // a[0] is the FORWARD slot holding z; a[1] the same flag word.
      const int flags = (int)a[1];
      // The scale is a Const, so it has no cotangent slot of its own: a[2] names its
      // forward buffer, the same convention TANH_BWD uses for its saved y.
      const DPCE_FP* scale = (flags & DPCE_EPI_SCALE) ? p->fbuf[a[2]] : nullptr;
      dim3 grid((unsigned)rows, (unsigned)((cols + threads - 1) / threads));
      k_epilogue_bwd<<<grid, threads, 0, p->st>>>(d, buf[n.in[0]], p->fbuf[a[0]], scale,
                                        cols, flags);
      CK(cudaGetLastError());
      return 0;
    }
    case DPCE_OP_CONST:
      // Already in place: the planner pins every constant's buffer, and create()
      // copies them in once.  Redoing it here would be a launch and a copy per
      // constant per call for data that never changes.
      return 0;
    case DPCE_OP_COPY: {
      if (a[0]) {                                 // reduce rows
        CK(cudaMemsetAsync(d, 0, cols * sizeof(DPCE_FP), p->st));
        k_reduce_rows<<<1, 256, 0, p->st>>>(d, buf[n.in[0]],
                                        s.in_rows[0], s.in_cols[0]);
      } else if (a[1]) {
        k_neg<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], nout);
      } else {
        // A kernel, not cudaMemcpyAsync: the copy engine serialises against the
        // surrounding kernels, and 16 of these sit in the middle of the backward pass.
        k_copy<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], nout);
      }
      return 0;
    }
    case DPCE_OP_NEG:
      k_neg<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], nout);
      return 0;
    case DPCE_OP_ADD_INTO:
      // a[2]: the destination is a row block of a bigger cotangent
      k_add_inplace<<<blocks, threads, 0, p->st>>>(d + (size_t)a[2] * cols,
                                                   buf[n.in[0]], nout);
      return 0;
    case DPCE_OP_BROADCAST:
      k_broadcast<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], nout);
      return 0;
    case DPCE_OP_REDUCE_ROWS:
      k_reduce_rows<<<1, 256, 0, p->st>>>(d, buf[n.in[0]], s.in_rows[0], s.in_cols[0]);
      return 0;
    case DPCE_OP_BIAS:
    case DPCE_OP_ADD: case DPCE_OP_MUL: case DPCE_OP_SUB: case DPCE_OP_DIV: {
      const DPCE_FP* b = (n.op == DPCE_OP_BIAS) ? (const DPCE_FP*)p->tdev[a[0]]
                                               : buf[n.in[1]];
      int bc = (n.op == DPCE_OP_BIAS) ? DPCE_BC_ROW : (int)a[0];
      int op = (n.op == DPCE_OP_BIAS) ? DPCE_OP_ADD : n.op;
      k_ew2<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], b, rows, cols, op, bc);
      return 0;
    }
    case DPCE_OP_TANH: case DPCE_OP_SIGMOID: case DPCE_OP_SILU:
      k_act<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], nout, n.op);
      return 0;
    case DPCE_OP_SCALESHIFT: {
      const DPCE_FP* sc = (a[0] >= 0) ? (const DPCE_FP*)p->tdev[a[0]] : nullptr;
      const DPCE_FP* sh = (a[1] >= 0) ? (const DPCE_FP*)p->tdev[a[1]] : nullptr;
      k_scaleshift<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], p->d_type,
                                              rows, cols, sc, sh);
      return 0;
    }
    case DPCE_OP_MASK:
      k_mask<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], p->d_type, rows, cols, 0);
      return 0;
    case DPCE_OP_SUM:
      CK(cudaMemsetAsync(d, 0, sizeof(DPCE_FP), p->st));
      k_sum<<<1, 256, 256 * sizeof(DPCE_FP), p->st>>>(d, buf[n.in[0]],
                                    (long)(s.in_rows[0] * s.in_cols[0]));
      return 0;
    case DPCE_OP_GATHER: {
      const int64_t* idx = p->d_aux + n.list_off;
      long n_out = (long)s.out_rows;
      // a[1] > 0 means the rows form one contiguous run -- what happens whenever the
      // atoms arrive grouped by type, i.e. on every real path.  Then the gather is a
      // straight copy, not a strided row gather.  The offset is stored as off+1 so a
      // zero-initialised field reads as "not contiguous" rather than "offset 0".
      if (a[1] > 0) {
        long b2 = (nout + threads - 1) / threads;
        k_copy<<<b2, threads, 0, p->st>>>(d, buf[n.in[0]] + ((long)a[1] - 1) * cols,
                                          nout);
        CK(cudaGetLastError());
        return 0;
      }
      long b2 = (n_out * cols + threads - 1) / threads;
      k_gather<<<b2, threads, 0, p->st>>>(d, buf[n.in[0]], idx, n_out, cols);
      CK(cudaGetLastError());
      return 0;
    }
    case DPCE_OP_CONCAT: {
      // `list` holds the absolute row offset of every part
      for (int k = 0; k < n.n_in; ++k) {
        long nr = s.in_rows[k], cc = s.in_cols[k];
        long off = L[n.list_off + k];
        CK(cudaMemcpyAsync(d + off * cc, buf[n.in[k]],
                           nr * cc * sizeof(DPCE_FP),
                           cudaMemcpyDeviceToDevice, p->st));
      }
      return 0;
    }
    case DPCE_OP_GROUPED_LINEAR: {
      // one batched dispatch over same-shape Linear nodes with different weights
      int64_t k = a[0], nn = a[1];
      int tw = (int)a[2];
      // five integers per member: weight, input slot, output slot, rows, row offset
      int cnt = (int)(n.list_len / 5);
      for (int i = 0; i < cnt; ++i) {
        int64_t w = L[n.list_off + 5 * i], si = L[n.list_off + 5 * i + 1];
        int64_t oi = L[n.list_off + 5 * i + 2], m = L[n.list_off + 5 * i + 3];
        int64_t off = L[n.list_off + 5 * i + 4];
        const DPCE_FP* W = (const DPCE_FP*)p->tdev[w];
        const DPCE_FP* A = buf[si] + (size_t)off * k;
        if (ck_gemm(p->blas, tw ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                    (int)nn, (int)m, (int)k, W, tw ? (int)k : (int)nn,
                    A, (int)k, buf[oi], (int)nn, "grouped") < 0)
          return -1;
      }
      return 0;
    }
    case DPCE_OP_LINEAR: {
      const DPCE_FP* W = (const DPCE_FP*)p->tdev[a[0]];
      int tw = (int)a[1];
      int64_t k = s.in_cols[0], nn = cols, m = rows;
      // a[2] is the row offset of this block inside its parent tensor: the planner
      // elides a contiguous gather by handing the Linear the parent plus the offset,
      // so the GEMM reads straight out of it instead of a copied block.
      const DPCE_FP* A = buf[n.in[0]] + (size_t)a[2] * k;
      if (ck_gemm(p->blas, tw ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                  (int)nn, (int)m, (int)k, W, tw ? (int)k : (int)nn,
                  A, (int)k, d, (int)nn, "linear") < 0)
        return -1;
      return 0;
    }
    case DPCE_OP_LINEAR_BWD: {
      // forward  y[m,n] = x[m,k] * W_eff[k,n]  ->  dx[m,k] = g[m,n] * W_eff^T[n,k]
      // In column-major cuBLAS terms dx_cm(k,m) = Weff_cm(k,n) * g_cm(n,m).
      const DPCE_FP* W = (const DPCE_FP*)p->tdev[a[0]];
      int tw = (int)a[1];
      // this node's own shape is (m, k_in) -- the gradient; the cotangent it reads
      // is (m, n_out) -- the forward output
      int64_t k_in = cols, n_out = s.in_cols[0], m = rows;
      // a[2]: the gradient is a row block of the parent's cotangent, so it is written
      // at that offset -- the adjoint of the elided gather, with stride k_in intact.
      DPCE_FP* D = d + (size_t)a[2] * k_in;
      if (ck_gemm(p->blas, tw ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N,
                  (int)k_in, (int)m, (int)n_out,
                  W, tw ? (int)k_in : (int)n_out,
                  buf[n.in[0]], (int)n_out, D, (int)k_in, "linear_bwd") < 0)
        return -1;
      return 0;
    }
    case DPCE_OP_MUL_BWD_B: {
      const DPCE_FP* o = p->fbuf[a[0]];
      long b2 = (nout + threads - 1) / threads;
      k_mul_bwd<<<b2, threads, 0, p->st>>>(d, buf[n.in[0]], o, rows, cols,
                                       (int)a[1], (int)a[2], (long)a[3],
                                       (long)s.in_rows[0]);
      return 0;
    }
    case DPCE_OP_TANH_BWD: case DPCE_OP_SIGMOID_BWD: case DPCE_OP_SILU_BWD:
      k_act_bwd<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], p->fbuf[a[0]], nout,
                                           n.op);
      return 0;
    case DPCE_OP_SCATTER_ADD: {
      // The fused form of SCATTER-then-ADD_INTO.  Keeping them apart cost a memset of
      // the whole target, a write of the scattered values, and then a read of both
      // sides to add them -- three passes over a 2592x1600 tensor.  Scattering straight
      // into the accumulator with atomics does it in one.
      const int64_t* idx = p->d_aux + n.list_off;
      long n_in = (long)s.in_rows[0];
      if (a[1] > 0) {                       // contiguous: accumulate into one run
        long b2 = (n_in * cols + threads - 1) / threads;
        k_add_inplace<<<b2, threads, 0, p->st>>>(d + ((long)a[1] - 1) * cols,
                                                 buf[n.in[0]], n_in * cols);
        CK(cudaGetLastError());
        return 0;
      }
      k_scatter<<<n_in, threads, 0, p->st>>>(d, buf[n.in[0]], idx, n_in, cols);
      CK(cudaGetLastError());
      return 0;
    }
    case DPCE_OP_SCATTER: {
      const int64_t* idx = p->d_aux + n.list_off;
      // `a[0]` is the row count of the *target* (the full atom axis); the loop runs
      // over the cotangent's rows, which is what `idx` indexes into.
      long n_target = (long)a[0];
      long n_in = (long)s.in_rows[0];
      if (a[1] > 0) {
        // contiguous: the adjoint is a copy into one run.  Only the rows this scatter
        // does not write need zeroing -- zeroing the whole target first is what made
        // this cost 103 us, since two complementary type scatters each wiped all
        // 2592x1600 doubles.
        const long off = (long)a[1] - 1;
        if (off > 0)
          CK(cudaMemsetAsync(d, 0, off * cols * sizeof(DPCE_FP), p->st));
        if (off + n_in < n_target)
          CK(cudaMemsetAsync(d + (off + n_in) * cols, 0,
                             (n_target - off - n_in) * cols * sizeof(DPCE_FP), p->st));
        long b2 = (n_in * cols + threads - 1) / threads;
        k_copy<<<b2, threads, 0, p->st>>>(d + off * cols, buf[n.in[0]], n_in * cols);
        CK(cudaGetLastError());
        return 0;
      }
      CK(cudaMemsetAsync(d, 0, n_target * cols * sizeof(DPCE_FP), p->st));
      const bool perm = scatter_perm_cached(idx, n_in);
      if (getenv("DPCE_SCATTER_DEBUG")) {
        static std::map<const void*, int> shown;
        if (!shown[(const void*)idx]) {
          shown[(const void*)idx] = 1;
          fprintf(stderr, "[scatter] idx=%p n_in=%ld n_target=%ld cols=%ld perm=%d\n",
                  (const void*)idx, n_in, n_target, cols, (int)perm);
        }
      }
      if (perm)
        k_scatter_perm<<<n_in, threads, 0, p->st>>>(d, buf[n.in[0]], idx, n_in, cols);
      else
        k_scatter<<<n_in, threads, 0, p->st>>>(d, buf[n.in[0]], idx, n_in, cols);
      return 0;
    }
    case DPCE_OP_CONCATSPLIT: {
      long o = a[0];
      CK(cudaMemcpyAsync(d, buf[n.in[0]] + o * cols,
                         nout * sizeof(DPCE_FP),
                         cudaMemcpyDeviceToDevice, p->st));
      return 0;
    }
    case DPCE_OP_MASK_BWD:
      k_mask<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], p->d_type, rows, cols, 1);
      return 0;
    case DPCE_OP_SCALESHIFT_BWD:
      k_scaleshift_bwd<<<blocks, threads, 0, p->st>>>(
          d, buf[n.in[0]], p->d_type, rows, cols,
          (const DPCE_FP*)p->tdev[a[0]]);
      return 0;
    case DPCE_OP_SUM_BWD:
      k_broadcast<<<blocks, threads, 0, p->st>>>(d, buf[n.in[0]], nout);
      return 0;
    default:
      snprintf(g_err, sizeof(g_err), "unimplemented op %d", n.op);
      return -1;
  }
}

// debug: sum of a slot's buffer, for per-node bisection against the host planner
static cudaStream_t g_dbg_stream = nullptr;   // set at create, for the debug reads
static inline cudaStream_t p_st_for_debug() { return g_dbg_stream; }

static DPCE_FP dbg_sum(const DPCE_FP* dev, long n) {
  static std::vector<DPCE_FP> h;
  h.resize(n);
  // blocking D2H on the default stream does not wait for p->st
  cudaStreamSynchronize(p_st_for_debug());
  if (cudaMemcpy(h.data(), dev, n * sizeof(DPCE_FP), cudaMemcpyDeviceToHost) != cudaSuccess)
    return 0.0;
  DPCE_FP a = 0.0;
  for (long i = 0; i < n; ++i) a += h[i];
  return a;
}

static void dbg_head(const char* tag, const DPCE_FP* dev, long n) {
  DPCE_FP h[4] = {0, 0, 0, 0};
  cudaStreamSynchronize(p_st_for_debug());
  cudaMemcpy(h, dev, (n < 4 ? n : 4) * sizeof(DPCE_FP), cudaMemcpyDeviceToHost);
  fprintf(stderr, "[%s] head=%.10g %.10g %.10g %.10g\n", tag, h[0], h[1], h[2],
          h[3]);
}

// Per-node attribution.  The interpreter runs one kernel per node, so "the energy DAG
// costs 2.5 ms" is not actionable until it is split into GEMM time, elementwise memory
// traffic, and pure launch overhead.  Gated by an env var because the per-node
// synchronize needed to bound each measurement drains the pipeline -- fine for
// attribution, wrong for a headline number.
#define PROF_MAX 256
static int g_prof = -1;
static double g_prof_ms[2][PROF_MAX];
static long g_prof_calls = 0;

static inline int prof_on() {
  if (g_prof < 0) g_prof = getenv("DPCE_GENERIC_PROF") ? 1 : 0;
  return g_prof;
}

extern "C" void dpce_generic_prof_reset(void) {
  memset(g_prof_ms, 0, sizeof(g_prof_ms));
  g_prof_calls = 0;
}

// which: 0 = forward, 1 = backward.  Writes min(n, PROF_MAX) entries, returns n.
extern "C" int dpce_generic_prof_report(int which, double* out, int maxn) {
  if (which < 0 || which > 1) return -1;
  int n = maxn < PROF_MAX ? maxn : PROF_MAX;
  for (int i = 0; i < n; ++i) out[i] = g_prof_ms[which][i];
  return (int)g_prof_calls;
}

static int run_pass(Plan* p, std::vector<DpceNode>& nodes,
                    std::vector<DpceShape>& shapes, DPCE_FP* arena,
                    const std::vector<int64_t>& slots, bool backward) {
  std::vector<DPCE_FP*> buf(slots.size());
  long off = 0;
  for (size_t i = 0; i < slots.size(); ++i) {
    buf[i] = arena + off;
    off += slots[i];
  }
  const char* dbg = getenv("DPCE_DEBUG_SYNC");
  const bool prof = prof_on() && nodes.size() <= PROF_MAX;
  cudaEvent_t pev[2];
  if (prof) {
    cudaEventCreate(&pev[0]);
    cudaEventCreate(&pev[1]);
  }
  for (size_t i = 0; i < nodes.size(); ++i) {
    g_cur_node = (int)i;
    if (prof) cudaEventRecord(pev[0], p->st);
    if (run_node(p, nodes[i], shapes[i], buf, backward) < 0) return -1;
    if (prof) {
      cudaEventRecord(pev[1], p->st);
      cudaEventSynchronize(pev[1]);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, pev[0], pev[1]);
      g_prof_ms[backward ? 1 : 0][i] += (double)ms;
    }
    if (dbg) {
      cudaError_t e = cudaStreamSynchronize(p->st);
      if (e != cudaSuccess) {
        snprintf(g_err, sizeof(g_err), "node %zu (op %d) sync: %s", i,
                 nodes[i].op, cudaGetErrorString(e));
        return -1;
      }
      fprintf(stderr, "[vjp %zu] op=%d out=%d rc=(%lld,%lld) sum=%.10g\n", i,
              nodes[i].op, nodes[i].out, (long long)shapes[i].out_rows,
              (long long)shapes[i].out_cols,
              dbg_sum(buf[nodes[i].out],
                      (long)(shapes[i].out_rows * shapes[i].out_cols)));
    }
  }
  if (prof) {
    cudaEventDestroy(pev[0]);
    cudaEventDestroy(pev[1]);
    ++g_prof_calls;
  }
  return 0;
}

extern "C" int dpce_generic_forward(void* h, const DPCE_FP* d_descriptor,
                                    const int32_t* d_type, DPCE_FP* h_energy,
                                    DPCE_FP* h_atom_energy) {
  Plan* p = (Plan*)h;
  // bind the model inputs: the descriptor is copied into its slot, the type vector
  // into p->d_type (ScaleShift/Mask read it directly)
  std::vector<DPCE_FP*>& buf = p->fbuf;
  long n_slots_fwd = (long)p->fwd_slots[p->h.desc_slot];
  CK(cudaMemcpyAsync(buf[p->h.desc_slot], d_descriptor,
                     n_slots_fwd * sizeof(DPCE_FP),
                     cudaMemcpyDeviceToDevice, p->st));
  CK(cudaMemcpyAsync(p->d_type, d_type, (long)p->h.n_atoms * 4,
                     cudaMemcpyDeviceToDevice, p->st));
  if (getenv("DPCE_DEBUG_SYNC")) {
    fprintf(stderr, "[bind] desc_slot=%d n=%lld desc_sum=%.10g type_sum=%.10g\n",
            p->h.desc_slot, (long long)n_slots_fwd,
            dbg_sum(buf[p->h.desc_slot], (long)n_slots_fwd),
            dbg_sum((const DPCE_FP*)p->d_type, 0));
  }
  const char* dbg = getenv("DPCE_DEBUG_SYNC");
  if (dbg) {
    dbg_head("bind-src", d_descriptor, 4);
    dbg_head("bind-dst", buf[p->h.desc_slot], 4);
    fprintf(stderr, "[bind2] off=%lld arena=%lld nslots=%zu\n",
            (long long)(buf[p->h.desc_slot] - p->arena),
            (long long)p->fwd_arena, p->fwd_slots.size());
  }
  const bool prof = prof_on() && p->fwd.size() <= PROF_MAX;
  cudaEvent_t pev[2];
  if (prof) { cudaEventCreate(&pev[0]); cudaEventCreate(&pev[1]); }
  for (size_t i = 0; i < p->fwd.size(); ++i) {
    g_cur_node = (int)i;
    if (prof) cudaEventRecord(pev[0], p->st);
    if (run_node(p, p->fwd[i], p->fwd_s[i], buf, false) < 0) return -1;
    if (prof) {
      cudaEventRecord(pev[1], p->st);
      cudaEventSynchronize(pev[1]);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, pev[0], pev[1]);
      g_prof_ms[0][i] += (double)ms;
    }
    if (dbg) {
      cudaError_t e = cudaStreamSynchronize(p->st);
      if (e != cudaSuccess) {
        snprintf(g_err, sizeof(g_err), "fwd node %zu (op %d) sync: %s", i,
                 p->fwd[i].op, cudaGetErrorString(e));
        return -1;
      }
      fprintf(stderr, "[fwd %zu] op=%d out=%d rc=(%lld,%lld) sum=%.10g\n", i,
              p->fwd[i].op, p->fwd[i].out, (long long)p->fwd_s[i].out_rows,
              (long long)p->fwd_s[i].out_cols,
              dbg_sum(buf[p->fwd[i].out],
                      (long)(p->fwd_s[i].out_rows * p->fwd_s[i].out_cols)));
    }
  }
  if (prof) {
    cudaEventDestroy(pev[0]);
    cudaEventDestroy(pev[1]);
    ++g_prof_calls;
  }
  long na = (long)p->h.n_atoms;
  // The per-atom energies are optional.  An MD caller wants the scalar and nothing
  // else, and downloading 2592 doubles every step onto a pageable buffer is not free
  // -- the driver has to stage a synchronous copy for it, which the scalar's 8 bytes
  // do not need.  The v1.4 engine only ever brings back the scalar.
  if (h_atom_energy)
    CK(cudaMemcpyAsync(h_atom_energy, buf[p->h.atom_energy_slot],
                       na * sizeof(DPCE_FP), cudaMemcpyDeviceToHost, p->st));
  CK(cudaMemcpyAsync(h_energy, buf[p->h.energy_slot], sizeof(DPCE_FP),
                     cudaMemcpyDeviceToHost, p->st));
  CK(cudaStreamSynchronize(p->st));
  return 0;
}

extern "C" int dpce_generic_backward(void* h, DPCE_FP* h_dE_ddescriptor,
                                     long n_out) {
  Plan* p = (Plan*)h;
  CK(cudaMemsetAsync(p->varena, 0, p->vjp_arena * sizeof(DPCE_FP), p->st));
  {   // seed: dE/dE = 1 on the total-energy node
    long so = 0;
    for (int i = 0; i < p->h.seed_slot; ++i) so += p->vjp_slots[i];
    DPCE_FP one = 1.0;
    CK(cudaMemcpyAsync(p->varena + so, &one, sizeof(DPCE_FP),
                       cudaMemcpyHostToDevice, p->st));
  }
  if (run_pass(p, p->vjp, p->vjp_s, p->varena, p->vjp_slots, true) < 0) return -1;
  long off = 0;
  for (int i = 0; i < p->h.vjp_out_slot; ++i) off += p->vjp_slots[i];
  CK(cudaMemcpyAsync(h_dE_ddescriptor, p->varena + off,
                     n_out * sizeof(DPCE_FP),
                     cudaMemcpyDeviceToHost, p->st));
  CK(cudaStreamSynchronize(p->st));
  return 0;
}

// Convenience entry point for host-side callers (reference / acceptance tests):
// uploads, runs forward + backward, downloads.  The device-pointer entry points
// above are what an in-process adapter would use.
extern "C" int dpce_generic_eval_host(void* h, const DPCE_FP* desc,
                                      const int32_t* atype, long n_desc,
                                      DPCE_FP* energy, DPCE_FP* atom_energy,
                                      DPCE_FP* dE_ddesc) {
  Plan* p = (Plan*)h;
  DPCE_FP* d_desc = nullptr;
  int32_t* d_at = nullptr;
  if (cudaMalloc(&d_desc, n_desc * sizeof(DPCE_FP)) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "cudaMalloc(desc) failed");
    return -1;
  }
  if (cudaMalloc(&d_at, (long)p->h.n_atoms * 4) != cudaSuccess) {
    cudaFree(d_desc);
    snprintf(g_err, sizeof(g_err), "cudaMalloc(type) failed");
    return -1;
  }
  if (getenv("DPCE_DEBUG_SYNC")) {
    fprintf(stderr, "[eval] n_desc=%ld host[0..3]=%.10g %.10g %.10g %.10g\n",
            n_desc, desc[0], desc[1], desc[2], desc[3]);
  }
  int rc = 0;
  if (cudaMemcpy(d_desc, desc, n_desc * sizeof(DPCE_FP), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_at, atype, (long)p->h.n_atoms * 4,
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "upload failed");
    rc = -1;
  } else if (dpce_generic_forward(h, d_desc, d_at, energy, atom_energy) < 0) {
    rc = -1;
  } else if (dpce_generic_backward(h, dE_ddesc, n_desc) < 0) {
    rc = -1;
  }
  if (getenv("DPCE_DEBUG_SYNC")) {
    fprintf(stderr, "[eval] dev[0..3]=%.10g %.10g %.10g %.10g\n",
            dbg_sum(d_desc, 1), 0.0, 0.0, 0.0);
  }
  cudaFree(d_desc);
  cudaFree(d_at);
  return rc;
}

// Device-resident entry points: the caller keeps the descriptor and the cotangent on
// the GPU, so a chain of stages moves no bulk data across PCIe at all.
extern "C" void* dpce_generic_desc_dev(void* h) {
  Plan* p = (Plan*)h;
  return (void*)p->fbuf[p->h.desc_slot];
}

extern "C" long dpce_generic_desc_size(void* h) {
  Plan* p = (Plan*)h;
  return (long)p->fwd_slots[p->h.desc_slot];
}

extern "C" int dpce_generic_backward_dev(void* h, DPCE_FP* d_out, long n_out) {
  Plan* p = (Plan*)h;
  CK(cudaMemsetAsync(p->varena, 0, p->vjp_arena * sizeof(DPCE_FP), p->st));
  {
    long so = 0;
    for (int i = 0; i < p->h.seed_slot; ++i) so += p->vjp_slots[i];
    DPCE_FP one = 1.0;
    CK(cudaMemcpyAsync(p->varena + so, &one, sizeof(DPCE_FP),
                       cudaMemcpyHostToDevice, p->st));
  }
  if (run_pass(p, p->vjp, p->vjp_s, p->varena, p->vjp_slots, true) < 0) return -1;
  long off = 0;
  for (int i = 0; i < p->h.vjp_out_slot; ++i) off += p->vjp_slots[i];
  CK(cudaMemcpyAsync(d_out, p->varena + off, n_out * sizeof(DPCE_FP),
                     cudaMemcpyDeviceToDevice, p->st));
  // No sync: the copy is on our stream and the caller's next kernel is too, so the
  // ordering is already there.  This used to be a full device drain on every MD step.
  return 0;
}

extern "C" int dpce_generic_info(void* h, int* n_fwd, int* n_vjp,
                                 long* fwd_arena, long* vjp_arena) {
  Plan* p = (Plan*)h;
  if (n_fwd) *n_fwd = p->h.n_fwd;
  if (n_vjp) *n_vjp = p->h.n_vjp;
  if (fwd_arena) *fwd_arena = p->fwd_arena;
  if (vjp_arena) *vjp_arena = p->vjp_arena;
  return 0;
}

/* Which dtype this library was built as -- see dpce_se_a_elem_size. */
extern "C" int dpce_generic_elem_size(void) { return (int)sizeof(DPCE_FP); }
