// G4: parameterised `se_e2_a` compressed descriptor on the GPU.
//
// Everything the v1.4 descriptor hard-coded is a run-time value here: ntypes, the
// per-neighbour `sel`, M, axis, n_dim, the cutoff pair, the normalisation divisor, and
// one grid descriptor **per table** (指导_v3 §4.4: "设备端使用 table descriptor 数组").
// The kernels are ported from the verified v1.4 implementation
// (`src/descriptor/descriptor.cu`); the arithmetic is unchanged -- only the constants
// became parameters.
//
//   k_R    R = (em - avg)/std,  em = (w/r, w d/r^2),  em = 0 on padding slots
//   k_A    A = (1/n_slots) * sum_slots R (x) G, per-table grids, padding folded
//   k_D    D = Abar^T C, C = Abar[:, :axis]
//   k_T    T = (C U^T + [Abar U into the first `axis` columns]) / n_slots
//   k_q    dE/dR per slot, then q = a f' u + g b + g'(b.d) u
//   k_fv*  centre / neighbour force accumulation, and the virial
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "dpce_se_a.h"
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

// The se_e2_a geometry has four components (r, dx, dy, dz) and `create` rejects any
// other value, so this is a compile-time constant rather than a kernel argument.  As a
// runtime value it forced a division and a modulo per element in k_R, k_D and k_T, and
// stopped the compiler unrolling the innermost loops.
#define SE_A_ND 4
static_assert(SE_A_ND == 4, "k_q/k_fv index the geometry with a stride of 4");

// ---------------------------------------------------------------- device side
struct SeATab {                  // one grid descriptor per (center, neighbor) table
  const DPCE_FP* tab;
  int32_t ct, nb, nseg, channels;
  DPCE_FP lower, upper, mx, st0, inv_st0, st1, inv_st1;
  int32_t first;
};

// Dynamic shared-memory sizes for k_A and k_q.  Both cache the per-slot tables -- the
// slot's neighbour type and the grid descriptor that selects -- because reading those
// from global memory put two *dependent* loads inside the hottest loop of each kernel
// (138 slots x 2592 atoms per call).  The host and the kernels must agree byte for
// byte, so both sides call these helpers rather than repeating the arithmetic.
static inline size_t se_a_shmem_A(int n_slots, int ntypes) {
  size_t o = (size_t)n_slots * SE_A_ND * sizeof(DPCE_FP);       // sR
  o += (size_t)ntypes * ntypes * sizeof(SeATab);               // sTabs
  o += (size_t)n_slots * sizeof(int32_t);                      // sSlotNb
  o += (size_t)ntypes * sizeof(int32_t) * 3;                   // sPad, sFirst, sIdx
  o = (o + 7) & ~(size_t)7;
  o += (size_t)ntypes * sizeof(DPCE_FP);                        // sPadT
  o += (size_t)n_slots * sizeof(int32_t);                      // sSIdx
  o = (o + 7) & ~(size_t)7;
  o += (size_t)n_slots * sizeof(DPCE_FP);                       // sSTv
  return o;
}
static inline size_t se_a_shmem_q(int n_slots, int ntypes, int M) {
  size_t o = (size_t)SE_A_ND * M * sizeof(DPCE_FP);             // sT
  o += (size_t)n_slots * SE_A_ND * sizeof(DPCE_FP) * 2;         // sR, sStd
  o += (size_t)ntypes * ntypes * sizeof(SeATab);               // sTabs
  o += (size_t)n_slots * sizeof(int32_t);                      // sSlotNb
  return o;
}

/* Interval selection.  The correction step recomputes `t` from the chosen index,
 * so index and argument stay consistent at whatever precision this is built at; a
 * neighbour sitting within one rounding of an interval boundary simply evaluates the
 * neighbouring polynomial, which agrees with this one at the node they share. */
__device__ __forceinline__ void locate(DPCE_FP xx, int& idx, DPCE_FP& t,
                                       const SeATab& T) {
  // multiply by a precomputed reciprocal, then correct the remainder: bit-identical
  // to the division, and fp64 division is ~1/16 the FMA rate on V100
  if (xx < T.lower) { idx = 0; t = 0.0; }
  else if (xx < T.upper) {
    idx = (int)((xx - T.lower) * T.inv_st0);
    t = xx - (idx * T.st0 + T.lower);
    if (t < 0.0) { --idx; t += T.st0; }
    else if (t >= T.st0) { ++idx; t -= T.st0; }
  } else if (xx < T.mx) {
    idx = T.first + (int)((xx - T.upper) * T.inv_st1);
    t = xx - ((idx - T.first) * T.st1 + T.upper);
    if (t < 0.0) { --idx; t += T.st1; }
    else if (t >= T.st1) { ++idx; t -= T.st1; }
  } else { idx = T.first + (int)((T.mx - T.upper) * T.inv_st1) - 1; t = 0.0; }
}

// vectorised coefficient layout: per interval {c0..c3} for all channels, then {c4,c5}
__device__ __forceinline__ void poly(const SeATab& T, int idx, int ch, DPCE_FP t,
                                     DPCE_FP& v, DPCE_FP& dv) {
  const DPCE_FP* row = T.tab + (size_t)idx * 6 * T.channels;
  DPCE_V4 a = *reinterpret_cast<const DPCE_V4*>(row + ch * 4);
  DPCE_V2 b = *reinterpret_cast<const DPCE_V2*>(row + 4 * T.channels + ch * 2);
  v  = a.x + t * (a.y + t * (a.z + t * (a.w + t * (b.x + t * b.y))));
  dv = a.y + t * ((DPCE_FP)2 * a.z
                 + t * ((DPCE_FP)3 * a.w
                        + t * ((DPCE_FP)4 * b.x + t * (DPCE_FP)5 * b.y)));
}

/* `T` is DPCE_FP, and so is every constant in the polynomial: with bare double
 * literals the whole expression would be promoted to double and the cutoff function
 * would run at fp64 even in an fp32 build.  For T = double these constants are exact,
 * so the fp64 engine's numbers are unchanged. */
template <class T>
__device__ __forceinline__ void switch5(T r, T rmin, T rmax, T& w, T& dw) {
  const T one = 1, zero = 0, three = 3, six = 6, ten = 10, twelve = 12, fifteen = 15;
  if (r < rmin) { w = one; dw = zero; }
  else if (r < rmax) {
    const T u = (r - rmin) / (rmax - rmin), du = one / (rmax - rmin);
    w  = u * u * u * (-six * u * u + fifteen * u - ten) + one;
    dw = (three * u * u * (-six * u * u + fifteen * u - ten)
          + u * u * u * (-twelve * u + fifteen)) * du;
  } else { w = zero; dw = zero; }
}

static __global__ void k_R(const int* __restrict__ nlist, const DPCE_FP* __restrict__ rij,
                    const int* __restrict__ ctype, const DPCE_FP* __restrict__ t_avg,
                    const DPCE_FP* __restrict__ t_std, int nloc, int n_slots,
                    DPCE_FP rmin, DPCE_FP rmax, DPCE_FP* __restrict__ R) {
  int i = blockIdx.x;
  int ct = ctype[i];
  const DPCE_FP* avg = t_avg + (size_t)ct * n_slots * SE_A_ND;
  const DPCE_FP* sd = t_std + (size_t)ct * n_slots * SE_A_ND;
  DPCE_FP* Ri = R + (size_t)i * n_slots * SE_A_ND;
  // Slot-parallel rather than element-parallel.  The element-parallel version
  // recomputed the distance, the switch and the normalisation four times per slot
  // (once per geometry component) and paid an integer divide and modulo per element.
  for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
    DPCE_FP em[SE_A_ND];
    if (nlist[i * n_slots + s] >= 0) {
      const DPCE_FP* d = rij + ((size_t)i * n_slots + s) * 3;
      DPCE_FP r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      DPCE_FP w, dw;
      switch5(r, rmin, rmax, w, dw);
      DPCE_FP wr = w / r, wr2 = wr / r;
      em[0] = wr;
      em[1] = wr2 * d[0];
      em[2] = wr2 * d[1];
      em[3] = wr2 * d[2];
    } else {
      em[0] = em[1] = em[2] = em[3] = 0.0;
    }
    const DPCE_FP* a = avg + s * SE_A_ND;
    const DPCE_FP* u = sd + s * SE_A_ND;
    DPCE_FP* o = Ri + s * SE_A_ND;
#pragma unroll
    for (int c = 0; c < SE_A_ND; ++c) o[c] = (em[c] - a[c]) / u[c];
  }
}

// thread per channel, serial over slots.  Padding slots are folded: every slot of a
// centre type shares one t_avg/t_std row, so every empty slot of a slot group has the
// same R and therefore the same g -- one evaluation times the count is exact.
// Shared-memory layout for k_A.  The host sizes the dynamic allocation with the same
// arithmetic (se_a_shmem_A), so the two must be changed together.
static __global__ void k_A(const DPCE_FP* __restrict__ R, const int* __restrict__ nlist,
                    const uint8_t* __restrict__ mask,
                    const int* __restrict__ ctype, const SeATab* __restrict__ tabs,
                    const int32_t* __restrict__ slot_nb,
                    const int32_t* __restrict__ sel, int ntypes, int n_slots,
                    int M, DPCE_FP inv_nslot, DPCE_FP* __restrict__ A) {
  extern __shared__ char smem[];
  DPCE_FP*   sR      = (DPCE_FP*)smem;
  SeATab*   sTabs   = (SeATab*)(sR + (size_t)n_slots * SE_A_ND);
  int32_t*  sSlotNb = (int32_t*)(sTabs + (size_t)ntypes * ntypes);
  int32_t*  sPad    = sSlotNb + n_slots;
  int32_t*  sFirst  = sPad + ntypes;
  int32_t*  sIdx    = sFirst + ntypes;
  DPCE_FP*   sPadT   = (DPCE_FP*)(((size_t)(sIdx + ntypes) + 7) & ~(size_t)7);
  int32_t*  sSIdx   = (int32_t*)(sPadT + ntypes);
  DPCE_FP*   sSTv    = (DPCE_FP*)(((size_t)(sSIdx + n_slots) + 7) & ~(size_t)7);

  const int i = blockIdx.x;
  const int nt2 = ntypes * ntypes;
  for (int q = threadIdx.x; q < n_slots * SE_A_ND; q += blockDim.x)
    sR[q] = R[(size_t)i * n_slots * SE_A_ND + q];
  for (int q = threadIdx.x; q < nt2; q += blockDim.x)
    sTabs[q] = tabs[q];
  for (int q = threadIdx.x; q < n_slots; q += blockDim.x)
    sSlotNb[q] = slot_nb[q];
  __syncthreads();

  const int ct = ctype[i];
  const SeATab* mytab = sTabs + ct * ntypes;

  // Padding is folded: every slot of a centre type shares one t_avg/t_std row, so every
  // empty slot in a group has the same R and therefore the same g -- one evaluation
  // times the count is exact.  This depends only on the neighbour list, never on the
  // channel, so it is computed once per block rather than once per channel, and the
  // locate() (also channel-independent) is hoisted out of the channel loop entirely.
  for (int b = threadIdx.x; b < ntypes; b += blockDim.x) {
    int cnt = 0, first = -1;
    for (int s = 0; s < n_slots; ++s) {
      if (sSlotNb[s] != b) continue;
      if (nlist[i * n_slots + s] < 0) { ++cnt; if (first < 0) first = s; }
    }
    sPad[b] = cnt;
    sFirst[b] = first;
    if (cnt > 0) locate(sR[first * SE_A_ND], sIdx[b], sPadT[b], mytab[b]);
  }
  __syncthreads();

  // locate() depends only on the slot's radial component and its table -- never on the
  // channel.  The padding path above already relies on that; the real-slot path did
  // not, and recomputed it once per (slot, channel): 138 x 100 = 13,800 calls per atom
  // where 138 will do.  Same inputs, same outputs, so the result is bit-identical.
  for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
    if (nlist[i * n_slots + s] < 0) { sSIdx[s] = 0; sSTv[s] = 0.0; continue; }
    locate(sR[s * SE_A_ND], sSIdx[s], sSTv[s], mytab[sSlotNb[s]]);
  }
  __syncthreads();

  for (int ch = threadIdx.x; ch < M; ch += blockDim.x) {
    DPCE_FP sum[SE_A_ND] = {0.0, 0.0, 0.0, 0.0};
    for (int s = 0; s < n_slots; ++s) {
      // A slot is real only if it has a neighbour AND that neighbour is inside the
      // cutoff *now*.  With a skin those differ: the list carries neighbours out to
      // rcut+skin, and the ones that have drifted past rcut must contribute nothing --
      // the table lookup clamps beyond rcut rather than returning zero, so skipping
      // them is what makes the wide list exact rather than merely close.
      if (nlist[i * n_slots + s] < 0 || !mask[i * n_slots + s]) continue;
      const SeATab& T = mytab[sSlotNb[s]];
      const int idx = sSIdx[s];
      const DPCE_FP t = sSTv[s];
      DPCE_FP g, dg;
      poly(T, idx, ch, t, g, dg);
#pragma unroll
      for (int c = 0; c < SE_A_ND; ++c) sum[c] += sR[s * SE_A_ND + c] * g;
    }
    for (int b = 0; b < ntypes; ++b) {
      if (sPad[b] == 0) continue;
      DPCE_FP g, dg;
      poly(mytab[b], sIdx[b], ch, sPadT[b], g, dg);
      const DPCE_FP* rp = sR + sFirst[b] * SE_A_ND;
#pragma unroll
      for (int c = 0; c < SE_A_ND; ++c)
        sum[c] += (DPCE_FP)sPad[b] * rp[c] * g;
    }
#pragma unroll
    for (int c = 0; c < SE_A_ND; ++c)
      A[((size_t)i * SE_A_ND + c) * M + ch] = sum[c] * inv_nslot;
  }
  (void)sel;
}

static __global__ void k_D(const DPCE_FP* __restrict__ A, int M, int axis, DPCE_FP inv_axis,
                    DPCE_FP* __restrict__ D) {
  extern __shared__ DPCE_FP sA[];
  int i = blockIdx.x;
  for (int q = threadIdx.x; q < SE_A_ND * M; q += blockDim.x)
    sA[q] = A[(size_t)i * SE_A_ND * M + q];
  __syncthreads();
  DPCE_FP* Di = D + (size_t)i * M * axis;
  const int total = M * axis;
  for (int q = threadIdx.x; q < total; q += blockDim.x) {
    // q/axis and q%axis without an integer divide: multiply by the reciprocal and
    // correct, the same trick locate() uses for the table index.  1/axis is exact only
    // for powers of two, so the correction is load-bearing, not defensive.
    int k = (int)((DPCE_FP)q * inv_axis);
    int l = q - k * axis;
    if (l < 0) { --k; l += axis; }
    else if (l >= axis) { ++k; l -= axis; }
    DPCE_FP acc = 0.0;
#pragma unroll
    for (int c = 0; c < SE_A_ND; ++c) acc += sA[c * M + k] * sA[c * M + l];
    Di[q] = acc;
  }
}

static __global__ void k_T(const DPCE_FP* __restrict__ A, const DPCE_FP* __restrict__ U,
                    int M, int axis, DPCE_FP inv_M, DPCE_FP inv_nslot,
                    DPCE_FP* __restrict__ T) {
  extern __shared__ DPCE_FP sh[];
  DPCE_FP* sA = sh;                       // SE_A_ND*M
  DPCE_FP* sU = sh + SE_A_ND * M;         // M*(axis+1), padded
  // sU is stored with a stride of axis+1 rather than axis.  Both inner loops walk it
  // with a row stride: sU[ch*axis + l] over l, and sU[k*axis + ch] over k.  A stride of
  // 16 doubles lands every lane of a warp on one of two shared-memory banks -- a
  // 16-way conflict on the loop that runs for every output.  17 is coprime with 32, so
  // the same two loops become conflict-free.
  const int us = axis + 1;
  int i = blockIdx.x;
  for (int q = threadIdx.x; q < SE_A_ND * M; q += blockDim.x)
    sA[q] = A[(size_t)i * SE_A_ND * M + q];
  // read U straight through and scatter into the padded layout: a row-at-a-time loop
  // leaves 16 of 256 threads active and costs more than the conflict it removes
  for (int q = threadIdx.x; q < M * axis; q += blockDim.x) {
    const int r = q / axis, l = q - r * axis;
    sU[r * us + l] = U[(size_t)i * M * axis + q];
  }
  __syncthreads();
  const int total = SE_A_ND * M;
  for (int q = threadIdx.x; q < total; q += blockDim.x) {
    int c = (int)((DPCE_FP)q * inv_M);
    int ch = q - c * M;
    if (ch < 0) { --c; ch += M; }
    else if (ch >= M) { ++c; ch -= M; }
    DPCE_FP acc = 0.0;
    for (int l = 0; l < axis; ++l) acc += sA[c * M + l] * sU[ch * us + l];
    if (ch < axis)
      for (int k = 0; k < M; ++k) acc += sA[c * M + k] * sU[k * us + ch];
    T[(size_t)i * SE_A_ND * M + q] = acc * inv_nslot;
  }
}

// warp per slot, lane per channel, shuffle reduce; then q = dE/dd in place.
// Padding slots are skipped outright: each slot's sums are written to that slot's own
// dER and the q loop below skips every empty slot, so their work is thrown away.
// (Not true of k_A, where padding does contribute and must be folded.)
// MT is the channel loop unrolled as MT tiles of 32 lanes -- a compile-time trip count
// with a runtime guard, so any M works and the common widths get a fully unrolled loop.
// This is the guide's "common fast path template and tail handling": the planner picks
// the bucket, the kernel's guard handles the remainder.
template <int MT>
static __global__ void k_q_t(const DPCE_FP* __restrict__ T, const DPCE_FP* __restrict__ R,
                    const int* __restrict__ nlist, const uint8_t* __restrict__ mask,
                    const DPCE_FP* __restrict__ rij,
                    const int* __restrict__ ctype, const DPCE_FP* __restrict__ t_std,
                    const SeATab* __restrict__ tabs,
                    const int32_t* __restrict__ slot_nb, int ntypes, int n_slots,
                    int M, DPCE_FP rmin, DPCE_FP rmax,
                    DPCE_FP* __restrict__ dER) {
  extern __shared__ char smem[];
  DPCE_FP*  sT      = (DPCE_FP*)smem;                                // SE_A_ND*M
  DPCE_FP*  sR      = sT + SE_A_ND * M;                             // n_slots*SE_A_ND
  DPCE_FP*  sStd    = sR + (size_t)n_slots * SE_A_ND;               // n_slots*SE_A_ND
  SeATab*  sTabs   = (SeATab*)(sStd + (size_t)n_slots * SE_A_ND);  // ntypes*ntypes
  int32_t* sSlotNb = (int32_t*)(sTabs + (size_t)ntypes * ntypes);  // n_slots

  int i = blockIdx.x;
  const int ct = ctype[i];
  const size_t nd_m = (size_t)n_slots * SE_A_ND;
  for (int q = threadIdx.x; q < SE_A_ND * M; q += blockDim.x)
    sT[q] = T[(size_t)i * SE_A_ND * M + q];
  for (int q = threadIdx.x; q < (int)nd_m; q += blockDim.x)
    sR[q] = R[(size_t)i * nd_m + q];
  // The centre type's t_std block is the only part of the table k_q touches; hoisting
  // it turns the per-slot normalisation loads into shared-memory reads.
  for (int q = threadIdx.x; q < (int)nd_m; q += blockDim.x)
    sStd[q] = t_std[(size_t)ct * nd_m + q];
  for (int q = threadIdx.x; q < ntypes * ntypes; q += blockDim.x)
    sTabs[q] = tabs[q];
  for (int q = threadIdx.x; q < n_slots; q += blockDim.x)
    sSlotNb[q] = slot_nb[q];
  __syncthreads();
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nwarp = blockDim.x / 32;
  for (int s = warp; s < n_slots; s += nwarp) {
    if (nlist[i * n_slots + s] < 0) continue;
    if (!mask[i * n_slots + s]) {
      // In the list but outside the cutoff now.  Zero its gradient rather than just
      // skipping: k_fv_center/k_fv_scatter select on `nlist >= 0` alone and would
      // otherwise pick up whatever the previous step left here.
      if (lane == 0) {
        DPCE_FP* o = dER + ((size_t)i * n_slots + s) * SE_A_ND;
#pragma unroll
        for (int c = 0; c < SE_A_ND; ++c) o[c] = 0.0;
      }
      continue;
    }
    const SeATab& Tb = sTabs[ct * ntypes + sSlotNb[s]];
    DPCE_FP r0 = sR[s * SE_A_ND];
    int idx; DPCE_FP t;
    locate(r0, idx, t, Tb);
    DPCE_FP sum[4] = {0.0, 0.0, 0.0, 0.0}, Csub = 0.0;
    // Outer loop over groups of MT tiles, inner fully unrolled by the compile-time MT;
    // the guard covers the remainder, so any M is correct.  Stepping by MT*32 in the
    // OUTER loop (rather than letting the inner one run past M) matters: keying the
    // unrolled loop off `lane` alone leaves most lanes in the tail for M=100.
    for (int base = 0; base < M; base += MT * 32) {
#pragma unroll
      for (int it = 0; it < MT; ++it) {
        const int ch = base + lane + it * 32;
        if (ch >= M) continue;
        DPCE_FP g, dg;
        poly(Tb, idx, ch, t, g, dg);
        DPCE_FP rr = 0.0;
#pragma unroll
        for (int c = 0; c < SE_A_ND; ++c) {
          sum[c] += sT[c * M + ch] * g;
          rr += sR[s * SE_A_ND + c] * sT[c * M + ch];
        }
        Csub += rr * dg;
      }
    }
#pragma unroll
    for (int c = 0; c < SE_A_ND; ++c)
      for (int off = 16; off > 0; off >>= 1)
        sum[c] += __shfl_down_sync(0xffffffffu, sum[c], off);
    for (int off = 16; off > 0; off >>= 1)
      Csub += __shfl_down_sync(0xffffffffu, Csub, off);
    if (lane == 0) {
      DPCE_FP* o = dER + ((size_t)i * n_slots + s) * SE_A_ND;
#pragma unroll
      for (int c = 0; c < SE_A_ND; ++c) o[c] = sum[c];
      o[0] += Csub;
    }
  }
  __syncthreads();
  // q = a f' u + g b + g'(b.d) u
  for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
    if (nlist[i * n_slots + s] < 0 || !mask[i * n_slots + s]) continue;
    const DPCE_FP* d = rij + (i * n_slots + s) * 3;
    DPCE_FP r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    DPCE_FP w, dw;
    switch5(r, rmin, rmax, w, dw);
    DPCE_FP fp = dw / r - w / (r * r);
    DPCE_FP g = w / (r * r),
             gp = dw / (r * r) - (DPCE_FP)2 * w / (r * r * r);
    DPCE_FP u[3] = {d[0] / r, d[1] / r, d[2] / r};
    // dER[0] is the radial gradient `a`; dER[1..3] are the angular ones `b`
    DPCE_FP* e = dER + ((size_t)i * n_slots + s) * SE_A_ND;
    const DPCE_FP* sd = sStd + s * SE_A_ND;
    DPCE_FP a = e[0] / sd[0];
    DPCE_FP b[3], bd = 0.0;
#pragma unroll
    for (int c = 1; c < SE_A_ND; ++c) {
      b[c - 1] = e[c] / sd[c];
      bd += b[c - 1] * d[c - 1];
    }
#pragma unroll
    for (int k = 0; k < 3; ++k)
      e[k] = a * fp * u[k] + g * b[k] + gp * bd * u[k];
  }
}

// Threads cooperating on one atom in the force/virial passes.  The launch is
// `(n*FV_SPLIT + 127) / 128` blocks of 128, so FV_SPLIT sets the grid: at 4 this was
// 81 blocks on 72 SMs, i.e. barely one block per SM, each thread walking ~35 slots
// serially -- nsight compute measured 2.9% compute utilisation on k_fv_center.
#ifndef FV_SPLIT
#define FV_SPLIT 4
#endif
static __global__ void k_fv_center(const DPCE_FP* __restrict__ q,
                            const int* __restrict__ nlist, int nloc, int n_slots,
                            DPCE_FP* __restrict__ F) {
  __shared__ DPCE_FP part[128 / FV_SPLIT][FV_SPLIT][3];
  int tid = threadIdx.x;
  int lane = tid % FV_SPLIT;
  int i = blockIdx.x * (blockDim.x / FV_SPLIT) + tid / FV_SPLIT;
  DPCE_FP fx = 0.0, fy = 0.0, fz = 0.0;
  if (i < nloc) {
    for (int s = lane; s < n_slots; s += FV_SPLIT) {
      if (nlist[i * n_slots + s] < 0) continue;
      fx += q[(i * n_slots + s) * 4 + 0];
      fy += q[(i * n_slots + s) * 4 + 1];
      fz += q[(i * n_slots + s) * 4 + 2];
    }
  }
  part[tid / FV_SPLIT][lane][0] = fx;
  part[tid / FV_SPLIT][lane][1] = fy;
  part[tid / FV_SPLIT][lane][2] = fz;
  __syncthreads();
  if (lane == 0 && i < nloc) {
    DPCE_FP sx = 0.0, sy = 0.0, sz = 0.0;
    for (int k = 0; k < FV_SPLIT; ++k) {
      sx += part[tid / FV_SPLIT][k][0];
      sy += part[tid / FV_SPLIT][k][1];
      sz += part[tid / FV_SPLIT][k][2];
    }
    F[i * 3] = sx; F[i * 3 + 1] = sy; F[i * 3 + 2] = sz;
  }
}

static __global__ void k_fv_scatter(const DPCE_FP* __restrict__ q,
                             const int* __restrict__ nlist, int nloc, int n_slots,
                             DPCE_FP* __restrict__ F) {
  int tid = threadIdx.x;
  int lane = tid % FV_SPLIT;
  int i = blockIdx.x * (blockDim.x / FV_SPLIT) + tid / FV_SPLIT;
  if (i >= nloc) return;
  for (int s = lane; s < n_slots; s += FV_SPLIT) {
    int j = nlist[i * n_slots + s];
    if (j < 0) continue;
    atomicAdd(&F[j * 3],     -q[(i * n_slots + s) * 4 + 0]);
    atomicAdd(&F[j * 3 + 1], -q[(i * n_slots + s) * 4 + 1]);
    atomicAdd(&F[j * 3 + 2], -q[(i * n_slots + s) * 4 + 2]);
  }
}

static __global__ void k_virial(const DPCE_FP* __restrict__ q,
                         const int* __restrict__ nlist,
                         const DPCE_FP* __restrict__ rij, int nloc, int n_slots,
                         DPCE_FP* __restrict__ partial) {
  __shared__ DPCE_FP sh[9 * 32];
  int tid = threadIdx.x;
  for (int k = tid; k < 9 * 32; k += blockDim.x) sh[k] = 0.0;
  __syncthreads();
  DPCE_FP v[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  int i = blockIdx.x * blockDim.x + tid;
  if (i < nloc) {
    for (int s = 0; s < n_slots; ++s) {
      if (nlist[i * n_slots + s] < 0) continue;
      const DPCE_FP* qq = q + (i * n_slots + s) * 4;
      const DPCE_FP* dd = rij + (i * n_slots + s) * 3;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) v[a * 3 + b] -= qq[a] * dd[b];
    }
  }
  for (int k = 0; k < 9; ++k) {
    for (int off = 16; off > 0; off >>= 1)
      v[k] += __shfl_down_sync(0xffffffffu, v[k], off);
    if ((tid & 31) == 0) atomicAdd(&sh[k * 32 + (tid >> 5)], v[k]);
  }
  __syncthreads();
  if (tid < 9) {
    DPCE_FP acc = 0.0;
    for (int w = 0; w < 32; ++w) acc += sh[tid * 32 + w];
    partial[blockIdx.x * 9 + tid] = acc;
  }
}

static __global__ void k_virial_finish(const DPCE_FP* __restrict__ partial, int nblk,
                                DPCE_FP* __restrict__ V) {
  int k = threadIdx.x;
  if (k >= 9) return;
  DPCE_FP acc = 0.0;
  for (int b = 0; b < nblk; ++b) acc += partial[b * 9 + k];
  V[k] = acc;
}

// ---------------------------------------------------------------- MLP embedding (G5)
// x[e] = R[center(e), off_nb + slot(e), 0] -- the scalar distance of each edge of the
// group.  Atoms are type-sorted, so the center block is contiguous.
static __global__ void k_mlp_gather(const DPCE_FP* __restrict__ R, DPCE_FP* __restrict__ x,
                             int off_ct, int off_nb, int sel_nb, int n_slots,
                             int n_dim, long m) {
  long e = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (e >= m) return;
  long i = off_ct + e / sel_nb;
  long s = off_nb + e % sel_nb;
  x[e] = R[(i * n_slots + s) * n_dim + 0];
}

// y[e, :] -> G[center(e), off_nb + slot(e), :]
static __global__ void k_mlp_scatter(const DPCE_FP* __restrict__ y,
                              DPCE_FP* __restrict__ G, int off_ct, int off_nb,
                              int sel_nb, int n_slots, int M, long m) {
  long e = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (e >= m) return;
  long i = off_ct + e / sel_nb;
  long s = off_nb + e % sel_nb;
  for (int k = 0; k < M; ++k) G[(i * n_slots + s) * M + k] = y[e * M + k];
}

__device__ __forceinline__ DPCE_FP mlp_sig(DPCE_FP x) {
  return (DPCE_FP)1 / ((DPCE_FP)1 + exp(-x));
}

static __global__ void k_act_mlp(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                          long n, int op) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  DPCE_FP x = s[i];
  if (op == 8) d[i] = tanh(x);
  else if (op == 9) d[i] = mlp_sig(x);
  else d[i] = x * mlp_sig(x);
}

static __global__ void k_bias(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ s,
                       const DPCE_FP* __restrict__ b, long rows, long cols) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= rows * cols) return;
  d[i] = s[i] + b[i % cols];
}

static __global__ void k_add2(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ a,
                       const DPCE_FP* __restrict__ b, long n) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i < n) d[i] = a[i] + b[i];
}

static __global__ void k_concat2(DPCE_FP* __restrict__ d, const DPCE_FP* __restrict__ a,
                          const DPCE_FP* __restrict__ b, long rows, long ca,
                          long cb) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= rows * (ca + cb)) return;
  long r = i / (ca + cb), c = i % (ca + cb);
  d[i] = (c < ca) ? a[r * ca + c] : b[r * cb + c - ca];
}

// A[c][k] = (1/n_slots) * sum_slots R[s][c] * G[s][k]   (same shape as the tabulated k_A)
static __global__ void k_A_from_G(const DPCE_FP* __restrict__ R,
                           const DPCE_FP* __restrict__ G, int n_slots, int n_dim,
                           int M, DPCE_FP inv_nslot, DPCE_FP* __restrict__ A) {
  extern __shared__ DPCE_FP sR[];
  int i = blockIdx.x;
  for (int q = threadIdx.x; q < n_slots * n_dim; q += blockDim.x)
    sR[q] = R[i * n_slots * n_dim + q];
  __syncthreads();
  int ch = threadIdx.x;
  if (ch >= M) return;
  DPCE_FP sum[4] = {0.0, 0.0, 0.0, 0.0};
  for (int s = 0; s < n_slots; ++s) {
    DPCE_FP g = G[(i * n_slots + s) * M + ch];
    for (int c = 0; c < n_dim; ++c) sum[c] += sR[s * n_dim + c] * g;
  }
  for (int c = 0; c < n_dim; ++c) A[(i * n_dim + c) * M + ch] = sum[c] * inv_nslot;
}

/* Pick the channel tile the model's width calls for.  The buckets are the widths that
 * actually occur; anything wider takes the largest, whose outer loop still covers it.
 * This is the template half of "common fast path template and tail handling" -- the
 * tail is the guard inside the kernel, not a separate code path. */
static int k_q_launch(const DPCE_FP* T, const DPCE_FP* R, const int* nlist,
                      const uint8_t* mask,
                      const DPCE_FP* rij, const int* ctype, const DPCE_FP* t_std,
                      const SeATab* tabs, const int32_t* slot_nb, int ntypes,
                      int n_slots, int M, DPCE_FP rmin, DPCE_FP rmax, DPCE_FP* dER,
                      int grid, int threads, size_t shmem, cudaStream_t st) {
#define KQ_LAUNCH(TILE) \
  k_q_t<TILE><<<grid, threads, shmem, st>>>(T, R, nlist, mask, rij, ctype, t_std, tabs, \
                                            slot_nb, ntypes, n_slots, M, rmin, rmax, \
                                            dER)
  // MT is the channel unroll factor, and it is what sets the register pressure: the
  // unrolled body keeps 4 x (6 coefficients + g + dg + rr) live at once.  nsight
  // compute puts k_q at 85 registers/thread and 37.5% occupancy, register-limited --
  // but forcing the compiler down with __launch_bounds__ spilled and measured ~2x
  // slower, so the pressure has to come off algorithmically.  DPCE_KQ_MT overrides
  // the bucket for that sweep.
  const char* mt_env = getenv("DPCE_KQ_MT");
  int mt = mt_env ? atoi(mt_env) : 0;
  if (mt == 1)       { KQ_LAUNCH(1); }
  else if (mt == 2)  { KQ_LAUNCH(2); }
  else if (mt == 4)  { KQ_LAUNCH(4); }
  else if (mt == 8)  { KQ_LAUNCH(8); }
  else if (mt == 16) { KQ_LAUNCH(16); }
  else if (M <= 32)       { KQ_LAUNCH(1); }
  else if (M <= 64)  { KQ_LAUNCH(2); }
  else if (M <= 128) { KQ_LAUNCH(4); }
  else if (M <= 256) { KQ_LAUNCH(8); }
  else               { KQ_LAUNCH(16); }
#undef KQ_LAUNCH
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------- host side
struct SeA {
  DpceSeAHdr h;
  std::vector<int32_t> sel;       // per-neighbour-type slot counts
  int32_t* d_sel = nullptr;
  std::vector<SeATab> tabs;
  SeATab* d_tabs = nullptr;
  int32_t* d_slot_nb = nullptr;
  const DPCE_FP* d_avg = nullptr;
  const DPCE_FP* d_std = nullptr;
  std::vector<void*> tab_dev;
  DPCE_FP *d_R = nullptr, *d_A = nullptr, *d_T = nullptr, *d_dER = nullptr;
  DPCE_FP *d_F = nullptr, *d_Vp = nullptr;
  // --- MLP embedding (G5) ---
  std::vector<SeANode> mnodes;
  std::vector<SeAGroup> mgroups;
  std::vector<int64_t> mbufsz;      // max size of each sub-DAG buffer
  SeANode* d_mnodes = nullptr;
  SeAGroup* d_mgroups = nullptr;
  std::vector<void*> mbuf;          // device sub-DAG buffers
  DPCE_FP* d_G = nullptr;            // [n, n_slots, M]
  int* d_ct_off = nullptr;          // [ntypes+1] center-type offsets
  std::vector<int32_t> ctoff_h;
  std::vector<void*> tdev;          // MLP weight tensors, indexed by node
  int nodes_per_group = 0;
  cublasHandle_t blas = nullptr;
  int* d_nlist = nullptr;      // staging for the *_host entry points
  DPCE_FP* d_rij = nullptr;
  int* d_ctype = nullptr;
  DPCE_FP* d_D = nullptr;
  DPCE_FP* d_dd = nullptr;          // cotangent staging (device-resident chain)
  // --- device-resident neighbour list -----------------------------------------
  // The v1.4 nlist ABI takes host pointers and copies nl/rij back, which costs ~10 MB
  // of PCIe per call for a 2592-atom box.  This workspace lets the list be built
  // straight into the module's own d_nlist/d_rij: the coordinates go up (62 kB) and
  // nothing comes back.  Sized lazily from the box, since the cell count depends on it.
  double* d_wpos = nullptr;        // wrapped coordinates      [n, 3]
  double* d_wbox = nullptr;        // box                      [9]
  double* d_winv = nullptr;        // box inverse              [9]
  int*    d_wncell = nullptr;      // cells per axis           [3]
  int*    d_wcc = nullptr;         // per-cell counts          [ncell_tot]
  int*    d_wcs = nullptr;         // per-cell start offsets   [ncell_tot + 1]
  int*    d_wcur = nullptr;        // scatter cursors          [ncell_tot]
  int*    d_wca = nullptr;         // cell -> atom             [n]
  int*    d_wovf = nullptr;        // shared-memory capacity overflow flag
  int*    d_wnc = nullptr;         // candidates per centre    [n]
  // --- Verlet skin -------------------------------------------------------------------
  // Rebuilding the neighbour list is, after the table lookups, the largest descriptor
  // cost -- and at dt = 1 fs an atom moves ~0.002 A in a step, so almost every rebuild
  // produces the same list.  With a skin the list is rebuilt only when something could
  // have changed the answer: the box moved, or some atom moved more than half the skin.
  // Between rebuilds the stored (neighbour, periodic shift) pairs are reused and the
  // pair vectors are recomputed from the *current* positions -- so the forces are those
  // of the current configuration, never of the one the list was built from.
  int32_t* d_nlsh = nullptr;       // packed periodic shift per slot  [n, n_slots]
  uint8_t* d_nlmask = nullptr;     // 1 if that slot's pair is inside rcut *now*
  double*  d_wpos_ref = nullptr;   // wrapped positions at the last build  [n, 3]
  float*   d_wmaxd2 = nullptr;     // scratch: max squared displacement
  int*     d_rebuild = nullptr;    // 1 when the list must be rebuilt this step
  int*     d_nl_builds = nullptr;  // diagnostic: how often kn_nlist actually ran
  // Pageable host memory makes cudaMemcpyAsync synchronous: the driver has to
  // stage it, and that serialises the step.  These two values are uploaded every
  // step, so they get pinned memory of their own.
  int*     h_flag = nullptr;
  float*   h_zero = nullptr;
  int      nl_built = 0;
  int      skin_ready = 0;
  double   box_ref[9];             // box at the reference snapshot
  double   box_build[9];           // box the list was actually built at
  double   skin = 0.0;             // build radius is rcut + skin
  long    w_ncell_tot = 0;         // current workspace capacity, in cells
  std::vector<double> wpos_h;      // host staging for the wrap (avoids a malloc per call)
  // Our own stream -- see the note in dpce_generic.cu: the legacy default stream carries
  // an implicit barrier against every other stream in the process.
  cudaStream_t st = nullptr;
  bool owns_stream = true;
  int natoms = 0, nblk_virial = 0;
  size_t sh_A = 0, sh_T = 0, sh_q = 0, sh_D = 0;
};

// The graph stores a table as [segment][channel][6 coefficients].  The kernel reads it
// as one DPCE_V4 (c0..c3) plus one DPCE_V2 (c4,c5) per channel, which needs the
// coefficient-major grouping the v1.4 engine builds at load time.  Repacking here keeps
// the inner loop at two loads per (edge, channel) instead of six.
static void repack_coef_major(const double* src, DPCE_FP* dst, int nseg, int M) {
  /* `src` is the file image, which is always float64; `dst` is the engine's
   * layout in its own compute dtype, so the cast happens in the repack. */
  for (int i = 0; i < nseg; ++i) {
    const double* s = src + (size_t)i * M * 6;
    DPCE_FP* d = dst + (size_t)i * M * 6;
    for (int ch = 0; ch < M; ++ch) {
      for (int c = 0; c < 4; ++c) d[ch * 4 + c] = s[ch * 6 + c];
      for (int c = 0; c < 2; ++c) d[4 * M + ch * 2 + c] = s[ch * 6 + 4 + c];
    }
  }
}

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

extern "C" const char* dpce_se_a_error(void) { return g_err; }

extern "C" void* dpce_se_a_create(const char* se_a_path, const char* tensors_path,
                                  int natoms) {
  std::vector<char> blob, tbin;
  if (read_file(se_a_path, blob) < 0 || read_file(tensors_path, tbin) < 0)
    return nullptr;
  SeA* s = new SeA();
  if (cudaStreamCreateWithFlags(&s->st, cudaStreamNonBlocking) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "stream create failed");
    delete s;
    return nullptr;
  }
  size_t off = 0;
  memcpy(&s->h, blob.data(), sizeof(DpceSeAHdr));
  off += sizeof(DpceSeAHdr);
  if (s->h.magic != DPCE_SE_A_MAGIC) {
    snprintf(g_err, sizeof(g_err), "bad se_a magic 0x%08x", s->h.magic);
    delete s;
    return nullptr;
  }
  if (s->h.version != DPCE_SE_A_VERSION ||
      (s->h.kind != DPCE_SE_A_KIND_TABULATED && s->h.kind != DPCE_SE_A_KIND_MLP)) {
    snprintf(g_err, sizeof(g_err), "se_a version %u kind %d unsupported",
             s->h.version, s->h.kind);
    delete s;
    return nullptr;
  }
  int nt = s->h.ntypes, ntab = s->h.n_tables;
  const bool is_mlp = (s->h.kind == DPCE_SE_A_KIND_MLP);
  int nsl = s->h.n_slots, nd = s->h.n_dim, M = s->h.M, ax = s->h.axis;
  // the force / virial kernels index q with a stride of n_dim == 4 (se_e2_a geometry)
  if (nd != 4) {
    snprintf(g_err, sizeof(g_err), "n_dim %d unsupported (se_e2_a is 4)", nd);
    delete s;
    return nullptr;
  }
  if (nt <= 0 || (!is_mlp && ntab != nt * nt) || nsl <= 0 || M <= 0 || ax <= 0 ||
      ax > M) {
    snprintf(g_err, sizeof(g_err), "inconsistent se_a header (ntypes=%d n_tables=%d "
             "n_slots=%d M=%d axis=%d)", nt, ntab, nsl, M, ax);
    delete s;
    return nullptr;
  }
  s->natoms = natoms;
  s->sel.resize(nt);
  memcpy(s->sel.data(), blob.data() + off, nt * 4);
  off += nt * 4;
  // The two kinds have different sections after `sel`; parse the tabulated one only
  // for the tabulated kind, or the MLP section would be read 112 bytes too far.
  std::vector<int32_t> ct, nb, ns, ch;
  std::vector<double> ti;      /* file is float64; cast into SeATab below */
  std::vector<int64_t> toff, tbytes;
  int64_t avg_off = 0, std_off = 0;
  std::vector<int32_t> slot_nb(nsl, -1);
  if (!is_mlp) {
    ct.resize(ntab); nb.resize(ntab); ns.resize(ntab); ch.resize(ntab);
    memcpy(ct.data(), blob.data() + off, ntab * 4); off += ntab * 4;
    memcpy(nb.data(), blob.data() + off, ntab * 4); off += ntab * 4;
    memcpy(ns.data(), blob.data() + off, ntab * 4); off += ntab * 4;
    memcpy(ch.data(), blob.data() + off, ntab * 4); off += ntab * 4;
    ti.resize(6 * ntab);
    memcpy(ti.data(), blob.data() + off, 6 * ntab * sizeof(double));
    off += 6 * ntab * sizeof(double);
    toff.resize(ntab); tbytes.resize(ntab);
    memcpy(toff.data(), blob.data() + off, ntab * 8); off += ntab * 8;
    memcpy(&avg_off, blob.data() + off, 8); off += 8;
    memcpy(&std_off, blob.data() + off, 8); off += 8;
    memcpy(tbytes.data(), blob.data() + off, ntab * 8); off += ntab * 8;
    s->tabs.resize(ntab);
    s->tab_dev.resize(ntab, nullptr);
  }
  if (is_mlp) {
    // --- MLP embedding section -------------------------------------------
    int ng = ntab;                       // n_tables carries the group count
    std::vector<int32_t> gct(ng), gnb(ng), gfb(ng), gob(ng);
    std::vector<int64_t> gm(ng);
    memcpy(gct.data(), blob.data() + off, ng * 4); off += ng * 4;
    memcpy(gnb.data(), blob.data() + off, ng * 4); off += ng * 4;
    memcpy(gfb.data(), blob.data() + off, ng * 4); off += ng * 4;
    memcpy(gob.data(), blob.data() + off, ng * 4); off += ng * 4;
    memcpy(gm.data(), blob.data() + off, ng * 8); off += ng * 8;
    memcpy(&avg_off, blob.data() + off, 8); off += 8;
    memcpy(&std_off, blob.data() + off, 8); off += 8;
    // `gfb` is the per-group buffer COUNT; the node indices are global, so the flat
    // size list covers every group's buffers
    int nbuf = 0;
    for (int i = 0; i < ng; ++i) nbuf += gfb[i];
    if (ng <= 0 || nbuf <= 0 || nbuf > 65536) {
      snprintf(g_err, sizeof(g_err), "mlp section: %d groups, %d buffers", ng, nbuf);
      return nullptr;
    }
    s->mbufsz.assign(nbuf, 0);
    memcpy(s->mbufsz.data(), blob.data() + off, (size_t)nbuf * 8);
    off += (size_t)nbuf * 8;
    for (int gg = 0; gg < ng; ++gg) {
      SeAGroup G;
      G.center_type = gct[gg]; G.neighbor_type = gnb[gg];
      G.first_buf = gfb[gg]; G.out_buf = gob[gg]; G.m = gm[gg];
      s->mgroups.push_back(G);
    }
    // every group has the same node structure; ship one copy and index into it
    int nodes_per_group = s->h.pad;      // written by ir/seabin.py
    if (nodes_per_group <= 0) {
      snprintf(g_err, sizeof(g_err), "mlp section has no nodes");
      return nullptr;
    }
    s->mnodes.resize((size_t)nodes_per_group * ng);
    memcpy(s->mnodes.data(), blob.data() + off,
           s->mnodes.size() * sizeof(SeANode));
    off += s->mnodes.size() * sizeof(SeANode);
    for (size_t i = 0; i < s->mnodes.size(); ++i)
      if (s->mnodes[i].op != 2 && s->mnodes[i].op != 3 && s->mnodes[i].op != 4 &&
          s->mnodes[i].op != 8 && s->mnodes[i].op != 9 && s->mnodes[i].op != 10 &&
          s->mnodes[i].op != 12) {
        snprintf(g_err, sizeof(g_err), "mlp section: unsupported op %d",
                 s->mnodes[i].op);
        return nullptr;
      }
    size_t nstat = (size_t)nt * nsl * nd;      /* elements, not bytes */
    void* a = nullptr; void* b = nullptr;
    if (upload_as_fp(tbin.data() + avg_off, nstat, &a) != 0 ||
        upload_as_fp(tbin.data() + std_off, nstat, &b) != 0) {
      snprintf(g_err, sizeof(g_err), "descriptor statistics upload failed");
      return nullptr;
    }
    s->d_avg = (const DPCE_FP*)a; s->d_std = (const DPCE_FP*)b;
    if (cudaMalloc(&s->d_mnodes, s->mnodes.size() * sizeof(SeANode)) != cudaSuccess ||
        cudaMemcpy(s->d_mnodes, s->mnodes.data(),
                   s->mnodes.size() * sizeof(SeANode), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMalloc(&s->d_mgroups, ng * sizeof(SeAGroup)) != cudaSuccess ||
        cudaMemcpy(s->d_mgroups, s->mgroups.data(), ng * sizeof(SeAGroup),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      snprintf(g_err, sizeof(g_err), "mlp parameter upload failed");
      return nullptr;
    }
    s->mbuf.assign(nbuf, nullptr);
    for (int i = 0; i < nbuf; ++i)
      if (cudaMalloc(&s->mbuf[i], (size_t)s->mbufsz[i] * sizeof(DPCE_FP)) != cudaSuccess) {
        snprintf(g_err, sizeof(g_err), "mlp buffer %d allocation failed", i);
        return nullptr;
      }
    long n0 = natoms;
    if (cudaMalloc(&s->d_G, (size_t)n0 * nsl * M * sizeof(DPCE_FP)) != cudaSuccess) {
      snprintf(g_err, sizeof(g_err), "mlp G buffer allocation failed");
      return nullptr;
    }
    if (cudaMalloc(&s->d_ct_off, (nt + 1) * 4) != cudaSuccess) {
      snprintf(g_err, sizeof(g_err), "center-type offsets allocation failed");
      return nullptr;
    }
    // m = n_ct * sel[nb], so the per-type atom counts come back out of the group sizes
    std::vector<int32_t> ctoff(nt + 1, 0);
    for (int gg = 0; gg < ng; ++gg) {
      int nb = s->mgroups[gg].neighbor_type;
      int sl = s->sel[nb];
      int nct = (sl > 0) ? (int)(s->mgroups[gg].m / sl) : 0;
      int ct0 = s->mgroups[gg].center_type;
      if (nct > ctoff[ct0 + 1]) ctoff[ct0 + 1] = nct;
    }
    for (int k = 0; k < nt; ++k) ctoff[k + 1] += ctoff[k];
    if (ctoff[nt] != natoms) {
      snprintf(g_err, sizeof(g_err), "mlp: per-type counts sum to %d, expected %d",
               ctoff[nt], natoms);
      return nullptr;
    }
    {
      std::vector<int64_t> moff(s->mnodes.size()), mby(s->mnodes.size());
      memcpy(moff.data(), blob.data() + off, s->mnodes.size() * 8);
      off += s->mnodes.size() * 8;
      memcpy(mby.data(), blob.data() + off, s->mnodes.size() * 8);
      off += s->mnodes.size() * 8;
      s->tdev.assign(s->mnodes.size(), nullptr);
      for (size_t i = 0; i < s->mnodes.size(); ++i) {
        if (mby[i] <= 0) continue;
        void* d = nullptr;
        if (upload_as_fp(tbin.data() + moff[i], (size_t)mby[i] / 8, &d) != 0) {
          snprintf(g_err, sizeof(g_err), "mlp weight %zu upload failed", i);
          return nullptr;
        }
        s->tdev[i] = d;
      }
    }
    s->ctoff_h = ctoff;
    s->nodes_per_group = nodes_per_group;
    if (cublasCreate(&s->blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(s->blas, s->st) != CUBLAS_STATUS_SUCCESS) {
      snprintf(g_err, sizeof(g_err), "cublasCreate failed (mlp)");
      return nullptr;
    }
    if (cudaMemcpy(s->d_ct_off, ctoff.data(), (nt + 1) * 4,
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      snprintf(g_err, sizeof(g_err), "center-type offsets upload failed");
      return nullptr;
    }
  } else {
  for (int i = 0; i < ntab; ++i) {
    SeATab& t = s->tabs[i];
    t.ct = ct[i]; t.nb = nb[i]; t.nseg = ns[i]; t.channels = ch[i];
    t.lower = ti[6 * i + 0]; t.upper = ti[6 * i + 1]; t.mx = ti[6 * i + 2];
    t.st0 = ti[6 * i + 3]; t.st1 = ti[6 * i + 4];
    if (!(t.st0 > 0 && t.st1 > 0) || !(t.lower < t.upper && t.upper < t.mx)) {
      snprintf(g_err, sizeof(g_err), "table %d has a malformed grid", i);
      return nullptr;
    }
    t.inv_st0 = 1.0 / t.st0; t.inv_st1 = 1.0 / t.st1;
    t.first = (int)((t.upper - t.lower) / t.st0);
    int want = (int)((t.upper - t.lower) / t.st0) + (int)((t.mx - t.upper) / t.st1);
    if (want != t.nseg) {
      snprintf(g_err, sizeof(g_err), "table %d grid inconsistent (%d vs %d)",
               i, want, t.nseg);
      return nullptr;
    }
    if (t.channels != M) {
      snprintf(g_err, sizeof(g_err), "table %d has %d channels, header says %d",
               i, t.channels, M);
      return nullptr;
    }
    size_t nelem = (size_t)t.nseg * t.channels * 6;
    if ((size_t)tbytes[i] != nelem * sizeof(double)) {   /* file is float64 */
      snprintf(g_err, sizeof(g_err), "table %d has %lld bytes, expected %zu", i,
               (long long)tbytes[i], nelem * sizeof(double));
      return nullptr;
    }
    std::vector<double> raw(nelem);
    std::vector<DPCE_FP> packed(nelem);
    memcpy(raw.data(), tbin.data() + toff[i], nelem * sizeof(double));
    repack_coef_major(raw.data(), packed.data(), t.nseg, t.channels);
    void* d = nullptr;
    if (cudaMalloc(&d, nelem * sizeof(DPCE_FP)) != cudaSuccess ||
        cudaMemcpy(d, packed.data(), nelem * sizeof(DPCE_FP),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      snprintf(g_err, sizeof(g_err), "table %d upload failed", i);
      return nullptr;
    }
    s->tab_dev[i] = d;
    t.tab = (const DPCE_FP*)d;
  }
  // slot -> neighbour type, from the per-table segment counts (== the model's sel)
  {
    int acc = 0;
    for (int b = 0; b < nt; ++b) {
      int cnt = s->sel[b];                // SEL = number of slots, not grid points
      for (int k = 0; k < cnt && acc < nsl; ++k) slot_nb[acc++] = b;
    }
    if (acc != nsl) {
      snprintf(g_err, sizeof(g_err), "sum(sel)=%d != n_slots=%d", acc, nsl);
      return nullptr;
    }
  }
  {
    size_t nstat = (size_t)nt * nsl * nd;      /* elements, not bytes */
    void* a = nullptr; void* b = nullptr;
    if (upload_as_fp(tbin.data() + avg_off, nstat, &a) != 0 ||
        upload_as_fp(tbin.data() + std_off, nstat, &b) != 0) {
      snprintf(g_err, sizeof(g_err), "descriptor statistics upload failed");
      return nullptr;
    }
    s->d_avg = (const DPCE_FP*)a;
    s->d_std = (const DPCE_FP*)b;
  }
  if (cudaMalloc(&s->d_sel, nt * 4) != cudaSuccess ||
      cudaMemcpy(s->d_sel, s->sel.data(), nt * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMalloc(&s->d_tabs, ntab * sizeof(SeATab)) != cudaSuccess ||
      cudaMemcpy(s->d_tabs, s->tabs.data(), ntab * sizeof(SeATab),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMalloc(&s->d_slot_nb, nsl * 4) != cudaSuccess ||
      cudaMemcpy(s->d_slot_nb, slot_nb.data(), nsl * 4,
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "descriptor parameter upload failed");
    return nullptr;
  }
  }   /* end of the tabulated branch */
  long n = natoms;
  if (cudaMalloc(&s->d_R, n * nsl * nd * sizeof(DPCE_FP)) != cudaSuccess ||
      cudaMalloc(&s->d_A, n * nd * M * sizeof(DPCE_FP)) != cudaSuccess ||
      cudaMalloc(&s->d_T, n * nd * M * sizeof(DPCE_FP)) != cudaSuccess ||
      cudaMalloc(&s->d_dER, n * nsl * nd * sizeof(DPCE_FP)) != cudaSuccess ||
      cudaMalloc(&s->d_F, n * 3 * sizeof(DPCE_FP)) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "descriptor scratch allocation failed");
    return nullptr;
  }
  if (cudaMalloc(&s->d_nlist, (size_t)n * nsl * 4) != cudaSuccess ||
      cudaMalloc(&s->d_rij, (size_t)n * nsl * 3 * sizeof(DPCE_FP)) != cudaSuccess ||
      cudaMalloc(&s->d_ctype, (size_t)n * 4) != cudaSuccess ||
      cudaMalloc(&s->d_D, (size_t)n * M * ax * sizeof(DPCE_FP)) != cudaSuccess ||
      /* cotangent staging for the device-resident chain: dpce_se_a_ddd() hands this
       * out so the energy DAG can write dE/dD straight into it.  It was declared and
       * freed but never allocated, so the pointer was NULL and the first device-side
       * write faulted -- the illegal access that blocked the whole chain. */
      cudaMalloc(&s->d_dd, (size_t)n * M * ax * sizeof(DPCE_FP)) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "descriptor staging allocation failed");
    return nullptr;
  }
  // device-resident neighbour list: the per-box cell arrays grow on demand (nlist_ws),
  // everything whose size is fixed by the atom count is allocated here.
  if (cudaMalloc(&s->d_wpos, (size_t)n * 3 * sizeof(double)) != cudaSuccess ||
      cudaMalloc(&s->d_wbox, 9 * sizeof(double)) != cudaSuccess ||
      cudaMalloc(&s->d_winv, 9 * sizeof(double)) != cudaSuccess ||
      cudaMalloc(&s->d_wncell, 3 * 4) != cudaSuccess ||
      cudaMalloc(&s->d_wca, (size_t)n * 4) != cudaSuccess ||
      cudaMalloc(&s->d_wnc, (size_t)n * 4) != cudaSuccess ||
      cudaMalloc(&s->d_wovf, 4) != cudaSuccess ||
      cudaMalloc(&s->d_nlsh, (size_t)n * nsl * 4) != cudaSuccess ||
      cudaMalloc(&s->d_nlmask, (size_t)n * nsl) != cudaSuccess ||
      cudaMalloc(&s->d_wpos_ref, (size_t)n * 3 * sizeof(double)) != cudaSuccess ||
      cudaMalloc(&s->d_wmaxd2, 4) != cudaSuccess ||
      cudaMalloc(&s->d_rebuild, 4) != cudaSuccess ||
      cudaMalloc(&s->d_nl_builds, 4) != cudaSuccess ||
      cudaMemset(s->d_nl_builds, 0, 4) != cudaSuccess ||
      // default 1: an unset flag must mean "rebuild".  Leaving it zero would make
      // kn_nlist skip and produce an empty neighbour list -- forces of exactly zero,
      // which is how this was caught.
      cudaMemset(s->d_rebuild, 1, 4) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "nlist workspace allocation failed");
    return nullptr;
  }
  if (cudaMallocHost(&s->h_flag, sizeof(int)) != cudaSuccess ||
      cudaMallocHost(&s->h_zero, sizeof(float)) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "pinned staging allocation failed");
    return nullptr;
  }
  s->nblk_virial = (natoms + 255) / 256;
  // the block partials, plus 9 doubles for the finished virial written past them
  if (cudaMalloc(&s->d_Vp, ((size_t)s->nblk_virial * 9 + 9) * sizeof(DPCE_FP)) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "virial scratch allocation failed");
    return nullptr;
  }
  if (getenv("DPCE_DEBUG_SYNC")) {
    fprintf(stderr, "[se_a create] ntypes=%d n_slots=%d n_dim=%d M=%d axis=%d "
            "tables=%d divisor=%.6g rcut=%.6g rcut_smth=%.6g\n",
            nt, nsl, nd, M, ax, ntab, s->h.divisor, s->h.rcut, s->h.rcut_smth);
    for (int i = 0; i < ntab; ++i)
      fprintf(stderr, "[tab %d] ct=%d nb=%d nseg=%d ch=%d ti=[%.3g %.3g %.3g "
              "%.3g %.3g] first=%d tab=%p\n", i, s->tabs[i].ct,
              s->tabs[i].nb, s->tabs[i].nseg, s->tabs[i].channels,
              s->tabs[i].lower, s->tabs[i].upper, s->tabs[i].mx, s->tabs[i].st0,
              s->tabs[i].st1, s->tabs[i].first, (const void*)s->tabs[i].tab);
    fprintf(stderr, "[slot_nb] head=%d %d %d %d  tail=%d %d %d %d\n",
            slot_nb[0], slot_nb[1], slot_nb[2], slot_nb[3], slot_nb[nsl - 4],
            slot_nb[nsl - 3], slot_nb[nsl - 2], slot_nb[nsl - 1]);
    fprintf(stderr, "[tab_bytes] %lld %lld %lld %lld  off %lld %lld %lld %lld\n",
            (long long)tbytes[0], (long long)tbytes[1], (long long)tbytes[2],
            (long long)tbytes[3], (long long)toff[0], (long long)toff[1],
            (long long)toff[2], (long long)toff[3]);
    fprintf(stderr, "[stats] avg_off=%lld std_off=%lld bytes=%zu\n",
            (long long)avg_off, (long long)std_off, (size_t)nt * nsl * nd * 8);
  }
  s->sh_A = se_a_shmem_A(nsl, nt);
  s->sh_T = (size_t)(SE_A_ND * M + M * (ax + 1)) * sizeof(DPCE_FP);  // sU padded
  s->sh_q = se_a_shmem_q(nsl, nt, M);
  s->sh_D = (size_t)SE_A_ND * M * sizeof(DPCE_FP);
  return s;
}

/* Hand the module the stream everything should run on -- the OpenMM adapter passes its
 * own, so no cross-stream bridging is needed and ordering is free.  Only a stream we
 * created ourselves is ever destroyed. */
extern "C" int dpce_se_a_set_stream(void* h, void* stream) {
  SeA* s = (SeA*)h;
  if (!s) return -1;
  if (s->owns_stream && s->st) cudaStreamDestroy(s->st);
  s->st = (cudaStream_t)stream;
  s->owns_stream = false;
  // cuBLAS runs on whatever stream its handle was bound to at create time; leaving it on
  // the default one would put the MLP GEMMs on a different stream from their neighbours.
  if (s->blas && cublasSetStream(s->blas, s->st) != CUBLAS_STATUS_SUCCESS) {
    snprintf(g_err, sizeof(g_err), "cublasSetStream failed");
    return -1;
  }
  return 0;
}

extern "C" void dpce_se_a_destroy(void* h) {
  SeA* s = (SeA*)h;
  if (!s) return;
  if (s->owns_stream && s->st) cudaStreamDestroy(s->st);
  for (size_t i = 0; i < s->tab_dev.size(); ++i)
    if (s->tab_dev[i]) cudaFree(s->tab_dev[i]);
  if (s->d_tabs) cudaFree(s->d_tabs);
  if (s->d_slot_nb) cudaFree(s->d_slot_nb);
  if (s->d_sel) cudaFree(s->d_sel);
  if (s->d_avg) cudaFree((void*)s->d_avg);
  if (s->d_std) cudaFree((void*)s->d_std);
  if (s->d_R) cudaFree(s->d_R);
  if (s->d_A) cudaFree(s->d_A);
  if (s->d_T) cudaFree(s->d_T);
  if (s->d_dER) cudaFree(s->d_dER);
  if (s->d_F) cudaFree(s->d_F);
  if (s->d_Vp) cudaFree(s->d_Vp);
  if (s->d_nlist) cudaFree(s->d_nlist);
  if (s->d_rij) cudaFree(s->d_rij);
  if (s->d_ctype) cudaFree(s->d_ctype);
  if (s->d_D) cudaFree(s->d_D);
  if (s->d_dd) cudaFree(s->d_dd);
  if (s->d_wpos) cudaFree(s->d_wpos);
  if (s->d_wbox) cudaFree(s->d_wbox);
  if (s->d_winv) cudaFree(s->d_winv);
  if (s->d_wncell) cudaFree(s->d_wncell);
  if (s->d_wca) cudaFree(s->d_wca);
  if (s->d_wnc) cudaFree(s->d_wnc);
  if (s->d_nlsh) cudaFree(s->d_nlsh);
  if (s->d_nlmask) cudaFree(s->d_nlmask);
  if (s->d_wpos_ref) cudaFree(s->d_wpos_ref);
  if (s->d_wmaxd2) cudaFree(s->d_wmaxd2);
  if (s->d_rebuild) cudaFree(s->d_rebuild);
  if (s->d_nl_builds) cudaFree(s->d_nl_builds);
  if (s->h_flag) cudaFreeHost(s->h_flag);
  if (s->h_zero) cudaFreeHost(s->h_zero);
  if (s->d_wovf) cudaFree(s->d_wovf);
  if (s->d_wcc) cudaFree(s->d_wcc);
  if (s->d_wcs) cudaFree(s->d_wcs);
  if (s->d_wcur) cudaFree(s->d_wcur);
  for (size_t i = 0; i < s->mbuf.size(); ++i)
    if (s->mbuf[i]) cudaFree(s->mbuf[i]);
  if (s->d_G) cudaFree(s->d_G);
  if (s->d_ct_off) cudaFree(s->d_ct_off);
  if (s->d_mnodes) cudaFree(s->d_mnodes);
  if (s->d_mgroups) cudaFree(s->d_mgroups);
  for (size_t i = 0; i < s->tdev.size(); ++i)
    if (s->tdev[i]) cudaFree(s->tdev[i]);
  delete s;
}

static int se_a_forward_mlp(SeA* s, const int* d_nlist, const DPCE_FP* d_rij,
                            const int* d_ctype, DPCE_FP* d_D);

// Per-kernel attribution for the whole descriptor, gated by DPCE_SE_A_PROF.  "The
// descriptor costs 2 ms" is not actionable until it is split: the neighbour-list
// build, the table lookups, the force scatter and the virial reduction are four
// different problems with four different fixes.
//
// Slots 0-7 are the backward, 8-10 the forward, 11-12 the neighbour list.  The
// numbering is explicit at every call site rather than a running counter, because the
// virial kernels only run when the caller wants a virial -- a counter would silently
// shift every later slot by two on the steps that do not.
#define NL_MAXT 32
#define CNT_SEG 4096

#define SE_A_PROF_N 20
static int g_sap = -1;
static double g_sap_ms[SE_A_PROF_N];
static long g_sap_n = 0;
static cudaEvent_t g_sap_ev[2] = {nullptr, nullptr};
static const char* g_sap_name[SE_A_PROF_N] = {
    "k_T", "k_q", "memset F", "k_fv_center", "k_fv_scatter", "k_virial",
    "k_virial_finish", "V D2H",
    "k_R", "k_A", "k_D",
    "kn_wrap", "nlist build",
    "kn_count", "kn_scan", "kn_scatter", "kn_nlist",
    "-", "-", "-"};

// k_q's block size is a tuning knob, not a correctness one: the shared arrays are
// sized by n_slots/ntypes/M, never by blockDim.  Read from the environment so the
// variants can be measured without a rebuild.
static inline int kq_threads() {
  const char* e = getenv("DPCE_KQ_THREADS");
  int t = e ? atoi(e) : 256;
  if (t < 32) t = 32;
  if (t > 1024) t = 1024;
  return t & ~31;
}

static inline int sap_on() {
  if (g_sap < 0) g_sap = getenv("DPCE_SE_A_PROF") ? 1 : 0;
  return g_sap;
}

// The event pair is created once, on first use.  A record + synchronise per kernel
// drains the pipeline, so a total taken under this flag runs above the real chain --
// the point is the split, not the headline.
static inline void sap_begin(cudaStream_t st) {
  if (!sap_on()) return;
  if (!g_sap_ev[0]) {
    cudaEventCreate(&g_sap_ev[0]);
    cudaEventCreate(&g_sap_ev[1]);
  }
  cudaEventRecord(g_sap_ev[0], st);
}
static inline void sap_end(int slot, cudaStream_t st) {
  if (!sap_on()) return;
  cudaEventRecord(g_sap_ev[1], st);
  cudaEventSynchronize(g_sap_ev[1]);
  float m = 0.f;
  cudaEventElapsedTime(&m, g_sap_ev[0], g_sap_ev[1]);
  g_sap_ms[slot] += (double)m;
}

// cudaFuncSetAttribute is a host-side driver call and it is not cheap.  Doing it on
// every forward and every neighbour-list build cost ~0.6 ms per MD step of pure host
// time -- invisible to GPU-event profiling, because it happens before the first kernel
// is enqueued, and it only showed up as an 8x gap between the forward's event time
// (0.075 ms) and its wall time (0.63 ms).  The attribute belongs to the __global__
// function itself, so remembering the last value set is enough.
static size_t g_attr_shA = (size_t)-1, g_attr_shq = (size_t)-1, g_attr_nl = (size_t)-1;

// returns -1 on a CUDA failure, so it can be used with CK's convention
static inline int set_se_a_attrs(SeA* s) {
  if (s->sh_A != g_attr_shA) {
    CK(cudaFuncSetAttribute(k_A, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)s->sh_A));
    g_attr_shA = s->sh_A;
  }
  if (s->sh_q != g_attr_shq) {
    CK(cudaFuncSetAttribute(k_q_t<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)s->sh_q));
    CK(cudaFuncSetAttribute(k_q_t<2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)s->sh_q));
    CK(cudaFuncSetAttribute(k_q_t<4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)s->sh_q));
    CK(cudaFuncSetAttribute(k_q_t<8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)s->sh_q));
    CK(cudaFuncSetAttribute(k_q_t<16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)s->sh_q));
    g_attr_shq = s->sh_q;
  }
  return 0;
}

extern "C" int dpce_se_a_forward(void* h, const int* d_nlist, const DPCE_FP* d_rij,
                                 const int* d_ctype, DPCE_FP* d_D) {
  SeA* s = (SeA*)h;
  int n = s->natoms, nsl = s->h.n_slots, nd = s->h.n_dim;
  int M = s->h.M, ax = s->h.axis;
  // every bucket shares the same shared-memory layout, so one value covers them all
  if (set_se_a_attrs(s) != 0) return -1;
  if (s->h.kind == DPCE_SE_A_KIND_MLP)
    return se_a_forward_mlp(s, d_nlist, d_rij, d_ctype, d_D);
  sap_begin(s->st);
  k_R<<<n, 256, 0, s->st>>>(d_nlist, d_rij, d_ctype, s->d_avg, s->d_std, n, nsl,
                  s->h.rcut_smth, s->h.rcut, s->d_R);
  CK(cudaGetLastError());
  sap_end(8, s->st);
  if (getenv("DPCE_DEBUG_SYNC")) {
    CK(cudaStreamSynchronize(s->st));
    fprintf(stderr, "[se_a] k_R ok\n");
  }
  sap_begin(s->st);
  // k_A's channel loop is `for (ch = threadIdx.x; ch < M; ch += blockDim.x)`, so a
  // 256-thread block with M=100 leaves 61% of the block idle for the whole kernel.
  // 128 threads keeps 78% busy and doubles the number of resident blocks.
  const char* at_env = getenv("DPCE_KA_THREADS");
  int at_ov = at_env ? atoi(at_env) : 0;
  const int a_thr = at_ov >= 32 ? (at_ov & ~31)
                                 : (M <= 64) ? 64 : (M <= 128) ? 128 : 256;
  k_A<<<n, a_thr, s->sh_A, s->st>>>(s->d_R, d_nlist, s->d_nlmask, d_ctype, s->d_tabs,
                           s->d_slot_nb,
                           s->d_sel, s->h.ntypes, nsl,
                           M, 1.0 / s->h.divisor, s->d_A);
  CK(cudaGetLastError());
  sap_end(9, s->st);
  if (getenv("DPCE_DEBUG_SYNC")) {
    CK(cudaStreamSynchronize(s->st));
    fprintf(stderr, "[se_a] k_A ok\n");
  }
  sap_begin(s->st);
  k_D<<<n, 256, s->sh_D, s->st>>>(s->d_A, M, ax, 1.0 / (DPCE_FP)ax, d_D);
  CK(cudaGetLastError());
  sap_end(10, s->st);
  // No sync here: nothing on the host reads the result, and the next kernel is on
  // the same stream, so the ordering is already guaranteed.  Each of these used to
  // be a cudaStreamSynchronize on the legacy default stream, i.e. a full device
  // drain, three times per MD step.
  return 0;
}

// Run one node of an edge-embedding sub-DAG.  The node list is data, not code: the
// same generic ops the main energy DAG uses.
static int run_mlp_node(SeA* s, const SeANode& nd, int node_index) {
  DPCE_FP* d = (DPCE_FP*)s->mbuf[nd.out];
  const DPCE_FP* a = (const DPCE_FP*)s->mbuf[nd.in[0]];
  long rows = nd.rows, cols = nd.cols, n = rows * cols;
  int threads = 256;
  long blocks = (n + threads - 1) / threads;
  switch (nd.op) {
    case 2: {                                  // Linear: out = x @ W
      const DPCE_FP* W = (const DPCE_FP*)s->tdev[node_index];
      DPCE_FP one = 1.0, zero = 0.0;
      /* Same compile-time dispatch as dpce_generic's ck_gemm: one of these runs,
       * both have to compile, so each reinterprets its pointers. */
      cublasStatus_t st = (sizeof(DPCE_FP) == 4)
          ? cublasSgemm(s->blas, CUBLAS_OP_N, CUBLAS_OP_N,
                        (int)cols, (int)rows, (int)nd.in_cols[0],
                        (const float*)&one, (const float*)W, (int)cols,
                        (const float*)a, (int)nd.in_cols[0],
                        (float*)&zero, (float*)d, (int)cols)
          : cublasDgemm(s->blas, CUBLAS_OP_N, CUBLAS_OP_N,
                        (int)cols, (int)rows, (int)nd.in_cols[0],
                        (const double*)&one, (const double*)W, (int)cols,
                        (const double*)a, (int)nd.in_cols[0],
                        (double*)&zero, (double*)d, (int)cols);
      if (st != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_err, sizeof(g_err), "mlp linear cublas %d", (int)st);
        return -1;
      }
      return 0;
    }
    case 3:                                    // Bias
      k_bias<<<blocks, threads, 0, s->st>>>(d, a, (const DPCE_FP*)s->tdev[node_index],
                                  rows, cols);
      return 0;
    case 8:                                    // Tanh
      k_act_mlp<<<blocks, threads, 0, s->st>>>(d, a, n, 8);
      return 0;
    case 9:                                    // Sigmoid
      k_act_mlp<<<blocks, threads, 0, s->st>>>(d, a, n, 9);
      return 0;
    case 10:                                   // SiLU
      k_act_mlp<<<blocks, threads, 0, s->st>>>(d, a, n, 10);
      return 0;
    case 4:                                    // Add
      k_add2<<<blocks, threads, 0, s->st>>>(d, a, (const DPCE_FP*)s->mbuf[nd.in[1]], n);
      return 0;
    case 12:                                   // Concat (axis 1)
      k_concat2<<<blocks, threads, 0, s->st>>>(d, a, (const DPCE_FP*)s->mbuf[nd.in[1]],
                                     rows, nd.in_cols[0], nd.in_cols[1]);
      return 0;
    default:
      snprintf(g_err, sizeof(g_err), "mlp node op %d unsupported", nd.op);
      return -1;
  }
}

static int se_a_forward_mlp(SeA* s, const int* d_nlist, const DPCE_FP* d_rij,
                            const int* d_ctype, DPCE_FP* d_D) {
  int n = s->natoms, nsl = s->h.n_slots, nd = s->h.n_dim;
  int M = s->h.M, ax = s->h.axis, nt = s->h.ntypes;
  k_R<<<n, 256, 0, s->st>>>(d_nlist, d_rij, d_ctype, s->d_avg, s->d_std, n, nsl,
                  s->h.rcut_smth, s->h.rcut, s->d_R);
  CK(cudaGetLastError());
  CK(cudaMemsetAsync(s->d_A, 0, (size_t)n * nd * M * sizeof(DPCE_FP), s->st));
  for (size_t gg = 0; gg < s->mgroups.size(); ++gg) {
    const SeAGroup& G = s->mgroups[gg];
    int off_ct = s->ctoff_h[G.center_type];
    int off_nb = 0;
    for (int b = 0; b < G.neighbor_type; ++b) off_nb += s->sel[b];
    int sel_nb = s->sel[G.neighbor_type];
    long m = G.m;
    long blocks = (m + 255) / 256;
    const SeANode* base = &s->mnodes[(size_t)gg * s->nodes_per_group];
    // the Input node is not emitted as a node (it has no computation); its buffer is
    // the group's first, and that is where the gathered distance goes
    int in_buf = G.first_buf;
    k_mlp_gather<<<blocks, 256, 0, s->st>>>(s->d_R, (DPCE_FP*)s->mbuf[in_buf], off_ct,
                                  off_nb, sel_nb, nsl, nd, m);
    CK(cudaGetLastError());
    for (int i = 1; i < s->nodes_per_group; ++i)
      if (run_mlp_node(s, base[i], (int)((size_t)gg * s->nodes_per_group + i)) < 0)
        return -1;
    CK(cudaGetLastError());
    k_mlp_scatter<<<blocks, 256, 0, s->st>>>((const DPCE_FP*)s->mbuf[G.out_buf], s->d_G,
                                   off_ct, off_nb, sel_nb, nsl, M, m);
    CK(cudaGetLastError());
  }
  k_A_from_G<<<n, 256, s->sh_A, s->st>>>(s->d_R, s->d_G, nsl, nd, M,
                                  1.0 / s->h.divisor, s->d_A);
  CK(cudaGetLastError());
  k_D<<<n, 256, s->sh_D, s->st>>>(s->d_A, M, ax, 1.0 / (DPCE_FP)ax, d_D);
  CK(cudaGetLastError());
  (void)nt;
  return 0;
}

/* Host wrapper: the device entry point below does the work, this only adds the force
 * download.  One implementation, so the profiled and unprofiled paths cannot drift. */
extern "C" int dpce_se_a_backward_dev(void* h, const int* d_nlist, const DPCE_FP* d_rij,
                                      const int* d_ctype, const DPCE_FP* d_dE_dD,
                                      DPCE_FP* d_F, DPCE_FP* h_V);

extern "C" int dpce_se_a_backward(void* h, const int* d_nlist, const DPCE_FP* d_rij,
                                  const int* d_ctype, const DPCE_FP* d_dE_dD,
                                  DPCE_FP* h_F, DPCE_FP* h_V) {
  SeA* s = (SeA*)h;
  if (dpce_se_a_backward_dev(h, d_nlist, d_rij, d_ctype, d_dE_dD, s->d_F, h_V) != 0)
    return -1;
  CK(cudaStreamSynchronize(s->st));
  CK(cudaMemcpy(h_F, s->d_F, (size_t)s->natoms * 3 * sizeof(DPCE_FP),
                cudaMemcpyDeviceToHost));
  return 0;
}

/* Backward with the forces left on the device.  The OpenMM adapter writes them straight
 * into OpenMM's fixed-point buffer, so bringing them down only to push them back up
 * would be pure loss.  The virial still comes back -- it is nine doubles. */

extern "C" void dpce_se_a_prof_reset(void) {
  memset(g_sap_ms, 0, sizeof(g_sap_ms));
  g_sap_n = 0;
}
extern "C" int dpce_se_a_prof_report(double* out, int maxn, const char** names) {
  int k = maxn < SE_A_PROF_N ? maxn : SE_A_PROF_N;
  for (int i = 0; i < k; ++i) {
    out[i] = g_sap_ms[i];
    if (names) names[i] = g_sap_name[i];
  }
  return (int)g_sap_n;
}

extern "C" int dpce_se_a_backward_dev(void* h, const int* d_nlist, const DPCE_FP* d_rij,
                                      const int* d_ctype, const DPCE_FP* d_dE_dD,
                                      DPCE_FP* d_F, DPCE_FP* h_V) {
  SeA* s = (SeA*)h;
  int n = s->natoms, nsl = s->h.n_slots, M = s->h.M, ax = s->h.axis;
  const bool prof = sap_on();
  cudaEvent_t pe[2];
  if (prof) { cudaEventCreate(&pe[0]); cudaEventCreate(&pe[1]); }
// variadic: a kernel launch carries commas, and a single-argument macro would split on
// them.  The slot is passed in rather than counted, so the virial kernels being
// skipped when no virial is wanted cannot shift the slots after them.
#define MARK(SLOT, ...) do { \
    if (prof) cudaEventRecord(pe[0], s->st); \
    __VA_ARGS__; \
    CK(cudaGetLastError()); \
    if (prof) { cudaEventRecord(pe[1], s->st); cudaEventSynchronize(pe[1]); \
                float _m = 0.f; cudaEventElapsedTime(&_m, pe[0], pe[1]); \
                g_sap_ms[SLOT] += (double)_m; } \
  } while (0)

  MARK(0, k_T<<<n, 256, s->sh_T, s->st>>>(s->d_A, d_dE_dD, M, ax, 1.0 / (DPCE_FP)M,
                                1.0 / s->h.divisor, s->d_T));
  MARK(1, k_q_launch(s->d_T, s->d_R, d_nlist, s->d_nlmask, d_rij, d_ctype, s->d_std,
                  s->d_tabs,
                  s->d_slot_nb, s->h.ntypes, nsl, M, s->h.rcut_smth, s->h.rcut,
                  s->d_dER, n, kq_threads(), s->sh_q, s->st));
  // No memset: k_fv_center writes all three components of every atom with i < nloc,
  // and the launch covers every atom, so the zeroing was overwritten immediately --
  // 62 kB and a launch per step for nothing.  k_fv_scatter then accumulates on top.
  MARK(3, k_fv_center<<<(n * FV_SPLIT + 127) / 128, 128, 0, s->st>>>(s->d_dER, d_nlist, n, nsl, d_F));
  MARK(4, k_fv_scatter<<<(n * FV_SPLIT + 127) / 128, 128, 0, s->st>>>(s->d_dER, d_nlist, n, nsl, d_F));
  // The virial reduction is skipped when the caller does not want it.  An MD caller
  // never does -- OpenMM derives its own virial from the forces -- and this was running
  // anyway, a full pass over every (atom, slot) pair plus a block reduction, every step.
  if (h_V) {
    MARK(5, k_virial<<<s->nblk_virial, 256, 0, s->st>>>(s->d_dER, d_nlist, d_rij, n, nsl,
                                                    s->d_Vp));
    MARK(6, k_virial_finish<<<1, 32, 0, s->st>>>(s->d_Vp, s->nblk_virial,
                                              s->d_Vp + (size_t)s->nblk_virial * 9));
  }
#undef MARK
  if (h_V) {
    if (prof) cudaEventRecord(pe[0], s->st);
    // sync first: a blocking D2H runs on the default stream and would not wait for the
    // virial kernel on our non-blocking one
    CK(cudaStreamSynchronize(s->st));
    CK(cudaMemcpy(h_V, s->d_Vp + (size_t)s->nblk_virial * 9,
                  9 * sizeof(DPCE_FP),
                  cudaMemcpyDeviceToHost));
    if (prof) { cudaEventRecord(pe[1], s->st); cudaEventSynchronize(pe[1]);
                float _m = 0.f; cudaEventElapsedTime(&_m, pe[0], pe[1]);
                g_sap_ms[7] += (double)_m; }
  }
  if (prof) { cudaEventDestroy(pe[0]); cudaEventDestroy(pe[1]); ++g_sap_n; }
  return 0;
}

extern "C" void* dpce_se_a_dF(void* h) { return (void*)((SeA*)h)->d_F; }

/* Stage the per-atom types into the module's own device array.  The device-position
 * neighbour list reads them from there and deliberately does not re-upload when the
 * caller hands back the same pointer -- so the caller has to put them there once.
 * Forgetting that is silent: the list is built against whatever the buffer last held,
 * which on a fresh context is zeros (every atom one type). */
extern "C" int dpce_se_a_set_types(void* h, const int* h_types) {
  SeA* s = (SeA*)h;
  CK(cudaMemcpy(s->d_ctype, h_types, (size_t)s->natoms * 4, cudaMemcpyHostToDevice));
  return 0;
}

// Host-side convenience wrappers: upload, run, download.  The device-pointer entry
// points above are what an in-process adapter would use.
extern "C" int dpce_se_a_forward_host(void* h, const int* nlist, const DPCE_FP* rij,
                                      const int* ctype, DPCE_FP* D) {
  SeA* s = (SeA*)h;
  int n = s->natoms, nsl = s->h.n_slots, nd = s->h.n_dim;
  int M = s->h.M, ax = s->h.axis;
  const char* dbg = getenv("DPCE_DEBUG_SYNC");
  if (dbg) fprintf(stderr, "[fwd_host] n=%d nsl=%d M=%d ax=%d src=%p dst=%p\n", n, nsl, M, ax, (const void*)nlist, (void*)s->d_nlist);
  CK(cudaMemcpy(s->d_nlist, nlist, (size_t)n * nsl * 4, cudaMemcpyHostToDevice));
  if (dbg) fprintf(stderr, "[fwd_host] nlist ok\n");
  CK(cudaMemcpy(s->d_rij, rij, (size_t)n * nsl * 3 * sizeof(DPCE_FP),
                cudaMemcpyHostToDevice));
  if (dbg) fprintf(stderr, "[fwd_host] rij ok\n");
  CK(cudaMemcpyAsync(s->d_ctype, ctype, (size_t)n * 4, cudaMemcpyHostToDevice, s->st));
  if (dbg) fprintf(stderr, "[fwd_host] ctype ok\n");
  if (dpce_se_a_forward(h, s->d_nlist, s->d_rij, s->d_ctype, s->d_D) < 0) return -1;
  // the forward no longer syncs; a host read-back has to
  CK(cudaStreamSynchronize(s->st));
  if (dbg) fprintf(stderr, "[fwd_host] forward ok\n");
  CK(cudaMemcpy(D, s->d_D, (size_t)n * M * ax * sizeof(DPCE_FP),
                cudaMemcpyDeviceToHost));
  if (dbg) {
    std::vector<DPCE_FP> tmp;
    tmp.resize((size_t)n * nsl * nd);
    cudaMemcpy(tmp.data(), s->d_R, tmp.size() * sizeof(DPCE_FP),
               cudaMemcpyDeviceToHost);
    DPCE_FP rmax = 0, rsum = 0;
    for (size_t k = 0; k < tmp.size(); ++k) { rmax = fabs(tmp[k]) > rmax ? fabs(tmp[k]) : rmax; rsum += tmp[k]; }
    fprintf(stderr, "[fwd_host] R: max=%.6g sum=%.10g head=%.10g %.10g %.10g %.10g\n",
            rmax, rsum, tmp[0], tmp[1], tmp[2], tmp[3]);
    fprintf(stderr, "[fwd_host] marker1 d_A=%p\n", (void*)s->d_A);
    tmp.assign((size_t)n * nd * M, 0.0);
    fprintf(stderr, "[fwd_host] marker2 size=%zu\n", tmp.size());
    cudaMemcpy(tmp.data(), s->d_A, tmp.size() * sizeof(DPCE_FP),
               cudaMemcpyDeviceToHost);
    fprintf(stderr, "[fwd_host] marker3\n");
    DPCE_FP amax = 0, asum = 0;
    for (size_t k = 0; k < tmp.size(); ++k) { amax = fabs(tmp[k]) > amax ? fabs(tmp[k]) : amax; asum += tmp[k]; }
    fprintf(stderr, "[fwd_host] A: max=%.6g sum=%.10g head=%.10g %.10g %.10g %.10g\n",
            amax, asum, tmp[0], tmp[1], tmp[2], tmp[3]);
  }
  if (dbg) fprintf(stderr, "[fwd_host] D download ok\n");
  return 0;
}

extern "C" int dpce_se_a_backward_host(void* h, const int* nlist, const DPCE_FP* rij,
                                       const int* ctype, const DPCE_FP* dE_dD,
                                       DPCE_FP* F, DPCE_FP* V) {
  SeA* s = (SeA*)h;
  int n = s->natoms, nsl = s->h.n_slots, M = s->h.M, ax = s->h.axis;
  CK(cudaMemcpy(s->d_nlist, nlist, (size_t)n * nsl * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(s->d_rij, rij, (size_t)n * nsl * 3 * sizeof(DPCE_FP),
                cudaMemcpyHostToDevice));
  CK(cudaMemcpyAsync(s->d_ctype, ctype, (size_t)n * 4, cudaMemcpyHostToDevice, s->st));
  CK(cudaMemcpy(s->d_D, dE_dD, (size_t)n * M * ax * sizeof(DPCE_FP),
                cudaMemcpyHostToDevice));
  return dpce_se_a_backward(h, s->d_nlist, s->d_rij, s->d_ctype, s->d_D, F, V);
}

// Debug: copy an intermediate back so the chain can be checked layer by layer.
// which: 0 = R, 1 = A, 2 = T (dE/dAbar), 3 = dER (q)
extern "C" int dpce_se_a_dump(void* h, int which, DPCE_FP* out) {
  SeA* s = (SeA*)h;
  int n = s->natoms;
  const DPCE_FP* src = nullptr;
  size_t bytes = 0;
  switch (which) {
    case 0: src = s->d_R;  bytes = (size_t)n * s->h.n_slots * s->h.n_dim
                                  * sizeof(DPCE_FP); break;
    case 1: src = s->d_A;  bytes = (size_t)n * s->h.n_dim * s->h.M
                                  * sizeof(DPCE_FP); break;
    case 2: src = s->d_T;  bytes = (size_t)n * s->h.n_dim * s->h.M
                                  * sizeof(DPCE_FP); break;
    case 3: src = s->d_dER; bytes = (size_t)n * s->h.n_slots * s->h.n_dim
                                    * sizeof(DPCE_FP); break;
    case 4: src = s->d_G;
            bytes = (size_t)n * s->h.n_slots * s->h.M * sizeof(DPCE_FP); break;
    default: return -1;
  }
  // a blocking cudaMemcpy runs on the default stream and does NOT wait for our
  // non-blocking one, so the data would still be in flight
  CK(cudaStreamSynchronize(s->st));
  CK(cudaMemcpy(out, src, bytes, cudaMemcpyDeviceToHost));
  return 0;
}

// --- device-resident neighbour list -------------------------------------------
// The same cell-list + bitonic-top-sel algorithm the v1.4 nlist library uses, but with
// the buffers owned by this module and no host round trip: nl and rij are written
// straight into d_nlist/d_rij, which is where the descriptor kernels read them from.
#define NL_MC 1024          /* shared-memory candidate capacity per centre */
#define NL_NT 256           /* threads per centre block */
#ifndef DPCE_NL_TPC
#define DPCE_NL_TPC 8       /* threads cooperating on one neighbour cell */
#endif

__device__ __forceinline__ uint64_t kn_enc_key(int type, double dist, int64_t idx) {
  uint64_t q = (uint64_t)(dist * 67108864.0);            /* 2^26, matches the reference */
  return ((uint64_t)type << 57) + (q << 24) + (uint64_t)(idx & 0xFFFFFF);
}
__device__ __forceinline__ uint32_t kn_pack_shift(int sx, int sy, int sz) {
  return (uint32_t)((sx + 8) & 0xF) | ((uint32_t)((sy + 8) & 0xF) << 4)
       | ((uint32_t)((sz + 8) & 0xF) << 8);
}
__device__ __forceinline__ void kn_unpack_shift(uint32_t p, int& sx, int& sy, int& sz) {
  sx = (int)(p & 0xF) - 8; sy = (int)((p >> 4) & 0xF) - 8; sz = (int)((p >> 8) & 0xF) - 8;
}

/* Cartesian shift of a periodic image, indexed by (sx,sy,sz) with each in {-1,0,1}:
 *   index = ((sx+1)*3 + (sy+1))*3 + (sz+1),  three doubles each.
 *
 * Recomputed from the box wherever the box is uploaded, and looked up here instead of
 * forming sum_a s_a*H[a] at every use.  Two reasons:
 *
 *   - a triclinic cell needs all nine H entries, and that pushed the kernel's register
 *     pressure up.  Measured: the direct form cost 6.5% of the wall step on an
 *     ORTHOGONAL cell, where the extra terms are all zero and buy nothing;
 *   - kn_pack_shift produces the 27 combinations this table holds, so nothing is lost
 *     for the triclinic case either.
 *
 * The fallback matters: the stencil wraps its offsets once, so |s| <= 1 only while
 * ncell[k] >= 3.  Rather than assume that, anything outside the table is computed the
 * long way -- a wrong index would read a neighbouring cell's shift, which is wrong
 * forces with no error.
 */
__constant__ double c_shift[81];

__device__ __forceinline__ void kn_shift(int sx, int sy, int sz, const double* H,
                                         double& dx, double& dy, double& dz) {
  // An orthogonal cell does not need the table: the shift is three multiplies.  This is
  // not a micro-optimisation -- measured end to end on the same orthogonal box, the
  // general path ran 82.214 ns/day against 87.858 for the diagonal form, i.e. 6.4%, and
  // `kn_shift` sits on the per-neighbour path so that is where it goes.  The condition
  // is the same for every thread in the grid (one box per launch), so the branch does
  // not diverge; the triclinic case below is untouched.
  if (H[1] == 0.0 && H[2] == 0.0 && H[3] == 0.0 && H[5] == 0.0 &&
      H[6] == 0.0 && H[7] == 0.0) {
    dx = sx * H[0];
    dy = sy * H[4];
    dz = sz * H[8];
    return;
  }
  if ((unsigned)(sx + 1) < 3u && (unsigned)(sy + 1) < 3u && (unsigned)(sz + 1) < 3u) {
    const double* p = c_shift + 3 * (((sx + 1) * 3 + (sy + 1)) * 3 + (sz + 1));
    dx = p[0]; dy = p[1]; dz = p[2];
    return;
  }
  dx = sx * H[0] + sy * H[3] + sz * H[6];
  dy = sx * H[1] + sy * H[4] + sz * H[7];
  dz = sx * H[2] + sy * H[5] + sz * H[8];
}
__device__ __forceinline__ void kn_cell_of(double x, double y, double z,
                                           const double* inv, const int* ncell,
                                           int& cx, int& cy, int& cz) {
  double fx = x * inv[0] + y * inv[3] + z * inv[6];
  double fy = x * inv[1] + y * inv[4] + z * inv[7];
  double fz = x * inv[2] + y * inv[5] + z * inv[8];
  cx = min(max((int)floor(fx * ncell[0]), 0), ncell[0] - 1);
  cy = min(max((int)floor(fy * ncell[1]), 0), ncell[1] - 1);
  cz = min(max((int)floor(fz * ncell[2]), 0), ncell[2] - 1);
}

__global__ void kn_count(const double* __restrict__ pos, int nloc,
                         const double* __restrict__ inv, const int* __restrict__ ncell,
                         int* __restrict__ cell_count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nloc) return;
  int cx, cy, cz;
  kn_cell_of(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2], inv, ncell, cx, cy, cz);
  atomicAdd(&cell_count[(cz * ncell[1] + cy) * ncell[0] + cx], 1);
}

/* exclusive scan over ncell_tot entries, with a sentinel at [ncell_tot] */
__global__ void kn_scan(const int* __restrict__ cell_count, int ncell_tot,
                        int* __restrict__ cell_start) {
  if (threadIdx.x != 0) return;
  int s = 0;
  for (int c = 0; c < ncell_tot; ++c) { cell_start[c] = s; s += cell_count[c]; }
  cell_start[ncell_tot] = s;
}

__global__ void kn_scatter(const double* __restrict__ pos, int nloc,
                           const double* __restrict__ inv, const int* __restrict__ ncell,
                           const int* __restrict__ cell_start, int* __restrict__ cursor,
                           int* __restrict__ cell_atom) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nloc) return;
  int cx, cy, cz;
  kn_cell_of(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2], inv, ncell, cx, cy, cz);
  int c = (cz * ncell[1] + cy) * ncell[0] + cx;
  cell_atom[cell_start[c] + atomicAdd(&cursor[c], 1)] = i;
}

__device__ __forceinline__ void kn_bitonic(uint64_t* k, int* j, uint32_t* sh, int n) {
  for (int size = 2; size <= n; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = threadIdx.x; i < n; i += NL_NT) {
        int ixj = i ^ stride;
        if (ixj > i) {
          bool up = ((i & size) == 0);
          bool sw = up ? (k[i] > k[ixj]) : (k[i] < k[ixj]);
          if (sw) {
            uint64_t tk = k[i]; k[i] = k[ixj]; k[ixj] = tk;
            int tj = j[i]; j[i] = j[ixj]; j[ixj] = tj;
            uint32_t ts = sh[i]; sh[i] = sh[ixj]; sh[ixj] = ts;
          }
        }
      }
      __syncthreads();
    }
}

/* R is derived from the actual cell size: a cell must be >= rcut/R for the (2R+1)^3
 * stencil to be complete.  R=1 forces cell >= rcut and scans ~37% of the box per centre. */
__global__ void kn_nlist(const double* __restrict__ pos, int nloc,
                         const double* __restrict__ H, const int* __restrict__ types,
                         const double* __restrict__ inv, const int* __restrict__ ncell,
                         int R, const int* __restrict__ cell_start,
                         const int* __restrict__ cell_atom, double rcut,
                         const int* __restrict__ sel, int ntypes, int n_slots,
                         int* __restrict__ nl, DPCE_FP* __restrict__ rij,
                         int32_t* __restrict__ nlsh,
                         uint8_t* __restrict__ mask,
                         const int* __restrict__ rebuild,
                         double* __restrict__ pos_ref,
                         int* __restrict__ nl_builds,
                         int* __restrict__ ncand, int* __restrict__ overflow) {
  // The list is reused while it is still valid; the decision was made on the device
  // (k_max_disp + k_decide) so that no host synchronise is needed to make it.  The
  // other three neighbour-list kernels are cheap enough (0.022 ms together) that
  // gating them would save nothing and complicate the cell list.
  if (*rebuild == 0) return;
  if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(nl_builds, 1);
  // `rcut` here is the BUILD radius, i.e. rcut + skin.  The descriptor still applies
  // the real cutoff each step (through the mask k_rij_refresh writes); building wide is
  // what makes the list reusable while atoms move.
  extern __shared__ char smem[];
  uint64_t* key = (uint64_t*)smem;
  int*      cj  = (int*)(key + NL_MC);
  uint32_t* csh = (uint32_t*)(cj + NL_MC);
  __shared__ int s_n, s_ovf;

  const int i = blockIdx.x;
  // The displacement test next step measures against the configuration this list was
  // built from, so it is snapshotted here -- inside the kernel that only runs when a
  // rebuild actually happens, rather than in a pass of its own.
  //
  // Stored in FRACTIONAL coordinates, not Cartesian.  "How far has this atom moved"
  // is ill-posed in Cartesian under a barostat: the box change rescales every
  // coordinate, and an atom near a face wraps to the opposite side and reads as
  // having moved a whole box length.  That is exactly what made the skin produce
  // wrong forces -- the test under-reported, the list went stale, neighbours went
  // missing and the temperature ran away.
  //
  // Fractional coordinates are invariant under that rescaling (the barostat scales
  // the coordinates and the box together), so the difference is the thermal motion
  // alone, and the minimum image in k_max_disp removes the wrap.  What the rescaling
  // does do to pair distances is handled separately, by the strain test on the host.
  if (threadIdx.x == 0) {
    const double px = pos[i * 3], py = pos[i * 3 + 1], pz = pos[i * 3 + 2];
    double fx = px * inv[0] + py * inv[3] + pz * inv[6];
    double fy = px * inv[1] + py * inv[4] + pz * inv[7];
    double fz = px * inv[2] + py * inv[5] + pz * inv[8];
    pos_ref[i * 3]     = fx - floor(fx);
    pos_ref[i * 3 + 1] = fy - floor(fy);
    pos_ref[i * 3 + 2] = fz - floor(fz);
  }
  const double xi = pos[i * 3], yi = pos[i * 3 + 1], zi = pos[i * 3 + 2];
  int cx, cy, cz;
  kn_cell_of(xi, yi, zi, inv, ncell, cx, cy, cz);
  if (threadIdx.x == 0) { s_n = 0; s_ovf = 0; }
  __syncthreads();

  // One thread-stride over the (cell, candidate) space.
  //
  // This used to be a 27-cell triple loop walked by *every* thread in the block, with
  // only the innermost candidate loop parallel.  A cell holds ~7 atoms, so 7 of the
  // 256 threads did work and 249 paid the whole walk for nothing -- and the block does
  // only ~200 distance tests in total, so the walk, not the tests, was the kernel.
  // Measured: this kernel was ~0.27 ms of the 1.58 ms descriptor chain.
  const int span = 2 * R + 1;
  const int nc27 = span * span * span;
  const int TPC = DPCE_NL_TPC;          // threads cooperating on one neighbour cell
  const int cpp = NL_NT / TPC;          // cells covered per pass
  for (int ci = threadIdx.x / TPC; ci < nc27; ci += cpp) {
    {
        const int dx = ci % span - R;
        const int dy = (ci / span) % span - R;
        const int dz = ci / (span * span) - R;
        int gx = cx + dx, gy = cy + dy, gz = cz + dz;
        int sx = 0, sy = 0, sz = 0;
        if (gx < 0) { gx += ncell[0]; sx = -1; }
        else if (gx >= ncell[0]) { gx -= ncell[0]; sx = 1; }
        if (gy < 0) { gy += ncell[1]; sy = -1; }
        else if (gy >= ncell[1]) { gy -= ncell[1]; sy = 1; }
        if (gz < 0) { gz += ncell[2]; sz = -1; }
        else if (gz >= ncell[2]) { gz -= ncell[2]; sz = 1; }
        int c = (gz * ncell[1] + gy) * ncell[0] + gx;
        int lo = cell_start[c], hi = cell_start[c + 1];
        for (int a = lo + (threadIdx.x % TPC); a < hi; a += TPC) {
          int j = cell_atom[a];
          if (j == i) continue;                  /* exclude the centre's zero image */
          double shx, shy, shz;
          kn_shift(sx, sy, sz, H, shx, shy, shz);
          double ddx = pos[j * 3]     + shx - xi;
          double ddy = pos[j * 3 + 1] + shy - yi;
          double ddz = pos[j * 3 + 2] + shz - zi;
          double rr = sqrt(ddx * ddx + ddy * ddy + ddz * ddz);
          if (rr >= rcut) continue;
          int64_t idx = (int64_t)((abs(sx) + abs(sy) + abs(sz)) * nloc + j);
          int k = atomicAdd(&s_n, 1);
          if (k < NL_MC) {
            key[k] = kn_enc_key(types[j], rr, idx);
            cj[k]  = j;
            csh[k] = kn_pack_shift(sx, sy, sz);
          } else {
            s_ovf = 1;
          }
        }
    }
  }
  __syncthreads();
  if (s_ovf && threadIdx.x == 0) atomicExch(overflow, 1);
  if (threadIdx.x == 0) ncand[i] = s_n;

  int nc = s_n < NL_MC ? s_n : NL_MC;

  // Does any type actually need the nearest-sel truncation?
  //
  // The descriptor sums over every neighbour inside the cutoff, so when a type's
  // candidates all fit in its sel the order within that type's block is irrelevant --
  // and the full bitonic sort below buys nothing.  It is not cheap: it is per atom,
  // O(np2 log^2 np2) with a barrier per step, and it runs on ~200 candidates to pick
  // the nearest 46 and 92.  sel comes from the training data's maximum neighbour
  // count, so "everything fits" is the normal case; the sort stays as the correct
  // fallback for the case that actually overflows.
  __shared__ int s_cnt[NL_MAXT], s_off[NL_MAXT], s_fits;
  for (int b = threadIdx.x; b < ntypes && b < NL_MAXT; b += NL_NT) s_cnt[b] = 0;
  __syncthreads();
  if (ntypes <= NL_MAXT) {
    for (int k = threadIdx.x; k < nc; k += NL_NT) {
      int j = cj[k];
      if (j >= 0) atomicAdd(&s_cnt[types[j]], 1);
    }
    __syncthreads();
    // `fits` MUST be shared, not a per-thread local.
    //
    // It used to be a local that only thread 0 ever wrote, which meant that the moment
    // a type's candidate count crossed its `sel`, thread 0 saw fits=0 while every other
    // thread still saw fits=1.  Thread 0 then fell through to the bitonic path and the
    // other 255 entered the straight-through path -- and that path RETURNS.  The
    // threads that returned never reach the barrier below, so thread 0 waits there
    // forever: a device-wide livelock, with the GPU pegged and no output.
    //
    // When this fires: any time a type overflows its sel.  A skin of 0.6 does it (the
    // build radius 6.6 lifts the O count past 46), and so does an ordinary 20 kbar box
    // with no skin at all (O 52/46, H 99/92) -- so this is a production bug, not a
    // skin bug.  It was invisible because the tests never pushed a type past its sel.
    if (threadIdx.x == 0) {
      int f = 1;
      for (int b = 0; b < ntypes; ++b)
        if (s_cnt[b] > sel[b]) f = 0;
      s_fits = f;
    }
    __syncthreads();
    if (s_fits) {
      // One pass, straight into place: type block b starts at the running sum of the
      // sels before it, and the order inside a block does not matter.
      //
      // Every slot is cleared first.  A type that did not fill its block leaves the
      // tail as padding, and the descriptor skips a slot only when nl is negative --
      // leaving the previous step's entries there makes them look like real
      // neighbours, which silently costs work downstream and is wrong.
      if (threadIdx.x == 0) {
        int off = 0;
        for (int b = 0; b < ntypes; ++b) { s_off[b] = off; off += sel[b]; }
      }
      for (int k = threadIdx.x; k < n_slots; k += NL_NT) {
        int o = i * n_slots + k;
        nl[o] = -1;
        nlsh[o] = 0;
        mask[o] = 0;
        rij[o * 3] = rij[o * 3 + 1] = rij[o * 3 + 2] = 0.0;
      }
      __syncthreads();
      if (threadIdx.x == 0)
        for (int b = 0; b < ntypes; ++b) s_cnt[b] = s_off[b];
      __syncthreads();
      for (int k = threadIdx.x; k < nc; k += NL_NT) {
        int j = cj[k];
        if (j < 0) continue;
        int b = types[j];
        int slot = atomicAdd(&s_cnt[b], 1);
        int o = i * n_slots + slot;
        nl[o] = j;
        nlsh[o] = (int32_t)csh[k];
        mask[o] = 1;
        int sx, sy, sz;
        kn_unpack_shift(csh[k], sx, sy, sz);
        double shx, shy, shz;
        kn_shift(sx, sy, sz, H, shx, shy, shz);
        rij[o * 3]     = pos[j * 3]     + shx - xi;
        rij[o * 3 + 1] = pos[j * 3 + 1] + shy - yi;
        rij[o * 3 + 2] = pos[j * 3 + 2] + shz - zi;
      }
      return;
    }
  }

  int np2 = 2;
  while (np2 < nc) np2 <<= 1;
  for (int k = threadIdx.x + nc; k < np2; k += NL_NT) {
    key[k] = ~(uint64_t)0; cj[k] = -1; csh[k] = kn_pack_shift(0, 0, 0);
  }
  __syncthreads();
  kn_bitonic(key, cj, csh, np2);
  __syncthreads();

  /* take the nearest sel[b] per neighbour type; the rest is padding (nl = -1) so the
   * descriptor's padding fold still applies. */
  if (threadIdx.x == 0) {
    int off = 0;
    for (int b = 0; b < ntypes; ++b) {
      int taken = 0;
      for (int k = 0; k < np2 && taken < sel[b]; ++k) {
        if ((int)(key[k] >> 57) != b) continue;
        int j = cj[k], sx, sy, sz;
        kn_unpack_shift(csh[k], sx, sy, sz);
        int o = i * n_slots + off + taken;
        nl[o] = j;
        nlsh[o] = (int32_t)csh[k];
        mask[o] = 1;
        double shx, shy, shz;
        kn_shift(sx, sy, sz, H, shx, shy, shz);
        rij[o * 3]     = pos[j * 3]     + shx - xi;
        rij[o * 3 + 1] = pos[j * 3 + 1] + shy - yi;
        rij[o * 3 + 2] = pos[j * 3 + 2] + shz - zi;
        ++taken;
      }
      for (int k = taken; k < sel[b]; ++k) {
        int o = i * n_slots + off + k;
        nl[o] = -1;
        nlsh[o] = 0;
        mask[o] = 0;
        rij[o * 3] = rij[o * 3 + 1] = rij[o * 3 + 2] = 0.0;
      }
      off += sel[b];
    }
  }
}

/* Refresh the pair vectors from the *current* wrapped positions.
 *
 * With a skin the stored list outlives the configuration it was built from, so the
 * pair vectors written at build time are stale and using them would integrate the
 * wrong forces.  Everything the list stores is (neighbour index, periodic shift), and
 * from those plus the current positions the pair vector is exact -- so it is
 * recomputed here every step, and the cutoff test is redone with it.  The mask is what
 * makes a skin list correct: a neighbour that has drifted past rcut is still in the
 * list, and must contribute nothing.
 */
static __global__ void k_rij_refresh(const double* __restrict__ pos,
                                     const double* __restrict__ H,
                                     const int* __restrict__ nl,
                                     const int32_t* __restrict__ nlsh,
                                     int nloc, int n_slots, double rcut,
                                     DPCE_FP* __restrict__ rij,
                                     uint8_t* __restrict__ mask) {
  const int i = blockIdx.x;
  const double* pi = pos + (size_t)i * 3;
  const double rc2 = rcut * rcut;
  for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
    int o = i * n_slots + s;
    int j = nl[o];
    if (j < 0) { mask[o] = 0; continue; }
    int sx, sy, sz;
    kn_unpack_shift((uint32_t)nlsh[o], sx, sy, sz);
    // kn_shift applies the full box matrix whenever the cell is sheared (it falls back
    // to the diagonal only when every off-diagonal entry is zero), so this is correct for
    // a triclinic cell too.  The shift table is rebuilt wherever the box is uploaded.
    double shx, shy, shz;
    kn_shift(sx, sy, sz, H, shx, shy, shz);
    double dx = pos[j * 3]     + shx - pi[0];
    double dy = pos[j * 3 + 1] + shy - pi[1];
    double dz = pos[j * 3 + 2] + shz - pi[2];
    rij[o * 3] = dx; rij[o * 3 + 1] = dy; rij[o * 3 + 2] = dz;
    mask[o] = (dx * dx + dy * dy + dz * dz < rc2) ? 1 : 0;
  }
}

/* Largest squared displacement since the list was built, as a float bit pattern so a
 * plain integer atomicMax works (non-negative floats are monotonic in their bits). */
static __global__ void k_max_disp(const double* __restrict__ pos,
                                  const double* __restrict__ ref, int n,
                                  const double* __restrict__ inv,
                                  double Lx, double Ly, double Lz,
                                  float* __restrict__ out) {
  // `pos` is the wrapped CARTESIAN position and `ref` is FRACTIONAL (see the snapshot in
  // kn_nlist), so the current position is converted here and the comparison happens in
  // fractional space.
  //
  // The minimum image (d -= rint(d)) is what makes this survive the wrap: an atom that
  // crossed a face differs by a whole box length in raw fractional terms and by almost
  // nothing once folded back.  Cartesian displacement is the folded difference times the
  // box length.  First differences are taken on the fractional coordinates themselves,
  // so precision is unchanged from the Cartesian version (the offset added by the
  // fractional conversion cancels exactly).
  float m = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    const double px = pos[i * 3], py = pos[i * 3 + 1], pz = pos[i * 3 + 2];
    double fx = px * inv[0] + py * inv[3] + pz * inv[6];
    double fy = px * inv[1] + py * inv[4] + pz * inv[7];
    double fz = px * inv[2] + py * inv[5] + pz * inv[8];
    fx -= floor(fx); fy -= floor(fy); fz -= floor(fz);
    double dx = fx - ref[i * 3];
    double dy = fy - ref[i * 3 + 1];
    double dz = fz - ref[i * 3 + 2];
    dx -= rint(dx); dy -= rint(dy); dz -= rint(dz);
    dx *= Lx; dy *= Ly; dz *= Lz;
    float d2 = (float)(dx * dx + dy * dy + dz * dz);
    if (d2 > m) m = d2;
  }
  __shared__ float sm[256];
  sm[threadIdx.x] = m;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o && sm[threadIdx.x + o] > sm[threadIdx.x])
      sm[threadIdx.x] = sm[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicMax((int*)out, __float_as_int(sm[0]));
}

/* Fold "some atom moved more than half the skin" into the rebuild flag.
 *
 * The flag is only ever set here, never cleared: the host clears it at the start of the
 * call when the box has moved, which is the other reason a list stops being valid.  The
 * whole point of doing this on the device is that the host never has to read the
 * displacement back -- a per-step device synchronise in the middle of the chain stops
 * the CPU running ahead and cost far more than the rebuild it was avoiding. */
static __global__ void k_decide(const float* __restrict__ maxd2, float half2,
                                int* __restrict__ flag) {
  if (threadIdx.x == 0 && *maxd2 > half2) *flag = 1;
}

/* Grow the cell-list workspace to hold at least ncell_tot cells.  A cell is never
 * smaller than rcut/NB_R, so for a fixed box this allocates once. */
static int nlist_ws(SeA* s, long ncell_tot) {
  if (s->w_ncell_tot >= ncell_tot && s->d_wcs) return 0;
  if (s->d_wcc) cudaFree(s->d_wcc);
  if (s->d_wcs) cudaFree(s->d_wcs);
  if (s->d_wcur) cudaFree(s->d_wcur);
  s->d_wcc = s->d_wcs = s->d_wcur = nullptr;
  s->w_ncell_tot = 0;
  long cap = ncell_tot + ncell_tot / 4 + 64;
  if (cudaMalloc(&s->d_wcc, (size_t)cap * 4) != cudaSuccess ||
      cudaMalloc(&s->d_wcs, (size_t)(cap + 1) * 4) != cudaSuccess ||
      cudaMalloc(&s->d_wcur, (size_t)cap * 4) != cudaSuccess) {
    snprintf(g_err, sizeof(g_err), "nlist workspace allocation failed (%ld cells)", cap);
    return -1;
  }
  s->w_ncell_tot = cap;
  return 0;
}

/* Wrap into the box, on the device.  An atom outside [0,L) would be clamped into a
 * boundary cell and its periodic images missed entirely.  The arithmetic matches the
 * host path exactly -- fractional coordinates rather than subtracting floor(x/A)*A --
 * so the device and host builders produce bit-identical displacements and the
 * verification can demand equality instead of a tolerance. */
__global__ void kn_wrap(const double* __restrict__ pin, const double* __restrict__ inv,
                        const double* __restrict__ box, double* __restrict__ pout,
                        int n) {
  int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= n) return;
  double x = pin[a * 3], y = pin[a * 3 + 1], z = pin[a * 3 + 2];
  double fx = x * inv[0] + y * inv[3] + z * inv[6];
  double fy = x * inv[1] + y * inv[4] + z * inv[7];
  double fz = x * inv[2] + y * inv[5] + z * inv[8];
  fx -= floor(fx); fy -= floor(fy); fz -= floor(fz);
  pout[a * 3]     = fx * box[0] + fy * box[3] + fz * box[6];
  pout[a * 3 + 1] = fx * box[1] + fy * box[4] + fz * box[7];
  pout[a * 3 + 2] = fx * box[2] + fy * box[5] + fz * box[8];
}

/* Everything both entry points need from the box, computed on the host.  Nine doubles
 * and three ints; the adapter already has the box in host memory. */
struct NlBox {
  double box[9], inv[9];
  int ncell[3], R;
  long ncell_tot;
};

/* Cell list for a general (triclinic) cell.
 *
 * The grid is a uniform division of FRACTIONAL space, so cell (cx,cy,cz) is a
 * parallelepiped spanned by H[0]/ncell0, H[1]/ncell1, H[2]/ncell2 -- the cell edges
 * follow the lattice vectors and the grid stays commensurate with the cell for any
 * shape.  That is why cell_of() has always used the full inverse.
 *
 * What the orthogonal-only version got wrong was everything that assumed a cell edge
 * is parallel to a Cartesian axis:
 *
 *   - ncell came from the diagonal H[k*4], which for a sheared cell is the component
 *     of the lattice vector along x/y/z, not its length;
 *   - the stencil radius R came from the same diagonal;
 *   - inv was filled diagonally, so the "fractional" coordinate was really
 *     r/H_kk -- not a fractional coordinate at all.
 *
 * The right length for axis k is the interplanar spacing
 *     h_k = V / |b_l x b_m|        (k,l,m cyclic)
 * because a step of one cell along k moves a point by h_k/ncell_k perpendicular to the
 * other two lattice planes.  That is exactly the quantity the stencil needs, and for an
 * orthogonal cell it reduces to H[k*4], so nothing changes for the cubic case.
 */
static int nl_box(const double* h_box, double rcut, NlBox& b) {
  memcpy(b.box, h_box, 9 * sizeof(double));

  // The cell decides, not an environment variable.
  //
  // The general path below was measured 6.6% slower than the orthogonal-only grid even
  // on an orthogonal box (87.967 -> 82.196 ns/day, same frame, same protocol): the extra
  // work is the full 3x3 inverse and the interplanar-spacing geometry, which the diagonal
  // case does not need.  Making the fast path conditional on perfect orthogonality gives
  // every orthogonal cell its old speed back and still runs any triclinic cell, which is
  // the whole point -- a switch the user has to set is a switch the user has to know
  // about, and getting it wrong would either cost them 6.6% or refuse their box.
  double offd = 0.0;
  for (int a = 0; a < 3; ++a)
    for (int c = 0; c < 3; ++c)
      if (a != c) offd += fabs(b.box[a * 3 + c]);
  if (offd < 1e-9) {
    double A = b.box[0], B = b.box[4], C = b.box[8];
    if (fabs(A) < 1e-30 || fabs(B) < 1e-30 || fabs(C) < 1e-30) {
      snprintf(g_err, sizeof(g_err), "singular box");
      return -1002;
    }
    memset(b.inv, 0, sizeof(b.inv));
    b.inv[0] = 1.0 / A; b.inv[4] = 1.0 / B; b.inv[8] = 1.0 / C;
    for (int k = 0; k < 3; ++k) {
      b.ncell[k] = (int)floor(b.box[k * 4] / rcut);
      if (b.ncell[k] < 1) b.ncell[k] = 1;
      if (b.ncell[k] > 512) b.ncell[k] = 512;
    }
    b.R = 1;
    for (int k = 0; k < 3; ++k) {
      int r = (int)ceil(rcut / (b.box[k * 4] / b.ncell[k]));
      if (r > b.R) b.R = r;
    }
    if (b.R > 7) b.R = 7;
    b.ncell_tot = (long)b.ncell[0] * b.ncell[1] * b.ncell[2];
    return 0;
  }

  const double a0 = b.box[0], a1 = b.box[1], a2 = b.box[2];
  const double e0 = b.box[3], e1 = b.box[4], e2 = b.box[5];
  const double f0 = b.box[6], f1 = b.box[7], f2 = b.box[8];

  double det = a0 * (e1 * f2 - e2 * f1)
             - a1 * (e0 * f2 - e2 * f0)
             + a2 * (e0 * f1 - e1 * f0);
  if (fabs(det) < 1e-30) {
    snprintf(g_err, sizeof(g_err), "singular box");
    return -1002;
  }
  double idet = 1.0 / det;

  // Full inverse, row-vector convention: f = r . H^-1, i.e. f_c = sum_a r_a inv[a*3+c].
  // The callers already index it that way.  For a diagonal H this is 1/H_kk off-diagonal
  // zero, which is what the old code hard-coded.
  b.inv[0] = (e1 * f2 - e2 * f1) * idet;
  b.inv[1] = (a2 * f1 - a1 * f2) * idet;
  b.inv[2] = (a1 * e2 - a2 * e1) * idet;
  b.inv[3] = (e2 * f0 - e0 * f2) * idet;
  b.inv[4] = (a0 * f2 - a2 * f0) * idet;
  b.inv[5] = (a2 * e0 - a0 * e2) * idet;
  b.inv[6] = (e0 * f1 - e1 * f0) * idet;
  b.inv[7] = (a1 * f0 - a0 * f1) * idet;
  b.inv[8] = (a0 * e1 - a1 * e0) * idet;

  double cx0 = e1 * f2 - e2 * f1, cx1 = e2 * f0 - e0 * f2, cx2 = e0 * f1 - e1 * f0;
  double cy0 = f1 * a2 - f2 * a1, cy1 = f2 * a0 - f0 * a2, cy2 = f0 * a1 - f1 * a0;
  double cz0 = a1 * e2 - a2 * e1, cz1 = a2 * e0 - a0 * e2, cz2 = a0 * e1 - a1 * e0;
  double h[3];
  h[0] = fabs(det) / sqrt(cx0 * cx0 + cx1 * cx1 + cx2 * cx2);   // e x f
  h[1] = fabs(det) / sqrt(cy0 * cy0 + cy1 * cy1 + cy2 * cy2);   // f x a
  h[2] = fabs(det) / sqrt(cz0 * cz0 + cz1 * cz1 + cz2 * cz2);   // a x e
  for (int k = 0; k < 3; ++k)
    if (!(h[k] > 1e-30)) {
      snprintf(g_err, sizeof(g_err), "degenerate cell");
      return -1002;
    }

  for (int k = 0; k < 3; ++k) {
    b.ncell[k] = (int)floor(h[k] / rcut);
    if (b.ncell[k] < 1) b.ncell[k] = 1;
    if (b.ncell[k] > 512) b.ncell[k] = 512;
  }
  b.R = 1;
  for (int k = 0; k < 3; ++k) {
    int r = (int)ceil(rcut / (h[k] / b.ncell[k]));
    if (r > b.R) b.R = r;
  }
  if (b.R > 7) b.R = 7;
  b.ncell_tot = (long)b.ncell[0] * b.ncell[1] * b.ncell[2];

  // DPCE_NLBOX_DEBUG=1: report the new grid AND what the old diagonal-only formula
  // would have produced from the same box, so one run settles whether the cell count
  // moved.  A different ncell changes the candidate set and therefore the cost.
  if (getenv("DPCE_NLBOX_DEBUG")) {
    int onc[3], oR = 1;
    for (int k = 0; k < 3; ++k) {
      onc[k] = (int)floor(b.box[k * 4] / rcut);
      if (onc[k] < 1) onc[k] = 1;
      if (onc[k] > 512) onc[k] = 512;
    }
    for (int k = 0; k < 3; ++k) {
      int r = (int)ceil(rcut / (b.box[k * 4] / onc[k]));
      if (r > oR) oR = r;
    }
    if (oR > 7) oR = 7;
    fprintf(stderr,
            "[nlbox] new ncell=%d %d %d R=%d tot=%ld | old ncell=%d %d %d R=%d tot=%ld"
            " | h=%.17g %.17g %.17g | diag=%.17g %.17g %.17g\n",
            b.ncell[0], b.ncell[1], b.ncell[2], b.R, b.ncell_tot,
            onc[0], onc[1], onc[2], oR,
            (long)onc[0] * onc[1] * onc[2],
            h[0], h[1], h[2], b.box[0], b.box[4], b.box[8]);
    fflush(stderr);
  }
  return 0;
}

/* Build c_shift from `box` and push it.  Must be called wherever d_wbox is uploaded --
 * the table and the box have to describe the same cell, and in NPT the box changes
 * without the neighbour list being rebuilt.
 */
static int nl_upload_shifts(SeA* s, const double* box) {
  double h[81];
  for (int sx = -1; sx <= 1; ++sx)
    for (int sy = -1; sy <= 1; ++sy)
      for (int sz = -1; sz <= 1; ++sz) {
        int i = ((sx + 1) * 3 + (sy + 1)) * 3 + (sz + 1);
        h[i * 3 + 0] = sx * box[0] + sy * box[3] + sz * box[6];
        h[i * 3 + 1] = sx * box[1] + sy * box[4] + sz * box[7];
        h[i * 3 + 2] = sx * box[2] + sy * box[5] + sz * box[8];
      }
  CK(cudaMemcpyToSymbolAsync(c_shift, h, sizeof(h), 0, cudaMemcpyHostToDevice, s->st));
  return 0;
}

/* Follow the box: scale the stored reference positions by the same factor the barostat
 * scaled the coordinates by, so the displacement test keeps measuring motion and not
 * the barostat.  Scaling a wrapped Cartesian coordinate by the box ratio gives the new
 * wrapped coordinate, because the barostat scales about the origin in the same frame. */
static __global__ void k_scale_ref(double* __restrict__ ref, double fx, double fy,
                                   double fz, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    ref[i * 3]     *= fx;
    ref[i * 3 + 1] *= fy;
    ref[i * 3 + 2] *= fz;
  }
}

/* The search itself, once the wrapped coordinates are already in s->d_wpos. */
static int nl_run(SeA* s, const NlBox& b) {
  int n = s->natoms, nsl = s->h.n_slots, nt = s->h.ntypes;
  if (nlist_ws(s, b.ncell_tot) < 0) return -1;
  CK(cudaMemcpyAsync(s->d_wbox, b.box, 9 * sizeof(double), cudaMemcpyHostToDevice, s->st));
  if (nl_upload_shifts(s, b.box) < 0) return -1;
  CK(cudaMemcpyAsync(s->d_winv, b.inv, 9 * sizeof(double), cudaMemcpyHostToDevice, s->st));
  CK(cudaMemcpyAsync(s->d_wncell, b.ncell, 3 * 4, cudaMemcpyHostToDevice, s->st));
  CK(cudaMemset(s->d_wcc, 0, (size_t)b.ncell_tot * 4));
  CK(cudaMemset(s->d_wcur, 0, (size_t)b.ncell_tot * 4));
  CK(cudaMemset(s->d_wovf, 0, 4));

  int nb = (n + 255) / 256;
  sap_begin(s->st);
  kn_count<<<nb, 256, 0, s->st>>>(s->d_wpos, n, s->d_winv, s->d_wncell, s->d_wcc);
  CK(cudaGetLastError());
  sap_end(13, s->st);
  sap_begin(s->st);
  kn_scan<<<1, 1, 0, s->st>>>(s->d_wcc, (int)b.ncell_tot, s->d_wcs);
  CK(cudaGetLastError());
  sap_end(14, s->st);
  sap_begin(s->st);
  kn_scatter<<<nb, 256, 0, s->st>>>(s->d_wpos, n, s->d_winv, s->d_wncell, s->d_wcs, s->d_wcur,
                          s->d_wca);
  CK(cudaGetLastError());
  sap_end(15, s->st);
  size_t shmem = (size_t)NL_MC * (sizeof(uint64_t) + sizeof(int) + sizeof(uint32_t));
  if (shmem != g_attr_nl) {
    CK(cudaFuncSetAttribute(kn_nlist, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)shmem));
    g_attr_nl = shmem;
  }
  sap_begin(s->st);
  kn_nlist<<<n, NL_NT, shmem, s->st>>>(s->d_wpos, n, s->d_wbox, s->d_ctype, s->d_winv,
                                s->d_wncell, b.R, s->d_wcs, s->d_wca,
                                s->h.rcut + s->skin,
                                s->d_sel, nt, nsl, s->d_nlist, s->d_rij, s->d_nlsh,
                                s->d_nlmask, s->d_rebuild, s->d_wpos_ref,
                                s->d_nl_builds, s->d_wnc, s->d_wovf);
  CK(cudaGetLastError());
  sap_end(16, s->st);
  // No sync here: nothing on the host reads the result, and the next kernel is on
  // the same stream, so the ordering is already guaranteed.  Each of these used to
  // be a cudaStreamSynchronize on the legacy default stream, i.e. a full device
  // drain, three times per MD step.
  return 0;
}

/* Build the neighbour list straight into d_nlist/d_rij from HOST coordinates.  Nothing
 * comes back: this is the whole point, since the v1.4 ABI copies ~10 MB down per call. */
/* The skin is read once, on the first neighbour-list call.  DPCE_SKIN=0 -- the
 * default -- reproduces the previous behaviour exactly: the list is rebuilt every step,
 * and k_rij_refresh never runs because kn_nlist already wrote the pair vectors and the
 * mask. */
static void skin_init(SeA* s) {
  if (s->skin_ready) return;
  const char* e = getenv("DPCE_SKIN");
  s->skin = e ? atof(e) : 0.0;
  if (s->skin < 0.0) s->skin = 0.0;
  s->skin_ready = 1;
}

/* The skin cannot be used on a sheared cell yet.
 *
 * Its displacement test (k_max_disp) converts a fractional step to Cartesian with the
 * box's three DIAGONAL lengths.  For an orthogonal cell that is the whole matrix; for a
 * sheared one the step has off-diagonal components too, so the bound under-reports the
 * motion.  The list then stays "valid" past the point where a neighbour can have entered
 * the cutoff, and the forces go wrong with no error -- the same silent failure the skin
 * already produced once before it was disabled by default.
 *
 * Nothing has validated skin + triclinic, and the skin is off by default, so the honest
 * thing is to turn it off here rather than compute a wrong rebuild decision.  Setting
 * s->skin to 0 makes this run once: the next call returns immediately, and every later
 * step takes the (default) rebuild-every-step path.
 */
static void skin_drop_if_sheared(SeA* s, const double* h_box) {
  if (s->skin <= 0.0) return;
  double offd = 0.0;
  for (int a = 0; a < 3; ++a)
    for (int c = 0; c < 3; ++c)
      if (a != c) offd += fabs(h_box[a * 3 + c]);
  if (offd <= 1e-9) return;
  fprintf(stderr,
          "[dpce] the neighbour-list skin (DPCE_SKIN=%g) is not supported for a sheared "
          "cell; rebuilding the list every step instead.  This is the default path and "
          "does not change the result.\n", s->skin);
  fflush(stderr);
  s->skin = 0.0;
}

extern "C" int dpce_se_a_nlist(void* h, const double* h_pos, const double* h_box,
                               const int* h_types) {
  SeA* s = (SeA*)h;
  int n = s->natoms, nsl = s->h.n_slots;
  skin_init(s);
  skin_drop_if_sheared(s, h_box);
  NlBox b;
  int rc = nl_box(h_box, s->h.rcut + s->skin, b);
  if (rc != 0) return rc;
  s->wpos_h.resize((size_t)n * 3);
  for (int a = 0; a < n; ++a) {
    double x = h_pos[a * 3], y = h_pos[a * 3 + 1], z = h_pos[a * 3 + 2];
    double fx = x * b.inv[0] + y * b.inv[3] + z * b.inv[6];
    double fy = x * b.inv[1] + y * b.inv[4] + z * b.inv[7];
    double fz = x * b.inv[2] + y * b.inv[5] + z * b.inv[8];
    fx -= floor(fx); fy -= floor(fy); fz -= floor(fz);
    s->wpos_h[a * 3]     = fx * b.box[0] + fy * b.box[3] + fz * b.box[6];
    s->wpos_h[a * 3 + 1] = fx * b.box[1] + fy * b.box[4] + fz * b.box[7];
    s->wpos_h[a * 3 + 2] = fx * b.box[2] + fy * b.box[5] + fz * b.box[8];
  }
  CK(cudaMemcpyAsync(s->d_wpos, s->wpos_h.data(), (size_t)n * 3 * sizeof(double),
                     cudaMemcpyHostToDevice, s->st));
  CK(cudaMemcpy(s->d_ctype, h_types, (size_t)n * 4, cudaMemcpyHostToDevice));
  return nl_run(s, b);
}

/* The same, with the coordinates already on the device -- the OpenMM adapter's path.
 * Without this the adapter would have to bring positions down, which is the ~0.85 ms
 * per step the whole device-resident design exists to avoid. */
extern "C" int dpce_se_a_nlist_dev(void* h, const double* d_pos, const double* h_box,
                                   const int* d_types) {
  SeA* s = (SeA*)h;
  int n = s->natoms, nsl = s->h.n_slots;
  skin_init(s);
  skin_drop_if_sheared(s, h_box);
  NlBox b;
  int rc = nl_box(h_box, s->h.rcut + s->skin, b);
  if (rc != 0) return rc;
  if (nlist_ws(s, b.ncell_tot) < 0) return -1;
  CK(cudaMemcpyAsync(s->d_winv, b.inv, 9 * sizeof(double), cudaMemcpyHostToDevice, s->st));
  CK(cudaMemcpyAsync(s->d_wbox, b.box, 9 * sizeof(double), cudaMemcpyHostToDevice, s->st));
  if (nl_upload_shifts(s, b.box) < 0) return -1;
  int nb = (n + 255) / 256;
  sap_begin(s->st);
  kn_wrap<<<nb, 256, 0, s->st>>>(d_pos, s->d_winv, s->d_wbox, s->d_wpos, n);
  CK(cudaGetLastError());
  sap_end(11, s->st);
  if (d_types != s->d_ctype)
    CK(cudaMemcpy(s->d_ctype, d_types, (size_t)n * 4, cudaMemcpyDeviceToDevice));

  // ---- rebuild, or reuse? ----------------------------------------------------------
  //
  // At dt = 1 fs an atom moves ~0.002 A, so rebuilding the list every step reproduces
  // almost exactly the list it had.  The list is rebuilt only when the answer could
  // have changed:
  //
  //   * the box moved -- every wrapped coordinate and lattice image changes with it;
  //   * some atom moved more than half the skin -- past that, a pair that was outside
  //     rcut+skin could have come inside rcut and would be missing from the list.
  //
  // Between rebuilds k_rij_refresh recomputes the pair vectors from the *current*
  // positions, so the forces are always those of the current configuration; the stored
  // list only supplies which pairs to consider.
  if (s->skin <= 0.0) {
    // No skin: rebuild every step, exactly as before.  kn_nlist still consults the
    // flag, so it is set here -- an unset flag would make it skip and leave an empty
    // neighbour list.
    *s->h_flag = 1;
    CK(cudaMemcpyAsync(s->d_rebuild, s->h_flag, sizeof(int), cudaMemcpyHostToDevice,
                       s->st));
    sap_begin(s->st);
    int nlr = nl_run(s, b);
    sap_end(12, s->st);
    return nlr;
  }

  // ---- the rebuild decision ---------------------------------------------------------
  //
  // A box change invalidates the list, and not because of the displacement criterion.
  // The list stores (neighbour index, PERIODIC IMAGE) pairs, and k_rij_refresh rebuilds
  // the pair vector from the current positions and that stored image.  When the box
  // changes, the image that puts j nearest to i can change, so a shift that was right
  // when the list was built becomes wrong and the pair vector points at the wrong copy
  // of the atom.  That is a wrong force, not a small error.
  //
  // So "any box change forces a rebuild" was right, and following the box instead was
  // wrong twice: measured 534 K with a Cartesian reference and 105409 K with a
  // fractional one.  Both attempts are recorded in docs/附录/internal/.
  //
  // What WAS wrong is the tolerance.  It compared the nine box components against an
  // ABSOLUTE 1e-12, and OpenMM recomputes the box every step, so ordinary floating-point
  // noise read as a box change and the list was rebuilt far more often than the physics
  // asks for.  A relative tolerance ignores the noise; and with a
  // MonteCarloAnisotropicBarostat only an ACCEPTED move changes the box at all.
  int box_moved = !s->nl_built;
  if (!box_moved) {
    for (int k = 0; k < 9; ++k) {
      const double sc = fabs(s->box_ref[k]) > 1.0 ? fabs(s->box_ref[k]) : 1.0;
      if (fabs(h_box[k] - s->box_ref[k]) > 1e-9 * sc) { box_moved = 1; break; }
    }
  }
  *s->h_flag = box_moved;
  CK(cudaMemcpyAsync(s->d_rebuild, s->h_flag, sizeof(int), cudaMemcpyHostToDevice,
                     s->st));
  if (box_moved) {
    memcpy(s->box_ref, h_box, 9 * sizeof(double));
    s->nl_built = 1;
  }

  // The displacement test measures THERMAL motion only.  The reference is fractional and
  // the current position is Cartesian, so k_max_disp converts and takes the minimum
  // image -- see the note there.  No box term is folded in: a box change already forced
  // a rebuild above, so by here the box is the one the list was built at.
  *s->h_zero = 0.f;
  CK(cudaMemcpyAsync(s->d_wmaxd2, s->h_zero, sizeof(float), cudaMemcpyHostToDevice,
                     s->st));
  k_max_disp<<<64, 256, 0, s->st>>>(s->d_wpos, s->d_wpos_ref, n, s->d_winv,
                                    h_box[0], h_box[4], h_box[8], s->d_wmaxd2);
  CK(cudaGetLastError());
  {
    const float half = (float)(s->skin * 0.5);
    k_decide<<<1, 1, 0, s->st>>>(s->d_wmaxd2, half * half, s->d_rebuild);
    CK(cudaGetLastError());
  }
  if (getenv("DPCE_SKIN_DEBUG")) {
    // Which condition is firing?  A skin that never skips a rebuild is worse than no
    // skin, and this is what says whether it is the box test or the displacement test.
    float m2 = 0.f;
    int fl = 0;
    float h2 = (float)(s->skin * 0.5) * (float)(s->skin * 0.5);
    cudaMemcpy(&m2, s->d_wmaxd2, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&fl, s->d_rebuild, sizeof(int), cudaMemcpyDeviceToHost);
    fprintf(stderr, " [skin] box_moved=%d maxd2=%.6g half2=%.6g rebuild=%d",
            box_moved, (double)m2, (double)h2, fl);
    fflush(stderr);
  }
  sap_begin(s->st);
  int nlr = nl_run(s, b);      // kn_nlist early-exits when the flag is clear
  sap_end(12, s->st);
  if (nlr != 0) return nlr;
  {
    // The stored pair vectors are stale once the atoms have moved, and the cutoff has
    // to be reapplied to the current geometry.
    k_rij_refresh<<<n, 256, 0, s->st>>>(s->d_wpos, s->d_wbox, s->d_nlist, s->d_nlsh,
                                        n, nsl, s->h.rcut, s->d_rij, s->d_nlmask);
    CK(cudaGetLastError());
  }
  return nlr;
}

extern "C" void* dpce_se_a_dwovf(void* h) { return (void*)((SeA*)h)->d_wovf; }
/* Diagnostic: how many times the neighbour list has actually been rebuilt.  A skin
 * is only worth anything if this is far below the step count. */
extern "C" int dpce_se_a_nl_builds(void* h) {
  SeA* s = (SeA*)h;
  int v = 0;
  cudaMemcpy(&v, s->d_nl_builds, sizeof(int), cudaMemcpyDeviceToHost);
  return v;
}

extern "C" void* dpce_se_a_dwnc(void* h) { return (void*)((SeA*)h)->d_wnc; }

/* Bring the device-resident list back for verification against the reference builder.
 * Only ever called by the tests -- the production chain never downloads it. */

/* How much reuse does the coefficient table actually admit?
 *
 * k_A and k_q both read 6 doubles of table per (slot, channel) -- 48 bytes, once per
 * channel, and nsight compute says they are memory-bound (75% L1/TEX, 47% compute).
 * The only way to read fewer is to reuse a coefficient row across the slots that share
 * its (neighbour type, interval) group, and how much that buys is exactly
 * rho = edges / groups.  A high rho makes grouping worth building; rho near 1 says the
 * table is simply being read once per edge and there is nothing to amortise.
 *
 * Test-only, like the dump_* entry points: the production chain never calls it.
 */
static __global__ void k_group_keys(const DPCE_FP* __restrict__ R,
                                    const int* __restrict__ nlist,
                                    const int* __restrict__ ctype,
                                    const SeATab* __restrict__ tabs,
                                    const int32_t* __restrict__ slot_nb,
                                    int ntypes, int n_slots,
                                    int* __restrict__ keys) {
  const int i = blockIdx.x;
  const int ct = ctype[i];
  for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
    int o = i * n_slots + s;
    if (nlist[o] < 0) { keys[o] = -1; continue; }
    const SeATab& T = tabs[ct * ntypes + slot_nb[s]];
    int idx; DPCE_FP t;
    locate(R[(size_t)i * n_slots * SE_A_ND + s * SE_A_ND], idx, t, T);
    if (idx < 0) idx = 0;
    if (idx >= CNT_SEG) idx = CNT_SEG - 1;
    keys[o] = slot_nb[s] * CNT_SEG + idx;
  }
}

extern "C" int dpce_se_a_group_keys(void* h, int* out_keys) {
  SeA* s = (SeA*)h;
  int n = s->natoms, nsl = s->h.n_slots, nt = s->h.ntypes;
  size_t nb = (size_t)n * nsl;
  // The kernel writes to device memory; the caller's array is host memory.
  int* d_k = nullptr;
  CK(cudaMalloc(&d_k, nb * sizeof(int)));
  k_group_keys<<<n, 256, 0, s->st>>>(s->d_R, s->d_nlist, s->d_ctype, s->d_tabs,
                                     s->d_slot_nb, nt, nsl, d_k);
  CK(cudaGetLastError());
  CK(cudaMemcpy(out_keys, d_k, nb * sizeof(int), cudaMemcpyDeviceToHost));
  cudaFree(d_k);
  return 0;
}

extern "C" int dpce_se_a_dump_nlist(void* h, int* out) {
  SeA* s = (SeA*)h;
  CK(cudaMemcpy(out, s->d_nlist, (size_t)s->natoms * s->h.n_slots * 4,
                cudaMemcpyDeviceToHost));
  return 0;
}
extern "C" int dpce_se_a_dump_rij(void* h, DPCE_FP* out) {
  SeA* s = (SeA*)h;
  CK(cudaMemcpy(out, s->d_rij, (size_t)s->natoms * s->h.n_slots * 3
                * sizeof(DPCE_FP), cudaMemcpyDeviceToHost));
  return 0;
}
extern "C" int dpce_se_a_dump_ovf(void* h, int* out) {
  SeA* s = (SeA*)h;
  // a blocking cudaMemcpy runs on the default stream and does NOT wait for our
  // non-blocking one, so the data would still be in flight
  CK(cudaStreamSynchronize(s->st));
  CK(cudaMemcpy(out, s->d_wovf, 4, cudaMemcpyDeviceToHost));
  return 0;
}

// --- device-resident chain support -------------------------------------------
// Upload the neighbour list once; hand out the internal device pointers so a caller
// can chain se_a -> energy DAG -> se_a without any of the big buffers touching the host.
extern "C" int dpce_se_a_stage(void* h, const int* nl, const DPCE_FP* rij,
                               const int* ctype) {
  SeA* s = (SeA*)h;
  int n = s->natoms, nsl = s->h.n_slots;
  CK(cudaMemcpy(s->d_nlist, nl, (size_t)n * nsl * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(s->d_rij, rij, (size_t)n * nsl * 3 * sizeof(DPCE_FP),
                cudaMemcpyHostToDevice));
  CK(cudaMemcpyAsync(s->d_ctype, ctype, (size_t)n * 4, cudaMemcpyHostToDevice, s->st));
  return 0;
}

extern "C" void* dpce_se_a_dnlist(void* h) { return (void*)((SeA*)h)->d_nlist; }
extern "C" void* dpce_se_a_drij(void* h) { return (void*)((SeA*)h)->d_rij; }
extern "C" void* dpce_se_a_dctype(void* h) { return (void*)((SeA*)h)->d_ctype; }
extern "C" void* dpce_se_a_ddd(void* h) { return (void*)((SeA*)h)->d_dd; }

/* Which dtype this library was built as.  The Python side asks instead of being told,
 * so a stale flag cannot make it allocate fp64 buffers against an fp32 module. */
extern "C" int dpce_se_a_elem_size(void) { return (int)sizeof(DPCE_FP); }