// S6: OpenMM <-> DPCE engine device-side glue.
//
// The stock OpenMMDeepmdPlugin moves everything through the host:
//     context.getPositions()  -> vector<Vec3> on the CPU          (full D2H, ~0.85 ms)
//     host pack into dcoord, reordering by type
//     dp.compute(...)                                              (host, blocking)
//     host unpack into AddedForces
//     networkForces.upload()                                       (full H2D)
//     addForces kernel scatter-add into OpenMM's fixed-point force buffer
//
// This adapter keeps the coordinates and the forces on the device.  Only the scalar energy
// crosses back, which the guide explicitly permits ("允许必须的 scalar energy 回传").
//
// Verified against OpenMM 8.2.0 + OpenMMDeepmdPlugin 0.3.0:
//   * posq is a float4 array in NANOMETRES (mixed precision, the default).  w carries the
//     charge and is not touched here.
//   * the force buffer is `long long`, FIXED POINT at 2^32, stored as THREE PLANES with
//     stride paddedNumAtoms (x at [i], y at [i+padded], z at [i+2*padded]).
//   * the CUDA platform reorders atoms; atomIndex[gpuAtom] is the ORIGINAL particle index.
//     Everything the plugin sees (getPositions, AddedForces) is in original order, and the
//     stock addForces kernel gathers with atomIndex to scatter into the sorted buffer.

#include <cuda_runtime.h>

#ifndef DPCE_OM_NT
#define DPCE_OM_NT 256
#endif

#define OM_FIXED_SCALE 4294967296.0   /* 2^32, matches OpenMM's fixed-point force format */

// posq(float4, nm, GPU-sorted order) -> engine coords(double, Angstrom, ENGINE order)
//
// `perm[e]` is the GPU-sorted atom index of engine atom e.  The engine requires its atoms
// sorted by type (that is what the frozen DeePMD graph's Slice nodes assume, and what the
// context's cached type-block boundary n0 encodes), while OpenMM hands us whatever order the
// CUDA platform chose -- so this is where the type reordering happens.
__global__ void k_om_posq_to_engine(const float4* __restrict__ posq,
                                    const float4* __restrict__ corr,
                                    const int* __restrict__ perm,
                                    double* __restrict__ eng_pos,
                                    double coord_coeff, int natoms) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= natoms) return;
  int g = perm[e];
  float4 p = posq[g];
  // Mixed precision keeps the low-order bits of every coordinate in a SEPARATE array
  // (posqCorrection), so reading posq alone silently rounds the positions to float32 --
  // ~1e-7 relative, which is exactly the size of the force mismatch this adapter showed.
  // The two floats together carry the full double, so add them back in double.
  double x = (double)p.x, y = (double)p.y, z = (double)p.z;
  if (corr != nullptr) {
    float4 c = corr[g];
    x += (double)c.x;
    y += (double)c.y;
    z += (double)c.z;
  }
  eng_pos[e * 3 + 0] = x * coord_coeff;
  eng_pos[e * 3 + 1] = y * coord_coeff;
  eng_pos[e * 3 + 2] = z * coord_coeff;
}

// engine forces(double, eV/Angstrom, ENGINE order) -> OpenMM fixed-point force buffer.
//
// This is the device-side equivalent of the stock plugin's
//     AddedForces[atom_index*3+c] = lambda * dforce[ii*3+c] * forceUnitCoeff;
//     networkForces.upload(AddedForces);
//     addForces<<<>>>(networkForces, cu.getForce(), cu.getAtomIndexArray(), ...)
// fused into one pass: it applies the unit coefficient, encodes to fixed point, and
// scatter-ADDS into the plane-strided buffer at the GPU-sorted index.
//
// `orig[e]` is the ORIGINAL particle index of engine atom e.  The engine's own ordering is
// type-sorted, so we cannot reuse the stock kernel's single atomIndex gather -- we need
// orig[] to go engine -> original, then atomIndexInv[] to go original -> GPU-sorted.
// Templated on the engine's element type: the engine is built as float64 or float32 by a
// compile-time switch (DPCE_FP), and the buffer handed over here is whichever it was
// built as.  Reading a float buffer as double gives forces that look plausible and are
// wrong -- and it would be wrong silently, because every other stage still lines up.
// The arithmetic below stays double either way: the fixed-point encode is 2^32 and the
// lambda/unit coefficients are double, so widening once here costs nothing.
template <typename EF>
__global__ void k_engine_forces_to_om(const EF* __restrict__ eng_f,
                                      const int* __restrict__ orig,
                                      const int* __restrict__ atom_index_inv,
                                      long long* __restrict__ force_buffers,
                                      int padded_num_atoms, double force_coeff,
                                      double lambda, int natoms) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= natoms) return;
  int gpu_atom = atom_index_inv[orig[e]];
  if (gpu_atom < 0 || gpu_atom >= padded_num_atoms) return;
  double fx = lambda * (double)eng_f[e * 3 + 0] * force_coeff;
  double fy = lambda * (double)eng_f[e * 3 + 1] * force_coeff;
  double fz = lambda * (double)eng_f[e * 3 + 2] * force_coeff;
  // += : other forces (bonded, barostat bookkeeping) already live in the buffer
  atomicAdd((unsigned long long*)&force_buffers[gpu_atom], (unsigned long long)(long long)(fx * OM_FIXED_SCALE));
  atomicAdd((unsigned long long*)&force_buffers[gpu_atom + padded_num_atoms], (unsigned long long)(long long)(fy * OM_FIXED_SCALE));
  atomicAdd((unsigned long long*)&force_buffers[gpu_atom + 2 * padded_num_atoms], (unsigned long long)(long long)(fz * OM_FIXED_SCALE));
}

// Build the original -> GPU-sorted inverse map once, from OpenMM's atomIndex array.
__global__ void k_invert_atom_index(const int* __restrict__ atom_index,
                                    int* __restrict__ inv, int natoms) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= natoms) return;
  inv[atom_index[i]] = i;
}

extern "C" void dpce_om_launch_posq_to_engine(const void* posq, const void* corr,
                                              const int* perm, double* out,
                                              double coord_coeff, int natoms, cudaStream_t st) {
  int nb = (natoms + DPCE_OM_NT - 1) / DPCE_OM_NT;
  k_om_posq_to_engine<<<nb, DPCE_OM_NT, 0, st>>>(
      (const float4*)posq, (const float4*)corr, perm, out, coord_coeff, natoms);
}

// elem_size is the engine's element size, from dpce_se_a_elem_size(): 4 or 8.
extern "C" void dpce_om_launch_forces_to_om(const void* eng_f, const int* orig,
                                            const int* atom_index_inv,
                                            void* force_buffers, int padded_num_atoms,
                                            double force_coeff, double lambda, int natoms,
                                            int elem_size, cudaStream_t st) {
  int nb = (natoms + DPCE_OM_NT - 1) / DPCE_OM_NT;
  if (elem_size == 4) {
    k_engine_forces_to_om<float><<<nb, DPCE_OM_NT, 0, st>>>(
        (const float*)eng_f, orig, atom_index_inv, (long long*)force_buffers,
        padded_num_atoms, force_coeff, lambda, natoms);
    return;
  }
  if (elem_size != 8) return;   // refuse rather than guess
  k_engine_forces_to_om<double><<<nb, DPCE_OM_NT, 0, st>>>(
      (const double*)eng_f, orig, atom_index_inv, (long long*)force_buffers,
      padded_num_atoms, force_coeff, lambda, natoms);
}

extern "C" void dpce_om_launch_invert(const int* atom_index, int* inv, int natoms,
                                      cudaStream_t st) {
  int nb = (natoms + DPCE_OM_NT - 1) / DPCE_OM_NT;
  k_invert_atom_index<<<nb, DPCE_OM_NT, 0, st>>>(atom_index, inv, natoms);
}

// Total energy, on the device: the per-atom energies are already there, and the only thing
// that must cross back to the host is this one scalar.
__global__ void k_sum_energy(const double* __restrict__ e, int n, double* __restrict__ out) {
  extern __shared__ double s[];
  double acc = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) acc += e[i];
  s[threadIdx.x] = acc;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[0] = s[0];
}

extern "C" void dpce_om_launch_sum_energy(const double* e, int n, double* out,
                                          cudaStream_t st) {
  k_sum_energy<<<1, 256, 256 * sizeof(double), st>>>(e, n, out);
}
