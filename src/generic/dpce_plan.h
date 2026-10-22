// DPCE generic execution plan -- on-disk layout shared by the planner (Python,
// ir/planbin.py) and the generic CUDA backend.
//
// Every tensor is 2-D (rows, cols) with cols >= 1; a 1-D tensor [r] is (r, 1) and a
// scalar is (1, 1).  Buffers are flat float64 arrays; a logical tensor occupies the
// first rows*cols entries of its physical slot (slots are reused, so a physical
// buffer can be larger than any single logical tensor).
#ifndef DPCE_PLAN_H
#define DPCE_PLAN_H

#include <stdint.h>

#define DPCE_PLAN_MAGIC   0x4E475044u   /* "DPGN" */
#define DPCE_PLAN_VERSION 2
#define DPCE_MAX_IN       4

enum {
  /* forward */
  DPCE_OP_NOP = 0, DPCE_OP_CONST, DPCE_OP_LINEAR, DPCE_OP_BIAS, DPCE_OP_ADD,
  DPCE_OP_MUL, DPCE_OP_SUB, DPCE_OP_DIV, DPCE_OP_TANH, DPCE_OP_SIGMOID,
  DPCE_OP_SILU, DPCE_OP_SCALESHIFT, DPCE_OP_CONCAT, DPCE_OP_GATHER,
  DPCE_OP_MASK, DPCE_OP_SUM, DPCE_OP_GROUPED_LINEAR,
  /* the fused fitting-block epilogue: out = (prev) + scale * act(gemm + bias) */
  DPCE_OP_EPILOGUE,
  /* backward */
  DPCE_OP_COPY, DPCE_OP_NEG, DPCE_OP_ADD_INTO, DPCE_OP_REDUCE_ROWS,
  DPCE_OP_BROADCAST, DPCE_OP_LINEAR_BWD, DPCE_OP_MUL_BWD_B, DPCE_OP_TANH_BWD,
  DPCE_OP_SIGMOID_BWD, DPCE_OP_SILU_BWD, DPCE_OP_SCATTER, DPCE_OP_CONCATSPLIT,
  DPCE_OP_MASK_BWD, DPCE_OP_SCALESHIFT_BWD, DPCE_OP_SUM_BWD,
  DPCE_OP_EPILOGUE_BWD,
  DPCE_OP_SCATTER_ADD,
  DPCE_OP_COUNT
};

/* DPCE_OP_EPILOGUE aux flags (a[0]) */
#define DPCE_EPI_TANH     1
#define DPCE_EPI_SIGMOID  2
#define DPCE_EPI_SILU     4
#define DPCE_EPI_RESIDUAL 8
#define DPCE_EPI_SCALE    16

enum { DPCE_ROLE_DESCRIPTOR = 0, DPCE_ROLE_TYPE = 1 };
enum { DPCE_BC_NONE = 0, DPCE_BC_ROW = 1 };
enum { DPCE_DT_F64 = 0, DPCE_DT_F32 = 1, DPCE_DT_I32 = 2, DPCE_DT_I64 = 3 };

typedef struct {
  int32_t op, out, n_in, in[DPCE_MAX_IN];
  int64_t a[4];
  int64_t list_off, list_len;
} DpceNode;

typedef struct {
  int64_t out_rows, out_cols;
  int64_t in_rows[DPCE_MAX_IN], in_cols[DPCE_MAX_IN];
} DpceShape;

typedef struct {
  int64_t offset, nbytes, shape[4];
  int32_t dtype, rank, pad0, pad1;
} DpceTensor;

typedef struct {
  uint32_t magic, version;
  int32_t n_fwd, n_fwd_slots, n_vjp, n_vjp_slots, n_tensors, n_aux;
  int32_t seed_slot, vjp_out_slot, atom_energy_slot, energy_slot;
  int32_t desc_slot, type_slot, ntypes, n_atoms;
  int64_t fwd_arena, vjp_arena;
} DpceHeader;

#endif  /* DPCE_PLAN_H */
