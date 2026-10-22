// G4: parameterised se_e2_a compressed descriptor -- parameter block.
//
// The Python side writes it (ir/seabin.py); the CUDA side (dpce_se_a.cu) reads it.
// Nothing about the model's shape is a compile-time constant of the backend.
#ifndef DPCE_SE_A_H
#define DPCE_SE_A_H

#include <stdint.h>

#define DPCE_SE_A_MAGIC   0x45535044u   /* "DPSE" */
#define DPCE_SE_A_VERSION 1
#define DPCE_SE_A_KIND_TABULATED 0
#define DPCE_SE_A_KIND_MLP       1

/* Exactly the on-disk header: 64 bytes, no pointers, so sizeof() == the file's
 * header length and the arrays that follow start where the writer put them. */
typedef struct {
  uint32_t magic, version;
  int32_t ntypes, n_slots, n_dim, M, axis, n_tables, kind, pad;
  double rcut, rcut_smth, divisor;
} DpceSeAHdr;

/* --- MLP embedding (G5) -------------------------------------------------
 * The edge-embedding sub-DAG is shipped as a flat node list, exactly like the main
 * energy DAG, so the CUDA side is a generic interpreter rather than a fixed function.
 *   op codes match dpce_plan.h (Linear=2, Bias=3, Add=4, Tanh=8, Concat=12, ...)
 */
typedef struct {
  int32_t op, out, n_in, in[4];
  int64_t tensor, rows, cols;
  int64_t in_rows[4], in_cols[4];
} SeANode;                       /* 120 bytes, matches ir/seabin.py NODE_FMT */

typedef struct {
  int32_t center_type, neighbor_type, first_buf, out_buf;
  int64_t m;                     /* rows of every buffer of this group */
} SeAGroup;

#endif  /* DPCE_SE_A_H */
