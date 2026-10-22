#!/bin/bash
# Build the generic CUDA backend and the descriptor modules.  Read-only with respect to
# everything else: nothing is installed and nothing outside this tree is written.
#
# Toolchain and architecture come from the package environment (scripts/env.sh), so
# there is one place to point at a different CUDA toolkit or a different card:
#
#   DPCE_NVCC   nvcc to use          (default: $DPCE_CUDA/bin/nvcc, itself found from
#                                     CUDA_HOME or the toolkit that is on PATH)
#   DPCE_ARCH   compute capability   (default sm_70; atomicAdd(double*) needs >= sm_60)
#   DPCE_FP     compute dtype        (default double; `float` builds the fp32 engine)
#
# Nothing here is an absolute path into any particular machine.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
. "$ROOT/scripts/env.sh"

NVCC=${DPCE_NVCC:?scripts/env.sh did not set DPCE_NVCC}
ARCH=${DPCE_ARCH:-sm_70}
# extra -D flags, for sweeping compile-time tuning constants without editing the source
EXTRA=${DPCE_NVCC_EXTRA:-}

# The compute dtype.  This is the one place it is chosen, and the resulting library
# reports it back through dpce_{se_a,generic}_elem_size(), so no caller, script or
# artifact has to be told separately -- the failure mode being avoided is the v1.4 one,
# where a hand-set flag went undefined and the "fp32" library quietly ran Dgemm on
# float buffers.
if [ "${DPCE_FP:-double}" = "float" ]; then
  EXTRA="$EXTRA -DDPCE_FP=float"
  FPNAME=fp32
else
  FPNAME=fp64
fi

echo "nvcc: $NVCC   arch: $ARCH   compute dtype: $FPNAME"
$NVCC -O3 -std=c++14 -arch=$ARCH -shared -Xcompiler -fPIC $EXTRA \
      "$HERE/dpce_generic.cu" -lcublas -o "$HERE/libdpce_generic.so"
echo "built $HERE/libdpce_generic.so (arch $ARCH)"
$NVCC -O3 -std=c++14 -arch=$ARCH -shared -Xcompiler -fPIC $EXTRA \
      "$HERE/dpce_se_a.cu" -lcublas -o "$HERE/libdpce_se_a.so"
echo "built $HERE/libdpce_se_a.so (arch $ARCH)"
