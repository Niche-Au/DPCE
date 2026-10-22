#!/bin/bash
# Build everything this package needs, in order.
#
#   bash scripts/build_all.sh
#
# Five shared libraries come out.  Three are the engine, split because they have three
# different jobs:
#
#   src/generic/libdpce_se_a.so     the descriptor: tabulated se_e2_a + neighbour list
#   src/generic/libdpce_generic.so  the energy DAG interpreter, driven by a plan
#   src/torch_shim/libdpce_torch.so the C ABI in front of a TorchScript / AOTI artifact
#
# and two are adapters, which are two ways in rather than two versions:
#
#   .../openmm_ir/libOpenMMDpceIrCUDA.so     overrides the stock plugin's kernel, and
#                                            therefore links the stock plugin
#   .../openmm_ir/libDpceForceStandalone.so  carries its own Force and links no part of
#                                            it, so no TensorFlow runtime is loaded
#
# A caller loads one adapter, not both.
#
# The Python environment and the stock OpenMMDeepmdPlugin are never written to.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"

echo "=== package   $DPCE_ROOT"
echo "=== env       $DPCE_ENV"
echo "=== cuda      $DPCE_CUDA   arch $DPCE_ARCH"

echo
echo "=== [1/3] CUDA backend ==="
DPCE_ARCH=$DPCE_ARCH bash "$DPCE_ROOT/src/generic/build.sh"

echo
echo "=== [2/3] torch shim ==="
bash "$DPCE_ROOT/src/torch_shim/build.sh"

echo
echo "=== [3/3] OpenMM adapter ==="
bash "$DPCE_ROOT/src/adapters/openmm_ir/build.sh"

echo
echo "=== done ==="
ls -la "$DPCE_ROOT/src/generic"/*.so "$DPCE_ROOT/src/torch_shim"/*.so \
       "$DPCE_ROOT/src/adapters/openmm_ir"/*.so
