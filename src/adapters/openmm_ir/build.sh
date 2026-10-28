#!/bin/bash
# Build libOpenMMDpceIrCUDA.so -- this package's OpenMM adapter.
#
# Nothing under the shared Python environment is written to: the library is produced
# inside this tree and loaded explicitly by the caller, so the stock
# OpenMMDeepmdPlugin stays exactly as it is.
#
# The OpenMM plugin API headers and the DPCE Force class (api/, include/, kernels/,
# src/dpce_om_force.cpp) are the interface this adapter implements, not its
# implementation, and they are shipped here already.  src/dpce_om_override.cpp is the
# file that actually replaces the stock kernel and is the only thing that differs
# between engines.
#
# Optional: point DPCE_V14 at a v1.4 tree to build its fast path in as well.  Without
# it the fast path is compiled out and every model runs the chain -- this package is
# the generic version and does not depend on the older one.
#
# The rpath for the three sibling libraries is written as $ORIGIN rather than as the
# build-time path.  An absolute rpath is baked into the .so and pins it to the directory
# it was compiled in, so moving or copying the tree -- onto another machine, onto a
# shared volume, into a container -- makes the library unloadable with an error that
# names a path the user has never seen.  $ORIGIN is resolved at load time relative to the
# .so itself, which is the only thing that stays true across a move.  (`$E/lib` stays
# absolute: it is the Python environment, and there is no relative path to it.)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)          # <pkg>/src/adapters/openmm_ir
SRC=$(cd "$HERE/../.." && pwd)               # <pkg>/src
PKG=$(cd "$SRC/.." && pwd)                   # <pkg>

. "$PKG/scripts/env.sh"

E=${DPCE_ENV:?scripts/env.sh did not set DPCE_ENV}
NVCC=${DPCE_NVCC:?scripts/env.sh did not set DPCE_NVCC}
CUDINC=${DPCE_CUDA_INC:?scripts/env.sh did not set DPCE_CUDA_INC}
CUDLIB=${DPCE_CUDA_LIB:?scripts/env.sh did not set DPCE_CUDA_LIB}
# libcuda.so exists only as the toolkit stub, and the conda env ships libcudart.so.12
# without a bare .so symlink, so the two directories are not interchangeable.
STUBS=${DPCE_CUDA_STUBS:?scripts/env.sh did not set DPCE_CUDA_STUBS}
ARCH=${DPCE_ARCH:-sm_70}

cd "$HERE"

V14FLAGS=""
V14LIBS=""
V14RPATH=""
if [ -n "$DPCE_V14" ] && [ -d "$DPCE_V14/src/runtime" ]; then
  echo "--- v1.4 fast path: ON ($DPCE_V14) ---"
  V14FLAGS="-DDPCE_HAVE_V14 -I$DPCE_V14/include"
  V14LIBS="-L$DPCE_V14/src/runtime -ldpce"
  V14RPATH="-Wl,-rpath,$DPCE_V14/src/runtime"
else
  echo "--- v1.4 fast path: OFF (set DPCE_V14 to a v1.4 tree to enable) ---"
fi

echo "--- device glue (nvcc) ---"
$NVCC -arch=$ARCH -O3 -Xcompiler -fPIC -c kernels/dpce_om_kernels.cu -o dpce_om_kernels.o

if [ -e "$E/lib/libOpenMMDeepmd.so" ]; then
echo "--- host side (g++) ---"
g++ -O2 -fPIC -shared -std=c++11 \
    -DOPENMM_BUILDING_SHARED_LIBRARY \
    $V14FLAGS \
    -I"$E/include" -I"$CUDINC" -I"$SRC/generic" \
    -Iinclude -Iapi -I. \
    src/dpce_om_override.cpp \
    dpce_om_kernels.o \
    -o libOpenMMDpceIrCUDA.so \
    -L"$E/lib" -L"$E/lib/plugins" -L"$SRC/generic" -L"$SRC/torch_shim" \
    $V14LIBS \
    -L"$CUDLIB" -L"$STUBS" \
    -lOpenMM -lOpenMMCUDA -lOpenMMDeepmd -ldpce_se_a -ldpce_generic -lcublas \
    -ldpce_torch \
    -lcuda -lcudart \
    -Wl,--allow-multiple-definition -Wl,--no-as-needed \
    -Wl,-rpath,"$E/lib" \
    -Wl,-rpath,'$ORIGIN/../../generic' -Wl,-rpath,'$ORIGIN/../../torch_shim' \
    $V14RPATH

echo "--- result ---"
ls -la libOpenMMDpceIrCUDA.so
nm -D --defined-only libOpenMMDpceIrCUDA.so | grep -i 'registerKernelFactories' && echo BUILD_OK || true
else
echo "--- override skipped: $E/lib/libOpenMMDeepmd.so is not present (standalone-only) ---"
fi

# ---------------------------------------------------------------------------------
# The standalone library: the same engine, with this package's own Force instead of the
# stock plugin's.
#
# It exists because the override above links libOpenMMDeepmd.so, and that library needs
# 127 shared objects including libtensorflow_cc -- so any machine running the override
# needs a working TensorFlow C++ runtime, whatever the products need.  This build links
# no part of the stock plugin, and neither includes its headers nor its -L path, so a
# stray dependency cannot creep back in unnoticed.
#
# Both libraries export registerKernelFactories and both may be built; a caller loads
# one or the other, never both (they would register under different names, so the
# failure would be a silent double-registration rather than a crash).
echo
echo "--- standalone library (no OpenMMDeepmd, no TensorFlow) ---"
g++ -O2 -fPIC -shared -std=c++11 \
    -DOPENMM_BUILDING_SHARED_LIBRARY \
    -DDPCE_STANDALONE \
    $V14FLAGS \
    -I"$E/include" -I"$CUDINC" -I"$SRC/generic" \
    -Iinclude -I. \
    src/dpce_om_override.cpp \
    src/dpce_om_force.cpp \
    dpce_om_kernels.o \
    -o libDpceForceStandalone.so \
    -L"$E/lib" -L"$E/lib/plugins" -L"$SRC/generic" -L"$SRC/torch_shim" \
    $V14LIBS \
    -L"$CUDLIB" -L"$STUBS" \
    -lOpenMM -lOpenMMCUDA -ldpce_se_a -ldpce_generic -lcublas \
    -ldpce_torch \
    -lcuda -lcudart \
    -Wl,--allow-multiple-definition -Wl,--no-as-needed \
    -Wl,-rpath,"$E/lib" \
    -Wl,-rpath,'$ORIGIN/../../generic' -Wl,-rpath,'$ORIGIN/../../torch_shim' \
    $V14RPATH

echo "--- standalone result ---"
ls -la libDpceForceStandalone.so
if nm -D --defined-only libDpceForceStandalone.so | grep -q 'registerKernelFactories' &&
   nm -D --defined-only libDpceForceStandalone.so | grep -q 'dpce_attach_force'; then
    echo "STANDALONE_OK"
else
    echo "STANDALONE_MISSING_SYMBOLS" >&2
    exit 1
fi
# The point of this build is the absence of these.  Checked, not assumed -- and checked
# against LIBRARY NAMES, not against the raw ldd lines.
#
# `ldd | grep deepmd` looks right and is not: ldd prints resolved paths, and a machine
# with a directory *called* deepmd-kit on the library path resolves unrelated libraries
# through it -- libnccl, libcurand, libcudnn, all of them perfectly innocent -- so the
# check fires on a build that has no TensorFlow in it at all.  That is a false alarm on
# exactly the machines this check exists for.  The library name is the first field; that
# is what gets compared.
#
# `|| true` is not decoration: `grep -c` exits 1 when the count is zero, this script runs
# under `set -e`, and a command substitution inherits that status -- so the check would
# abort the build precisely when it found nothing wrong.  Zero is the answer we want.
tf_in_chain() {
    ldd "$1" 2>/dev/null | awk '{print $1}' | grep -cE '^lib(tensorflow|deepmd)' || true
}
N=$(tf_in_chain libDpceForceStandalone.so)
if [ "$N" != "0" ]; then
    echo "STANDALONE STILL LINKS DEEPMD/TENSORFLOW ($N libraries):" >&2
    ldd libDpceForceStandalone.so | awk '{print $1}' | grep -E '^lib(tensorflow|deepmd)' >&2
    exit 1
fi
# Printed rather than merely asserted: the contrast with the override is the whole point,
# and a number in the log is what lets someone confirm it later.
echo "  direct NEEDED, deepmd/tensorflow : $(objdump -p libDpceForceStandalone.so | grep NEEDED | grep -ciE 'lib(tensorflow|deepmd)')"
echo "  whole chain,     deepmd/tensorflow : $N"
echo "  (override, same machine          : $(tf_in_chain libOpenMMDpceIrCUDA.so))"
echo "NO_TF_DEPENDENCY_OK"
