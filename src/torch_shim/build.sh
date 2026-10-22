#!/bin/bash
# Build libdpce_torch.so -- the TorchScript / AOTInductor fitting net behind a C ABI.
#
# Links libtorch out of the Python environment's own torch install rather than a
# separate libtorch download: it is the same build the artifact was traced with, and
# matching the two is the whole reason the artifact loads at all.  Nothing in the
# environment is written to.
#
# The torch install is located by globbing lib/python*/site-packages/torch, so a
# different Python minor version does not need an edit here.  Override DPCE_TORCH_ROOT
# if torch lives somewhere else.
#
# Called DPCE_TORCH_ROOT and not DPCE_TORCH, because the adapter uses DPCE_TORCH for
# something else entirely: the fitting-net artifact to load at run time.  One name for
# two meanings is a trap that has already sprung -- a deployment that set DPCE_TORCH to
# its torch install (which is what this file's message used to tell people to do) found
# the value read back at run time as an artifact path, and the failure surfaced as
# "<some directory>.meta.json is missing", which names neither the variable nor the
# reason.  Build-time prefix and run-time artifact now have their own names.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
. "$ROOT/scripts/env.sh"

if [ -n "$DPCE_TORCH_ROOT" ]; then
  TORCH=$DPCE_TORCH_ROOT
else
  TORCH=$(ls -d "$DPCE_ENV"/lib/python*/site-packages/torch 2>/dev/null | head -1)
fi

if [ -z "$TORCH" ] || [ ! -d "$TORCH/include" ]; then
  echo "no torch headers found under $DPCE_ENV" >&2
  echo "  looked for: $DPCE_ENV/lib/python*/site-packages/torch" >&2
  echo "  is torch installed in that environment?  override with DPCE_TORCH_ROOT=/path/to/torch" >&2
  exit 1
fi

CUDINC=${DPCE_CUDA_INC:?scripts/env.sh did not set DPCE_CUDA_INC}
CUDLIB=${DPCE_CUDA_LIB:?scripts/env.sh did not set DPCE_CUDA_LIB}

echo "torch: $TORCH"
g++ -O2 -fPIC -shared -std=c++17 \
    -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"$TORCH/include" \
    -I"$TORCH/include/torch/csrc/api/include" \
    -I"$CUDINC" \
    "$HERE/dpce_torch.cpp" \
    -o "$HERE/libdpce_torch.so" \
    -L"$TORCH/lib" -L"$CUDLIB" \
    -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart \
    -Wl,-rpath,"$TORCH/lib" -Wl,-rpath,"$CUDLIB" \
    -Wl,--no-as-needed

echo "--- result ---"
ls -la "$HERE/libdpce_torch.so"
nm -D --defined-only "$HERE/libdpce_torch.so" | grep dpce_torch_ && echo BUILD_OK
