#!/bin/bash
# A .pb in, everything the runtime needs out.
#
#   bash scripts/export_model.sh <tag> [--no-aoti]
#
# <tag> is the model's filename without .pb, under models/.  Four things are produced:
#
#   results/ir/<tag>.dpce/        the IR package (what the model *is*)
#   results/plan/<tag>/           plan.bin + se_a.bin + tensors.bin + atypes.bin,
#                                 which is what the OpenMM adapter loads
#   results/perf/torch_<tag>.pt   the fitting net as TorchScript
#   results/perf/aoti_<tag>.pt2   the same, AOTInductor-compiled (Inductor's fused
#                                 Triton kernels baked in; this is the fastest one)
#
# The AOTI step is the slow one -- ~18 s for the 2592-atom water model on a 4090D, more
# for bigger fitting nets -- and it is the one that matters for speed: measured on a
# V100S the fitting net runs 1.339 ms as AOTI against 1.518 ms traced.
# It is also the only step that needs an idle GPU to time -- compiling does not, so
# skip the timing unless the card is free.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"

TAG=${1:?usage: export_model.sh <tag> [--no-aoti]}
shift || true
cd "$DPCE_ROOT/src"

echo "=== [1/4] IR package ==="
python tools/g1_build_ir.py "$TAG" | tail -25

echo
echo "=== [2/4] plan + descriptor parameters ==="
python tools/export_plan.py "$TAG"

echo
echo "=== [3/4] TorchScript fitting net ==="
python tools/export_torchscript.py "$TAG"

if [ "$1" = "--no-aoti" ]; then
  echo
  echo "=== [4/4] AOTInductor: skipped (--no-aoti) ==="
  exit 0
fi

echo
echo "=== [4/4] AOTInductor (a few seconds to a few minutes) ==="
# Inductor links the generated C++ against -lcuda, and the toolkit ships libcuda.so
# only as a stub.  Without this the step dies in collect2 with `cannot find -lcuda`.
export LIBRARY_PATH="$DPCE_CUDA_STUBS${LIBRARY_PATH:+:$LIBRARY_PATH}"
python tools/export_aoti.py "$TAG"

echo
echo "=== [5/5] runtime.json ==="
# Everything the runtime needs, recorded next to the plan.  With this in place a user's
# own OpenMM script only has to load the adapter library and pass the .pb to
# DeepPotentialModel -- it does not have to export DPCE_PLAN or DPCE_TORCH, and cannot
# silently point at the wrong atom count's artifact.
python tools/write_runtime_json.py "$TAG"

echo
echo "=== [6/6] make the plan findable from the .pb ==="
# The adapter resolves the plan directory as `<graph>.plan` unless DPCE_PLAN says
# otherwise, and it can see nothing else.  The plan lives in results/plan/<tag> but the
# graph lives in models/, so without this link every user has to export DPCE_PLAN --
# and getting it wrong is a hard refusal at Context creation.  A symlink next to the
# graph means the one thing the caller already has (the .pb path) is enough.
#
# A symlink rather than a copy: tensors.bin is ~37 MB per tag and there is no reason to
# keep two of it.  `ln -f` replaces atomically; if the filesystem refuses symlinks the
# copy fallback keeps the package working, just larger.
LINK="$DPCE_ROOT/models/$(basename "$TAG").plan"
rm -rf "$LINK" 2>/dev/null || true
ln -s "$DPCE_ROOT/results/plan/$(basename "$TAG")" "$LINK" 2>/dev/null \
  || cp -r "$DPCE_ROOT/results/plan/$(basename "$TAG")" "$LINK"
ls -ld "$LINK"

echo
echo "=== done.  Run it with:  bash scripts/run_md.sh $TAG ==="
