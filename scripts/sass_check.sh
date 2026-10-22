#!/bin/bash
# Does the fp32 build contain fp64 instructions?
#
# This is the layer the source cannot give you.  A bare `2.0` in a Horner derivative
# promotes the whole expression to double -- invisible in the source (every variable says
# float), legal to the compiler, and invisible to the accuracy comparison (the answer is
# still right, just very slow).  It is only visible in the machine code, and it cost 42%
# of the step before it was found.
#
# A hard fail, not a warning: an fp32 engine that emits DFMA is not a fast fp32 engine,
# it is an fp64 engine wearing a costume.
#
#   DPCE_ENV=... bash scripts/sass_check.sh [path/to/libdpce_se_a.so]
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/scripts/env.sh"
SO=${1:-$ROOT/src/generic/libdpce_se_a.so}
[ -f "$SO" ] || { echo "no such library: $SO"; exit 2; }

CUOBJ=$(dirname "$DPCE_NVCC")/cuobjdump
[ -x "$CUOBJ" ] || { echo "cuobjdump not next to $DPCE_NVCC"; exit 2; }
echo "lib:  $SO"

"$CUOBJ" -sass "$SO" 2>/dev/null | python3 "$ROOT/src/tools/sass_check.py"
