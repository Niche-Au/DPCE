#!/bin/bash
# A real production MD run on this engine.
#
#   bash scripts/run_production.sh <tag> [ps] [engine]
#
#   tag      a model that has been exported (models/<tag>.pb + results/plan/<tag>/)
#   ps       production length in picoseconds.  Omit it in cooling mode -- the length
#            then follows from the cooling curve in md_config.py
#   engine   aoti (default) | torch | chain   -- which fitting-net engine to use
#
# **Every physical parameter lives in <package>/md_config.py.**  Edit that file; there is
# nothing to pass on the command line and nothing hidden in the code.  The run prints
# the values it actually used before it starts.
#
# Environment variables still override the config file, which is what makes batch scans
# scriptable -- e.g. TEMP=300 bash scripts/run_production.sh graph-compress 100.
# The full table is in docs/02_命令速查.md.
#
# Examples:
#
#   bash scripts/run_production.sh graph-compress 200      # 200 ps at constant T
#   bash scripts/run_production.sh graph-compress          # cooling (set COOL_FROM)
#
# It prints the summary and writes <OUT>.json next to the log.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"

TAG=${1:?usage: run_production.sh <tag> [ps] [aoti|torch|chain]}
ENGINE=${3:-aoti}

# ps is optional on purpose: in cooling mode the length follows from the cooling curve in
# md_config.py, and production_md.py only reads PS when it is running at constant
# temperature.  Passing it anyway is harmless.
if [ -n "${2:-}" ]; then export PS=$2; fi
export DPCE_TAG=$TAG
export DPCE_GRAPH=$DPCE_ROOT/models/$TAG.pb
[ -f "$DPCE_GRAPH" ] || { echo "no such model: $DPCE_GRAPH" >&2; exit 2; }
export DPCE_PDB=${DPCE_PDB:-$DPCE_ROOT/input/mix.pdb}
[ -f "$DPCE_PDB" ] || { echo "no such structure: $DPCE_PDB" >&2; exit 2; }

export DPCE_ADAPTER=$DPCE_ROOT/src/adapters/openmm_ir/libOpenMMDpceIrCUDA.so
[ -f "$DPCE_ADAPTER" ] || { echo "not built: $DPCE_ADAPTER  (run scripts/build_all.sh)" >&2; exit 2; }
export DPCE_PLAN=$DPCE_ROOT/results/plan/$TAG

# The artifact name carries the dtype, and the dtype is whatever the descriptor module
# was built as -- so it is asked of the library rather than spelled out here.  Naming
# aoti_<tag>.pt2 directly meant an fp32 build silently picked up the fp64 artifact.
_dt_path() {   # $1 = aoti | torchscript
  python -c "
import sys; sys.path.insert(0, '$DPCE_ROOT/src')
from ir.paths import aoti_path, torchscript_path
from ir.torch_chain import engine_dtype
d = engine_dtype()
print(aoti_path('$TAG', d) if '$1' == 'aoti' else torchscript_path('$TAG', d))"
}
case "$ENGINE" in
  aoti)  export DPCE_TORCH=$(_dt_path aoti) ;;
  torch) export DPCE_TORCH=$(_dt_path torchscript) ;;
  chain) : ;;
  *) echo "unknown engine: $ENGINE" >&2; exit 2 ;;
esac

mkdir -p "$DPCE_ROOT/results/prod"
export OUT=${OUT:-$DPCE_ROOT/results/prod/${TAG}_prod}

cd "$DPCE_ROOT/src"
# MODE=dpce loads the adapter; the same script with MODE=stock runs the untouched plugin
# on the same .pb, which is how a same-run comparison is produced.
MODE=${MODE:-dpce} python tools/production_md.py
