#!/bin/bash
# Real OpenMM MD, alternating the stock engine and this one.
#
#   bash scripts/run_md.sh <tag> [engine] [rounds]
#
#   engine   aoti     (default) the fastest: CUDA descriptor + AOTInductor fitting net
#            torch    same chain, TorchScript fitting net
#            chain    same chain, the energy DAG run by the CUDA interpreter
#
# Both arms run the SAME .pb.  Otherwise the ratio compares two potentials rather than
# two engines, and it means nothing.
#
# Env:  EQ (default 500), BLOCK (default 2000)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"

TAG=${1:?usage: run_md.sh <tag> [aoti|torch|chain] [rounds]}
ENGINE=${2:-aoti}
ROUNDS=${3:-2}
export EQ=${EQ:-500}
export BLOCK=${BLOCK:-2000}

export DPCE_GRAPH=$DPCE_ROOT/models/$TAG.pb
[ -f "$DPCE_GRAPH" ] || { echo "no such model: $DPCE_GRAPH" >&2; exit 2; }
export DPCE_PDB=$(python -c "
import sys; sys.path.insert(0, '$DPCE_ROOT/src')
from ir.paths import pdb_path; print(pdb_path())")

export DPCE_ADAPTER=$DPCE_ROOT/src/adapters/openmm_ir/libOpenMMDpceIrCUDA.so
export DPCE_PLAN=$DPCE_ROOT/results/plan/$TAG

# The artifact name carries the dtype, and the dtype is whatever the descriptor module
# was built as -- so it is asked of the library rather than spelled out here.  Naming
# aoti_<tag>.pt2 directly meant an fp32 build silently picked up the fp64 artifact (or
# nothing at all), which shows up as a dtype error deep in the shim rather than here.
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

HARNESS=$DPCE_ROOT/src/tests/openmm/test_md.py
for r in $(seq 1 "$ROUNDS"); do
  for m in stock dpce; do
    echo "##### round $r  mode=$m  engine=$ENGINE  model=$TAG"
    # `dpce-ir` is in the filter on purpose: the adapter prints which path it took on
    # its `path=` line, and a run whose log is missing that line did not load this
    # adapter at all.
    MODE=$m python "$HARNESS" 2>&1 \
      | grep -E "dpce-ir|MODE=|force-only|mean |spread|T =|Exception|Error"
  done
done
echo "##### DONE $ENGINE/$TAG"
