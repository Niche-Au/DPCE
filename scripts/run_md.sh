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

# Same rule as run_production.sh, and for the same reason: `pdb_path()`, which used to
# be read here, takes the first .pdb in input/ by sort order -- fine when there is one,
# silently wrong when there are several, and the shipped package holds two.  One
# explicit default, overridable, checked.
export DPCE_PDB=$(dpce_abspath "${DPCE_PDB:-$DPCE_ROOT/input/mix.pdb}")
[ -f "$DPCE_PDB" ] || { echo "no such structure: $DPCE_PDB" >&2; exit 2; }

export DPCE_ADAPTER=$DPCE_ROOT/src/adapters/openmm_ir/libOpenMMDpceIrCUDA.so
# DPCE_PLAN is NOT set here any more.  It used to be pinned to results/plan/<tag>, which
# is the *older* exporter's layout: a tree exported with export_products.py has no such
# directory, so the dpce arm died with `DPCE_PLAN names a directory that is not there`
# -- while the stock arm ran fine, and the loop below reported success.  Left unset, the
# adapter finds the products itself, the same way run_production.sh does.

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
LOGDIR=$DPCE_ROOT/results/prod
mkdir -p "$LOGDIR"

# The arm's own exit status is checked before its output is filtered.  It was not,
# once, and the two things that hid behind that are worth naming: `set -e` does not
# act on a pipeline whose last command succeeds, and the filter *did* succeed --
# `grep -E "...|Exception|Error"` matches the traceback, so a run that died printed a
# failure and returned 0.  Only the stock arm's number survived, which reads as "this
# engine has no data" rather than "this script is broken".
for r in $(seq 1 "$ROUNDS"); do
  for m in stock dpce; do
    echo "##### round $r  mode=$m  engine=$ENGINE  model=$TAG"
    log=$LOGDIR/md_${m}_r${r}_${ENGINE}.log
    if ! MODE=$m python "$HARNESS" >"$log" 2>&1; then
      echo "##### FAILED: mode=$m exited non-zero.  Full output: $log"
      tail -25 "$log"
      exit 1
    fi
    grep -E "dpce-ir|MODE=|force-only|mean |spread|T =|Exception|Error" "$log" || true
    # The engine arm has to prove it loaded this adapter: the adapter prints the path it
    # took, and a log without that line is a measurement of something else -- the stock
    # plugin, most likely, which is exactly the mistake that is invisible in the number.
    if [ "$m" = dpce ] && ! grep -q "dpce-ir. path=" "$log"; then
      echo "##### FAILED: the dpce arm never printed its [dpce-ir] path= line." >&2
      echo "      That line is how this package says it is the one running; without it" >&2
      echo "      the timing above is not of this engine.  Full output: $log" >&2
      exit 1
    fi
  done
done
echo "##### DONE $ENGINE/$TAG"
