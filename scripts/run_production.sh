#!/bin/bash
# A real production MD run on this engine.
#
#   bash scripts/run_production.sh <tag> [ps]
#
# Two arguments, and the third is refused rather than ignored.  Which fitting net runs
# is recorded in the products' runtime.json; naming one on the command line was how a
# run could measure a different engine than the one the export produced.
#
#   tag      a model that has been exported (models/<tag>.pb, products/<tag>/n.../)
#   ps       production length in picoseconds.  Omit it in cooling mode -- the length
#            then follows from the cooling curve in md_config.py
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

TAG=${1:?usage: run_production.sh <tag> [ps]}

# The third argument used to select the fitting-net engine (aoti | torch | chain).  It no
# longer selects anything: the adapter finds the products by scanning the standard-named
# directory, and runtime.json inside records which artifact to load.  Refused rather than
# ignored -- someone passing `chain` meant something by it, and silently running a
# different engine is the failure mode this project keeps having to fix.
if [ -n "${3:-}" ]; then
    echo "run_production.sh: third argument '$3' is no longer used." >&2
    echo "  The fitting net is whatever the plan's runtime.json records, and the plan is" >&2
    echo "  found by scanning products/<model>/n<atoms>_<elements>_<precision>/." >&2
    echo "  Drop the argument, or set DPCE_TORCH explicitly to override the recorded one." >&2
    exit 2
fi

# ps is optional on purpose: in cooling mode the length follows from the cooling curve in
# md_config.py, and production_md.py only reads PS when it is running at constant
# temperature.  Passing it anyway is harmless.
if [ -n "${2:-}" ]; then export PS=$2; fi
export DPCE_TAG=$TAG
export DPCE_GRAPH=$DPCE_ROOT/models/$TAG.pb
[ -f "$DPCE_GRAPH" ] || { echo "no such model: $DPCE_GRAPH" >&2; exit 2; }
export DPCE_PDB=$(dpce_abspath "${DPCE_PDB:-$DPCE_ROOT/input/mix.pdb}")
[ -f "$DPCE_PDB" ] || { echo "no such structure: $DPCE_PDB" >&2; exit 2; }

export DPCE_ADAPTER=$DPCE_ROOT/src/adapters/openmm_ir/libOpenMMDpceIrCUDA.so
[ -f "$DPCE_ADAPTER" ] || { echo "not built: $DPCE_ADAPTER  (run scripts/build_all.sh)" >&2; exit 2; }

# DPCE_PLAN and DPCE_TORCH are deliberately NOT set here.
#
# They used to be, pointing at results/plan/<tag> and results/perf/<artifact> -- the
# layout of the older exporter.  The current one writes
# products/<model>/n<atoms>_<elements>_<precision>/, so those two paths were simply
# wrong, and because this script exported them the caller could not unset them from
# outside: every invocation died at Context creation with "DPCE_PLAN names a directory
# that is not there".
#
# Neither is needed.  The adapter resolves the plan by scanning the standard-named
# directory, and reads the fitting-net artifact out of the runtime.json sitting beside it.
# A caller who wants to point somewhere specific can still export either variable before
# running this script -- they are honoured when present, and only when present.

mkdir -p "$DPCE_ROOT/results/prod"
export OUT=${OUT:-$DPCE_ROOT/results/prod/${TAG}_prod}

cd "$DPCE_ROOT/src"
# MODE=dpce loads the adapter; the same script with MODE=stock runs the untouched plugin
# on the same .pb, which is how a same-run comparison is produced.
MODE=${MODE:-dpce} python tools/production_md.py
