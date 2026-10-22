#!/bin/bash
# A fixed trajectory for the offline comparisons.
#
#   bash scripts/gen_traj.sh <tag> [out.npz]
#
# Produced once, with the STOCK engine, and then reused.  The accuracy comparison needs
# configurations, not a physical result -- every number it reports is a difference
# between two evaluations of the same coordinates -- so the frames are fixed,
# reproducible, and neutral: neither engine gets to influence what it is judged on.
#
# Env: EQ (2000), STEPS (50000), EVERY (100)  -> 500 frames over 50 ps at dt=1 fs.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"

TAG=${1:?usage: gen_traj.sh <tag> [out.npz]}
OUT=${2:-$DPCE_ROOT/results/traj.npz}

export DPCE_GRAPH=$DPCE_ROOT/models/$TAG.pb
[ -f "$DPCE_GRAPH" ] || { echo "no such model: $DPCE_GRAPH" >&2; exit 2; }
# One explicit, overridable, checked default structure -- the same rule as
# run_production.sh, run_md.sh and profile.sh.  `pdb_path()` here meant sort order.
export DPCE_PDB=$(dpce_abspath "${DPCE_PDB:-$DPCE_ROOT/input/mix.pdb}")
[ -f "$DPCE_PDB" ] || { echo "no such structure: $DPCE_PDB" >&2; exit 2; }
export OUT EQ=${EQ:-2000} STEPS=${STEPS:-50000} EVERY=${EVERY:-100}

mkdir -p "$(dirname "$OUT")"
# -u: unbuffered.  A long run prints one line per segment, which never fills the 8 kB
# block buffer, so without this the log stays empty until the process exits.
python -u "$DPCE_ROOT/src/tests/openmm/gen_traj.py"
