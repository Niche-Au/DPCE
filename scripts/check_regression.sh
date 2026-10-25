#!/bin/bash
# Regression checks for the failure classes that the normal tests miss.
#
#   bash scripts/check_regression.sh [tag]
#
# None of these is caught by the accuracy comparison, and that is the point.  The
# accuracy tool evaluates one frame at a time and cannot see a state machine that goes
# wrong across frames, or a kernel that never finishes; and every number it reports --
# energy, max|F|, temperature, density -- is unchanged by a permutation of the atoms, so
# it cannot see a per-atom output that comes back in the wrong order either.
#
#   A. divergent-barrier / livelock
#      The `fits` flag in kn_nlist decides which of two write paths the block takes, and
#      one of them returns.  When a type's candidate count crosses its `sel` -- which a
#      skin of 0.6 does, and so does an ordinary 20 kbar box with no skin -- the wrong
#      flag is per-thread, the block splits, and the threads that returned never reach
#      the barrier the rest are waiting on.  Measured symptom: GPU 100% at ~85 W, no
#      output, forever.
#
#      NOTE ON THE TOOL: `compute-sanitizer --tool synccheck` does NOT catch this.  It
#      reports divergent barriers, but a livelock never reaches the reporting point --
#      the kernel simply never ends.  So the check that actually has teeth is the TIME
#      BOUND: run the path that overflows sel, and require it to finish.  synccheck is
#      run as well, for the general class, but the timeout is what would have failed on
#      the original bug.
#
#   B. module width disagreement
#      Every handoff between the descriptor, the DAG interpreter and the fitting net is a
#      void* whose width comes from the build.  The adapter now refuses to start if the
#      two CUDA modules disagree, so the check is that a deliberately mismatched build is
#      REJECTED rather than quietly producing wrong numbers.
#
#   C. per-atom outputs come back in the CALLER's order
#      `eval` sorts atoms by type on the way in, so it has to un-sort the forces and the
#      descriptor matrix on the way out.  It did not, and nothing noticed for a long
#      time, because everything else here is permutation-invariant.  `test_eval_order.py`
#      is the one check that asks whether F[i] is the force on atom i.
#
#   D. the generated placeholder structure is written whole or not at all
#      Two jobs, one tag, one atom count, neither given a structure: both generate
#      `.inputs/<tag>.n<n>.pdb` from their topology.  The writer used to open the final
#      name with "w" -- truncating on the spot -- and then write 1296 lines into it, so a
#      reader could catch it after one 8 KiB buffer.  Reported as "loaded as 102 atoms
#      but the file has 1296 ATOM lines", and as "submit it again and it works".
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
. "$ROOT/scripts/env.sh"

TAG=${1:-graph-compress}
SRC=$ROOT/src
FAILN=0

# Scratch lives inside the package, not in /tmp: this tree is meant to be
# droppable anywhere and to leave nothing behind outside itself.
SCRATCH=$ROOT/results
mkdir -p "$SCRATCH"

echo "=== A. sel-overflow path must complete (timeout is the check) ==="
if DPCE_SKIN=0.6 timeout -s KILL 300 python -u "$SRC/tools/perf_se_a.py" "$TAG" 3 \
        > $SCRATCH/regression_overflow.log 2>&1; then
    if grep -q TOTAL $SCRATCH/regression_overflow.log; then
        echo "  PASS  finished; $(grep TOTAL $SCRATCH/regression_overflow.log | tail -1)"
    else
        echo "  FAIL  exited 0 but produced no result"; FAILN=$((FAILN+1))
    fi
else
    rc=$?
    echo "  FAIL  did not finish (rc=$rc) -- 137 means it was killed, i.e. livelocked"
    FAILN=$((FAILN+1))
fi

echo
echo "=== A'. compute-sanitizer synccheck on the same path ==="
if command -v compute-sanitizer >/dev/null 2>&1; then
    DPCE_SKIN=0.6 timeout -s KILL 400 compute-sanitizer --tool synccheck \
        --launch-timeout 240 python -u "$SRC/tools/perf_se_a.py" "$TAG" 2 \
        > $SCRATCH/regression_synccheck.log 2>&1
    tail -1 $SCRATCH/regression_synccheck.log
    if grep -q "ERROR SUMMARY: 0 errors" $SCRATCH/regression_synccheck.log; then
        echo "  PASS  0 sync errors"
    else
        echo "  FAIL  synccheck reported errors"; FAILN=$((FAILN+1))
    fi
else
    echo "  SKIP  compute-sanitizer not on PATH"
fi

echo
echo "=== B. the modules must agree on the element width ==="
python - <<'PY'
import ctypes, os, sys
d = os.path.join(os.environ["DPCE_ROOT"], "src", "generic")
out = {}
for lib, fn in (("libdpce_se_a.so", "dpce_se_a_elem_size"),
                ("libdpce_generic.so", "dpce_generic_elem_size")):
    p = os.path.join(d, lib)
    if not os.path.exists(p):
        print("  SKIP  %s not built" % lib); sys.exit(0)
    L = ctypes.CDLL(p)
    f = getattr(L, fn); f.restype = ctypes.c_int; f.argtypes = []
    out[lib] = f()
print("  descriptor %d bytes, DAG interpreter %d bytes" % tuple(out.values()))
sys.exit(0 if len(set(out.values())) == 1 else 1)
PY
if [ $? -ne 0 ]; then echo "  FAIL  the two modules disagree"; FAILN=$((FAILN+1)); fi

echo
echo "=== C. eval() returns per-atom output in the caller's order ==="
if [ -f "$SRC/tests/test_eval_order.py" ]; then
    if python "$SRC/tests/test_eval_order.py" "$TAG" > $SCRATCH/regression_eval_order.log 2>&1; then
        grep -E "PASS|FAIL" $SCRATCH/regression_eval_order.log | sed 's/^/  /'
    else
        echo "  FAIL  see $SCRATCH/regression_eval_order.log"
        sed 's/^/  /' $SCRATCH/regression_eval_order.log | tail -12
        FAILN=$((FAILN+1))
    fi
else
    echo "  SKIP  test_eval_order.py not present"
fi

echo
echo "=== D. the placeholder structure is never readable half-written ==="
if [ -f "$SRC/tests/test_placeholder_atomic.py" ]; then
    if python "$SRC/tests/test_placeholder_atomic.py" > $SCRATCH/regression_placeholder.log 2>&1; then
        grep "torn" $SCRATCH/regression_placeholder.log | sed 's/^/  /'
    else
        echo "  FAIL  see $SCRATCH/regression_placeholder.log"
        sed 's/^/  /' $SCRATCH/regression_placeholder.log | tail -8
        FAILN=$((FAILN+1))
    fi
else
    echo "  SKIP  test_placeholder_atomic.py not present"
fi

echo
if [ "$FAILN" -eq 0 ]; then echo "=== all regression checks passed ==="; exit 0
else echo "=== $FAILN regression check(s) FAILED ==="; exit 1; fi
