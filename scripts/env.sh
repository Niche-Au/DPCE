#!/bin/bash
# Common environment for every script in this package.
#
#   . scripts/env.sh
#
# Nothing here is an absolute path into this package: the root is found from this
# file's own location, so the tree can be dropped anywhere.  The two things that must
# come from outside -- a Python environment and a CUDA toolkit -- have defaults and can
# be overridden:
#
#   DPCE_ENV    conda env with openmm + the OpenMMDeepmdPlugin + deepmd-kit + torch
#   DPCE_CUDA   CUDA toolkit root (needs bin/nvcc, include/, lib64/stubs)
#   DPCE_ARCH   compute capability for the CUDA modules (default sm_70, i.e. V100)
#   DPCE_GPU    which GPU to use (default 0)

DPCE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export DPCE_ROOT

# Machine-specific paths, if this tree carries them -- see the file's own header.
# Sourced FIRST, and it never overwrites anything already set, so a site that configures
# its own environment (or a caller who exports a variable by hand) keeps control.
# A tree without this file behaves exactly as before.
if [ -f "$DPCE_ROOT/env.sh" ]; then
    . "$DPCE_ROOT/env.sh"
fi

# Which architecture to compile for.  Asked of the card rather than written down, because
# a wrong value costs a rebuild and the card is the authority: `compute_cap` reads 8.0 /
# 8.6 / 8.9 / 7.0 on the cards this runs on.  First GPU wins when there are several, and
# an explicit DPCE_ARCH still wins over this.
if [ -z "${DPCE_ARCH:-}" ]; then
    _cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null           | head -1 | tr -d '. ')
    [ -n "$_cc" ] && export DPCE_ARCH=sm_$_cc
    unset _cc
fi
export DPCE_ARCH=${DPCE_ARCH:-sm_70}

# The Python environment with openmm + the OpenMMDeepmdPlugin + deepmd-kit + torch.
# Overridden by DPCE_ENV; otherwise the conda environment that is active, otherwise a
# sibling env/ inside this package.  No absolute path into any particular machine.
export DPCE_ENV=${DPCE_ENV:-${CONDA_PREFIX:-$DPCE_ROOT/env/py3ai}}

# --- the CUDA toolkit ---------------------------------------------------------------
# Three layouts occur and all three are in use somewhere:
#
#   /usr/local/cuda             system install      bin/nvcc, include/, lib64/
#   <env>/targets/<arch>        conda cuda-toolkit  bin/nvcc, include/, lib/
#   <env>                       conda env root      bin/nvcc, include/, lib/
#
# The test is `bin/nvcc`, not the path name, so a machine with no /usr/local/cuda --
# every machine this is deployed to -- needs nothing set: the environment that supplies
# the toolkit is the one DPCE_ENV already names.  One variable to configure, not four.
#
# The subdirectory is then chosen by existence for the same reason: the system layout
# has lib64/ and the conda one has lib/, and defaulting to either name breaks the other.
dpce_cuda_root() {
    local c
    for c in "${DPCE_CUDA:-}" "${CUDA_HOME:-}" /usr/local/cuda \
             "$DPCE_ENV/targets/x86_64-linux" "$DPCE_ENV/targets/aarch64-linux" \
             "$DPCE_ENV"; do
        if [ -n "$c" ] && [ -x "$c/bin/nvcc" ]; then echo "$c"; return 0; fi
    done
    echo "${DPCE_CUDA:-/usr/local/cuda}"      # nothing found: keep the old default so the
}                                             # error names a path, not an empty string

dpce_cuda_sub() {   # first candidate that exists, else the first candidate
    local d
    for d in "$@"; do [ -d "$DPCE_CUDA/$d" ] && { echo "$DPCE_CUDA/$d"; return 0; }; done
    echo "$DPCE_CUDA/$1"
}

export DPCE_CUDA=$(dpce_cuda_root)
export DPCE_ARCH=${DPCE_ARCH:-sm_70}
# Which card to use.  DPCE_GPU wins when the caller sets it.  Otherwise an existing
# CUDA_VISIBLE_DEVICES is left alone: under a scheduler that variable already names the
# devices this job owns, and overwriting it with 0 would hand the process a GPU the job
# was not given.  Only when neither is set do we pick 0.
if [ -n "${DPCE_GPU:-}" ]; then
    export CUDA_VISIBLE_DEVICES=$DPCE_GPU
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export DPCE_GPU=0
    export CUDA_VISIBLE_DEVICES=0
fi

export DPCE_NVCC=${DPCE_NVCC:-$DPCE_CUDA/bin/nvcc}
export DPCE_CUDA_INC=${DPCE_CUDA_INC:-$(dpce_cuda_sub include)}
export DPCE_CUDA_LIB=${DPCE_CUDA_LIB:-$(dpce_cuda_sub lib64 lib)}

# --- DeePMD's own C++ headers, for the OpenMM adapter -------------------------------
#
# The adapter is compiled against the stock plugin's interface, which means it includes
# `deepmd/deepmd.hpp`.  That header is not part of the Python package and not part of the
# toolkit; it comes with a deepmd-kit install, in its own include/ directory -- which is
# frequently a different directory from the environment DPCE_ENV names.  On one machine
# it was only in the conda root that also carried torch, so it is looked for there too.
#
# Found rather than configured, and only when it is actually there: a machine without
# deepmd-kit headers is a machine that cannot build the override adapter, and that is a
# real limitation rather than something to paper over.  The standalone adapter, which is
# what the Python entry point uses, does not need these.
dpce_deepmd_inc() {
    local c
    for c in "${DPCE_DEEPMD_INC:-}" "$DPCE_ENV/include"              "${DPCE_TORCH_ROOT:+$DPCE_TORCH_ROOT/include}"              "$DPCE_ENV"/lib/python*/site-packages/deepmd/include; do
        if [ -n "$c" ] && [ -f "$c/deepmd/deepmd.hpp" ]; then
            printf '%s' "$c"; return
        fi
    done
}
DPCE_DEEPMD_INC=$(dpce_deepmd_inc)
if [ -n "$DPCE_DEEPMD_INC" ]; then
    export DPCE_DEEPMD_INC
    export CPLUS_INCLUDE_PATH=$DPCE_DEEPMD_INC${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}
fi

# The linker needs the same two directories: the environment's lib/ and its plugins/
# (where libdeepmd.so and the stock plugin's own libraries sit).
for _d in "$DPCE_ENV/lib" "$DPCE_ENV/lib/plugins"; do
    [ -d "$_d" ] && export LIBRARY_PATH=$_d${LIBRARY_PATH:+:$LIBRARY_PATH}
done
unset _d

# libcuda.so only exists as a stub in the toolkit, and the conda env ships
# libcudart.so.12 with no bare .so symlink, so these two directories are both needed
# and are not interchangeable.
export DPCE_CUDA_STUBS=${DPCE_CUDA_STUBS:-$(dpce_cuda_sub lib64/stubs lib/stubs)}

# torch's C++ libraries, when they live outside the Python environment (they often do --
# DPCE_TORCH_ROOT is already what the build uses to find torch's headers, and the runtime
# needs the matching .so for the same reason).  Added only when it is not what DPCE_ENV
# already provides, so the common layout is untouched.
dpce_torch_lib() {
    local d
    for d in "${DPCE_TORCH_ROOT:+$DPCE_TORCH_ROOT/lib}" "$DPCE_ENV/lib"; do
        [ -n "$d" ] && [ -d "$d" ] && { printf '%s' "$d"; return; }
    done
}

export LD_LIBRARY_PATH=$DPCE_ENV/lib:$DPCE_CUDA_LIB:$DPCE_ROOT/src/generic:$DPCE_ROOT/src/torch_shim${DPCE_TORCH_ROOT:+:$DPCE_TORCH_ROOT/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# --- deepmd's own dependency, and the reason this is a separate function ------------
#
# `import deepmd` dlopen()s libcusparse/libcusolver/libcurand/libnvToolsExt out of the
# pip `nvidia-*` wheels.  They are not on the default loader path, and without them
# deepmd fails at import (or, worse, TensorFlow registers no GPU device and everything
# silently runs on the CPU -- 45x slower, exit code still 0).
#
# They cannot simply be added to LD_LIBRARY_PATH above: torch breaks under that path
# (`libc10_cuda.so: undefined symbol: cudaGetDriverEntryPointByVersion`).  So the two
# interpreters cannot share one environment, and anything that imports `deepmd` in
# Python calls this first.
dpce_add_nvidia_libs() {
    local dirs
    dirs=$(ls -d "$DPCE_ENV"/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
    if [ -n "$dirs" ]; then
        export LD_LIBRARY_PATH="$dirs$LD_LIBRARY_PATH"
    fi
}

# `dp` (the DeePMD command line) and `python` out of the chosen environment.
export PATH=$DPCE_ENV/bin:$PATH

# `dp` is needed for exactly one thing: compressing a model that arrives uncompressed.
# It lives in whichever environment carries deepmd-kit -- which is often NOT this one.
# (On the A100 the engine's environment has the OpenMM plugin and no deepmd at all, so
# auto-compression refused until the user found `dp` themselves and put it on PATH.)
#
# Nothing here is a machine-specific path; the candidates are the layouts these tools
# actually use, checked in order, and DPCE_DP overrides all of it.  Finding nothing is
# fine -- everything except compressing an uncompressed model works without `dp`, and
# the export says so plainly when it needs one.
#
# ★ IT RECORDS THE PATH AND LEAVES PATH ALONE.
#
# An earlier version prepended the directory `dp` was found in, so that the tools that
# look `dp` up by name would find it.  That is wrong, and wrong in the worst way: `dp`
# normally lives in a *different* conda environment from this one, so prepending
# `<deepmd env>/bin` puts that environment's `python` ahead of this environment's --
# and every subsequent `import openmm` fails, in a shell where the engine is otherwise
# set up correctly.  Nothing about the failure points at env.sh.
#
# `dp` is needed for exactly one thing, the compression step, and that step is Python:
# export_products.py reads DPCE_DP first and only falls back to `which dp`.  So the
# absolute path is the whole interface and PATH never has to be touched.
#
# Bare globs, not `ls -d ...` inside a command substitution: an unmatched glob passed
# through `ls` yields an empty word, which the loop then has to defend against, whereas an
# unmatched glob used directly stays literal and simply fails the -x test.  HOME is
# defaulted because a non-interactive shell does not always have it.
dpce_find_dp() {
    local home=${HOME:-/root}
    local c
    # ${DPCE_DP:-} rather than $DPCE_DP: this file runs under `set -u` and the whole
    # point of the loop is that the variable may not be set yet.
    for c in "${DPCE_DP:-}" \
             "$(command -v dp 2>/dev/null)" \
             "$DPCE_ENV/bin/dp" \
             "$home"/deepmd*/bin/dp \
             "$home"/miniforge3/envs/*/bin/dp \
             "$home"/*/envs/*/bin/dp \
             "$home"/*/bin/dp \
             /opt/deepmd*/bin/dp ; do
        if [ -n "$c" ] && [ -x "$c" ]; then
            export DPCE_DP=$c
            return 0
        fi
    done
    return 1
}
# Silent either way: it is a convenience, and the one step that needs `dp` says so
# plainly when it is missing.
dpce_find_dp || true


# Make a user-supplied path absolute, against the directory they typed it in.
#
# The runner scripts `cd "$DPCE_ROOT/src"` before starting python, so a relative
# DPCE_PDB stops meaning what the caller wrote the moment that happens -- and because
# the built-in default is already absolute, the mistake only ever shows up on the one
# input that came from outside.  Observed as `FileNotFoundError: 'input/ice_II.pdb'`
# from a command that had just been told, correctly, to use that file.
dpce_abspath() {
    case "$1" in
        /*) printf '%s' "$1" ;;
        *)  printf '%s/%s' "$PWD" "$1" ;;
    esac
}

# `import dpce` should work in any script without the caller writing sys.path, which is
# one less line for them to carry and one less thing to get wrong.
#
# DPCE_PYLIBS is the same service for torch and tensorflow when they were installed
# somewhere other than the environment DPCE_ENV names -- a `pip install --target`
# directory, a shared read-only pile, whatever the site did.  Exported rather than
# prepended in place: putting it first would shadow the environment's own packages.
export PYTHONPATH=$DPCE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}${DPCE_PYLIBS:+:$DPCE_PYLIBS}

# Fail here rather than three steps later with `python: command not found`.
if [ ! -x "$DPCE_ENV/bin/python" ]; then
    echo "DPCE_ENV does not look like a Python environment: $DPCE_ENV" >&2
    echo "  (no $DPCE_ENV/bin/python)" >&2
    echo "  set it, e.g.  export DPCE_ENV=/path/to/conda/env" >&2
    return 1 2>/dev/null || exit 1
fi

# Which engine a run used is printed at startup by the adapter, on the `[dpce-ir] path=`
# line.  `path=v1.4` and `path=torch` are different engines and their numbers are not
# interchangeable; a run whose log has no such line did not load this adapter at all.
dpce_check_gpu() {
    python - <<'PY'
import sys
try:
    import tensorflow as tf
except Exception as ex:
    print("tensorflow import failed: %s" % ex)
    sys.exit(0)
devs = [d.name for d in tf.config.list_physical_devices("GPU")]
print("TF GPU devices:", devs if devs else "NONE -- this run would be on the CPU")
PY
}
