#!/usr/bin/env python
"""Is this backend actually general, or does it just happen to fit water?

  python tools/generality_check.py <model.pb> [more.pb ...]

"Nothing is hardcoded" is a claim about source code, and reading the source is not
evidence.  This runs the frontend over whatever `.pb` it is given and reports what it
found: element count, per-type `sel`, descriptor family, fitting-net shape.  A model
that lowers here is one the IR describes; a model that does not is one the frontend
cannot yet express, and either answer is worth having.

The descriptor half is a separate question and is reported separately, because the two
halves have different coverage: the energy DAG is lowered generically for anything the
frontend understands, while the CUDA descriptor module implements exactly one
representation (`se_e2_a`, tabulated, i.e. the `dp compress` output).

Nothing here needs a GPU.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.schema import KNOWN_FEATURES, validate              # noqa: E402


def describe(path):
    print("=== %s" % path)
    from ir.frontend import Frontend
    try:
        ir, store, meta, chain = Frontend(path).build()
    except Exception as ex:                                  # noqa: BLE001
        print("  LOWER FAILED: %s: %s" % (type(ex).__name__, str(ex)[:300]))
        return

    m, g = ir["model"], ir["geometry"]
    print("  family          %s / %s" % (m["family"], m["representation"]))
    print("  type_map        %s  (ntypes=%d)" % (m["type_map"], m["ntypes"]))
    print("  sel             %s   n_slots=%s" % (g["sel"], g.get("n_slots")))
    print("  cutoff          %s (smoothing %s)" % (g["cutoff"], g.get("cutoff_smoothing")))
    print("  axis_neuron     %s   n_channels=%s  descriptor_dim=%s"
          % (g["axis_neuron"], g.get("n_channels"), g.get("descriptor_dim")))
    print("  embedding       %s" % ir["embedding"]["kind"])
    print("  fitting         %s" % ir["fitting"])
    print("  features        %s" % ir["required_features"])
    unknown = set(ir["required_features"]) - KNOWN_FEATURES
    if unknown:
        print("  UNKNOWN FEATURES %s -- this runtime would reject it" % sorted(unknown))
    try:
        proofs = validate(ir)
        print("  validate        OK (%d proofs)" % len(proofs))
    except Exception as ex:                                  # noqa: BLE001
        print("  validate        FAILED: %s" % str(ex)[:200])
    print("  --- descriptor support (separate question) ---")
    tab = ir["embedding"]["kind"] == "tabulated"
    se_a = m["family"] == "se_e2_a"
    if tab and se_a:
        print("  CUDA descriptor module: SUPPORTED (tabulated se_e2_a, the dp compress form)")
    else:
        print("  CUDA descriptor module: NOT SUPPORTED (it implements tabulated se_e2_a "
              "only); the energy DAG above is still lowered and runnable in torch")


def main():
    paths = sys.argv[1:]
    if not paths:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        paths = [os.path.join(here, "input", "model_with_residual.pb")]
    for p in paths:
        describe(p)
        print()


if __name__ == "__main__":
    main()
