#!/usr/bin/env python
"""Does the chain reproduce the frozen graph for *this* model, whatever it is?

  python tools/verify_any_model.py <model.pb> <coords.npy> <box.npy> <atypes.npy> [workdir]

`g4_verify.py` answers this for the three water models by tag.  This answers it for any
`.pb`, which is what "is it only water?" actually requires: a model with a different
element count, a different `sel`, a different cutoff and a different fitting width has
to go through the same frontend, the same planner and the same kernels and come out
agreeing with its own frozen graph.

Reference values come from `DeepPot`, i.e. DeePMD's own evaluator on the same file, so
the comparison is chain-versus-deePMD and not chain-versus-itself.
"""
import ctypes
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.frontend import Frontend                          # noqa: E402
from ir.planner import Planner                            # noqa: E402
from ir.planbin import PlanWriter                         # noqa: E402
from ir.schema import save_package, load_package          # noqa: E402
from ir import seabin                                     # noqa: E402
from ir.chain import DeviceChain                          # noqa: E402
from ir.paths import ROOT                                 # noqa: E402


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        return 2
    pb, cpath, bpath, apath = sys.argv[1:5]
    wd = sys.argv[5] if len(sys.argv) > 5 else os.path.join(ROOT, "results", "any")
    os.makedirs(wd, exist_ok=True)

    coord = np.load(cpath).reshape(1, -1)
    box = np.load(bpath).reshape(1, 9)
    atypes = np.load(apath).reshape(-1).astype(np.int64)
    natoms = atypes.size

    # --- the frozen graph's own answer -------------------------------------------
    from deepmd.infer import DeepPot
    dp = DeepPot(pb)
    e_ref, f_ref, v_ref = dp.eval(coord, box, atypes.astype(np.int32))
    e_ref = float(np.asarray(e_ref).reshape(-1)[0])
    f_ref = np.asarray(f_ref).reshape(natoms, 3)

    # --- the chain ----------------------------------------------------------------
    ir, store, meta, _ = Frontend(pb).build()
    pkg = os.path.join(wd, "model.dpce")
    save_package(ir, store, meta, {"proofs": meta["proofs"]}, pkg)
    # Reload from disk before planning.  The in-memory IR still carries `Sym` objects
    # for its symbolic shapes; the planner's shape algebra is written against the
    # serialised {"$sym": expr} form, which is what every other caller hands it.
    ir, T, _ = load_package(pkg)

    g = ir["geometry"]
    pl = Planner(ir, atypes, fuse=True)
    pl.ir = ir
    pl.build()
    plan = os.path.join(wd, "plan.bin")
    sea = os.path.join(wd, "se_a.bin")
    PlanWriter(pl, T, ir["tensors"]).write(plan)
    counts = [int((atypes == t).sum()) for t in range(int(g["type_count"]))]
    seabin.write(ir, sea, counts, natoms)

    chain = DeviceChain(sea, plan, os.path.join(pkg, "tensors.bin"), natoms,
                        int(g["n_slots"]), int(g["n_channels"]), int(g["axis_neuron"]),
                        os.path.join(ROOT, "src", "generic"), atypes.astype(np.int32))
    chain.run(coord.reshape(natoms, 3), box.reshape(9), atypes.astype(np.int32))
    e, _, F, V = chain.run(coord.reshape(natoms, 3), box.reshape(9),
                           atypes.astype(np.int32))
    ovf = chain.nlist_overflow()

    print("=== %s" % pb)
    print("  type_map %s  ntypes %d  natoms %d  sel %s  rcut %s"
          % (ir["model"]["type_map"], ir["model"]["ntypes"], natoms, g["sel"],
             g["cutoff"]))
    print("  fitting widths %s  layers %d  embedding %s"
          % (ir["fitting"]["hidden_widths"], ir["fitting"]["linear_layers"],
             ir["embedding"]["kind"]))
    print("  E   deepmd %.12f   chain %.12f   |dE| %.3e"
          % (e_ref, e, abs(e_ref - e)))
    fmax = max(np.abs(f_ref).max(), 1e-30)
    print("  |F| max deepmd %.9f  chain %.9f   max|dF| %.3e   (rel %.3e)"
          % (np.abs(f_ref).max(), np.abs(F).max(), np.abs(f_ref - F).max(),
             np.abs(f_ref - F).max() / fmax))
    print("  neighbour-list overflow: %d" % ovf)
    ok = (abs(e_ref - e) < 1e-8 * max(1.0, abs(e_ref))
          and np.abs(f_ref - F).max() < 1e-8 * fmax and ovf == 0)

    # Hand the descriptor and its cotangent to a separate process rather than running
    # torch here.  `dp`/`deepmd` needs the pip nvidia wheels on the loader path (see
    # toy_build.sh) and torch does not survive that path -- libc10_cuda.so then resolves
    # libcudart to a build without cudaGetDriverEntryPointByVersion.  Two processes, two
    # environments, one comparison; tools/verify_any_torch.py is the other half.
    n_desc = int(chain._n_desc)
    D = np.zeros(n_desc, np.float64)
    chain.from_device(chain._p_desc, D)
    dd = np.zeros(n_desc, np.float64)
    chain.from_device(chain._p_dd, dd)
    np.save(os.path.join(wd, "desc.npy"), D)
    np.save(os.path.join(wd, "dE_dD.npy"), dd)
    np.save(os.path.join(wd, "atypes.npy"), atypes)
    print("  wrote desc.npy / dE_dD.npy for the torch half (E=%.12f)" % e)

    print("  VERDICT %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
