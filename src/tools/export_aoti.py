#!/usr/bin/env python
"""IR package -> an AOTInductor package (.pt2), the Inductor-compiled fitting net.

  python tools/export_aoti.py <tag> [out.pt2]

TorchScript tracing gets the fitting net out of Python but keeps the eager kernel
sequence: one kernel per op, launched through the dispatcher.  Inductor fuses the
elementwise chains into the GEMM epilogues and emits its own kernels, which on this
model measured 1.34 ms against the traced graph's 1.49 -- the difference between
hitting the 24 ns/day target and missing it.

AOTInductor bakes that compiled form into a package loadable from C++ without a Python
interpreter, so it can go behind the same adapter as the TorchScript artifact.  The
trade is a heavier build step (minutes, not seconds) and a much larger artifact, since
the weights end up inside it.

Exits non-zero without writing anything if the compiled form does not reproduce the
eager numbers.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import (atypes_from_names,                   # noqa: E402
                     legacy_aoti_path, package, resolve_structure)
from ir.torch_backend import TorchEnergyDAG, load_ir_package   # noqa: E402
from tools.perf_round import read_pdb, engine_order            # noqa: E402


class ExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, D):
        return self.model.forward_grad(D)


def main():
    # This file can be run on its own (the error messages and docs both say so), and then
    # nothing has pointed Inductor's build directory inside the tree -- it would go to
    # /tmp and stay there if this dies.  See ir.paths.use_local_scratch.
    from ir.paths import use_local_scratch
    use_local_scratch()
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    # DPCE_AOTI_DTYPE=float32 exports the fp32 fitting net under the matching filename.
    # This is a build-time choice and the artifact's name carries it, so the runtime never
    # has to be told: ir/torch_chain.py reads the compute dtype out of libdpce_se_a.so and
    # looks the artifact up by that.  A -D flag here could go stale; a filename cannot.
    dt = torch.float32 if (os.environ.get("DPCE_AOTI_DTYPE") or os.environ.get("DPCE_FP", "double")) in ("float32", "float") \
        else torch.float64
    out = sys.argv[2] if len(sys.argv) > 2 else legacy_aoti_path(tag, dt)

    coords, box3, names = read_pdb(resolve_structure())
    natoms = len(names)
    ir, T = load_ir_package(package(tag))
    atypes = atypes_from_names(names, ir["model"]["type_map"])
    coords, atypes = engine_order(coords, atypes)
    ndesc = int(ir["geometry"]["n_channels"]) * int(ir["geometry"]["axis_neuron"])

    model = TorchEnergyDAG(ir, T, atypes, device="cuda", dtype=dt).to("cuda")
    wrap = ExportWrapper(model).eval()
    D = torch.randn(natoms, ndesc, dtype=dt, device="cuda")

    # DPCE_AOTI_AUTOTUNE=1 turns on Inductor's autotuning: cuBLASLt runs an algorithm
    # search and the Triton kernels are benchmarked per shape, instead of taking the
    # heuristic defaults.  The GEMMs here are 864x1600x240 and 1728x1600x240 -- widths
    # that the heuristic is not necessarily tuned for on Volta -- and the fitting net is
    # 84% GEMM, so a better algorithm is worth real time.  It costs a much longer
    # compile.
    if os.environ.get("DPCE_AOTI_AUTOTUNE") == "1":
        import torch._inductor.config as icfg
        icfg.max_autotune = True
        # ATEN has to be in the list: for these fp64 shapes the CUBLAS and TRITON
        # backends report "no choices exist" and the compile fails outright.
        icfg.max_autotune_gemm_backends = "ATEN,CUBLAS,TRITON"
        print("  (max-autotune ON: cuBLASLt algo search + Triton autotune)")
    # DPCE_AOTI_CUBLASLT=1 routes the GEMMs through cuBLASLt instead of cuBLAS.  A
    # direct benchmark of these four shapes (generic/bench_gemm_algo.cu) puts the
    # best cuBLASLt algorithm 6.1% ahead of cublasDgemm on the largest one and 3.2%
    # ahead summed -- small, but the fitting net is 84% GEMM, so it is worth ~1% of
    # the whole step.
    if os.environ.get("DPCE_AOTI_CUBLASLT") == "1":
        torch.backends.cuda.preferred_blas_library("cublaslt")
        print("  (preferred_blas_library = cublaslt)")
    # DPCE_AOTI_NO_PATTERN_MATCHER=1 skips Inductor's pattern-match+replace passes.
    # On some torch versions those passes die on this graph with
    #     KeyError: 'val'   (pattern_matcher.py, n.meta["val"])
    # because a node in the joint forward+backward graph carries no meta["val"].  It is
    # an optional optimisation -- skipping it costs some fusions, not correctness -- so
    # this switch is the way through when the version in use has the bug.  Opt-in.
    if os.environ.get("DPCE_AOTI_NO_PATTERN_MATCHER") == "1":
        import torch._inductor.config as icfg
        icfg.pattern_matcher = False
        print("  (pattern_matcher OFF: workaround for the meta['val'] KeyError)")
    print("=== exporting %s with AOTInductor, %s (this takes a few minutes) ==="
          % (tag, dt))
    try:
        ep = torch.export.export(wrap, (D,))
    except Exception as e:                       # noqa: BLE001 -- see below
        # Single-element models (one type, e.g. Cu) hit a Dynamo signature-rewrite
        # assertion in strict export ("Unexpectedly found a Tensor in the inputs")
        # even though the module runs eagerly and traces under TorchScript.  The
        # non-strict path skips that rewrite and produces an equivalent program; the
        # eager-vs-artifact check below is what decides whether it is usable, so a
        # bad non-strict export is still rejected rather than shipped.
        print("  strict export failed (%s); retrying non-strict" % type(e).__name__)
        ep = torch.export.export(wrap, (D,), strict=False)
    # A bare relative filename has no directory to make, and os.makedirs('')
    # raises rather than doing nothing.  See ir.paths.write_atomic.
    _d = os.path.dirname(out)
    if _d:
        os.makedirs(_d, exist_ok=True)
    path = torch._inductor.aoti_compile_and_package(ep, package_path=out)

    e_ref, ae_ref, g_ref = model.forward_grad(D)
    mod = torch._inductor.aoti_load_package(path)
    e_t, ae_t, g_t = mod(D)
    torch.cuda.synchronize()
    de = abs(float(e_t) - float(e_ref))
    dg = float((g_t - g_ref).abs().max())
    # Both thresholds are RELATIVE to the quantity they judge.  The energy check was
    # absolute (1e-9 eV), which is not a tolerance on a total energy of order 1e3 eV: an
    # fp32 build diffed 1.2e-4 eV apart, i.e. 1.2e-7 relative -- exactly right for fp32
    # -- and was rejected, and the artifact deleted, for being correct.
    eps = 1e-9 if dt == torch.float64 else 1e-5
    scale_e = max(1.0, abs(float(e_ref)))
    print("  |dE|       %.3e   (%.3e relative, scale %.6g eV)"
          % (de, de / scale_e, scale_e))
    print("  |d(dE/dD)| %.3e   (%.3e relative, scale %.6f)"
          % (dg, dg / float(g_ref.abs().max()), float(g_ref.abs().max())))
    print("  tolerance  %.1e relative  (%s)" % (eps, dt))
    if de > eps * scale_e or dg > eps * float(g_ref.abs().max()):
        print("  VERDICT FAIL -- removing the artifact")
        os.remove(path)
        return 1
    print("  VERDICT PASS   wrote %.1f MB" % (os.path.getsize(path) / 1e6))

    # Record what this artifact was compiled FOR.
    #
    # AOTInductor bakes the tensor shapes in at compile time, so the artifact is tied to
    # the atom count it was traced with.  Feeding it a different one does not raise: the
    # graph runs on whatever it is handed and returns a plausible wrong number.  Measured:
    # a 2592-atom artifact on a 1296-atom system gave PE = +106111 kJ/mol against the
    # stock plugin's -24409, i.e. 184% force error, with no diagnostic anywhere.  The
    # sidecar is what lets the runtime refuse instead.
    import json
    meta = {"natoms": int(natoms), "ndesc": int(ndesc),
            "dtype": "float32" if dt == torch.float32 else "float64", "tag": tag}
    # Atomic, like every other writer here that targets a shared path: this file lands in
    # the products directory, and a second job rebuilding the same model can be writing
    # its own copy at the same time.
    from ir.paths import write_atomic
    write_atomic(path + ".meta.json", json.dumps(meta, indent=1) + "\n")
    print("  meta: %s" % meta)

    # Timing is opt-in.  Compiling is CPU work and can run while the GPU is busy; timing
    # cannot -- a number taken under contention is not a number, and the last one taken
    # that way read 2.97/3.44 ms against an isolated 1.51, i.e. wrong by 2x.
    if os.environ.get("DPCE_AOTI_TIME") != "1":
        print("  (timing skipped -- set DPCE_AOTI_TIME=1 on an idle GPU)")
        return 0

    def timeit(fn, n=200, warm=50):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(n):
            fn()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / n

    print("  eager          %.4f ms" % timeit(lambda: model.forward_grad(D)))
    print("  AOTInductor    %.4f ms" % timeit(lambda: mod(D)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
