#!/usr/bin/env python
"""Produce everything one model needs, into a standard-named directory.

    python tools/export_products.py <tag> [--force] [--no-aoti] [--root DIR]

This is the step that used to be `scripts/export_model.sh`.  It does the same six
things, in the same order, with three differences that matter:

  * the result lands in `<root>/<stem>/n<natoms>_<types>_<prec>/` instead of
    `results/plan/<tag>/`, so a directory listing says which model, which system size
    and which precision a set of products belongs to;
  * it is built in `.tmp/` and renamed into place, so a directory that exists is a
    directory that finished -- the failure this prevents is real and was hit in
    practice, a `runtime.json` with no `backend.json` beside it;
  * it decides whether to run at all.  Products are reused when a fingerprint of the
    model, the geometry, the precision and the engine build matches, and rebuilt when
    any of it differs, naming the field that changed.

Every step is a separate process.  That is not incidental: the IR step needs neither
torch nor deepmd, the two tracing steps need torch, and `dp compress` needs deepmd, and
deepmd and torch cannot share an interpreter in this environment (docs/01 section 0.2).

Nothing is written outside the products root and `results/ir/`.
"""
import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ir import products as P                                        # noqa: E402
from ir.paths import GRAPHS, ROOT, resolve_structure              # noqa: E402

LOG = logging.getLogger("dpce.export")


# The op names `dp compress` introduces.  Scanning for them is how a compressed model is
# told from an uncompressed one without importing anything.
_TABULATE = (b"TabulateFusion", b"TabulateFusionSeA")


def looks_compressed(path, chunk=1 << 22):
    """Is this a `dp compress` product?

    A byte scan, deliberately.  The alternative -- reading the GraphDef properly -- means
    importing `ir.graphdef`, which imports TensorFlow, and this runs in the same
    interpreter as the torch steps on some machines, where the two cannot coexist
    (docs/01 section 0.2).  The op type is stored verbatim in the protobuf, so the
    question is answerable from the bytes alone.

    A false negative costs one unnecessary `dp compress`; a false positive costs a clear
    failure in the IR step, which names the op it could not lower.  Neither is silent,
    which is why a heuristic is acceptable here.
    """
    seen = 0
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                return False
            if any(t in block for t in _TABULATE):
                return True
            seen += len(block)
            if seen > (1 << 31):
                return False


def ensure_compressed(tag, model_path, log=LOG):
    """-> path to a compressed model, running `dp compress` if the given one is not.

    The compressed model is written to `models/.compressed/<tag>.pb`, not beside the
    original: it is derived, it can be regenerated, and leaving it in `models/` would
    make it show up as another model to export.  Keeping the *tag* means the products
    directory is named after the model the user asked for, not after our intermediate.

    `dp compress` needs deepmd-kit, so this is the one step that requires the machine
    doing the preprocessing to have TensorFlow.  What it produces does not: the products
    it leads to are read back without it.
    """
    if looks_compressed(model_path):
        return model_path
    out_dir = os.path.join(os.path.dirname(model_path), ".compressed")
    out = os.path.join(out_dir, tag + ".pb")
    log.info("model is not compressed; dp compress will be run")
    if os.path.isfile(out) and os.path.getmtime(out) >= os.path.getmtime(model_path):
        log.info("  reusing %s", out)
        return out
    os.makedirs(out_dir, exist_ok=True)
    # DPCE_DP first, `which` second.
    #
    # env.sh records where `dp` was found and deliberately does NOT put its directory on
    # PATH -- `dp` usually lives in a different conda environment, and adding that
    # environment's bin/ ahead of this one shadows this one's `python`.  So the recorded
    # absolute path is the interface, and a caller who never sourced env.sh still works
    # through the fallback.
    dp = os.environ.get("DPCE_DP")
    if not (dp and os.path.isfile(dp)):
        dp = shutil.which("dp")
    if not dp:
        raise RuntimeError(
            "this model is not `dp compress`ed and no `dp` could be found.  "
            "Compression is a DeePMD-kit tool; either install deepmd-kit on this "
            "machine, or compress elsewhere:\n"
            "    dp compress -i %s -o %s\n"
            "  (sourcing scripts/env.sh records one under DPCE_DP when it can find it)"
            % (model_path, out))
    _run([dp, "compress", "-i", model_path, "-o", out], dict(os.environ),
         os.path.dirname(model_path), "compress")
    if not os.path.isfile(out):
        raise RuntimeError("dp compress reported success but wrote no %s" % out)
    log.info("  compressed -> %s", out)
    return out


def _run(argv, env, cwd, label):
    """Run one step, streaming its output through the logger.

    The child's output is echoed line by line rather than captured and dumped on
    failure: these steps take minutes, and a user watching a terminal should be able to
    see which one is running.  A non-zero exit is turned into a RuntimeError naming the
    step, so the log says what failed rather than only that something did.
    """
    LOG.info("  $ %s", " ".join(argv))
    t0 = time.time()
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, universal_newlines=True,
                            bufsize=1)
    tail = []
    for line in proc.stdout:
        line = line.rstrip("\n")
        tail.append(line)
        del tail[:-40]
        LOG.debug("    %s", line)
    rc = proc.wait()
    dt = time.time() - t0
    if rc != 0:
        for line in tail:
            LOG.error("    %s", line)
        raise RuntimeError("step '%s' failed (rc=%d): %s" % (label, rc, " ".join(argv)))
    LOG.info("    ok (%.1fs)", dt)
    return dt


def _step_env(plan_dir, perf_dir, ir_dir, pdb, extra=None):
    env = dict(os.environ)
    env["DPCE_PLAN_DIR"] = plan_dir
    env["DPCE_PERF_DIR"] = perf_dir
    env["DPCE_IR_DIR"] = ir_dir
    env["DPCE_PDB"] = pdb
    # Torch's Inductor writes an AOTI build directory to $TMPDIR, which is /tmp by
    # default.  A step that succeeds removes it; one that dies leaves it, and a directory
    # in /tmp is nobody's -- a shared node had accumulated 450 of them, 2.6 GB, over a
    # week of repeated test runs.  Inside the tree they are visible and go away with
    # results/, which is also what lets this package claim it leaves nothing behind
    # outside itself.
    scratch = os.path.join(ROOT, "results", ".tmp")
    os.makedirs(scratch, exist_ok=True)
    env.setdefault("TMPDIR", scratch)
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(scratch, "inductor"))
    # Inductor links its generated C++ against -lcuda, and the toolkit ships libcuda.so
    # only as a stub.  Without this the AOTI step dies in collect2 several minutes in.
    stubs = os.environ.get("DPCE_CUDA_STUBS")
    if stubs:
        env["LIBRARY_PATH"] = stubs + (":" + env["LIBRARY_PATH"]
                                       if env.get("LIBRARY_PATH") else "")

    # Inductor also asks torch where the CUDA toolkit is, by name: it calls
    # `_join_cuda_home('include')`, which requires CUDA_HOME and does not look at
    # DPCE_CUDA or at nvcc on PATH.  The package's own env.sh records the toolkit as
    # DPCE_CUDA and never sets CUDA_HOME, so the AOTI step fails with "CUDA_HOME
    # environment variable is not set" on any machine that does not happen to have it
    # exported already -- which is every machine this package is deployed to.
    if not env.get("CUDA_HOME") and env.get("DPCE_CUDA"):
        env["CUDA_HOME"] = env["DPCE_CUDA"]

    # The tracing steps name their output after `DPCE_FP` and default it to fp64, while
    # the engine's width is a property of the .so.  Left unset, an fp32 engine gets an
    # fp64 fitting net: the artifact is silently twice the size, the runtime cannot use
    # it, and the failure is the exact mismatch the package's own documentation warns
    # about.  So the environment is told what the library already knows, rather than
    # being left to assume.
    env["DPCE_FP"] = "float" if P.engine_elem_size() == 4 else "double"
    if extra:
        env.update(extra)
    return env


def _python():
    return sys.executable


def export(tag, root=None, force=False, no_aoti=False, pdb=None):
    """-> (final_dir, manifest, reused: bool)"""
    root = root or P.products_root()
    model = GRAPHS.get(tag)
    if model is None:
        raise KeyError("no model '%s' in models/ (found: %s)"
                       % (tag, ", ".join(sorted(GRAPHS)) or "nothing"))
    # Strict: an input/ with more than one structure is refused rather than resolved
    # by sort order.  Picking one is how a product set for the wrong atom count gets
    # built silently.
    pdb = resolve_structure(pdb)

    prec = P.engine_precision()
    LOG.info("model      : %s", model)
    LOG.info("structure  : %s", pdb)
    LOG.info("engine     : %d bytes per element -> %s", P.BYTES_OF_PRECISION[prec], prec)

    # The engine runs compressed models and only compressed ones, so a model that
    # arrived uncompressed is compressed first, into a derived file.  Everything
    # downstream reads that; the *fingerprint* still hashes the original, because that
    # is the file the user names and the one whose change must invalidate the products.
    source = ensure_compressed(tag, model)

    ir_dir = os.path.join(ROOT, "results", "ir")
    ir_pkg = os.path.join(ir_dir, tag + ".dpce")

    # --- IR.  Model-level: it does not depend on the atom count, so it is built once
    # and reused by every variant of the same model.
    #
    # "The file exists" is not enough.  The IR package carries the model's *weights*
    # (tensors.bin), and a model that is overwritten in place keeps its tag, so a stale
    # package would build products out of the OLD weights -- while the manifest, which
    # hashes the file on disk, records the NEW one.  The fingerprint would look right and
    # the run would silently be the previous model.  That is not hypothetical: a
    # collaborator made a second version of a model, overwrote the first, and spent a
    # morning on results that were the discarded one.
    #
    # The IR records its source's sha256, so the check is a comparison, not new
    # bookkeeping.  An IR from before that field existed has no recorded hash, and
    # "unknown" is treated as stale -- the same rule the artifact sidecar follows.
    ir_json = os.path.join(ir_pkg, "model.ir.json")
    rebuild_ir = not os.path.isfile(ir_json)
    if not rebuild_ir:
        want = P.sha256_file(source)
        try:
            with open(ir_json) as _f:
                rec = (json.load(_f).get("source") or {}).get("sha256")
        except (ValueError, OSError):
            rec = None
        if rec != want:
            LOG.warning("[1/5] IR package is stale -- the model has changed "
                        "(%s -> %s); rebuilding rather than reusing it",
                        (rec or "<no recorded hash>")[:16], want[:16])
            rebuild_ir = True
    if rebuild_ir:
        LOG.info("[1/5] IR package")
        os.makedirs(ir_dir, exist_ok=True)
        _run([_python(), os.path.join(_SRC, "tools", "g1_build_ir.py"), tag],
             _step_env(ir_pkg, ir_pkg, ir_dir, pdb, extra={"DPCE_GRAPH": source}),
             _SRC, "ir")
    else:
        LOG.info("[1/5] IR package  (reused)")
    # Read the descriptor JSON directly rather than through load_package: that helper
    # also opens the 37 MB tensor blob, and nothing here needs the weights -- only the
    # model's declared geometry, which decides the directory name and the fingerprint.
    with open(os.path.join(ir_pkg, "model.ir.json")) as f:
        ir = json.load(f)

    type_map = [str(t) for t in ir["model"]["type_map"]]
    name = os.path.basename(model)

    # --- the structure.  Two things can be wrong with a perfectly ordinary PDB, and both
    # are silent: atoms that share a name inside a residue (OpenMM drops the second), and
    # a blank element column (which is where the type names come from).
    #
    # `normalize_to` fixes both and returns the original path untouched when neither
    # applies, so the common case has no side effect.  The *normalised* path is what goes
    # to every step below -- writing the element column is the whole point, and a step
    # that read the original instead would see empty type names on exactly the files this
    # is here to repair.  (That is not hypothetical: a water file written by MDANALYSIS
    # has blank elements, and the export died with "the structure has elements the model
    # does not: ['']" -- naming neither the column nor the file.)
    from tools.pdb_io import load_pdb, normalize_to
    pdb = normalize_to(pdb, quiet=True)
    _struct, natoms = load_pdb(pdb, quiet=True)
    LOG.info("[2/5] structure  : %d atoms, elements %s", natoms, ",".join(type_map))

    final = P.product_dir(model, natoms, type_map, prec, root=root)
    LOG.info("products   : %s", final)

    if not force:
        st, _d, diffs, existed = P.status(model, natoms, ir, prec, root=root)
        if st == "ok":
            try:
                _check_fitting(final)
            except RuntimeError as e:
                LOG.warning("[3/5] the products are present but unusable: %s", e)
                st = "mismatch"
            if st == "ok":
                LOG.info("[3/5] products present and the fingerprint matches -- reusing")
                return final, P.read_manifest(final), True
        if existed:
            LOG.warning("[3/5] products present but stale, rebuilding:")
            for d in diffs:
                LOG.warning("        %s", d)
        else:
            LOG.info("[3/5] no products yet -- building")

    # --- build.  One export at a time across processes; readers never take this lock.
    lock_path = os.path.join(root, ".lock")
    LOG.info("[4/5] exporting (lock: %s)", lock_path)
    with P.Lock(lock_path):
        # Re-check under the lock: another process may have finished while we waited.
        if not force:
            st, _d, _diffs, _e = P.status(model, natoms, ir, prec, root=root)
            if st == "ok":
                LOG.info("      another process produced them while waiting -- reusing")
                return final, P.read_manifest(final), True

        # Staging is named exactly `<tag>` and the two directory overrides point at its
        # parent, which is what makes the tools write plan.bin and the fitting net into
        # the SAME directory without any of them being modified.
        tmp_base = os.path.join(root, ".tmp")
        os.makedirs(tmp_base, exist_ok=True)
        stage = os.path.join(tmp_base, tag)
        if os.path.isdir(stage):
            import shutil
            shutil.rmtree(stage)
        os.makedirs(stage)

        try:
            # DPCE_GRAPH here is the model the *caller* names, not the compressed
            # derivative the IR was built from: runtime.json records it as information
            # for whoever reads the products later, and that is the path they will pass
            # to the model constructor.
            env = _step_env(tmp_base, stage, ir_dir, pdb, extra={"DPCE_GRAPH": model})
            LOG.info("[4/5] plan + descriptor")
            _run([_python(), os.path.join(_SRC, "tools", "export_plan.py"), tag],
                 env, _SRC, "plan")
            LOG.info("[4/5] TorchScript fitting net")
            _run([_python(), os.path.join(_SRC, "tools", "export_torchscript.py"), tag],
                 env, _SRC, "torchscript")
            if no_aoti:
                LOG.info("[4/5] AOTInductor  (skipped: --no-aoti)")
            else:
                LOG.info("[4/5] AOTInductor (this is the slow one)")
                try:
                    _run([_python(), os.path.join(_SRC, "tools", "export_aoti.py"), tag],
                         env, _SRC, "aoti")
                except RuntimeError as exc:
                    # AOTInductor traces the fitting net through torch.export, and a
                    # model whose fitting net carries a residual head does not survive
                    # that trace -- it dies inside torch with "Unexpectedly found a
                    # <class 'torch.Tensor'> in the inputs".  One of the two models that
                    # ship with this package is such a model, so failing here without a
                    # way forward means the default export of a shipped model is a dead
                    # end.  The TorchScript artifact was written by the previous step and
                    # is a complete, working fitting net (12% slower per call, measured on
                    # a V100S); runtime.json records which kind is in use, so nothing
                    # downstream is misled about what it got.
                    LOG.warning("")
                    LOG.warning("  %s", "=" * 74)
                    LOG.warning("  AOTInductor could not compile this model.")
                    LOG.warning("  Falling back to the TorchScript fitting net, which is "
                                "already written")
                    LOG.warning("  and works -- the run will be slower, not wrong.  "
                                "runtime.json records")
                    LOG.warning("  which kind is in use.  Re-run with --no-aoti to skip "
                                "this step, or")
                    LOG.warning("  expect this banner on every rebuild of this model.")
                    LOG.warning("  reason: %s", exc)
                    LOG.warning("  %s", "=" * 74)
                    LOG.warning("")
            LOG.info("[4/5] runtime.json")
            _run([_python(), os.path.join(_SRC, "tools", "write_runtime_json.py"), tag],
                 env, _SRC, "runtime")

            # Carry the descriptor JSON and the proof records into the products
            # directory.  tensors.bin is already there, so with these the directory
            # describes itself completely: `load_ir_package` reads it directly, and a
            # copy of the tree can be inspected without the IR package it came from.
            import shutil as _sh
            for extra in ("model.ir.json", "source_map.json", "verification.json"):
                srcf = os.path.join(ir_pkg, extra)
                if os.path.isfile(srcf):
                    _sh.copy2(srcf, os.path.join(stage, extra))

            fp = P.fingerprint(model, natoms, ir, prec)
            P.write_manifest(stage, fp, {"tag": tag, "model_name": name,
                                         "products_dir": os.path.basename(final)})
            _verify_complete(stage)
            LOG.info("[5/5] committing %s", final)
            os.makedirs(os.path.dirname(final), exist_ok=True)
            if os.path.isdir(final):
                import shutil
                shutil.rmtree(final)
            os.replace(stage, final)
            # Which fitting net landed, in one line.  AOTI is the fast path and
            # TorchScript the fallback, and the difference is invisible at run time --
            # the adapter reads the kind out of runtime.json either way -- so the export
            # is the only place a user can see that they did not get what they expected.
            _rt = json.load(open(os.path.join(final, "runtime.json")))
            LOG.info("[5/5] fitting net: %s  (%s)", _rt.get("fitting"),
                     _rt.get("fitting_kind"))
        except BaseException:
            import shutil
            shutil.rmtree(stage, ignore_errors=True)
            raise

    return final, P.read_manifest(final), False


REQUIRED = ["plan.bin", "se_a.bin", "tensors.bin", "atypes.bin", "backend.json",
            "runtime.json", "manifest.json", "model.ir.json"]


def _verify_complete(d):
    """Refuse to commit an incomplete directory.

    The rename is what makes a directory mean 'finished'; this is the check that the
    rename is telling the truth.  A missing file here is a step that exited 0 without
    producing its output, which is exactly how a half-built directory used to reach a
    simulation.
    """
    missing = [f for f in REQUIRED if not os.path.isfile(os.path.join(d, f))]
    if missing:
        raise RuntimeError("export finished but these are missing: %s" % ", ".join(missing))
    _check_fitting(d)


def _check_fitting(d):
    """The fitting-net half of the completeness check, on its own.

    Split out because it has to run on the *reuse* path too.  The fingerprint records
    the precision the products were meant to be built at, not the width the artifact
    actually came out as, so an artifact built at the wrong width would otherwise be
    reused forever: the manifest says f32, the file is fp64, and nothing compares the
    two.  Checking here makes reuse mean the same thing as a fresh build.
    """
    rt = json.load(open(os.path.join(d, "runtime.json")))
    fit = rt.get("fitting")
    if fit and not os.path.isfile(os.path.join(d, fit)):
        raise RuntimeError("runtime.json points at a fitting net that is not there: %s"
                           % fit)
    if not fit:
        # Not a warning.  The export always writes at least the TorchScript artifact, so
        # a runtime.json with no fitting net means either the search found the wrong names
        # or the directory predates that bug being fixed -- in both cases the products
        # cannot run, and a warning here is what let a broken fp64 export ship with exit
        # code 0.  Raising also makes the reuse path rebuild such a directory instead of
        # handing it back.
        raise RuntimeError(
            "runtime.json records no fitting net, so these products cannot run: "
            "the engine would fall back to the plan interpreter, which is not supported "
            "for an fp32 build.  Re-export (delete the directory or pass --force).")

    # The fitting net must be the same width as the engine.  An artifact of the wrong
    # width is not rejected anywhere downstream -- `from_blob` reinterprets the buffer
    # and the network reads plausible garbage -- so the check belongs here, where the
    # artifact is still ours and the message can say which side to fix.
    meta_path = os.path.join(d, fit + ".meta.json")
    if not os.path.isfile(meta_path):
        raise RuntimeError(
            "the fitting net has no %s, so its atom count and width cannot be checked. "
            "A missing sidecar means an artifact from before this check existed, or one "
            "copied in by hand; re-export rather than trusting it." % os.path.basename(meta_path))
    meta = json.load(open(meta_path))
    want_prec = "float32" if P.engine_elem_size() == 4 else "float64"
    if meta.get("dtype") != want_prec:
        raise RuntimeError(
            "the fitting net is %s but the engine is %s.  An artifact of the wrong "
            "width is not rejected at run time -- it is read at the wrong stride and "
            "returns plausible wrong forces.  Set DPCE_FP to match the build "
            "(it is a compile-time switch) and re-export."
            % (meta.get("dtype"), want_prec))
    if int(meta.get("natoms", -1)) != int(json.load(open(os.path.join(d, "runtime.json")))
                                          .get("natoms", -2)):
        raise RuntimeError("the fitting net and the plan disagree about the atom count")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tag", help="model filename stem under models/")
    ap.add_argument("--root", default=None, help="products root (default: DPCE_PRODUCTS "
                                                 "or <pkg>/products)")
    ap.add_argument("--force", action="store_true", help="rebuild even if reusable")
    ap.add_argument("--no-aoti", action="store_true", help="skip the AOTI step")
    ap.add_argument("--pdb", default=None, help="starting structure")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(message)s", stream=sys.stdout)
    try:
        d, fp, reused = export(a.tag, root=a.root, force=a.force,
                               no_aoti=a.no_aoti, pdb=a.pdb)
    except Exception as e:
        LOG.error("export failed: %s", e)
        return 1
    P.mark_used(d)
    P.enforce_lru()
    LOG.info("%s  %s", "reused" if reused else "built", d)
    LOG.info("  model_sha256 %s", str(fp.get("model_sha256"))[:16])
    LOG.info("  natoms %s  types %s  precision %s  engine %s",
             fp.get("natoms"), "-".join(fp.get("type_map", [])), fp.get("precision"),
             fp.get("engine_build"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
