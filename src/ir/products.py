#!/usr/bin/env python
"""Where a model's derived products live, and whether the ones already there may be reused.

The plan, the descriptor block and the fitting net are all bound to one model *and* one
atom count, so "the products for this model" is never a single thing.  Rather than let
callers invent a path each time -- which is how a 2592-atom artifact once got fed to a
1296-atom system and returned plausible-looking wrong forces -- the layout is fixed and
derived from facts:

    <products_root>/<stem>/n<natoms>_<types>_<prec>/

      graph-compress/n2592_O-H_f32/
      graph-compress/n1296_O-H_f32/
      model_with_residual_compress/n2592_O-H_f64/

The *directory name* carries the identity, and the files inside keep their own fixed
names.  That way a directory listing says what a set of products is for, and nothing has
to decode a filename to find out.

`manifest.json` inside records the same facts plus a fingerprint of everything that
could invalidate reuse -- the model's bytes, the geometry read from it, the precision,
and the build of the engine that wrote the products.  Reuse is allowed only when every
field matches.  A fingerprint that is merely *close* is the dangerous case: the failure
mode is silence, not an error.

Nothing here reads a clock or an environment variable to decide a path; the root is the
package's own `products/` unless `DPCE_PRODUCTS` overrides it.
"""
import errno
import hashlib
import json
import os
import shutil
import time

from .paths import ROOT, SRC, GENERIC_LIB_DIR, TORCH_SHIM_DIR, ADAPTER_LIB

# Where products go.  An override exists so a site can put them on a shared volume;
# without one everything stays inside the package, which keeps it droppable anywhere.
RE_ROOT = "DPCE_PRODUCTS"

PRECISION_OF_BYTES = {4: "f32", 8: "f64"}
BYTES_OF_PRECISION = {"f32": 4, "f64": 8}

ALLOWED = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def products_root():
    env = os.environ.get(RE_ROOT)
    if env:
        return os.path.abspath(env)
    return os.path.join(ROOT, "products")


def sanitize(name):
    """A path component safe on every filesystem we care about.

    Model stems come from filenames and element names come from a model file, so neither
    is under our control.  Anything outside a conservative set becomes `_`; a name that
    sanitizes to nothing falls back to a hash of the original so two different models can
    never collide on the same directory.
    """
    out = "".join(ch if ch in ALLOWED else "_" for ch in str(name)).strip("._-")
    if not out:
        # Nothing usable survived, so there is nothing readable to fall back to -- but a
        # bare hash would say even less.  The prefix at least tells the reader why this
        # one looks the way it does; the digits behind it are only there to keep two such
        # names apart.
        out = "unnamed-" + hashlib.sha1(str(name).encode("utf-8")).hexdigest()[:8]
    return out


def types_token(type_map, limit=24):
    """`['O','H']` -> `O-H`.

    Long type maps (a general-purpose model can carry dozens of elements) do not fit in a
    path, so the list is cut short -- and the cut is marked by the NUMBER of types, not by
    a hash.  `O-H-C-N-Si-...(87 types)` is something a person can read and act on; the
    six hex digits this used to end with were not.

    Two different models whose type lists agree over the first `limit` characters and have
    the same count would share a directory.  That is not a correctness problem and does
    not need a hash to prevent: the manifest fingerprint, which is a field inside
    manifest.json rather than part of any name, is what decides whether products may be
    reused, and it will refuse.  The cost of a collision is a rebuild, not a wrong number.
    """
    parts = [sanitize(t) for t in type_map]
    joined = "-".join(parts)
    if len(joined) <= limit:
        return joined
    return "%s-%dtypes" % (joined[:limit].rstrip("-"), len(parts))


def dir_name(natoms, type_map, precision):
    return "n%d_%s_%s" % (int(natoms), types_token(type_map), precision)


def product_dir(model_path, natoms, type_map, precision, root=None):
    """The directory these products belong in.  Does not create it."""
    stem = sanitize(os.path.splitext(os.path.basename(model_path))[0])
    return os.path.join(root or products_root(), stem,
                        dir_name(natoms, type_map, precision))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


_BUILD_CACHE = {}


def engine_build():
    """A fingerprint of the four shared libraries this package built.

    Products are only reusable against the engine that produced the plan format they
    encode.  Rebuilding the engine with a different plan version or a different
    `DPCE_FP` changes this, which is exactly when stale products must stop being reused.
    Missing libraries are recorded as such rather than raising -- a tree that has not
    been built yet still has to be able to describe itself.
    """
    libs = [os.path.join(GENERIC_LIB_DIR, "libdpce_se_a.so"),
            os.path.join(GENERIC_LIB_DIR, "libdpce_generic.so"),
            os.path.join(TORCH_SHIM_DIR, "libdpce_torch.so"),
            ADAPTER_LIB]
    key = tuple(libs)
    if key in _BUILD_CACHE:
        return _BUILD_CACHE[key]
    # The contents, not the timestamps.  Size and mtime are cheaper but they move when
    # the tree is copied, which is precisely the operation the fingerprint exists to
    # survive: `cp -r` rewrites every mtime, so a timestamp-based fingerprint declares
    # every product stale on the machine they were just carried to -- and the whole
    # point of separate products is that they can be built once and carried.  Four
    # shared objects are a few megabytes, so hashing them costs milliseconds once per
    # process and is done lazily, only when a fingerprint is actually asked for.
    h = hashlib.sha256()
    for p in libs:
        h.update(os.path.basename(p).encode("utf-8"))
        if os.path.exists(p):
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
        else:
            h.update(b"absent")
    val = h.hexdigest()[:16]
    _BUILD_CACHE[key] = val
    return val


def engine_elem_size():
    """4 or 8, asked of the built descriptor module rather than assumed.

    `DPCE_FP` is a build-time switch, so which width this tree produces is a property of
    the .so that is actually on disk -- not of any file or environment variable.  Asking
    the library is the only answer that cannot drift from the truth, and it is the same
    question the adapter asks at startup (`dpce_se_a_elem_size`).

    Deliberately ctypes rather than `ir.torch_chain.engine_dtype`: this runs in the
    export driver, which must not drag torch into an interpreter that may also need
    deepmd -- the two cannot coexist (see docs/01, section 0.2).
    """
    import ctypes
    lib = os.path.join(GENERIC_LIB_DIR, "libdpce_se_a.so")
    if not os.path.exists(lib):
        raise RuntimeError("the descriptor module is not built yet: %s\n"
                           "  run:  bash scripts/build_all.sh" % lib)
    dll = ctypes.CDLL(lib)
    dll.dpce_se_a_elem_size.restype = ctypes.c_int
    return int(dll.dpce_se_a_elem_size())


def engine_precision():
    n = engine_elem_size()
    if n not in PRECISION_OF_BYTES:
        raise RuntimeError("the descriptor module reports an element size of %d bytes, "
                           "which is neither float32 nor float64" % n)
    return PRECISION_OF_BYTES[n]


def fingerprint(model_path, natoms, ir, precision):
    """Everything that makes a set of products valid, or not, for a given run.

    Deliberately includes the model's *bytes* rather than its path: two copies of the
    same model must share products, and one path holding different bytes must not.
    """
    g = ir.get("geometry", {})
    m = ir.get("model", {})
    return {
        "model_sha256": sha256_file(model_path),
        "model_name": os.path.basename(model_path),
        "natoms": int(natoms),
        "type_map": [str(t) for t in m.get("type_map", [])],
        "sel": [int(x) for x in g.get("sel", [])],
        "rcut": float(g.get("cutoff", 0.0)),
        "rcut_smth": float(g.get("cutoff_smoothing", 0.0)),
        "n_channels": int(g.get("n_channels", 0)),
        "axis_neuron": int(g.get("axis_neuron", 0)),
        "precision": precision,
        "engine_build": engine_build(),
        # Which IR the products were built from.  Normally identical to model_sha256;
        # they differ exactly in the case that matters -- the IR package was reused
        # across a model change, so the products carry the previous model's weights while
        # model_sha256 (which hashes the file on disk) claims the new one.  Recording it
        # turns an undetectable wrong-model state into a rebuild.
        "ir_source_sha256": (ir.get("source") or {}).get("sha256"),
        # Bumped when the set of fields or their meaning changes, so products built by an
        # older rule are rebuilt once instead of being compared field-by-field.
        "tool_version": 2,
    }


def read_manifest(d):
    p = os.path.join(d, "manifest.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r") as f:
            return json.load(f)
    except (ValueError, OSError):
        return None


def write_manifest(d, fp, extra=None):
    body = dict(fp)
    if extra:
        body.update(extra)
    body["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(body, f, indent=1, sort_keys=True)
    return body


def compare(stored, wanted):
    """Field-by-field difference between a stored manifest and what is wanted now.

    Returns a list of `field: stored -> wanted` strings; empty means "reusable".
    Reported rather than merely counted, because which field changed is what tells a
    user whether they moved the tree, rebuilt the engine, or changed the model.
    """
    if not stored:
        return ["manifest.json missing"]
    diffs = []
    for k in sorted(wanted):
        a, b = stored.get(k, "<absent>"), wanted[k]
        if a != b:
            diffs.append("%s: %s -> %s" % (k, a, b))
    return diffs


def status(model_path, natoms, ir, precision, root=None):
    """('ok'|'missing'|'mismatch', dir, diffs, dir_exists)"""
    d = product_dir(model_path, natoms, ir.get("model", {}).get("type_map", []),
                    precision, root=root)
    if not os.path.isdir(d):
        return "missing", d, [], False
    wanted = fingerprint(model_path, natoms, ir, precision)
    diffs = compare(read_manifest(d), wanted)
    return ("ok" if not diffs else "mismatch"), d, diffs, True


KEEP_ENV = "DPCE_KEEP_PRODUCTS"
DEFAULT_KEEP = 5
# Never evict something used this recently.  A directory whose files are already open is
# safe to delete (the inodes survive), but one about to be opened would silently pay for
# a re-export, so recently used entries are left alone and the count may exceed `keep`
# until they age out.
GRACE_SECONDS = 600.0


def mark_used(d):
    """Record a use of the products in `d`, for the least-recently-used policy."""
    try:
        p = os.path.join(d, ".used")
        with open(p, "a"):
            pass
        os.utime(p, None)
    except OSError:
        pass


def _used_at(d):
    try:
        return os.path.getmtime(os.path.join(d, ".used"))
    except OSError:
        try:
            return os.path.getmtime(d)
        except OSError:
            return 0.0


def enforce_lru(root=None, keep=None):
    """Delete the least recently used product directories beyond `keep`.

    One model x atom count is one directory, about 45 MB.  That is a bounded cost, not a
    growing one -- but a phase-diagram scan accumulates many atom counts over time, and
    the ones not touched for months are dead weight.  The default keeps five;
    `DPCE_KEEP_PRODUCTS=0` turns the policy off.

    Deletion is by rename into `<root>/.trash/` first: a process that already has these
    files open keeps its inodes, so the delete cannot pull a file out from under it.
    """
    root = root or products_root()
    if keep is None:
        try:
            keep = int(os.environ.get(KEEP_ENV, DEFAULT_KEEP))
        except (TypeError, ValueError):
            keep = DEFAULT_KEEP
    if keep <= 0 or not os.path.isdir(root):
        return []

    candidates = []
    for stem in sorted(os.listdir(root)):
        sd = os.path.join(root, stem)
        if stem.startswith(".") or not os.path.isdir(sd):
            continue
        for name in sorted(os.listdir(sd)):
            d = os.path.join(sd, name)
            if (os.path.isdir(d) and name.startswith("n")
                    and os.path.isfile(os.path.join(d, "manifest.json"))):
                candidates.append(d)
    if len(candidates) <= keep:
        return []

    candidates.sort(key=_used_at)
    removed = []
    now = time.time()
    for d in candidates:
        if len(candidates) - len(removed) <= keep:
            break
        if now - _used_at(d) < GRACE_SECONDS:
            break                       # the rest are at least as recent
        trash = os.path.join(root, ".trash")
        try:
            os.makedirs(trash, exist_ok=True)
            dst = os.path.join(trash, "%s.%d" % (os.path.basename(d), os.getpid()))
            if os.path.isdir(dst):
                shutil.rmtree(dst, ignore_errors=True)
            os.replace(d, dst)
            shutil.rmtree(dst, ignore_errors=True)
            removed.append(d)
            try:
                os.rmdir(os.path.dirname(d))
            except OSError:
                pass
        except OSError:
            break
    return removed


class Staging(object):
    """A directory products are written into before they are allowed to exist.

    Building in place is how a run once found a `runtime.json` with no `backend.json`
    next to it: a half-written directory is indistinguishable from a finished one to
    anything that only checks for the files it happens to want.  Writing under `.tmp/`
    and renaming on success makes "the directory exists" mean "the directory is
    complete", which is the only cheap invariant available.

    The rename is atomic within a filesystem, and `.tmp/` is created inside the
    products root so it always is one.
    """

    def __init__(self, final_dir, root=None):
        self.final = final_dir
        self.root = root or products_root()
        self.tmp = None
        self.committed = False

    def __enter__(self):
        base = os.path.join(self.root, ".tmp")
        os.makedirs(base, exist_ok=True)
        self.tmp = os.path.join(
            base, "%s.%d" % (os.path.basename(self.final), os.getpid()))
        if os.path.isdir(self.tmp):
            shutil.rmtree(self.tmp)
        os.makedirs(self.tmp)
        return self.tmp

    def commit(self):
        os.makedirs(os.path.dirname(self.final), exist_ok=True)
        if os.path.isdir(self.final):
            shutil.rmtree(self.final)
        os.replace(self.tmp, self.final)
        self.committed = True

    def __exit__(self, exc_type, exc, tb):
        if not self.committed and self.tmp and os.path.isdir(self.tmp):
            shutil.rmtree(self.tmp, ignore_errors=True)
        return False


class Lock(object):
    """An exclusive lock for the export step, held across processes.

    N processes starting at once against the same model would otherwise all decide the
    products are missing and all build them: wasted work at best, and at worst two
    writers in the same directory.  Readers never take this lock -- products are
    read-only once committed, so running many jobs against them costs nothing.
    """

    def __init__(self, path, timeout=3600.0, poll=0.25):
        self.path = path
        self.timeout = timeout
        self.poll = poll
        self.fd = None

    def __enter__(self):
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        deadline = time.time() + self.timeout
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, ("%d\n" % os.getpid()).encode("ascii"))
                return self
            except OSError as e:
                if e.errno != errno.EEXIST:
                    raise
            if time.time() > deadline:
                raise RuntimeError("timed out waiting for the export lock %s" % self.path)
            time.sleep(self.poll)

    def __exit__(self, exc_type, exc, tb):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        try:
            os.unlink(self.path)
        except OSError:
            pass
        return False
