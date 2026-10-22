#!/usr/bin/env python
"""GraphDef utilities: node decoding, symbolic shape evaluation, static folding.

The frozen DeePMD graphs are full of shape plumbing (`Shape`/`Pack`/`StridedSlice`/
`Concat`/`FloorMod` over tensor shapes) whose values are integers that depend only on
`t_natoms` and on constants.  To lower a graph to IR we must *evaluate* that plumbing
statically and get rid of it -- but `natoms` is a dynamic quantity, so the evaluation
is done over a tiny symbolic integer algebra instead of plain ints.

Symbols: `n` (nloc), `nall`, `nt0..nt{k-1}` (per-type counts), `nnei` (sum of sel).
Everything else folds to concrete Python ints.
"""
import numpy as np

import tensorflow.compat.v1 as tf

tf.disable_eager_execution()


# --------------------------------------------------------------------------
# symbolic integers
# --------------------------------------------------------------------------
class Sym:
    __slots__ = ("e",)

    def __init__(self, e):
        self.e = str(e)

    def __repr__(self):
        return "Sym(%s)" % self.e

    def __str__(self):
        # string formatting must yield the bare expression, never "Sym(...)":
        # nested symbolic expressions are built by %-formatting.
        return self.e

    def _bin(self, o, sym, op):
        if isinstance(o, Sym):
            return Sym("(%s%s%s)" % (self.e, op, o.e))
        return Sym("(%s%s%s)" % (self.e, op, _lit(o)))

    def __add__(self, o):
        return self._bin(o, "+", "+")

    __radd__ = __add__

    def __sub__(self, o):
        return self._bin(o, "-", "-")

    def __rsub__(self, o):
        if isinstance(o, Sym):
            return Sym("(%s-%s)" % (o.e, self.e))
        return Sym("(%s-%s)" % (_lit(o), self.e))

    def __mul__(self, o):
        return self._bin(o, "*", "*")

    __rmul__ = __mul__

    def __floordiv__(self, o):
        return self._bin(o, "//", "//")

    def __rfloordiv__(self, o):
        if isinstance(o, Sym):
            return Sym("(%s//%s)" % (o.e, self.e))
        return Sym("(%s//%s)" % (_lit(o), self.e))

    def __mod__(self, o):
        return self._bin(o, "%", "%")

    def __rmod__(self, o):
        if isinstance(o, Sym):
            return Sym("(%s%%%s)" % (o.e, self.e))
        return Sym("(%s%%%s)" % (_lit(o), self.e))

    def __neg__(self):
        return Sym("(-%s)" % self.e)

    def __eq__(self, o):
        return isinstance(o, Sym) and self.e == o.e

    def __hash__(self):
        return hash(self.e)

    def __lt__(self, o):
        raise TypeError("symbolic comparison is not foldable")


def _lit(o):
    if isinstance(o, Sym):
        return o.e
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def is_sym(x):
    return isinstance(x, Sym) or (isinstance(x, np.ndarray) and x.dtype == object
                                  and any(isinstance(v, Sym) for v in x.ravel()))


def sym_ok(x):
    """True when a static value contains no unknown symbol (fully concrete)."""
    if isinstance(x, Sym):
        return False
    if isinstance(x, np.ndarray) and x.dtype == object:
        return all(not isinstance(v, Sym) for v in x.ravel())
    return True


# --------------------------------------------------------------------------
# node wrapper
# --------------------------------------------------------------------------
class GNode:
    __slots__ = ("name", "op", "inputs", "attr", "raw")

    def __init__(self, pb):
        self.name = pb.name
        self.op = pb.op
        self.inputs = [s.lstrip("^") for s in pb.input]
        self.raw = pb
        self.attr = {}
        for k, a in pb.attr.items():
            self.attr[k] = decode_attr(a)

    def __repr__(self):
        return "%s[%s]" % (self.name, self.op)


def decode_attr(a):
    try:
        if a.HasField("list"):
            lv = a.list
            if len(lv.i):
                return list(lv.i)
            if len(lv.f):
                return list(lv.f)
            if len(lv.s):
                return [s.decode() for s in lv.s]
            if len(lv.b):
                return list(lv.b)
            if len(lv.type):
                return [tf.as_dtype(t).name for t in lv.type]
            if len(lv.shape.dim):
                return [[d.size for d in s.dim] for s in lv.shape]
            return []
        if a.HasField("i"):
            return a.i
        if a.HasField("f"):
            return a.f
        if a.HasField("b"):
            return a.b
        if a.HasField("s"):
            return a.s.decode()
        if a.HasField("type"):
            return tf.as_dtype(a.type).name
        if a.HasField("shape"):
            return [d.size for d in a.shape.dim]
        if a.HasField("tensor"):
            return a.tensor
    except Exception:
        pass
    return None


def const_array(node):
    """Decode a Const node into a numpy array (object dtype for strings)."""
    t = node.raw.attr["value"].tensor
    dt = tf.as_dtype(t.dtype)
    shape = [d.size for d in t.tensor_shape.dim]
    if dt == tf.string:
        vals = np.array([s.decode("utf-8", "replace") for s in t.string_val],
                        dtype=object)
        return vals.reshape(shape) if shape else vals.reshape(())
    npdt = dt.as_numpy_dtype
    if t.tensor_content:
        arr = np.frombuffer(t.tensor_content, dtype=npdt)
    else:
        field = {tf.float64: "double_val", tf.float32: "float_val",
                 tf.int32: "int_val", tf.int64: "int64_val",
                 tf.bool: "bool_val"}.get(dt)
        if field is None:
            raise ValueError("cannot decode const dtype %s" % dt.name)
        arr = np.array(getattr(t, field), dtype=npdt)
    n = int(np.prod(shape)) if shape else 1
    if arr.size != n:
        raise ValueError("const %s size mismatch %d vs %d" % (node.name, arr.size, n))
    return arr.reshape(shape)


# --------------------------------------------------------------------------
# graph
# --------------------------------------------------------------------------
class Graph:
    def __init__(self, path):
        gd = tf.GraphDef()
        with open(path, "rb") as f:
            gd.ParseFromString(f.read())
        self.node = {n.name: GNode(n) for n in gd.node}
        self.order = [n.name for n in gd.node]

    def backward(self, roots):
        seen, stack = set(), [r for r in roots if r in self.node]
        missing = [r for r in roots if r not in self.node]
        while stack:
            nm = stack.pop()
            if nm in seen:
                continue
            seen.add(nm)
            for i in self.node[nm].inputs:
                if i in self.node:
                    stack.append(i)
        return seen, missing

    def consumers(self, names):
        """name -> list of consuming node names, restricted to `names`."""
        out = {n: [] for n in names}
        for nm in names:
            for i in self.node[nm].inputs:
                if i in out:
                    out[i].append(nm)
        return out


# --------------------------------------------------------------------------
# static (symbolic) evaluation
# --------------------------------------------------------------------------
MAX_TYPES = 16


def make_symbols(ntypes, nnei=0):
    """Symbol table for a graph with `ntypes` types.

    `nt0..nt{MAX_TYPES-1}` are always defined: a graph may reference per-type counts
    for types beyond the declared ntypes (the t_natoms placeholder is sized
    ntypes+2 but frozen graphs slice it with fixed indices), and a missing symbol
    would otherwise be swallowed as a fold failure.
    """
    # `nall` (atoms including ghosts) is bound to `n` on purpose.  The frozen graphs
    # mix the two in their shape plumbing (`t_natoms[0]` vs `t_natoms[1]`), but every
    # value they actually produce is indexed by the real atoms, and the IR's canonical
    # layout has a single atom axis.  Binding them makes the shape algebra consistent;
    # the numeric checks in tools/g1_verify.py prove the values are unaffected.
    _NTYPES[0] = ntypes
    s = {"n": Sym("n"), "nf": Sym("nf"), "nnei": Sym(nnei)}
    s["nall"] = s["n"]
    for t in range(MAX_TYPES):
        s["nt%d" % t] = Sym("nt%d" % t)
    return s


def _np(x):
    if isinstance(x, Sym):
        return np.array(x, dtype=object)
    return x


def _oarr(x):
    """Coerce integers to an object array so Sym arithmetic goes through python
    operators.  Floats stay float -- Syms never appear in float-valued tensors and
    converting large coefficient tables to object dtype is both slow and lossy."""
    a = np.asarray(x)
    if a.dtype == object:
        return a
    if a.dtype.kind in "iu":
        return a.astype(object)
    return a


def _b(a, b, fn):
    return np.vectorize(fn, otypes=[object])(_oarr(a), _oarr(b))


# --------------------------------------------------------------------------
# symbolic shape helpers
# --------------------------------------------------------------------------
def _mul(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a * b
    if a == 1:
        return b
    if b == 1:
        return a
    return Sym("(%s*%s)" % (_lit(a), _lit(b)))


def _add(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    if a == 0:
        return b
    if b == 0:
        return a
    return Sym("(%s+%s)" % (_lit(a), _lit(b)))


def _prod(xs):
    """Product, treating the frame-count symbol `nf` as a unit.

    `nf` is 1 for every MD call (DeePMD's C++ path is single-frame), so a leading
    frame dimension is invisible to the IR's canonical layout.  Dropping it here keeps
    `-1` resolution from producing `nf*nt0` where the canonical shape is just `nt0`.
    """
    r = 1
    for x in xs:
        if isinstance(x, Sym) and x.e == "nf":
            continue
        if isinstance(x, int) and x == 1:
            continue
        r = _mul(r, x)
    return r


def _sym_factors(e):
    """Split a product expression `(a*b*c)` into `['a','b','c']`; else None."""
    t = e.strip()
    if not (t.startswith("(") and t.endswith(")")):
        return None
    inner, parts, depth, cur = t[1:-1], [], 0, ""
    for ch in inner:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "*" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    if len(parts) < 2:
        return None
    return [int(x) if x.isdigit() else Sym(x) for x in parts]


def _eq(a, b):
    if isinstance(a, Sym) or isinstance(b, Sym):
        return isinstance(a, Sym) and isinstance(b, Sym) and a.e == b.e
    return a == b


def _broadcast(a, b):
    if a is None or b is None:
        return None
    n = max(len(a), len(b))
    a = [1] * (n - len(a)) + list(a)
    b = [1] * (n - len(b)) + list(b)
    out = []
    for x, y in zip(a, b):
        if _eq(x, y):
            out.append(x)
        elif x == 1:
            out.append(y)
        elif y == 1:
            out.append(x)
        else:
            return None
    return out


def _as_int(x):
    return int(x) if isinstance(x, (int, np.integer)) else None


def _resolve_reshape(src, target):
    """Resolve a Reshape target against a source shape (one `-1` allowed)."""
    if src is None:
        return None
    target = [int(t) if isinstance(t, (int, np.integer)) else t for t in target]
    if -1 not in target:
        return list(target)
    if target.count(-1) > 1:
        return None
    p = target.index(-1)
    rest = [t for i, t in enumerate(target) if i != p]
    for start in range(max(1, len(src) - len(rest)) + 1):
        if start + len(rest) > len(src):
            break
        if all(_eq(src[start + i], rest[i]) for i in range(len(rest))):
            before = list(src[:start]) + list(src[start + len(rest):])
            out = list(target)
            out[p] = _prod(before) if before else 1
            return out
    # a single source dim may be a product that the target splits, e.g.
    # source `[1, nt0*1600]` with target `[-1, 1600]` -> `[nt0, 1600]`
    for si, sd in enumerate(src):
        if not isinstance(sd, Sym):
            continue
        fac = _sym_factors(sd.e)
        if not fac or len(fac) < len(rest):
            continue
        tail = fac[len(fac) - len(rest):]
        if all(_eq(tail[i], rest[i]) for i in range(len(rest))):
            before = list(src[:si]) + fac[:len(fac) - len(rest)] + list(src[si + 1:])
            out = list(target)
            out[p] = _prod(before)
            return out
    # `[-1, 1, ...]` -- the -1 absorbs the whole source (e.g. [n] -> [n, 1])
    if all(t == 1 for t in rest):
        out = list(target)
        out[p] = _prod(src)
        return out
    # fall back: element-count preserving flatten
    if _eq(_prod(src), _prod(rest)):
        out = list(target)
        out[p] = 1
        return out
    return None


def analyze(g, symtab, declared=None, prod_env=None):
    """One pass computing both symbolic values and symbolic shapes.

    Returns (val, shp).  `val[nm]` is present only for nodes whose *value* is a pure
    function of constants and symbols; `shp[nm]` is the symbolic shape of every node
    we can infer (including live tensors), which is what lets `Shape(x)` fold.
    """
    declared = dict(declared or {})
    val, shp = {}, dict(declared)
    fold_errors = []
    g.fold_errors = fold_errors
    g.shp = shp

    def base_shape(nm):
        return shp.get(nm)

    # topological order == definition order in a frozen graph
    for nm in g.order:
        n = g.node[nm]
        op = n.op
        try:
            if op == "Const":
                a = const_array(n)
                val[nm] = a.astype(object) if a.dtype.kind in "iu" else a
                shp[nm] = list(a.shape)
                continue
            if op == "Placeholder":
                if nm == "t_natoms":
                    val[nm] = np.array([symtab["n"], symtab["nall"]] +
                                       [symtab["nt%d" % t] for t in range(8)],
                                       dtype=object)
                    shp[nm] = [len(val[nm])]
                elif nm == "t_coord":
                    shp[nm] = [_mul(symtab["n"], 3)]
                elif nm == "t_type":
                    shp[nm] = [symtab["n"]]
                elif nm == "t_box":
                    shp[nm] = [9]
                elif nm == "t_mesh":
                    shp[nm] = [6]
                continue
            if op == "ProdEnvMatA" and prod_env is not None:
                for k, s in prod_env.items():
                    shp[nm + k] = list(s)
                continue
            if op == "Shape":
                x = shp.get(n.inputs[0])
                if x is not None:
                    val[nm] = np.array([_lit(v) if not isinstance(v, Sym) else v
                                        for v in x], dtype=object)
                    shp[nm] = [len(x)]
                continue
            if op == "Rank":
                x = shp.get(n.inputs[0])
                if x is not None:
                    val[nm] = np.array(len(x), dtype=object)
                    shp[nm] = []
                continue
            if op == "Size":
                x = shp.get(n.inputs[0])
                if x is not None:
                    val[nm] = np.array(_prod(x), dtype=object)
                    shp[nm] = []
                continue
            if op in _MULTI:
                continue

            ins = [val.get(i) for i in n.inputs]
            shps = [shp.get(i) for i in n.inputs]
            known = all(i in val for i in n.inputs)
            all_shp = all(s is not None for s in shps)
            if not known and not all_shp:
                continue

            # ---- shape-only ops ------------------------------------------
            if op == "Reshape":
                tgt = val.get(n.inputs[1])
                if tgt is not None and shps[0] is not None:
                    shp[nm] = _resolve_reshape(
                        shps[0], [x for x in np.asarray(tgt).ravel()])
                continue
            if op == "Identity" or op in _UNARY:
                if known:
                    val[nm] = ins[0]
                if shps[0] is not None:
                    shp[nm] = list(shps[0])
                continue
            if op in _BINARY_EW:
                if all_shp:
                    shp[nm] = _broadcast(shps[0], shps[1])
                if known:
                    val[nm] = _BINARY_EW[op](ins[0], ins[1])
                continue
            if op in _CMP:
                if all_shp:
                    shp[nm] = _broadcast(shps[0], shps[1])
                if known and sym_ok(np.asarray(ins[0])) and sym_ok(np.asarray(ins[1])):
                    val[nm] = np.asarray(_CMP[op](_oarr(ins[0]), _oarr(ins[1])))
                continue
            if op == "AddN":
                if all_shp:
                    s = shps[0]
                    for x in shps[1:]:
                        s = _broadcast(s, x)
                    shp[nm] = s
                if known:
                    acc = _oarr(ins[0])
                    for x in ins[1:]:
                        acc = _b(acc, x, lambda a, b: a + b)
                    val[nm] = acc
                continue
            if op == "Cast":
                if known:
                    val[nm] = _oarr(ins[0])
                if shps[0] is not None:
                    shp[nm] = list(shps[0])
                continue
            if op == "ConcatV2":
                ax = val.get(n.inputs[-1])
                if ax is not None and all(s is not None for s in shps[:-1]):
                    ax = int(np.asarray(ax).ravel()[0])
                    parts = [list(s) for s in shps[:-1]]
                    if all(len(p) == len(parts[0]) for p in parts):
                        out = list(parts[0])
                        out[ax] = _prod([p[ax] for p in parts]) if ax == 0 else \
                            _sum([p[ax] for p in parts])
                        shp[nm] = out
                if known and all(i is not None for i in ins):
                    ax = int(np.asarray(ins[-1]).ravel()[0])
                    if ax == 0:
                        val[nm] = np.concatenate(
                            [_oarr(v).ravel() for v in ins[:-1]]).astype(object)
                continue
            if op == "Pack":
                ax = n.attr.get("axis", 0)
                if all(s is not None for s in shps):
                    out = list(shps[0])
                    out.insert(ax, len(shps))
                    shp[nm] = out
                if known and ax == 0:
                    val[nm] = np.array([np.asarray(v).ravel()[0] for v in ins],
                                       dtype=object)
                continue
            if op == "ExpandDims":
                ax = val.get(n.inputs[1])
                if ax is not None and shps[0] is not None:
                    ax = int(np.asarray(ax).ravel()[0])
                    out = list(shps[0])
                    out.insert(ax if ax >= 0 else len(out) + ax + 1, 1)
                    shp[nm] = out
                if known:
                    val[nm] = np.expand_dims(_oarr(ins[0]),
                                             int(np.asarray(ins[1]).ravel()[0]))
                continue
            if op == "Squeeze":
                ax = val.get(n.inputs[1]) if len(n.inputs) > 1 else None
                if shps[0] is not None:
                    if ax is None:
                        shp[nm] = [d for d in shps[0] if d != 1]
                    else:
                        drop = set(int(x) for x in np.asarray(ax).ravel())
                        shp[nm] = [d for i, d in enumerate(shps[0]) if i not in drop]
                if known:
                    val[nm] = np.squeeze(_oarr(ins[0]))
                continue
            if op in ("Slice", "StridedSlice"):
                shp[nm] = _slice_shape(n, shps[0], val)
                if known:
                    v = _strided_slice(n, ins) if op == "StridedSlice" \
                        else _plain_slice(ins)
                    if v is not None:
                        val[nm] = v
                continue
            if op == "MatMul" or op == "BatchMatMulV2":
                ta = bool(n.attr.get("transpose_a", n.attr.get("adj_x", False)))
                tb = bool(n.attr.get("transpose_b", n.attr.get("adj_y", False)))
                if shps[0] is not None and shps[1] is not None:
                    shp[nm] = _matmul_shape(shps[0], shps[1], ta, tb)
                if known:
                    val[nm] = _b(ins[0], ins[1], lambda a, b: None)
                    del val[nm]
                continue
            if op == "BiasAdd":
                if shps[0] is not None:
                    shp[nm] = list(shps[0])
                if known:
                    val[nm] = _b(ins[0], ins[1], lambda a, b: a + b)
                continue
            if op == "GatherV2":
                ax = val.get(n.inputs[2])
                if shps[0] is not None and shps[1] is not None and ax is not None:
                    ax = int(np.asarray(ax).ravel()[0])
                    shp[nm] = list(shps[0][:ax]) + list(shps[1]) + list(shps[0][ax + 1:])
                if known:
                    idx = np.asarray(ins[1]).ravel()
                    if not any(isinstance(v, Sym) for v in idx):
                        val[nm] = np.take(_oarr(ins[0]), [int(v) for v in idx],
                                          axis=int(np.asarray(ins[2]).ravel()[0]))
                continue
            if op in ("Sum", "Prod"):
                ax = [int(x) for x in np.asarray(val[n.inputs[1]]).ravel()] \
                    if n.inputs[1] in val else None
                keep = bool(n.attr.get("keep_dims", False))
                if shps[0] is not None and ax is not None:
                    out = list(shps[0])
                    for a in sorted(ax, reverse=True):
                        if keep:
                            out[a] = 1
                        else:
                            out.pop(a)
                    shp[nm] = out
                if known:
                    val[nm] = _reduce(_oarr(ins[0]), ax or [],
                                      np.add if op == "Sum" else np.multiply)
                continue
            if op == "Tile":
                if shps[0] is not None and val.get(n.inputs[1]) is not None:
                    m = [int(x) for x in np.asarray(val[n.inputs[1]]).ravel()]
                    shp[nm] = [_mul(d, k) for d, k in zip(shps[0], m)]
                if known:
                    val[nm] = np.tile(_oarr(ins[0]),
                                      tuple(int(v) for v in np.asarray(ins[1]).ravel()))
                continue
            if op == "Fill":
                if known:
                    val[nm] = np.full(tuple(int(v) for v in np.asarray(ins[0]).ravel()),
                                      np.asarray(ins[1]).ravel()[0], dtype=object)
                    shp[nm] = list(val[nm].shape)
                continue
            if op == "Pad":
                if shps[0] is not None and val.get(n.inputs[1]) is not None:
                    pad = np.asarray(val[n.inputs[1]]).astype(np.int64)
                    shp[nm] = [_add(d, int(pad[i][0]) + int(pad[i][1]))
                               for i, d in enumerate(shps[0])]
                continue
            if op == "Transpose":
                if shps[0] is not None and val.get(n.inputs[1]) is not None:
                    perm = [int(x) for x in np.asarray(val[n.inputs[1]]).ravel()]
                    shp[nm] = [shps[0][p] for p in perm]
                if known:
                    val[nm] = np.transpose(_oarr(ins[0]),
                                           tuple(int(v) for v in np.asarray(ins[1]).ravel()))
                continue
            if op == "Select":
                if all_shp:
                    shp[nm] = _broadcast(shps[1], shps[2])
                continue
            if op == "ZerosLike" or op == "OnesLike":
                if shps[0] is not None:
                    shp[nm] = list(shps[0])
                continue
            if op in ("TanhGrad", "SigmoidGrad"):
                if shps[0] is not None:
                    shp[nm] = list(shps[0])
                continue
            if op in TABULATE_FWD and shps[2] is not None and shps[3] is not None:
                lls = int(n.attr.get("last_layer_size", 0))
                shp[nm] = list(shps[3][:-1]) + [lls]
                continue
            if op in TABULATE_GRAD:
                if shps[2] is not None:
                    shp[nm + ":0"] = list(shps[2])
                if shps[3] is not None:
                    shp[nm + ":1"] = list(shps[3])
                continue
            if op == "ProdForceSeA":
                continue
        except TypeError:
            continue
        except Exception as e:                    # never swallow silently
            fold_errors.append([nm, op, "%s: %s" % (type(e).__name__, e)])
            continue
    return val, shp


_NTYPES = [0]


def _sum(xs):
    """Sum of shapes.  `nt0 + nt1 + ... + nt{k-1}` (the full set of per-type counts)
    is exactly `n` -- the graph concatenates the per-type atom blocks into the full
    atom axis, and its shape algebra has no other way to know that."""
    if _NTYPES[0]:
        idx = []
        ok = True
        for x in xs:
            if isinstance(x, Sym) and x.e.startswith("nt") and x.e[2:].isdigit():
                idx.append(int(x.e[2:]))
            else:
                ok = False
                break
        if ok and sorted(idx) == list(range(_NTYPES[0])):
            return Sym("n")
    r = 0
    for x in xs:
        r = _add(r, x)
    return r


def _plain_slice(ins):
    beg = [int(v) for v in np.asarray(ins[1]).ravel()]
    siz = [int(v) for v in np.asarray(ins[2]).ravel()]
    src = _oarr(ins[0])
    sl = tuple(slice(b, None) if s < 0 else slice(b, b + s) for b, s in zip(beg, siz))
    return src[sl]


def _slice_shape(node, src, val):
    if src is None:
        return None
    if node.op == "Slice":
        beg = val.get(node.inputs[1])
        siz = val.get(node.inputs[2])
        if beg is None or siz is None:
            return None
        beg = [_intify(v) for v in np.asarray(beg).ravel()]
        siz = [_intify(v) for v in np.asarray(siz).ravel()]
        out = []
        for i, d in enumerate(src):
            s = siz[i] if i < len(siz) else -1
            if isinstance(s, Sym):
                out.append(s)
            elif s < 0:
                out.append(d)
            else:
                out.append(s)
        return out
    # StridedSlice
    ins = [val.get(i) for i in node.inputs]
    if any(x is None for x in ins):
        return None
    begins = [_intify(v) for v in np.asarray(ins[1]).ravel()]
    ends = list(np.asarray(ins[2]).ravel())
    strides = [_intify(v) for v in np.asarray(ins[3]).ravel()]
    bm = node.attr.get("begin_mask", 0)
    em = node.attr.get("end_mask", 0)
    nmask = node.attr.get("new_axis_mask", 0)
    smask = node.attr.get("shrink_axis_mask", 0)
    out, d = [], 0
    for i in range(len(begins)):
        if (nmask >> i) & 1:
            out.append(1)
            continue
        if d >= len(src):
            return None
        if (smask >> i) & 1:
            d += 1
            continue
        b = 0 if (bm >> i) & 1 else begins[i]
        e = src[d] if (em >> i) & 1 else ends[i]
        if isinstance(e, Sym):
            out.append(_add(e, -b) if b else e)
            d += 1
            continue
        e = int(e)
        if e < 0:
            e += src[d]
        st = strides[i]
        out.append(_ceil_div(e - b if not isinstance(e, Sym) else e, st))
        d += 1
    out += list(src[d:])
    return out


def _ceil_div(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return -((-a) // b)
    return Sym("ceil((%s)/%s)" % (_lit(a), _lit(b)))


def _matmul_shape(a, b, ta, tb):
    if ta:
        a = a[:-2] + [a[-1], a[-2]]
    if tb:
        b = b[:-2] + [b[-1], b[-2]]
    batch = _broadcast(a[:-2], b[:-2])
    if batch is None:
        return None
    return batch + [a[-2], b[-1]]


def fold_static(g, symtab):
    """Backwards-compatible wrapper: symbolic values only."""
    val, _ = analyze(g, symtab)
    return val


_MULTI = {"ShapeN", "BroadcastGradientArgs", "ConcatOffset"}
TABULATE_FWD = ("TabulateFusion", "TabulateFusionSeA", "TabulateFusionSeT",
                "TabulateFusionSeR", "TabulateFusionSeAtten")
TABULATE_GRAD = tuple(o + "Grad" for o in TABULATE_FWD)

_UNARY = {"Tanh", "Sigmoid", "Neg", "Abs", "Relu", "Exp", "Log", "Sqrt",
          "ZerosLike", "OnesLike"}

_BINARY_EW = {
    "Add": lambda a, b: _b(a, b, lambda x, y: x + y),
    "AddV2": lambda a, b: _b(a, b, lambda x, y: x + y),
    "Sub": lambda a, b: _b(a, b, lambda x, y: x - y),
    "Mul": lambda a, b: _b(a, b, lambda x, y: x * y),
    "RealDiv": lambda a, b: _b(a, b, lambda x, y: x // y
                               if _isint(x) and _isint(y) else x / y),
    "FloorDiv": lambda a, b: _b(a, b, lambda x, y: x // y),
    "FloorMod": lambda a, b: _b(a, b, lambda x, y: x % y),
    "Maximum": lambda a, b: _b(a, b, lambda x, y: max(x, y)
                               if not isinstance(x, Sym) and not isinstance(y, Sym)
                               else None),
    "Minimum": lambda a, b: _b(a, b, lambda x, y: min(x, y)
                               if not isinstance(x, Sym) and not isinstance(y, Sym)
                               else None),
}

_CMP = {
    "GreaterEqual": np.greater_equal,
    "Greater": np.greater,
    "Less": np.less,
    "Equal": np.equal,
    "NotEqual": np.not_equal,
}


def _isint(v):
    return isinstance(v, (int, np.integer, Sym))


def _intify(v):
    """int() that leaves symbolic values alone (a Sym is not an int)."""
    if isinstance(v, Sym):
        return v
    return int(v)


def _nt_full_sum(a):
    """`sum(nt0..nt{k-1})` is exactly `n` -- see `_sum`."""
    a = np.asarray(a)
    if a.dtype != object or not _NTYPES[0]:
        return None
    idx = []
    for x in a.ravel():
        if isinstance(x, Sym) and x.e.startswith("nt") and x.e[2:].isdigit():
            idx.append(int(x.e[2:]))
        else:
            return None
    if sorted(idx) == list(range(_NTYPES[0])):
        return Sym("n")
    return None


def _reduce(a, axes, fn):
    if fn is np.add and len(axes) == 1:
        r = _nt_full_sum(a)
        if r is not None:
            return r
    a = _oarr(a)
    for ax in sorted(axes, reverse=True):
        a = fn.reduce(a, axis=ax, keepdims=False)
    return np.asarray(a, dtype=object)


def _strided_slice(node, ins):
    """Full StridedSlice semantics (begin/end/strides masks + shrink + new axis)."""
    src = _oarr(ins[0])
    begins = [_intify(v) for v in np.asarray(ins[1]).ravel()]
    ends = list(np.asarray(ins[2]).ravel())
    strides = [_intify(v) for v in np.asarray(ins[3]).ravel()]
    bm = node.attr.get("begin_mask", 0)
    em = node.attr.get("end_mask", 0)
    nmask = node.attr.get("new_axis_mask", 0)
    smask = node.attr.get("shrink_axis_mask", 0)
    shp = list(src.shape)
    idx = []
    d = 0
    for i in range(len(begins)):
        if (nmask >> i) & 1:
            idx.append(None)
            continue
        if d >= len(shp):
            return None
        if (smask >> i) & 1:
            b = 0 if (bm >> i) & 1 else begins[i]
            if b < 0:
                b += shp[d]
            idx.append(int(b))
            d += 1
            continue
        b = 0 if (bm >> i) & 1 else begins[i]
        e = ends[i]
        if (em >> i) & 1:
            e = shp[d]
        else:
            if isinstance(e, Sym):
                return None
            e = int(e)
            if e < 0:
                e += shp[d]
        idx.append(slice(b, e, strides[i]))
        d += 1
    for _ in range(d, len(shp)):
        idx.append(slice(None))
    return src[tuple(idx)]
