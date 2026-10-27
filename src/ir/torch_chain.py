#!/usr/bin/env python
"""The full DPCE chain with a PyTorch energy DAG.

    neighbour list -> R -> A -> D -> [ torch energy DAG, fwd+bwd ] -> T -> q -> F

The descriptor stays in CUDA and the fitting net moves to PyTorch.  That split is not
a compromise, it is where the two halves belong: the descriptor is a tabulated
neighbour gather that no framework expresses better than a purpose-written kernel, while
the fitting net is a plain MLP whose structure a user may change, which is exactly what
`torch.nn` is for.  It is also the split DeePMD's own PyTorch backend makes.

Nothing crosses PCIe.  The descriptor buffer and its cotangent are torch tensors, and
their `data_ptr()` values are what the CUDA descriptor module writes into and reads
from, so the two halves share memory rather than copying it.  That is why the torch
tensors are allocated *first* and the module is told about them, rather than the other
way round.

One stream for everything.  The descriptor's kernels and the torch graph have to be
ordered against each other, and two streams that both look correct in isolation return
wrong forces together -- the same trap the all-CUDA chain documents.
"""
import ctypes
import os

import numpy as np
import torch

from ir.paths import GENERIC_LIB_DIR                     # noqa: E402
from ir.torch_backend import TorchEnergyDAG              # noqa: E402


def engine_dtype(lib_dir=None):
    """The compute dtype `libdpce_se_a.so` was built as, as a torch dtype.

    Asked of the library, never configured: the C++ side keys its vector types and every
    buffer size on sizeof(DPCE_FP), so the element size is the one fact that cannot go
    stale, and a caller that needs it before building a chain (to pick the matching AOTI
    artifact, say) can get it here without constructing anything.
    """
    lib_dir = lib_dir or GENERIC_LIB_DIR
    sa = ctypes.CDLL(os.path.join(lib_dir, "libdpce_se_a.so"))
    if not hasattr(sa, "dpce_se_a_elem_size"):
        # A library built before the fp32 engine existed has no accessor at all.  That
        # absence is itself the answer -- every such library is fp64 -- so this reads a
        # fact off the binary rather than assuming one.  (It exists so that an older
        # tree can be used unchanged as the fp64 reference side of a comparison.)
        return torch.float64
    sa.dpce_se_a_elem_size.restype = ctypes.c_int
    sa.dpce_se_a_elem_size.argtypes = []
    n = int(sa.dpce_se_a_elem_size())
    if n not in (4, 8):
        raise RuntimeError("libdpce_se_a.so reports a %d-byte compute dtype" % n)
    return torch.float32 if n == 4 else torch.float64


# One loaded AOTI package per (path, file identity) per process.
#
# `aoti_load_package` loads a CUDA module and allocates its device buffers, and loading
# the same artifact again does not free the previous one -- nor is it recovered when the
# chain that asked for it is dropped.  A process that evaluates repeatedly (a scan, an
# analysis over many frames) reloads the same .pt2 every time, so that leak is
# proportional to the number of evaluations, not to the number of distinct artifacts.
#
# Keyed on the file's identity as well as its path, so an artifact that has been rebuilt
# -- same path, new bytes -- is loaded rather than served from the cache.
_AOTI_LOADED = {}

# One stream per device, shared by every chain in the process.
#
# This used to be `torch.cuda.Stream()` per chain.  A stream of its own is what the
# wiring wants -- the CUDA module is told to run on torch's stream, and that is how the
# descriptor kernels and the fitting net are ordered against each other -- but a *new*
# stream per chain is not: torch's caching allocator cannot hand a block freed on one
# stream to an allocation on another until the two are synchronised, so a process that
# builds chains in a loop keeps reserving new segments while the old ones sit idle.  The
# measured signature was exactly that: reserved growing 76 MiB per iteration while
# allocated grew 8.
#
# The device is part of the key because the stream has to belong to the device the
# buffers are on.
_CHAIN_STREAMS = {}


def chain_stream(device):
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device()
    st = _CHAIN_STREAMS.get(idx)
    if st is None:
        st = torch.cuda.Stream(device=idx)
        _CHAIN_STREAMS[idx] = st
    return st


def load_aoti_shared(path):
    """The AOTI package at `path`, loaded at most once per process.

    Shared between chains because a loaded package is read-only: its runner holds scratch
    buffers, and this engine already runs one Context per process, so the calls that use
    it are sequential by construction.
    """
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    pkg = _AOTI_LOADED.get(key)
    if pkg is None:
        pkg = torch._inductor.aoti_load_package(path)
        _AOTI_LOADED[key] = pkg
    return pkg


class TorchChain(object):
    """Same contract as `ir.chain.DeviceChain`, with the energy DAG in torch."""

    def __init__(self, se_a_bin, tensors_bin, natoms, n_slots, M, axis, ir, tensors,
                 atypes, lib_dir=None, device="cuda", use_graph=True, aoti_path=None,
                 dtype=None):
        self.natoms = int(natoms)
        self.n_slots = int(n_slots)
        self.M = int(M)
        self.axis = int(axis)
        self.device = torch.device(device)
        lib_dir = lib_dir or GENERIC_LIB_DIR
        self._sa = ctypes.CDLL(os.path.join(lib_dir, "libdpce_se_a.so"))
        # The library says which dtype it was built as; nothing here is told.  A
        # descriptor module built with -DDPCE_FP=float writes 4 bytes per element, and a
        # torch buffer of the wrong dtype would be silently reinterpreted rather than
        # rejected -- so the element size is read from the .so and the buffers, the
        # fitting net and the AOTI artifact are all derived from it.  This is the
        # counterpart of the C++ side keying on sizeof(): one fact, one source.
        self.fp_bytes = int(engine_dtype(lib_dir).itemsize)
        self.dtype = torch.float32 if self.fp_bytes == 4 else torch.float64
        if dtype is not None and dtype != self.dtype:
            raise RuntimeError(
                "the descriptor library is %d-byte but dtype=%s was asked for -- the "
                "engine and the fitting net must be one dtype"
                % (self.fp_bytes, dtype))
        self._bind()
        self._hsea = self._sa.dpce_se_a_create(se_a_bin.encode(), tensors_bin.encode(),
                                               self.natoms)
        if not self._hsea:
            raise RuntimeError("se_a create: %s" % self._sa.dpce_se_a_error().decode())
        hs = ctypes.c_void_p(self._hsea)
        self._p_nl = self._sa.dpce_se_a_dnlist(hs)
        self._p_rij = self._sa.dpce_se_a_drij(hs)
        self._p_ct = self._sa.dpce_se_a_dctype(hs)
        self._p_dF = self._sa.dpce_se_a_dF(hs)
        if not self._p_dF:
            raise RuntimeError("se_a forces pointer is NULL")

        # The descriptor and its cotangent belong to torch.  Their storage is what the
        # CUDA module writes and reads, so allocate here and hand over the pointers.
        self.D = torch.zeros(self.natoms, self.M * self.axis, dtype=self.dtype,
                             device=self.device)
        # The descriptor is the differentiation variable: its contents are written by
        # the CUDA descriptor module and read here, and what comes back is dE/dD.
        self.D.requires_grad_(True)
        self.dD = torch.zeros_like(self.D)
        # no "set_desc" call: `dpce_se_a_forward` writes into whatever pointer it is
        # handed, so the descriptor buffer is chosen per call rather than installed.

        # one stream, shared: the CUDA module is told to use torch's
        self.stream = chain_stream(self.device)
        torch.cuda.set_stream(self.stream)
        if self._sa.dpce_se_a_set_stream(
                ctypes.c_void_p(self._hsea),
                ctypes.c_void_p(self.stream.cuda_stream)) != 0:
            raise RuntimeError("set_stream failed")

        self.model = TorchEnergyDAG(ir, tensors, atypes, device=device,
                                    dtype=self.dtype).to(self.device)
        self._e = torch.zeros(1, dtype=self.dtype, device=self.device)
        self._ae = torch.zeros(self.natoms, dtype=self.dtype, device=self.device)
        # the engine writes this buffer, so it is the engine's dtype
        self._V = np.zeros(9, np.float32 if self.fp_bytes == 4 else np.float64)
        self.set_types(atypes)
        self.use_graph = bool(use_graph)
        self._graph = None
        # The AOTInductor package, when one is given, replaces the eager graph.  It is
        # the same arithmetic in Inductor's fused form, so it is what the deployed
        # adapter runs -- the offline checks evaluate through it rather than through a
        # stand-in that only happens to agree.
        self.aoti = None
        self.aoti_path = aoti_path
        if aoti_path:
            self.aoti = load_aoti_shared(aoti_path)

    def close(self):
        """Release the descriptor module's device buffers.

        `dpce_se_a_create` allocates the lookup tables, the neighbour-list scratch and the
        descriptor storage -- 78 MiB for a 2592-atom system.  Nothing freed them: this
        class had no destructor and nothing anywhere called `dpce_se_a_destroy`, so every
        chain a process built kept that memory for the life of the process.  A loop that
        builds one per iteration reached a 15 GiB card's limit in about ninety of them,
        and the symptom was an OOM that looked like it came from somewhere else.

        Measured on the deployment, one DPCE + one eval per iteration, the process's own
        GPU memory: 704, 858, 1012, 1166, ... MiB -- 154 MiB per iteration, of which 78
        is this handle.  The rest was the AOTI package being loaded again each time; see
        `load_aoti_shared`.

        Idempotent, and safe to call from `__del__`.
        """
        h = getattr(self, "_hsea", None)
        sa = getattr(self, "_sa", None)
        self._hsea = None
        if h and sa is not None:
            sa.dpce_se_a_destroy(ctypes.c_void_p(h))

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _bind(self):
        sa = self._sa
        V = ctypes.c_void_p
        sa.dpce_se_a_error.restype = ctypes.c_char_p
        sa.dpce_se_a_create.restype = V
        sa.dpce_se_a_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        sa.dpce_se_a_set_types.restype = ctypes.c_int
        sa.dpce_se_a_set_types.argtypes = [V, V]
        sa.dpce_se_a_set_stream.restype = ctypes.c_int
        sa.dpce_se_a_set_stream.argtypes = [V, V]
        sa.dpce_se_a_nlist_dev.restype = ctypes.c_int
        sa.dpce_se_a_nlist_dev.argtypes = [V, V, V, V]
        sa.dpce_se_a_forward.restype = ctypes.c_int
        sa.dpce_se_a_forward.argtypes = [V, V, V, V, V]
        sa.dpce_se_a_backward_dev.restype = ctypes.c_int
        sa.dpce_se_a_backward_dev.argtypes = [V, V, V, V, V, V, V]
        if hasattr(sa, "dpce_se_a_elem_size"):
            sa.dpce_se_a_elem_size.restype = ctypes.c_int
            sa.dpce_se_a_elem_size.argtypes = []
        for fn in ("dpce_se_a_dnlist", "dpce_se_a_drij", "dpce_se_a_dctype",
                   "dpce_se_a_dF"):
            f = getattr(sa, fn)
            f.restype = V
            f.argtypes = [V]
        # Declared here so `close()` can call it.  It was missing entirely -- see the
        # note there for what that cost.
        sa.dpce_se_a_destroy.argtypes = [V]
        sa.dpce_se_a_destroy.restype = None

    def set_types(self, atypes):
        self._atypes = np.ascontiguousarray(atypes, np.int32)
        if self._atypes.size != self.natoms:
            raise ValueError("atypes has %d entries, expected %d"
                             % (self._atypes.size, self.natoms))
        if self._sa.dpce_se_a_set_types(ctypes.c_void_p(self._hsea),
                                        ctypes.c_void_p(self._atypes.ctypes.data)) != 0:
            raise RuntimeError("set_types failed")

    # -- the torch graph -------------------------------------------------------
    def capture(self):
        """Capture descriptor-DAG-forward-backward into one graph.

        The descriptor buffer is written by the CUDA module and read by the graph, and
        the graph writes the cotangent into a buffer allocated inside its own memory
        pool -- so a replay reads whatever the descriptor module last wrote and leaves
        `self.dD` holding the matching gradient.  Nothing is copied in or out.
        """
        m = self.model
        for _ in range(3):                       # warm-up on a side stream, as required
            m.forward_grad(self.D)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            e, ae, grad = m.forward_grad(self.D)
        torch.cuda.synchronize()
        self._graph = g
        self._g_e, self._g_ae, self._g_grad = e, ae, grad
        return g

    def run_dev(self, d_pos, h_box9, want_forces=True):
        """Coordinates in, forces out -- both on the device, as the OpenMM adapter
        needs.  `d_pos` is a raw device pointer (OpenMM's own position buffer)."""
        hs = ctypes.c_void_p(self._hsea)
        box = np.ascontiguousarray(np.asarray(h_box9, np.float64).reshape(9))
        p = d_pos if isinstance(d_pos, ctypes.c_void_p) else ctypes.c_void_p(d_pos)
        rc = self._sa.dpce_se_a_nlist_dev(hs, p, ctypes.c_void_p(box.ctypes.data),
                                          self._p_ct)
        if rc != 0:
            raise RuntimeError("nlist_dev rc=%d: %s"
                               % (rc, self._sa.dpce_se_a_error().decode()))
        if self._sa.dpce_se_a_forward(hs, self._p_nl, self._p_rij, self._p_ct,
                                      ctypes.c_void_p(self.D.data_ptr())) != 0:
            raise RuntimeError("se_a forward: %s"
                               % self._sa.dpce_se_a_error().decode())
        if self.aoti is not None:
            e, ae, grad = self.aoti(self.D)
            self._g_e, self._g_ae = e, ae
            # Into a buffer of our own, not `self.dD = grad`.  AOTInductor hands back a
            # fresh output allocation on every call, and the descriptor's backward reads
            # dE/dD by address -- against a moving address it produces zeros, while the
            # energy, read back after a synchronise, still looks right.  The C++ runner
            # guards against the same thing (dpce_torch.cpp's `dd_of`); this path did
            # not, and the gap only shows under GPU load.  Ten runs on an idle card were
            # clean; a loaded one failed five for five.
            self.dD.copy_(grad)
        elif self.use_graph:
            if self._graph is None:
                self.capture()
            self._graph.replay()
            self.dD = self._g_grad
        else:
            e, ae, grad = self.model.forward_grad(self.D)
            self._g_e, self._g_ae, self.dD = e, ae, grad
        if self._sa.dpce_se_a_backward_dev(hs, self._p_nl, self._p_rij, self._p_ct,
                                           ctypes.c_void_p(self.dD.data_ptr()),
                                           self._p_dF,
                                           ctypes.c_void_p(self._V.ctypes.data)) != 0:
            raise RuntimeError("se_a backward_dev failed")
        if not want_forces:
            return float(self._g_e), None, None, self._V.reshape(3, 3).copy()
        # Straight into host memory.  The earlier version copied into a `torch.empty`
        # *device* tensor and passed `cudaMemcpyDeviceToHost`, and ignored the return
        # code -- so the copy failed, the tensor kept whatever the caching allocator
        # handed back, and the forces read as zero.  It looked correct often enough to
        # pass ten idle runs and only fell over on a loaded GPU.
        F = np.empty(self.natoms * 3,
                     np.float32 if self.fp_bytes == 4 else np.float64)
        torch.cuda.current_stream().synchronize()
        rt = ctypes.CDLL("libcudart.so")
        rt.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.c_int]
        rt.cudaMemcpy.restype = ctypes.c_int
        rc = rt.cudaMemcpy(ctypes.c_void_p(F.ctypes.data), ctypes.c_void_p(self._p_dF),
                           ctypes.c_size_t(self.natoms * 3 * self.fp_bytes), 2)
        if rc != 0:
            raise RuntimeError("force readback: cudaMemcpy failed (%d)" % rc)
        return (float(self._g_e), None, F.reshape(self.natoms, 3),
                self._V.reshape(3, 3).copy())

    def run_host(self, coords, box9, atypes=None):
        """Host coordinates in, E / per-atom E / F / V out.

        The OpenMM path (`run_dev`) deliberately drops the per-atom energy -- OpenMM has
        no use for it -- so the offline comparisons get their own entry point rather
        than making every caller unpack a field it ignores.
        """
        if atypes is not None:
            self.set_types(atypes)
        p = self.to_dev(np.ascontiguousarray(coords, np.float64))
        e, _, F, V = self.run_dev(p, box9)
        # `coords` itself stays fp64: the neighbour list works in fp64 whatever the
        # engine's compute dtype is (see the note in dpce_se_a.cu).
        ae = (self._g_ae.detach().cpu().numpy().copy()
              if self._g_ae is not None else None)
        return e, ae, F, V

    def device_forces_ptr(self):
        return self._p_dF

    def to_dev(self, arr):
        """A device buffer holding `arr`.  Stands in for OpenMM's own position buffer,
        which the real adapter hands over instead."""
        t = torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float64,
                            device=self.device)
        self._keep = getattr(self, "_keep", [])
        self._keep.append(t)
        return ctypes.c_void_p(t.data_ptr())
