#!/usr/bin/env python
"""The DPCE device-resident evaluation chain.

One call runs the whole model:

    neighbour list -> R -> A -> D -> energy DAG forward
                  -> energy DAG backward -> T -> q -> F/V

Everything large stays on the device.  Per call the only things that cross PCIe are
the coordinates and the box going up (~72 kB for a 2592-atom box) and the results
coming back (E, per-atom energy, F, V -- ~70 kB).  The host-orchestrated chain this
replaces moved ~218 MB per call and was ~4x slower.

Two device pointers are handed between the modules: the descriptor D (se_a writes it
into the energy DAG's input slot) and its cotangent dE/dD (the energy DAG writes it
into se_a's staging buffer).  Neither module needs to know the other's layout beyond
a byte count, which dpce_generic_desc_size() supplies.

Every pointer passed through ctypes is wrapped in c_void_p.  A bare Python int
silently truncates to 32 bits, and the resulting SIGSEGV looks exactly like a kernel
bug -- that trap cost a full debugging session once already.
"""
import ctypes
import os
import time

import numpy as np


def elem_size(sa, ge):
    """The compute dtype the two libraries were built as, in bytes.

    Both are asked, and they must agree: the descriptor writes its result straight into
    the energy DAG's input slot as a raw device pointer, so two different element sizes
    would be reinterpreted rather than rejected.  A library built before the fp32 engine
    existed has no accessor at all -- and every such library is fp64, so the absence is
    read as that rather than defaulted blindly.
    """
    def ask(lib, name, fallback):
        if not hasattr(lib, name):
            return fallback
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = []
        return int(fn())
    a = ask(sa, "dpce_se_a_elem_size", 8)
    b = ask(ge, "dpce_generic_elem_size", 8)
    if a != b:
        raise RuntimeError("the descriptor is %d-byte and the energy DAG is %d-byte -- "
                           "they hand each other raw device pointers, so this cannot "
                           "work" % (a, b))
    if a not in (4, 8):
        raise RuntimeError("the engine reports a %d-byte compute dtype" % a)
    return a


class DeviceChain(object):
    def __init__(self, se_a_bin, plan_bin, tensors_bin, natoms, n_slots, M, axis,
                 lib_dir, atypes=None):
        self.natoms = int(natoms)
        self.n_slots = int(n_slots)
        self.M = int(M)
        self.axis = int(axis)
        self._sa = ctypes.CDLL(os.path.join(lib_dir, "libdpce_se_a.so"))
        self._ge = ctypes.CDLL(os.path.join(lib_dir, "libdpce_generic.so"))
        self._bind()
        # Ask the two libraries what they were built as, rather than being configured.
        # An fp32 descriptor feeding an fp64 energy DAG would be reinterpreted silently
        # rather than rejected, so the two are required to agree here, once.
        self.fp_bytes = elem_size(self._sa, self._ge)
        self.np_dtype = np.float32 if self.fp_bytes == 4 else np.float64
        self._hsea = self._sa.dpce_se_a_create(se_a_bin.encode(), tensors_bin.encode(),
                                               self.natoms)
        self._hgen = self._ge.dpce_generic_create(plan_bin.encode(), tensors_bin.encode())
        if not self._hsea:
            raise RuntimeError("se_a create: %s" % self._sa.dpce_se_a_error().decode())
        if not self._hgen:
            raise RuntimeError("generic create: %s" % self._ge.dpce_generic_error().decode())
        # resolve the cross-module pointers once
        hs, hg = ctypes.c_void_p(self._hsea), ctypes.c_void_p(self._hgen)
        self._p_nl = self._sa.dpce_se_a_dnlist(hs)
        self._p_rij = self._sa.dpce_se_a_drij(hs)
        self._p_ct = self._sa.dpce_se_a_dctype(hs)
        self._p_dd = self._sa.dpce_se_a_ddd(hs)
        self._p_desc = self._ge.dpce_generic_desc_dev(hg)
        self._n_desc = self._ge.dpce_generic_desc_size(hg)
        self._p_dF = self._sa.dpce_se_a_dF(hs)

        # One stream for both modules.  The descriptor module writes D straight into the
        # energy DAG's input slot and the energy DAG writes dE/dD straight into the
        # descriptor's staging buffer, so their kernels have to be ordered against each
        # other.  Each module creates its own stream by default; leaving them separate
        # does not fail loudly, it returns wrong numbers.
        rt = self._cudart()
        st = ctypes.c_void_p()
        if rt.cudaStreamCreateWithFlags(ctypes.byref(st), 1) != 0:   # non-blocking
            raise RuntimeError("could not create the chain's stream")
        self._stream = st
        if (self._sa.dpce_se_a_set_stream(hs, st) != 0
                or self._ge.dpce_generic_set_stream(hg, st) != 0):
            raise RuntimeError("could not install the chain's stream")
        if not self._p_dd or not self._p_desc or not self._p_dF:
            raise RuntimeError("chain pointer is NULL (dd=%s desc=%s forces=%s)"
                               % (self._p_dd, self._p_desc, self._p_dF))
        # desc_size is a count of elements, not of bytes -- it is the argument
        # dpce_generic_backward_dev scales by sizeof(DPCE_FP) internally.
        want = self.natoms * self.M * self.axis
        if self._n_desc != want:
            raise RuntimeError("descriptor slot holds %d elements, expected %d"
                               % (self._n_desc, want))
        self._e = np.zeros(1, self.np_dtype)
        self._ae = np.zeros(self.natoms, self.np_dtype)
        self._F = np.zeros(self.natoms * 3, self.np_dtype)
        # the engine writes this one too, so it follows the engine's dtype as well
        self._V = np.zeros(9, self.np_dtype)
        self._atypes = None
        if atypes is not None:
            self.set_types(atypes)

    def close(self):
        """Release both modules' device buffers.

        The counterpart of TorchChain.close: `dpce_se_a_create` and `dpce_generic_create`
        allocate the descriptor, the lookup tables and the plan's arena, and nothing here
        freed them -- this class had no destructor either.  See that one for the measured
        cost.
        """
        hsea = getattr(self, "_hsea", None)
        hgen = getattr(self, "_hgen", None)
        sa = getattr(self, "_sa", None)
        ge = getattr(self, "_ge", None)
        self._hsea = self._hgen = None
        if hgen and ge is not None:
            ge.dpce_generic_destroy(ctypes.c_void_p(hgen))
        if hsea and sa is not None:
            sa.dpce_se_a_destroy(ctypes.c_void_p(hsea))

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _bind(self):
        sa, ge = self._sa, self._ge
        V = ctypes.c_void_p
        sa.dpce_se_a_destroy.argtypes = [V]
        sa.dpce_se_a_destroy.restype = None
        ge.dpce_generic_destroy.argtypes = [V]
        ge.dpce_generic_destroy.restype = None
        sa.dpce_se_a_error.restype = ctypes.c_char_p
        sa.dpce_se_a_create.restype = V
        sa.dpce_se_a_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        sa.dpce_se_a_nlist.restype = ctypes.c_int
        sa.dpce_se_a_nlist.argtypes = [V, V, V, V]
        sa.dpce_se_a_nlist_dev.restype = ctypes.c_int
        sa.dpce_se_a_nlist_dev.argtypes = [V, V, V, V]
        sa.dpce_se_a_set_types.restype = ctypes.c_int
        sa.dpce_se_a_set_types.argtypes = [V, V]
        sa.dpce_se_a_set_stream.restype = ctypes.c_int
        sa.dpce_se_a_set_stream.argtypes = [V, V]
        ge.dpce_generic_set_stream.restype = ctypes.c_int
        ge.dpce_generic_set_stream.argtypes = [V, V]
        sa.dpce_se_a_backward_dev.restype = ctypes.c_int
        sa.dpce_se_a_backward_dev.argtypes = [V, V, V, V, V, V, V]
        sa.dpce_se_a_forward.restype = ctypes.c_int
        sa.dpce_se_a_forward.argtypes = [V, V, V, V, V]
        sa.dpce_se_a_backward.restype = ctypes.c_int
        sa.dpce_se_a_backward.argtypes = [V, V, V, V, V, V, V]
        sa.dpce_se_a_dump_nlist.restype = ctypes.c_int
        sa.dpce_se_a_dump_nlist.argtypes = [V, V]
        sa.dpce_se_a_dump_rij.restype = ctypes.c_int
        sa.dpce_se_a_dump_rij.argtypes = [V, V]
        sa.dpce_se_a_dump_ovf.restype = ctypes.c_int
        sa.dpce_se_a_dump_ovf.argtypes = [V, V]
        if hasattr(sa, "dpce_se_a_elem_size"):
            sa.dpce_se_a_elem_size.restype = ctypes.c_int
            sa.dpce_se_a_elem_size.argtypes = []
        for fn in ("dpce_se_a_dnlist", "dpce_se_a_drij", "dpce_se_a_dctype",
                   "dpce_se_a_ddd", "dpce_se_a_dwovf", "dpce_se_a_dF"):
            f = getattr(sa, fn)
            f.restype = V
            f.argtypes = [V]
        ge.dpce_generic_error.restype = ctypes.c_char_p
        ge.dpce_generic_create.restype = V
        ge.dpce_generic_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        ge.dpce_generic_forward.restype = ctypes.c_int
        ge.dpce_generic_forward.argtypes = [V, V, V, V, V]
        ge.dpce_generic_backward_dev.restype = ctypes.c_int
        ge.dpce_generic_backward_dev.argtypes = [V, V, ctypes.c_long]
        ge.dpce_generic_desc_dev.restype = V
        ge.dpce_generic_desc_dev.argtypes = [V]
        ge.dpce_generic_desc_size.restype = ctypes.c_long
        ge.dpce_generic_desc_size.argtypes = [V]
        if hasattr(ge, "dpce_generic_elem_size"):
            ge.dpce_generic_elem_size.restype = ctypes.c_int
            ge.dpce_generic_elem_size.argtypes = []

    # -- inputs ---------------------------------------------------------------
    def set_types(self, atypes):
        """The per-atom type array.  It does not change during a run, so it is staged
        once and reused; dpce_se_a_nlist uploads it on every call regardless."""
        self._atypes = np.ascontiguousarray(atypes, np.int32)
        if self._atypes.size != self.natoms:
            raise ValueError("atypes has %d entries, expected %d"
                             % (self._atypes.size, self.natoms))
        # The device-position neighbour list reads the types from the module's own
        # array and skips the upload when handed that same pointer, so they have to be
        # placed there once.  Types never change during a run.
        if self._sa.dpce_se_a_set_types(ctypes.c_void_p(self._hsea),
                                        ctypes.c_void_p(self._atypes.ctypes.data)) != 0:
            raise RuntimeError("set_types: %s" % self._sa.dpce_se_a_error().decode())
        return self._atypes

    # -- the chain ------------------------------------------------------------
    def run(self, coords, box9, atypes=None):
        """coords: (natoms, 3) float64.  box9: 9 float64, row-major, rows are lattice
        vectors.  Returns (energy, per_atom_energy, forces(natoms,3), virial(3,3))."""
        if atypes is not None:
            self.set_types(atypes)
        if self._atypes is None:
            raise RuntimeError("no atom types staged")
        pos = np.ascontiguousarray(coords, np.float64)
        box = np.ascontiguousarray(np.asarray(box9, np.float64).reshape(9))
        hs, hg = ctypes.c_void_p(self._hsea), ctypes.c_void_p(self._hgen)
        rc = self._sa.dpce_se_a_nlist(hs, ctypes.c_void_p(pos.ctypes.data),
                                      ctypes.c_void_p(box.ctypes.data),
                                      ctypes.c_void_p(self._atypes.ctypes.data))
        if rc != 0:
            raise RuntimeError("nlist rc=%d: %s" % (rc, self._sa.dpce_se_a_error().decode()))
        if self._sa.dpce_se_a_forward(hs, self._p_nl, self._p_rij, self._p_ct,
                                      self._p_desc) != 0:
            raise RuntimeError("se_a forward: %s" % self._sa.dpce_se_a_error().decode())
        if self._ge.dpce_generic_forward(hg, self._p_desc, self._p_ct,
                                         ctypes.c_void_p(self._e.ctypes.data),
                                         ctypes.c_void_p(self._ae.ctypes.data)) != 0:
            raise RuntimeError("energy forward: %s" % self._ge.dpce_generic_error().decode())
        if self._ge.dpce_generic_backward_dev(hg, self._p_dd, self._n_desc) != 0:
            raise RuntimeError("energy backward: %s" % self._ge.dpce_generic_error().decode())
        if self._sa.dpce_se_a_backward(hs, self._p_nl, self._p_rij, self._p_ct, self._p_dd,
                                       ctypes.c_void_p(self._F.ctypes.data),
                                       ctypes.c_void_p(self._V.ctypes.data)) != 0:
            raise RuntimeError("se_a backward: %s" % self._sa.dpce_se_a_error().decode())
        return (float(self._e[0]), self._ae,
                self._F.reshape(self.natoms, 3).copy(), self._V.reshape(3, 3).copy())

    __call__ = run

    # -- the OpenMM adapter's path --------------------------------------------
    def run_dev(self, d_pos, h_box9, atypes=None, want_forces=True,
                want_virial=True):
        """Same chain, but the coordinates arrive and the forces leave on the device.

        This is what the OpenMM adapter needs: OpenMM keeps positions in its own
        device buffer and wants the forces in its own fixed-point buffer, so the host
        round trip the plain run() does is pure loss (~0.85 ms/step, measured on the
        stock plugin).  Both paths share every kernel below the neighbour list, so the
        numbers must agree exactly -- tools/verify_dev_path.py checks that.
        """
        if atypes is not None:
            self.set_types(atypes)
        if self._atypes is None:
            raise RuntimeError("no atom types staged")
        box = np.ascontiguousarray(np.asarray(h_box9, np.float64).reshape(9))
        hs, hg = ctypes.c_void_p(self._hsea), ctypes.c_void_p(self._hgen)
        p = d_pos if isinstance(d_pos, ctypes.c_void_p) else ctypes.c_void_p(d_pos)
        rc = self._sa.dpce_se_a_nlist_dev(hs, p, ctypes.c_void_p(box.ctypes.data),
                                          self._p_ct)
        if rc != 0:
            raise RuntimeError("nlist_dev rc=%d: %s"
                               % (rc, self._sa.dpce_se_a_error().decode()))
        if self._sa.dpce_se_a_forward(hs, self._p_nl, self._p_rij, self._p_ct,
                                      self._p_desc) != 0:
            raise RuntimeError("se_a forward: %s" % self._sa.dpce_se_a_error().decode())
        if self._ge.dpce_generic_forward(hg, self._p_desc, self._p_ct,
                                         ctypes.c_void_p(self._e.ctypes.data),
                                         ctypes.c_void_p(self._ae.ctypes.data)) != 0:
            raise RuntimeError("energy forward: %s" % self._ge.dpce_generic_error().decode())
        if self._ge.dpce_generic_backward_dev(hg, self._p_dd, self._n_desc) != 0:
            raise RuntimeError("energy backward: %s" % self._ge.dpce_generic_error().decode())
        # `want_virial` exists to measure the production configuration.  The OpenMM
        # adapter passes NULL here -- OpenMM derives its own virial from the forces --
        # and the module skips the virial reduction entirely when it does.  Profiling
        # with a virial requested measures a strictly heavier chain than the one that
        # ships.
        if self._sa.dpce_se_a_backward_dev(hs, self._p_nl, self._p_rij, self._p_ct,
                                           self._p_dd, self._p_dF,
                                           ctypes.c_void_p(self._V.ctypes.data)
                                           if want_virial else None) != 0:
            raise RuntimeError("se_a backward: %s" % self._sa.dpce_se_a_error().decode())
        if not want_forces:
            return float(self._e[0]), None, None, self._V.reshape(3, 3).copy()
        # cudaMemcpy, not memmove: d_F is a *device* address, and reading it with a
        # host memcpy is an immediate segfault rather than a wrong number.
        self.from_device(self._p_dF, self._F)
        return (float(self._e[0]), self._ae,
                self._F.reshape(self.natoms, 3).copy(), self._V.reshape(3, 3).copy())

    def device_forces_ptr(self):
        return self._p_dF

    def from_device(self, ptr, arr):
        """Copy a device buffer into a numpy array.  memmove would read device memory
        from the host, which faults instead of returning the wrong values."""
        rt = self._cudart()
        n = int(np.ascontiguousarray(arr).nbytes)
        rc = rt.cudaMemcpy(ctypes.c_void_p(arr.ctypes.data), ctypes.c_void_p(ptr),
                           ctypes.c_size_t(n), 2)      # cudaMemcpyDeviceToHost
        if rc != 0:
            raise RuntimeError("cudaMemcpy D2H failed (%d)" % rc)
        return arr

    def to_device(self, arr):
        """Copy a numpy array into a fresh device buffer and return its pointer.

        Only for tests and for standing in for OpenMM's own position buffer; the
        adapter hands over a pointer it already owns.
        """
        rt = self._cudart()
        a = np.ascontiguousarray(arr)
        p = ctypes.c_void_p()
        rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(a.nbytes))
        rt.cudaMemcpy(p, ctypes.c_void_p(a.ctypes.data), ctypes.c_size_t(a.nbytes),
                      4)  # cudaMemcpyHostToDevice
        self._keep_dev = getattr(self, "_keep_dev", [])
        self._keep_dev.append((p, a))
        return p

    # -- stage attribution ----------------------------------------------------
    _STAGES = ("nlist", "se_a forward", "energy forward", "energy backward",
               "se_a backward")

    def _cudart(self):
        if getattr(self, "_rt", None) is None:
            rt = ctypes.CDLL("libcudart.so")
            rt.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            rt.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            rt.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float),
                                                ctypes.c_void_p, ctypes.c_void_p]
            rt.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
            rt.cudaEventDestroy.argtypes = [ctypes.c_void_p]
            rt.cudaDeviceSynchronize.restype = ctypes.c_int
            rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            rt.cudaMalloc.restype = ctypes.c_int
            rt.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.c_size_t, ctypes.c_int]
            rt.cudaMemcpy.restype = ctypes.c_int
            rt.cudaFree.argtypes = [ctypes.c_void_p]
            rt.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                                     ctypes.c_uint]
            rt.cudaStreamCreateWithFlags.restype = ctypes.c_int
            self._rt = rt
        return self._rt

    def _sync(self):
        self._cudart().cudaDeviceSynchronize()

    # the five stages, as separate callables, so a profiler can bracket them
    def _stage_fns(self):
        hs, hg = ctypes.c_void_p(self._hsea), ctypes.c_void_p(self._hgen)

        def nlist():
            if self._sa.dpce_se_a_nlist(hs, self._pos_p, self._box_p,
                                        self._atypes_p) != 0:
                raise RuntimeError("nlist")

        def fwd():
            self._sa.dpce_se_a_forward(hs, self._p_nl, self._p_rij, self._p_ct,
                                       self._p_desc)

        def genfwd():
            self._ge.dpce_generic_forward(hg, self._p_desc, self._p_ct, self._e_p,
                                          self._ae_p)

        def genbwd():
            self._ge.dpce_generic_backward_dev(hg, self._p_dd, self._n_desc)

        def seabwd():
            self._sa.dpce_se_a_backward(hs, self._p_nl, self._p_rij, self._p_ct,
                                        self._p_dd, self._F_p, self._V_p)
        return [nlist, fwd, genfwd, genbwd, seabwd]

    def profile(self, coords, box9, n=200, warm=100, atypes=None):
        """Per-stage GPU milliseconds, from CUDA events recorded on the stream.

        Timing cumulative prefixes from the host and differencing them needs a device
        synchronize at every boundary.  That drains the pipeline at each stage edge --
        a structure the production chain never has -- and makes the result depend on
        how the run drifted; the first attempt at this produced a *negative* stage
        cost.  Events ride along the stream instead and measure each stage where it
        actually runs.

        Two full-chain timings bracket the measurement so drift is visible rather than
        silently folded into the stage numbers.
        """
        if atypes is not None:
            self.set_types(atypes)
        if self._atypes is None:
            raise RuntimeError("no atom types staged")
        self._pos_p = ctypes.c_void_p(np.ascontiguousarray(coords, np.float64).ctypes.data)
        self._box_p = ctypes.c_void_p(
            np.ascontiguousarray(np.asarray(box9, np.float64).reshape(9)).ctypes.data)
        self._atypes_p = ctypes.c_void_p(self._atypes.ctypes.data)
        self._e_p = ctypes.c_void_p(self._e.ctypes.data)
        self._ae_p = ctypes.c_void_p(self._ae.ctypes.data)
        self._F_p = ctypes.c_void_p(self._F.ctypes.data)
        self._V_p = ctypes.c_void_p(self._V.ctypes.data)
        # keep the arrays alive for the duration: the pointers above are raw
        self._keep = (coords, box9)
        fns = self._stage_fns()

        def full():
            for f in fns:
                f()

        for _ in range(warm):
            full()
        before = self._host_time(full, n)
        rt = self._cudart()
        ev = [ctypes.c_void_p() for _ in range(len(fns) + 1)]
        for e in ev:
            rt.cudaEventCreate(ctypes.byref(e))
        acc = [0.0] * len(fns)
        ms = ctypes.c_float(0.0)
        for _ in range(n):
            rt.cudaEventRecord(ev[0], self._stream)
            for k, f in enumerate(fns):
                f()
                rt.cudaEventRecord(ev[k + 1], self._stream)
            rt.cudaEventSynchronize(ev[-1])
            for k in range(len(fns)):
                rt.cudaEventElapsedTime(ctypes.byref(ms), ev[k], ev[k + 1])
                acc[k] += ms.value
        for e in ev:
            rt.cudaEventDestroy(e)
        after = self._host_time(full, n)
        return [a / n for a in acc], before, after

    @staticmethod
    def _host_time(fn, n):
        fn()                                   # one call outside the timed region
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t0) / n * 1e3

    # -- verification only ----------------------------------------------------
    def dump_nlist(self):
        out = np.zeros(self.natoms * self.n_slots, np.int32)
        self._sa.dpce_se_a_dump_nlist(ctypes.c_void_p(self._hsea),
                                      ctypes.c_void_p(out.ctypes.data))
        return out.reshape(self.natoms, self.n_slots)

    def dump_rij(self):
        out = np.zeros(self.natoms * self.n_slots * 3, self.np_dtype)
        self._sa.dpce_se_a_dump_rij(ctypes.c_void_p(self._hsea),
                                    ctypes.c_void_p(out.ctypes.data))
        return out.reshape(self.natoms, self.n_slots, 3)

    def nlist_overflow(self):
        """1 if any centre exceeded the shared-memory candidate capacity.  This means
        the neighbour list is silently truncated, so it is a hard failure, not a
        warning: the descriptor would quietly see the wrong neighbours."""
        out = np.zeros(1, np.int32)
        self._sa.dpce_se_a_dump_ovf(ctypes.c_void_p(self._hsea),
                                    ctypes.c_void_p(out.ctypes.data))
        return int(out[0])
