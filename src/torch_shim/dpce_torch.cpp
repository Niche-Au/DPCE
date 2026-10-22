// libdpce_torch.so -- the PyTorch fitting net behind a C ABI.
//
// The OpenMM adapter is C++ and cannot host a Python interpreter, so the torch fitting
// net has to arrive as an artifact.  `tools/export_torchscript.py` traces the IR module
// (forward *and* backward -- the VJP is explicit, so it traces) into a TorchScript file,
// and this shim loads it with libtorch and exposes exactly the two things the adapter
// needs: "run the fitting net on this descriptor buffer" and "where is dE/dD".
//
// Three details carry the whole design:
//
//   * The descriptor is NOT copied.  `torch::from_blob` wraps the adapter's own device
//     buffer, so the descriptor the CUDA module just wrote is the tensor the fitting net
//     reads.  The only thing that crosses PCIe per step is the 8-byte energy.
//
//   * The gradient is NOT copied either.  The traced graph allocates dE/dD in its own
//     arena and returns a tensor; the adapter is handed that tensor's `data_ptr()` and
//     passes it straight to the descriptor's backward.  The pointer is checked for
//     stability across calls, because a caching allocator is deterministic in practice
//     but that is not a guarantee -- if it ever moves, the shim falls back to copying
//     into a buffer it owns rather than handing the adapter a stale address.
//
//   * One stream.  OpenMM's stream is adopted as torch's current stream, so the
//     descriptor kernels and the fitting net are ordered against each other by
//     construction.  Two streams that each look correct in isolation return wrong
//     forces together; that trap is documented in the all-CUDA chain and it applies
//     here unchanged.
#include <torch/script.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

// Two artifacts, one interface.
//
//   .pt     TorchScript, traced.  Replays the eager kernel sequence.
//   .pt2    AOTInductor, compiled.  Inductor fused the elementwise chains into the
//           GEMM epilogues and emitted its own kernels -- Triton-generated for the
//           pointwise parts -- which is the whole reason to prefer it.
//
// The choice is made from the file extension rather than a flag, because the caller
// already has to know which artifact it exported and a second place to get it wrong
// buys nothing.
struct TorchDag {
    torch::jit::Module mod;
    std::unique_ptr<torch::inductor::AOTIModelPackageLoader> aoti;
    bool is_aoti = false;
    int natoms = 0;
    int ndesc = 0;
    // The dtype the artifact was exported at, told to us by the caller rather than
    // inferred.  The descriptor module has the same setting, and the caller is the one
    // that links both, so it is the only place that cannot get it wrong.  Guessing from
    // the artifact's parameters would work for TorchScript and not for an AOTI package,
    // and a mismatch here is silent: the buffer is wrapped at the wrong width and the
    // fitting net reads garbage.
    torch::ScalarType dt = torch::kFloat64;
    size_t esz = 8;                  // sizeof that dtype, for the copies
    torch::Tensor D;                 // view over the caller's descriptor buffer
    torch::Tensor e, ae, g;
    torch::Tensor dd_buf;            // fallback destination when the arena moves
    double* dd_ptr = nullptr;
    bool stable = true;
    bool first = true;
    bool captured = false;
    bool checked = false;      // artifact dtype verified once
    bool warned_unstable = false;
    cudaStream_t st = nullptr;
};

char g_err[1024];

// Where dE/dD currently lives.  After the first call the pointer is checked every time,
// so a moved arena degrades to a copy instead of to wrong forces.
const double* dd_of(TorchDag* h, cudaStream_t st) {
    void* p = h->dt == torch::kFloat32 ? (void*)h->g.data_ptr<float>()
                                       : (void*)h->g.data_ptr<double>();
    if (h->first) {
        h->dd_ptr = (double*)p;
        h->first = false;
    } else if (p != h->dd_ptr) {
        h->stable = false;
    }
    if (h->stable) return (const double*)p;
    // The arena moving is not an error -- the copy below keeps the forces correct --
    // but it is a silent 33 MB-per-step cost that only exists because the allocator
    // happened to move, so say it once.  An unremarked fallback is how a 1.2x
    // regression hides.
    if (!h->warned_unstable) {
        h->warned_unstable = true;
        fprintf(stderr, "[dpce-torch] dE/dD arena moved; falling back to a device "
                        "copy per call (%.1f MB/step).",
                (double)h->natoms * h->ndesc * h->esz / 1e6);
        fflush(stderr);
    }
    if (!h->dd_buf.defined()) {
        h->dd_buf = torch::empty({(long)h->natoms * h->ndesc},
                                 torch::TensorOptions().dtype(h->dt)
                                     .device(torch::kCUDA));
    }
    cudaMemcpyAsync(h->dd_buf.data_ptr(), p,
                    (size_t)h->natoms * h->ndesc * h->esz, cudaMemcpyDeviceToDevice, st);
    return (const double*)h->dd_buf.data_ptr();
}

}  // namespace

extern "C" {

// Bring torch's CUDA layer up, and do it early.
//
// An AOTInductor package creates its device buffers when it is loaded, and if torch has
// not been brought up first those buffers are unusable: the first force evaluation dies
// with a bare "invalid resource handle" that names neither torch nor the step that
// needed it.  Which calls are needed was measured rather than assumed --
// `torch.cuda.init()` alone is not enough, the default *stream* has to be materialised
// too, which is exactly this pair.
//
// The timing matters as much as the calls.  Doing it from `dpce_torch_create` -- i.e.
// from the kernel's initialize(), while OpenMM is already building its Context -- was
// tried and does not work: the binding does not stick.  The adapter therefore calls this
// from `registerKernelFactories`, which runs at loadPluginLibrary time, before any
// Context exists.  That is the earliest point this library controls.
//
// Returns 1 if CUDA was brought up, 0 if there is none (in which case the caller carries
// on and the failure, if any, surfaces where it always did).
int dpce_torch_preinit_cuda(void) {
    try {
        if (!at::cuda::is_available()) return 0;
        // The same two things `torch.cuda.init()` and `torch.cuda.current_stream()` do.
        // `lazyInitDevice` rather than `lazyInitCUDA`: the latter still works but is
        // deprecated in torch 2.13 and prints a warning into every caller's log.
        at::globalContext().lazyInitDevice(at::kCUDA);
        (void)at::cuda::getCurrentCUDAStream();
        return 1;
    } catch (const std::exception&) {
        return 0;
    }
}

void* dpce_torch_create(const char* script_path, int natoms, int ndesc, int elem_size) {
    TorchDag* h = new TorchDag();
    h->natoms = natoms;
    h->ndesc = ndesc;
    // elem_size comes from the descriptor module (dpce_se_a_elem_size), so the artifact
    // and the buffer it reads can never disagree about width.
    h->dt = (elem_size == 4) ? torch::kFloat32 : torch::kFloat64;
    h->esz = (elem_size == 4) ? 4 : 8;
    const std::string path(script_path);
    const bool aoti = path.size() > 4 && path.compare(path.size() - 4, 4, ".pt2") == 0;

    // NOTE: an AOTI package loaded before torch's CUDA layer has been brought up produces
    // buffers that fail on first use with a bare "invalid resource handle".  Initialising
    // it from here was tried and measured insufficient (c10::cuda::device_count and
    // at::cuda::getCurrentCUDAStream both, at this point in the sequence) -- by the time
    // this runs, OpenMM is already building its Context, and the binding does not stick.
    // The initialisation that works is done by the Python entry point, before the engine
    // library is loaded at all; see `dpce/__init__.py::_load_adapter`.
    try {
        if (aoti) {
            h->aoti.reset(new torch::inductor::AOTIModelPackageLoader(path));
            h->is_aoti = true;
        } else {
            h->mod = torch::jit::load(path);
            h->mod.eval();
        }
    } catch (const std::exception& ex) {
        snprintf(g_err, sizeof(g_err), "torch load (%s): %s",
                 aoti ? "aoti" : "torchscript", ex.what());
        delete h;
        return nullptr;
    }
    return h;
}

void dpce_torch_destroy(void* p) { delete (TorchDag*)p; }

const char* dpce_torch_error(void) { return g_err; }

int dpce_torch_set_stream(void* p, void* stream) {
    TorchDag* h = (TorchDag*)p;
    h->st = (cudaStream_t)stream;
    // A NULL stream is the legacy default stream, which is what OpenMM passes when it
    // has none of its own -- adopt whatever torch is already on rather than inventing an
    // external stream object for it.
    if (h->st) {
        at::cuda::setCurrentCUDAStream(
            at::cuda::getStreamFromExternal(h->st, c10::cuda::current_device()));
    }
    return 0;
}

// Run the fitting net over `d_D` (the adapter's descriptor buffer, device-resident).
// Writes the energy to `h_energy` if it is non-NULL.  Returns the device pointer to
// dE/dD, or NULL on failure.
// The artifact's own dtype has to match the width the descriptor writes at, and nothing
// upstream can guarantee that: the caller says "the engine is 4 bytes" and the artifact
// says what it says.  A mismatch is silent everywhere else -- from_blob wraps the buffer
// at the wrong width and the fitting net reads plausible garbage -- so it is caught here,
// at the first forward, and turned into an error naming both widths.
//
// Checked on the OUTPUT rather than on the parameters because an AOTI package does not
// expose its parameters, and the output is what has to line up anyway.
static bool check_artifact_dtype(TorchDag* h) {
    if (h->checked) return g_err[0] == '\0';
    h->checked = true;
    const torch::ScalarType got = h->g.scalar_type();
    if (got != h->dt) {
        snprintf(g_err, sizeof(g_err),
                 "artifact dtype is %s but the descriptor is %d bytes per element "
                 "(expected %s) -- re-export the fitting net with the same DPCE_FP as "
                 "the engine was built with",
                 got == torch::kFloat32 ? "float32" : "float64", (int)h->esz,
                 h->dt == torch::kFloat32 ? "float32" : "float64");
        return false;
    }
    return true;
}

const double* dpce_torch_forward_dev(void* p, double* d_D, double* h_energy) {
    TorchDag* h = (TorchDag*)p;
    try {
        // Drop the previous call's outputs *before* running.  Holding them across the
        // call is what makes the caching allocator hand out a fresh block every time --
        // the old gradient is still referenced while the new one is being allocated --
        // and a moving address would force a 33 MB copy per step to keep the adapter's
        // pointer valid.
        h->e = torch::Tensor();
        h->ae = torch::Tensor();
        h->g = torch::Tensor();
        // Wrap, do not copy: the descriptor is already on the device and already in the
        // layout the fitting net expects.
        h->D = torch::from_blob(d_D, {h->natoms, h->ndesc},
                                torch::TensorOptions().dtype(h->dt)
                                    .device(torch::kCUDA));
        if (h->is_aoti) {
            // The stream is handed to the runner so the compiled kernels are ordered
            // against the descriptor module's, exactly as the TorchScript path is by
            // adopting OpenMM's stream as torch's current one.
            std::vector<at::Tensor> out = h->aoti->run({h->D}, (void*)h->st);
                h->e = out[0];
            h->ae = out[1];
            h->g = out[2];
            if (!check_artifact_dtype(h)) return nullptr;
        } else {
            std::vector<torch::jit::IValue> in{h->D};
            auto out = h->mod.forward(in).toTuple();
            h->e = out->elements()[0].toTensor();
            h->ae = out->elements()[1].toTensor();
            h->g = out->elements()[2].toTensor();
            if (!check_artifact_dtype(h)) return nullptr;
        }
    } catch (const std::exception& ex) {
        snprintf(g_err, sizeof(g_err), "torch forward: %s", ex.what());
        return nullptr;
    }
    const double* dd = dd_of(h, h->st);
    if (h_energy) {
        // The adapter wants the scalar on the host to hand back to OpenMM.  The artifact
        // is fp32 half the time, so the copy is done at the artifact's width and widened
        // here -- reading 8 bytes out of a 4-byte scalar would take the neighbouring
        // arena bytes with it.  The sync is the same budget the all-CUDA path works to:
        // its forward ends in a device synchronize too.
        if (h->dt == torch::kFloat32) {
            float ef = 0.f;
            if (cudaMemcpyAsync(&ef, h->e.data_ptr<float>(), 4,
                                cudaMemcpyDeviceToHost, h->st) != cudaSuccess) {
                snprintf(g_err, sizeof(g_err), "energy D2H failed");
                return nullptr;
            }
            if (h->st) cudaStreamSynchronize(h->st);
            else cudaDeviceSynchronize();
            *h_energy = (double)ef;
        } else {
            if (cudaMemcpyAsync(h_energy, h->e.data_ptr<double>(), 8,
                                cudaMemcpyDeviceToHost, h->st) != cudaSuccess) {
                snprintf(g_err, sizeof(g_err), "energy D2H failed");
                return nullptr;
            }
            if (h->st) cudaStreamSynchronize(h->st);
            else cudaDeviceSynchronize();
        }
    }
    return dd;
}

// Exposed so the adapter can report it once, and so a test can assert it.
int dpce_torch_grad_is_stable(void* p) { return ((TorchDag*)p)->stable ? 1 : 0; }

// What width this artifact actually is, as opposed to what it was told to expect.  The
// adapter compares this against dpce_se_a_elem_size() and dpce_generic_elem_size() at
// startup, so a mismatch is reported once, by name, instead of surfacing as wrong forces.
int dpce_torch_artifact_elem_size(void* p) {
    TorchDag* h = (TorchDag*)p;
    return h->dt == torch::kFloat32 ? 4 : 8;
}

}  // extern "C"
