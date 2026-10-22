// Override the stock OpenMMDeepmdPlugin force kernel with the IR chain.
//
// This is the v1.4 adapter (adapters/openmm/src/dpce_om_override.cpp) with the engine
// swapped and nothing else changed.  Everything that makes the comparison fair is kept
// verbatim: the type grouping, the engine->GPU atom maps and their reorder listener,
// the unit coefficients, the lambda handling, the device glue.  Only two things differ:
//
//   * initialize() builds the IR chain (descriptor module + energy-DAG module) from the
//     plan directory instead of calling dpce_create();
//   * execute() runs the chain's five stages instead of dpce_eval_device().
//
// One thing needs care that the v1.4 engine handled internally.  dpce_create was handed
// OpenMM's CUDA context AND its stream, so every engine kernel ran on OpenMM's stream
// and ordering was free.  The IR modules create their own stream by default, so the
// adapter hands them OpenMM's instead (dpce_*_set_stream) -- one stream, in order, and
// no implicit barrier from the legacy default stream dragging on every launch.

// Two libraries come out of this one source.  By default it links the stock
// OpenMMDeepmdPlugin and re-registers its kernel under the plugin's own name -- an
// override, which is how an existing script switches engines by adding one line.
// Built with -DDPCE_STANDALONE it uses this package's own Force instead and registers
// under its own name, so nothing from the stock plugin is loaded -- and therefore
// nothing from the TensorFlow runtime, which the stock plugin drags in (127 shared
// libraries, libtensorflow_cc among them).
//
// The kernel body below is identical in both builds; only the types it names differ.
// That is deliberate: two copies of the engine would drift, and an engine that differs
// between the two entry points is worse than either.
#ifdef DPCE_STANDALONE
#include "dpce_om_force.h"
typedef DpcePlugin::DpceForce ForceType;
typedef DpcePlugin::CalcDpceForceKernel KernelBase;
#else
#include "DeepmdKernels.h"
#include "DeepmdForce.h"
typedef DeepmdPlugin::DeepmdForce ForceType;
typedef DeepmdPlugin::CalcDeepmdForceKernel KernelBase;
#endif

#include "openmm/Context.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include "openmm/cuda/CudaArray.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/cuda/CudaPlatform.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/KernelFactory.h"

// the v1.4 engine's ABI, for the models its fast path was compiled for
// The v1.4 hand-written engine is a separate, older version of this project, and this
// package is the generic one.  Its fast path is compiled out unless a v1.4 tree is
// present at build time (DPCE_HAVE_V14), so the generic package has no link-time
// dependency on a tree it does not ship.  With it off, the planner's `v1.4` verdict is
// ignored and every model runs the chain -- which is the point of the generic version.
#ifdef DPCE_HAVE_V14
#include "dpce.h"
#else
#define DPCE_NO_V14_FASTPATH 1
#endif

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>      // scanning the standard-named products directory
#include <sys/stat.h>    // checking that DPCE_PLAN names a directory that exists
#include <map>
#include <memory>
#include <string>
#include <vector>

// device-side glue, compiled separately by nvcc into the same .so
extern "C" void dpce_om_launch_posq_to_engine(const void* posq, const void* corr,
                                              const int* perm, double* out,
                                              double coord_coeff, int natoms, cudaStream_t st);
// eng_f is the engine's own force buffer; elem_size (4 or 8) says how to read it, and
// comes from dpce_se_a_elem_size() rather than from an assumption here.
extern "C" void dpce_om_launch_forces_to_om(const void* eng_f, const int* orig,
                                            const int* atom_index_inv, void* force_buffers,
                                            int padded_num_atoms, double force_coeff,
                                            double lambda, int natoms, int elem_size,
                                            cudaStream_t st);
extern "C" void dpce_om_launch_invert(const int* atom_index, int* inv, int natoms,
                                      cudaStream_t st);

// the IR chain, from src/generic
extern "C" void* dpce_se_a_create(const char* se_a_path, const char* tensors_path, int natoms);
extern "C" void dpce_se_a_destroy(void* h);
// Which dtype the descriptor module was built as: 4 = float32, 8 = float64.  The
// fitting-net artifact and the force buffer both have to be read at this width, and
// asking the module is the only way to know that cannot drift out of sync with it.
extern "C" int dpce_se_a_elem_size(void);
extern "C" int dpce_se_a_set_types(void* h, const int* h_types);
extern "C" int dpce_se_a_set_stream(void* h, void* stream);
extern "C" int dpce_se_a_nlist_dev(void* h, const double* d_pos, const double* h_box,
                                   const int* d_types);
extern "C" int dpce_se_a_forward(void* h, const int* d_nlist, const double* d_rij,
                                 const int* d_ctype, double* d_D);
extern "C" int dpce_se_a_backward_dev(void* h, const int* d_nlist, const double* d_rij,
                                      const int* d_ctype, const double* d_dE_dD,
                                      double* d_F, double* h_V);
extern "C" void* dpce_se_a_dnlist(void* h);
extern "C" void* dpce_se_a_drij(void* h);
extern "C" void* dpce_se_a_dctype(void* h);
extern "C" void* dpce_se_a_ddd(void* h);
extern "C" void* dpce_se_a_dF(void* h);
extern "C" void* dpce_se_a_dwovf(void* h);   // shared-memory candidate overflow
extern "C" const char* dpce_se_a_error(void);

extern "C" void* dpce_generic_create(const char* plan_path, const char* tensors_path);
extern "C" void dpce_generic_destroy(void* h);
extern "C" int dpce_generic_set_stream(void* h, void* stream);

// the PyTorch fitting net, from src/torch_shim.  Optional: when DPCE_TORCH names a
// TorchScript artifact the fitting net runs through libtorch instead of the plan
// interpreter, and everything else in this file is unchanged.
extern "C" void* dpce_torch_create(const char* script_path, int natoms, int ndesc,
                                   int elem_size);
extern "C" void dpce_torch_destroy(void* h);
extern "C" int dpce_torch_set_stream(void* h, void* stream);
extern "C" const double* dpce_torch_forward_dev(void* h, double* d_D, double* h_energy);
extern "C" int dpce_torch_grad_is_stable(void* h);
extern "C" const char* dpce_torch_error(void);

// the v1.4 hand-written engine
extern "C" void dpce_om_launch_sum_energy(const double* e, int n, double* out,
                                          cudaStream_t st);
extern "C" int dpce_generic_forward(void* h, const double* d_descriptor, const int32_t* d_type,
                                    void* h_energy, void* h_atom_energy);   /* written at the ENGINE's width */
extern "C" int dpce_generic_backward_dev(void* h, double* d_out, long n_out);
extern "C" void* dpce_generic_desc_dev(void* h);
extern "C" long dpce_generic_desc_size(void* h);
extern "C" const char* dpce_generic_error(void);

#ifndef DPCE_STANDALONE
using namespace DeepmdPlugin;
#endif
using namespace OpenMM;
using namespace std;
using std::shared_ptr;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw OpenMMException(string("DpceIrForce CUDA error in ") + what + ": " +
                              cudaGetErrorString(e));
}

inline void* dp(CudaArray& a) { return (void*)(uintptr_t)a.getDevicePointer(); }
inline const void* dpc(CudaArray& a) { return (const void*)(uintptr_t)a.getDevicePointer(); }

string dir_of(const string& p) {
    size_t s = p.find_last_of("/\\");
    return (s == string::npos) ? string(".") : p.substr(0, s);
}

string stem_of(const string& p) {
    size_t s = p.find_last_of("/\\");
    string base = (s == string::npos) ? p : p.substr(s + 1);
    size_t d = base.find_last_of('.');
    return (d == string::npos) ? base : base.substr(0, d);
}

// "n2592_O-H_f32" -> natoms 2592, precision "f32".
//
// The directory name is the interface between the exporter and this function, so it is
// parsed rather than guessed at.  Everything after the first '_' is free-form (it names
// the elements) which is why only the leading count and the trailing precision are read.
bool parse_variant(const string& name, int& natoms, string& prec) {
    if (name.size() < 5 || name[0] != 'n') return false;
    size_t i = 1;
    long n = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        n = n * 10 + (name[i] - '0');
        if (n > 100000000L) return false;
        ++i;
    }
    if (i == 1 || i >= name.size() || name[i] != '_') return false;
    size_t u = name.rfind('_');
    if (u == string::npos || u <= i) return false;
    prec = name.substr(u + 1);
    if (prec != "f32" && prec != "f64") return false;
    natoms = (int)n;
    return true;
}

bool scan_products(const string& root, const string& stem, int natoms, const string& prec,
                   string& out, string& why) {
    const string base = root + "/" + stem;
    DIR* d = opendir(base.c_str());
    if (!d) {
        why = "no products directory " + base;
        return false;
    }
    int hits = 0;
    string found;
    struct dirent* e;
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;
        int n = 0;
        string p;
        if (!parse_variant(e->d_name, n, p)) continue;
        if (n != natoms || p != prec) continue;
        ++hits;
        found = base + "/" + e->d_name;
    }
    closedir(d);
    char buf[160];
    if (hits == 0) {
        snprintf(buf, sizeof(buf), "natoms=%d precision=%s",
                 natoms, prec.c_str());
        why = string("no products for ") + buf + " under " + base;
        return false;
    }
    if (hits > 1) {
        snprintf(buf, sizeof(buf), "natoms=%d precision=%s", natoms, prec.c_str());
        why = "more than one directory under " + base + " matches " + buf +
              " -- remove the stale one, or set DPCE_PLAN to the intended directory";
        return false;
    }
    out = found;
    return true;
}

// Where the plan lives, in order of authority:
//
//   1. DPCE_PLAN     -- an explicit directory; wins outright.
//   2. the products layout  <graph_dir>/../products/<stem>/n<N>_<types>_<prec>/
//   3. <graph>.plan  -- the symlink the older shell exporter created.
//
// (2) is the one that matters.  Products are bound to both an atom count and a
// precision, so "the products for this model" is never a single directory.  Encoding
// both in the name lets this function choose without reading JSON, and -- the reason it
// is not merely cosmetic -- it is what stops a 2592-atom artifact from being handed to a
// 1296-atom system, which does not error but returns plausible wrong forces.
string resolve_plan_dir(const string& graph_file, int natoms, string* why_out = NULL) {
    const char* env = getenv("DPCE_PLAN");
    if (env && env[0]) {
        // An explicit directory wins, but it has to be one.  Checked here rather than
        // left to the caller, which would report "backend.json is missing" -- true, and
        // no help at all to someone whose DPCE_PLAN still points at the old
        // results/plan/<tag> layout, which is the whole reason this variable is worth
        // naming in an error.
        struct stat st;
        if (stat(env, &st) != 0 || !S_ISDIR(st.st_mode))
            throw OpenMMException(
                std::string("DpceIrForce: DPCE_PLAN names a directory that is not "
                            "there: ") + env +
                "\n  It is set in the environment and takes precedence over everything "
                "else.  Unset it to let the engine find the products under "
                "products/<model>/n<atoms>_<elements>_<precision>/, or point it at a "
                "directory that exists.");
        return string(env);
    }

    const char* root_env = getenv("DPCE_PRODUCTS");
    const string root = (root_env && root_env[0])
                            ? string(root_env)
                            : (dir_of(graph_file) + "/../products");
    const char* prec = (dpce_se_a_elem_size() == 4) ? "f32" : "f64";

    string dir, why;
    if (scan_products(root, stem_of(graph_file), natoms, prec, dir, why)) {
        fprintf(stderr, "[dpce-ir] products: %s\n", dir.c_str());
        fflush(stderr);
        return dir;
    }
    fprintf(stderr, "[dpce-ir] %s\n", why.c_str());
    fprintf(stderr,
            "[dpce-ir]   build them with:  python src/tools/export_products.py %s "
            "--pdb <structure>\n"
            "[dpce-ir]   (run from the package root; --pdb is required whenever input/ "
            "holds more than one .pdb)\n",
            stem_of(graph_file).c_str());
    fflush(stderr);
    // Carried to the caller so that if the legacy fallback below turns out to be a dead
    // end too, the exception can lead with this -- the actual cause -- instead of with
    // "backend.json is missing", which names a symptom of the old layout and sends the
    // reader off to re-run an exporter that was never the problem.
    if (why_out) *why_out = why;

    size_t dot = graph_file.find_last_of('.');
    size_t slash = graph_file.find_last_of("/\\");
    if (dot == string::npos || (slash != string::npos && dot < slash))
        return graph_file + ".plan";
    return graph_file.substr(0, dot) + ".plan";
}

}  // namespace

// How many Contexts in this process are currently holding this engine.
//
// One is the supported number, and it is not a stylistic preference: the descriptor
// handle, the plan's slot buffers and the fitting-net container are created once per
// device at process scope and reused.  A second Context with a different system
// re-enters them with the first one's sizes.  Measured, with the leak below fixed so it
// is the real thing being observed: two systems in one process -- 2592 then 1296 --
// ends in `CUDA_ERROR_ILLEGAL_ADDRESS` and a terminate(), not an exception.
//
// Both `用户操作手册` §6 and `docs/05` §3.6 tell the reader this is unsupported.  What
// was missing was the refusal; without it the second Context crashed the process, and
// before that it silently ran on the first system's fitted net.
int g_live_contexts = 0;

class CudaCalcDpceForceKernel : public KernelBase {
public:
    CudaCalcDpceForceKernel(std::string name, const OpenMM::Platform& platform,
                            OpenMM::CudaContext& cu)
        : KernelBase(name, platform), cu(cu), alive_(new int(1)) {
        if (g_live_contexts)
            throw OpenMMException(
                "DpceIrForce: this process already holds an OpenMM Context running this "
                "engine.  The engine creates its device state once per process and reuses "
                "it, so a second Context would be handed the first system's buffers -- and "
                "the failure that follows is an illegal memory access, not a wrong number "
                "you could notice.\n"
                "  Run one system per process.  `dpce.run_many` does exactly that for a "
                "list of jobs, and one python process per system does it for two.");
        ++g_live_contexts;
        live_ = true;
    }
    ~CudaCalcDpceForceKernel() override;
    void initialize(const System& system, const ForceType& force) override;
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override;

    /** Re-derive engine -> GPU-sorted from the CURRENT atomIndex array.  OpenMM reorders
        atoms inside the CUDA context, and every map here (perm, the inverse, and hence
        which atom a force is written back to) is relative to that order -- so a reorder
        silently scrambles coordinates, types and force targets unless this is redone. */
    void refreshAtomMaps();

private:
    OpenMM::CudaContext& cu;
    // Which engine the planner chose (指导_v3 §8 G4).  The fast path is one fused
    // kernel per direction but only understands the shape it was compiled for; the
    // generic chain runs anything the frontend can lower.  A model the fast path does
    // not fit must not be handed to it, and one it fits should not pay the generic price.
    bool use_fast_ = false;
    std::string backend_ = "generic", backend_reason_;
    void* v14_ = nullptr;                 // v1.4 engine context
    void* sea_ = nullptr;                 // descriptor module
    void* gen_ = nullptr;                 // energy-DAG module
    int natoms_ = 0, padded_ = 0;
    double coordCoeff_ = 1.0, forceCoeff_ = 1.0, energyCoeff_ = 1.0;
    string lambdaName_;
    bool haveLambda_ = false;

    vector<int> orig_host_;               // engine atom -> original particle
    shared_ptr<int> alive_;               // guards the reorder listener against a dangling kernel
    bool live_ = false;                   // counted in g_live_contexts; see its comment

    int *d_perm_ = nullptr, *d_orig_ = nullptr, *d_atom_index_inv_ = nullptr;
    double *d_pos_ = nullptr;
    double *d_frc_ = nullptr, *d_erg_ = nullptr, *d_etot_ = nullptr;   // fast path
    long step_ = 0;                       // for the amortised overflow check
    static const long OVF_CHECK_STEPS = 64;
    // The width the engine was built at (4 = fp32, 8 = fp64), asked of the module.
    // Everything that crosses between the engine and torch/OpenMM is read at this width.
    int elem_ = 8;

    // the chain's own device buffers, resolved once
    void *p_nl_ = nullptr, *p_rij_ = nullptr, *p_ct_ = nullptr;
    void *p_dd_ = nullptr, *p_desc_ = nullptr, *p_F_ = nullptr;
    long n_desc_ = 0;
    void* torch_ = nullptr;               // the TorchScript fitting net, when in use
    vector<double> ae_;                   // host staging for the per-atom energies
    double energy_ = 0.0;

    cudaStream_t om_stream_ = nullptr;
};

namespace {

// OpenMM tells us when it reorders atoms; without this the maps would be frozen at whatever
// order happened to hold when initialize() ran.
class DpceReorderListener : public ComputeContext::ReorderListener {
public:
    DpceReorderListener(CudaCalcDpceForceKernel& k, const shared_ptr<int>& alive)
        : kern_(k), alive_(alive) {}
    void execute() override {
        if (*alive_) kern_.refreshAtomMaps();
    }

private:
    CudaCalcDpceForceKernel& kern_;
    shared_ptr<int> alive_;
};

}  // namespace

void CudaCalcDpceForceKernel::refreshAtomMaps() {
    cu.setAsCurrent();
    cudaStream_t st0 = (cudaStream_t)cu.getCurrentStream();
    ck(cudaMemset(d_atom_index_inv_, 0xff, padded_ * sizeof(int)), "init d_atom_index_inv");
    dpce_om_launch_invert((const int*)dpc(cu.getAtomIndexArray()), d_atom_index_inv_, natoms_, st0);
    ck(cudaStreamSynchronize(st0), "invert atom index");

    vector<int> inv(padded_, -1);
    ck(cudaMemcpy(inv.data(), d_atom_index_inv_, padded_ * sizeof(int),
                  cudaMemcpyDeviceToHost), "read atom index inv");
    vector<int> perm(natoms_);
    for (int e = 0; e < natoms_; ++e) {
        int o = orig_host_[e];
        if (o < 0 || o >= padded_ || inv[o] < 0)
            throw OpenMMException("DpceIrForce: atom index map is incomplete after a reorder");
        perm[e] = inv[o];
    }
    ck(cudaMemcpy(d_perm_, perm.data(), natoms_ * sizeof(int), cudaMemcpyHostToDevice),
       "upload d_perm");
}

CudaCalcDpceForceKernel::~CudaCalcDpceForceKernel() {
    if (live_) --g_live_contexts;
    *alive_ = 0;
    cu.setAsCurrent();
#ifndef DPCE_NO_V14_FASTPATH
    if (v14_) dpce_destroy(v14_);
#endif
    if (sea_) dpce_se_a_destroy(sea_);
    if (gen_) dpce_generic_destroy(gen_);
    if (d_frc_) cudaFree(d_frc_);
    if (d_erg_) cudaFree(d_erg_);
    if (d_etot_) cudaFree(d_etot_);
    if (d_perm_) cudaFree(d_perm_);
    if (d_orig_) cudaFree(d_orig_);
    if (d_atom_index_inv_) cudaFree(d_atom_index_inv_);
    if (d_pos_) cudaFree(d_pos_);
}

void CudaCalcDpceForceKernel::initialize(const System& system, const ForceType& force) {
    cu.setAsCurrent();

    const map<int, string>& t4p = force.getType4EachParticle();
    const map<string, int>& tindex = force.getTypesIndexMap();
    coordCoeff_ = force.getCoordUnitCoefficient();
    forceCoeff_ = force.getForceUnitCoefficient();
    energyCoeff_ = force.getEnergyUnitCoefficient();
    lambdaName_ = force.getLambdaName();
    haveLambda_ = !lambdaName_.empty();
    natoms_ = (int)t4p.size();
    padded_ = cu.getPaddedNumAtoms();
    if (natoms_ != system.getNumParticles())
        throw OpenMMException("DpceIrForce: particle/type tables disagree on the atom count");
    if (tindex.empty()) throw OpenMMException("DpceIrForce: no types registered");

    // ---- engine order: atoms GROUPED BY TYPE ------------------------------------------
    // The frozen graph slices its inputs on the per-type counts and the runtime caches a
    // single type-block boundary, so the interleaved O,H,H,O,H,H,... of a water PDB is not
    // acceptable.  Build engine -> original once, here.
    int ntypes = 0;
    for (map<string, int>::const_iterator it = tindex.begin(); it != tindex.end(); ++it)
        ntypes = max(ntypes, it->second + 1);
    vector<int> orig;
    vector<int32_t> etypes;
    orig.reserve(natoms_);
    etypes.reserve(natoms_);
    for (int t = 0; t < ntypes; ++t)
        for (map<int, string>::const_iterator it = t4p.begin(); it != t4p.end(); ++it) {
            map<string, int>::const_iterator ti = tindex.find(it->second);
            if (ti == tindex.end())
                throw OpenMMException("DpceIrForce: particle type '" + it->second +
                                      "' has no index");
            if (ti->second == t) { orig.push_back(it->first); etypes.push_back(t); }
        }
    if ((int)orig.size() != natoms_)
        throw OpenMMException("DpceIrForce: type assignment is incomplete");

    ck(cudaMalloc(&d_orig_, natoms_ * sizeof(int)), "malloc d_orig");
    ck(cudaMalloc(&d_perm_, natoms_ * sizeof(int)), "malloc d_perm");
    ck(cudaMalloc(&d_atom_index_inv_, padded_ * sizeof(int)), "malloc d_atom_index_inv");
    ck(cudaMalloc(&d_pos_, (size_t)natoms_ * 3 * sizeof(double)), "malloc d_pos");
    ck(cudaMemcpy(d_orig_, orig.data(), natoms_ * sizeof(int), cudaMemcpyHostToDevice),
       "upload d_orig");

    orig_host_ = orig;
    refreshAtomMaps();
    cu.addReorderListener(new DpceReorderListener(*this, alive_));

    om_stream_ = (cudaStream_t)cu.getCurrentStream();

    // ---- which engine ---------------------------------------------------------------
    // The planner decides (指导_v3 §8 G4) and export_plan.py records the answer next to
    // the plan.  Reading it here rather than re-deriving it keeps one authority: the
    // adapter cannot disagree with the planner about what the model is.
    string no_products;
    const string dir = resolve_plan_dir(force.getDeepmdGraphFile(), natoms_, &no_products);
    {
        FILE* f = fopen((dir + "/backend.json").c_str(), "rb");
        if (!f) {
            if (!no_products.empty())
                throw OpenMMException(
                    "DpceIrForce: " + no_products +
                    "\n  (the engine then looked for a pre-products plan directory at " +
                    dir + ", and there is none.  The line above is the thing to fix.)");
            throw OpenMMException("DpceIrForce: " + dir + "/backend.json is missing; the "
                                  "plan directory must come from tools/export_plan.py");
        }
        std::string js;
        char buf[4096];
        size_t got;
        while ((got = fread(buf, 1, sizeof(buf), f)) > 0) js.append(buf, got);
        fclose(f);
        size_t p = js.find("\"backend\"");
        if (p == std::string::npos)
            throw OpenMMException("DpceIrForce: backend.json has no backend field");
        p = js.find(':', p);
        size_t q1 = js.find('"', p), q2 = js.find('"', q1 + 1);
        backend_ = js.substr(q1 + 1, q2 - q1 - 1);
        // DPCE_GENERIC=1 forces the chain even for a model the fast path fits.  The
        // planner's choice is the production behaviour; this exists so the two can be
        // measured against each other on the same model, which is the only way to say
        // what the generality costs.
        // DPCE_TORCH also forces the chain: the v1.4 fast path carries its own
        // hardcoded fitting net, so it has nowhere to put a TorchScript artifact.  A run
        // that set DPCE_TORCH and silently got the fast path would look like a working
        // torch backend while measuring v1.4 -- which is exactly what happened once.
#ifdef DPCE_NO_V14_FASTPATH
        // No v1.4 engine in this build: the chain runs everything, whatever the planner
        // said.  Reported on the `path=` line so a log never leaves it ambiguous.
        use_fast_ = false;
#else
        use_fast_ = (backend_ == "v1.4") && getenv("DPCE_GENERIC") == nullptr &&
                    getenv("DPCE_TORCH") == nullptr;
#endif
        size_t rp = js.find("\"reasons\"");
        if (rp != std::string::npos) {
            size_t r1 = js.find('"', js.find('[', rp));
            size_t r2 = (r1 == std::string::npos) ? std::string::npos : js.find('"', r1 + 1);
            if (r2 != std::string::npos) backend_reason_ = js.substr(r1 + 1, r2 - r1 - 1);
        }
    }
    if (getenv("DPCE_TRACE_BACKEND")) {
        std::string note = backend_reason_.empty() ? "" : ("  (" + backend_reason_ + ")");
        fprintf(stderr, "[dpce-ir] planner chose backend '%s'%s\n", backend_.c_str(),
                note.c_str());
    }

#ifndef DPCE_NO_V14_FASTPATH
    if (use_fast_) {
        // ---- the v1.4 hand-written engine ---------------------------------------------
        // Printed here, not after the branch: this path returns, so a line placed below
        // it would leave the v1.4 arm as the one arm that never says which engine ran.
        fprintf(stderr, "[dpce-ir] path=v1.4 planner=%s natoms=%d\n",
                backend_.c_str(), natoms_);
        fflush(stderr);
        ck(cudaMalloc(&d_frc_, (size_t)natoms_ * 3 * sizeof(double)), "malloc d_frc");
        ck(cudaMalloc(&d_erg_, (size_t)natoms_ * sizeof(double)), "malloc d_erg");
        ck(cudaMalloc(&d_etot_, sizeof(double)), "malloc d_etot");
        const char* cbin = getenv("DPCE_MODEL");
        if (!cbin || !cbin[0])
            throw OpenMMException("DpceIrForce: the planner chose the v1.4 fast path, so "
                                  "DPCE_MODEL must point at its model.cbin");
        dpce_model_options opts;
        memset(&opts, 0, sizeof(opts));
        opts.manifest_path = cbin;
        opts.weights_path = "";
        opts.device_index = force.getGPURank();
        opts.cuda_context = (void*)cu.getContext();
        opts.cuda_stream = (void*)om_stream_;
        opts.precision = DPCE_PREC_FP64;
        opts.reduce = DPCE_REDUCE_DETERMINISTIC;
        opts.energy_dtype = opts.force_dtype = opts.virial_dtype = DPCE_OUT_FP64;
        opts.natoms = natoms_;
        opts.types = etypes.data();
        opts.abi_version = ((uint32_t)DPCE_ABI_VERSION_MAJOR << 16) |
                           ((uint32_t)DPCE_ABI_VERSION_MINOR << 8) |
                           DPCE_ABI_VERSION_PATCH;
        if (getenv("DPCE_TRACE_BACKEND")) {
            fprintf(stderr, "[dpce-ir] opts: model=%s weights='%s' dev=%d ctx=%p str=%p\n",
                    opts.manifest_path, opts.weights_path, opts.device_index,
                    opts.cuda_context, opts.cuda_stream);
            fprintf(stderr, "[dpce-ir] opts: prec=%d reduce=%d dtE=%d dtF=%d dtV=%d "
                    "natoms=%d types=%p reserved=%zu abi=0x%08x sizeof=%zu\n",
                    (int)opts.precision, (int)opts.reduce, (int)opts.energy_dtype,
                    (int)opts.force_dtype, (int)opts.virial_dtype, opts.natoms,
                    (const void*)opts.types, opts.reserved_bytes, opts.abi_version,
                    sizeof(dpce_model_options));
            fprintf(stderr, "[dpce-ir] opts: types[0..5]=%d %d %d %d %d %d\n",
                    (int)etypes[0], (int)etypes[1], (int)etypes[2], (int)etypes[3],
                    (int)etypes[4], (int)etypes[5]);
            fprintf(stderr, "[dpce-ir] opts: orig[0..5]=%d %d %d %d %d %d natoms=%d padded=%d\n",
                    orig[0], orig[1], orig[2], orig[3], orig[4], orig[5], natoms_, padded_);
            fflush(stderr);
        }
        if (dpce_create(&opts, &v14_) != (dpce_status)DPCE_OK) {
            char b[512] = {0};
            if (v14_) dpce_get_last_error(v14_, b, sizeof(b));
            throw OpenMMException(string("DpceIrForce: dpce_create (fast path) failed: ") + b);
        }
        ae_.assign(natoms_, 0.0);
        return;
    }
#endif

    // ---- the IR chain ------------------------------------------------------------------
    const string plan = dir + "/plan.bin";
    const string seab = dir + "/se_a.bin";
    const string tens = dir + "/tensors.bin";

    // The plan bakes in the atom order it was built for (GatherByType stores positions
    // into the type array) and we are about to feed it atoms grouped by type.  If those
    // two orders differ, every gather reads the wrong rows: the first steps look
    // plausible and then the simulation explodes.  Refuse rather than run.
    {
        FILE* f = fopen((dir + "/atypes.bin").c_str(), "rb");
        if (!f)
            throw OpenMMException("DpceIrForce: " + dir + "/atypes.bin is missing; the "
                                  "plan directory must come from tools/export_plan.py");
        vector<int32_t> want(natoms_);
        size_t got = fread(want.data(), sizeof(int32_t), natoms_, f);
        fclose(f);
        if (got != (size_t)natoms_)
            throw OpenMMException("DpceIrForce: atypes.bin is the wrong length");
        for (int i = 0; i < natoms_; ++i) {
            if (want[i] != etypes[i])
                throw OpenMMException(
                    "DpceIrForce: the plan was built for a different atom order "
                    "(first difference at atom " + to_string(i) + ": plan has type " +
                    to_string(want[i]) + ", engine has " + to_string(etypes[i]) +
                    "). Re-run tools/export_plan.py so the plan is built in engine "
                    "(type-grouped) order.");
        }
    }

    sea_ = dpce_se_a_create(seab.c_str(), tens.c_str(), natoms_);
    if (!sea_)
        throw OpenMMException(string("DpceIrForce: descriptor create: ") + dpce_se_a_error());
    // Ask the module, do not assume.  A build made before the fp32 switch has no
    // accessor at all and is read as fp64, which is what it is.
    elem_ = dpce_se_a_elem_size();
    if (elem_ != 4 && elem_ != 8)
        throw OpenMMException("DpceIrForce: the descriptor module reports an element "
                              "size this adapter does not know how to read");
    if (getenv("DPCE_TRACE_BACKEND"))
        fprintf(stderr, "[dpce-ir] engine element size = %d bytes\n", elem_);
    gen_ = dpce_generic_create(plan.c_str(), tens.c_str());
    if (!gen_)
        throw OpenMMException(string("DpceIrForce: plan create: ") + dpce_generic_error());
    if (dpce_se_a_set_types(sea_, etypes.data()) != 0)
        throw OpenMMException(string("DpceIrForce: set_types: ") + dpce_se_a_error());

    p_nl_ = dpce_se_a_dnlist(sea_);
    p_rij_ = dpce_se_a_drij(sea_);
    p_ct_ = dpce_se_a_dctype(sea_);
    p_dd_ = dpce_se_a_ddd(sea_);
    p_F_ = dpce_se_a_dF(sea_);
    p_desc_ = dpce_generic_desc_dev(gen_);
    n_desc_ = dpce_generic_desc_size(gen_);
    if (!p_nl_ || !p_rij_ || !p_ct_ || !p_dd_ || !p_desc_ || !p_F_)
        throw OpenMMException("DpceIrForce: the chain handed back a NULL buffer");

    // The fitting net can be the plan interpreter or a traced PyTorch module.  Both are
    // handed the same descriptor buffer and both write dE/dD to a device address this
    // file then passes to the descriptor's backward, so the rest of execute() does not
    // know which one ran.  The plan is still created either way: it owns the descriptor
    // slot the descriptor module writes into.
    // Where the fitting-net artifact comes from.
    //
    // DPCE_TORCH wins (experiments need to point at a different one), otherwise it is
    // read from <plan>/runtime.json, which tools/write_runtime_json.py writes at export
    // time.  That file is the whole reason a user's own script does not have to set any
    // of our environment variables: the plan directory is already derived from the graph
    // path they pass to DeepPotentialModel, and everything else is recorded beside it.
    // A relative "fitting" path is resolved against the plan directory, so the package
    // can be moved without editing anything.
    // A local, and deliberately not pushed back into the environment.
    //
    // It used to be a function-local `static` that the block below then `setenv`'d.  That
    // made the first Context built in a process decide for every later one: the second
    // system found DPCE_TORCH already set by the first, skipped reading its own
    // runtime.json entirely, and was handed the first system's fitting net.  An artifact
    // is compiled for exactly one atom count, so the gate further down caught it -- that
    // gate is the only reason this showed up as a confusing error rather than as
    // plausible wrong forces.
    std::string torch_from_meta;
    const char* env_torch = getenv("DPCE_TORCH");
    if (!(env_torch && env_torch[0])) {
        FILE* f = fopen((dir + "/runtime.json").c_str(), "rb");
        if (f) {
            std::string js;
            char buf[4096];
            size_t got;
            while ((got = fread(buf, 1, sizeof(buf), f)) > 0) js.append(buf, got);
            fclose(f);
            size_t p = js.find("\"fitting\"");
            if (p != std::string::npos) {
                // Skip to the value and require it to actually BE a string.
                //
                // The previous version looked for the next '"' after the ':' without
                // checking what it landed on.  `"fitting": null` has no quote on its line,
                // so the search walked into the following key and used `fitting_kind` as
                // the artifact path -- and the resulting error named a file called
                // "fitting_kind".  There is no value here that a "is it null" test can
                // catch, because the string was never "null"; what has to be checked is
                // the character the search stopped on.
                size_t c = js.find(':', p);
                if (c != std::string::npos) {
                    size_t v0 = js.find_first_not_of(" \t\r\n", c + 1);
                    if (v0 != std::string::npos && js[v0] == '"') {
                        size_t v1 = js.find('"', v0 + 1);
                        if (v1 != std::string::npos) {
                            std::string v = js.substr(v0 + 1, v1 - v0 - 1);
                            if (!v.empty()) {
                                if (v[0] != '/' && !(v.size() > 1 && v[1] == ':'))
                                    v = dir + "/" + v;
                                torch_from_meta = v;
                            }
                        }
                    }
                }
            }
        }
        if (!torch_from_meta.empty() && getenv("DPCE_TRACE_BACKEND"))
            fprintf(stderr, "[dpce-ir] fitting net from runtime.json: %s\n",
                    torch_from_meta.c_str());
    } else {
        torch_from_meta = env_torch;
    }

    if (!torch_from_meta.empty()) {
        const char* tp = torch_from_meta.c_str();
        // The fitting-net artifact is traced/compiled for ONE atom count: AOTInductor and
        // torch.export bake the tensor shapes in at export time.  Handing it a different
        // count does not raise -- the graph runs on whatever it is given and returns a
        // plausible wrong number.  Measured: a 2592-atom artifact on the 1296-atom ice_II
        // system gave PE = +106111 kJ/mol where the stock plugin gives -24409, a 184%
        // force error, with nothing in the log to say so.
        //
        // export_*.py therefore writes <artifact>.meta.json with the count it compiled
        // for, and this refuses on a mismatch.  A missing sidecar is also refused: an
        // artifact from before the check existed is exactly the one most likely to be
        // stale, so "unknown" must not be treated as "fine".
        {
            // Say where the path came from before saying what is wrong with it.  A
            // DPCE_TORCH that names something that is not an artifact at all -- and the
            // commonest way that happens is a build-time torch *install prefix* left in
            // the environment under the same name -- produces a complaint about a
            // ".meta.json" that the reader has never heard of.  The variable and its
            // value are the actionable part.
            {
                FILE* probe = fopen(tp, "rb");
                if (!probe)
                    throw OpenMMException(
                        "DpceIrForce: the fitting-net artifact named by DPCE_TORCH does "
                        "not exist: " + string(tp) + "\n"
                        "  It is set in the environment, and it takes precedence over "
                        "runtime.json beside the plan.  Unset it to use the artifact the "
                        "export recorded, or point it at a .pt2/.pt for this structure.");
                fclose(probe);
            }
            const string mp = string(tp) + ".meta.json";
            FILE* f = fopen(mp.c_str(), "rb");
            if (!f)
                throw OpenMMException(
                    "DpceIrForce: " + mp + " is missing, so the fitting-net artifact "
                    "cannot be checked against this system's atom count.  An artifact "
                    "compiled for a different atom count returns wrong numbers without "
                    "erroring, so this refuses rather than guesses.\n"
                    "  The artifact in use is " + string(tp) + "\n"
                    "  If DPCE_TORCH is set in the environment, this is where it came "
                    "from -- unset it and the export's own record (runtime.json, beside "
                    "the plan) is used instead.  Otherwise this artifact predates the "
                    "check and should be rebuilt:  python src/tools/export_products.py "
                    "<model> --pdb <structure>");
            std::string js;
            char buf[4096];
            size_t got;
            while ((got = fread(buf, 1, sizeof(buf), f)) > 0) js.append(buf, got);
            fclose(f);
            size_t p = js.find("\"natoms\"");
            if (p == std::string::npos)
                throw OpenMMException("DpceIrForce: " + mp + " has no natoms field");
            long want = strtol(js.c_str() + js.find(':', p) + 1, nullptr, 10);
            if (want != natoms_)
                throw OpenMMException(
                    "DpceIrForce: the fitting-net artifact was compiled for " +
                    to_string(want) + " atoms but this system has " + to_string(natoms_) +
                    ". AOTInductor bakes the shapes in, so it would return wrong forces "
                    "without erroring.\n"
                    "  The artifact in use is " + string(tp) + "\n"
                    "  Re-exporting is usually NOT the fix.  If DPCE_TORCH is set in the "
                    "environment, it is overriding the record the export wrote, and the "
                    "products for this structure are probably already there -- unset "
                    "DPCE_TORCH.  Only if there are no products for this atom count is a "
                    "rebuild what is wanted:  python src/tools/export_products.py <model> "
                    "--pdb <structure>");
        }
        // OpenMM's context is made current here before torch touches the device.  This
        // is hygiene rather than the fix for the AOTI "invalid resource handle" failure
        // -- that one is torch's lazy CUDA initialisation, and it is handled inside
        // dpce_torch_create.  Making the context current is still the right thing to do
        // before handing a device library a pointer into it.
        cu.setAsCurrent();
        torch_ = dpce_torch_create(tp, natoms_, (int)(n_desc_ / natoms_), elem_);
        if (!torch_)
            throw OpenMMException(string("DpceIrForce: torch load: ") + dpce_torch_error());
    }

    ae_.assign(natoms_, 0.0);
    // Hand the modules OpenMM's own stream, exactly as dpce_create was handed it.  One
    // stream, in order, no cross-stream bridging and no implicit barrier from the legacy
    // default stream.  May be NULL, which IS the default stream -- same thing either way.
    if (dpce_se_a_set_stream(sea_, (void*)om_stream_) != 0 ||
        dpce_generic_set_stream(gen_, (void*)om_stream_) != 0 ||
        (torch_ && dpce_torch_set_stream(torch_, (void*)om_stream_) != 0))
        throw OpenMMException("DpceIrForce: could not adopt OpenMM's stream");
    // Always print which path is live.  This is not debug noise: a run that set
    // DPCE_TORCH and silently got the v1.4 fast path is indistinguishable from a working
    // torch backend unless the choice is stated, and that mistake was made once.
    fprintf(stderr, "[dpce-ir] path=%s planner=%s natoms=%d\n",
            torch_ ? "torch" : (use_fast_ ? "v1.4" : "chain"),
            backend_.c_str(), natoms_);
    fflush(stderr);
    if (getenv("DPCE_TRACE_STREAM")) {
        fprintf(stderr, "[dpce-ir] OpenMM stream = %p (%s), natoms=%d padded=%d\n",
                (void*)om_stream_, om_stream_ ? "explicit" : "default", natoms_, padded_);
        fflush(stderr);
    }
}

double CudaCalcDpceForceKernel::execute(ContextImpl& context, bool includeForces,
                                        bool includeEnergy) {
    cu.setAsCurrent();
    // Taken fresh every call, not cached at initialize: OpenMM is free to move the
    // context to a different stream, and a stale handle silently sends the work
    // somewhere nothing waits for it.
    cudaStream_t st = (cudaStream_t)cu.getCurrentStream();

    // box: 72 bytes, host; the neighbour list takes it by value and does not sync for it
    double box9[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (context.getSystem().usesPeriodicBoundaryConditions()) {
        Vec3 box[3];
        cu.getPeriodicBoxVectors(box[0], box[1], box[2]);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) box9[i * 3 + j] = box[i][j] * coordCoeff_;
    }

    // positions: device -> engine order, still on the device
    // posqCorrection only exists in mixed precision; it carries the low-order bits of each
    // coordinate, without which the positions are silently rounded to float32.
    const void* corr = cu.getUseMixedPrecision() ? dpc(cu.getPosqCorrection()) : nullptr;
    dpce_om_launch_posq_to_engine(dpc(cu.getPosq()), corr, d_perm_, d_pos_, coordCoeff_,
                                  natoms_, st);

#ifndef DPCE_NO_V14_FASTPATH
    if (use_fast_) {
        // ---- the v1.4 hand-written engine, same device glue as above -------------------
        dpce_input in;
        memset(&in, 0, sizeof(in));
        in.positions = d_pos_;
        in.box = box9;
        in.natoms = natoms_;
        in.include_energy = includeEnergy ? 1 : 0;
        in.include_force = includeForces ? 1 : 0;
        in.include_virial = 0;
        dpce_output out;
        memset(&out, 0, sizeof(out));
        out.energy = d_erg_;
        out.forces = d_frc_;
        out.virial = nullptr;
        dpce_status rc = dpce_eval_device(v14_, &in, &out);
        ck(cudaDeviceSynchronize(), "fast eval sync");
        if (getenv("DPCE_TRACE_BACKEND")) {
            // same engine, host coordinates: separates "create is broken" from
            // "the device handoff is broken"
            std::vector<double> hp((size_t)natoms_ * 3);
            cudaMemcpy(hp.data(), d_pos_, hp.size() * sizeof(double),
                       cudaMemcpyDeviceToHost);
            std::vector<double> he(natoms_, 0.0), hf((size_t)natoms_ * 3, 0.0);
            dpce_input h_in = in;
            h_in.positions = hp.data();
            dpce_output h_out;
            memset(&h_out, 0, sizeof(h_out));
            h_out.energy = he.data();
            h_out.forces = hf.data();
            h_out.virial = nullptr;
            dpce_status hrc = dpce_eval_host(v14_, &h_in, &h_out);
            double hsum = 0.0;
            for (int i = 0; i < natoms_; ++i) hsum += he[i];
            fprintf(stderr, "[dpce-ir] eval_HOST rc=%d sum=%.9g f0=%.9g\n",
                    (int)hrc, hsum, hf[0]);
        }
        if (getenv("DPCE_TRACE_BACKEND")) {
            double h[6] = {0};
            cudaMemcpy(h, d_pos_, 3 * sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(h + 3, d_pos_ + (size_t)(natoms_ - 1) * 3, 3 * sizeof(double),
                       cudaMemcpyDeviceToHost);
            fprintf(stderr, "[dpce-ir] pos[0]=%.6f %.6f %.6f  pos[last]=%.6f %.6f %.6f\n",
                    h[0], h[1], h[2], h[3], h[4], h[5]);
        }
        if (getenv("DPCE_TRACE_BACKEND"))
            fprintf(stderr, "[dpce-ir] eval rc=%d ctx=%p pos=%p box=%.3f %.3f %.3f\n",
                    (int)rc, v14_, (const void*)in.positions, box9[0], box9[4], box9[8]);
        if (rc != (dpce_status)DPCE_OK) {
            char b[512] = {0};
            dpce_get_last_error(v14_, b, sizeof(b));
            throw OpenMMException(string("DpceIrForce: dpce_eval_device failed: ") + b);
        }
        double lam = haveLambda_ ? context.getParameter(lambdaName_) : 1.0;
        if (getenv("DPCE_TRACE_BACKEND")) {
            double e0 = 0.0, f0 = 0.0;
            cudaMemcpy(&e0, d_erg_, sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(&f0, d_frc_, sizeof(double), cudaMemcpyDeviceToHost);
            fprintf(stderr, "[dpce-ir] fast eval: erg[0]=%.9g  frc[0]=%.9g  "
                    "incE=%d incF=%d natoms=%d\n", e0, f0, (int)includeEnergy,
                    (int)includeForces, natoms_);
        }
        if (includeForces)
            // The v1.4 fast path is its own library and is fp64 by construction; it has
            // no precision switch, so 8 is not an assumption here, it is the only case.
            dpce_om_launch_forces_to_om(d_frc_, d_orig_, d_atom_index_inv_,
                                        dp(cu.getForce()), padded_, forceCoeff_, lam,
                                        natoms_, 8, st);
        double e = 0.0;
        if (includeEnergy) {
            dpce_om_launch_sum_energy(d_erg_, natoms_, d_etot_, st);
            ck(cudaMemcpyAsync(&e, d_etot_, sizeof(double), cudaMemcpyDeviceToHost,
                               st), "energy D2H");
            ck(cudaStreamSynchronize(st), "energy sync");
            e = lam * e * energyCoeff_;
        }
        return e;
    }
#endif

    // ---- the chain, start to finish on the device --------------------------------------
    if (dpce_se_a_nlist_dev(sea_, d_pos_, box9, (const int*)p_ct_) != 0)
        throw OpenMMException(string("DpceIrForce: neighbour list: ") + dpce_se_a_error());
    if (dpce_se_a_forward(sea_, (const int*)p_nl_, (const double*)p_rij_,
                          (const int*)p_ct_, (double*)p_desc_) != 0)
        throw OpenMMException(string("DpceIrForce: descriptor: ") + dpce_se_a_error());
    // The energy comes back on the HOST: both backends end their forward with a device
    // synchronize and a copy out, which is the same budget the v1.4 adapter works to.
    // No per-atom energies: this path only needs the scalar, and the download costs more
    // than the whole rest of the step's host traffic.
    void* dd = p_dd_;
    if (torch_) {
        // The gradient is the traced graph's own output tensor.  The shim guarantees the
        // address is stable, so the descriptor's backward reads it in place -- no copy.
        const double* p = dpce_torch_forward_dev(torch_, (double*)p_desc_, &energy_);
        if (!p)
            throw OpenMMException(string("DpceIrForce: torch forward: ") +
                                  dpce_torch_error());
        dd = (void*)p;
    } else {
        // The energy comes back written at the ENGINE's own width -- 4 bytes in an fp32
        // build.  Handing the engine a `double*` meant it wrote a float into the low half
        // of the double and the energy read back as a denormal, which is how `path=chain`
        // reported PE = 0.0000 in fp32 while every force was still correct.  Stage at the
        // right width and widen here.
        int gen_rc;
        if (elem_ == 4) {
            float ef = 0.0f;
            gen_rc = dpce_generic_forward(gen_, (const double*)p_desc_,
                                          (const int32_t*)p_ct_, &ef, nullptr);
            energy_ = (double)ef;
        } else {
            double ed = 0.0;
            gen_rc = dpce_generic_forward(gen_, (const double*)p_desc_,
                                          (const int32_t*)p_ct_, &ed, nullptr);
            energy_ = ed;
        }
        if (gen_rc != 0)
            throw OpenMMException(string("DpceIrForce: energy: ") + dpce_generic_error());
        if (dpce_generic_backward_dev(gen_, (double*)p_dd_, n_desc_) != 0)
            throw OpenMMException(string("DpceIrForce: energy gradient: ") +
                                  dpce_generic_error());
    }
    if (dpce_se_a_backward_dev(sea_, (const int*)p_nl_, (const double*)p_rij_,
                               (const int*)p_ct_, (const double*)dd, (double*)p_F_,
                               nullptr) != 0)
        throw OpenMMException(string("DpceIrForce: forces: ") + dpce_se_a_error());

    double lambda = haveLambda_ ? context.getParameter(lambdaName_) : 1.0;

    if (includeForces)
        dpce_om_launch_forces_to_om(p_F_, d_orig_, d_atom_index_inv_,
                                    dp(cu.getForce()), padded_, forceCoeff_, lambda,
                                    natoms_, elem_, st);

    // The neighbour list has TWO capacity limits and only one of them was ever checked.
    // `sel` is the model's per-type slot count; the shared-memory candidate array is
    // NL_MC (1024).  When the candidate count exceeds NL_MC the extra neighbours are
    // dropped and the energy is quietly wrong -- exactly the failure mode `sel`
    // truncation has, and the test path checked this flag while the production path
    // never read it at all.
    //
    // Checked every OVF_CHECK_STEPS rather than every step: the flag is sticky (the
    // kernel only ever sets it), so a delayed read still catches it, and a per-step
    // read would cost a device synchronise on every step to detect a condition that has
    // never once fired.
    if ((++step_ % OVF_CHECK_STEPS) == 0) {
        int ovf = 0;
        ck(cudaMemcpy(&ovf, dpce_se_a_dwovf(sea_), sizeof(int), cudaMemcpyDeviceToHost),
           "overflow flag D2H");
        if (ovf)
            throw OpenMMException(
                "DpceIrForce: the neighbour list's shared-memory candidate array "
                "overflowed (NL_MC); neighbours were dropped and the energy is wrong. "
                "This is a hard error rather than a warning because the result would "
                "otherwise look entirely reasonable.");
    }

    return lambda * energy_ * energyCoeff_;
}

// ---------------------------------------------------------------- factory

namespace DpcePlugin {

class CudaDpceKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform,
                                 ContextImpl& context) const {
        // Single GPU only.  `contexts[0]` is GPU 0 whatever device this context is
        // actually on, so with more than one CUDA context every kernel would run on GPU
        // 0 while the positions and forces live on another card -- silently wrong, or a
        // crash.  Refuse loudly instead.
        auto* pd = static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
        if (pd->contexts.size() != 1)
            throw OpenMMException(
                "DpceIrForce: this adapter supports a single CUDA context; the platform "
                "reports more than one, and the kernel would be created on GPU 0 "
                "regardless of which device the context is on.");
        CudaContext& cu = *pd->contexts[0];
        if (name == KernelBase::Name())
            return new CudaCalcDpceForceKernel(name, platform, cu);
        throw OpenMMException(("Tried to create kernel with illegal kernel name '" + name +
                               "'").c_str());
    }
};

}  // namespace DpcePlugin

// Loaded via Platform.loadPluginLibrary() AFTER the stock plugin, so this factory sits later
// in the platform's per-name list and createKernel reaches it first.
// Declared weak so a build without the torch shim still links; the call is skipped when
// the symbol is absent.
extern "C" int dpce_torch_preinit_cuda(void) __attribute__((weak));

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    // Bring torch's CUDA layer up here, at load time, before OpenMM has any Context.
    //
    // Loading an AOTI package allocates device buffers, and torch must have been brought
    // up first or those buffers are unusable -- the failure is a bare "invalid resource
    // handle" at the first force evaluation.  Doing it later was tried and does not work:
    // by the time the kernel's initialize() runs, OpenMM is already building its Context
    // and the binding does not stick.  This function is the earliest point in the loading
    // sequence that this library controls, and it is called before any Context exists.
    //
    // Nothing about this is specific to which Force is in use, but only the override path
    // was ever exercised, and there TensorFlow had already brought CUDA up.  The
    // standalone build does no such thing, which is how the omission came to light.
    if (dpce_torch_preinit_cuda) dpce_torch_preinit_cuda();

    try {
        Platform& platform = Platform::getPlatformByName("CUDA");
        platform.registerKernelFactory(KernelBase::Name(),
                                       new DpcePlugin::CudaDpceKernelFactory());
    }
    catch (std::exception&) {
        // CUDA platform unavailable -- nothing to register
    }
}
