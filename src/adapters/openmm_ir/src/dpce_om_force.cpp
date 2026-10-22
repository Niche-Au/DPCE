// S6: DpceForce -- the OpenMM Force/ForceImpl plumbing.
//
// The Impl does nothing but hold the Force and forward calcForcesAndEnergy to whatever
// platform kernel got created.  The type ordering the engine needs is computed here, once,
// in initialize(), because it depends only on the System's particle types.

#include "dpce_om_force.h"

#include "openmm/Context.h"
#include "openmm/internal/ForceImpl.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include <algorithm>
#include <sstream>

using namespace DpcePlugin;
using namespace OpenMM;
using namespace std;

namespace DpcePlugin {

class DpceForceImpl : public ForceImpl {
public:
    DpceForceImpl(const DpceForce& owner) : owner(owner) {}
    void initialize(ContextImpl& context) override;
    const DpceForce& getOwner() const override { return owner; }
    void updateContextState(ContextImpl& context, bool& forcesInvalid) override {
        forcesInvalid = false;   // no per-step state; the box comes from the context
    }
    double calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy,
                               int groups) override;
    map<string, double> getDefaultParameters() override { return map<string, double>(); }
    vector<string> getKernelNames() override;

private:
    const DpceForce& owner;
    Kernel kernel;
};

}  // namespace DpcePlugin

DpceForce::DpceForce(const string& modelFile) : modelFile_(modelFile) {
    setForceGroup(31);   // matches the stock plugin: the NNP runs in its own force group
}

DpceForce::~DpceForce() {}

void DpceForce::setUnitTransformCoefficients(double coordCoefficient,
                                             double forceCoefficient,
                                             double energyCoefficient) {
    coordUnitCoeff = coordCoefficient;
    forceUnitCoeff = forceCoefficient;
    energyUnitCoeff = energyCoefficient;
}

void DpceForce::addParticle(int particleIndex, const string& particleType) {
    type4EachParticle_[particleIndex] = particleType;
}

void DpceForce::addType(int typeIndex, const string& type) {
    typesIndexMap_[type] = typeIndex;
    if (typeIndex == 0) typesMap_ = type;
    else typesMap_ += " " + type;
}

ForceImpl* DpceForce::createImpl() const { return new DpceForceImpl(*this); }

// ---------------------------------------------------------------- impl

void DpceForceImpl::initialize(ContextImpl& context) {
    const System& system = context.getSystem();

    // ---- reject what this adapter does not support, instead of mis-computing it --------
    if (!owner.getPBC() && system.usesPeriodicBoundaryConditions())
        throw OpenMMException("DpceForce: setPBC(false) with a periodic System is not supported");

    // The engine requires atoms GROUPED BY TYPE.  The frozen graph slices its inputs on the
    // per-type counts, and the runtime caches a single type-block boundary, so a particle
    // order that interleaves types (the usual O,H,H,O,H,H,... of a water PDB) is not
    // acceptable.  Build the permutation once, here.
    const TypeMap& t4p = owner.getType4EachParticle();
    const map<string, int>& tindex = owner.getTypesIndexMap();
    int ntypes = (int)tindex.size();
    if (ntypes <= 0) throw OpenMMException("DpceForce: no types were added");
    if ((int)t4p.size() != system.getNumParticles())
        throw OpenMMException("DpceForce: addParticle() was not called for every particle");

    vector<int> orig = owner.engineToOriginal_;   // mutable through the friend declaration
    vector<int> etypes = owner.engineTypes_;
    orig.clear();
    etypes.clear();
    for (int t = 0; t < ntypes; ++t) {
        for (TypeMap::const_iterator it = t4p.begin(); it != t4p.end(); ++it) {
            map<string, int>::const_iterator ti = tindex.find(it->second);
            if (ti == tindex.end())
                throw OpenMMException("DpceForce: particle type '" + it->second +
                                      "' has no index; call addType() first");
            if (ti->second == t) {
                orig.push_back(it->first);
                etypes.push_back(t);
            }
        }
    }
    if ((int)orig.size() != system.getNumParticles())
        throw OpenMMException("DpceForce: type assignment is incomplete");

    kernel = context.getPlatform().createKernel(CalcDpceForceKernel::Name(), context);
    kernel.getAs<CalcDpceForceKernel>().initialize(system, owner);
}

double DpceForceImpl::calcForcesAndEnergy(ContextImpl& context, bool includeForces,
                                          bool includeEnergy, int groups) {
    if ((groups & (1 << owner.getForceGroup())) == 0) return 0.0;
    return kernel.getAs<CalcDpceForceKernel>().execute(context, includeForces, includeEnergy);
}

vector<string> DpceForceImpl::getKernelNames() {
    vector<string> names;
    names.push_back(CalcDpceForceKernel::Name());
    return names;
}

// ---------------------------------------------------------------- C entry point
//
// The one thing Python cannot do for itself.  Building the System is ordinary OpenMM
// work -- add a particle with a mass, hand over the type names -- and doing it in Python
// keeps the caller's topology, units and error messages where they belong.  What Python
// cannot fabricate is the Force object: a C++ class with no SWIG wrapper has no Python
// constructor, and `System.addForce` type-checks its argument.
//
// So the split is: Python builds the System, then hands its pointer here and this
// function adds the Force.  A `System*` is reachable from Python without SWIG
// (`system.this`), which is what makes the whole manoeuvre possible without generating
// bindings -- and without them there is nothing to keep in step with a SWIG version.
//
// Returns 0 on success.  On failure it returns non-zero and fills `err`, because a
// ctypes call that returns a bare -1 tells the caller nothing.

extern "C" int dpce_attach_force(void* system_ptr,
                                 const char* model_file,
                                 const char* types_csv,
                                 const char* type_map_csv,
                                 double coord_coefficient,
                                 double force_coefficient,
                                 double energy_coefficient,
                                 char* err, int err_len) {
    try {
        if (!system_ptr) throw OpenMMException("dpce_attach_force: null System pointer");
        if (!model_file || !*model_file)
            throw OpenMMException("dpce_attach_force: no model file given");
        OpenMM::System* system = (OpenMM::System*)system_ptr;

        DpceForce* force = new DpceForce(model_file);

        // The model's own type numbering, in the model's own order.  `addType` is called
        // in that order so index 0 is the first entry of the type_map, which is what the
        // frozen graph's per-type slices assume.
        {
            int idx = 0;
            string s(type_map_csv ? type_map_csv : "");
            size_t p = 0;
            while (p <= s.size()) {
                size_t q = s.find(',', p);
                if (q == string::npos) q = s.size();
                if (q > p) force->addType(idx++, s.substr(p, q - p));
                p = q + 1;
            }
            if (idx == 0) throw OpenMMException("dpce_attach_force: empty type map");
        }

        // One type name per particle, in the order the System's particles were added --
        // which is the topology's order, not the engine's.  Grouping them is the
        // ForceImpl's job and it does it once, in initialize().
        {
            int i = 0;
            string s(types_csv ? types_csv : "");
            size_t p = 0;
            while (p <= s.size()) {
                size_t q = s.find(',', p);
                if (q == string::npos) q = s.size();
                if (q > p) force->addParticle(i++, s.substr(p, q - p));
                p = q + 1;
            }
            if (i != system->getNumParticles()) {
                char buf[160];
                snprintf(buf, sizeof(buf),
                         "dpce_attach_force: %d type names for %d particles",
                         i, system->getNumParticles());
                throw OpenMMException(buf);
            }
        }

        force->setUnitTransformCoefficients(coord_coefficient, force_coefficient,
                                            energy_coefficient);
        system->addForce(force);      // the System takes ownership
        return 0;
    } catch (const std::exception& ex) {
        if (err && err_len > 0) {
            snprintf(err, (size_t)err_len, "%s", ex.what());
        }
        return 1;
    }
}

// What this library is, for a caller that has several and wants to say which ran.
extern "C" const char* dpce_engine_kind(void) { return "standalone"; }
