// S6: a self-contained OpenMM Force that evaluates the potential with the DPCE engine.
//
// Deliberately NOT a subclass of DeepmdPlugin::DeepmdForce: that class's Impl is not exported
// from libOpenMMDeepmd.so, so subclassing would only buy a fragile link dependency.  The
// public surface mirrors DeepmdForce closely enough that a production script switches by
// changing one import and one filename -- which is what the guide asks for ("相同 Python
// 物理配置只切换 force 实现").
//
// Unsupported, and rejected loudly rather than silently mis-computed:
//   * the adaptive DP region (isFixedRegion == false)
//   * a non-orthogonal box (the engine's contract; rt_eval returns DPCE_ERR_UNSUPPORTED_BOX)
//   * non-periodic systems with a model that was trained with PBC

#ifndef DPCE_OM_FORCE_H_
#define DPCE_OM_FORCE_H_

#include "openmm/Force.h"
#include "openmm/Kernel.h"
#include "openmm/KernelImpl.h"
#include "openmm/Context.h"
#include "openmm/System.h"
#include <map>
#include <string>
#include <vector>

namespace DpcePlugin {

/** One entry of the per-particle type table, kept in the same shape the stock plugin uses. */
typedef std::map<int, std::string> TypeMap;

class DpceForce : public OpenMM::Force {
public:
    /** @param modelFile  the flat model written by tools/export_model.py --cbin */
    DpceForce(const std::string& modelFile);
    ~DpceForce();

    /** coordCoefficient: nm -> model length unit.  forceCoefficient: model force unit ->
        kJ/mol/nm.  energyCoefficient: model energy unit -> kJ/mol.
        The stock plugin uses (10.0, 964.8792534459, 96.48792534459) for a DeePMD model. */
    void setUnitTransformCoefficients(double coordCoefficient, double forceCoefficient,
                                      double energyCoefficient);
    double getCoordUnitCoefficient() const { return coordUnitCoeff; }
    double getForceUnitCoefficient() const { return forceUnitCoeff; }
    double getEnergyUnitCoefficient() const { return energyUnitCoeff; }

    void setPBC(bool usePbc) { usePbc_ = usePbc; }
    bool getPBC() const { return usePbc_; }

    /** Required by OpenMM, and its base implementation throws rather than guessing.
        `Context::getState` walks every force asking this, so a Force that does not
        answer cannot be used in a simulation at all -- the failure is at the first
        getState, which is late enough to look like a dynamics problem. */
    bool usesPeriodicBoundaryConditions() const override { return usePbc_; }

    /** Declare one particle.  particleType is the name used by addType(). */
    void addParticle(int particleIndex, const std::string& particleType);
    /** Map a type name onto the index the model expects (0 for the first type_map entry). */
    void addType(int typeIndex, const std::string& type);

    const std::string& getModelFile() const { return modelFile_; }
    /** The stock plugin's name for the same thing, so one kernel body serves both. */
    const std::string& getDeepmdGraphFile() const { return modelFile_; }
    /** The stock plugin's per-atom lambda hook.  This Force has none, and an empty name
        is how the kernel spells "no lambda" -- so the two Force types can share a body. */
    const std::string& getLambdaName() const {
        static const std::string none;
        return none;
    }
    const TypeMap& getType4EachParticle() const { return type4EachParticle_; }
    const std::map<std::string, int>& getTypesIndexMap() const { return typesIndexMap_; }
    /** Type names in model order, space separated -- the engine's type_map. */
    const std::string& getTypesMap() const { return typesMap_; }

    /** The engine needs atoms grouped by type.  Returns engine order -> original particle
        index.  Built once in initialize(); empty until then. */
    const std::vector<int>& getEngineToOriginal() const { return engineToOriginal_; }
    /** Type index per engine atom, in engine order. */
    const std::vector<int>& getEngineTypes() const { return engineTypes_; }

    void setGPURank(int rank) { gpuRank_ = rank; }
    int getGPURank() const { return gpuRank_; }

protected:
    OpenMM::ForceImpl* createImpl() const override;

private:
    std::string modelFile_, typesMap_;
    double coordUnitCoeff = 1.0, forceUnitCoeff = 1.0, energyUnitCoeff = 1.0;
    bool usePbc_ = true;
    int gpuRank_ = 0;
    TypeMap type4EachParticle_;
    std::map<std::string, int> typesIndexMap_;
    std::vector<int> engineToOriginal_, engineTypes_;
    friend class DpceForceImpl;
};

/** Base class for the platform kernels -- the standard OpenMM plugin pattern. */
class CalcDpceForceKernel : public OpenMM::KernelImpl {
public:
    CalcDpceForceKernel(std::string name, const OpenMM::Platform& platform)
        : OpenMM::KernelImpl(name, platform) {}
    static const std::string& Name() {
        static const std::string name = "CalcDpceForce";
        return name;
    }
    virtual void initialize(const OpenMM::System& system, const DpceForce& force) = 0;
    virtual double execute(OpenMM::ContextImpl& context, bool includeForces,
                           bool includeEnergy) = 0;
};

}  // namespace DpcePlugin

#endif  // DPCE_OM_FORCE_H_
