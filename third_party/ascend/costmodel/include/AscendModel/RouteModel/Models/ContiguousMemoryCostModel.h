//===- ContiguousMemoryCostModel.h - Unified contiguous load/store model --===//
#ifndef ASCENDMODEL_ROUTEMODEL_MODELS_CONTIGUOUSMEMORYCOSTMODEL_H
#define ASCENDMODEL_ROUTEMODEL_MODELS_CONTIGUOUSMEMORYCOSTMODEL_H

#include "AscendModel/RouteModel/StageRouteCostModel.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mlir::ascend {

struct LogicalStage;
struct StageModeProfile;

/// Immutable calibrated parameter table loaded from
/// profiles/contiguous_memory/ascend_950pr_v1.json.
class ContiguousMemoryParameters {
public:
  struct Curve1D {
    std::vector<double> xs;
    std::vector<double> ys;
  };

  struct Grid2D {
    std::vector<double> ws;
    std::vector<double> is;
    // values[wIdx][iIdx]
    std::vector<std::vector<double>> values;
  };

  struct DtypeMultEntry {
    int64_t w = 1;
    int64_t i = 1;
    double mult = 1.0;
  };

  struct Stride2DMult {
    double i2 = 1.02;
    double w4I8 = 1.75;
    double w16I8 = 1.42;
    double w64I4 = 1.27;
  };

  struct SimdParams {
    Curve1D loadCold, loadHot;
    Curve1D storeCold, storeHot;
    Curve1D maskFillOverhead;

    double deltaLoadNs = 30.5;
    double deltaStoreDiffNs = 12.0;
    double samePtrScale = 0.965;
    double depStoreWeight = 0.843;
    double indepOverlapLeak = 0.10;

    int64_t ubDoubleBufferCutoffBytes = 32768;
    double carryB0Cold = 211.35, carryBwCold = 189.7;
    double carryB0Hot = 53.33, carryBwHot = 140.1;
    double prod64kCarryCold = 1159.8, prod64kCarryHot = 831.0;
    double prod64kStoreDepCold = 967.6;
    Curve1D storeOnlyCurveCold, storeOnlyCurveHot;
    double storeOnlyACold = 178.0, storeOnlyAHot = 180.5;
    double storeDep64kAddWeightCold = 0.97, storeDep64kAddWeightHot = 0.37;
    Curve1D redOverheadCold, redOverheadHot;
    double redACold = 106.3, redAHot = 84.2;
  };

  struct SimtParams {
    std::vector<double> wGrid;
    std::vector<double> iGrid;
    // [cold=0, hot=1][none=0, dyn=1]
    Grid2D load[2][2];
    Grid2D storeComp[2][2];
    Grid2D storeSus[2][2];

    std::map<std::string, std::vector<DtypeMultEntry>> dtypeMultLoad;
    std::map<std::string, std::vector<DtypeMultEntry>> dtypeMultStore;
    Stride2DMult stride2dLoad;
    Stride2DMult stride2dStore;

    double loadAlphaLowI = 0.13;
    double loadAlphaHighI = 0.39;
    double loadAlphaHighINl4 = 0.50;
    double loadAlphaW64Spill = 1.03;
    double storeSusScale = 1.0;
    double w64MultiStoreSpillPerOp = 0.14;
    double w64IndepSpillMult = 0.90;
    double depStoreWeight = 0.92;
    double indepOverlapLeak = 0.35;

    std::vector<double> etaW;
    std::vector<double> etaI;
    Grid2D etaCarry[2];
    Grid2D redDelta[2];
    double aCarryScale = 1.15;
    double redANs = 120.0;
    double dynMaskBBoost = 1.12;
    double loop2dMultByW[3] = {1.927, 1.867, 2.297};
    double multiLd2MultLowW = 1.112;
    double multiLd4MultLowW = 3.842;
    double multiLd2MultMidW = 1.631;
    double multiLd4MultMidW = 4.053;
    double multiLdSlopeW64 = 1.051;
    double multiLd4MultW64 = 8.854;
  };

  struct RooflineModeParams {
    double bwReadGbs = 1411.5;
    double bwWriteGbs = 1565.6;
    double bwRwGbs = 1506.3;
    double bwL2WriteGbs = 3400.0;
    double bwEff4k = 0.42;
    double bwEff4kMultiWave = 0.56;
    double bwEff16k = 0.88;
    double singleShotBwEff = 1.0;
    double topoStepG4Large = 1.352;
    double smoothP = 6.0;
  };

  struct SuperblockParams {
    double loopLog2fSlope4k = -0.075;
    double loopLog2fSlope16k = 0.11;
    double loopLog2fSlope16kProd = 0.025;
    double loopLog2fSlope32k = 0.015;
  };

  std::string version;
  std::string hardware;
  std::string contentSha256;
  SimdParams simd;
  SimtParams simt;
  RooflineModeParams rooflineSimd;
  RooflineModeParams rooflineSimt;
  SuperblockParams sb;

  static llvm::Expected<std::shared_ptr<const ContiguousMemoryParameters>>
  load(llvm::StringRef path);
};

/// Unified 6-layer contiguous load/store cost model (Ascend 950PR).
/// Mirrors the calibrated Python ContigF1CostModel v3 (Layers 1..6).
class ContiguousMemoryCostModel {
public:
  struct EvalResult {
    /// One physical wave on one core (all loop iterations included).
    double waveWindowCycles = 0.0;
    /// Total across all waves (including partial tail wave if any).
    double totalCycles = 0.0;
  };

  /// Returns true when a Stage's contiguous ops can be priced by this model
  /// without conflicting with specialized Dot/Atomic/Scan/Reduction envelopes.
  static bool isStageEligible(const LogicalStage &stage,
                              const StageResourceCycles &existingResources);

  /// Returns true when an individual StageMemoryAccess is an eligible
  /// contiguous (c1 flat or c2 2D runtime-stride) access not owned by
  /// strided/indirect/dot/FP16-RMW models.
  static bool isAccessEligible(const StageMemoryAccess &access,
                               const LogicalStage &stage,
                               const StageModeProfile &profile);

  /// Convert a claimed StageMemoryAccess into a lightweight ContiguousOpDesc.
  static ContiguousOpDesc describeOp(const StageMemoryAccess &access);

  /// Infer L2 cold/hot residency purely from TTIR loop-reuse structure and
  /// working-set size (<= 64 MiB).
  static bool inferIsCold(int64_t workingSetBytes, bool isLoop,
                          int64_t iterations, bool hasPointerInduction);

  /// Evaluate an arbitrary heterogeneous list of contiguous ops (Layers 1..6).
  static EvalResult evaluateStageOps(const ContiguousMemoryParameters &params,
                                     StageMode mode,
                                     llvm::ArrayRef<ContiguousOpDesc> ops,
                                     int64_t logicalPrograms,
                                     int64_t physicalCores, int64_t baseWarps,
                                     int64_t superblockFactor,
                                     int64_t iterations, bool isLoop,
                                     bool hasReduction, bool isCold,
                                     bool productionAutoBlockify = true,
                                     bool multiWaveHint = false);
};

} // namespace mlir::ascend

#endif // ASCENDMODEL_ROUTEMODEL_MODELS_CONTIGUOUSMEMORYCOSTMODEL_H
