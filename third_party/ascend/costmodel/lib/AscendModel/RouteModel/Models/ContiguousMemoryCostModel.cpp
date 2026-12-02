//===- ContiguousMemoryCostModel.cpp - Unified contiguous load/store model ===//
#include "AscendModel/RouteModel/Models/ContiguousMemoryCostModel.h"
#include "AscendModel/RouteModel/StageCostModels.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>

using namespace mlir;
using namespace mlir::ascend;

namespace {

static double interp1D(const std::vector<double> &xs,
                       const std::vector<double> &ys, double x) {
  if (xs.empty() || ys.empty() || xs.size() != ys.size())
    return 0.0;
  if (x <= xs.front())
    return ys.front();
  if (x >= xs.back()) {
    if (xs.size() >= 2 && xs.back() > xs[xs.size() - 2]) {
      const double slope =
          (ys.back() - ys[ys.size() - 2]) / (xs.back() - xs[xs.size() - 2]);
      return ys.back() + slope * (x - xs.back());
    }
    return ys.back();
  }
  for (size_t i = 0; i + 1 < xs.size(); ++i) {
    if (xs[i] <= x && x <= xs[i + 1]) {
      const double denom = xs[i + 1] - xs[i];
      const double t = denom > 0.0 ? (x - xs[i]) / denom : 0.0;
      return ys[i] * (1.0 - t) + ys[i + 1] * t;
    }
  }
  return ys.back();
}

static double interp1D(const ContiguousMemoryParameters::Curve1D &curve,
                       double x) {
  return interp1D(curve.xs, curve.ys, x);
}

static double interp2DLog2(const ContiguousMemoryParameters::Grid2D &grid,
                           double w, double iv, bool clampHi = false) {
  if (grid.ws.empty() || grid.is.empty() || grid.values.empty())
    return 0.0;
  const double lw = std::log2(std::max(1.0, w));
  const double li = std::log2(std::max(1.0, iv));

  auto bracket = [](const std::vector<double> &arr, double logVal, size_t &i0,
                    size_t &i1, double &t) {
    const double first = std::log2(std::max(1.0, arr.front()));
    const double last = std::log2(std::max(1.0, arr.back()));
    if (logVal <= first) {
      i0 = i1 = 0;
      t = 0.0;
      return;
    }
    if (logVal >= last) {
      i0 = i1 = arr.size() - 1;
      t = 0.0;
      return;
    }
    for (size_t k = 0; k + 1 < arr.size(); ++k) {
      const double a = std::log2(std::max(1.0, arr[k]));
      const double b = std::log2(std::max(1.0, arr[k + 1]));
      if (a <= logVal && logVal <= b) {
        i0 = k;
        i1 = k + 1;
        t = (b > a) ? (logVal - a) / (b - a) : 0.0;
        return;
      }
    }
    i0 = i1 = arr.size() - 1;
    t = 0.0;
  };

  size_t iw0 = 0, iw1 = 0, ii0 = 0, ii1 = 0;
  double tw = 0.0, ti = 0.0;
  bracket(grid.ws, lw, iw0, iw1, tw);
  bracket(grid.is, li, ii0, ii1, ti);

  const double v00 = grid.values[iw0][ii0];
  const double v01 = grid.values[iw0][ii1];
  const double v10 = grid.values[iw1][ii0];
  const double v11 = grid.values[iw1][ii1];
  const double v0 = v00 * (1.0 - ti) + v01 * ti;
  const double v1 = v10 * (1.0 - ti) + v11 * ti;
  double val = v0 * (1.0 - tw) + v1 * tw;

  if (!clampHi && grid.is.size() >= 2 && iv > grid.is.back()) {
    const double iHi = grid.is.back();
    const double iLo = grid.is[grid.is.size() - 2];
    const double vHi = interp2DLog2(grid, w, iHi, true);
    const double vLo = interp2DLog2(grid, w, iLo, true);
    const double slope =
        std::max(vHi / iHi * 0.65, (vHi - vLo) / std::max(1.0, iHi - iLo));
    val = vHi + slope * (iv - iHi);
  }
  return val;
}

static bool parseDoubleArray(const llvm::json::Object &obj,
                             llvm::StringRef key, std::vector<double> &out) {
  const auto *arr = obj.getArray(key);
  if (!arr || arr->empty())
    return false;
  out.clear();
  out.reserve(arr->size());
  for (const auto &v : *arr) {
    auto n = v.getAsNumber();
    if (!n || !std::isfinite(*n))
      return false;
    out.push_back(*n);
  }
  return true;
}

static bool parseCurve1D(const llvm::json::Object &obj, llvm::StringRef xKey,
                         llvm::StringRef yKey,
                         ContiguousMemoryParameters::Curve1D &out) {
  return parseDoubleArray(obj, xKey, out.xs) &&
         parseDoubleArray(obj, yKey, out.ys) && out.xs.size() == out.ys.size();
}

static bool parseGrid2D(const llvm::json::Object &obj,
                        const std::vector<double> &ws,
                        const std::vector<double> &is,
                        ContiguousMemoryParameters::Grid2D &out) {
  out.ws = ws;
  out.is = is;
  out.values.assign(ws.size(), std::vector<double>(is.size(), 0.0));
  for (size_t wi = 0; wi < ws.size(); ++wi) {
    const std::string wKey = std::to_string(static_cast<int64_t>(ws[wi]));
    const auto *wObj = obj.getObject(wKey);
    if (!wObj)
      return false;
    for (size_t ii = 0; ii < is.size(); ++ii) {
      const std::string iKey = std::to_string(static_cast<int64_t>(is[ii]));
      auto val = wObj->getNumber(iKey);
      if (!val || !std::isfinite(*val))
        return false;
      out.values[wi][ii] = *val;
    }
  }
  return true;
}

static double getNumOr(const llvm::json::Object *obj, llvm::StringRef key,
                       double fallback) {
  if (!obj)
    return fallback;
  if (auto n = obj->getNumber(key))
    if (std::isfinite(*n))
      return *n;
  return fallback;
}

template <size_t N>
static bool parseFixedArray(const llvm::json::Object *obj, llvm::StringRef key,
                            std::array<double, N> &out) {
  if (!obj)
    return false;
  const auto *arr = obj->getArray(key);
  if (!arr || arr->size() != N)
    return false;
  for (size_t i = 0; i < N; ++i) {
    auto n = (*arr)[i].getAsNumber();
    if (!n || !std::isfinite(*n))
      return false;
    out[i] = *n;
  }
  return true;
}

static bool parseSimdSingleParam(const llvm::json::Object *obj,
                                 ContiguousMemoryParameters::SimdSingleParam &out) {
  if (!obj)
    return false;
  auto ts = obj->getNumber("t_small_ns");
  auto t0 = obj->getNumber("t0_ns");
  auto bw = obj->getNumber("bw_gbs");
  if (!ts || !t0 || !bw || !std::isfinite(*ts) || !std::isfinite(*t0) ||
      !std::isfinite(*bw) || *bw <= 0.0)
    return false;
  out.tSmallNs = *ts;
  out.t0Ns = *t0;
  out.bwGbs = *bw;
  return true;
}

static bool parseLinearCurveParam(
    const llvm::json::Object *obj,
    ContiguousMemoryParameters::LinearCurveParam &out) {
  if (!obj)
    return false;
  auto b0 = obj->getNumber("b0_ns");
  auto bw = obj->getNumber("bw_gbs");
  if (!b0 || !bw || !std::isfinite(*b0) || !std::isfinite(*bw) || *bw <= 0.0)
    return false;
  out.b0Ns = *b0;
  out.bwGbs = *bw;
  return true;
}

static void parseDtypeMultMap(
    const llvm::json::Object *obj,
    std::map<std::string,
             std::vector<ContiguousMemoryParameters::DtypeMultEntry>> &out) {
  if (!obj)
    return;
  for (const auto &kv : *obj) {
    const std::string dtype = kv.first.str();
    std::vector<ContiguousMemoryParameters::DtypeMultEntry> entries;
    if (auto scalar = kv.second.getAsNumber()) {
      entries.push_back({16, 4, *scalar});
    } else if (const auto *sub = kv.second.getAsObject()) {
      for (const auto &ekv : *sub) {
        auto val = ekv.second.getAsNumber();
        if (!val || !std::isfinite(*val))
          continue;
        // Format: "W16_I8"
        const std::string keyStr = ekv.first.str();
        llvm::StringRef key(keyStr);
        auto parts = key.split('_');
        int64_t w = 16, iv = 4;
        if (parts.first.starts_with("W"))
          parts.first.drop_front(1).getAsInteger(10, w);
        if (parts.second.starts_with("I"))
          parts.second.drop_front(1).getAsInteger(10, iv);
        entries.push_back({std::max<int64_t>(1, w), std::max<int64_t>(1, iv),
                           *val});
      }
    }
    if (!entries.empty())
      out[dtype] = std::move(entries);
  }
}

static ContiguousMemoryParameters::Stride2DMult
parseStride2DMult(const llvm::json::Object *obj,
                  ContiguousMemoryParameters::Stride2DMult defaults) {
  if (!obj)
    return defaults;
  defaults.i2 = getNumOr(obj, "I2", defaults.i2);
  defaults.w4I8 = getNumOr(obj, "W4_I8", defaults.w4I8);
  defaults.w16I8 = getNumOr(obj, "W16_I8", defaults.w16I8);
  defaults.w64I4 = getNumOr(obj, "W64_I4", defaults.w64I4);
  return defaults;
}

static std::string dtypeNameFromOp(const ContiguousOpDesc &op) {
  if (op.isBf16)
    return "bf16";
  if (op.elementBits <= 8)
    return "int8";
  if (op.elementBits <= 16)
    return op.isFloat ? "fp16" : "int16";
  if (op.elementBits >= 64)
    return op.isFloat ? "fp64" : "int64";
  return "fp32";
}

static bool isDynMaskKind(ContiguousMaskKind kind) {
  return kind == ContiguousMaskKind::DynAllTrue ||
         kind == ContiguousMaskKind::DynPart;
}

static double evalSimdMaskFill(const ContiguousMemoryParameters &p,
                               double blockBytes) {
  if (p.useWParametric) {
    return std::max(0.0, p.simd.maskFillParam.b0Ns +
                             blockBytes / std::max(1.0, p.simd.maskFillParam.bwGbs));
  }
  return interp1D(p.simd.maskFillOverhead, blockBytes);
}

static double evalSimdStoreOnlyB(const ContiguousMemoryParameters &p,
                                 bool isCold, double nbytes) {
  if (p.useWParametric) {
    const auto &sp =
        isCold ? p.simd.storeOnlyParamCold : p.simd.storeOnlyParamHot;
    return sp.b0Ns + nbytes / std::max(1.0, sp.bwGbs);
  }
  const auto &stCurve =
      isCold ? p.simd.storeOnlyCurveCold : p.simd.storeOnlyCurveHot;
  return interp1D(stCurve, nbytes);
}

static double evalSimdRedOverhead(const ContiguousMemoryParameters &p,
                                  bool isCold, double nbytes) {
  if (p.useWParametric) {
    const double bw = std::max(1.0, p.simd.redOverheadParam.bwGbs);
    return std::max(0.0, p.simd.redOverheadParam.b0Ns + nbytes / bw);
  }
  const auto &rt = isCold ? p.simd.redOverheadCold : p.simd.redOverheadHot;
  return interp1D(rt, nbytes);
}

static double simdSingle(const ContiguousMemoryParameters &p, bool isStore,
                         double nbytes, bool isCold,
                         ContiguousMaskKind maskKind = ContiguousMaskKind::None,
                         double blockBytes = -1.0, bool hasOther = true) {
  double base = 0.0;
  if (p.useWParametric) {
    const auto &sp =
        isStore ? (isCold ? p.simd.storeParamCold : p.simd.storeParamHot)
                : (isCold ? p.simd.loadParamCold : p.simd.loadParamHot);
    base = (nbytes <= 512.0) ? sp.tSmallNs
                             : (sp.t0Ns + nbytes / std::max(1.0, sp.bwGbs));
  } else {
    const auto &curve = isStore ? (isCold ? p.simd.storeCold : p.simd.storeHot)
                                : (isCold ? p.simd.loadCold : p.simd.loadHot);
    base = interp1D(curve, nbytes);
  }
  if (!isStore && hasOther &&
      (maskKind == ContiguousMaskKind::StatPart ||
       maskKind == ContiguousMaskKind::DynPart)) {
    const double bb = blockBytes > 0.0 ? blockBytes : nbytes;
    base += evalSimdMaskFill(p, bb);
  }
  return base;
}

static double lookupDtypeMult(
    const std::map<std::string,
                   std::vector<ContiguousMemoryParameters::DtypeMultEntry>> &dm,
    const std::string &dtype, double w, double iv) {
  if (dtype == "fp32")
    return 1.0;
  auto it = dm.find(dtype);
  if (it == dm.end() || it->second.empty())
    return 1.0;
  const double lw = std::log2(std::max(1.0, w));
  const double li = std::log2(std::max(1.0, iv));
  double num = 0.0, den = 0.0;
  for (const auto &e : it->second) {
    const double dw = lw - std::log2(static_cast<double>(e.w));
    const double di = li - std::log2(static_cast<double>(e.i));
    const double d2 = dw * dw + di * di;
    if (d2 < 1.0e-9)
      return e.mult;
    const double wt = 1.0 / d2;
    num += wt * e.mult;
    den += wt;
  }
  return den > 0.0 ? (num / den) : 1.0;
}

static double lookupStride2DMult(
    const ContiguousMemoryParameters::Stride2DMult &s2, double w, double iv) {
  if (iv <= 2.0)
    return s2.i2;
  if (w <= 8.0)
    return s2.w4I8;
  if (w <= 32.0)
    return s2.w16I8;
  return s2.w64I4;
}

enum class SimtOpKind { Load, StoreComp, StoreSus };

static double simtSingle(const ContiguousMemoryParameters &p, SimtOpKind kind,
                         double w, double iv, bool isCold, bool dynMask,
                         const std::string &dtype, bool stride2d) {
  const int rIdx = isCold ? 0 : 1;
  const int mIdx = dynMask ? 1 : 0;
  double val = 0.0;
  if (p.useWParametric) {
    const auto &sp = p.simt.singleParam;
    const double wClamped = std::max(1.0, w);
    const double iClamped = std::max(1.0, iv);
    if (kind == SimtOpKind::Load) {
      const double lw = std::log2(wClamped);
      const double li = std::log2(iClamped);
      const double ivC = std::min(iClamped, 8.0);
      const double wiLo = wClamped * std::min(iClamped, 2.0);
      const double wiHi = wClamped * std::max(0.0, iClamped - 2.0);
      const double spillN =
          std::max(0.0, 10.0 + ivC - 1024.0 / wClamped) * wClamped * 0.1;
      const auto &c = sp.loadNone[rIdx];
      val = std::max(50.0, c[0] + c[1] * lw + c[2] * li + c[3] * wiLo +
                               c[4] * wiHi + c[5] * spillN);
      if (iClamped > 8.0 && wClamped <= 1.5) {
        const double v8 =
            std::max(50.0, c[0] + c[1] * lw + c[2] * 3.0 +
                               c[3] * wClamped * 2.0 + c[4] * wClamped * 6.0 +
                               c[5] * spillN);
        val = std::max(val, v8 + (v8 / 8.0 * 0.65) * (iClamped - 8.0));
      }
      if (dynMask) {
        const double spillD =
            std::max(0.0, 16.0 + ivC - 1024.0 / wClamped) * wClamped * 0.1;
        const auto &d = sp.loadDynDelta[rIdx];
        const double lowWI8 =
            std::max(0.0, ivC - 4.0) * (wClamped <= 8.0 ? 1.0 : 0.0);
        const double delta =
            d[0] * lowWI8 +
            d[1] * ((wClamped >= 32.0 && iClamped >= 2.0) ? 1.0 : 0.0) +
            d[2] * spillD + d[3] * (spillD * spillD) * 0.01;
        val += std::max(0.0, delta);
      }
    } else if (kind == SimtOpKind::StoreSus) {
      double base = 1.0, rate = 1.0;
      if (!dynMask) {
        const auto &sn = sp.storeSusNone;
        base = sn[0];
        rate = (iClamped <= 2.0)
                   ? sn[1]
                   : (sn[1] +
                      (sn[2] - sn[1]) * std::min(1.0, (iClamped - 2.0) / 2.0));
      } else {
        const auto &sd = sp.storeSusDyn[rIdx];
        base = sd[0] + sd[1] * std::max(0.0, iClamped - 1.0);
        if (iClamped <= 1.0)
          rate = sd[2];
        else if (iClamped <= 2.0)
          rate = sd[2] + (sd[3] - sd[2]) * (iClamped - 1.0);
        else if (iClamped <= 4.0)
          rate = sd[3] + (sd[4] - sd[3]) * ((iClamped - 2.0) / 2.0);
        else
          rate = sd[4];
      }
      const double bTerm = std::max(1.0, base);
      const double rTerm = std::max(0.1, rate) * wClamped * iClamped;
      val = std::max(bTerm, rTerm);
    } else {
      const double lw = std::log2(wClamped);
      const double li = std::log2(iClamped);
      const double wiLo = wClamped * std::min(iClamped, 2.0);
      const double wiHi = wClamped * std::max(0.0, iClamped - 2.0);
      if (!dynMask) {
        const auto &c = sp.storeCompNone[rIdx];
        val = std::max(120.0, c[0] + c[1] * lw + c[2] * li + c[3] * wiLo +
                                  c[4] * wiHi +
                                  c[5] * (iClamped >= 4.0 ? 1.0 : 0.0));
        if (iClamped > 8.0 && wClamped <= 8.0) {
          const double v8 =
              std::max(120.0, c[0] + c[1] * lw + c[2] * 3.0 +
                                  c[3] * wClamped * 2.0 +
                                  c[4] * wClamped * 6.0 + c[5]);
          const double unrollSlope = (wClamped <= 1.5) ? 0.65 : 0.85;
          val = std::max(val, v8 + (v8 / 8.0 * unrollSlope) * (iClamped - 8.0));
        }
      } else {
        const auto &c = sp.storeCompDyn[rIdx];
        val = std::max(120.0, c[0] + c[1] * lw + c[2] * li + c[3] * wiLo +
                                  c[4] * wiHi +
                                  c[5] * (iClamped >= 2.0 ? 1.0 : 0.0));
        if (iClamped > 8.0 && wClamped <= 8.0) {
          const double v8 =
              std::max(120.0, c[0] + c[1] * lw + c[2] * 3.0 +
                                  c[3] * wClamped * 2.0 +
                                  c[4] * wClamped * 6.0 + c[5]);
          const double unrollSlope = (wClamped <= 1.5) ? 0.65 : 0.85;
          val = std::max(val, v8 + (v8 / 8.0 * unrollSlope) * (iClamped - 8.0));
        }
      }
    }
    if (dtype != "fp32") {
      if (dtype == "bf16") {
        val *= p.simt.dtypeParam.bf16Mult;
      } else if (dtype == "int64") {
        val *= p.simt.dtypeParam.int64Mult;
      } else if (kind == SimtOpKind::Load) {
        if (dtype == "fp16")
          val *= p.simt.dtypeParam.fp16Load;
      } else if (dtype == "fp16") {
        val *= std::clamp(p.simt.dtypeParam.f16StoreB0 +
                              p.simt.dtypeParam.f16StoreSlopeW * wClamped,
                          0.90, 1.75);
      }
    }
    if (stride2d) {
      const auto &s2p = p.simt.stride2dParam;
      if (kind == SimtOpKind::Load) {
        double m2d =
            (iClamped <= 2.0)
                ? s2p.loadI2
                : std::max(1.25,
                           s2p.loadB0 + s2p.loadSlopeLog2W * std::log2(wClamped));
        if (iClamped > 8.0)
          m2d *= (1.0 + 0.045 * std::min(8.0, iClamped - 8.0));
        val *= m2d;
      } else {
        val *= std::max(1.0, s2p.storeMult);
      }
    }
    return val;
  }

  const auto &grid = (kind == SimtOpKind::Load)
                         ? p.simt.load[rIdx][mIdx]
                         : (kind == SimtOpKind::StoreComp
                                ? p.simt.storeComp[rIdx][mIdx]
                                : p.simt.storeSus[rIdx][mIdx]);
  val = interp2DLog2(grid, w, iv, /*clampHi=*/false);
  if (dtype != "fp32") {
    const auto &dm = (kind == SimtOpKind::Load) ? p.simt.dtypeMultLoad
                                                : p.simt.dtypeMultStore;
    val *= lookupDtypeMult(dm, dtype, w, iv);
  }
  if (stride2d) {
    const auto &s2 = (kind == SimtOpKind::Load) ? p.simt.stride2dLoad
                                                : p.simt.stride2dStore;
    double m2d = lookupStride2DMult(s2, w, iv);
    if (kind != SimtOpKind::Load)
      m2d = std::max(1.0, m2d);
    val *= m2d;
  }
  return val;
}

static std::pair<double, double>
loopABG1(const ContiguousMemoryParameters &p, StageMode mode, bool isStoreOnly,
         bool hasStore, double bytesPerOp, double w, bool isCold, double nl,
         double ns, bool samePtrStore, const std::string &dtype, bool stride2d,
         ContiguousMaskKind maskKind, bool productionAutoBlockify,
         bool hasReduction, bool hasDynMask, bool dynMaskPartial,
         bool hasOther) {
  const bool hasRed = hasReduction;
  const bool isDynPart =
      dynMaskPartial || (maskKind == ContiguousMaskKind::DynPart);
  const bool hasDyn = hasDynMask || isDynPart || isDynMaskKind(maskKind);
  const double effNs = (hasStore || isStoreOnly) ? std::max(1.0, ns) : 0.0;

  if (mode == StageMode::SIMD) {
    const auto &lp = p.simd;
    if (isStoreOnly) {
      const double b1 = evalSimdStoreOnlyB(p, isCold, bytesPerOp);
      const double b = (samePtrStore || effNs <= 1.0 + 1e-9)
                           ? b1 * effNs
                           : evalSimdStoreOnlyB(p, isCold, effNs * bytesPerOp);
      const double a = isCold ? lp.storeOnlyACold : lp.storeOnlyAHot;
      return {a, b};
    }

    const double effNl = std::max(1.0, nl);
    const double totLdBytes = effNl * bytesPerOp;
    const double tLdSingle = simdSingle(p, false, totLdBytes, isCold);
    const double tStSingle = simdSingle(p, true, bytesPerOp, isCold);
    const bool simdDynFill = !hasStore && (isDynPart || hasDyn) && hasOther;
    const bool dbOn =
        !hasRed && !simdDynFill &&
        (!productionAutoBlockify ||
         totLdBytes <= static_cast<double>(lp.ubDoubleBufferCutoffBytes));

    double aLd = 0.0, bLd = 0.0;
    if (hasRed) {
      const double tRed = evalSimdRedOverhead(p, isCold, bytesPerOp);
      const double tFill = simdDynFill ? evalSimdMaskFill(p, totLdBytes) : 0.0;
      bLd = tLdSingle + std::max(0.0, effNl - 1.0) * lp.deltaLoadNs + tRed +
            tFill;
      aLd = isCold ? lp.redACold : lp.redAHot;
    } else if (simdDynFill) {
      bLd = simdSingle(p, false, totLdBytes, isCold,
                       ContiguousMaskKind::DynPart, totLdBytes, true);
      aLd = 30.0;
    } else if (dbOn) {
      const double b0 = isCold ? lp.carryB0Cold : lp.carryB0Hot;
      const double bw = isCold ? lp.carryBwCold : lp.carryBwHot;
      bLd = b0 + totLdBytes / bw;
      aLd = std::max(25.0, tLdSingle - bLd * 0.85);
    } else {
      const double b64 = isCold ? lp.prod64kCarryCold : lp.prod64kCarryHot;
      bLd = b64 * (totLdBytes / 65536.0);
      aLd = 150.0;
    }

    if (hasStore) {
      double bSt = tStSingle;
      if (samePtrStore && effNs >= 2.0 - 1e-9) {
        bSt = effNs * tStSingle;
      } else if (effNs >= 2.0 - 1e-9) {
        bSt = simdSingle(p, true, effNs * bytesPerOp, isCold) +
              (effNs - 1.0) * lp.deltaStoreDiffNs;
      }

      const double addW64 =
          isCold ? lp.storeDep64kAddWeightCold : lp.storeDep64kAddWeightHot;
      double a = 0.0, b = 0.0;
      if (hasRed) {
        b = (bLd + 0.15 * bSt) * (isCold ? lp.redStoreScale : 1.0);
        a = aLd + 0.50 * tStSingle;
      } else if (samePtrStore && effNs >= 2.0 - 1e-9) {
        b = (totLdBytes < 65536.0) ? std::max(bLd, bSt)
                                   : (bLd + bSt * addW64);
        a = tStSingle + aLd * 0.8;
      } else if (totLdBytes >= 65536.0) {
        if (!dbOn && isCold && effNl <= 1.0 + 1e-9 && effNs <= 1.0 + 1e-9)
          b = lp.prod64kStoreDepCold;
        else
          b = bLd + bSt * addW64;
        a = tStSingle + aLd * 0.8;
      } else {
        const bool singleStream = (effNl <= 1.0 + 1e-9 && effNs <= 1.0 + 1e-9);
        const double leakW = (singleStream || !isCold) ? 0.0 : 0.22;
        b = std::max(bLd, bSt) + leakW * bSt;
        a = tStSingle + aLd * 0.8;
      }
      return {a, b};
    }
    return {aLd, bLd};
  }

  // SIMT loop model
  const double effBytes = bytesPerOp * (isDynPart ? 0.70 : 1.0);
  const double iv = std::max(1.0, effBytes / (128.0 * std::max(1.0, w)));
  const auto &lp = p.simt;
  const bool effDyn = hasDyn;

  if (isStoreOnly) {
    const double tComp =
        simtSingle(p, SimtOpKind::StoreComp, w, iv, isCold, effDyn, dtype,
                   stride2d);
    const double tSus =
        simtSingle(p, SimtOpKind::StoreSus, w, iv, isCold, effDyn, dtype,
                   stride2d);
    return {std::max(0.0, tComp - tSus), tSus * effNs};
  }

  const double tLdSingle =
      simtSingle(p, SimtOpKind::Load, w, iv, isCold, effDyn, dtype, false);
  const int rIdx = isCold ? 0 : 1;
  double eta = 0.0;
  if (p.useWParametric) {
    const auto &ep = lp.etaCarryParam[rIdx];
    const double lw = std::log2(std::max(1.0, w));
    const double ivC = std::min(8.0, std::max(1.0, iv));
    const double liC = std::log2(ivC);
    const double spE = std::max(0.0, 14.0 + ivC - 1024.0 / std::max(1.0, w));
    eta = std::clamp(ep[0] + ep[1] * lw + ep[2] * liC + ep[3] * spE, 0.45, 1.0);
  } else {
    eta = interp2DLog2(lp.etaCarry[rIdx], w, iv, /*clampHi=*/true);
  }
  double bLd = eta * tLdSingle;
  double aLd = std::max(30.0, (1.0 - eta) * tLdSingle * lp.aCarryScale);

  // (a) 2D-c2 modifier
  if (stride2d) {
    const std::vector<double> wx = {4.0, 16.0, 64.0};
    const std::vector<double> wy = {lp.loop2dMultByW[0], lp.loop2dMultByW[1],
                                    lp.loop2dMultByW[2]};
    double m2d = interp1D(wx, wy, w);
    if (productionAutoBlockify)
      m2d = 1.0 + 0.12 * std::max(0.0, m2d - 1.0);
    bLd *= m2d;
    aLd *= m2d;
  }

  // (b) Multi-load scaling
  double ml = 1.0;
  if (nl >= 2.0 - 1e-9) {
    if (hasStore && !hasRed && (w < 64.0 || nl * iv < 12.0)) {
      ml = 1.0 + 0.35 * (nl - 1.0);
    } else if (w >= 64.0 && nl * iv >= 12.0) {
      ml = interp1D({1.0, 2.0, 4.0},
                    {1.0, 1.0 + lp.multiLdSlopeW64, lp.multiLd4MultW64}, nl);
    } else if (w <= 8.0) {
      ml = interp1D({1.0, 2.0, 4.0},
                    {1.0, lp.multiLd2MultLowW, lp.multiLd4MultLowW}, nl);
    } else {
      ml = interp1D({1.0, 2.0, 4.0},
                    {1.0, lp.multiLd2MultMidW, lp.multiLd4MultMidW}, nl);
    }
    bLd *= ml;
    aLd *= ml;
  }

  // (c) Dynamic mask boost
  if (hasDyn && !hasRed) {
    double dynBoost = lp.dynMaskBBoost;
    if (w >= 64.0 && iv <= 2.0)
      dynBoost = 0.96;
    else if (w >= 64.0 && iv >= 4.0)
      dynBoost = 1.65;
    bLd *= dynBoost;
  }

  // (d) Reduction breaks cross-iteration overlap
  if (hasRed) {
    const double tRed =
        p.useWParametric
            ? std::max(lp.redDeltaParam.floorNs,
                       lp.redDeltaParam.slopeWNs * std::max(1.0, w))
            : interp2DLog2(lp.redDelta[rIdx], w, iv, false);
    bLd = std::max(bLd, tLdSingle * ml) + tRed;
    aLd = std::max(aLd, lp.redANs);
  }

  // (e) Large I (>8) or R=64 I>=8 (or red+store) register spill penalty
  const double capRegs = 1024.0 / std::max(1.0, w);
  const double estRegs =
      10.0 + (std::max(1.0, nl) + 1.0 + ((hasStore && !hasRed) ? 0.0 : 1.0)) *
                 iv +
      (hasDyn ? 4.0 : 0.0) + (hasRed ? 4.0 : 0.0);
  if ((iv > 8.0 || (w >= 64.0 && iv >= 8.0 && (!hasStore || hasRed)) ||
       (w >= 64.0 && hasRed && hasStore)) &&
      estRegs > capRegs) {
    const double slope =
        (w >= 64.0) ? lp.spillSlopeHiW : lp.spillSlopeMidW;
    const double spillMult =
        1.0 + slope * std::min(2.5, (estRegs - capRegs) / capRegs);
    bLd *= spillMult;
  }

  // (f) Store overlay
  if (hasStore) {
    const double tComp =
        simtSingle(p, SimtOpKind::StoreComp, w, iv, isCold, effDyn, dtype,
                   stride2d);
    const double tSus =
        simtSingle(p, SimtOpKind::StoreSus, w, iv, isCold, effDyn, dtype,
                   stride2d);
    double bSt1 = 0.0, aSt1 = 0.0;
    if (hasRed) {
      bSt1 = (w >= 64.0) ? (1.05 * tComp)
                         : (tSus + 0.55 * std::max(0.0, tComp - tSus));
      aSt1 = 0.45 * tComp;
    } else if (nl >= 2.0 - 1e-9 && (iv <= 2.0 || (iv <= 4.0 && w <= 8.0))) {
      bSt1 = 0.45 * tSus;
      aSt1 = 0.45 * tComp;
    } else if (nl < 2.0 - 1e-9 && iv >= 8.0 && w <= 8.0) {
      bSt1 = 0.96 * tComp;
      aSt1 = 0.65 * tComp;
    } else if (iv >= 8.0 && w <= 8.0) {
      bSt1 = 0.68 * tComp;
      aSt1 = 0.65 * tComp;
    } else if (iv <= 2.0) {
      bSt1 = tSus + 0.35 * std::max(0.0, tComp - tSus);
      aSt1 = 0.45 * tComp;
    } else if (iv <= 4.0 && w <= 8.0) {
      bSt1 = 0.92 * tSus;
      aSt1 = 0.45 * tComp;
    } else {
      const double wSus =
          (std::abs(w - 32.0) < 1e-6 && std::abs(iv - 4.0) < 1e-6) ? 0.72
                                                                   : 0.98;
      bSt1 = wSus * tSus;
      aSt1 = 0.35 * tComp;
    }
    const double extraSt =
        std::max(0.0, effNs - 1.0) * (samePtrStore ? tComp : tSus);
    const double b = bLd + bSt1 + extraSt;
    const double a = aLd + aSt1;
    return {a, b};
  }
  return {aLd, bLd};
}

static double oneWaveRoofline(const ContiguousMemoryParameters &p,
                              StageMode mode, double tG1PerIter, int64_t ga,
                              double readBytesPerCore,
                              double writeBytesPerCore, bool isLoop,
                              bool isCold, double totalWriteBytesChip,
                              double wEff, double opBytes,
                              bool multiWave = false, bool stride2d = false) {
  if (ga <= 1)
    return tG1PerIter;
  const auto &rf = (mode == StageMode::SIMD) ? p.rooflineSimd : p.rooflineSimt;
  double tLocal = tG1PerIter;
  const double totB = readBytesPerCore + writeBytesPerCore;
  if (mode == StageMode::SIMD && ga >= 4 && totB >= 32768.0 && isCold && isLoop)
    tLocal *= rf.topoStepG4Large;
  if (!isCold) {
    const double tLocHot = tLocal * (1.0 + 0.001 * static_cast<double>(ga - 1));
    const double tL2Bw =
        (static_cast<double>(ga) * totB) / std::max(1.0, rf.bwL2HotAggGbs);
    return std::max(tLocHot, tL2Bw);
  }

  const bool isPureWrite = (readBytesPerCore <= 0.0 && writeBytesPerCore > 0.0);
  const double chipW =
      totalWriteBytesChip >= 0.0
          ? totalWriteBytesChip
          : (static_cast<double>(ga) * writeBytesPerCore);

  double simtI = -1.0;
  if (mode == StageMode::SIMT && wEff > 0.0 && opBytes > 0.0)
    simtI = std::max(1.0, opBytes / (128.0 * wEff));

  constexpr double kMiB = 1024.0 * 1024.0;
  double bw = rf.bwReadGbs;
  if (isPureWrite) {
    double bwW = rf.bwWriteGbs;
    if (mode == StageMode::SIMT && simtI > 0.0) {
      bwW = interp1D({2.0, 4.0, 8.0}, {1450.0, 640.0, 620.0}, simtI);
      bwW = std::clamp(bwW, 620.0, 1450.0);
    }
    const double rampLo = (mode == StageMode::SIMT) ? (2.0 * kMiB) : (4.0 * kMiB);
    const double rampHi = (mode == StageMode::SIMT) ? (8.0 * kMiB) : (16.0 * kMiB);
    bw = interp1D({rampLo, rampHi}, {rf.bwL2WriteGbs, bwW}, chipW);
    bw = std::clamp(bw, bwW, rf.bwL2WriteGbs);
  } else if (readBytesPerCore > 0.0 && writeBytesPerCore > 0.0) {
    bw = rf.bwRwGbs;
    if (mode == StageMode::SIMT && simtI > 0.0) {
      if (!isLoop) {
        bw = 1050.0;
      } else {
        bw = interp1D({2.0, 4.0, 8.0}, {1200.0, rf.bwRwGbs, 780.0}, simtI);
        bw = std::clamp(bw, 780.0, 1200.0);
        if (opBytes >= 65536.0)
          bw = std::max(bw, 920.0);
      }
    }
  } else {
    bw = rf.bwReadGbs;
    if (mode == StageMode::SIMT && simtI > 0.0) {
      bw = interp1D({2.0, 4.0, 8.0}, {1100.0, rf.bwReadGbs, 1020.0}, simtI);
      bw = std::clamp(bw, 1020.0, 1100.0);
      if (readBytesPerCore >= 65536.0) {
        const double bwHi =
            std::clamp(interp1D({2.0, 8.0}, {rf.bwLargeReadGbs, 1080.0}, simtI),
                       1080.0, std::max(1080.0, rf.bwLargeReadGbs));
        bw = std::max(bw, bwHi);
      }
    }
  }

  if (mode == StageMode::SIMD && !isPureWrite) {
    const double eff4k = multiWave ? rf.bwEff4kMultiWave : rf.bwEff4k;
    const double szEff = std::min(
        1.0, interp1D({4096.0, 16384.0, 32768.0},
                      {eff4k, rf.bwEff16k, 1.0}, totB));
    bw *= szEff;
  }
  if (!isLoop && !isPureWrite)
    bw *= rf.singleShotBwEff;
  if (mode == StageMode::SIMT && !isLoop && stride2d)
    bw *= p.simt.stride2dParam.hbmBwEff;

  double effTotB = totB;
  if (!isLoop && readBytesPerCore > 0.0 && writeBytesPerCore > 0.0) {
    const double l2Lo = (mode == StageMode::SIMD) ? (4.0 * kMiB) : 0.0;
    const double l2Hi =
        (mode == StageMode::SIMD) ? (16.0 * kMiB) : (8.0 * kMiB);
    const double l2Bw =
        (mode == StageMode::SIMD)
            ? rf.bwL2WriteGbs
            : (1050.0 * (stride2d ? p.simt.stride2dParam.hbmBwEff : 1.0));
    if (chipW <= l2Hi) {
      const double l2Frac =
          (chipW <= l2Lo)
              ? 1.0
              : std::clamp((l2Hi - chipW) / std::max(1.0, l2Hi - l2Lo), 0.0,
                           1.0);
      const double wScale =
          (1.0 - l2Frac) + l2Frac * (bw / std::max(1.0, l2Bw));
      effTotB = readBytesPerCore + writeBytesPerCore * wScale;
    }
  }
  const double tBw = (static_cast<double>(ga) * effTotB) / std::max(1.0, bw);
  return std::max(std::max(0.0, tLocal), std::max(0.0, tBw));
}

static double sbLoopMult(const ContiguousMemoryParameters &p, int64_t factor,
                         double bytesPerCore, bool isCold, bool isStoreOnly,
                         bool productionAutoBlockify,
                         bool hasReduction = false) {
  if (factor <= 1 || !isCold)
    return 1.0;
  const double lf = std::log2(static_cast<double>(factor));
  if (productionAutoBlockify) {
    if (isStoreOnly || hasReduction)
      return 1.0;
    const double bytesPerProg = bytesPerCore / static_cast<double>(factor);
    const double slp4k = p.sb.loopLog2fSlope4kProd;
    double slp = 0.0;
    if (bytesPerProg <= 4096.0)
      slp = slp4k * std::clamp(bytesPerProg / 4096.0, 0.0, 1.0);
    else if (bytesPerProg <= 8192.0)
      slp = slp4k * (8192.0 - bytesPerProg) / 4096.0;
    return std::clamp(1.0 + slp * lf, 0.85, 1.45);
  }
  const double slope4k = p.sb.loopLog2fSlope4k;
  double slope16k = p.sb.loopLog2fSlope16k;
  const double slope32k = p.sb.loopLog2fSlope32k;
  if (isStoreOnly)
    slope16k *= 0.45;
  double slp = (bytesPerCore >= 32768.0)
                   ? slope32k
                   : interp1D({4096.0, 16384.0, 32768.0},
                              {slope4k, slope16k, slope32k}, bytesPerCore);
  return std::clamp(1.0 + slp * lf, 0.75, 1.45);
}

} // namespace

llvm::Expected<std::shared_ptr<const ContiguousMemoryParameters>>
ContiguousMemoryParameters::load(llvm::StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return llvm::createStringError(buffer.getError(),
                                   "cannot read contiguous parameters '%s'",
                                   path.str().c_str());
  auto parsed = llvm::json::parse(buffer.get()->getBuffer());
  if (!parsed)
    return parsed.takeError();
  const auto *root = parsed->getAsObject();
  if (!root)
    return llvm::createStringError(std::errc::invalid_argument,
                                   "invalid contiguous parameter root: %s",
                                   path.str().c_str());

  auto fail = [&](llvm::StringRef key) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "invalid contiguous parameter '%s' in '%s'", key.str().c_str(),
        path.str().c_str());
  };

  auto result = std::make_shared<ContiguousMemoryParameters>();
  result->contentSha256 =
      llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(
                      buffer.get()->getBuffer())),
                  /*LowerCase=*/true);
  if (auto v = root->getString("version"))
    result->version = v->str();
  if (auto h = root->getString("hardware"))
    result->hardware = h->str();
  if (auto pm = root->getString("parametric_mode"); pm && *pm == "w_factored_v1")
    result->useWParametric = true;

  // ---- SIMD ----
  const auto *simd = root->getObject("simd");
  if (!simd)
    return fail("simd");
  const auto *simt = root->getObject("simt");
  if (!simt)
    return fail("simt");
  if (!result->useWParametric && simd->getObject("single_param") &&
      simt->getObject("single_param"))
    result->useWParametric = true;

  if (result->useWParametric) {
    const auto *sSingle = simd->getObject("single_param");
    const auto *sLoad = sSingle ? sSingle->getObject("load") : nullptr;
    const auto *sStore = sSingle ? sSingle->getObject("store") : nullptr;
    if (!sLoad || !sStore ||
        !parseSimdSingleParam(sLoad->getObject("cold"),
                              result->simd.loadParamCold) ||
        !parseSimdSingleParam(sLoad->getObject("hot"),
                              result->simd.loadParamHot) ||
        !parseSimdSingleParam(sStore->getObject("cold"),
                              result->simd.storeParamCold) ||
        !parseSimdSingleParam(sStore->getObject("hot"),
                              result->simd.storeParamHot))
      return fail("simd.single_param");
    if (const auto *mf = simd->getObject("mask_fill_param")) {
      if (!parseLinearCurveParam(mf, result->simd.maskFillParam))
        return fail("simd.mask_fill_param");
    }
  } else {
    const auto *sSingle = simd->getObject("single");
    const auto *sLoad = sSingle ? sSingle->getObject("load") : nullptr;
    const auto *sStore = sSingle ? sSingle->getObject("store") : nullptr;
    if (!sLoad || !sStore || !sLoad->getObject("cold") ||
        !sLoad->getObject("hot") || !sStore->getObject("cold") ||
        !sStore->getObject("hot"))
      return fail("simd.single");
    if (!parseCurve1D(*sLoad->getObject("cold"), "bytes", "ns",
                      result->simd.loadCold) ||
        !parseCurve1D(*sLoad->getObject("hot"), "bytes", "ns",
                      result->simd.loadHot) ||
        !parseCurve1D(*sStore->getObject("cold"), "bytes", "ns",
                      result->simd.storeCold) ||
        !parseCurve1D(*sStore->getObject("hot"), "bytes", "ns",
                      result->simd.storeHot))
      return fail("simd.single.curves");

    if (const auto *mf = simd->getObject("mask_fill_overhead")) {
      if (!parseCurve1D(*mf, "block_bytes", "delta_ns",
                        result->simd.maskFillOverhead))
        return fail("simd.mask_fill_overhead");
    }
  }
  if (const auto *m = simd->getObject("multi")) {
    result->simd.deltaLoadNs = getNumOr(m, "delta_load_ns", 30.5);
    result->simd.deltaStoreDiffNs = getNumOr(m, "delta_store_diff_ns", 12.0);
    result->simd.samePtrScale = getNumOr(m, "same_ptr_scale", 0.965);
    result->simd.depStoreWeight = getNumOr(m, "dep_store_weight", 0.843);
    result->simd.indepOverlapLeak = getNumOr(m, "indep_overlap_leak", 0.10);
  }
  if (const auto *lp = simd->getObject("loop")) {
    if (auto cut = lp->getInteger("ub_double_buffer_cutoff_bytes"))
      result->simd.ubDoubleBufferCutoffBytes = *cut;
    if (const auto *cl = lp->getObject("carry_linear")) {
      if (const auto *c = cl->getObject("cold")) {
        result->simd.carryB0Cold = getNumOr(c, "b0_ns", 211.35);
        result->simd.carryBwCold = getNumOr(c, "bw_gbs", 189.7);
      }
      if (const auto *h = cl->getObject("hot")) {
        result->simd.carryB0Hot = getNumOr(h, "b0_ns", 53.33);
        result->simd.carryBwHot = getNumOr(h, "bw_gbs", 140.1);
      }
    }
    if (const auto *p64 = lp->getObject("prod_64k_carry_b_ns")) {
      result->simd.prod64kCarryCold = getNumOr(p64, "cold", 1159.8);
      result->simd.prod64kCarryHot = getNumOr(p64, "hot", 831.0);
    }
    result->simd.prod64kStoreDepCold =
        getNumOr(lp, "prod_64k_store_dep_b_ns", 967.6);
    if (result->useWParametric) {
      if (const auto *sp = lp->getObject("store_only_param")) {
        if (!parseLinearCurveParam(sp->getObject("cold"),
                                   result->simd.storeOnlyParamCold) ||
            !parseLinearCurveParam(sp->getObject("hot"),
                                   result->simd.storeOnlyParamHot))
          return fail("simd.loop.store_only_param");
      }
      if (const auto *ro = lp->getObject("red_overhead_param")) {
        if (!parseLinearCurveParam(ro, result->simd.redOverheadParam))
          return fail("simd.loop.red_overhead_param");
      }
    } else {
      if (const auto *sc = lp->getObject("store_only_curve")) {
        if (const auto *c = sc->getObject("cold"))
          if (!parseCurve1D(*c, "bytes", "b_ns",
                            result->simd.storeOnlyCurveCold))
            return fail("simd.loop.store_only_curve.cold");
        if (const auto *h = sc->getObject("hot"))
          if (!parseCurve1D(*h, "bytes", "b_ns",
                            result->simd.storeOnlyCurveHot))
            return fail("simd.loop.store_only_curve.hot");
      }
      if (const auto *ro = lp->getObject("red_overhead")) {
        if (const auto *c = ro->getObject("cold"))
          if (!parseCurve1D(*c, "bytes", "delta_ns",
                            result->simd.redOverheadCold))
            return fail("simd.loop.red_overhead.cold");
        if (const auto *h = ro->getObject("hot"))
          if (!parseCurve1D(*h, "bytes", "delta_ns",
                            result->simd.redOverheadHot))
            return fail("simd.loop.red_overhead.hot");
      }
    }
    if (auto saNum = lp->getNumber("store_only_a_ns");
        saNum && std::isfinite(*saNum)) {
      result->simd.storeOnlyACold = *saNum;
      result->simd.storeOnlyAHot = *saNum;
    } else if (const auto *sa = lp->getObject("store_only_a_ns")) {
      result->simd.storeOnlyACold = getNumOr(sa, "cold", 178.0);
      result->simd.storeOnlyAHot = getNumOr(sa, "hot", 180.5);
    }
    if (const auto *w64 = lp->getObject("store_dep_64k_add_weight")) {
      result->simd.storeDep64kAddWeightCold = getNumOr(w64, "cold", 0.97);
      result->simd.storeDep64kAddWeightHot = getNumOr(w64, "hot", 0.37);
    }
    if (const auto *ra = lp->getObject("red_a_ns")) {
      result->simd.redACold = getNumOr(ra, "cold", 106.3);
      result->simd.redAHot = getNumOr(ra, "hot", 84.2);
    }
    result->simd.redStoreScale = getNumOr(lp, "red_store_scale", 0.88);
  }

  // ---- SIMT ----
  if (result->useWParametric) {
    const auto *tSingle = simt->getObject("single_param");
    if (!tSingle)
      return fail("simt.single_param");
    const auto *ld = tSingle->getObject("load");
    const auto *ss = tSingle->getObject("store_sus");
    const auto *sc = tSingle->getObject("store_comp");
    auto &sp = result->simt.singleParam;
    if (!parseFixedArray(ld, "none_cold", sp.loadNone[0]) ||
        !parseFixedArray(ld, "none_hot", sp.loadNone[1]) ||
        !parseFixedArray(ld, "dyn_delta_cold", sp.loadDynDelta[0]) ||
        !parseFixedArray(ld, "dyn_delta_hot", sp.loadDynDelta[1]) ||
        !parseFixedArray(ss, "none", sp.storeSusNone) ||
        !parseFixedArray(ss, "dyn_cold", sp.storeSusDyn[0]) ||
        !parseFixedArray(ss, "dyn_hot", sp.storeSusDyn[1]) ||
        !parseFixedArray(sc, "none_cold", sp.storeCompNone[0]) ||
        !parseFixedArray(sc, "none_hot", sp.storeCompNone[1]) ||
        !parseFixedArray(sc, "dyn_cold", sp.storeCompDyn[0]) ||
        !parseFixedArray(sc, "dyn_hot", sp.storeCompDyn[1]))
      return fail("simt.single_param.coeffs");
    if (const auto *dp = simt->getObject("dtype_param")) {
      result->simt.dtypeParam.fp16Load = getNumOr(dp, "fp16_load", 0.92);
      result->simt.dtypeParam.f16StoreB0 = getNumOr(dp, "f16_store_b0", 0.92);
      result->simt.dtypeParam.f16StoreSlopeW =
          getNumOr(dp, "f16_store_slope_w", 0.0125);
      result->simt.dtypeParam.bf16Mult = getNumOr(dp, "bf16_mult", 1.55);
      result->simt.dtypeParam.int64Mult = getNumOr(dp, "int64_mult", 1.50);
    }
    if (const auto *s2 = simt->getObject("stride2d_param")) {
      result->simt.stride2dParam.loadI2 = getNumOr(s2, "load_i2", 1.40);
      result->simt.stride2dParam.loadB0 = getNumOr(s2, "load_b0", 2.05);
      result->simt.stride2dParam.loadSlopeLog2W =
          getNumOr(s2, "load_slope_log2w", -0.10);
      result->simt.stride2dParam.storeMult = getNumOr(s2, "store_mult", 1.40);
      result->simt.stride2dParam.hbmBwEff = getNumOr(s2, "hbm_bw_eff", 0.58);
    }
  } else {
    if (!parseDoubleArray(*simt, "W_grid", result->simt.wGrid) ||
        !parseDoubleArray(*simt, "I_grid", result->simt.iGrid))
      return fail("simt.grid");
    const auto *tSingle = simt->getObject("single");
    if (!tSingle)
      return fail("simt.single");
    auto parseSimtTable = [&](llvm::StringRef name,
                              ContiguousMemoryParameters::Grid2D dst[2][2]) {
      const auto *opObj = tSingle->getObject(name);
      if (!opObj)
        return false;
      const char *resNames[2] = {"cold", "hot"};
      const char *mkNames[2] = {"none", "dyn"};
      for (int r = 0; r < 2; ++r) {
        const auto *rObj = opObj->getObject(resNames[r]);
        if (!rObj)
          return false;
        for (int m = 0; m < 2; ++m) {
          const auto *mObj = rObj->getObject(mkNames[m]);
          if (!mObj ||
              !parseGrid2D(*mObj, result->simt.wGrid, result->simt.iGrid,
                           dst[r][m]))
            return false;
        }
      }
      return true;
    };
    if (!parseSimtTable("load", result->simt.load) ||
        !parseSimtTable("store_comp", result->simt.storeComp) ||
        !parseSimtTable("store_sus", result->simt.storeSus))
      return fail("simt.single.tables");

    if (const auto *dm = simt->getObject("dtype_mult")) {
      parseDtypeMultMap(dm->getObject("load"), result->simt.dtypeMultLoad);
      parseDtypeMultMap(dm->getObject("store"), result->simt.dtypeMultStore);
    }
    if (const auto *s2 = simt->getObject("stride2d_mult")) {
      result->simt.stride2dLoad =
          parseStride2DMult(s2->getObject("load"), {1.048, 1.774, 1.421, 1.275});
      result->simt.stride2dStore = parseStride2DMult(
          s2->getObject("store"), {0.975, 0.546, 0.471, 0.555});
    }
  }
  if (const auto *m = simt->getObject("multi")) {
    result->simt.loadAlphaLowI = getNumOr(m, "load_alpha_low_i", 0.13);
    result->simt.loadAlphaHighI = getNumOr(m, "load_alpha_high_i", 0.39);
    result->simt.loadAlphaHighINl4 =
        getNumOr(m, "load_alpha_high_i_nl4", 0.50);
    result->simt.loadAlphaW64Spill = getNumOr(m, "load_alpha_w64_spill", 1.03);
    result->simt.storeSusScale = getNumOr(m, "store_sus_scale", 1.0);
    result->simt.w64MultiStoreSpillPerOp =
        getNumOr(m, "w64_multi_store_spill_per_op", 0.14);
    result->simt.w64IndepSpillMult = getNumOr(m, "w64_indep_spill_mult", 0.90);
    result->simt.depStoreWeight = getNumOr(m, "dep_store_weight", 0.92);
    result->simt.indepOverlapLeak = getNumOr(m, "indep_overlap_leak", 0.35);
  }
  if (const auto *lp = simt->getObject("loop")) {
    if (result->useWParametric) {
      const auto *ec = lp->getObject("eta_carry_param");
      if (!parseFixedArray(ec, "cold", result->simt.etaCarryParam[0]) ||
          !parseFixedArray(ec, "hot", result->simt.etaCarryParam[1]))
        return fail("simt.loop.eta_carry_param");
      if (const auto *rd = lp->getObject("red_delta_param")) {
        result->simt.redDeltaParam.floorNs = getNumOr(rd, "floor_ns", 142.0);
        result->simt.redDeltaParam.slopeWNs = getNumOr(rd, "slope_w_ns", 11.7);
      }
    } else {
      if (!parseDoubleArray(*lp, "eta_W", result->simt.etaW) ||
          !parseDoubleArray(*lp, "eta_I", result->simt.etaI))
        return fail("simt.loop.eta_grid");
      const auto *ec = lp->getObject("eta_carry");
      const auto *rd = lp->getObject("red_delta");
      if (!ec || !rd || !ec->getObject("cold") || !ec->getObject("hot") ||
          !rd->getObject("cold") || !rd->getObject("hot"))
        return fail("simt.loop.tables");
      if (!parseGrid2D(*ec->getObject("cold"), result->simt.etaW,
                       result->simt.etaI, result->simt.etaCarry[0]) ||
          !parseGrid2D(*ec->getObject("hot"), result->simt.etaW,
                       result->simt.etaI, result->simt.etaCarry[1]) ||
          !parseGrid2D(*rd->getObject("cold"), result->simt.etaW,
                       result->simt.etaI, result->simt.redDelta[0]) ||
          !parseGrid2D(*rd->getObject("hot"), result->simt.etaW,
                       result->simt.etaI, result->simt.redDelta[1]))
        return fail("simt.loop.grids");
    }
    result->simt.aCarryScale = getNumOr(lp, "a_carry_scale", 1.15);
    result->simt.redANs = getNumOr(lp, "red_a_ns", 120.0);
    result->simt.dynMaskBBoost = getNumOr(lp, "dyn_mask_b_boost", 1.12);
    if (const auto *l2d = lp->getArray("loop_2d_mult_by_W");
        l2d && l2d->size() == 3) {
      for (size_t i = 0; i < 3; ++i)
        if (auto n = (*l2d)[i].getAsNumber())
          result->simt.loop2dMultByW[i] = *n;
    }
    result->simt.multiLd2MultLowW = getNumOr(lp, "multi_ld2_mult_lowW", 1.112);
    result->simt.multiLd4MultLowW = getNumOr(lp, "multi_ld4_mult_lowW", 3.842);
    result->simt.multiLd2MultMidW = getNumOr(lp, "multi_ld2_mult_midW", 1.631);
    result->simt.multiLd4MultMidW = getNumOr(lp, "multi_ld4_mult_midW", 4.053);
    result->simt.multiLdSlopeW64 = getNumOr(lp, "multi_ld_slope_w64", 1.051);
    result->simt.multiLd4MultW64 = getNumOr(lp, "multi_ld4_mult_w64", 8.854);
    result->simt.spillSlopeMidW = getNumOr(lp, "spill_slope_midW", 1.35);
    result->simt.spillSlopeHiW = getNumOr(lp, "spill_slope_hiW", 0.55);
  }

  // ---- Roofline ----
  auto parseRoofline = [](const llvm::json::Object *obj,
                          ContiguousMemoryParameters::RooflineModeParams &dst) {
    if (!obj)
      return;
    dst.bwReadGbs = getNumOr(obj, "bw_read_gbs", dst.bwReadGbs);
    dst.bwWriteGbs = getNumOr(obj, "bw_write_gbs", dst.bwWriteGbs);
    dst.bwRwGbs = getNumOr(obj, "bw_rw_gbs", dst.bwRwGbs);
    dst.bwL2WriteGbs = getNumOr(obj, "bw_l2_write_gbs", dst.bwL2WriteGbs);
    dst.bwL2HotAggGbs =
        getNumOr(obj, "bw_l2_hot_agg_gbs", dst.bwL2HotAggGbs);
    dst.bwLargeReadGbs =
        getNumOr(obj, "bw_large_read_gbs", dst.bwLargeReadGbs);
    dst.bwEff4k = getNumOr(obj, "bw_eff_4k", dst.bwEff4k);
    dst.bwEff4kMultiWave =
        getNumOr(obj, "bw_eff_4k_multiwave", dst.bwEff4kMultiWave);
    dst.bwEff16k = getNumOr(obj, "bw_eff_16k", dst.bwEff16k);
    dst.singleShotBwEff =
        getNumOr(obj, "single_shot_bw_eff", dst.singleShotBwEff);
    dst.topoStepG4Large =
        getNumOr(obj, "topo_step_g4_large", dst.topoStepG4Large);
    dst.smoothP = getNumOr(obj, "smooth_p", dst.smoothP);
  };
  if (const auto *rf = root->getObject("roofline")) {
    parseRoofline(rf->getObject("simd"), result->rooflineSimd);
    parseRoofline(rf->getObject("simt"), result->rooflineSimt);
  }
  if (const auto *sb = root->getObject("sb")) {
    result->sb.loopLog2fSlope4k = getNumOr(sb, "loop_log2f_slope_4k", -0.075);
    result->sb.loopLog2fSlope4kProd =
        getNumOr(sb, "loop_log2f_slope_4k_prod", 0.12);
    result->sb.loopLog2fSlope16k = getNumOr(sb, "loop_log2f_slope_16k", 0.11);
    result->sb.loopLog2fSlope16kProd =
        getNumOr(sb, "loop_log2f_slope_16k_prod", 0.025);
    result->sb.loopLog2fSlope32k = getNumOr(sb, "loop_log2f_slope_32k", 0.015);
    result->sb.straightLineLog2fSlope =
        getNumOr(sb, "straight_line_log2f_slope", 0.18);
  }
  if (const auto *dl = root->getObject("dot_ldst")) {
    result->dotLdst.enabled = dl->getBoolean("enabled").value_or(true);
    auto loadDotSimd = [&](const llvm::json::Object *ds,
                           DotLdstSimdParams &p) {
      if (!ds)
        return;
      p.launch1Hot = getNumOr(ds, "launch_1_hot", p.launch1Hot);
      p.launch1Cold = getNumOr(ds, "launch_1_cold", p.launch1Cold);
      p.mcSyncHot = getNumOr(ds, "mc_sync_hot", p.mcSyncHot);
      p.mcSyncCold = getNumOr(ds, "mc_sync_cold", p.mcSyncCold);
      p.macG1 = getNumOr(ds, "mac_g1", p.macG1);
      p.macMc = getNumOr(ds, "mac_mc", p.macMc);
      p.macSqrtFlop = getNumOr(ds, "mac_sqrt_flop", p.macSqrtFlop);
      p.l1LatG1Hot = getNumOr(ds, "l1_lat_g1_hot", p.l1LatG1Hot);
      p.l1LatG1Cold = getNumOr(ds, "l1_lat_g1_cold", p.l1LatG1Cold);
      p.l1LatMcHot = getNumOr(ds, "l1_lat_mc_hot", p.l1LatMcHot);
      p.l1LatMcCold = getNumOr(ds, "l1_lat_mc_cold", p.l1LatMcCold);
      p.l1BwHotPerWave = getNumOr(ds, "l1_bw_hot_per_wave", p.l1BwHotPerWave);
      p.l1BwColdPerWave =
          getNumOr(ds, "l1_bw_cold_per_wave", p.l1BwColdPerWave);
      p.fixLat = getNumOr(ds, "fix_lat", p.fixLat);
      p.fixBw = getNumOr(ds, "fix_bw", p.fixBw);
      p.castF16Cv = getNumOr(ds, "cast_f16_cv", p.castF16Cv);
      p.epiCvLat = getNumOr(ds, "epi_cv_lat", p.epiCvLat);
      p.epiCvBw = getNumOr(ds, "epi_cv_bw", p.epiCvBw);
      p.epiBiasColdMult = getNumOr(ds, "epi_bias_cold_mult", p.epiBiasColdMult);
      p.slColdWaveLat = getNumOr(ds, "sl_cold_wave_lat", p.slColdWaveLat);
      p.k1WaveScale = getNumOr(ds, "k1_wave_scale", p.k1WaveScale);
    };
    auto loadDotSimt = [&](const llvm::json::Object *dt,
                           DotLdstSimtParams &p) {
      if (!dt)
        return;
      p.launchHot = getNumOr(dt, "launch_hot", p.launchHot);
      p.launchCold = getNumOr(dt, "launch_cold", p.launchCold);
      p.mcSync = getNumOr(dt, "mc_sync", p.mcSync);
      p.fmaC0 = getNumOr(dt, "fma_c0", p.fmaC0);
      p.fmaPerFlop16 = getNumOr(dt, "fma_per_flop_16", p.fmaPerFlop16);
      p.fmaPerFlopBig = getNumOr(dt, "fma_per_flop_big", p.fmaPerFlopBig);
      p.fmaF2Mult = getNumOr(dt, "fma_f2_mult", p.fmaF2Mult);
      p.fmaF4Mult = getNumOr(dt, "fma_f4_mult", p.fmaF4Mult);
      p.fmaWGain = getNumOr(dt, "fma_w_gain", p.fmaWGain);
      p.ldaHot0 = getNumOr(dt, "lda_hot_0", p.ldaHot0);
      p.ldaHotBw = getNumOr(dt, "lda_hot_bw", p.ldaHotBw);
      p.ldaColdAdd = getNumOr(dt, "lda_cold_add", p.ldaColdAdd);
      p.ldbKrow16 = getNumOr(dt, "ldb_krow_16", p.ldbKrow16);
      p.ldbKrow32 = getNumOr(dt, "ldb_krow_32", p.ldbKrow32);
      p.ldbKrow64 = getNumOr(dt, "ldb_krow_64", p.ldbKrow64);
      p.ldbF2Mult = getNumOr(dt, "ldb_f2_mult", p.ldbF2Mult);
      p.ldbF4Mult = getNumOr(dt, "ldb_f4_mult", p.ldbF4Mult);
      p.ldbCold56Mult = getNumOr(dt, "ldb_cold_56_mult", p.ldbCold56Mult);
      p.stLat = getNumOr(dt, "st_lat", p.stLat);
      p.stBw = getNumOr(dt, "st_bw", p.stBw);
      p.spillG1Slope = getNumOr(dt, "spill_g1_slope", p.spillG1Slope);
      p.spillMcSlope = getNumOr(dt, "spill_mc_slope", p.spillMcSlope);
      p.epiBiasHotBw = getNumOr(dt, "epi_bias_hot_bw", p.epiBiasHotBw);
      p.epiBiasColdBw = getNumOr(dt, "epi_bias_cold_bw", p.epiBiasColdBw);
      p.slALat = getNumOr(dt, "sl_a_lat", p.slALat);
      p.slBColdMult = getNumOr(dt, "sl_b_cold_mult", p.slBColdMult);
      p.fmaN32Extra = getNumOr(dt, "fma_n32_extra", p.fmaN32Extra);
      p.fmaSizeF2Slope = getNumOr(dt, "fma_size_f2_slope", p.fmaSizeF2Slope);
      p.fmaSizeF4Slope = getNumOr(dt, "fma_size_f4_slope", p.fmaSizeF4Slope);
      p.epiSlColdDiscount =
          getNumOr(dt, "epi_sl_cold_discount", p.epiSlColdDiscount);
      p.epiHotCredit = getNumOr(dt, "epi_hot_credit", p.epiHotCredit);
      p.launchFStep = getNumOr(dt, "launch_f_step", p.launchFStep);
      p.epiKloopF2Mult = getNumOr(dt, "epi_kloop_f2_mult", p.epiKloopF2Mult);
      p.epiKloopF14Mult = getNumOr(dt, "epi_kloop_f14_mult", p.epiKloopF14Mult);
    };
    loadDotSimd(dl->getObject("simd"), result->dotLdst.simd);
    loadDotSimt(dl->getObject("simt"), result->dotLdst.simt);
    const auto *f32IeeeSimd = dl->getObject("f32_ieee_simd");
    const auto *f32Tf32Simd = dl->getObject("f32_tf32_simd");
    const auto *f32Simt = dl->getObject("f32_simt");
    if (f32IeeeSimd && f32Simt) {
      result->dotLdst.f32IeeeSimd = result->dotLdst.simd;
      result->dotLdst.f32Simt = result->dotLdst.simt;
      loadDotSimd(f32IeeeSimd, result->dotLdst.f32IeeeSimd);
      loadDotSimt(f32Simt, result->dotLdst.f32Simt);
      result->dotLdst.hasF32Ieee = true;
    }
    if (f32Tf32Simd && f32Simt) {
      result->dotLdst.f32Tf32Simd = result->dotLdst.simd;
      if (!result->dotLdst.hasF32Ieee) {
        result->dotLdst.f32Simt = result->dotLdst.simt;
        loadDotSimt(f32Simt, result->dotLdst.f32Simt);
      }
      loadDotSimd(f32Tf32Simd, result->dotLdst.f32Tf32Simd);
      result->dotLdst.hasF32Tf32 = true;
    }
    const auto *i8Simd = dl->getObject("i8_simd");
    const auto *i8Simt = dl->getObject("i8_simt");
    if (i8Simd && i8Simt) {
      result->dotLdst.int8Simd = result->dotLdst.simd;
      result->dotLdst.int8Simt = result->dotLdst.simt;
      loadDotSimd(i8Simd, result->dotLdst.int8Simd);
      loadDotSimt(i8Simt, result->dotLdst.int8Simt);
      result->dotLdst.hasInt8 = true;
    }
  }
  result->redFirstWaveRampNs =
      getNumOr(root, "red_first_wave_ramp_ns", 1800.0);
  return result;
}

bool ContiguousMemoryCostModel::isStageEligible(
    const LogicalStage &stage, const StageResourceCycles &existingResources) {
  if (stage.features.hasAtomicMemory || !stage.workload.atomicWorkloads.empty())
    return false;
  if (stage.features.hasDot || stage.workload.dotOperations > 0.0 ||
      stage.workload.dotFlops > 0.0)
    return false;
  if (existingResources.rowwiseReductionGroupBody > 0.0 ||
      existingResources.multiResultReductionGroupBody > 0.0 ||
      existingResources.gridStridePrefixScanBody > 0.0 ||
      existingResources.recurrenceGroupCriticalPath > 0.0 ||
      existingResources.stridedShortLoadCompletion > 0.0 ||
      existingResources.stridedShortStoreCompletion > 0.0 ||
      existingResources.swideLoadCompletion > 0.0 ||
      existingResources.swideStoreCompletion > 0.0)
    return false;
  if (stage.costModelKind == StageCostModelKind::LoopCarriedRecurrence &&
      (stage.features.loopBackedgeCount > 1 ||
       stage.workload.loopBackedges > 1.0))
    return false;
  const bool hasRank2PlusAccess = llvm::any_of(
      stage.workload.memoryAccesses,
      [](const StageMemoryAccess &a) { return a.effectiveRank() >= 2; });
  if (hasRank2PlusAccess &&
      (existingResources.irregularMaskedTileFloor > 0.0 ||
       existingResources.irregularPhysicalMaterialization > 0.0 ||
       existingResources.irregularTailMaterialization > 0.0))
    return false;
  if (hasRank2PlusAccess &&
      stage.costModelKind == StageCostModelKind::RowwiseReduction &&
      stage.features.hasLoop)
    return false;
  if (stage.costModelKind == StageCostModelKind::PrefixScan)
    return false;
  const bool hasStridedAccess = llvm::any_of(
      stage.workload.memoryAccesses, [](const StageMemoryAccess &a) {
        if (a.count <= 0.0 || a.shape.empty() || a.elementBits <= 0)
          return false;
        const auto lc = a.layoutClass();
        return lc == StageMemoryAccess::LayoutClass::StridedShort ||
               lc == StageMemoryAccess::LayoutClass::StridedWide;
      });
  if (hasStridedAccess)
    return false;
  return true;
}

bool ContiguousMemoryCostModel::isAccessEligible(
    const StageMemoryAccess &access, const LogicalStage &stage,
    const StageModeProfile &profile) {
  if (access.count <= 0.0 || access.shape.empty() || access.elementBits <= 0)
    return false;
  if (access.addressDependsOnLoadedIndex ||
      access.addressHasNonAffineTensorComputation ||
      access.addressHasTensorControlFlowSelection)
    return false;
  if (access.fromDotAccumulator)
    return false;
  // Preserve specialized SIMD FP16 2D masked RMW residual when applicable.
  if (access.store && access.masked && access.elementBits == 16 &&
      access.maskedStoreHasMatchingLoadDependency &&
      access.effectiveRank() == 2 && access.hasStaticLayout() &&
      access.hasUnitInnerStride() && access.activeElementRatio < 1.0 - 1.0e-9 &&
      !profile.maskedLoadStoreRmwResidualCyclesByRowBytesAndActiveRows.empty())
    return false;

  if (access.isFlatContiguous())
    return true;
  if (access.isRuntimeRowContiguous())
    return true;
  (void)stage;
  return false;
}

ContiguousOpDesc
ContiguousMemoryCostModel::describeOp(const StageMemoryAccess &access) {
  ContiguousOpDesc desc;
  desc.isStore = access.store;
  int64_t elements = 1;
  for (int64_t dim : access.shape)
    elements *= std::max<int64_t>(1, dim);
  const int64_t elemBytes = std::max<int64_t>(1, (access.elementBits + 7) / 8);
  desc.blockBytes = elements * elemBytes;
  const double ratio = std::clamp(access.activeElementRatio, 0.0, 1.0);
  desc.bytes =
      std::max<int64_t>(1, static_cast<int64_t>(
                               std::llround(static_cast<double>(desc.blockBytes) *
                                            ratio)));
  desc.elementBits = access.elementBits;
  desc.isFloat = access.isFloatElement;
  desc.isBf16 = access.isBf16Element;
  desc.hasMaskOther = access.hasMaskOther;
  desc.basePointerId = access.basePointerId;
  desc.isStride2D =
      access.isRuntimeRowContiguous() ||
      (!access.isFlatContiguous() && access.effectiveRank() >= 2 &&
       access.rowCount() >= 8 && access.rowBytes() >= 64);
  desc.depOnLoad = access.store ? access.storeDependsOnLoad : false;
  desc.count = access.count;

  if (!access.masked) {
    desc.maskKind = ContiguousMaskKind::None;
  } else if (access.isDynamicMask) {
    desc.maskKind = (ratio < 0.999) ? ContiguousMaskKind::DynPart
                                    : ContiguousMaskKind::DynAllTrue;
  } else {
    desc.maskKind = (ratio < 0.999) ? ContiguousMaskKind::StatPart
                                    : ContiguousMaskKind::None;
  }
  return desc;
}

bool ContiguousMemoryCostModel::inferIsCold(int64_t workingSetBytes,
                                            bool isLoop, int64_t iterations,
                                            bool hasPointerInduction) {
  if (const char *env = std::getenv("ASCEND_COSTMODEL_CONTIGUOUS_RESIDENCY")) {
    llvm::StringRef mode(env);
    if (mode.equals_insensitive("hot"))
      return false;
    if (mode.equals_insensitive("cold"))
      return true;
  }
  constexpr int64_t kL2ReuseLimitBytes = 64LL * 1024 * 1024;
  if (isLoop && iterations > 1 && !hasPointerInduction &&
      workingSetBytes <= kL2ReuseLimitBytes)
    return false;
  return true;
}

ContiguousMemoryCostModel::EvalResult
ContiguousMemoryCostModel::evaluateStageOps(
    const ContiguousMemoryParameters &params, StageMode mode,
    llvm::ArrayRef<ContiguousOpDesc> rawOps, int64_t logicalPrograms,
    int64_t physicalCores, int64_t baseWarps, int64_t superblockFactor,
    int64_t iterations, bool isLoop, bool hasReduction, bool isCold,
    bool productionAutoBlockify, bool multiWaveHint) {
  EvalResult out;
  if (rawOps.empty())
    return out;

  // Expand count multiplicities into concrete op instances (cap to avoid
  // pathological huge counts).
  llvm::SmallVector<ContiguousOpDesc, 16> loads;
  llvm::SmallVector<ContiguousOpDesc, 16> stores;
  for (const auto &op : rawOps) {
    const int64_t mult =
        std::clamp<int64_t>(static_cast<int64_t>(std::llround(op.count)), 1, 64);
    for (int64_t i = 0; i < mult; ++i) {
      if (op.isStore)
        stores.push_back(op);
      else
        loads.push_back(op);
    }
  }
  if (loads.empty() && stores.empty())
    return out;

  const int64_t factor =
      (mode == StageMode::SIMT) ? std::max<int64_t>(1, superblockFactor) : 1;
  const int64_t wBase = std::max<int64_t>(1, baseWarps);
  const double rEff = static_cast<double>(
      (mode == StageMode::SIMT) ? (wBase * factor) : wBase);
  const int64_t gLogical = std::max<int64_t>(1, logicalPrograms);
  const int64_t pCores = std::max<int64_t>(1, physicalCores);
  const int64_t gPhys = (gLogical + factor - 1) / factor;
  const int64_t gAct = std::min(gPhys, pCores);
  const int64_t fullWaves = gPhys / pCores;
  const int64_t remCores = gPhys % pCores;
  const int64_t kIters = std::max<int64_t>(1, iterations);
  const bool isMultiWave = multiWaveHint || (gPhys >= 2 * pCores);

  double rBytesCore = 0.0, wBytesCore = 0.0, maxOpBytesCore = 0.0;
  for (const auto &l : loads) {
    rBytesCore += static_cast<double>(l.bytes) * static_cast<double>(factor);
    maxOpBytesCore = std::max(
        maxOpBytesCore,
        static_cast<double>(l.blockBytes) * static_cast<double>(factor));
  }
  for (const auto &s : stores) {
    wBytesCore += static_cast<double>(s.bytes) * static_cast<double>(factor);
    maxOpBytesCore = std::max(
        maxOpBytesCore,
        static_cast<double>(s.blockBytes) * static_cast<double>(factor));
  }

  auto hasSamePtrStore = [&]() {
    std::map<uint64_t, int> grpCounts;
    for (const auto &s : stores)
      if (s.basePointerId != 0)
        grpCounts[s.basePointerId]++;
    for (const auto &[id, cnt] : grpCounts)
      if (cnt >= 2)
        return true;
    return false;
  };

  // ---- Loop Stage (Layer 3 + 4 + 5) ----
  if (isLoop) {
    const bool isStoreOnly = loads.empty();
    const bool sameP = hasSamePtrStore();
    double mainBytes = 0.0;
    double nlEff = 0.0, nsEff = 0.0;
    std::string dtype = "fp32";
    bool s2d = false;
    bool hasDyn = false, dynPart = false, hasOther = false;
    ContiguousMaskKind mainMask = ContiguousMaskKind::None;

    if (isStoreOnly) {
      const auto *mainS = &stores.front();
      double sumS = 0.0;
      for (const auto &s : stores) {
        sumS += static_cast<double>(s.bytes);
        if (s.bytes > mainS->bytes)
          mainS = &s;
        hasDyn |= isDynMaskKind(s.maskKind);
        s2d |= s.isStride2D;
      }
      mainBytes = static_cast<double>(mainS->bytes);
      nsEff = std::max(1.0, sumS / std::max(1.0, mainBytes));
      dtype = dtypeNameFromOp(*mainS);
      mainMask = hasDyn ? ContiguousMaskKind::DynAllTrue : mainS->maskKind;
    } else {
      const auto *mainL = &loads.front();
      double sumL = 0.0, sumS = 0.0;
      for (const auto &l : loads) {
        sumL += static_cast<double>(l.bytes);
        if (l.bytes > mainL->bytes)
          mainL = &l;
        hasDyn |= isDynMaskKind(l.maskKind);
        if (isDynMaskKind(l.maskKind))
          hasOther |= l.hasMaskOther;
        if (l.maskKind == ContiguousMaskKind::DynPart)
          dynPart = true;
        s2d |= l.isStride2D;
      }
      bool anyStoreDep = false;
      for (const auto &s : stores) {
        sumS += static_cast<double>(s.bytes);
        hasDyn |= isDynMaskKind(s.maskKind);
        anyStoreDep |= s.depOnLoad;
      }
      mainBytes = static_cast<double>(mainL->bytes);
      nlEff = std::max(1.0, sumL / std::max(1.0, mainBytes));
      nsEff = stores.empty() ? 0.0 : (sumS / std::max(1.0, mainBytes));
      dtype = dtypeNameFromOp(*mainL);
      mainMask = hasDyn ? (dynPart ? ContiguousMaskKind::DynPart
                                   : ContiguousMaskKind::DynAllTrue)
                        : mainL->maskKind;

      const double bCore = mainBytes * static_cast<double>(factor);
      const bool hasStore = !stores.empty();
      double a1 = 0.0, b1 = 0.0;
      if (hasStore && !anyStoreDep && !hasReduction) {
        // Independent load + store loop (store does not depend on load).
        const auto abLd = loopABG1(params, mode, false, false, bCore, rEff,
                                   isCold, nlEff, 0.0, false, dtype, s2d,
                                   mainMask, productionAutoBlockify, false,
                                   hasDyn, dynPart, hasOther);
        const auto abSt = loopABG1(params, mode, true, false, bCore, rEff,
                                   isCold, 0.0, nsEff, sameP, dtype, s2d,
                                   mainMask, productionAutoBlockify, false,
                                   hasDyn, dynPart, hasOther);
        if (mode == StageMode::SIMT && rEff >= 64.0) {
          b1 = (abLd.second + abSt.second) * 0.90;
          a1 = abLd.first + abSt.first * 0.50;
        } else {
          const double leak = (mode == StageMode::SIMD) ? 0.15 : 0.30;
          b1 = std::max(abLd.second, abSt.second) +
               leak * std::min(abLd.second, abSt.second);
          a1 = std::max(abLd.first, abSt.first) +
               0.30 * std::min(abLd.first, abSt.first);
        }
      } else {
        const auto ab = loopABG1(params, mode, false, hasStore, bCore, rEff,
                                 isCold, nlEff, nsEff, sameP, dtype, s2d,
                                 mainMask, productionAutoBlockify, hasReduction,
                                 hasDyn, dynPart, hasOther);
        a1 = ab.first;
        b1 = ab.second;
      }

      const double rB = std::max(1.0, nlEff) * bCore;
      const double wB = hasStore ? std::max(1.0, nsEff) * bCore : 0.0;
      const double chipW =
          static_cast<double>(gPhys) * static_cast<double>(kIters) * wB;

      auto evalLoopWave = [&](int64_t ga) {
        const double bW = oneWaveRoofline(params, mode, b1, ga, rB, wB, true,
                                          isCold, chipW, rEff, bCore,
                                          isMultiWave);
        const double aW = oneWaveRoofline(params, mode, a1, ga, rB, wB, false,
                                          isCold, chipW, rEff, bCore,
                                          isMultiWave);
        return aW + bW * static_cast<double>(kIters);
      };

      double winNs = evalLoopWave(gAct);
      double totNs =
          (gPhys <= pCores)
              ? winNs
              : (static_cast<double>(fullWaves) * evalLoopWave(pCores) +
                 (remCores > 0 ? evalLoopWave(remCores) : 0.0));
      if (isCold && hasReduction && stores.empty() && gPhys >= 48 &&
          kIters >= 8 && bCore <= 8192.0 && params.redFirstWaveRampNs > 0.0) {
        totNs += params.redFirstWaveRampNs;
        if (gPhys <= pCores)
          winNs += params.redFirstWaveRampNs;
      }
      if (mode == StageMode::SIMT && factor > 1) {
        const double mult = sbLoopMult(params, factor, bCore, isCold, false,
                                       productionAutoBlockify, hasReduction);
        winNs *= mult;
        totNs *= mult;
      }
      out.waveWindowCycles = winNs;
      out.totalCycles = totNs;
      return out;
    }

    const double bCore = mainBytes * static_cast<double>(factor);
    const bool hasStore = !isStoreOnly && !stores.empty();
    const auto ab = loopABG1(params, mode, isStoreOnly, hasStore, bCore, rEff,
                             isCold, nlEff, nsEff, sameP, dtype, s2d, mainMask,
                             productionAutoBlockify, hasReduction, hasDyn,
                             dynPart, hasOther);
    const double a1 = ab.first;
    const double b1 = ab.second;

    const double rB = isStoreOnly ? 0.0 : std::max(1.0, nlEff) * bCore;
    const double wB = (hasStore || isStoreOnly) ? std::max(1.0, nsEff) * bCore
                                                : 0.0;
    const double chipW =
        static_cast<double>(gPhys) * static_cast<double>(kIters) * wB;

    auto evalLoopWave = [&](int64_t ga) {
      const double bW = oneWaveRoofline(params, mode, b1, ga, rB, wB, true,
                                        isCold, chipW, rEff, bCore,
                                        isMultiWave);
      const double aW = oneWaveRoofline(params, mode, a1, ga, rB, wB, false,
                                        isCold, chipW, rEff, bCore,
                                        isMultiWave);
      return aW + bW * static_cast<double>(kIters);
    };

    double winNs = evalLoopWave(gAct);
    double totNs = (gPhys <= pCores)
                       ? winNs
                       : (static_cast<double>(fullWaves) * evalLoopWave(pCores) +
                          (remCores > 0 ? evalLoopWave(remCores) : 0.0));
    if (isCold && hasReduction && stores.empty() && gPhys >= 48 &&
        kIters >= 8 && bCore <= 8192.0 && params.redFirstWaveRampNs > 0.0) {
      totNs += params.redFirstWaveRampNs;
      if (gPhys <= pCores)
        winNs += params.redFirstWaveRampNs;
    }
    if (mode == StageMode::SIMT && factor > 1) {
      const double mult = sbLoopMult(params, factor, bCore, isCold, isStoreOnly,
                                     productionAutoBlockify, hasReduction);
      winNs *= mult;
      totNs *= mult;
    }
    out.waveWindowCycles = winNs;
    out.totalCycles = totNs;
    return out;
  }

  // ---- Straight-Line Stage (Layer 1 + 2 + 4 + 5 + 6) ----
  double t1 = 0.0;
  if (mode == StageMode::SIMD) {
    const auto &m = params.simd;
    double tLd = 0.0;
    if (!loads.empty()) {
      tLd = simdSingle(params, false, rBytesCore, isCold) +
            static_cast<double>(loads.size() - 1) * m.deltaLoadNs;
      for (const auto &l : loads) {
        if (l.hasMaskOther && (l.maskKind == ContiguousMaskKind::StatPart ||
                               l.maskKind == ContiguousMaskKind::DynPart)) {
          tLd += evalSimdMaskFill(
              params,
              static_cast<double>(l.blockBytes) * static_cast<double>(factor));
        }
      }
    }
    double tSt = 0.0;
    if (!stores.empty()) {
      std::map<uint64_t, llvm::SmallVector<double, 4>> groups;
      double diffBytes = 0.0;
      int64_t diffCnt = 0;
      for (const auto &s : stores) {
        const double sb =
            static_cast<double>(s.bytes) * static_cast<double>(factor);
        if (s.basePointerId == 0) {
          diffBytes += sb;
          ++diffCnt;
        } else {
          groups[s.basePointerId].push_back(sb);
        }
      }
      for (const auto &[gid, blist] : groups) {
        if (blist.size() == 1) {
          diffBytes += blist.front();
          ++diffCnt;
        } else {
          double sumSingle = 0.0;
          for (double sb : blist)
            sumSingle += simdSingle(params, true, sb, isCold);
          tSt += sumSingle * m.samePtrScale;
        }
      }
      if (diffCnt > 0) {
        tSt += simdSingle(params, true, diffBytes, isCold) +
               static_cast<double>(diffCnt - 1) * m.deltaStoreDiffNs;
      }
    }
    bool dep = false;
    for (const auto &s : stores)
      dep |= s.depOnLoad;
    if (!loads.empty() && !stores.empty()) {
      t1 = dep ? (tLd + tSt * m.depStoreWeight)
               : (std::max(tLd, tSt) + m.indepOverlapLeak * std::min(tLd, tSt));
    } else {
      t1 = tLd + tSt;
    }
    const double chipW = static_cast<double>(gPhys) * wBytesCore;
    auto evalWave = [&](int64_t ga) {
      return oneWaveRoofline(params, StageMode::SIMD, t1, ga, rBytesCore,
                             wBytesCore, false, isCold, chipW, rEff,
                             maxOpBytesCore, isMultiWave);
    };
    out.waveWindowCycles = evalWave(gAct);
    out.totalCycles =
        (gPhys <= pCores)
            ? out.waveWindowCycles
            : (static_cast<double>(fullWaves) * evalWave(pCores) +
               (remCores > 0 ? evalWave(remCores) : 0.0));
    return out;
  }

  // SIMT straight-line
  const auto &m = params.simt;
  auto simtEffBytes = [](const ContiguousOpDesc &op) -> double {
    // Statically known partial mask (StatPart) executes only active lanes.
    return (op.maskKind == ContiguousMaskKind::StatPart)
               ? static_cast<double>(op.bytes)
               : static_cast<double>(op.blockBytes);
  };
  bool anyStride2D = false;
  for (const auto &l : loads)
    anyStride2D |= l.isStride2D;
  for (const auto &s : stores)
    anyStride2D |= s.isStride2D;
  // Tiny (<512B) tiles only activate ceil(bytes/128) warps rather than all rEff.
  const double effR =
      (maxOpBytesCore < 512.0)
          ? std::min(rEff, std::max(1.0, std::ceil(maxOpBytesCore / 128.0)))
          : rEff;
  double tLd = 0.0;
  if (!loads.empty()) {
    const auto *mainL = &loads.front();
    double sumBlockB = 0.0;
    for (const auto &l : loads) {
      const double lb = simtEffBytes(l);
      sumBlockB += lb;
      if (lb > simtEffBytes(*mainL))
        mainL = &l;
    }
    const double mainLB = simtEffBytes(*mainL);
    const double bMain = mainLB * static_cast<double>(factor);
    const double iMain = std::max(1.0, bMain / (128.0 * effR));
    const double t1L =
        simtSingle(params, SimtOpKind::Load, effR, iMain, isCold,
                   isDynMaskKind(mainL->maskKind), dtypeNameFromOp(*mainL),
                   mainL->isStride2D);
    const double nlEff = sumBlockB / std::max(1.0, mainLB);
    int64_t nSmall = 0;
    for (const auto &l : loads)
      if (simtEffBytes(l) < 0.25 * mainLB)
        ++nSmall;
    if (nlEff <= 1.05) {
      tLd = t1L + static_cast<double>(nSmall) * 20.0;
    } else {
      double alpha = m.loadAlphaLowI;
      if (effR >= 64.0 && iMain >= 4.0)
        alpha = m.loadAlphaW64Spill;
      else if (iMain >= 8.0 && effR <= 8.0 && nlEff >= 3.0)
        alpha = m.loadAlphaHighINl4;
      else if (iMain >= 8.0)
        alpha = m.loadAlphaHighI;
      tLd = t1L * (1.0 + alpha * (nlEff - 1.0)) +
            static_cast<double>(nSmall) * 20.0;
    }
  }

  bool dep = false;
  for (const auto &s : stores)
    dep |= s.depOnLoad;

  double tSt = 0.0;
  if (!stores.empty()) {
    llvm::SmallVector<ContiguousOpDesc, 8> sSorted(stores.begin(),
                                                   stores.end());
    std::stable_sort(sSorted.begin(), sSorted.end(),
                     [&](const ContiguousOpDesc &a, const ContiguousOpDesc &b) {
                       return simtEffBytes(a) > simtEffBytes(b);
                     });
    const auto &s0 = sSorted.front();
    const double b0 = simtEffBytes(s0) * static_cast<double>(factor);
    const double i0 = std::max(1.0, b0 / (128.0 * effR));
    const double tComp0 =
        simtSingle(params, SimtOpKind::StoreComp, effR, i0, isCold,
                   isDynMaskKind(s0.maskKind), dtypeNameFromOp(s0),
                   s0.isStride2D);
    const double tSus0 =
        simtSingle(params, SimtOpKind::StoreSus, effR, i0, isCold,
                   isDynMaskKind(s0.maskKind), dtypeNameFromOp(s0),
                   s0.isStride2D);
    // Small-I final store drain overlaps partially with kernel epilogue;
    // large-I (>=8) is drain/bandwidth bound.
    double drainW = 1.0;
    if (!loads.empty() && dep) {
      drainW = (i0 <= 2.0) ? 0.55
                           : ((i0 >= 8.0) ? 1.0 : (0.55 + 0.45 * (i0 - 2.0) / 6.0));
    }
    tSt = tSus0 + drainW * std::max(0.0, tComp0 - tSus0);
    int64_t nsBig = 1;
    for (size_t idx = 1; idx < sSorted.size(); ++idx) {
      const auto &si = sSorted[idx];
      const double bi = simtEffBytes(si) * static_cast<double>(factor);
      if (bi < 0.25 * b0) {
        tSt += 25.0;
      } else {
        ++nsBig;
        const double ii = std::max(1.0, bi / (128.0 * effR));
        tSt += simtSingle(params, SimtOpKind::StoreSus, effR, ii, isCold,
                          isDynMaskKind(si.maskKind), dtypeNameFromOp(si),
                          si.isStride2D) *
               m.storeSusScale;
      }
    }
    if (effR >= 64.0 && i0 >= 4.0 && nsBig >= 2)
      tSt *=
          (1.0 + m.w64MultiStoreSpillPerOp * static_cast<double>(nsBig - 1));
  }

  if (!loads.empty() && !stores.empty()) {
    const double iRef = std::max(1.0, maxOpBytesCore / (128.0 * effR));
    if (effR >= 64.0 && iRef >= 4.0 && !dep)
      t1 = (tLd + tSt) * m.w64IndepSpillMult;
    else if (dep)
      t1 = tLd + tSt * m.depStoreWeight;
    else
      t1 = std::max(tLd, tSt) + m.indepOverlapLeak * std::min(tLd, tSt);
  } else {
    t1 = tLd + tSt;
  }

  const double chipW = static_cast<double>(gPhys) * wBytesCore;
  auto evalWave = [&](int64_t ga) {
    return oneWaveRoofline(params, StageMode::SIMT, t1, ga, rBytesCore,
                           wBytesCore, false, isCold, chipW, effR,
                           maxOpBytesCore, isMultiWave, anyStride2D);
  };
  out.waveWindowCycles = evalWave(gAct);
  out.totalCycles =
      (gPhys <= pCores)
          ? out.waveWindowCycles
          : (static_cast<double>(fullWaves) * evalWave(pCores) +
             (remCores > 0 ? evalWave(remCores) : 0.0));
  if (factor > 1 && isCold && params.sb.straightLineLog2fSlope > 0.0) {
    const double sbSlMult =
        1.0 + params.sb.straightLineLog2fSlope *
                  std::log2(static_cast<double>(factor));
    out.waveWindowCycles *= sbSlMult;
    out.totalCycles *= sbSlMult;
  }
  return out;
}

double ContiguousMemoryCostModel::evaluateDotLdstKernel(
    const ContiguousMemoryParameters &params, StageMode mode,
    const DotLdstQuery &q) {
  const double BM = static_cast<double>(std::max<int64_t>(1, q.bm));
  const double BN = static_cast<double>(std::max<int64_t>(1, q.bn));
  const double BK = static_cast<double>(std::max<int64_t>(1, q.bk));
  const double K = static_cast<double>(std::max<int64_t>(1, q.kIters));
  const double g = static_cast<double>(std::max<int64_t>(1, q.grid));
  const double F = static_cast<double>(std::max<int64_t>(1, q.superblockFactor));
  const double W = static_cast<double>(std::max<int64_t>(1, q.numWarps));
  const double cold = q.isCold ? 1.0 : 0.0;
  const double flops = 2.0 * BM * BN * BK;
  const double inElemBytes =
      static_cast<double>(std::max<int64_t>(1, q.inElemBytes));
  const double bA = BM * BK * inElemBytes;
  const double bB = BK * BN * inElemBytes;
  const double bOut =
      BM * BN * static_cast<double>(std::max<int64_t>(1, q.outElemBytes));
  const double bBias = q.hasBiasLoad ? q.biasBytes : 0.0;
  const double nHoistA = static_cast<double>(q.nHoistA);
  const double nHoistB = static_cast<double>(q.nHoistB);
  const double nLoopA = static_cast<double>(q.nLoopA);
  const double nLoopB = static_cast<double>(q.nLoopB);
  const double nStores = static_cast<double>(std::max<int64_t>(1, q.nStores));
  const double bLoopLd = nLoopA * bA + nLoopB * bB;
  const double bHoistLd = nHoistA * bA + nHoistB * bB;
  const double totReadMb =
      g * (bHoistLd + (K > 1.0 ? K * bLoopLd : 0.0) + bBias) /
      (1024.0 * 1024.0);

  if (mode == StageMode::SIMD) {
    const ContiguousMemoryParameters::DotLdstSimdParams &p =
        (q.inDtype == DotInputDtype::F32Ieee && params.dotLdst.hasF32Ieee)
            ? params.dotLdst.f32IeeeSimd
            : ((q.inDtype == DotInputDtype::F32Tf32 &&
                params.dotLdst.hasF32Tf32)
                   ? params.dotLdst.f32Tf32Simd
                   : ((q.inDtype == DotInputDtype::Int8 &&
                       params.dotLdst.hasInt8)
                          ? params.dotLdst.int8Simd
                          : params.dotLdst.simd));
    const double mcFrac = (g <= 1.0) ? 0.0 : std::min(1.0, (g - 1.0) / 27.0);
    const double waves56 = std::max(1.0, std::ceil(g / 56.0));
    const double coreLoadScale = (g <= 1.0) ? 0.0 : std::min(1.0, g / 56.0);

    const double coldHbm =
        cold * std::min(1.0, std::max(0.0, (totReadMb - 0.08) / 0.80));
    const double coldG1 = cold;
    const double coldEff = coldG1 * (1.0 - mcFrac) + coldHbm * mcFrac;

    const double tLaunch =
        (p.launch1Hot + cold * (p.launch1Cold - p.launch1Hot)) +
        mcFrac * (p.mcSyncHot + coldHbm * (p.mcSyncCold - p.mcSyncHot));

    const double tMacBase = p.macG1 + mcFrac * (p.macMc - p.macG1);
    const double tMac =
        tMacBase +
        p.macSqrtFlop * std::max(0.0, std::sqrt(flops) - std::sqrt(8192.0));

    auto gmToL1Cost = [&](double nbytes) -> double {
      if (nbytes <= 0.0)
        return 0.0;
      const double latG1 = p.l1LatG1Hot + coldG1 * (p.l1LatG1Cold - p.l1LatG1Hot);
      const double latMc =
          p.l1LatMcHot + coldHbm * (p.l1LatMcCold - p.l1LatMcHot);
      const double lat = latG1 * (1.0 - mcFrac) + latMc * mcFrac;
      const double bwMc =
          p.l1BwHotPerWave + coldHbm * (p.l1BwColdPerWave - p.l1BwHotPerWave);
      const double bw = 190.0 * (1.0 - coreLoadScale) + bwMc * coreLoadScale;
      return lat + nbytes / std::max(bw, 1.0);
    };

    double tD1Wave = 0.0;
    if (K > 1.0) {
      const double tKLd = gmToL1Cost(bLoopLd);
      const double tIter = (bLoopLd > 0.0) ? std::max(tMac, tKLd) : tMac;
      const double tHoist = 0.25 * gmToL1Cost(bHoistLd);
      tD1Wave = tHoist + K * tIter;
    } else {
      const double tSlLd = gmToL1Cost(bHoistLd);
      const double slScale = 1.0 - mcFrac * (1.0 - p.k1WaveScale);
      tD1Wave = slScale * std::max(tMac, tSlLd) +
                (coldEff * p.slColdWaveLat * mcFrac);
    }

    const double tStoreOne = p.fixLat + bOut / std::max(p.fixBw, 1.0);
    double tD23Wave = 0.0;
    if (q.isEpilogue) {
      const double cvScale = std::min(1.0, bOut / 4096.0);
      tD23Wave = (tStoreOne + cvScale * p.epiCvLat +
                  bOut / std::max(p.epiCvBw, 1.0)) *
                 (1.0 + 0.15 * coldEff);
      if (q.hasBiasLoad) {
        const double bwBias =
            (mcFrac > 0.5) ? ((coldHbm > 0.5) ? 26.0 : 95.0) : 160.0;
        tD23Wave += (bBias / bwBias) *
                    (1.0 + coldEff * (p.epiBiasColdMult - 1.0));
      }
    } else {
      tD23Wave = nStores * tStoreOne * (1.0 + 0.25 * coldEff);
    }

    double waveEff = (g > 1.0 && g <= 28.0) ? 0.55 : waves56;
    if (g <= 1.0)
      waveEff = 1.0;

    const double tBody =
        waveEff * (tD1Wave + tD23Wave) + (q.isCastF16 ? p.castF16Cv : 0.0);
    if (mcFrac > 0.5 && K > 1.0) {
      return tLaunch +
             std::max(0.0, tBody - 0.35 * (p.mcSyncHot +
                                           coldHbm * (p.mcSyncCold - p.mcSyncHot)));
    }
    return tLaunch + tBody;
  }

  // ---- SIMT (AIV Vector Cores, F=1/2/4, W=4/8/16) ----
  const bool isF32OrInt8 = (q.inDtype != DotInputDtype::F16);
  const ContiguousMemoryParameters::DotLdstSimtParams &p =
      ((q.inDtype == DotInputDtype::F32Ieee ||
        q.inDtype == DotInputDtype::F32Tf32) &&
       (params.dotLdst.hasF32Ieee || params.dotLdst.hasF32Tf32))
          ? params.dotLdst.f32Simt
          : ((q.inDtype == DotInputDtype::Int8 && params.dotLdst.hasInt8)
                 ? params.dotLdst.int8Simt
                 : params.dotLdst.simt);
  const double nPhysProgs = std::ceil(g / F);
  const double waves = std::max(1.0, std::ceil(nPhysProgs / 56.0));
  const double cAct = std::min(56.0, nPhysProgs);
  const double hbmSizeRamp =
      std::min(1.0, std::max(0.0, (totReadMb - 0.10) / 0.70));
  const double coldMcRamp =
      (g <= 1.0) ? 0.0 : std::sqrt(cAct / 56.0) * hbmSizeRamp;
  const double wColdHide = 1.0 / std::sqrt(std::max(1.0, W / 4.0));
  const double mcFrac = (g <= 1.0) ? 0.0 : std::min(1.0, cAct / 28.0);
  const double log2F = std::log2(F);

  const double tLaunch = (p.launchHot + cold * (p.launchCold - p.launchHot)) +
                         mcFrac * p.mcSync + p.launchFStep * log2F;

  double tFmaF1 = 0.0;
  const bool useSmallFma =
      isF32OrInt8 ? (BM <= 16.0 && BK <= 16.0) : (flops <= 8192.0);
  if (useSmallFma) {
    tFmaF1 = p.fmaC0 + flops * p.fmaPerFlop16;
  } else {
    const double aspect = std::max(0.0, BN / BM - 1.0);
    tFmaF1 = p.fmaC0 + flops * p.fmaPerFlopBig * (1.0 + p.fmaN32Extra * aspect);
    if (flops >= 200000.0)
      tFmaF1 *= 0.80;
  }

  const double activeFrac = std::min(1.0, g / std::max(1.0, F));
  const double predBlend = 0.45 + 0.55 * activeFrac;
  const double tileLog = std::max(0.0, std::log2(std::max(256.0, BM * BN) / 256.0));
  const double overF4 = std::max(1.0, F / 4.0);
  double fFmaScale = 1.0;
  if (F <= 1.0) {
    fFmaScale = 1.0;
  } else if (F <= 2.0) {
    fFmaScale =
        1.0 + predBlend * ((p.fmaF2Mult - 1.0) + p.fmaSizeF2Slope * tileLog);
  } else {
    fFmaScale =
        (1.0 + predBlend * ((p.fmaF4Mult - 1.0) + p.fmaSizeF4Slope * tileLog)) *
        overF4;
  }
  const double wScale =
      1.0 / (1.0 + p.fmaWGain * std::max(0.0, std::log2(W / 4.0)));
  const double tFma = tFmaF1 * fFmaScale * wScale;

  auto ldACost = [&]() -> double {
    const double baseHot = p.ldaHot0 + bA / std::max(p.ldaHotBw, 0.5);
    const double hide = (flops >= 65536.0 && BM <= 32.0)
                            ? 0.15
                            : ((flops >= 65536.0) ? 0.35 : 1.0);
    const double fSc = (1.0 + 0.25 * log2F) * overF4;
    return (baseHot * hide + cold * coldMcRamp * wColdHide * p.ldaColdAdd) * fSc;
  };

  auto ldBCost = [&](bool isSl) -> double {
    double perKrow = p.ldbKrow16;
    if (BN <= 16.0) {
      perKrow = p.ldbKrow16;
    } else if (BN <= 32.0) {
      const double tInterp = (BN - 16.0) / 16.0;
      perKrow = p.ldbKrow16 * (1.0 - tInterp) + p.ldbKrow32 * tInterp;
    } else {
      const double tInterp = std::min(1.0, (BN - 32.0) / 32.0);
      perKrow = p.ldbKrow32 * (1.0 - tInterp) + p.ldbKrow64 * tInterp;
    }
    const double bkUnroll =
        1.0 + 0.22 * std::max(0.0, std::min(1.0, (BK - 16.0) / 16.0));
    const double baseHot = BK * perKrow * bkUnroll;
    double fSc = 1.0;
    if (F <= 1.0)
      fSc = 1.0;
    else if (F <= 2.0)
      fSc = p.ldbF2Mult + 0.12 * tileLog;
    else
      fSc = (p.ldbF4Mult + 0.12 * tileLog) * overF4;

    double cMult = isSl ? p.slBColdMult : p.ldbCold56Mult;
    if (isSl && q.isEpilogue)
      cMult = 1.0 + (cMult - 1.0) * p.epiSlColdDiscount;
    const double coldMult =
        1.0 + cold * coldMcRamp * wColdHide * (cMult - 1.0);
    return baseHot * fSc * coldMult;
  };

  double tD1Wave = 0.0;
  if (K > 1.0) {
    double tIter = tFma;
    if (nLoopA > 0.5)
      tIter += ldACost();
    if (nLoopB > 0.5)
      tIter += ldBCost(/*isSl=*/false);
    if (q.isEpilogue && BM * BN >= 1024.0) {
      if (F > 1.5 && F < 2.5)
        tIter *= p.epiKloopF2Mult;
      else
        tIter *= p.epiKloopF14Mult;
    }
    double tHoist = 0.0;
    if (nHoistA > 0.5)
      tHoist += ldACost();
    if (nHoistB > 0.5)
      tHoist += ldBCost(/*isSl=*/true);
    tD1Wave = tHoist + K * tIter;
  } else {
    const double slAHide = (flops >= 65536.0 && BM <= 32.0) ? 0.65 : 1.0;
    tD1Wave = tFma +
              slAHide * p.slALat * wColdHide * (1.0 + 0.15 * log2F) * overF4 *
                  (1.0 + 0.65 * cold * coldMcRamp) +
              ldBCost(/*isSl=*/true);
  }

  const double tStOne = (p.stLat + bOut / std::max(p.stBw, 0.5)) *
                        (1.0 + 0.18 * log2F) * overF4 *
                        (1.0 + 0.20 * cold * coldMcRamp);
  const double wsKb = F * (bA + bB + bOut) / 1024.0;
  const double spillThreshKb = isF32OrInt8 ? 64.0 : 56.0;
  const double spillExcess = std::max(0.0, wsKb - spillThreshKb);
  const double spillMcFrac = std::min(1.0, std::max(0.0, (cAct - 14.0) / 42.0));
  const double spillRate =
      p.spillG1Slope * (1.0 - spillMcFrac) + p.spillMcSlope * spillMcFrac;
  double tSpill = 0.0;
  if (isF32OrInt8) {
    tSpill = spillRate * spillExcess * (1.0 + 0.12 * cold);
    if (q.isEpilogue && !q.hasBiasLoad)
      tSpill = 0.0;
    else if (q.isEpilogue && q.hasBiasLoad)
      tSpill *= 0.15;
  } else {
    tSpill = spillRate * spillExcess * (1.0 + 0.55 * (nStores - 1.0)) *
             (1.0 + 0.12 * cold);
    if (q.isEpilogue && !q.hasBiasLoad)
      tSpill *= 0.25;
    else if (q.isEpilogue && q.hasBiasLoad)
      tSpill *= 0.50;
  }

  const double storeMult = 1.0 + 0.15 * std::max(0.0, nStores - 1.0);
  double tD23Wave = storeMult * tStOne + tSpill;
  if (q.isEpilogue && K <= 1.0) {
    tD23Wave = std::max(
        0.0, tD23Wave - p.epiHotCredit * (1.0 + 0.3 * tileLog) *
                            (1.0 + 0.65 * log2F));
  }
  if (q.hasBiasLoad) {
    const double bwBi =
        (q.isCold && coldMcRamp > 0.3) ? p.epiBiasColdBw : p.epiBiasHotBw;
    tD23Wave += (bBias / std::max(bwBi, 0.5)) * (1.0 + 0.05 * log2F);
  }

  return tLaunch + waves * (tD1Wave + tD23Wave);
}
