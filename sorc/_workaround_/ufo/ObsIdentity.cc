/*
 * (C) Copyright 2021 UK Met Office
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#include "ufo/operators/identity/ObsIdentity.h"

#include <cmath>
#include <ostream>
#include <vector>

#include "eckit/exception/Exceptions.h"
#include "ioda/ObsSpace.h"
#include "ioda/ObsVector.h"

#include "oops/util/Logger.h"
#include "oops/util/missingValues.h"

#include "ufo/GeoVaLs.h"
#include "ufo/ObsDiagnostics.h"
#include "ufo/utils/OperatorUtils.h"  // for getOperatorVariables

namespace ufo {

// -----------------------------------------------------------------------------

static ObsOperatorMaker<ObsIdentity> obsIdentityMaker_("Identity");

namespace {
// FV3 masks the temperatures before interpolation. Normalize each contribution
// separately. Pure stencils and missing inputs keep the usual Identity value.
double coastalTemperature(double regular, float obs, double landWeight,
                          double landSum, double waterSum) {
  constexpr double eps = 1.0e-8;
  const double missing = util::missingValue<double>();
  if (!(landWeight > eps && landWeight < 1.0 - eps) ||
      obs == util::missingValue<float>() || !std::isfinite(obs) ||
      regular == missing || landSum == missing || waterSum == missing ||
      !std::isfinite(regular) || !std::isfinite(landSum) || !std::isfinite(waterSum))
    return regular;
  const double land = landSum / landWeight;
  const double water = waterSum / (1.0 - landWeight);
  return std::abs(obs - water) < std::abs(obs - land) ? water : land;
}
}  // namespace

// -----------------------------------------------------------------------------

ObsIdentity::ObsIdentity(const ioda::ObsSpace &odb, const Parameters_ &parameters)
    : ObsOperatorBase(odb, VariableNameMap(parameters.AliasFile.value(),
                                           parameters.variableMaps.value())),
      obsSpace_(odb), coastlineTemperature_(parameters.coastlineTemperature.value()) {
  oops::Log::trace() << "ObsIdentity constructor start" << std::endl;

  getOperatorVariables(parameters.variables.value(), odb.assimvariables(),
                       operatorVars_, operatorVarIndices_);
  requiredVars_ += nameMap_.convertName(operatorVars_);
  if (coastlineTemperature_) {
    if (!operatorVars_.has("airTemperatureAt2M"))
      throw eckit::BadValue("RRFS coastline temperature requires airTemperatureAt2M", Here());
    requiredVars_.push_back("rrfs_land_weight");
    requiredVars_.push_back("rrfs_land_t2m");
    requiredVars_.push_back("rrfs_water_t2m");
  }
  // Check whether level index 0 is closest to the Earth's surface.
  levelIndexZeroAtSurface_ = parameters.levelIndex0IsClosestToSurface.value();

  oops::Log::trace() << "ObsIdentity constructor done" << std::endl;
}

// -----------------------------------------------------------------------------

ObsIdentity::~ObsIdentity() {
  oops::Log::trace() << "ObsIdentity destructor done" << std::endl;
}

// -----------------------------------------------------------------------------

void ObsIdentity::simulateObs(const GeoVaLs &gv, ioda::ObsVector &ovec,
                              ObsDiagnostics &, const QCFlags_t &) const {
  oops::Log::trace() << "ObsIdentity::simulateObs start" << std::endl;

  std::vector<double> vec(ovec.nlocs());
  for (int jvar : operatorVarIndices_) {
    const oops::Variable varname = nameMap_.convertName(ovec.varnames().variables()[jvar]);
    // Get GeoVaL at the level closest to the Earth's surface.
    if (levelIndexZeroAtSurface_) {
      gv.getAtLevel(vec, varname, 0);
      oops::Log::info() << "WARNING: Bottom up GeoVaLs will eventually be deprecated."
                        << std::endl;
    } else {
      gv.getAtLevel(vec, varname, gv.nlevs(varname) - 1);
    }
    if (coastlineTemperature_ && ovec.varnames().variables()[jvar] == "airTemperatureAt2M") {
      // IODA prefers DerivedObsValue when a terrain correction has been applied.
      std::vector<float> observed(ovec.nlocs());
      obsSpace_.get_db("ObsValue", "airTemperatureAt2M", observed);
      std::vector<double> weight(ovec.nlocs()), land(ovec.nlocs()), water(ovec.nlocs());
      gv.getAtLevel(weight, oops::Variable{"rrfs_land_weight"}, 0);
      gv.getAtLevel(land, oops::Variable{"rrfs_land_t2m"}, 0);
      gv.getAtLevel(water, oops::Variable{"rrfs_water_t2m"}, 0);
      for (size_t i = 0; i < ovec.nlocs(); ++i)
        vec[i] = coastalTemperature(vec[i], observed[i], weight[i], land[i], water[i]);
    }
    for (size_t jloc = 0; jloc < ovec.nlocs(); ++jloc) {
      const size_t idx = jloc * ovec.nvars() + jvar;
      ovec[idx] = vec[jloc];
    }
  }
  oops::Log::trace() << "ObsIdentity::simulateObs done" << std::endl;
}

void ObsIdentity::print(std::ostream & os) const {
  os << "ObsIdentity operator" << std::endl;
}


}  // namespace ufo
