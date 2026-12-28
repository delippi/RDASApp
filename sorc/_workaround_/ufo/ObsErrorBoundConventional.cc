/*
 * (C) Copyright 2023 NOAA/NWS/NCEP/EMC
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#include "ufo/filters/obsfunctions/ObsErrorBoundConventional.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "eckit/exception/Exceptions.h"
#include "ioda/ObsDataVector.h"
#include "oops/util/IntSetParser.h"
#include "oops/util/Logger.h"
#include "oops/util/missingValues.h"
#include "ufo/filters/ObsFilterData.h"
#include "ufo/filters/Variable.h"
#include "ufo/GeoVaLs.h"
#include "ufo/utils/Constants.h"
#include "ufo/utils/PiecewiseLinearInterpolation.h"
#include "ufo/utils/StringUtils.h"
#include "ufo/variabletransforms/Formulas.h"

namespace ufo {

namespace {
const char qsatName[] = "saturation_water_vapor_mixing_ratio_wrt_moist_air";
}  // namespace

static ObsFunctionMaker<ObsErrorBoundConventional> makerSteps_("ObsErrorBoundConventional");
// -----------------------------------------------------------------------------

ObsErrorBoundConventional::ObsErrorBoundConventional(const eckit::LocalConfiguration & conf)
  : invars_() {
  oops::Log::trace() << "ObsErrorBoundConventional constructor" << std::endl;
  // Check options
  options_.reset(new ObsErrorBoundConventionalParameters());
  options_->deserialize(conf);

  if (options_->obserrBoundMin.value() > options_->obserrBoundMax.value()) {
    throw eckit::BadValue(
      "obserr_bound_min must be less than obserr_bound_max",
      Here());
  }

  const std::string obsvar = options_->obsvar.value();
  invars_ += Variable("ObsErrorData/" + obsvar);

  if (options_->scaleByQsat.value()) {
    invars_ += Variable("ObsType/" + obsvar);
    invars_ += Variable("MetaData/pressure");
    invars_ += Variable("GeoVaLs/air_pressure");
    const std::string profile = options_->requestQSat.value() ? qsatName : "air_temperature";
    invars_ += Variable("GeoVaLs/" + profile);
  }
}

// -----------------------------------------------------------------------------

ObsErrorBoundConventional::~ObsErrorBoundConventional() {
  oops::Log::trace() << "ObsErrorBoundConventional destructor" << std::endl;
}

// -----------------------------------------------------------------------------

void ObsErrorBoundConventional::compute(const ObsFilterData & in,
                                  ioda::ObsDataVector<float> & out) const {
  oops::Log::trace() << "ObsErrorBoundConventional compute start" << std::endl;
  // Get dimensions
  size_t nlocs = in.nlocs();
  const std::string obsvar = options_->obsvar.value();
  const bool scale_by_qsat = options_->scaleByQsat.value();

  // Get observation error bounds from options
  const float &obserr_bound_max = options_->obserrBoundMax.value();
  const float &obserr_bound_min = options_->obserrBoundMin.value();
  const float &obserr_bound_factor = options_->obserrBoundFactor.value();
  const float missing = util::missingValue<float>();
  std::vector<float> currentObserr(nlocs);
  in.get(Variable("ObsErrorData/" + obsvar), currentObserr);

  if (!scale_by_qsat) {
    for (size_t iloc = 0; iloc < nlocs; ++iloc) {
      out[0][iloc] = obserr_bound_factor *
                     std::clamp(currentObserr[iloc], obserr_bound_min, obserr_bound_max);
    }
    oops::Log::trace() << "ObsErrorBoundConventional compute complete (unscaled)" << std::endl;
    return;
  }
  if (nlocs == 0) return;

  const bool requestQSat = options_->requestQSat.value();
  const std::string profile = requestQSat ? qsatName : "air_temperature";
  const ufo::GeoVaLs * gvals = in.getGeoVaLs();
  const size_t nlevs = in.nlevs(Variable("GeoVaLs/air_pressure"));
  if (nlevs == 0 || in.nlevs(Variable("GeoVaLs/" + profile)) != nlevs) {
    throw eckit::BadValue("Expected matching nonempty air_pressure and " + profile +
                          " profiles for qsat scaling", Here());
  }

  std::vector<int> itype(nlocs);
  in.get(Variable("ObsType/" + obsvar), itype);
  std::vector<float> ob_pressure(nlocs);
  in.get(Variable("MetaData/pressure"), ob_pressure);

  const double missingDouble = util::missingValue<double>();
  std::vector<float> pressure_gval(nlevs);
  std::vector<float> temperature(requestQSat ? 0 : nlevs);
  std::vector<double> qsat_profile(nlevs);
  std::vector<double> logp_gval(nlevs);

  for (size_t iloc = 0; iloc < nlocs; ++iloc) {
    if (ob_pressure[iloc] == missing ||
        !std::isfinite(ob_pressure[iloc]) ||
        ob_pressure[iloc] <= 0.0f) {
      out[0][iloc] = missing;
      continue;
    }

    gvals->getAtLocation(pressure_gval, oops::Variable{"air_pressure"}, iloc);
    if (requestQSat) {
      gvals->getAtLocation(qsat_profile, oops::Variable{qsatName}, iloc);
    } else {
      gvals->getAtLocation(temperature, oops::Variable{"air_temperature"}, iloc);
    }

    bool validLocation = true;
    for (size_t ilev = 0; ilev < nlevs; ++ilev) {
      if (!requestQSat) {
        const float temp = temperature[ilev];
        if (temp == missing || !std::isfinite(temp) || temp <= 0.0f) {
          validLocation = false;
          break;
        }
        // PressureCheck uses the observation pressure at every model level.
        const float satVaporPres = formulas::SatVaporPres_fromTemp(
            temp, formulas::Formulation::Rogers);
        qsat_profile[ilev] = static_cast<float>(
            Constants::rd_over_rv * satVaporPres / ob_pressure[iloc]);
      }
      if (pressure_gval[ilev] == missing || !std::isfinite(pressure_gval[ilev]) ||
          pressure_gval[ilev] <= 0.0f || qsat_profile[ilev] == missingDouble ||
          !std::isfinite(qsat_profile[ilev]) || qsat_profile[ilev] < 0.0) {
        validLocation = false;
        break;
      }
      logp_gval[ilev] = std::log(pressure_gval[ilev]);
    }

    if (!validLocation) {
      out[0][iloc] = missing;
      continue;
    }

    // The lowest model level is the high-pressure end of the profile.
    const bool surface = itype[iloc] >= 180 && itype[iloc] <= 184;
    const size_t lowest = pressure_gval.front() > pressure_gval.back() ? 0 : nlevs - 1;
    const double qsatVal = surface ? qsat_profile[lowest] :
        PiecewiseLinearInterpolation::interpolate(logp_gval, qsat_profile,
                                                 std::log(ob_pressure[iloc]));
    if (qsatVal == missingDouble ||
        !std::isfinite(qsatVal) ||
        qsatVal < 0.0) {
      out[0][iloc] = missing;
      continue;
    }

    const float lowerBound = obserr_bound_min * static_cast<float>(qsatVal);
    const float upperBound = obserr_bound_max * static_cast<float>(qsatVal);

    out[0][iloc] = obserr_bound_factor *
      std::clamp(currentObserr[iloc], lowerBound, upperBound);
  }

  oops::Log::trace() << "ObsErrorBoundConventional compute complete (scale_by_qsat)" << std::endl;
}

// -----------------------------------------------------------------------------

const ufo::Variables & ObsErrorBoundConventional::requiredVariables() const {
  return invars_;
}

// -----------------------------------------------------------------------------

}  // namespace ufo
