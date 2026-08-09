/**
 * @file adc_linearity.hpp
 * @brief Pure helpers for the ADC-linearity diagnostic.
 *
 * Inputs are event-quality counts, calibrated signals and targets, or vectors
 * of scan points and uncertainties.  The functions return ADC fractions,
 * reconstructed-energy ratios, and weighted straight-line fit parameters; this
 * header performs no file I/O.
 *
 * Build with `make build/analyze_adc_linearity build/test_adc_linearity` and
 * run the complete study with `./run_adc_linearity.sh [options]`.  These helpers
 * support a calibration-closure study and are not a nominal reconstruction API.
 */
#ifndef EEE_MCAL_ADC_LINEARITY_HPP
#define EEE_MCAL_ADC_LINEARITY_HPP

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace adc_linearity {

struct WeightedLineFit {
  bool valid = false;
  std::size_t points = 0U;
  int ndf = 0;
  double intercept = std::numeric_limits<double>::quiet_NaN();
  double intercept_error = std::numeric_limits<double>::quiet_NaN();
  double slope = std::numeric_limits<double>::quiet_NaN();
  double slope_error = std::numeric_limits<double>::quiet_NaN();
  double covariance = std::numeric_limits<double>::quiet_NaN();
  double chi2 = std::numeric_limits<double>::quiet_NaN();
  double chi2_ndf = std::numeric_limits<double>::quiet_NaN();
};

inline double adc_fraction(const std::size_t no_tot_events,
                           const std::size_t evaluated_events) {
  if (evaluated_events == 0U || no_tot_events > evaluated_events) {
    throw std::invalid_argument("invalid ADC-region event counts");
  }
  return static_cast<double>(no_tot_events) /
         static_cast<double>(evaluated_events);
}

inline bool passes_adc_fraction(const std::size_t no_tot_events,
                                const std::size_t evaluated_events,
                                const double threshold) {
  if (!std::isfinite(threshold) || threshold < 0.0 || threshold >= 1.0) {
    throw std::invalid_argument("ADC-fraction threshold must be in [0,1)");
  }
  return adc_fraction(no_tot_events, evaluated_events) > threshold;
}

inline double reconstructed_energy(const double calibrated_signal,
                                   const double calibration_target) {
  if (!std::isfinite(calibrated_signal) ||
      !std::isfinite(calibration_target) || !(calibration_target > 0.0)) {
    throw std::invalid_argument("invalid calibrated signal or target");
  }
  return calibrated_signal / calibration_target;
}

inline WeightedLineFit weighted_line_fit(const std::vector<double>& x,
                                         const std::vector<double>& y,
                                         const std::vector<double>& error) {
  WeightedLineFit result;
  result.points = x.size();
  if (x.size() != y.size() || x.size() != error.size() || x.size() < 2U) {
    return result;
  }
  double sum_w = 0.0;
  double sum_wx = 0.0;
  double sum_wy = 0.0;
  double sum_wxx = 0.0;
  double sum_wxy = 0.0;
  for (std::size_t index = 0U; index < x.size(); ++index) {
    if (!std::isfinite(x[index]) || !std::isfinite(y[index]) ||
        !std::isfinite(error[index]) || !(error[index] > 0.0)) {
      return result;
    }
    const double weight = 1.0 / (error[index] * error[index]);
    sum_w += weight;
    sum_wx += weight * x[index];
    sum_wy += weight * y[index];
    sum_wxx += weight * x[index] * x[index];
    sum_wxy += weight * x[index] * y[index];
  }
  const double denominator = sum_w * sum_wxx - sum_wx * sum_wx;
  if (!std::isfinite(denominator) || !(denominator > 0.0)) {
    return result;
  }
  result.slope = (sum_w * sum_wxy - sum_wx * sum_wy) / denominator;
  result.intercept =
      (sum_wxx * sum_wy - sum_wx * sum_wxy) / denominator;
  result.slope_error = std::sqrt(sum_w / denominator);
  result.intercept_error = std::sqrt(sum_wxx / denominator);
  result.covariance = -sum_wx / denominator;
  result.chi2 = 0.0;
  for (std::size_t index = 0U; index < x.size(); ++index) {
    const double residual =
        y[index] - (result.intercept + result.slope * x[index]);
    result.chi2 += residual * residual / (error[index] * error[index]);
  }
  result.ndf = static_cast<int>(x.size()) - 2;
  result.chi2_ndf =
      result.ndf > 0
          ? result.chi2 / static_cast<double>(result.ndf)
          : std::numeric_limits<double>::quiet_NaN();
  result.valid = std::isfinite(result.intercept) &&
                 std::isfinite(result.intercept_error) &&
                 std::isfinite(result.slope) &&
                 std::isfinite(result.slope_error) &&
                 std::isfinite(result.chi2);
  return result;
}

}  // namespace adc_linearity

#endif
