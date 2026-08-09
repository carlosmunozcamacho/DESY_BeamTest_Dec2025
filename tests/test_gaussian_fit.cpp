#define ADC_CALIBRATION_NO_MAIN
#include "../src/calibrate_adc.cpp"

#include <TMath.h>

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

void append_normal_quantiles(std::vector<double>& values,
                             const int count,
                             const double mean,
                             const double sigma) {
  for (int index = 0; index < count; ++index) {
    const double probability =
        (static_cast<double>(index) + 0.5) / static_cast<double>(count);
    values.push_back(mean + std::sqrt(2.0) * sigma *
                                TMath::ErfInverse(2.0 * probability - 1.0));
  }
}

std::vector<double> bimodal_signals(const double high_peak_mean = 1000.0) {
  std::vector<double> values;
  values.reserve(900U);
  append_normal_quantiles(values, 400, 920.0, 35.0);
  append_normal_quantiles(values, 500, high_peak_mean, 40.0);
  return values;
}

bool close_to(const double lhs,
              const double rhs,
              const double relative_tolerance = 1.0e-10) {
  return std::abs(lhs - rhs) <=
         relative_tolerance * std::max({1.0, std::abs(lhs), std::abs(rhs)});
}

}  // namespace

int main() {
  gROOT->SetBatch(kTRUE);
  TH1::AddDirectory(kFALSE);

  // The lower peak deliberately pulls an unconstrained single Gaussian wide.
  // With ROOT's B fit option, the production parameter limits are enforced.
  // Removing B gives sigma ~= 67.17, above the allowed upper value ~= 53.56,
  // and therefore makes this regression fail.
  const auto values = bimodal_signals();
  const GaussianFitResult fit =
      fit_high_energy_peak(values, 2.0, "test_bounded_bimodal");

  assert(fit.valid);
  assert(fit.status == 0);
  assert(fit.covariance_status >= 2);
  assert(fit.entries == 900U);
  assert(fit.entries_in_range >= 600U);
  assert(fit.peak_seed > 960.0);
  assert(fit.peak_seed < 1010.0);

  const double mean_limit_low = fit.peak_seed - 0.50 * fit.sigma_seed;
  const double mean_limit_high = fit.peak_seed + 0.50 * fit.sigma_seed;
  const double sigma_limit_low = 0.50 * fit.sigma_seed;
  const double sigma_limit_high = 1.50 * fit.sigma_seed;
  const double tolerance = 1.0e-6 * std::max(1.0, fit.sigma_seed);
  assert(fit.mean >= mean_limit_low - tolerance);
  assert(fit.mean <= mean_limit_high + tolerance);
  assert(fit.sigma >= sigma_limit_low - tolerance);
  assert(fit.sigma <= sigma_limit_high + tolerance);
  assert(fit.mean > 960.0);
  assert(fit.mean < 1010.0);
  assert(fit.sigma_at_limit);
  assert(std::string(fit_performance_label(fit)) == "provisional");

  GaussianFitResult quality_fit;
  quality_fit.mean = 1.0;
  quality_fit.sigma = 0.30;
  quality_fit.chi2_ndf = 5.0;
  quality_fit.mean_at_limit = true;
  assert(std::string(fit_performance_label(quality_fit)) == "invalid");

  quality_fit.valid = true;
  quality_fit.mean_at_limit = false;
  assert(std::string(fit_performance_label(quality_fit)) == "recommended");

  quality_fit.mean_at_limit = true;
  assert(std::string(fit_performance_label(quality_fit)) == "provisional");
  quality_fit.mean_at_limit = false;
  quality_fit.sigma_at_limit = true;
  assert(std::string(fit_performance_label(quality_fit)) == "provisional");
  quality_fit.sigma_at_limit = false;
  quality_fit.chi2_ndf =
      std::nextafter(5.0, std::numeric_limits<double>::infinity());
  assert(std::string(fit_performance_label(quality_fit)) == "provisional");
  quality_fit.chi2_ndf = std::numeric_limits<double>::quiet_NaN();
  quality_fit.sigma =
      std::nextafter(0.30, std::numeric_limits<double>::infinity());
  assert(std::string(fit_performance_label(quality_fit)) == "provisional");
  quality_fit.sigma = 0.30;
  assert(std::string(fit_performance_label(quality_fit)) == "recommended");

  // Subset validation must reuse the full-event peak and fit interval rather
  // than rediscovering a potentially different mode in each subset.
  const GaussianFitResult even_fit = fit_high_energy_peak(
      bimodal_signals(995.0), 2.0, "test_anchored_even", &fit);
  const GaussianFitResult odd_fit = fit_high_energy_peak(
      bimodal_signals(1005.0), 2.0, "test_anchored_odd", &fit);
  for (const GaussianFitResult* subset_fit : {&even_fit, &odd_fit}) {
    assert(subset_fit->valid);
    assert(subset_fit->status == 0);
    assert(subset_fit->covariance_status >= 2);
    assert(close_to(subset_fit->peak_seed, fit.mean));
    assert(close_to(subset_fit->sigma_seed, fit.sigma));
    assert(close_to(subset_fit->range_low, fit.range_low));
    assert(close_to(subset_fit->range_high, fit.range_high));
    const double subset_mean_low = fit.mean - 0.50 * fit.sigma;
    const double subset_mean_high = fit.mean + 0.50 * fit.sigma;
    assert(subset_fit->mean >= subset_mean_low - tolerance);
    assert(subset_fit->mean <= subset_mean_high + tolerance);
  }

  std::cout << "Gaussian fit regression passed: seed=" << fit.peak_seed
            << ", sigma_seed=" << fit.sigma_seed << ", mean=" << fit.mean
            << ", sigma=" << fit.sigma << '\n';
  return 0;
}
