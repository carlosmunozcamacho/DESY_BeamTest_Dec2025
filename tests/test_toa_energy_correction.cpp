#include "toa_energy_correction.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

bool close_to(const double first, const double second,
              const double tolerance = 1.0e-9) {
  return std::abs(first - second) <=
         tolerance *
             std::max(1.0, std::max(std::abs(first), std::abs(second)));
}

template <typename Callable>
bool rejects(Callable callable) {
  try {
    callable();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

double synthetic_energy(const unsigned int code) {
  constexpr double pi = 3.141592653589793238462643383279502884;
  const double phase = 2.0 * pi * static_cast<double>(code) / 1024.0;
  return 100.0 + 4.0 * std::cos(phase) - 2.5 * std::sin(phase) +
         1.25 * std::cos(2.0 * phase) + 0.75 * std::sin(2.0 * phase);
}

}  // namespace

int main() {
  using namespace toa_energy_correction;

  std::array<unsigned int, kSampleCount> toa{};
  AdcToaObservation adc = extract_adc_toa(toa.data());
  assert(adc.absent());
  assert(!adc.usable());

  toa[5] = 1U;
  adc = extract_adc_toa(toa.data());
  assert(adc.usable());
  assert(adc.code == 1U);
  assert(adc.sample == 5);
  assert(adc.total_count == 1);
  assert(adc.signal_window_count == 1);

  toa.fill(0U);
  toa[9] = 1023U;
  adc = extract_adc_toa(toa.data());
  assert(adc.usable());
  assert(adc.code == 1023U);
  assert(adc.sample == 9);

  toa[2] = 17U;
  adc = extract_adc_toa(toa.data());
  assert(adc.multiple());
  assert(adc.total_count == 2);
  assert(adc.signal_window_count == 1);
  assert(!adc.usable());

  toa.fill(0U);
  toa[4] = 51U;
  adc = extract_adc_toa(toa.data());
  assert(adc.total_count == 1);
  assert(adc.signal_window_count == 0);
  assert(!adc.usable());

  toa.fill(0U);
  toa[7] = 1024U;
  adc = extract_adc_toa(toa.data());
  assert(adc.total_count == 1);
  assert(adc.signal_window_count == 1);
  assert(adc.invalid_count == 1);
  assert(!adc.usable());
  assert(rejects([] { extract_adc_toa<unsigned int>(nullptr); }));
  assert(rejects([&toa] { extract_adc_toa(toa.data(), 20, 9, 5); }));

  std::array<unsigned int, kSampleCount> tot{};
  toa.fill(0U);
  tot[7] = 1200U;
  toa[7] = 711U;
  toa[2] = 42U;
  TotMatchedToaObservation matched =
      extract_tot_matched_toa(toa.data(), tot.data());
  assert(matched.usable());
  assert(matched.single_tot());
  assert(matched.code == 711U);
  assert(matched.sample == 7);
  assert(matched.total_toa_count == 2);
  assert(matched.extra_toa_count == 1);
  assert(matched.has_extra_toa());

  toa[2] = 2048U;
  matched = extract_tot_matched_toa(toa.data(), tot.data());
  assert(matched.usable());
  assert(matched.invalid_toa_count == 1);
  assert(matched.has_extra_toa());

  toa[7] = 0U;
  matched = extract_tot_matched_toa(toa.data(), tot.data());
  assert(!matched.usable());
  assert(!matched.toa_present_at_tot);
  assert(matched.extra_toa_count == 1);

  toa[7] = 711U;
  tot[8] = 1300U;
  matched = extract_tot_matched_toa(toa.data(), tot.data());
  assert(matched.multiple_tot());
  assert(!matched.usable());
  assert(rejects([&toa, &tot] {
    extract_tot_matched_toa<unsigned int, unsigned int>(nullptr, tot.data());
  }));

  std::vector<EnergyToaPoint> points;
  for (unsigned int code = 1U; code <= 1023U; code += 16U) {
    points.push_back({code, synthetic_energy(code)});
  }
  FourierFitOptions exact_options;
  exact_options.robust_preclip = false;
  const CircularFourierCorrection exact =
      fit_circular_fourier_correction(points, exact_options);
  assert(exact.valid());
  assert(exact.diagnostics().input_n == points.size());
  assert(exact.diagnostics().n == points.size());
  assert(exact.diagnostics().order == 2);
  assert(exact.diagnostics().bic_improvement > 2.0);
  assert(close_to(exact.diagnostics().r2, 1.0));
  assert(exact.diagnostics().peak_to_peak > 8.0);
  for (const EnergyToaPoint& point : points) {
    assert(close_to(exact.fitted_energy(point.code), point.energy, 1.0e-10));
  }
  assert(close_to(exact.coefficients()[0], 100.0));
  assert(close_to(exact.coefficients()[1], 4.0));
  assert(close_to(exact.coefficients()[2], -2.5));
  assert(close_to(exact.coefficients()[3], 1.25));
  assert(close_to(exact.coefficients()[4], 0.75));

  double mean_correction = 0.0;
  for (const EnergyToaPoint& point : points) {
    mean_correction += exact.correction(point.code);
    assert(close_to(exact.correct_energy(point.energy, point.code),
                    exact.training_prediction_mean(), 1.0e-10));
  }
  mean_correction /= static_cast<double>(points.size());
  assert(close_to(mean_correction, 0.0, 1.0e-10));
  // Codes adjacent to the missing zero code remain adjacent on the circle.
  assert(std::abs(exact.correction(1023U) - exact.correction(1U)) < 0.2);
  assert(std::abs(exact.correction(1023U) - exact.correction(512U)) > 5.0);

  std::vector<EnergyToaPoint> constant;
  for (unsigned int code = 32U; code < 1024U; code += 32U) {
    constant.push_back({code, 17.0});
  }
  const CircularFourierCorrection flat =
      fit_circular_fourier_correction(constant, exact_options);
  assert(flat.valid());
  assert(flat.diagnostics().order == 0);
  assert(close_to(flat.diagnostics().peak_to_peak, 0.0));
  assert(close_to(flat.correction(1U), 0.0));

  std::vector<EnergyToaPoint> contaminated = points;
  contaminated[17].energy += 80.0;
  const CircularFourierCorrection robust =
      fit_circular_fourier_correction(contaminated);
  assert(robust.valid());
  assert(robust.diagnostics().clipped_n >= 1U);
  assert(robust.diagnostics().order == 2);
  assert(close_to(robust.fitted_energy(321U), synthetic_energy(321U),
                  1.0e-8));

  FourierFitOptions impossible_improvement = exact_options;
  impossible_improvement.minimum_bic_improvement = 1.0e9;
  const CircularFourierCorrection forced_constant =
      fit_circular_fourier_correction(points, impossible_improvement);
  assert(forced_constant.valid());
  assert(forced_constant.diagnostics().order == 0);

  const CircularFourierCorrection insufficient =
      fit_circular_fourier_correction({{100U, 5.0}});
  assert(!insufficient.valid());
  assert(rejects([&insufficient] { insufficient.correction(100U); }));
  assert(rejects([&exact] { exact.correction(0U); }));
  assert(rejects([&exact] {
    exact.correct_energy(std::numeric_limits<double>::quiet_NaN(), 10U);
  }));

  FourierFitOptions invalid_options;
  invalid_options.maximum_order = 4;
  assert(rejects([&points, &invalid_options] {
    fit_circular_fourier_correction(points, invalid_options);
  }));

  std::cout << "ToA energy-correction unit tests passed\n";
  return 0;
}
