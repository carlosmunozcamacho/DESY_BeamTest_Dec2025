#include "adc_calibration.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

bool close_to(const double lhs, const double rhs, const double tolerance = 1e-12) {
  return std::abs(lhs - rhs) < tolerance;
}

}  // namespace

int main() {
  std::array<std::uint32_t, adc_calibration::kNumSamples> samples{};
  samples.fill(100U);
  samples[0] = 97U;
  samples[1] = 100U;
  samples[2] = 102U;
  samples[3] = 98U;
  samples[4] = 105U;
  samples[5] = 110U;
  samples[6] = 120U;
  samples[7] = 115U;
  samples[8] = 110U;
  samples[9] = 105U;
  samples[10] = 102U;

  // The first term is negative. This specifically guards against UInt_t
  // subtraction wrapping before conversion to floating point.
  const double pedestal = 299.0 / 3.0;
  assert(close_to(adc_calibration::pedestal_mean(samples.data(), 3), pedestal));
  assert(close_to(adc_calibration::integrate_signal(samples.data(), 3, 6, 3),
                  433.0 - 4.0 * pedestal));
  assert(close_to(adc_calibration::integrate_signal(samples.data(), 3, 10, 3),
                  865.0 - 8.0 * pedestal));

  std::array<std::uint16_t, adc_calibration::kNumSamples> stored{};
  for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
    stored[static_cast<std::size_t>(sample)] =
        static_cast<std::uint16_t>(samples[static_cast<std::size_t>(sample)]);
  }
  assert(close_to(adc_calibration::pedestal_mean(stored.data(), 3), pedestal));

  bool rejected = false;
  try {
    adc_calibration::validate_window(6, 3);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  rejected = false;
  try {
    adc_calibration::validate_pedestal_samples(4, 3);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  const auto parts = adc_calibration::coefficient_parts(50.0, 100.0, 125.0);
  assert(close_to(parts.local, 2.0));
  assert(close_to(parts.run_scale, 1.25));
  assert(close_to(parts.total, 2.5));
  assert(close_to(50.0 * parts.total, 125.0));

  const std::vector<double> peak_bins =
      {0.0, 10.0, 70.0, 100.0, 65.0, 5.0, 10.0,
       35.0, 55.0, 40.0, 5.0, 8.0, 12.0, 4.0, 0.0};
  assert(adc_calibration::rightmost_significant_peak(peak_bins) == 8U);
  const auto smoothed = adc_calibration::smooth_gaussian_bins(peak_bins);
  assert(smoothed.size() == peak_bins.size());
  assert(std::all_of(smoothed.begin(), smoothed.end(),
                     [](const double value) { return value >= 0.0; }));

  std::cout << "adc_calibration unit tests passed\n";
  return 0;
}
