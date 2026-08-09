#include "adc_window_optimization.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <set>
#include <utility>
#include <vector>

namespace {

bool close_to(const double lhs, const double rhs, const double tolerance = 1e-12) {
  return std::abs(lhs - rhs) < tolerance;
}

}  // namespace

int main() {
  using adc_window_optimization::CandidateScore;
  using adc_window_optimization::Window;

  const std::vector<Window> windows =
      adc_window_optimization::enumerate_windows(3, 7, 15);
  assert(windows.size() == 72U);
  std::set<std::pair<int, int>> unique;
  bool found_start3_width15 = false;
  bool found_start5_width15 = false;
  bool found_start7_width13 = false;
  bool found_equal_window_baseline = false;
  for (std::size_t index = 0; index < windows.size(); ++index) {
    const auto& window = windows[index];
    assert(window.id == static_cast<int>(index));
    assert(window.start >= 3 && window.start <= 7);
    assert(window.width >= 1 && window.width <= 15);
    assert(window.end == window.start + window.width - 1);
    assert(window.end < adc_calibration::kNumSamples);
    assert(unique.insert({window.start, window.width}).second);
    found_start3_width15 |= window.start == 3 && window.width == 15 &&
                           window.end == 17;
    found_start5_width15 |= window.start == 5 && window.width == 15 &&
                           window.end == 19;
    found_start7_width13 |= window.start == 7 && window.width == 13 &&
                           window.end == 19;
    found_equal_window_baseline |= window.id == 39 && window.start == 5 &&
                                   window.width == 10 && window.end == 14;
  }
  assert(found_start3_width15);
  assert(found_start5_width15);
  assert(found_start7_width13);
  assert(found_equal_window_baseline);

  std::array<unsigned int, adc_calibration::kNumSamples> waveform{};
  waveform.fill(100U);
  waveform[0] = 97U;
  waveform[1] = 100U;
  waveform[2] = 102U;
  waveform[3] = 105U;
  waveform[4] = 110U;
  waveform[5] = 120U;
  const double pedestal = 299.0 / 3.0;
  assert(close_to(adc_calibration::integrate_signal(waveform.data(), 3, 3, 3),
                  105.0 - pedestal));
  assert(close_to(adc_calibration::integrate_signal(waveform.data(), 3, 3 + 3 - 1, 3),
                  335.0 - 3.0 * pedestal));

  const std::vector<CandidateScore> scores = {
      {0, 3, 4, false, 0.01, 0.02},
      {1, 3, 8, true, 0.10, 0.13},
      {2, 4, 7, true, 0.10, 0.13},
      {3, 5, 7, true, 0.10, 0.13},
      {4, 3, 9, true, 0.11, 0.12},
  };
  assert(adc_window_optimization::select_best_candidate(scores) == 2);

  // Fit-quality diagnostics may break an exact resolution tie, but must not
  // override the requested minimum-resolution objective.
  const std::vector<CandidateScore> quality_diagnostics = {
      {10, 6, 4, true, 0.0637, 3.0},
      {11, 7, 3, true, 0.0652, 0.0},
  };
  assert(adc_window_optimization::select_best_candidate(
             quality_diagnostics) == 10);

  const std::vector<double> signals = {100.0, 200.0, 75.0};
  const std::vector<double> fitted_means = {50.0, 100.0, 25.0};
  assert(close_to(adc_window_optimization::equalized_sum(signals, fitted_means),
                  7.0));

  assert(close_to(adc_window_optimization::coefficient_for_target(2000.0,
                                                                   1600.0),
                  1.25));
  bool bad_target_rejected = false;
  try {
    (void)adc_window_optimization::coefficient_for_target(0.0, 1600.0);
  } catch (const std::invalid_argument&) {
    bad_target_rejected = true;
  }
  assert(bad_target_rejected);

  bool rejected = false;
  try {
    adc_window_optimization::enumerate_windows(7, 3, 15);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  std::cout << "window optimization unit tests passed\n";
  return 0;
}
