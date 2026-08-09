/*
 * Exploratory, header-only helpers shared by ADC window scans.
 * They enumerate inclusive start/width candidates, rank eligible scores with
 * deterministic resolution/worst-channel/width/start tie-breaks, form
 * response-equalized sums, and derive coefficients against a common target so
 * mixed windows retain a consistent energy scale.  Inputs and outputs are
 * small value objects/vectors; invalid scan or calibration values throw.
 * Build/run via a consumer: `make build/optimize_adc_window`;
 * `./build/optimize_adc_window --help`.
 */
#ifndef EEE_MCAL_ADC_WINDOW_OPTIMIZATION_HPP
#define EEE_MCAL_ADC_WINDOW_OPTIMIZATION_HPP

#include "adc_calibration.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace adc_window_optimization {

struct Window {
  int id = -1;
  int start = -1;
  int width = 0;
  int end = -1;
};

inline std::vector<Window> enumerate_windows(const int start_min,
                                             const int start_max,
                                             const int maximum_width) {
  if (start_min < 0 || start_max < start_min ||
      start_max >= adc_calibration::kNumSamples || maximum_width <= 0) {
    throw std::invalid_argument("invalid integration-window scan bounds");
  }
  std::vector<Window> windows;
  for (int start = start_min; start <= start_max; ++start) {
    const int available = adc_calibration::kNumSamples - start;
    const int last_width = std::min(maximum_width, available);
    for (int width = 1; width <= last_width; ++width) {
      windows.push_back(
          {static_cast<int>(windows.size()), start, width, start + width - 1});
    }
  }
  return windows;
}

struct CandidateScore {
  int window_id = -1;
  int start = -1;
  int width = 0;
  bool eligible = false;
  double score = std::numeric_limits<double>::quiet_NaN();
  double worst_channel = std::numeric_limits<double>::quiet_NaN();
};

inline bool is_better(const CandidateScore& candidate,
                      const CandidateScore& incumbent,
                      const double tolerance = 1.0e-12) {
  if (!candidate.eligible || !std::isfinite(candidate.score)) {
    return false;
  }
  if (!incumbent.eligible || !std::isfinite(incumbent.score)) {
    return true;
  }
  if (candidate.score < incumbent.score - tolerance) {
    return true;
  }
  if (std::abs(candidate.score - incumbent.score) > tolerance) {
    return false;
  }
  if (candidate.worst_channel < incumbent.worst_channel - tolerance) {
    return true;
  }
  if (std::abs(candidate.worst_channel - incumbent.worst_channel) > tolerance) {
    return false;
  }
  if (candidate.width != incumbent.width) {
    return candidate.width < incumbent.width;
  }
  if (candidate.start != incumbent.start) {
    return candidate.start < incumbent.start;
  }
  return candidate.window_id < incumbent.window_id;
}

inline int select_best_candidate(const std::vector<CandidateScore>& candidates) {
  CandidateScore best;
  for (const auto& candidate : candidates) {
    if (is_better(candidate, best)) {
      best = candidate;
    }
  }
  return best.window_id;
}

inline double equalized_sum(const std::vector<double>& signals,
                            const std::vector<double>& fitted_means) {
  if (signals.empty() || signals.size() != fitted_means.size()) {
    throw std::invalid_argument(
        "equalized sum requires equally sized non-empty inputs");
  }
  double sum = 0.0;
  for (std::size_t index = 0; index < signals.size(); ++index) {
    const double mean = fitted_means[index];
    if (!(mean > 0.0) || !std::isfinite(mean)) {
      throw std::invalid_argument("equalized sum requires positive fit means");
    }
    sum += signals[index] / mean;
  }
  return sum;
}

// Use one detector-wide response target when different integration windows
// are mixed in the same reconstructed event.  Giving every window its own
// arbitrary target would silently rescale the central and neighboring energy
// contributions relative to one another.
inline double coefficient_for_target(const double common_target,
                                     const double fitted_mean) {
  if (!(common_target > 0.0) || !std::isfinite(common_target) ||
      !(fitted_mean > 0.0) || !std::isfinite(fitted_mean)) {
    throw std::invalid_argument(
        "matched calibration requires a finite positive target and mean");
  }
  return common_target / fitted_mean;
}

}  // namespace adc_window_optimization

#endif
