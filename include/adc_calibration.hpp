/*
 * Baseline, header-only ADC calibration primitives.
 * The API validates 20-sample pedestal/integration ranges, computes
 * pedestal-subtracted charge, smooths spectra and locates a significant
 * high-side peak, and factors per-channel equalization into local and run-scale
 * coefficients.  Inputs are waveform/histogram arrays and fitted response
 * means; outputs are scalar signals, peak indices, or coefficient components.
 * Build/run via its main consumer: `make build/calibrate_adc`;
 * `./build/calibrate_adc --help`.
 */
#ifndef EEE_MCAL_ADC_CALIBRATION_HPP
#define EEE_MCAL_ADC_CALIBRATION_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace adc_calibration {

constexpr int kNumSamples = 20;

inline void validate_window(const int first, const int last) {
  if (first < 0 || last < first || last >= kNumSamples) {
    throw std::invalid_argument(
        "integration window must satisfy 0 <= first <= last < 20");
  }
}

inline void validate_pedestal_samples(const int pedestal_samples,
                                      const int signal_start) {
  if (pedestal_samples <= 0 || pedestal_samples > kNumSamples) {
    throw std::invalid_argument(
        "pedestal sample count must satisfy 1 <= count <= 20");
  }
  if (pedestal_samples > signal_start) {
    throw std::invalid_argument(
        "pedestal samples must end before the integration window starts");
  }
}

template <typename Sample>
inline double pedestal_mean(const Sample* samples, const int pedestal_samples) {
  if (pedestal_samples <= 0 || pedestal_samples > kNumSamples) {
    throw std::invalid_argument(
        "pedestal sample count must satisfy 1 <= count <= 20");
  }
  double sum = 0.0;
  for (int sample = 0; sample < pedestal_samples; ++sample) {
    sum += static_cast<double>(samples[sample]);
  }
  return sum / static_cast<double>(pedestal_samples);
}

template <typename Sample>
inline double integrate_signal(const Sample* samples,
                               const int first,
                               const int last,
                               const int pedestal_samples) {
  validate_window(first, last);
  validate_pedestal_samples(pedestal_samples, first);
  const double pedestal = pedestal_mean(samples, pedestal_samples);
  double signal = 0.0;
  for (int sample = first; sample <= last; ++sample) {
    signal += static_cast<double>(samples[sample]) - pedestal;
  }
  return signal;
}

inline std::vector<double> smooth_gaussian_bins(
    const std::vector<double>& bins, const double sigma_bins = 2.4) {
  if (bins.empty()) {
    throw std::invalid_argument("cannot smooth an empty histogram");
  }
  if (!(sigma_bins > 0.0)) {
    throw std::invalid_argument("Gaussian smoothing sigma must be positive");
  }
  const int radius = static_cast<int>(std::ceil(3.0 * sigma_bins));
  std::vector<double> smoothed(bins.size(), 0.0);
  for (std::size_t bin = 0; bin < bins.size(); ++bin) {
    double weighted_sum = 0.0;
    double weight_sum = 0.0;
    for (int offset = -radius; offset <= radius; ++offset) {
      const long candidate = static_cast<long>(bin) + offset;
      if (candidate < 0 || candidate >= static_cast<long>(bins.size())) {
        continue;
      }
      const double scaled = static_cast<double>(offset) / sigma_bins;
      const double weight = std::exp(-0.5 * scaled * scaled);
      weighted_sum += weight * bins[static_cast<std::size_t>(candidate)];
      weight_sum += weight;
    }
    smoothed[bin] = weighted_sum / weight_sum;
  }
  return smoothed;
}

inline std::size_t rightmost_significant_peak(
    const std::vector<double>& smoothed_bins,
    const double relative_threshold = 0.30,
    const double minimum_height = 5.0) {
  if (smoothed_bins.size() < 3U || relative_threshold <= 0.0 ||
      relative_threshold > 1.0 || minimum_height < 0.0) {
    throw std::invalid_argument("invalid right-peak search inputs");
  }
  const auto maximum =
      std::max_element(smoothed_bins.begin(), smoothed_bins.end());
  const double threshold =
      std::max(minimum_height, relative_threshold * *maximum);
  for (std::size_t bin = smoothed_bins.size() - 2U; bin > 0U; --bin) {
    if (smoothed_bins[bin] >= threshold &&
        smoothed_bins[bin] >= smoothed_bins[bin - 1U] &&
        smoothed_bins[bin] > smoothed_bins[bin + 1U]) {
      return bin;
    }
  }
  return static_cast<std::size_t>(
      std::distance(smoothed_bins.begin(), maximum));
}

struct CoefficientParts {
  double local = 0.0;
  double run_scale = 0.0;
  double total = 0.0;
};

inline CoefficientParts coefficient_parts(const double channel_mean,
                                          const double crystal_mean,
                                          const double global_mean) {
  if (channel_mean <= 0.0 || crystal_mean <= 0.0 || global_mean <= 0.0) {
    throw std::invalid_argument("calibration means must be positive");
  }
  const double local = crystal_mean / channel_mean;
  const double run_scale = global_mean / crystal_mean;
  return {local, run_scale, local * run_scale};
}

}  // namespace adc_calibration

#endif
