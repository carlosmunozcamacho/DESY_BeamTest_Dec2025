/**
 * @file high_energy_template_cluster.hpp
 * @brief Numerical and quality-selection helpers for the template-cluster study.
 *
 * Inputs include template/box calibration scales, enabled-channel counts,
 * 20-sample ADC/ToT/hamming arrays, and samples of reconstructed energies.
 * Outputs are validated scale factors, channel-quality decisions, missing-
 * channel corrections, and robust quantile-based resolution metrics in memory.
 *
 * Build with `make build/evaluate_high_energy_template_cluster` and
 * `make build/test_high_energy_template_cluster`; run the study with
 * `./run_high_energy_template_cluster.sh [options]`.  This API supports a
 * validation diagnostic rather than nominal high-energy reconstruction.
 */
#ifndef EEE_MCAL_HIGH_ENERGY_TEMPLATE_CLUSTER_HPP
#define EEE_MCAL_HIGH_ENERGY_TEMPLATE_CLUSTER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace high_energy_template_cluster {

constexpr std::size_t kSampleCount = 20U;
constexpr std::size_t kChannelsPerCrystal = 16U;
constexpr double kAdcSaturation = 1023.0;

inline double template_to_gev_scale(const double adc_scale,
                                    const double box_target,
                                    const double template_target) {
  if (!std::isfinite(adc_scale) || !std::isfinite(box_target) ||
      !std::isfinite(template_target) || adc_scale <= 0.0 ||
      box_target <= 0.0 || template_target <= 0.0) {
    throw std::invalid_argument(
        "ADC scale and box/template targets must be finite and positive");
  }
  const double result = adc_scale * box_target / template_target;
  if (!std::isfinite(result) || result <= 0.0) {
    throw std::overflow_error("template-to-GeV scale is not finite");
  }
  return result;
}

inline double missing_channel_correction(
    const std::size_t enabled_channels) {
  if (enabled_channels == 0U || enabled_channels > kChannelsPerCrystal) {
    throw std::invalid_argument(
        "enabled channel count must be between 1 and 16");
  }
  return static_cast<double>(kChannelsPerCrystal) /
         static_cast<double>(enabled_channels);
}

template <typename AdcSample, typename TotSample, typename HammingSample>
inline bool channel_adc_quality(const bool good, const AdcSample* adc,
                                const TotSample* tot,
                                const HammingSample* hamming,
                                const std::size_t sample_count = kSampleCount) {
  if (adc == nullptr || tot == nullptr || hamming == nullptr ||
      sample_count != kSampleCount) {
    throw std::invalid_argument(
        "ADC quality requires three non-null 20-sample arrays");
  }
  if (!good) {
    return false;
  }
  for (std::size_t sample = 0U; sample < sample_count; ++sample) {
    const double adc_value = static_cast<double>(adc[sample]);
    if (!std::isfinite(adc_value) || adc_value >= kAdcSaturation ||
        tot[sample] != 0 || hamming[sample] != 0) {
      return false;
    }
  }
  return true;
}

template <typename AdcSample, typename TotSample, typename HammingSample>
inline bool channel_adc_quality(
    const bool good, const std::array<AdcSample, kSampleCount>& adc,
    const std::array<TotSample, kSampleCount>& tot,
    const std::array<HammingSample, kSampleCount>& hamming) {
  return channel_adc_quality(good, adc.data(), tot.data(), hamming.data(),
                             kSampleCount);
}

inline double interpolated_quantile(std::vector<double> values,
                                    const double probability) {
  if (values.empty()) {
    throw std::invalid_argument("quantile requires at least one value");
  }
  if (!std::isfinite(probability) || probability < 0.0 ||
      probability > 1.0) {
    throw std::invalid_argument(
        "quantile probability must satisfy 0 <= p <= 1");
  }
  for (const double value : values) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("quantile values must be finite");
    }
  }
  std::sort(values.begin(), values.end());
  const double position =
      probability * static_cast<double>(values.size() - 1U);
  const std::size_t lower = static_cast<std::size_t>(std::floor(position));
  const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(lower);
  return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

inline double median(const std::vector<double>& values) {
  return interpolated_quantile(values, 0.50);
}

inline double r68(const std::vector<double>& values) {
  return 0.5 * (interpolated_quantile(values, 0.84) -
                interpolated_quantile(values, 0.16));
}

inline double r68_over_median(const std::vector<double>& values) {
  const double central_value = median(values);
  if (central_value == 0.0) {
    throw std::invalid_argument("R68/median requires a non-zero median");
  }
  return r68(values) / std::abs(central_value);
}

}  // namespace high_energy_template_cluster

#endif
