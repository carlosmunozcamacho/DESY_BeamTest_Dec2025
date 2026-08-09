/*
 * Baseline, header-only energy-reconstruction policy and math utilities.
 * The API selects calibrated channels, rescales sums for missing SiPMs,
 * converts corrected response to energy, validates crystal lists, and computes
 * the 5x5 log-weighted center of gravity plus a rectangular sigma cut.
 * Inputs are calibration flags/constants and corrected crystal signals;
 * outputs are eligibility decisions, scale factors, energies, and COG values.
 * Build/run via its main consumer: `make build/reconstruct_energy`;
 * `./build/reconstruct_energy --help`.
 */
#ifndef EEE_MCAL_ENERGY_RECONSTRUCTION_HPP
#define EEE_MCAL_ENERGY_RECONSTRUCTION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace energy_reconstruction {

enum class ChannelPolicy { valid, recommended };

constexpr std::size_t kCogCrystalCount = 25U;
constexpr int kCogGridWidth = 5;

struct LogWeightedCog {
  bool valid = false;
  double x = std::numeric_limits<double>::quiet_NaN();
  double y = std::numeric_limits<double>::quiet_NaN();
  double total_signal = 0.0;
  double total_weight = 0.0;
  int contributing_crystals = 0;
};

inline LogWeightedCog calculate_log_weighted_cog(
    const std::array<double, kCogCrystalCount>& corrected_crystal_signals,
    const double logarithmic_weight = 4.0) {
  if (!(logarithmic_weight > 0.0) || !std::isfinite(logarithmic_weight)) {
    throw std::invalid_argument(
        "COG logarithmic weight must be finite and positive");
  }

  LogWeightedCog result;
  for (const double signal : corrected_crystal_signals) {
    if (!std::isfinite(signal)) {
      throw std::invalid_argument("COG crystal signals must be finite");
    }
    // Pedestal-subtracted ADC integrals can fluctuate below zero. Negative
    // values do not represent deposited energy and cannot enter log(E_i/E).
    result.total_signal += std::max(0.0, signal);
  }
  if (!(result.total_signal > 0.0)) {
    return result;
  }

  double x_weighted_sum = 0.0;
  double y_weighted_sum = 0.0;
  for (std::size_t crystal = 0; crystal < corrected_crystal_signals.size();
       ++crystal) {
    const double signal = corrected_crystal_signals[crystal];
    if (!(signal > 0.0)) {
      continue;
    }
    const double weight = std::max(
        0.0, logarithmic_weight + std::log(signal / result.total_signal));
    if (!(weight > 0.0)) {
      continue;
    }
    const int x = static_cast<int>(crystal) % kCogGridWidth;
    const int y = static_cast<int>(crystal) / kCogGridWidth;
    result.total_weight += weight;
    x_weighted_sum += static_cast<double>(x) * weight;
    y_weighted_sum += static_cast<double>(y) * weight;
    ++result.contributing_crystals;
  }
  if (!(result.total_weight > 0.0)) {
    return result;
  }

  result.x = x_weighted_sum / result.total_weight;
  result.y = y_weighted_sum / result.total_weight;
  result.valid = std::isfinite(result.x) && std::isfinite(result.y);
  return result;
}

inline bool passes_cog_box_cut(const LogWeightedCog& cog,
                               const double center_x,
                               const double sigma_x,
                               const double center_y,
                               const double sigma_y,
                               const double number_of_sigmas = 1.0) {
  if (!std::isfinite(center_x) || !std::isfinite(center_y) ||
      !(sigma_x > 0.0) || !std::isfinite(sigma_x) ||
      !(sigma_y > 0.0) || !std::isfinite(sigma_y) ||
      !(number_of_sigmas > 0.0) || !std::isfinite(number_of_sigmas)) {
    throw std::invalid_argument(
        "COG cut center must be finite and widths must be finite and positive");
  }
  return cog.valid && std::isfinite(cog.x) && std::isfinite(cog.y) &&
         std::abs(cog.x - center_x) <= number_of_sigmas * sigma_x &&
         std::abs(cog.y - center_y) <= number_of_sigmas * sigma_y;
}

inline double missing_channel_scale(const int enabled_channels,
                                    const int nominal_channels = 16) {
  if (nominal_channels <= 0 || enabled_channels <= 0 ||
      enabled_channels > nominal_channels) {
    throw std::invalid_argument(
        "enabled channels must satisfy 0 < enabled <= nominal");
  }
  return static_cast<double>(nominal_channels) /
         static_cast<double>(enabled_channels);
}

inline double corrected_crystal_signal(const double enabled_signal_sum,
                                       const int enabled_channels,
                                       const int nominal_channels = 16) {
  if (!std::isfinite(enabled_signal_sum)) {
    throw std::invalid_argument("crystal signal sum must be finite");
  }
  return enabled_signal_sum *
         missing_channel_scale(enabled_channels, nominal_channels);
}

inline double absolute_scale(const double beam_energy_gev,
                             const double reference_peak_mean) {
  if (!(beam_energy_gev > 0.0) || !std::isfinite(beam_energy_gev) ||
      !(reference_peak_mean > 0.0) ||
      !std::isfinite(reference_peak_mean)) {
    throw std::invalid_argument(
        "beam energy and reference peak mean must be finite and positive");
  }
  return beam_energy_gev / reference_peak_mean;
}

inline double reconstructed_energy(const double corrected_signal,
                                   const double gev_per_signal) {
  if (!std::isfinite(corrected_signal) || !(gev_per_signal > 0.0) ||
      !std::isfinite(gev_per_signal)) {
    throw std::invalid_argument(
        "signal must be finite and absolute scale finite and positive");
  }
  return corrected_signal * gev_per_signal;
}

inline bool channel_eligible(
    const bool fit_valid,
    const bool coefficient_recommended,
    const double coefficient,
    const double fractional_resolution,
    const ChannelPolicy policy,
    const double max_fractional_resolution =
        std::numeric_limits<double>::infinity()) {
  if (std::isnan(max_fractional_resolution) ||
      max_fractional_resolution < 0.0) {
    throw std::invalid_argument(
        "maximum fractional resolution must be non-negative");
  }
  if (!fit_valid || !(coefficient > 0.0) || !std::isfinite(coefficient) ||
      fractional_resolution < 0.0 ||
      !std::isfinite(fractional_resolution)) {
    return false;
  }
  if (policy == ChannelPolicy::recommended && !coefficient_recommended) {
    return false;
  }
  return fractional_resolution <= max_fractional_resolution;
}

inline void validate_crystal_list(const std::vector<int>& crystals,
                                  const int number_of_crystals = 25) {
  if (number_of_crystals <= 0) {
    throw std::invalid_argument("number of crystals must be positive");
  }
  if (crystals.empty()) {
    throw std::invalid_argument("crystal list must not be empty");
  }
  std::set<int> unique;
  for (const int crystal : crystals) {
    if (crystal < 0 || crystal >= number_of_crystals) {
      throw std::invalid_argument("crystal index is out of range");
    }
    if (!unique.insert(crystal).second) {
      throw std::invalid_argument("crystal list contains a duplicate");
    }
  }
}

}  // namespace energy_reconstruction

#endif
