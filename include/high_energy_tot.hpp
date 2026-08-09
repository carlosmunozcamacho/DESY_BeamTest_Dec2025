/*
 * Shared primitives for the December 2025 high-energy ADC/ToT pipeline.
 *
 * Role and data contract
 * ----------------------
 * analyze_high_energy_tot.cpp uses this header to count nonzero ToT words in
 * a 20-sample channel waveform, detect ADC saturation, choose the channelwise
 * hybrid mode, compute quantiles, and evaluate the piecewise-linear or
 * shape-preserving monotone-cubic calibration curves.  It has no file I/O:
 * inputs are in-memory sample arrays or calibration-node vectors and outputs
 * are value types/evaluated doubles.
 *
 * Selection semantics
 * -------------------
 * A single nonzero ToT word wins over ADC even if ADC is saturated.  Multiple
 * nonzero ToT words are invalid.  With no ToT, ADC is valid only below 1023.
 * ToT code 4088 is identified as the censored upper code, and samples 5--8
 * form the nominal timing window; the calling reconstruction decides whether
 * those flags are diagnostic or vetoes.  Neighbor-ToT rejection, channel
 * quality, Hamming checks, and the training/validation split are deliberately
 * implemented by the executable, not by this low-level header.
 *
 * Baseline versus validation
 * --------------------------
 * PiecewiseLinear and MonotoneCubic are deterministic interpolation tools.
 * They do not select a calibration baseline or divide events into samples;
 * analyze_high_energy_tot.cpp assigns their nominal and validation roles.
 * MonotoneCubic is the Fritsch-Carlson/PCHIP-style implementation used by the
 * dense ToT calibration, with linear endpoint extrapolation.
 *
 * Build, test, and help
 * --------------------
 * This is a C++14, standard-library-only header.  From the release root run:
 *   make build/test_high_energy_tot && ./build/test_high_energy_tot
 * There is no standalone command or --help option; the public API and
 * precondition exceptions are documented by the declarations below.  The
 * production executable's options are shown by
 *   ./run_high_energy_tot_analysis.sh --help
 */

#ifndef EEE_MCAL_HIGH_ENERGY_TOT_HPP
#define EEE_MCAL_HIGH_ENERGY_TOT_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace high_energy_tot {

constexpr int kSamples = 20;
constexpr unsigned int kAdcSaturation = 1023U;
constexpr unsigned int kTotUpperCode = 4088U;

struct TotObservation {
  int multiplicity = 0;
  unsigned int value = 0U;
  int sample = -1;

  bool present() const { return multiplicity > 0; }
  bool single() const { return multiplicity == 1; }
  bool multiple() const { return multiplicity > 1; }
  bool capped() const { return single() && value == kTotUpperCode; }
  bool in_nominal_samples() const {
    return single() && sample >= 5 && sample <= 8;
  }
};

template <typename Sample>
inline TotObservation extract_tot(const Sample* samples,
                                  const int sample_count = kSamples) {
  if (samples == nullptr || sample_count <= 0 || sample_count > kSamples) {
    throw std::invalid_argument("invalid ToT sample array");
  }
  TotObservation result;
  for (int sample = 0; sample < sample_count; ++sample) {
    const unsigned int value = static_cast<unsigned int>(samples[sample]);
    if (value == 0U) {
      continue;
    }
    ++result.multiplicity;
    if (result.multiplicity == 1) {
      result.value = value;
      result.sample = sample;
    }
  }
  return result;
}

template <typename Sample>
inline bool adc_saturated(const Sample* samples,
                          const int sample_count = kSamples,
                          const unsigned int threshold = kAdcSaturation) {
  if (samples == nullptr || sample_count <= 0 || sample_count > kSamples) {
    throw std::invalid_argument("invalid ADC sample array");
  }
  for (int sample = 0; sample < sample_count; ++sample) {
    if (static_cast<unsigned int>(samples[sample]) >= threshold) {
      return true;
    }
  }
  return false;
}

enum class HybridMode {
  kAdc,
  kTot,
  kInvalidMultipleTot,
  kInvalidSaturatedAdc,
};

inline HybridMode choose_hybrid_mode(const TotObservation& tot,
                                     const bool saturated_adc) {
  if (tot.multiple()) {
    return HybridMode::kInvalidMultipleTot;
  }
  if (tot.single()) {
    return HybridMode::kTot;
  }
  return saturated_adc ? HybridMode::kInvalidSaturatedAdc
                       : HybridMode::kAdc;
}

inline double quantile(std::vector<double> values, const double probability) {
  if (values.empty() || probability < 0.0 || probability > 1.0) {
    throw std::invalid_argument("invalid quantile request");
  }
  std::sort(values.begin(), values.end());
  const double position = probability * static_cast<double>(values.size() - 1U);
  const std::size_t low = static_cast<std::size_t>(std::floor(position));
  const std::size_t high = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(low);
  return values[low] * (1.0 - fraction) + values[high] * fraction;
}

class PiecewiseLinear {
 public:
  PiecewiseLinear() = default;
  PiecewiseLinear(std::vector<double> x, std::vector<double> y)
      : x_(std::move(x)), y_(std::move(y)) {
    validate_nodes();
  }

  double evaluate(const double x) const {
    if (x_.size() < 2U) {
      throw std::logic_error("piecewise-linear curve is not initialized");
    }
    std::size_t interval = 0U;
    if (x <= x_.front()) {
      interval = 0U;
    } else if (x >= x_.back()) {
      interval = x_.size() - 2U;
    } else {
      interval = static_cast<std::size_t>(
          std::upper_bound(x_.begin(), x_.end(), x) - x_.begin() - 1);
    }
    const double fraction =
        (x - x_[interval]) / (x_[interval + 1U] - x_[interval]);
    return y_[interval] + fraction * (y_[interval + 1U] - y_[interval]);
  }

  const std::vector<double>& x() const { return x_; }
  const std::vector<double>& y() const { return y_; }

 private:
  void validate_nodes() const {
    if (x_.size() != y_.size() || x_.size() < 2U) {
      throw std::invalid_argument("a calibration curve needs at least two nodes");
    }
    for (std::size_t index = 0U; index < x_.size(); ++index) {
      if (!std::isfinite(x_[index]) || !std::isfinite(y_[index])) {
        throw std::invalid_argument("calibration nodes must be finite");
      }
      if (index > 0U && !(x_[index] > x_[index - 1U])) {
        throw std::invalid_argument("calibration x nodes must increase strictly");
      }
    }
  }

  std::vector<double> x_;
  std::vector<double> y_;
};

// Fritsch-Carlson shape-preserving cubic Hermite interpolation.  The endpoint
// extrapolation is linear with the endpoint derivative, which is safer than
// unconstrained cubic extrapolation for ToT values outside the four anchors.
class MonotoneCubic {
 public:
  MonotoneCubic() = default;
  MonotoneCubic(std::vector<double> x, std::vector<double> y)
      : x_(std::move(x)), y_(std::move(y)) {
    initialize();
  }

  double evaluate(const double x) const {
    if (x_.size() < 2U) {
      throw std::logic_error("monotone cubic is not initialized");
    }
    if (x <= x_.front()) {
      return y_.front() + derivative_.front() * (x - x_.front());
    }
    if (x >= x_.back()) {
      return y_.back() + derivative_.back() * (x - x_.back());
    }
    const std::size_t interval = static_cast<std::size_t>(
        std::upper_bound(x_.begin(), x_.end(), x) - x_.begin() - 1);
    const double width = x_[interval + 1U] - x_[interval];
    const double t = (x - x_[interval]) / width;
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const double h10 = t3 - 2.0 * t2 + t;
    const double h01 = -2.0 * t3 + 3.0 * t2;
    const double h11 = t3 - t2;
    return h00 * y_[interval] + h10 * width * derivative_[interval] +
           h01 * y_[interval + 1U] +
           h11 * width * derivative_[interval + 1U];
  }

  const std::vector<double>& x() const { return x_; }
  const std::vector<double>& y() const { return y_; }
  const std::vector<double>& derivative() const { return derivative_; }

 private:
  static double endpoint_derivative(const double h0, const double h1,
                                    const double d0, const double d1) {
    double value = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if (value * d0 <= 0.0) {
      return 0.0;
    }
    if (d0 * d1 < 0.0 && std::abs(value) > std::abs(3.0 * d0)) {
      return 3.0 * d0;
    }
    return value;
  }

  void initialize() {
    if (x_.size() != y_.size() || x_.size() < 2U) {
      throw std::invalid_argument("a monotone cubic needs at least two nodes");
    }
    for (std::size_t index = 0U; index < x_.size(); ++index) {
      if (!std::isfinite(x_[index]) || !std::isfinite(y_[index])) {
        throw std::invalid_argument("calibration nodes must be finite");
      }
      if (index > 0U && (!(x_[index] > x_[index - 1U]) ||
                         !(y_[index] >= y_[index - 1U]))) {
        throw std::invalid_argument(
            "monotone cubic nodes must increase in x and not decrease in y");
      }
    }

    const std::size_t intervals = x_.size() - 1U;
    std::vector<double> width(intervals, 0.0);
    std::vector<double> slope(intervals, 0.0);
    for (std::size_t index = 0U; index < intervals; ++index) {
      width[index] = x_[index + 1U] - x_[index];
      slope[index] = (y_[index + 1U] - y_[index]) / width[index];
    }

    derivative_.assign(x_.size(), 0.0);
    if (x_.size() == 2U) {
      derivative_[0] = slope[0];
      derivative_[1] = slope[0];
      return;
    }
    derivative_.front() =
        endpoint_derivative(width[0], width[1], slope[0], slope[1]);
    derivative_.back() = endpoint_derivative(
        width[intervals - 1U], width[intervals - 2U],
        slope[intervals - 1U], slope[intervals - 2U]);
    for (std::size_t index = 1U; index < intervals; ++index) {
      if (slope[index - 1U] == 0.0 || slope[index] == 0.0 ||
          slope[index - 1U] * slope[index] <= 0.0) {
        derivative_[index] = 0.0;
        continue;
      }
      const double first_weight = 2.0 * width[index] + width[index - 1U];
      const double second_weight = width[index] + 2.0 * width[index - 1U];
      derivative_[index] =
          (first_weight + second_weight) /
          (first_weight / slope[index - 1U] + second_weight / slope[index]);
    }
  }

  std::vector<double> x_;
  std::vector<double> y_;
  std::vector<double> derivative_;
};

}  // namespace high_energy_tot

#endif
