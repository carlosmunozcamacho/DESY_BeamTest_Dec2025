/*
 * Baseline, header-only statistical support for cluster diagnostics.
 * It provides online covariance accumulation, exhaustive subsets of eight
 * neighbors around a central crystal, masked sums/quadratic variances, and
 * robust R68/RMS90 summaries.  Inputs are calibrated 25-crystal signal vectors
 * or finite samples; outputs are masks, covariance matrices, and scalar metrics.
 * Build/run via its main consumer: `make build/diagnose_cluster`;
 * `./build/diagnose_cluster --help`.
 */
#ifndef EEE_MCAL_CLUSTER_DIAGNOSTICS_HPP
#define EEE_MCAL_CLUSTER_DIAGNOSTICS_HPP

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>

namespace cluster_diagnostics {

constexpr std::size_t kCrystalCount = 25U;
constexpr std::size_t kNeighborCount = 8U;

enum class CoefficientMode { final, local };

inline const char* coefficient_mode_name(const CoefficientMode mode) {
  switch (mode) {
    case CoefficientMode::final:
      return "final";
    case CoefficientMode::local:
      return "local";
  }
  throw std::logic_error("unknown coefficient mode");
}

inline CoefficientMode parse_coefficient_mode(const std::string& value) {
  if (value == "final") {
    return CoefficientMode::final;
  }
  if (value == "local") {
    return CoefficientMode::local;
  }
  throw std::invalid_argument("coefficient mode must be final or local");
}

using CrystalSignals = std::array<double, kCrystalCount>;
using CrystalMask = std::bitset<kCrystalCount>;
using CrystalCovariance =
    std::array<std::array<double, kCrystalCount>, kCrystalCount>;

template <std::size_t Dimension>
class RunningCovariance {
 public:
  using Vector = std::array<double, Dimension>;
  using Matrix = std::array<std::array<double, Dimension>, Dimension>;

  void add(const Vector& values) {
    for (const double value : values) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("covariance inputs must be finite");
      }
    }

    ++count_;
    Vector delta{};
    Vector updated_delta{};
    const double count = static_cast<double>(count_);
    for (std::size_t index = 0; index < Dimension; ++index) {
      delta[index] = values[index] - mean_[index];
      mean_[index] += delta[index] / count;
      updated_delta[index] = values[index] - mean_[index];
    }
    for (std::size_t row = 0; row < Dimension; ++row) {
      for (std::size_t column = 0; column < Dimension; ++column) {
        second_moment_[row][column] +=
            delta[row] * updated_delta[column];
      }
    }
  }

  std::uint64_t count() const { return count_; }

  const Vector& mean() const { return mean_; }

  double mean(const std::size_t index) const {
    validate_index(index);
    if (count_ == 0U) {
      throw std::logic_error("mean requires at least one observation");
    }
    return mean_[index];
  }

  // Population covariance, matching the noise covariance of the observed
  // pedestal sample rather than an estimator of an unknown parent sample.
  double covariance(const std::size_t row, const std::size_t column) const {
    validate_index(row);
    validate_index(column);
    if (count_ == 0U) {
      throw std::logic_error(
          "population covariance requires at least one observation");
    }
    return symmetric_second_moment(row, column) /
           static_cast<double>(count_);
  }

  double rms(const std::size_t index) const {
    const double variance = covariance(index, index);
    return std::sqrt(std::max(0.0, variance));
  }

  double correlation(const std::size_t row,
                     const std::size_t column) const {
    const double denominator = rms(row) * rms(column);
    return denominator > 0.0
               ? covariance(row, column) / denominator
               : std::numeric_limits<double>::quiet_NaN();
  }

  double variance_of_sum(const std::vector<int>& indices) const {
    std::bitset<Dimension> selected;
    for (const int index : indices) {
      if (index < 0 || index >= static_cast<int>(Dimension)) {
        throw std::invalid_argument("covariance index is out of range");
      }
      const std::size_t converted = static_cast<std::size_t>(index);
      if (selected.test(converted)) {
        throw std::invalid_argument("covariance indices must be unique");
      }
      selected.set(converted);
    }
    double result = 0.0;
    for (const int row : indices) {
      for (const int column : indices) {
        result += covariance(static_cast<std::size_t>(row),
                             static_cast<std::size_t>(column));
      }
    }
    return result;
  }

  Matrix sample_covariance() const {
    if (count_ < 2U) {
      throw std::logic_error(
          "sample covariance requires at least two observations");
    }
    return covariance_matrix(static_cast<double>(count_ - 1U));
  }

  Matrix population_covariance() const {
    if (count_ == 0U) {
      throw std::logic_error(
          "population covariance requires at least one observation");
    }
    return covariance_matrix(static_cast<double>(count_));
  }

 private:
  static void validate_index(const std::size_t index) {
    if (index >= Dimension) {
      throw std::out_of_range("covariance index is out of range");
    }
  }

  double symmetric_second_moment(const std::size_t row,
                                 const std::size_t column) const {
    return 0.5 * (second_moment_[row][column] +
                  second_moment_[column][row]);
  }

  Matrix covariance_matrix(const double denominator) const {
    Matrix result{};
    for (std::size_t row = 0; row < Dimension; ++row) {
      for (std::size_t column = row; column < Dimension; ++column) {
        // Both update orders are mathematically identical. Averaging them
        // removes tiny floating-point asymmetries and guarantees a symmetric
        // covariance matrix for downstream quadratic forms.
        const double value =
            symmetric_second_moment(row, column) / denominator;
        result[row][column] = value;
        result[column][row] = value;
      }
    }
    return result;
  }

  std::uint64_t count_ = 0U;
  Vector mean_{};
  Matrix second_moment_{};
};

struct NeighborSubset {
  std::uint16_t neighbor_bits = 0U;
  CrystalMask mask;
  std::vector<int> crystals;

  std::size_t number_of_neighbors() const { return crystals.size() - 1U; }
};

inline void validate_cluster_definition(
    const int central_crystal,
    const std::array<int, kNeighborCount>& neighbors) {
  if (central_crystal < 0 ||
      central_crystal >= static_cast<int>(kCrystalCount)) {
    throw std::invalid_argument("central crystal is out of range");
  }
  CrystalMask seen;
  seen.set(static_cast<std::size_t>(central_crystal));
  for (const int neighbor : neighbors) {
    if (neighbor < 0 || neighbor >= static_cast<int>(kCrystalCount)) {
      throw std::invalid_argument("neighbor crystal is out of range");
    }
    const std::size_t index = static_cast<std::size_t>(neighbor);
    if (seen.test(index)) {
      throw std::invalid_argument(
          "central and neighbor crystals must be unique");
    }
    seen.set(index);
  }
}

inline std::vector<NeighborSubset> enumerate_neighbor_subsets(
    const int central_crystal,
    const std::array<int, kNeighborCount>& neighbors) {
  validate_cluster_definition(central_crystal, neighbors);
  constexpr std::uint16_t kNumberOfSubsets =
      static_cast<std::uint16_t>(1U << kNeighborCount);
  std::vector<NeighborSubset> result;
  result.reserve(kNumberOfSubsets);
  for (std::uint16_t bits = 0U; bits < kNumberOfSubsets; ++bits) {
    NeighborSubset subset;
    subset.neighbor_bits = bits;
    subset.mask.set(static_cast<std::size_t>(central_crystal));
    subset.crystals.push_back(central_crystal);
    for (std::size_t neighbor = 0; neighbor < kNeighborCount; ++neighbor) {
      if ((bits & static_cast<std::uint16_t>(1U << neighbor)) != 0U) {
        subset.mask.set(static_cast<std::size_t>(neighbors[neighbor]));
        subset.crystals.push_back(neighbors[neighbor]);
      }
    }
    result.push_back(subset);
  }
  return result;
}

inline double sum_crystals(const CrystalSignals& signals,
                           const CrystalMask& crystals) {
  double result = 0.0;
  for (std::size_t crystal = 0; crystal < kCrystalCount; ++crystal) {
    if (!crystals.test(crystal)) {
      continue;
    }
    if (!std::isfinite(signals[crystal])) {
      throw std::invalid_argument("selected crystal signals must be finite");
    }
    result += signals[crystal];
  }
  return result;
}

inline double sum_crystals(const CrystalSignals& signals,
                           const std::vector<int>& crystals) {
  CrystalMask selected;
  for (const int crystal : crystals) {
    if (crystal < 0 || crystal >= static_cast<int>(kCrystalCount)) {
      throw std::invalid_argument("crystal index is out of range");
    }
    const std::size_t index = static_cast<std::size_t>(crystal);
    if (selected.test(index)) {
      throw std::invalid_argument("crystal indices must be unique");
    }
    selected.set(index);
  }
  return sum_crystals(signals, selected);
}

inline double quadratic_variance(const CrystalCovariance& covariance,
                                 const CrystalMask& crystals) {
  double result = 0.0;
  double absolute_sum = 0.0;
  for (std::size_t row = 0; row < kCrystalCount; ++row) {
    if (!crystals.test(row)) {
      continue;
    }
    for (std::size_t column = 0; column < kCrystalCount; ++column) {
      if (!crystals.test(column)) {
        continue;
      }
      const double value = covariance[row][column];
      if (!std::isfinite(value)) {
        throw std::invalid_argument(
            "selected covariance elements must be finite");
      }
      result += value;
      absolute_sum += std::abs(value);
    }
  }
  const double tolerance =
      1.0e-12 * std::max(1.0, absolute_sum);
  if (result < -tolerance) {
    throw std::invalid_argument(
        "selected covariance has a negative quadratic variance");
  }
  return std::max(0.0, result);
}

struct RobustWindow {
  std::size_t first = 0U;
  std::size_t count = 0U;
  double low = std::numeric_limits<double>::quiet_NaN();
  double high = std::numeric_limits<double>::quiet_NaN();
  double mean = std::numeric_limits<double>::quiet_NaN();
  double rms = std::numeric_limits<double>::quiet_NaN();

  double half_width() const { return 0.5 * (high - low); }
};

inline RobustWindow narrowest_fraction_window(std::vector<double> values,
                                               const double fraction) {
  if (values.empty()) {
    throw std::invalid_argument("robust window requires at least one value");
  }
  if (!(fraction > 0.0) || fraction > 1.0 || !std::isfinite(fraction)) {
    throw std::invalid_argument(
        "robust window fraction must satisfy 0 < fraction <= 1");
  }
  for (const double value : values) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("robust window values must be finite");
    }
  }
  std::sort(values.begin(), values.end());
  const std::size_t count = std::max<std::size_t>(
      1U, static_cast<std::size_t>(
              std::ceil(fraction * static_cast<double>(values.size()))));
  std::size_t best_first = 0U;
  double best_width = values[count - 1U] - values[0];
  for (std::size_t first = 1U; first + count <= values.size(); ++first) {
    const double width = values[first + count - 1U] - values[first];
    if (width < best_width) {
      best_width = width;
      best_first = first;
    }
  }

  double mean = 0.0;
  double second_moment = 0.0;
  std::size_t accumulated = 0U;
  for (std::size_t index = best_first; index < best_first + count; ++index) {
    ++accumulated;
    const double delta = values[index] - mean;
    mean += delta / static_cast<double>(accumulated);
    second_moment += delta * (values[index] - mean);
  }

  RobustWindow result;
  result.first = best_first;
  result.count = count;
  result.low = values[best_first];
  result.high = values[best_first + count - 1U];
  result.mean = mean;
  result.rms = std::sqrt(
      std::max(0.0, second_moment / static_cast<double>(count)));
  return result;
}

inline double interpolated_quantile(std::vector<double> values,
                                    const double probability) {
  if (values.empty()) {
    throw std::invalid_argument("quantile requires at least one value");
  }
  if (probability < 0.0 || probability > 1.0 ||
      !std::isfinite(probability)) {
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

inline double central68_width(const std::vector<double>& values) {
  return interpolated_quantile(values, 0.84) -
         interpolated_quantile(values, 0.16);
}

// Effective 68% half-width from the central 16th--84th percentile interval.
inline double r68(const std::vector<double>& values) {
  return 0.5 * central68_width(values);
}

inline double r68_over_median(const std::vector<double>& values) {
  const double median = interpolated_quantile(values, 0.50);
  if (median == 0.0) {
    throw std::invalid_argument("R68/median requires a non-zero median");
  }
  return r68(values) / std::abs(median);
}

// Population RMS inside the narrowest interval containing at least 90% of
// the values.
inline double rms90(const std::vector<double>& values) {
  return narrowest_fraction_window(values, 0.90).rms;
}

inline double rms90_over_mean(const std::vector<double>& values) {
  const RobustWindow window = narrowest_fraction_window(values, 0.90);
  if (window.mean == 0.0) {
    throw std::invalid_argument("RMS90/mean requires a non-zero mean");
  }
  return window.rms / std::abs(window.mean);
}

}  // namespace cluster_diagnostics

#endif
