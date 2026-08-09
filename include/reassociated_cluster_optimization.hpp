/**
 * @file reassociated_cluster_optimization.hpp
 * @brief Deterministic split and candidate-cluster helpers for optimization.
 *
 * Inputs are trigger identifiers, per-crystal signals and noise estimates,
 * masks, thresholds, and detector-grid positions.  Outputs are split labels,
 * cluster masks and sums, significance values, centers of gravity, and border
 * projections in memory; this header performs no file I/O.
 *
 * Build with `make build/optimize_reassociated_cluster` and
 * `make build/test_reassociated_cluster_optimization`; run the scan with
 * `./run_reassociated_cluster_optimization.sh [options]`.  These helpers serve
 * candidate optimization and do not define nominal cluster reconstruction.
 */
#ifndef EEE_MCAL_REASSOCIATED_CLUSTER_OPTIMIZATION_HPP
#define EEE_MCAL_REASSOCIATED_CLUSTER_OPTIMIZATION_HPP

#include "cluster_diagnostics.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace reassociated_cluster_optimization {

constexpr std::size_t kGridWidth = 5U;
constexpr std::size_t kCrystalCount = kGridWidth * kGridWidth;
constexpr std::size_t kNeighborCount = 8U;
constexpr std::int64_t kSplitCycleLength = 5;

static_assert(kCrystalCount == cluster_diagnostics::kCrystalCount,
              "cluster grid must contain all detector crystals");
static_assert(kNeighborCount == cluster_diagnostics::kNeighborCount,
              "3x3 cluster must contain eight neighbors");

using CrystalMask = cluster_diagnostics::CrystalMask;
using CrystalSignals = cluster_diagnostics::CrystalSignals;

enum class DatasetSplit { development, validation, lockbox };

inline const char* dataset_split_name(const DatasetSplit split) {
  switch (split) {
    case DatasetSplit::development:
      return "development";
    case DatasetSplit::validation:
      return "validation";
    case DatasetSplit::lockbox:
      return "lockbox";
  }
  throw std::logic_error("unknown dataset split");
}

// Integer floor division makes the split deterministic even if the chosen
// timestamp base gives a few negative normalized trigger IDs.
inline std::int64_t floor_divide(const std::int64_t numerator,
                                 const std::int64_t denominator) {
  if (denominator <= 0) {
    throw std::invalid_argument("macroblock width must be positive");
  }
  std::int64_t quotient = numerator / denominator;
  const std::int64_t remainder = numerator % denominator;
  if (remainder < 0) {
    --quotient;
  }
  return quotient;
}

inline std::int64_t macroblock_id(const std::int64_t trigger_id,
                                  const std::int64_t macroblock_width) {
  return floor_divide(trigger_id, macroblock_width);
}

// Consecutive macroblocks follow a fixed 60%/20%/20% cycle. Events close in
// trigger time stay together, while every split remains distributed over the
// full run.
inline DatasetSplit macroblock_split(const std::int64_t trigger_id,
                                     const std::int64_t macroblock_width) {
  const std::int64_t block = macroblock_id(trigger_id, macroblock_width);
  const std::int64_t raw_position = block % kSplitCycleLength;
  const std::int64_t position =
      raw_position < 0 ? raw_position + kSplitCycleLength : raw_position;
  if (position <= 2) {
    return DatasetSplit::development;
  }
  if (position == 3) {
    return DatasetSplit::validation;
  }
  return DatasetSplit::lockbox;
}

struct ClusterResult {
  CrystalMask mask;
  double signal = 0.0;

  std::size_t crystal_count() const { return mask.count(); }

  bool contains(const int crystal) const {
    if (crystal < 0 || crystal >= static_cast<int>(kCrystalCount)) {
      throw std::out_of_range("crystal index is out of range");
    }
    return mask.test(static_cast<std::size_t>(crystal));
  }
};

inline void validate_crystal_index(const int crystal) {
  if (crystal < 0 || crystal >= static_cast<int>(kCrystalCount)) {
    throw std::invalid_argument("crystal index is out of range");
  }
}

inline void validate_threshold(const double threshold) {
  if (!std::isfinite(threshold)) {
    throw std::invalid_argument("cluster threshold must be finite");
  }
}

inline CrystalMask all_crystals_mask() {
  CrystalMask result;
  result.set();
  return result;
}

inline double fixed_mask_sum(const CrystalSignals& signals,
                             const CrystalMask& mask) {
  return cluster_diagnostics::sum_crystals(signals, mask);
}

inline ClusterResult fixed_mask_cluster(const CrystalSignals& signals,
                                        const CrystalMask& mask) {
  ClusterResult result;
  result.mask = mask;
  result.signal = fixed_mask_sum(signals, mask);
  return result;
}

inline double signal_significance(const CrystalSignals& signals,
                                  const CrystalSignals& pedestal_mean,
                                  const CrystalSignals& pedestal_sigma,
                                  const int crystal);

struct GridPoint {
  double x = std::numeric_limits<double>::quiet_NaN();
  double y = std::numeric_limits<double>::quiet_NaN();
};

struct LogWeightedCogResult {
  bool valid = false;
  GridPoint position;
  double positive_signal = 0.0;
  double total_weight = 0.0;
};

// The COG intentionally sees only crystals in `mask`. Non-positive physical
// signals cannot enter the logarithm and therefore receive zero weight.
inline LogWeightedCogResult log_weighted_cog(
    const CrystalSignals& signals, const CrystalMask& mask,
    const double log_weight_offset = 4.0) {
  if (!std::isfinite(log_weight_offset)) {
    throw std::invalid_argument("log-weight offset must be finite");
  }

  LogWeightedCogResult result;
  for (std::size_t crystal = 0U; crystal < kCrystalCount; ++crystal) {
    if (!mask.test(crystal)) {
      continue;
    }
    const double signal = signals[crystal];
    if (!std::isfinite(signal)) {
      throw std::invalid_argument("COG signals must be finite");
    }
    if (signal > 0.0) {
      result.positive_signal += signal;
    }
  }
  if (!(result.positive_signal > 0.0)) {
    return result;
  }

  double x_weighted_sum = 0.0;
  double y_weighted_sum = 0.0;
  for (std::size_t crystal = 0U; crystal < kCrystalCount; ++crystal) {
    if (!mask.test(crystal) || !(signals[crystal] > 0.0)) {
      continue;
    }
    const double weight = std::max(
        0.0, log_weight_offset +
                 std::log(signals[crystal] / result.positive_signal));
    if (!(weight > 0.0)) {
      continue;
    }
    const double x = static_cast<double>(crystal % kGridWidth);
    const double y = static_cast<double>(crystal / kGridWidth);
    result.total_weight += weight;
    x_weighted_sum += x * weight;
    y_weighted_sum += y * weight;
  }
  if (!(result.total_weight > 0.0)) {
    return result;
  }

  result.position.x = x_weighted_sum / result.total_weight;
  result.position.y = y_weighted_sum / result.total_weight;
  result.valid = true;
  return result;
}

struct BorderProjection {
  bool valid = false;
  GridPoint position;
  double scale = std::numeric_limits<double>::quiet_NaN();
};

inline void validate_grid_point(const GridPoint& point) {
  const double grid_max = static_cast<double>(kGridWidth - 1U);
  if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0.0 ||
      point.x > grid_max || point.y < 0.0 || point.y > grid_max) {
    throw std::invalid_argument("grid point must be finite and inside 5x5");
  }
}

// Extend the ray origin -> target until it reaches the first 5x5 boundary.
// A target coincident with the origin has no direction and is reported as
// invalid rather than selecting an arbitrary border crystal.
inline BorderProjection extrapolate_to_grid_border(const GridPoint& origin,
                                                    const GridPoint& target) {
  validate_grid_point(origin);
  validate_grid_point(target);
  const double delta_x = target.x - origin.x;
  const double delta_y = target.y - origin.y;
  const double direction_tolerance = 1.0e-12;
  if (std::hypot(delta_x, delta_y) <= direction_tolerance) {
    return BorderProjection{};
  }

  const double grid_max = static_cast<double>(kGridWidth - 1U);
  double x_scale = std::numeric_limits<double>::infinity();
  double y_scale = std::numeric_limits<double>::infinity();
  if (delta_x > direction_tolerance) {
    x_scale = (grid_max - origin.x) / delta_x;
  } else if (delta_x < -direction_tolerance) {
    x_scale = (0.0 - origin.x) / delta_x;
  }
  if (delta_y > direction_tolerance) {
    y_scale = (grid_max - origin.y) / delta_y;
  } else if (delta_y < -direction_tolerance) {
    y_scale = (0.0 - origin.y) / delta_y;
  }

  const double scale = std::min(x_scale, y_scale);
  if (!std::isfinite(scale) || !(scale > direction_tolerance)) {
    return BorderProjection{};
  }

  BorderProjection result;
  result.valid = true;
  result.scale = scale;
  result.position.x =
      std::max(0.0, std::min(grid_max, origin.x + scale * delta_x));
  result.position.y =
      std::max(0.0, std::min(grid_max, origin.y + scale * delta_y));
  return result;
}

inline BorderProjection extrapolate_to_grid_border(
    const int central_crystal, const GridPoint& target) {
  validate_crystal_index(central_crystal);
  const std::size_t central = static_cast<std::size_t>(central_crystal);
  const GridPoint origin{static_cast<double>(central % kGridWidth),
                         static_cast<double>(central / kGridWidth)};
  return extrapolate_to_grid_border(origin, target);
}

inline bool is_outer_ring_crystal(const int crystal) {
  validate_crystal_index(crystal);
  const std::size_t index = static_cast<std::size_t>(crystal);
  const std::size_t x = index % kGridWidth;
  const std::size_t y = index / kGridWidth;
  return x == 0U || x + 1U == kGridWidth || y == 0U ||
         y + 1U == kGridWidth;
}

// Distance ties are resolved by the lower crystal index, independent of
// container ordering or floating-point rounding at an exact half-cell.
inline int nearest_available_outer_crystal(
    const GridPoint& border_position, const CrystalMask& available,
    const CrystalMask& excluded) {
  validate_grid_point(border_position);
  const double tie_tolerance = 1.0e-12;
  double best_distance_squared = std::numeric_limits<double>::infinity();
  int best_crystal = -1;
  for (std::size_t crystal = 0U; crystal < kCrystalCount; ++crystal) {
    if (!available.test(crystal) || excluded.test(crystal) ||
        !is_outer_ring_crystal(static_cast<int>(crystal))) {
      continue;
    }
    const double x = static_cast<double>(crystal % kGridWidth);
    const double y = static_cast<double>(crystal / kGridWidth);
    const double delta_x = x - border_position.x;
    const double delta_y = y - border_position.y;
    const double distance_squared = delta_x * delta_x + delta_y * delta_y;
    if (distance_squared < best_distance_squared - tie_tolerance ||
        (std::abs(distance_squared - best_distance_squared) <= tie_tolerance &&
         (best_crystal < 0 || static_cast<int>(crystal) < best_crystal))) {
      best_distance_squared = distance_squared;
      best_crystal = static_cast<int>(crystal);
    }
  }
  return best_crystal;
}

// Select the physical border cell implied by the projection without consulting
// channel availability.  The caller can then reject an unavailable target
// instead of silently replacing it with a different direction.
inline int nearest_outer_crystal(const GridPoint& border_position,
                                 const CrystalMask& allowed,
                                 const CrystalMask& excluded) {
  validate_grid_point(border_position);
  const double tie_tolerance = 1.0e-12;
  double best_distance_squared = std::numeric_limits<double>::infinity();
  int best_crystal = -1;
  for (std::size_t crystal = 0U; crystal < kCrystalCount; ++crystal) {
    if (!allowed.test(crystal) || excluded.test(crystal) ||
        !is_outer_ring_crystal(static_cast<int>(crystal))) {
      continue;
    }
    const double x = static_cast<double>(crystal % kGridWidth);
    const double y = static_cast<double>(crystal / kGridWidth);
    const double delta_x = x - border_position.x;
    const double delta_y = y - border_position.y;
    const double distance_squared = delta_x * delta_x + delta_y * delta_y;
    if (distance_squared < best_distance_squared - tie_tolerance ||
        (std::abs(distance_squared - best_distance_squared) <= tie_tolerance &&
         (best_crystal < 0 || static_cast<int>(crystal) < best_crystal))) {
      best_distance_squared = distance_squared;
      best_crystal = static_cast<int>(crystal);
    }
  }
  return best_crystal;
}

inline int nearest_available_outer_crystal(
    const GridPoint& border_position, const CrystalMask& available) {
  return nearest_available_outer_crystal(border_position, available,
                                         CrystalMask{});
}

struct PositionDirectedClusterConfig {
  double log_weight_offset = 4.0;
  double minimum_cog_displacement = 0.0;
  double minimum_outer_significance = 0.0;
  double outer_weight = 1.0;
  bool apply_outer_significance_gate = true;
  CrystalMask allowed_outer_crystals = all_crystals_mask();
  GridPoint direction_origin;
};

struct PositionDirectedClusterResult {
  ClusterResult cluster;
  LogWeightedCogResult cog;
  BorderProjection projection;
  double cog_displacement = 0.0;
  int outer_crystal = -1;
  double outer_significance = std::numeric_limits<double>::quiet_NaN();
  bool outer_added = false;
};

inline void validate_position_directed_config(
    const PositionDirectedClusterConfig& config) {
  if (!(config.log_weight_offset > 0.0) ||
      !std::isfinite(config.log_weight_offset)) {
    throw std::invalid_argument("log-weight offset must be finite and positive");
  }
  if (!std::isfinite(config.minimum_cog_displacement) ||
      config.minimum_cog_displacement < 0.0) {
    throw std::invalid_argument(
        "minimum COG displacement must be finite and non-negative");
  }
  validate_threshold(config.minimum_outer_significance);
  if (!(config.outer_weight > 0.0) || !std::isfinite(config.outer_weight)) {
    throw std::invalid_argument("outer weight must be finite and positive");
  }
  const bool origin_x_finite = std::isfinite(config.direction_origin.x);
  const bool origin_y_finite = std::isfinite(config.direction_origin.y);
  if (origin_x_finite != origin_y_finite) {
    throw std::invalid_argument(
        "direction origin coordinates must both be finite or both be unset");
  }
  if (origin_x_finite) {
    validate_grid_point(config.direction_origin);
  }
}

inline PositionDirectedClusterResult position_directed_outer_cluster(
    const CrystalSignals& signals, const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma, const int central_crystal,
    const CrystalMask& three_by_three_mask, const CrystalMask& available,
    const PositionDirectedClusterConfig& config) {
  validate_crystal_index(central_crystal);
  validate_position_directed_config(config);
  const std::size_t central = static_cast<std::size_t>(central_crystal);
  if (!three_by_three_mask.test(central)) {
    throw std::invalid_argument("3x3 mask must contain the central crystal");
  }
  const std::size_t central_x = central % kGridWidth;
  const std::size_t central_y = central / kGridWidth;
  if (central_x == 0U || central_x + 1U == kGridWidth || central_y == 0U ||
      central_y + 1U == kGridWidth) {
    throw std::invalid_argument("central crystal must have a geometric 3x3");
  }
  CrystalMask expected_three_by_three;
  for (int delta_y = -1; delta_y <= 1; ++delta_y) {
    for (int delta_x = -1; delta_x <= 1; ++delta_x) {
      const std::size_t x = static_cast<std::size_t>(
          static_cast<int>(central_x) + delta_x);
      const std::size_t y = static_cast<std::size_t>(
          static_cast<int>(central_y) + delta_y);
      expected_three_by_three.set(y * kGridWidth + x);
    }
  }
  if (three_by_three_mask != expected_three_by_three) {
    throw std::invalid_argument("direction mask must be the geometric 3x3");
  }
  if ((three_by_three_mask & available) != three_by_three_mask) {
    throw std::invalid_argument("all direction-defining 3x3 crystals must be available");
  }

  PositionDirectedClusterResult result;
  result.cluster = fixed_mask_cluster(signals, three_by_three_mask);
  CrystalSignals cog_signals = signals;
  for (std::size_t crystal = 0U; crystal < kCrystalCount; ++crystal) {
    if (!three_by_three_mask.test(crystal)) {
      continue;
    }
    if (!std::isfinite(pedestal_mean[crystal])) {
      throw std::invalid_argument("COG pedestal means must be finite");
    }
    cog_signals[crystal] -= pedestal_mean[crystal];
  }
  result.cog = log_weighted_cog(cog_signals, three_by_three_mask,
                                config.log_weight_offset);
  if (!result.cog.valid) {
    return result;
  }

  GridPoint direction_origin{
      static_cast<double>(central_x), static_cast<double>(central_y)};
  if (std::isfinite(config.direction_origin.x)) {
    direction_origin = config.direction_origin;
  }
  result.cog_displacement =
      std::hypot(result.cog.position.x - direction_origin.x,
                 result.cog.position.y - direction_origin.y);
  if (result.cog_displacement <= config.minimum_cog_displacement) {
    return result;
  }

  result.projection =
      extrapolate_to_grid_border(direction_origin, result.cog.position);
  if (!result.projection.valid) {
    return result;
  }
  result.outer_crystal = nearest_outer_crystal(
      result.projection.position, config.allowed_outer_crystals,
      three_by_three_mask);
  if (result.outer_crystal < 0) {
    return result;
  }
  if (!available.test(static_cast<std::size_t>(result.outer_crystal))) {
    return result;
  }

  result.outer_significance =
      signal_significance(signals, pedestal_mean, pedestal_sigma,
                          result.outer_crystal);
  if (config.apply_outer_significance_gate &&
      result.outer_significance <= config.minimum_outer_significance) {
    return result;
  }

  const std::size_t outer = static_cast<std::size_t>(result.outer_crystal);
  result.cluster.mask.set(outer);
  result.cluster.signal +=
      config.outer_weight * (signals[outer] - pedestal_mean[outer]);
  result.outer_added = true;
  return result;
}

inline PositionDirectedClusterResult position_directed_outer_cluster(
    const CrystalSignals& signals, const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma, const int central_crystal,
    const CrystalMask& three_by_three_mask,
    const PositionDirectedClusterConfig& config) {
  return position_directed_outer_cluster(
      signals, pedestal_mean, pedestal_sigma, central_crystal,
      three_by_three_mask, all_crystals_mask(), config);
}

inline double signal_significance(const CrystalSignals& signals,
                                  const CrystalSignals& pedestal_mean,
                                  const CrystalSignals& pedestal_sigma,
                                  const int crystal) {
  validate_crystal_index(crystal);
  const std::size_t index = static_cast<std::size_t>(crystal);
  if (!std::isfinite(signals[index]) ||
      !std::isfinite(pedestal_mean[index])) {
    throw std::invalid_argument(
        "signal and pedestal mean must be finite");
  }
  if (!(pedestal_sigma[index] > 0.0) ||
      !std::isfinite(pedestal_sigma[index])) {
    throw std::invalid_argument(
        "pedestal sigma must be finite and positive");
  }
  return (signals[index] - pedestal_mean[index]) / pedestal_sigma[index];
}

inline ClusterResult adaptive_three_by_three_cluster(
    const CrystalSignals& signals, const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma, const int central_crystal,
    const std::array<int, kNeighborCount>& neighbors,
    const double threshold, const CrystalMask& available) {
  validate_threshold(threshold);
  cluster_diagnostics::validate_cluster_definition(central_crystal,
                                                    neighbors);
  const std::size_t central = static_cast<std::size_t>(central_crystal);
  if (!available.test(central)) {
    throw std::invalid_argument("central crystal must be available");
  }

  ClusterResult result;
  result.mask.set(central);
  for (const int neighbor : neighbors) {
    const std::size_t index = static_cast<std::size_t>(neighbor);
    if (!available.test(index)) {
      continue;
    }
    if (signal_significance(signals, pedestal_mean, pedestal_sigma,
                            neighbor) > threshold) {
      result.mask.set(index);
    }
  }
  result.signal = fixed_mask_sum(signals, result.mask);
  return result;
}

inline ClusterResult adaptive_three_by_three_cluster(
    const CrystalSignals& signals, const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma, const int central_crystal,
    const std::array<int, kNeighborCount>& neighbors,
    const double threshold) {
  return adaptive_three_by_three_cluster(
      signals, pedestal_mean, pedestal_sigma, central_crystal, neighbors,
      threshold, all_crystals_mask());
}

inline ClusterResult topological_grow_cluster(
    const CrystalSignals& signals, const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma, const int central_crystal,
    const double threshold, const CrystalMask& available) {
  validate_crystal_index(central_crystal);
  validate_threshold(threshold);
  const std::size_t central = static_cast<std::size_t>(central_crystal);
  if (!available.test(central)) {
    throw std::invalid_argument("central crystal must be available");
  }

  ClusterResult result;
  result.mask.set(central);
  CrystalMask visited;
  visited.set(central);
  std::array<std::size_t, kCrystalCount> frontier{};
  std::size_t frontier_begin = 0U;
  std::size_t frontier_end = 1U;
  frontier[0] = central;

  while (frontier_begin < frontier_end) {
    const std::size_t seed = frontier[frontier_begin++];
    const int seed_x = static_cast<int>(seed % kGridWidth);
    const int seed_y = static_cast<int>(seed / kGridWidth);
    for (int delta_y = -1; delta_y <= 1; ++delta_y) {
      for (int delta_x = -1; delta_x <= 1; ++delta_x) {
        if (delta_x == 0 && delta_y == 0) {
          continue;
        }
        const int x = seed_x + delta_x;
        const int y = seed_y + delta_y;
        if (x < 0 || x >= static_cast<int>(kGridWidth) || y < 0 ||
            y >= static_cast<int>(kGridWidth)) {
          continue;
        }
        const std::size_t crystal =
            static_cast<std::size_t>(y) * kGridWidth +
            static_cast<std::size_t>(x);
        if (visited.test(crystal)) {
          continue;
        }
        visited.set(crystal);
        if (!available.test(crystal)) {
          continue;
        }
        if (signal_significance(signals, pedestal_mean, pedestal_sigma,
                                static_cast<int>(crystal)) <= threshold) {
          continue;
        }
        result.mask.set(crystal);
        frontier[frontier_end++] = crystal;
      }
    }
  }

  result.signal = fixed_mask_sum(signals, result.mask);
  return result;
}

inline ClusterResult topological_grow_cluster(
    const CrystalSignals& signals, const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma, const int central_crystal,
    const double threshold) {
  return topological_grow_cluster(
      signals, pedestal_mean, pedestal_sigma, central_crystal, threshold,
      all_crystals_mask());
}

class RunningMoments {
 public:
  void add(const double value) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("running-moment values must be finite");
    }
    ++count_;
    const double delta = value - mean_;
    mean_ += delta / static_cast<double>(count_);
    second_moment_ += delta * (value - mean_);
  }

  std::uint64_t count() const { return count_; }

  double mean() const {
    require_observations();
    return mean_;
  }

  double population_rms() const {
    require_observations();
    return std::sqrt(std::max(
        0.0, second_moment_ / static_cast<double>(count_)));
  }

 private:
  void require_observations() const {
    if (count_ == 0U) {
      throw std::logic_error("running moments require an observation");
    }
  }

  std::uint64_t count_ = 0U;
  double mean_ = 0.0;
  double second_moment_ = 0.0;
};

struct RobustLocationScale {
  double median = std::numeric_limits<double>::quiet_NaN();
  double r68 = std::numeric_limits<double>::quiet_NaN();
};

inline RobustLocationScale robust_location_scale(
    const std::vector<double>& values) {
  RobustLocationScale result;
  result.median = cluster_diagnostics::interpolated_quantile(values, 0.50);
  result.r68 = cluster_diagnostics::r68(values);
  return result;
}

}  // namespace reassociated_cluster_optimization

#endif
