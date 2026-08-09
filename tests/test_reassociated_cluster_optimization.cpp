#include "reassociated_cluster_optimization.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

bool close_to(const double lhs, const double rhs,
              const double tolerance = 1.0e-12) {
  return std::abs(lhs - rhs) <= tolerance;
}

template <typename Exception, typename Callable>
bool rejects(Callable callable) {
  try {
    callable();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  using namespace reassociated_cluster_optimization;

  assert(std::string(dataset_split_name(DatasetSplit::development)) ==
         "development");
  assert(std::string(dataset_split_name(DatasetSplit::validation)) ==
         "validation");
  assert(std::string(dataset_split_name(DatasetSplit::lockbox)) ==
         "lockbox");
  assert(macroblock_id(0, 10) == 0);
  assert(macroblock_id(9, 10) == 0);
  assert(macroblock_id(10, 10) == 1);
  assert(macroblock_id(-1, 10) == -1);
  assert(macroblock_id(-10, 10) == -1);
  assert(macroblock_id(-11, 10) == -2);
  assert(macroblock_split(0, 10) == DatasetSplit::development);
  assert(macroblock_split(29, 10) == DatasetSplit::development);
  assert(macroblock_split(30, 10) == DatasetSplit::validation);
  assert(macroblock_split(40, 10) == DatasetSplit::lockbox);
  assert(macroblock_split(50, 10) == DatasetSplit::development);
  assert(macroblock_split(-1, 10) == DatasetSplit::lockbox);
  assert(macroblock_split(-11, 10) == DatasetSplit::validation);
  assert(rejects<std::invalid_argument>([] { macroblock_split(0, 0); }));

  CrystalSignals signals{};
  for (std::size_t crystal = 0U; crystal < kCrystalCount; ++crystal) {
    signals[crystal] = static_cast<double>(crystal);
  }
  CrystalMask fixed_mask;
  fixed_mask.set(6U);
  fixed_mask.set(12U);
  fixed_mask.set(18U);
  assert(close_to(fixed_mask_sum(signals, fixed_mask), 36.0));
  const ClusterResult fixed = fixed_mask_cluster(signals, fixed_mask);
  assert(close_to(fixed.signal, 36.0));
  assert(fixed.crystal_count() == 3U);
  assert(fixed.contains(12));
  assert(!fixed.contains(11));
  assert(rejects<std::out_of_range>([&fixed] { fixed.contains(25); }));
  signals[6] = std::numeric_limits<double>::quiet_NaN();
  assert(rejects<std::invalid_argument>([&signals, &fixed_mask] {
    fixed_mask_sum(signals, fixed_mask);
  }));

  CrystalMask three_by_three_mask;
  three_by_three_mask.set(12U);
  const std::array<int, kNeighborCount> neighbors =
      {{6, 7, 8, 11, 13, 16, 17, 18}};
  for (const int neighbor : neighbors) {
    three_by_three_mask.set(static_cast<std::size_t>(neighbor));
  }

  CrystalSignals directed_signals{};
  CrystalSignals directed_pedestal_mean{};
  CrystalSignals directed_pedestal_sigma{};
  directed_pedestal_sigma.fill(1.0);
  directed_signals[12] = 100.0;
  directed_signals[13] = 50.0;
  directed_signals[14] = 5.0;
  directed_signals[4] = 100000.0;

  const LogWeightedCogResult right_cog =
      log_weighted_cog(directed_signals, three_by_three_mask);
  assert(right_cog.valid);
  assert(close_to(right_cog.positive_signal, 150.0));
  assert(right_cog.position.x > 2.0);
  assert(close_to(right_cog.position.y, 2.0));
  const BorderProjection right_edge =
      extrapolate_to_grid_border(12, right_cog.position);
  assert(right_edge.valid);
  assert(close_to(right_edge.position.x, 4.0));
  assert(close_to(right_edge.position.y, 2.0));

  const BorderProjection upper_left_corner =
      extrapolate_to_grid_border(GridPoint{2.0, 2.0},
                                 GridPoint{1.5, 1.5});
  assert(upper_left_corner.valid);
  assert(close_to(upper_left_corner.position.x, 0.0));
  assert(close_to(upper_left_corner.position.y, 0.0));

  CrystalMask outer_available = all_crystals_mask();
  assert(nearest_available_outer_crystal(GridPoint{4.0, 2.5},
                                         outer_available) == 14);
  outer_available.reset(14U);
  assert(nearest_available_outer_crystal(right_edge.position,
                                         outer_available) == 9);
  CrystalMask no_outer_available;
  no_outer_available.set(12U);
  assert(nearest_available_outer_crystal(right_edge.position,
                                         no_outer_available) == -1);

  PositionDirectedClusterConfig directed_config;
  directed_config.minimum_cog_displacement = 0.1;
  directed_config.minimum_outer_significance = 4.0;
  directed_config.outer_weight = 0.5;
  const PositionDirectedClusterResult right_cluster =
      position_directed_outer_cluster(
          directed_signals, directed_pedestal_mean, directed_pedestal_sigma,
          12, three_by_three_mask, directed_config);
  assert(right_cluster.outer_added);
  assert(right_cluster.outer_crystal == 14);
  assert(right_cluster.cluster.crystal_count() == 10U);
  assert(close_to(right_cluster.cluster.signal, 152.5));

  CrystalSignals direction_removed_mean = directed_pedestal_mean;
  direction_removed_mean[13] = 50.0;
  const PositionDirectedClusterResult pedestal_centered =
      position_directed_outer_cluster(
          directed_signals, direction_removed_mean, directed_pedestal_sigma,
          12, three_by_three_mask, directed_config);
  assert(pedestal_centered.cog.valid);
  assert(close_to(pedestal_centered.cog_displacement, 0.0));
  assert(!pedestal_centered.outer_added);

  directed_signals[9] = 6.0;
  const PositionDirectedClusterResult unavailable_nearest =
      position_directed_outer_cluster(
          directed_signals, directed_pedestal_mean, directed_pedestal_sigma,
          12, three_by_three_mask, outer_available, directed_config);
  assert(!unavailable_nearest.outer_added);
  assert(unavailable_nearest.outer_crystal == 14);
  assert(close_to(unavailable_nearest.cluster.signal, 150.0));

  CrystalSignals corner_signals{};
  corner_signals[12] = 100.0;
  corner_signals[6] = 50.0;
  corner_signals[0] = 5.0;
  corner_signals[2] = 5.0;
  PositionDirectedClusterConfig cardinal_config = directed_config;
  cardinal_config.allowed_outer_crystals.reset();
  for (const std::size_t crystal : {2U, 10U, 14U, 22U}) {
    cardinal_config.allowed_outer_crystals.set(crystal);
  }
  const PositionDirectedClusterResult cardinal_cluster =
      position_directed_outer_cluster(
          corner_signals, directed_pedestal_mean, directed_pedestal_sigma,
          12, three_by_three_mask, cardinal_config);
  assert(cardinal_cluster.outer_added);
  assert(cardinal_cluster.outer_crystal == 2);

  PositionDirectedClusterConfig shifted_origin_config = directed_config;
  shifted_origin_config.direction_origin = GridPoint{1.5, 2.0};
  const PositionDirectedClusterResult shifted_origin_cluster =
      position_directed_outer_cluster(
          directed_signals, directed_pedestal_mean, directed_pedestal_sigma,
          12, three_by_three_mask, shifted_origin_config);
  assert(shifted_origin_cluster.outer_added);
  assert(shifted_origin_cluster.outer_crystal == 14);
  assert(shifted_origin_cluster.cog_displacement >
         right_cluster.cog_displacement);

  PositionDirectedClusterConfig no_gate_config = directed_config;
  no_gate_config.apply_outer_significance_gate = false;
  corner_signals[0] = -20.0;
  const PositionDirectedClusterResult no_gate_cluster =
      position_directed_outer_cluster(
          corner_signals, directed_pedestal_mean, directed_pedestal_sigma,
          12, three_by_three_mask, no_gate_config);
  assert(no_gate_cluster.outer_added);
  assert(no_gate_cluster.outer_crystal == 0);

  corner_signals[0] = 5.0;
  const PositionDirectedClusterResult corner_cluster =
      position_directed_outer_cluster(
          corner_signals, directed_pedestal_mean, directed_pedestal_sigma,
          12, three_by_three_mask, directed_config);
  assert(corner_cluster.outer_added);
  assert(corner_cluster.outer_crystal == 0);

  PositionDirectedClusterConfig displacement_gate = directed_config;
  displacement_gate.minimum_cog_displacement = 1.0;
  const PositionDirectedClusterResult displacement_rejected =
      position_directed_outer_cluster(
          directed_signals, directed_pedestal_mean, directed_pedestal_sigma,
          12, three_by_three_mask, displacement_gate);
  assert(!displacement_rejected.outer_added);

  PositionDirectedClusterConfig significance_gate = directed_config;
  significance_gate.minimum_outer_significance = 5.0;
  const PositionDirectedClusterResult significance_rejected =
      position_directed_outer_cluster(
          directed_signals, directed_pedestal_mean, directed_pedestal_sigma,
          12, three_by_three_mask, significance_gate);
  assert(!significance_rejected.outer_added);
  assert(significance_rejected.outer_crystal == 14);

  CrystalSignals centered_signals{};
  centered_signals[12] = 100.0;
  centered_signals[4] = 100000.0;
  const PositionDirectedClusterResult no_direction =
      position_directed_outer_cluster(
          centered_signals, directed_pedestal_mean, directed_pedestal_sigma,
          12, three_by_three_mask, directed_config);
  assert(no_direction.cog.valid);
  assert(close_to(no_direction.cog_displacement, 0.0));
  assert(!no_direction.projection.valid);
  assert(no_direction.outer_crystal == -1);
  assert(!no_direction.outer_added);

  signals.fill(0.0);
  CrystalSignals pedestal_mean{};
  CrystalSignals pedestal_sigma{};
  pedestal_sigma.fill(1.0);
  signals[12] = 1.0;
  signals[6] = 2.1;
  signals[7] = 2.0;
  signals[18] = 5.0;
  signals[0] = 100.0;
  const ClusterResult adaptive = adaptive_three_by_three_cluster(
      signals, pedestal_mean, pedestal_sigma, 12, neighbors, 2.0);
  assert(adaptive.crystal_count() == 3U);
  assert(adaptive.contains(12));
  assert(adaptive.contains(6));
  assert(adaptive.contains(18));
  assert(!adaptive.contains(7));
  assert(!adaptive.contains(0));
  assert(close_to(adaptive.signal, 8.1));

  CrystalMask available = all_crystals_mask();
  available.reset(6U);
  pedestal_sigma[6] = 0.0;
  const ClusterResult unavailable = adaptive_three_by_three_cluster(
      signals, pedestal_mean, pedestal_sigma, 12, neighbors, 2.0,
      available);
  assert(!unavailable.contains(6));
  assert(unavailable.crystal_count() == 2U);
  available.reset(12U);
  assert(rejects<std::invalid_argument>([&] {
    adaptive_three_by_three_cluster(signals, pedestal_mean, pedestal_sigma,
                                    12, neighbors, 2.0, available);
  }));
  assert(rejects<std::invalid_argument>([&] {
    adaptive_three_by_three_cluster(
        signals, pedestal_mean, pedestal_sigma, 12, neighbors,
        std::numeric_limits<double>::infinity());
  }));
  assert(rejects<std::invalid_argument>([&] {
    CrystalSignals invalid_sigma = pedestal_sigma;
    invalid_sigma[18] = 0.0;
    adaptive_three_by_three_cluster(signals, pedestal_mean, invalid_sigma,
                                    12, neighbors, 2.0);
  }));

  signals.fill(0.0);
  pedestal_sigma.fill(1.0);
  signals[12] = 10.0;
  signals[6] = 3.0;
  signals[0] = 4.0;
  signals[18] = 5.0;
  signals[24] = 6.0;
  signals[4] = 100.0;
  const ClusterResult grown = topological_grow_cluster(
      signals, pedestal_mean, pedestal_sigma, 12, 2.0);
  assert(grown.crystal_count() == 5U);
  assert(grown.contains(12));
  assert(grown.contains(6));
  assert(grown.contains(0));
  assert(grown.contains(18));
  assert(grown.contains(24));
  assert(!grown.contains(4));
  assert(close_to(grown.signal, 28.0));

  available = all_crystals_mask();
  available.reset(18U);
  pedestal_sigma[18] = 0.0;
  const ClusterResult blocked = topological_grow_cluster(
      signals, pedestal_mean, pedestal_sigma, 12, 2.0, available);
  assert(!blocked.contains(18));
  assert(!blocked.contains(24));
  assert(blocked.contains(6));
  assert(blocked.contains(0));
  assert(blocked.crystal_count() == 3U);
  assert(rejects<std::invalid_argument>([&] {
    topological_grow_cluster(signals, pedestal_mean, pedestal_sigma, 25,
                             2.0);
  }));

  RunningMoments moments;
  moments.add(1.0);
  moments.add(2.0);
  moments.add(3.0);
  assert(moments.count() == 3U);
  assert(close_to(moments.mean(), 2.0));
  assert(close_to(moments.population_rms(), std::sqrt(2.0 / 3.0)));
  assert(rejects<std::invalid_argument>([&moments] {
    moments.add(std::numeric_limits<double>::quiet_NaN());
  }));
  assert(rejects<std::logic_error>([] {
    RunningMoments empty;
    empty.mean();
  }));

  const RobustLocationScale robust =
      robust_location_scale({0.0, 1.0, 2.0, 3.0, 4.0});
  assert(close_to(robust.median, 2.0));
  assert(close_to(robust.r68, 1.36));
  assert(rejects<std::invalid_argument>([] {
    robust_location_scale({});
  }));

  std::cout << "reassociated cluster optimization unit tests passed\n";
  return 0;
}
