#include "cluster_diagnostics.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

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
  using cluster_diagnostics::CoefficientMode;
  using cluster_diagnostics::CrystalCovariance;
  using cluster_diagnostics::CrystalMask;
  using cluster_diagnostics::CrystalSignals;

  assert(cluster_diagnostics::parse_coefficient_mode("final") ==
         CoefficientMode::final);
  assert(cluster_diagnostics::parse_coefficient_mode("local") ==
         CoefficientMode::local);
  assert(std::string(cluster_diagnostics::coefficient_mode_name(
             CoefficientMode::final)) == "final");
  assert(std::string(cluster_diagnostics::coefficient_mode_name(
             CoefficientMode::local)) == "local");
  assert(rejects<std::invalid_argument>([] {
    cluster_diagnostics::parse_coefficient_mode("global");
  }));

  cluster_diagnostics::RunningCovariance<3U> covariance;
  covariance.add({{1.0, 2.0, 5.0}});
  covariance.add({{2.0, 4.0, 5.0}});
  covariance.add({{3.0, 6.0, 5.0}});
  assert(covariance.count() == 3U);
  assert(close_to(covariance.mean(0U), 2.0));
  assert(close_to(covariance.mean(1U), 4.0));
  assert(close_to(covariance.mean(2U), 5.0));
  assert(close_to(covariance.covariance(0U, 0U), 2.0 / 3.0));
  assert(close_to(covariance.covariance(0U, 1U), 4.0 / 3.0));
  assert(close_to(covariance.rms(0U), std::sqrt(2.0 / 3.0)));
  assert(close_to(covariance.correlation(0U, 1U), 1.0));
  assert(std::isnan(covariance.correlation(0U, 2U)));
  assert(close_to(covariance.variance_of_sum({0, 1}), 6.0));
  assert(close_to(covariance.variance_of_sum({}), 0.0));
  assert(rejects<std::invalid_argument>([&covariance] {
    covariance.variance_of_sum({0, 0});
  }));
  assert(rejects<std::invalid_argument>([&covariance] {
    covariance.variance_of_sum({0, 3});
  }));
  const auto sample = covariance.sample_covariance();
  assert(close_to(sample[0][0], 1.0));
  assert(close_to(sample[1][1], 4.0));
  assert(close_to(sample[0][1], 2.0));
  assert(close_to(sample[1][0], 2.0));
  assert(close_to(sample[2][2], 0.0));
  const auto population = covariance.population_covariance();
  assert(close_to(population[0][0], 2.0 / 3.0));
  assert(close_to(population[0][1], 4.0 / 3.0));
  assert(rejects<std::invalid_argument>([] {
    cluster_diagnostics::RunningCovariance<2U> invalid;
    invalid.add({{0.0, std::numeric_limits<double>::quiet_NaN()}});
  }));
  assert(rejects<std::logic_error>([] {
    cluster_diagnostics::RunningCovariance<2U> insufficient;
    insufficient.add({{1.0, 2.0}});
    insufficient.sample_covariance();
  }));

  const std::array<int, cluster_diagnostics::kNeighborCount> neighbors =
      {{6, 7, 8, 11, 13, 16, 17, 18}};
  const auto subsets =
      cluster_diagnostics::enumerate_neighbor_subsets(12, neighbors);
  assert(subsets.size() == 256U);
  std::set<unsigned long long> unique_masks;
  std::array<std::size_t, cluster_diagnostics::kNeighborCount + 1U> counts{};
  for (std::size_t index = 0; index < subsets.size(); ++index) {
    const auto& subset = subsets[index];
    assert(subset.neighbor_bits == index);
    assert(subset.mask.test(12U));
    assert(subset.mask.count() == subset.number_of_neighbors() + 1U);
    assert(subset.crystals.front() == 12);
    assert(unique_masks.insert(subset.mask.to_ullong()).second);
    ++counts[subset.number_of_neighbors()];
  }
  assert(subsets.front().mask.count() == 1U);
  assert(subsets.back().mask.count() == 9U);
  assert(counts[0] == 1U);
  assert(counts[1] == 8U);
  assert(counts[7] == 8U);
  assert(counts[8] == 1U);
  assert(rejects<std::invalid_argument>([&neighbors] {
    cluster_diagnostics::enumerate_neighbor_subsets(25, neighbors);
  }));
  assert(rejects<std::invalid_argument>([] {
    cluster_diagnostics::enumerate_neighbor_subsets(
        12, std::array<int, cluster_diagnostics::kNeighborCount>{
                {6, 7, 8, 11, 12, 16, 17, 18}});
  }));
  assert(rejects<std::invalid_argument>([] {
    cluster_diagnostics::enumerate_neighbor_subsets(
        12, std::array<int, cluster_diagnostics::kNeighborCount>{
                {6, 7, 8, 11, 13, 16, 17, 17}});
  }));

  CrystalSignals signals{};
  for (std::size_t crystal = 0;
       crystal < cluster_diagnostics::kCrystalCount; ++crystal) {
    signals[crystal] = static_cast<double>(crystal);
  }
  CrystalMask selected;
  selected.set(6U);
  selected.set(12U);
  selected.set(18U);
  assert(close_to(cluster_diagnostics::sum_crystals(signals, selected),
                  36.0));
  assert(close_to(
      cluster_diagnostics::sum_crystals(signals, {6, 12, 18}), 36.0));
  assert(rejects<std::invalid_argument>([&signals] {
    cluster_diagnostics::sum_crystals(signals, {6, 6});
  }));
  assert(rejects<std::invalid_argument>([&signals] {
    cluster_diagnostics::sum_crystals(signals, std::vector<int>{25});
  }));
  signals[0] = std::numeric_limits<double>::quiet_NaN();
  assert(close_to(cluster_diagnostics::sum_crystals(signals, selected),
                  36.0));
  selected.set(0U);
  assert(rejects<std::invalid_argument>([&signals, &selected] {
    cluster_diagnostics::sum_crystals(signals, selected);
  }));

  CrystalCovariance crystal_covariance{};
  crystal_covariance[6][6] = 7.0;
  crystal_covariance[12][12] = 13.0;
  crystal_covariance[6][12] = 0.5;
  crystal_covariance[12][6] = 0.5;
  CrystalMask pair;
  pair.set(6U);
  pair.set(12U);
  assert(close_to(
      cluster_diagnostics::quadratic_variance(crystal_covariance, pair),
      21.0));
  crystal_covariance[6][6] = -2.0;
  crystal_covariance[12][12] = 0.0;
  crystal_covariance[6][12] = 0.0;
  crystal_covariance[12][6] = 0.0;
  assert(rejects<std::invalid_argument>([&crystal_covariance, &pair] {
    cluster_diagnostics::quadratic_variance(crystal_covariance, pair);
  }));
  crystal_covariance[6][6] = std::numeric_limits<double>::infinity();
  assert(rejects<std::invalid_argument>([&crystal_covariance, &pair] {
    cluster_diagnostics::quadratic_variance(crystal_covariance, pair);
  }));

  const std::vector<double> robust_values =
      {100.0, 8.0, 0.0, 7.0, 1.0, 6.0, 2.0, 5.0, 3.0, 4.0};
  const auto window68 =
      cluster_diagnostics::narrowest_fraction_window(robust_values, 0.68);
  assert(window68.count == 7U);
  assert(close_to(window68.low, 0.0));
  assert(close_to(window68.high, 6.0));
  assert(close_to(window68.mean, 3.0));
  assert(close_to(cluster_diagnostics::central68_width(robust_values), 6.12));
  assert(close_to(cluster_diagnostics::r68(robust_values), 3.06));
  assert(close_to(cluster_diagnostics::r68_over_median(robust_values),
                  3.06 / 4.5));
  const auto window90 =
      cluster_diagnostics::narrowest_fraction_window(robust_values, 0.90);
  assert(window90.count == 9U);
  assert(close_to(window90.low, 0.0));
  assert(close_to(window90.high, 8.0));
  assert(close_to(window90.mean, 4.0));
  assert(close_to(cluster_diagnostics::rms90(robust_values),
                  std::sqrt(60.0 / 9.0)));
  assert(close_to(cluster_diagnostics::rms90_over_mean(robust_values),
                  std::sqrt(60.0 / 9.0) / 4.0));
  assert(rejects<std::invalid_argument>([] {
    cluster_diagnostics::r68(std::vector<double>{});
  }));
  assert(rejects<std::invalid_argument>([] {
    cluster_diagnostics::rms90(
        {0.0, std::numeric_limits<double>::infinity()});
  }));
  assert(rejects<std::invalid_argument>([&robust_values] {
    cluster_diagnostics::narrowest_fraction_window(robust_values, 0.0);
  }));
  assert(rejects<std::invalid_argument>([] {
    cluster_diagnostics::r68_over_median({-1.0, 0.0, 1.0});
  }));
  assert(rejects<std::invalid_argument>([] {
    cluster_diagnostics::rms90_over_mean({-1.0, 0.0, 1.0});
  }));

  std::cout << "cluster diagnostics unit tests passed\n";
  return 0;
}
