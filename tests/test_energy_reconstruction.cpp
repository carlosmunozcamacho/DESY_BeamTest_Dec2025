#include "energy_reconstruction.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

bool close_to(const double lhs, const double rhs,
              const double tolerance = 1.0e-12) {
  return std::abs(lhs - rhs) < tolerance;
}

template <typename Callable>
bool rejects(Callable callable) {
  try {
    callable();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  using energy_reconstruction::ChannelPolicy;

  assert(close_to(energy_reconstruction::missing_channel_scale(16), 1.0));
  assert(close_to(energy_reconstruction::missing_channel_scale(10), 1.6));
  assert(close_to(energy_reconstruction::missing_channel_scale(9), 16.0 / 9.0));
  assert(close_to(
      energy_reconstruction::corrected_crystal_signal(900.0, 9), 1600.0));
  assert(rejects([] { energy_reconstruction::missing_channel_scale(0); }));
  assert(rejects([] { energy_reconstruction::missing_channel_scale(17); }));
  assert(rejects([] {
    energy_reconstruction::corrected_crystal_signal(
        std::numeric_limits<double>::quiet_NaN(), 16);
  }));

  const double scale = energy_reconstruction::absolute_scale(1.0, 25000.0);
  assert(close_to(scale, 4.0e-5));
  assert(close_to(energy_reconstruction::reconstructed_energy(20000.0, scale),
                  0.8));
  assert(rejects([] { energy_reconstruction::absolute_scale(0.0, 10.0); }));
  assert(rejects([] { energy_reconstruction::absolute_scale(1.0, -10.0); }));
  assert(rejects([] {
    energy_reconstruction::reconstructed_energy(
        10.0, std::numeric_limits<double>::infinity());
  }));

  assert(energy_reconstruction::channel_eligible(
      true, true, 1.2, 0.12, ChannelPolicy::valid));
  assert(energy_reconstruction::channel_eligible(
      true, false, 1.2, 0.12, ChannelPolicy::valid));
  assert(!energy_reconstruction::channel_eligible(
      true, false, 1.2, 0.12, ChannelPolicy::recommended));
  assert(energy_reconstruction::channel_eligible(
      true, true, 1.2, 0.12, ChannelPolicy::recommended, 0.12));
  assert(!energy_reconstruction::channel_eligible(
      true, true, 1.2, 0.1201, ChannelPolicy::valid, 0.12));
  assert(!energy_reconstruction::channel_eligible(
      false, true, 1.2, 0.12, ChannelPolicy::valid));
  assert(!energy_reconstruction::channel_eligible(
      true, true, -1.2, 0.12, ChannelPolicy::valid));
  assert(!energy_reconstruction::channel_eligible(
      true, true, 1.2, std::numeric_limits<double>::quiet_NaN(),
      ChannelPolicy::valid));
  assert(rejects([] {
    energy_reconstruction::channel_eligible(
        true, true, 1.0, 0.1, ChannelPolicy::valid,
        std::numeric_limits<double>::quiet_NaN());
  }));

  std::array<double, energy_reconstruction::kCogCrystalCount> cog_signals{};
  cog_signals[12] = 100.0;
  auto cog = energy_reconstruction::calculate_log_weighted_cog(cog_signals);
  assert(cog.valid);
  assert(close_to(cog.x, 2.0));
  assert(close_to(cog.y, 2.0));
  assert(close_to(cog.total_signal, 100.0));
  assert(cog.contributing_crystals == 1);

  cog_signals.fill(1.0);
  cog = energy_reconstruction::calculate_log_weighted_cog(cog_signals);
  assert(cog.valid);
  assert(close_to(cog.x, 2.0));
  assert(close_to(cog.y, 2.0));
  assert(cog.contributing_crystals == 25);

  cog_signals.fill(0.0);
  cog_signals[7] = 10.0;
  cog = energy_reconstruction::calculate_log_weighted_cog(cog_signals);
  assert(close_to(cog.x, 2.0));
  assert(close_to(cog.y, 1.0));

  cog_signals.fill(0.0);
  cog_signals[0] = 10.0;
  cog_signals[4] = 10.0;
  cog = energy_reconstruction::calculate_log_weighted_cog(cog_signals);
  assert(close_to(cog.x, 2.0));
  assert(close_to(cog.y, 0.0));

  cog_signals.fill(0.0);
  cog_signals[12] = 100.0;
  cog_signals[13] = 1.0;
  cog_signals[0] = -20.0;
  cog = energy_reconstruction::calculate_log_weighted_cog(cog_signals);
  assert(cog.valid);
  assert(close_to(cog.x, 2.0));
  assert(close_to(cog.y, 2.0));
  assert(close_to(cog.total_signal, 101.0));
  assert(cog.contributing_crystals == 1);

  cog_signals.fill(0.0);
  assert(!energy_reconstruction::calculate_log_weighted_cog(cog_signals)
              .valid);
  cog_signals.fill(-1.0);
  assert(!energy_reconstruction::calculate_log_weighted_cog(cog_signals)
              .valid);
  assert(rejects([] {
    std::array<double, energy_reconstruction::kCogCrystalCount> signals{};
    signals[3] = std::numeric_limits<double>::quiet_NaN();
    energy_reconstruction::calculate_log_weighted_cog(signals);
  }));
  assert(rejects([] {
    std::array<double, energy_reconstruction::kCogCrystalCount> signals{};
    energy_reconstruction::calculate_log_weighted_cog(
        signals, std::numeric_limits<double>::infinity());
  }));
  assert(rejects([] {
    std::array<double, energy_reconstruction::kCogCrystalCount> signals{};
    energy_reconstruction::calculate_log_weighted_cog(signals, 0.0);
  }));

  energy_reconstruction::LogWeightedCog cut_cog;
  cut_cog.valid = true;
  cut_cog.x = 2.0;
  cut_cog.y = 2.0;
  assert(energy_reconstruction::passes_cog_box_cut(
      cut_cog, 2.0, 0.25, 2.0, 0.5));
  cut_cog.x = 2.25;
  cut_cog.y = 1.5;
  assert(energy_reconstruction::passes_cog_box_cut(
      cut_cog, 2.0, 0.25, 2.0, 0.5));
  cut_cog.x = 2.251;
  assert(!energy_reconstruction::passes_cog_box_cut(
      cut_cog, 2.0, 0.25, 2.0, 0.5));
  cut_cog.x = 2.0;
  cut_cog.y = 1.499;
  assert(!energy_reconstruction::passes_cog_box_cut(
      cut_cog, 2.0, 0.25, 2.0, 0.5));
  cut_cog.valid = false;
  assert(!energy_reconstruction::passes_cog_box_cut(
      cut_cog, 2.0, 0.25, 2.0, 0.5));
  assert(rejects([&cut_cog] {
    energy_reconstruction::passes_cog_box_cut(
        cut_cog, 2.0, 0.0, 2.0, 0.3);
  }));

  energy_reconstruction::validate_crystal_list(
      {6, 7, 8, 11, 12, 13, 16, 17, 18});
  energy_reconstruction::validate_crystal_list({0, 1}, 2);
  assert(rejects([] {
    energy_reconstruction::validate_crystal_list(std::vector<int>{});
  }));
  assert(rejects([] {
    energy_reconstruction::validate_crystal_list({7, 8, 7});
  }));
  assert(rejects([] {
    energy_reconstruction::validate_crystal_list({24, 25});
  }));
  assert(rejects([] {
    energy_reconstruction::validate_crystal_list({0}, 0);
  }));

  std::cout << "energy reconstruction unit tests passed\n";
  return 0;
}
