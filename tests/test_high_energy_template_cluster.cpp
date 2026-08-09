#include "high_energy_template_cluster.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

bool close_to(const double first, const double second,
              const double tolerance = 1.0e-12) {
  return std::abs(first - second) <=
         tolerance * std::max(1.0, std::max(std::abs(first), std::abs(second)));
}

template <typename Callable>
bool rejects(Callable callable) {
  try {
    callable();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  using namespace high_energy_template_cluster;

  assert(close_to(template_to_gev_scale(2.0e-5, 100.0, 80.0),
                  2.5e-5));
  assert(rejects([] { template_to_gev_scale(0.0, 1.0, 1.0); }));
  assert(rejects([] { template_to_gev_scale(1.0, -1.0, 1.0); }));
  assert(rejects([] { template_to_gev_scale(1.0, 1.0, 0.0); }));
  assert(rejects([] {
    template_to_gev_scale(std::numeric_limits<double>::quiet_NaN(), 1.0,
                          1.0);
  }));
  assert(rejects([] {
    template_to_gev_scale(std::numeric_limits<double>::max(),
                          std::numeric_limits<double>::max(), 1.0);
  }));

  assert(close_to(missing_channel_correction(16U), 1.0));
  assert(close_to(missing_channel_correction(10U), 1.6));
  assert(close_to(missing_channel_correction(1U), 16.0));
  assert(rejects([] { missing_channel_correction(0U); }));
  assert(rejects([] { missing_channel_correction(17U); }));

  std::array<unsigned int, kSampleCount> adc{};
  std::array<unsigned int, kSampleCount> tot{};
  std::array<unsigned int, kSampleCount> hamming{};
  adc.fill(1022U);
  assert(channel_adc_quality(true, adc, tot, hamming));
  assert(!channel_adc_quality(false, adc, tot, hamming));

  adc[19] = 1023U;
  assert(!channel_adc_quality(true, adc, tot, hamming));
  adc[19] = 1022U;
  tot[7] = 1U;
  assert(!channel_adc_quality(true, adc, tot, hamming));
  tot[7] = 0U;
  hamming[0] = 2U;
  assert(!channel_adc_quality(true, adc, tot, hamming));
  hamming[0] = 0U;
  assert(channel_adc_quality(true, adc.data(), tot.data(), hamming.data()));
  assert(rejects([&adc, &tot, &hamming] {
    channel_adc_quality(true, adc.data(), tot.data(), hamming.data(), 19U);
  }));
  assert(rejects([&tot, &hamming] {
    channel_adc_quality<unsigned int>(true, nullptr, tot.data(),
                                      hamming.data());
  }));

  const std::vector<double> robust_values =
      {100.0, 8.0, 0.0, 7.0, 1.0, 6.0, 2.0, 5.0, 3.0, 4.0};
  assert(close_to(median(robust_values), 4.5));
  assert(close_to(r68(robust_values), 3.06));
  assert(close_to(r68_over_median(robust_values), 3.06 / 4.5));
  assert(rejects([] { median(std::vector<double>{}); }));
  assert(rejects([] {
    r68({0.0, std::numeric_limits<double>::infinity()});
  }));
  assert(rejects([] { r68_over_median({-1.0, 0.0, 1.0}); }));

  std::cout << "high-energy template-cluster unit tests passed\n";
  return 0;
}
