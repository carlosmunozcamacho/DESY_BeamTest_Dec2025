#include "adc_linearity.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace {

bool close_to(const double first, const double second,
              const double tolerance = 1.0e-12) {
  return std::abs(first - second) <=
         tolerance * std::max(1.0, std::max(std::abs(first), std::abs(second)));
}

}  // namespace

int main() {
  using adc_linearity::adc_fraction;
  using adc_linearity::passes_adc_fraction;
  using adc_linearity::reconstructed_energy;
  using adc_linearity::weighted_line_fit;

  assert(close_to(adc_fraction(91U, 100U), 0.91));
  assert(passes_adc_fraction(91U, 100U, 0.90));
  assert(!passes_adc_fraction(90U, 100U, 0.90));
  assert(close_to(reconstructed_energy(1970.5, 1970.5), 1.0));

  const std::vector<double> x{1.0, 1.2, 1.4, 1.8};
  std::vector<double> y;
  for (const double value : x) {
    y.push_back(-0.03 + 1.02 * value);
  }
  const std::vector<double> error(x.size(), 0.01);
  const auto fit = weighted_line_fit(x, y, error);
  assert(fit.valid);
  assert(fit.points == x.size());
  assert(fit.ndf == 2);
  assert(close_to(fit.intercept, -0.03));
  assert(close_to(fit.slope, 1.02));
  assert(close_to(fit.chi2, 0.0, 1.0e-10));

  assert(!weighted_line_fit({1.0}, {1.0}, {0.1}).valid);
  assert(!weighted_line_fit({1.0, 2.0}, {1.0}, {0.1, 0.1}).valid);
  assert(!weighted_line_fit({1.0, 2.0}, {1.0, 2.0}, {0.1, 0.0}).valid);
  assert(!weighted_line_fit(
              {1.0, 2.0}, {1.0, std::numeric_limits<double>::quiet_NaN()},
              {0.1, 0.1})
              .valid);

  std::cout << "ADC-linearity unit tests passed\n";
  return 0;
}
