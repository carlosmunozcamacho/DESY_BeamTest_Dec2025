#include "high_energy_tot.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

bool close(const double first, const double second,
           const double tolerance = 1.0e-10) {
  return std::abs(first - second) <= tolerance;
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
  using namespace high_energy_tot;

  std::array<unsigned int, kSamples> samples{};
  TotObservation observation = extract_tot(samples.data());
  assert(observation.multiplicity == 0);
  assert(!observation.present());

  samples[13] = 1232U;
  observation = extract_tot(samples.data());
  assert(observation.single());
  assert(observation.value == 1232U);
  assert(observation.sample == 13);
  assert(!observation.in_nominal_samples());
  assert(choose_hybrid_mode(observation, true) == HybridMode::kTot);

  samples[6] = 1488U;
  observation = extract_tot(samples.data());
  assert(observation.multiple());
  assert(choose_hybrid_mode(observation, false) ==
         HybridMode::kInvalidMultipleTot);

  samples.fill(0U);
  assert(choose_hybrid_mode(extract_tot(samples.data()), false) ==
         HybridMode::kAdc);
  assert(choose_hybrid_mode(extract_tot(samples.data()), true) ==
         HybridMode::kInvalidSaturatedAdc);
  samples[6] = kTotUpperCode;
  assert(extract_tot(samples.data()).capped());

  std::array<unsigned int, kSamples> adc{};
  adc[4] = 1022U;
  assert(!adc_saturated(adc.data()));
  adc[19] = 1023U;
  assert(adc_saturated(adc.data()));

  PiecewiseLinear linear({0.0, 1.0, 3.0}, {0.0, 2.0, 6.0});
  assert(close(linear.evaluate(-1.0), -2.0));
  assert(close(linear.evaluate(0.5), 1.0));
  assert(close(linear.evaluate(2.0), 4.0));
  assert(close(linear.evaluate(4.0), 8.0));

  MonotoneCubic cubic({0.0, 1.0, 2.0, 4.0},
                      {0.0, 1.0, 1.5, 3.0});
  assert(close(cubic.evaluate(0.0), 0.0));
  assert(close(cubic.evaluate(1.0), 1.0));
  assert(close(cubic.evaluate(2.0), 1.5));
  assert(close(cubic.evaluate(4.0), 3.0));
  double previous = cubic.evaluate(0.0);
  for (int step = 1; step <= 400; ++step) {
    const double x = 4.0 * static_cast<double>(step) / 400.0;
    const double current = cubic.evaluate(x);
    assert(current + 1.0e-12 >= previous);
    previous = current;
  }

  MonotoneCubic straight({1.0, 2.0, 4.0}, {3.0, 5.0, 9.0});
  assert(close(straight.evaluate(3.0), 7.0));
  assert(close(straight.evaluate(0.0), 1.0));
  assert(close(straight.evaluate(5.0), 11.0));

  assert(rejects([] { MonotoneCubic bad({0.0, 0.0}, {1.0, 2.0}); }));
  assert(rejects([] { MonotoneCubic bad({0.0, 1.0}, {2.0, 1.0}); }));
  assert(rejects([] { PiecewiseLinear bad({0.0}, {1.0}); }));
  assert(rejects([] { extract_tot<unsigned int>(nullptr); }));

  std::vector<double> values{4.0, 1.0, 3.0, 2.0};
  assert(close(quantile(values, 0.5), 2.5));

  std::cout << "high-energy ToT unit tests passed\n";
  return 0;
}
