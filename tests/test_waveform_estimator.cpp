#include "waveform_estimator.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using waveform_estimator::GlsEstimator;
using waveform_estimator::Matrix;
using waveform_estimator::Vector;

bool close_to(const double lhs, const double rhs,
              const double tolerance = 1.0e-11) {
  return std::abs(lhs - rhs) <=
         tolerance * std::max({1.0, std::abs(lhs), std::abs(rhs)});
}

Matrix identity(const std::size_t size) {
  Matrix result(size, Vector(size, 0.0));
  for (std::size_t index = 0; index < size; ++index) {
    result[index][index] = 1.0;
  }
  return result;
}

Vector synthesize(const Matrix& columns, const Vector& parameters) {
  assert(!columns.empty());
  assert(columns.size() == parameters.size());
  Vector samples(columns.front().size(), 0.0);
  for (std::size_t parameter = 0; parameter < parameters.size(); ++parameter) {
    for (std::size_t sample = 0; sample < samples.size(); ++sample) {
      samples[sample] += parameters[parameter] * columns[parameter][sample];
    }
  }
  return samples;
}

void assert_recovers_design(const Matrix& columns,
                            const GlsEstimator& estimator) {
  assert(estimator.parameter_weights.size() == columns.size());
  for (std::size_t parameter = 0; parameter < columns.size(); ++parameter) {
    for (std::size_t component = 0; component < columns.size(); ++component) {
      double response = 0.0;
      for (std::size_t sample = 0; sample < columns.front().size(); ++sample) {
        response += estimator.parameter_weights[parameter][sample] *
                    columns[component][sample];
      }
      assert(close_to(response, parameter == component ? 1.0 : 0.0));
    }
  }
}

template <typename Callable>
void assert_invalid_argument(Callable callable) {
  bool rejected = false;
  try {
    callable();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}

}  // namespace

int main() {
  {
    const Matrix columns{{1.0, 2.0}};
    const GlsEstimator estimator =
        waveform_estimator::make_gls_estimator(columns, identity(2));
    assert(estimator.parameter_weights.size() == 1U);
    assert(close_to(estimator.parameter_weights[0][0], 0.2));
    assert(close_to(estimator.parameter_weights[0][1], 0.4));
    const Vector parameters = estimator.estimate({3.0, 6.0});
    assert(parameters.size() == 1U);
    assert(close_to(parameters[0], 3.0));
  }

  {
    const Matrix columns{{0.0, 1.0, 2.0}, {1.0, 1.0, 1.0}};
    const GlsEstimator estimator =
        waveform_estimator::make_gls_estimator(columns, identity(3));
    assert_recovers_design(columns, estimator);
    const Vector expected{4.25, 17.0};
    const Vector fitted = estimator.estimate(synthesize(columns, expected));
    assert(close_to(fitted[0], expected[0]));
    assert(close_to(fitted[1], expected[1]));
  }

  {
    const Matrix columns{{0.0, 1.0, 3.0, 1.0, 0.0},
                         {-1.0, -1.0, 0.0, 1.0, 1.0},
                         {1.0, 1.0, 1.0, 1.0, 1.0}};
    const GlsEstimator estimator =
        waveform_estimator::make_gls_estimator(columns, identity(5));
    assert_recovers_design(columns, estimator);
    const Vector expected{2.5, -0.75, 103.0};
    const Vector fitted = estimator.estimate(synthesize(columns, expected));
    for (std::size_t parameter = 0; parameter < expected.size(); ++parameter) {
      assert(close_to(fitted[parameter], expected[parameter]));
    }
  }

  {
    const Matrix columns{{1.0, 2.0}};
    const Matrix correlated_precision{{2.0, -1.0}, {-1.0, 2.0}};
    const GlsEstimator estimator = waveform_estimator::make_gls_estimator(
        columns, correlated_precision);
    assert(close_to(estimator.parameter_weights[0][0], 0.0));
    assert(close_to(estimator.parameter_weights[0][1], 0.5));
    assert(close_to(estimator.estimate({8.0, 6.0})[0], 3.0));
  }

  {
    const Matrix duplicate_columns{{1.0, 1.0, 1.0},
                                   {1.0, 1.0, 1.0}};
    assert_invalid_argument([&]() {
      (void)waveform_estimator::make_gls_estimator(duplicate_columns,
                                                   identity(3));
    });
    const Matrix singular_precision{{1.0, 1.0}, {1.0, 1.0}};
    assert_invalid_argument([&]() {
      (void)waveform_estimator::make_gls_estimator({{1.0, 2.0}},
                                                   singular_precision);
    });
  }

  {
    assert_invalid_argument([]() {
      (void)waveform_estimator::make_gls_estimator({}, {});
    });
    assert_invalid_argument([]() {
      (void)waveform_estimator::make_gls_estimator(
          {{1.0, 2.0}, {1.0}}, identity(2));
    });
    assert_invalid_argument([]() {
      (void)waveform_estimator::make_gls_estimator({{1.0, 2.0}}, {{1.0}});
    });
    assert_invalid_argument([]() {
      (void)waveform_estimator::make_gls_estimator(
          {{1.0, 2.0}}, {{1.0, 0.1}, {0.2, 1.0}});
    });
    const GlsEstimator estimator =
        waveform_estimator::make_gls_estimator({{1.0, 2.0}}, identity(2));
    assert_invalid_argument([&]() { (void)estimator.estimate({1.0}); });
    assert_invalid_argument([&]() {
      (void)estimator.estimate(
          {1.0, std::numeric_limits<double>::quiet_NaN()});
    });
  }

  std::cout << "waveform GLS estimator unit tests passed\n";
  return 0;
}
