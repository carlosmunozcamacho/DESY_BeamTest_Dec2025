#include "shared_time_estimator.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using shared_time_estimator::ProfileModel;
using shared_time_estimator::SharedTimeFit;
using shared_time_estimator::ShiftProfileModels;
using shared_time_estimator::Vector;

bool close_to(const double lhs, const double rhs,
              const double tolerance = 1.0e-12) {
  return std::abs(lhs - rhs) <=
         tolerance * std::max({1.0, std::abs(lhs), std::abs(rhs)});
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

ProfileModel model(const Vector& weights, const double information = 1.0) {
  ProfileModel result;
  result.amplitude_weights = weights;
  result.amplitude_information = information;
  return result;
}

}  // namespace

int main() {
  {
    const Vector shifts{-1.0, 0.0, 1.0};
    const ShiftProfileModels models{
        {{model({1.0, 0.0, 0.0})}},
        {{model({0.0, 1.0, 0.0})}},
        {{model({0.0, 0.0, 1.0})}}};
    const SharedTimeFit fit = shared_time_estimator::fit_shared_time(
        shifts, models, {{2.0, 5.0, 1.0}});
    assert(fit.shift_index == 1U);
    assert(close_to(fit.shift, 0.0));
    assert(fit.amplitudes.size() == 1U);
    assert(close_to(fit.amplitudes[0], 5.0));
    assert(close_to(fit.channel_improvements[0], 25.0));
    assert(close_to(fit.joint_improvement, 25.0));
    assert(fit.leave_one_out_shift_indices[0] == 1U);
    assert(close_to(fit.leave_one_out_amplitudes[0], 5.0));
  }

  {
    // A very large target-channel fluctuation steers the inclusive choice,
    // but cannot steer the time used for its own leave-one-out amplitude.
    const Vector shifts{0.0, 1.0};
    const ShiftProfileModels models{
        {model({1.0, 0.0}), model({1.0, 0.0})},
        {model({0.0, 1.0}), model({0.0, 1.0})}};
    const SharedTimeFit fit = shared_time_estimator::fit_shared_time(
        shifts, models, {{1.0, 100.0}, {10.0, 1.0}});
    assert(fit.shift_index == 1U);
    assert(fit.leave_one_out_shift_indices.size() == 2U);
    assert(fit.leave_one_out_shift_indices[0] == 0U);
    assert(close_to(fit.leave_one_out_shifts[0], 0.0));
    assert(close_to(fit.leave_one_out_amplitudes[0], 1.0));
    assert(close_to(fit.leave_one_out_improvements[0], 100.0));
    assert(fit.leave_one_out_shift_indices[1] == 1U);
    assert(close_to(fit.leave_one_out_amplitudes[1], 1.0));
    assert(close_to(fit.leave_one_out_improvements[1], 10000.0));
  }

  {
    // Channel zero alone prefers shift zero; channel one makes the shared
    // likelihood prefer shift one.
    const Vector shifts{0.0, 1.0};
    const ShiftProfileModels models{
        {model({1.0, 0.0}), model({1.0, 0.0})},
        {model({0.0, 1.0}), model({0.0, 1.0})}};
    const SharedTimeFit fit = shared_time_estimator::fit_shared_time(
        shifts, models, {{4.0, 3.0}, {1.0, 5.0}});
    assert(fit.shift_index == 1U);
    assert(close_to(fit.amplitudes[0], 3.0));
    assert(close_to(fit.amplitudes[1], 5.0));
    assert(close_to(fit.joint_improvement, 34.0));

    // The information factors carry each channel's GLS noise weighting.
    ShiftProfileModels weighted_models = models;
    weighted_models[0][0].amplitude_information = 10.0;
    weighted_models[1][0].amplitude_information = 10.0;
    const SharedTimeFit weighted = shared_time_estimator::fit_shared_time(
        shifts, weighted_models, {{4.0, 3.0}, {1.0, 5.0}});
    assert(weighted.shift_index == 0U);
    assert(close_to(weighted.joint_improvement, 161.0));
  }

  {
    // Without the physical constraint, a large negative fit wins by squared
    // significance. With it, that channel contributes zero to the score. The
    // selected amplitude is nevertheless returned signed and unclipped.
    const Vector shifts{-1.0, 1.0};
    const ShiftProfileModels models{
        {{model({1.0, 0.0})}}, {{model({0.0, 1.0})}}};
    const std::vector<Vector> samples{{-5.0, 2.0}};
    const SharedTimeFit unconstrained =
        shared_time_estimator::fit_shared_time(shifts, models, samples);
    assert(unconstrained.shift_index == 0U);
    assert(close_to(unconstrained.amplitudes[0], -5.0));
    assert(close_to(unconstrained.joint_improvement, 25.0));

    const SharedTimeFit nonnegative = shared_time_estimator::fit_shared_time(
        shifts, models, samples, true);
    assert(nonnegative.shift_index == 1U);
    assert(close_to(nonnegative.amplitudes[0], 2.0));
    assert(close_to(nonnegative.joint_improvement, 4.0));
  }

  {
    // If all constrained score contributions are zero, prefer the shift
    // nearest zero and retain its raw negative amplitude.
    const Vector shifts{-1.0, 0.25, -0.1};
    const ShiftProfileModels models{
        {{model({1.0})}}, {{model({1.0})}}, {{model({1.0})}}};
    const SharedTimeFit tied = shared_time_estimator::fit_shared_time(
        shifts, models, {{-3.0}}, true);
    assert(tied.shift_index == 2U);
    assert(close_to(tied.shift, -0.1));
    assert(close_to(tied.amplitudes[0], -3.0));
    assert(close_to(tied.channel_improvements[0], 0.0));
    assert(close_to(tied.joint_improvement, 0.0));

    // Equal distances resolve toward the smaller shift.
    const SharedTimeFit symmetric_tie =
        shared_time_estimator::fit_shared_time(
            {-0.5, 0.5},
            {{{model({1.0})}}, {{model({1.0})}}}, {{0.0}});
    assert(symmetric_tie.shift_index == 0U);
    assert(close_to(symmetric_tie.shift, -0.5));
  }

  {
    const ShiftProfileModels valid{{model({1.0, 0.0})}};
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time({}, {}, {{1.0}});
    });
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time({0.0, 1.0}, valid,
                                                   {{1.0, 2.0}});
    });
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time({0.0}, {{}},
                                                   {{1.0, 2.0}});
    });
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time({0.0}, valid, {});
    });
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time({0.0}, valid, {{}});
    });
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time(
          {std::numeric_limits<double>::quiet_NaN()}, valid,
          {{1.0, 2.0}});
    });
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time(
          {0.0}, valid,
          {{1.0, std::numeric_limits<double>::infinity()}});
    });
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time(
          {0.0}, {{model({1.0})}}, {{1.0, 2.0}});
    });
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time(
          {0.0}, {{model({1.0, 0.0}, 0.0)}}, {{1.0, 2.0}});
    });
    assert_invalid_argument([&]() {
      (void)shared_time_estimator::fit_shared_time(
          {0.0},
          {{model({1.0, std::numeric_limits<double>::infinity()})}},
          {{1.0, 2.0}});
    });
  }

  std::cout << "shared-time estimator unit tests passed\n";
  return 0;
}
