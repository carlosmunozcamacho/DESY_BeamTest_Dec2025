/**
 * @file shared_time_estimator.hpp
 * @brief Profile-likelihood selection of one waveform shift across channels.
 *
 * Inputs are candidate shifts, per-shift/per-channel profile models, and finite
 * waveform sample vectors.  The output is an in-memory SharedTimeFit containing
 * the selected shift, amplitudes, improvements, and leave-one-out diagnostics;
 * this header performs no file I/O.
 *
 * Build with `make build/optimize_shared_time_estimator` and
 * `make build/test_shared_time_estimator`; run the study with
 * `./run_shared_time_estimator_optimization.sh [options]`.  This is an
 * estimator-optimization API, not the nominal timing reconstruction.
 */
#ifndef EEE_MCAL_SHARED_TIME_ESTIMATOR_HPP
#define EEE_MCAL_SHARED_TIME_ESTIMATOR_HPP

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace shared_time_estimator {

using Vector = std::vector<double>;

// Precomputed profile fit for one channel at one candidate time shift.
// amplitude_information is the profiled Schur-complement information
// (1 / Var(amplitude)) after fitting any baseline or other nuisance terms.
struct ProfileModel {
  Vector amplitude_weights;
  double amplitude_information = 0.0;
};

// models_by_shift[shift_index][channel_index]
using ShiftProfileModels = std::vector<std::vector<ProfileModel>>;

struct SharedTimeFit {
  std::size_t shift_index = 0U;
  double shift = 0.0;
  // Raw signed GLS amplitudes at the selected shift. They are not clipped
  // when nonnegative_amplitudes is enabled.
  Vector amplitudes;
  Vector channel_improvements;
  double joint_improvement = 0.0;
  // For channel c, these describe the shift selected from every channel
  // except c and the raw signed amplitude of c evaluated at that shift.
  std::vector<std::size_t> leave_one_out_shift_indices;
  Vector leave_one_out_shifts;
  Vector leave_one_out_amplitudes;
  Vector leave_one_out_improvements;
};

namespace detail {

inline void validate_inputs(const Vector& shifts,
                            const ShiftProfileModels& models_by_shift,
                            const std::vector<Vector>& samples_by_channel) {
  if (shifts.empty()) {
    throw std::invalid_argument(
        "shared-time fit requires at least one candidate shift");
  }
  if (models_by_shift.size() != shifts.size()) {
    throw std::invalid_argument(
        "shared-time shift and model counts do not match");
  }
  if (samples_by_channel.empty()) {
    throw std::invalid_argument(
        "shared-time fit requires at least one channel");
  }

  for (const double shift : shifts) {
    if (!std::isfinite(shift)) {
      throw std::invalid_argument("shared-time shifts must be finite");
    }
  }

  for (const Vector& samples : samples_by_channel) {
    if (samples.empty()) {
      throw std::invalid_argument(
          "shared-time channel sample vectors cannot be empty");
    }
    for (const double sample : samples) {
      if (!std::isfinite(sample)) {
        throw std::invalid_argument(
            "shared-time waveform samples must be finite");
      }
    }
  }

  const std::size_t channel_count = samples_by_channel.size();
  for (const std::vector<ProfileModel>& shift_models : models_by_shift) {
    if (shift_models.size() != channel_count) {
      throw std::invalid_argument(
          "each shared-time shift must contain one model per channel");
    }
    for (std::size_t channel = 0U; channel < channel_count; ++channel) {
      const ProfileModel& model = shift_models[channel];
      if (model.amplitude_weights.size() !=
          samples_by_channel[channel].size()) {
        throw std::invalid_argument(
            "shared-time model and waveform sample counts do not match");
      }
      if (!(model.amplitude_information > 0.0) ||
          !std::isfinite(model.amplitude_information)) {
        throw std::invalid_argument(
            "shared-time amplitude information must be finite and positive");
      }
      for (const double weight : model.amplitude_weights) {
        if (!std::isfinite(weight)) {
          throw std::invalid_argument(
              "shared-time amplitude weights must be finite");
        }
      }
    }
  }
}

inline double estimate_amplitude(const ProfileModel& model,
                                 const Vector& samples) {
  double amplitude = 0.0;
  for (std::size_t sample = 0U; sample < samples.size(); ++sample) {
    amplitude += model.amplitude_weights[sample] * samples[sample];
  }
  if (!std::isfinite(amplitude)) {
    throw std::overflow_error(
        "shared-time amplitude calculation produced a non-finite value");
  }
  return amplitude;
}

inline bool prefer_tie_shift(const double candidate, const double current) {
  const double candidate_distance = std::abs(candidate);
  const double current_distance = std::abs(current);
  return candidate_distance < current_distance ||
         (candidate_distance == current_distance && candidate < current);
}

}  // namespace detail

// Selects the one time shift that maximizes the summed profiled fit
// improvement across channels. For a fitted amplitude A and profiled
// information I, a channel contributes A^2 I. With nonnegative_amplitudes,
// negative A contributes zero to shift selection but the returned amplitude
// remains the raw signed estimate. Exact score ties prefer the shift closest
// to zero, then the smaller shift.
inline SharedTimeFit fit_shared_time(
    const Vector& shifts, const ShiftProfileModels& models_by_shift,
    const std::vector<Vector>& samples_by_channel,
    const bool nonnegative_amplitudes = false) {
  detail::validate_inputs(shifts, models_by_shift, samples_by_channel);

  const std::size_t channel_count = samples_by_channel.size();
  std::size_t best_shift = 0U;
  double best_score = -std::numeric_limits<double>::infinity();
  // Flat storage avoids two heap allocations per shift for every event.
  Vector amplitudes_by_shift(shifts.size() * channel_count, 0.0);
  Vector improvements_by_shift(shifts.size() * channel_count, 0.0);

  for (std::size_t shift = 0U; shift < shifts.size(); ++shift) {
    double joint_improvement = 0.0;
    for (std::size_t channel = 0U; channel < channel_count; ++channel) {
      const ProfileModel& model = models_by_shift[shift][channel];
      const double amplitude =
          detail::estimate_amplitude(model, samples_by_channel[channel]);
      const std::size_t offset = shift * channel_count + channel;
      amplitudes_by_shift[offset] = amplitude;
      if (!nonnegative_amplitudes || amplitude >= 0.0) {
        improvements_by_shift[offset] =
            amplitude * amplitude * model.amplitude_information;
        if (!std::isfinite(improvements_by_shift[offset])) {
          throw std::overflow_error(
              "shared-time profile improvement produced a non-finite value");
        }
        joint_improvement += improvements_by_shift[offset];
        if (!std::isfinite(joint_improvement)) {
          throw std::overflow_error(
              "shared-time joint improvement produced a non-finite value");
        }
      }
    }
    if (joint_improvement > best_score ||
        (joint_improvement == best_score &&
         detail::prefer_tie_shift(shifts[shift], shifts[best_shift]))) {
      best_shift = shift;
      best_score = joint_improvement;
    }
  }

  SharedTimeFit result;
  result.shift_index = best_shift;
  result.shift = shifts[best_shift];
  result.amplitudes.assign(channel_count, 0.0);
  result.channel_improvements.assign(channel_count, 0.0);
  for (std::size_t channel = 0U; channel < channel_count; ++channel) {
    const std::size_t offset = best_shift * channel_count + channel;
    result.amplitudes[channel] = amplitudes_by_shift[offset];
    result.channel_improvements[channel] = improvements_by_shift[offset];
  }
  result.joint_improvement = best_score;
  result.leave_one_out_shift_indices.assign(channel_count, 0U);
  result.leave_one_out_shifts.assign(channel_count, 0.0);
  result.leave_one_out_amplitudes.assign(channel_count, 0.0);
  result.leave_one_out_improvements.assign(channel_count, 0.0);
  for (std::size_t excluded = 0U; excluded < channel_count; ++excluded) {
    std::size_t leave_one_out_shift = 0U;
    double leave_one_out_score =
        -std::numeric_limits<double>::infinity();
    for (std::size_t shift = 0U; shift < shifts.size(); ++shift) {
      // Summing the retained terms directly avoids cancellation when one
      // channel dominates the inclusive likelihood.
      double score = 0.0;
      for (std::size_t channel = 0U; channel < channel_count; ++channel) {
        if (channel != excluded) {
          score += improvements_by_shift[shift * channel_count + channel];
        }
      }
      if (score > leave_one_out_score ||
          (score == leave_one_out_score &&
           detail::prefer_tie_shift(shifts[shift],
                                    shifts[leave_one_out_shift]))) {
        leave_one_out_shift = shift;
        leave_one_out_score = score;
      }
    }
    result.leave_one_out_shift_indices[excluded] = leave_one_out_shift;
    result.leave_one_out_shifts[excluded] = shifts[leave_one_out_shift];
    result.leave_one_out_amplitudes[excluded] =
        amplitudes_by_shift[leave_one_out_shift * channel_count + excluded];
    result.leave_one_out_improvements[excluded] = leave_one_out_score;
  }
  return result;
}

}  // namespace shared_time_estimator

#endif
