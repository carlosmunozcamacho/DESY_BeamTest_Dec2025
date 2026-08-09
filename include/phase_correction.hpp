/**
 * @file phase_correction.hpp
 * @brief Waveform phase-tagging and early/late scale helpers.
 *
 * Inputs are finite waveform sample sequences or fitted early and late response
 * means.  Outputs are the first peak sample, a phase category, and the
 * multiplicative phase scale; all results are returned in memory with no file
 * I/O.
 *
 * Build with `make build/evaluate_phase_corrected_cluster` and
 * `make build/test_phase_correction`; run the evaluation with
 * `./run_phase_corrected_cluster.sh [options]`.  These functions support a
 * candidate-correction study and are not the nominal reconstruction path.
 */
#ifndef EEE_MCAL_PHASE_CORRECTION_HPP
#define EEE_MCAL_PHASE_CORRECTION_HPP

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace phase_correction {

constexpr int kPeakSearchFirst = 3;
constexpr int kPeakSearchLast = 12;
constexpr int kEarlyPeakSample = 6;
constexpr int kLatePeakFirst = 7;

enum class PhaseTag { other, early, late };

template <typename Sample>
int first_argmax_sample(const Sample* samples, const std::size_t sample_count) {
  if (sample_count <= static_cast<std::size_t>(kPeakSearchLast)) {
    throw std::invalid_argument(
        "phase tagging requires waveform samples 3 through 12");
  }
  if (samples == nullptr) {
    throw std::invalid_argument("phase-tagging sample pointer must not be null");
  }

  int best_sample = kPeakSearchFirst;
  double best_value = static_cast<double>(
      samples[static_cast<std::size_t>(best_sample)]);
  if (!std::isfinite(best_value)) {
    throw std::invalid_argument("phase-tagging samples must be finite");
  }
  for (int sample = kPeakSearchFirst + 1; sample <= kPeakSearchLast;
       ++sample) {
    const double value =
        static_cast<double>(samples[static_cast<std::size_t>(sample)]);
    if (!std::isfinite(value)) {
      throw std::invalid_argument("phase-tagging samples must be finite");
    }
    // Strict comparison deliberately retains the first sample in a tie.
    if (value > best_value) {
      best_value = value;
      best_sample = sample;
    }
  }
  return best_sample;
}

template <typename Samples>
int first_argmax_sample(const Samples& samples) {
  return first_argmax_sample(samples.data(), samples.size());
}

inline PhaseTag phase_tag_from_peak_sample(const int peak_sample) {
  if (peak_sample < kPeakSearchFirst || peak_sample > kPeakSearchLast) {
    throw std::invalid_argument("peak sample is outside the phase-tag range");
  }
  if (peak_sample == kEarlyPeakSample) {
    return PhaseTag::early;
  }
  return peak_sample >= kLatePeakFirst ? PhaseTag::late : PhaseTag::other;
}

template <typename Samples>
PhaseTag phase_tag(const Samples& samples) {
  return phase_tag_from_peak_sample(first_argmax_sample(samples));
}

template <typename Sample>
PhaseTag phase_tag(const Sample* samples, const std::size_t sample_count) {
  return phase_tag_from_peak_sample(
      first_argmax_sample(samples, sample_count));
}

inline double phase_scale(const double early_mean, const double late_mean) {
  if (!(early_mean > 0.0) || !std::isfinite(early_mean) ||
      !(late_mean > 0.0) || !std::isfinite(late_mean)) {
    throw std::invalid_argument(
        "early and late fitted means must be finite and positive");
  }
  const double scale = early_mean / late_mean;
  if (!(scale > 0.0) || !std::isfinite(scale)) {
    throw std::invalid_argument("phase scale must be finite and positive");
  }
  return scale;
}

inline double apply(const double charge, const PhaseTag tag,
                    const double late_scale) {
  if (!std::isfinite(charge)) {
    throw std::invalid_argument("charge must be finite");
  }
  if (!(late_scale > 0.0) || !std::isfinite(late_scale)) {
    throw std::invalid_argument("late phase scale must be finite and positive");
  }

  double corrected = charge;
  switch (tag) {
    case PhaseTag::other:
    case PhaseTag::early:
      break;
    case PhaseTag::late:
      corrected *= late_scale;
      break;
    default:
      throw std::invalid_argument("unknown phase tag");
  }
  if (!std::isfinite(corrected)) {
    throw std::invalid_argument("phase-corrected charge must be finite");
  }
  return corrected;
}

inline double matched_coefficient(const double target,
                                  const double fitted_mean) {
  if (!(target > 0.0) || !std::isfinite(target) ||
      !(fitted_mean > 0.0) || !std::isfinite(fitted_mean)) {
    throw std::invalid_argument(
        "calibration target and fitted mean must be finite and positive");
  }
  const double coefficient = target / fitted_mean;
  if (!(coefficient > 0.0) || !std::isfinite(coefficient)) {
    throw std::invalid_argument(
        "matched calibration coefficient must be finite and positive");
  }
  return coefficient;
}

}  // namespace phase_correction

#endif
