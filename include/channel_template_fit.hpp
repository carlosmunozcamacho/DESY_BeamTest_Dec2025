/**
 * @file channel_template_fit.hpp
 * @brief Amplitude-and-time fits of short waveforms to a fine phase template.
 *
 * Inputs are a pedestal-subtracted waveform, a fine template, a sample window,
 * a shift grid, and an optional noise scale.  Outputs are in-memory Fit records
 * containing amplitude, shift, chi-square, degrees of freedom, and boundary
 * status; this header writes no files.
 *
 * Build with `make build/evaluate_run411_short_window_templates` and
 * `make build/test_channel_template_fit`; run the comparison with
 * `./run_run411_all_s6_s9_template_study.sh`.  The fit is used in a supporting
 * short-window study, not the nominal reconstruction.
 */
#ifndef CHANNEL_TEMPLATE_FIT_HPP
#define CHANNEL_TEMPLATE_FIT_HPP

#include "phase_scan_template.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace channel_template_fit {

namespace pst = phase_scan_template;

struct Fit {
  bool valid = false;
  double shift = std::numeric_limits<double>::quiet_NaN();
  double amplitude = std::numeric_limits<double>::quiet_NaN();
  double chi2 = std::numeric_limits<double>::infinity();
  int sample_count = 0;
  int ndf = 0;
  bool shift_at_boundary = false;

  double reduced_chi2() const {
    return valid && ndf > 0
               ? chi2 / static_cast<double>(ndf)
               : std::numeric_limits<double>::quiet_NaN();
  }
};

// The waveform pedestal is determined before this fit.  For a fixed time
// shift, solve y[s] = amplitude * template(s-shift) analytically, then scan
// the fine time grid.  The final fit has two free parameters: amplitude and
// time.
inline Fit fit_at_shift(
    const pst::Waveform& waveform, const pst::FineTemplate& templ,
    const std::size_t first_sample, const std::size_t last_sample,
    const double shift, const double noise_sigma = 1.0,
    const bool require_positive_amplitude = true) {
  if (first_sample > last_sample || last_sample >= pst::kSampleCount ||
      last_sample - first_sample + 1U < 2U) {
    throw std::invalid_argument(
        "channel-template fit window must contain at least two samples");
  }
  if (!std::isfinite(shift) || !(noise_sigma > 0.0) ||
      !std::isfinite(noise_sigma)) {
    throw std::invalid_argument("invalid channel-template fit parameters");
  }

  double template_square = 0.0;
  double template_observed = 0.0;
  for (std::size_t sample = first_sample; sample <= last_sample; ++sample) {
    if (!std::isfinite(waveform[sample])) {
      throw std::invalid_argument("waveform samples must be finite");
    }
    double value = 0.0;
    try {
      value = pst::interpolate(
          templ, static_cast<double>(sample) - shift);
    } catch (const std::out_of_range&) {
      return Fit{};
    }
    template_square += value * value;
    template_observed += value * waveform[sample];
  }
  const double scale = std::max(1.0, template_square);
  const double tolerance =
      128.0 * std::numeric_limits<double>::epsilon() * scale;
  if (!(template_square > tolerance) || !std::isfinite(template_square)) {
    return Fit{};
  }

  Fit result;
  result.shift = shift;
  result.amplitude = template_observed / template_square;
  result.sample_count =
      static_cast<int>(last_sample - first_sample + 1U);
  result.ndf = result.sample_count - 1;
  if (!std::isfinite(result.amplitude) ||
      (require_positive_amplitude && !(result.amplitude > 0.0))) {
    return Fit{};
  }

  double residual_square = 0.0;
  for (std::size_t sample = first_sample; sample <= last_sample; ++sample) {
    const double prediction =
        result.amplitude *
        pst::interpolate(templ, static_cast<double>(sample) - shift);
    const double residual = waveform[sample] - prediction;
    residual_square += residual * residual;
  }
  result.chi2 =
      residual_square / (noise_sigma * noise_sigma);
  result.valid = std::isfinite(result.chi2);
  return result;
}

inline Fit scan_amplitude_time(
    const pst::Waveform& waveform, const pst::FineTemplate& templ,
    const std::size_t first_sample, const std::size_t last_sample,
    const std::vector<double>& shifts, const double noise_sigma = 1.0,
    const bool require_positive_amplitude = true) {
  if (shifts.empty()) {
    throw std::invalid_argument("channel-template shift grid is empty");
  }
  Fit best;
  std::size_t best_index = 0U;
  for (std::size_t index = 0U; index < shifts.size(); ++index) {
    const Fit candidate = fit_at_shift(
        waveform, templ, first_sample, last_sample, shifts[index],
        noise_sigma, require_positive_amplitude);
    if (!candidate.valid) {
      continue;
    }
    const bool prefer =
        !best.valid || candidate.chi2 < best.chi2 ||
        (candidate.chi2 == best.chi2 &&
         (std::abs(candidate.shift) < std::abs(best.shift) ||
          (std::abs(candidate.shift) == std::abs(best.shift) &&
           candidate.shift < best.shift)));
    if (prefer) {
      best = candidate;
      best_index = index;
    }
  }
  if (best.valid) {
    // One additional degree of freedom is consumed by selecting the time.
    best.ndf = best.sample_count - 2;
    best.shift_at_boundary =
        best_index == 0U || best_index + 1U == shifts.size();
  }
  return best;
}

}  // namespace channel_template_fit

#endif  // CHANNEL_TEMPLATE_FIT_HPP
