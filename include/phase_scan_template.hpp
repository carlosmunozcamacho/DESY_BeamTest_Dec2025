/**
 * @file phase_scan_template.hpp
 * @brief Fine-lattice construction, smoothing, and interpolation utilities.
 *
 * Inputs are the sixteen phase-indexed, twenty-sample waveforms or a 320-bin
 * fine template plus smoothing and interpolation parameters.  Outputs are
 * ordered fine templates, robust smoothing weights/diagnostics, and interpolated
 * values in memory; this header performs no file I/O.
 *
 * Build with `make build/evaluate_phase_scan_templates` and
 * `make build/test_phase_scan_template`; run the full study with
 * `./run_phase_scan_template_study.sh [options]`.  This supports phase-template
 * training and validation rather than nominal reconstruction.
 */
#ifndef PHASE_SCAN_TEMPLATE_HPP
#define PHASE_SCAN_TEMPLATE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace phase_scan_template {

constexpr std::size_t kPhaseCount = 16U;
constexpr std::size_t kSampleCount = 20U;
constexpr std::size_t kFineSampleCount = kPhaseCount * kSampleCount;

using Waveform = std::array<double, kSampleCount>;
using PhaseWaveforms = std::array<Waveform, kPhaseCount>;
using FineTemplate = std::array<double, kFineSampleCount>;

struct RobustSmoothResult {
  FineTemplate values{};
  FineTemplate leave_one_out_prediction{};
  FineTemplate weights{};
  std::size_t rejected_count = 0U;
  double residual_center = std::numeric_limits<double>::quiet_NaN();
  double residual_scale = std::numeric_limits<double>::quiet_NaN();
  double rejection_cutoff = std::numeric_limits<double>::quiet_NaN();
};

namespace detail {

inline double median(std::vector<double> values) {
  if (values.empty()) {
    throw std::invalid_argument("cannot compute the median of an empty sample");
  }
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2U;
  if (values.size() % 2U != 0U) {
    return values[middle];
  }
  return 0.5 * (values[middle - 1U] + values[middle]);
}

inline bool solve_three_by_three(double matrix[3][4], double& intercept) {
  double scale = 0.0;
  for (std::size_t row = 0U; row < 3U; ++row) {
    for (std::size_t column = 0U; column < 3U; ++column) {
      scale = std::max(scale, std::abs(matrix[row][column]));
    }
  }
  const double tolerance =
      256.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, scale);
  for (std::size_t column = 0U; column < 3U; ++column) {
    std::size_t pivot = column;
    for (std::size_t row = column + 1U; row < 3U; ++row) {
      if (std::abs(matrix[row][column]) >
          std::abs(matrix[pivot][column])) {
        pivot = row;
      }
    }
    if (!(std::abs(matrix[pivot][column]) > tolerance)) {
      return false;
    }
    if (pivot != column) {
      std::swap(matrix[pivot], matrix[column]);
    }
    const double diagonal = matrix[column][column];
    for (std::size_t entry = column; entry < 4U; ++entry) {
      matrix[column][entry] /= diagonal;
    }
    for (std::size_t row = 0U; row < 3U; ++row) {
      if (row == column) {
        continue;
      }
      const double factor = matrix[row][column];
      for (std::size_t entry = column; entry < 4U; ++entry) {
        matrix[row][entry] -= factor * matrix[column][entry];
      }
    }
  }
  intercept = matrix[0][3];
  return std::isfinite(intercept);
}

inline double local_quadratic_value(
    const FineTemplate& input, const FineTemplate& reliability,
    const std::size_t target, const int radius, const double sigma_bins,
    const bool leave_target_out) {
  double moment[5]{};
  double response[3]{};
  const long long first = std::max(
      0LL, static_cast<long long>(target) - static_cast<long long>(radius));
  const long long last = std::min(
      static_cast<long long>(input.size()) - 1LL,
      static_cast<long long>(target) + static_cast<long long>(radius));
  for (long long source = first; source <= last; ++source) {
    const std::size_t index = static_cast<std::size_t>(source);
    if (leave_target_out && index == target) {
      continue;
    }
    const double external_weight = reliability[index];
    if (!(external_weight > 0.0) || !std::isfinite(external_weight)) {
      continue;
    }
    const double x = static_cast<double>(source -
                                         static_cast<long long>(target));
    const double scaled = x / sigma_bins;
    const double weight =
        external_weight * std::exp(-0.5 * scaled * scaled);
    if (!(weight > 0.0) || !std::isfinite(weight)) {
      continue;
    }
    double power = 1.0;
    for (std::size_t order = 0U; order < 5U; ++order) {
      moment[order] += weight * power;
      power *= x;
    }
    power = 1.0;
    for (std::size_t order = 0U; order < 3U; ++order) {
      response[order] += weight * input[index] * power;
      power *= x;
    }
  }

  double matrix[3][4]{{moment[0], moment[1], moment[2], response[0]},
                      {moment[1], moment[2], moment[3], response[1]},
                      {moment[2], moment[3], moment[4], response[2]}};
  double value = std::numeric_limits<double>::quiet_NaN();
  if (solve_three_by_three(matrix, value)) {
    return value;
  }

  const double determinant = moment[0] * moment[2] - moment[1] * moment[1];
  const double linear_scale =
      std::max(1.0, std::max(std::abs(moment[0] * moment[2]),
                             std::abs(moment[1] * moment[1])));
  const double tolerance =
      256.0 * std::numeric_limits<double>::epsilon() * linear_scale;
  if (std::abs(determinant) > tolerance) {
    value = (response[0] * moment[2] - response[1] * moment[1]) /
            determinant;
    if (std::isfinite(value)) {
      return value;
    }
  }
  if (moment[0] > tolerance) {
    value = response[0] / moment[0];
    if (std::isfinite(value)) {
      return value;
    }
  }
  return input[target];
}

}  // namespace detail

// Robustly smooth a fine-lattice template without allowing an isolated bad
// phase bin to contaminate its neighbours. The reliability iteration predicts
// every bin with a leave-one-out local quadratic, converts prediction residuals
// to Tukey bisquare weights using a MAD scale, and then performs the final
// weighted local-quadratic regression.
inline RobustSmoothResult robust_smooth_template(
    const FineTemplate& input, const double sigma_bins,
    const double minimum_cutoff_fraction = 0.02,
    const double tukey_cut_sigma = 6.0,
    const std::size_t robust_iterations = 3U) {
  if (!(sigma_bins > 0.0) || !std::isfinite(sigma_bins)) {
    throw std::invalid_argument("smoothing sigma must be finite and positive");
  }
  if (!(minimum_cutoff_fraction >= 0.0) ||
      !std::isfinite(minimum_cutoff_fraction)) {
    throw std::invalid_argument(
        "minimum cutoff fraction must be finite and non-negative");
  }
  if (!(tukey_cut_sigma > 0.0) || !std::isfinite(tukey_cut_sigma)) {
    throw std::invalid_argument(
        "Tukey cutoff scale must be finite and positive");
  }
  if (robust_iterations == 0U) {
    throw std::invalid_argument("at least one robust iteration is required");
  }
  for (const double value : input) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("template values must be finite");
    }
  }

  const auto limits = std::minmax_element(input.begin(), input.end());
  const double dynamic_range = *limits.second - *limits.first;
  const double magnitude =
      std::max(1.0, std::max(std::abs(*limits.first),
                             std::abs(*limits.second)));
  const double numerical_floor =
      256.0 * std::numeric_limits<double>::epsilon() * magnitude;
  const double requested_radius = std::ceil(4.0 * sigma_bins);
  const int radius = static_cast<int>(std::min(
      static_cast<double>(input.size() - 1U),
      std::max(3.0, requested_radius)));

  RobustSmoothResult result;
  result.weights.fill(1.0);
  for (std::size_t iteration = 0U; iteration < robust_iterations; ++iteration) {
    std::vector<double> residuals;
    residuals.reserve(input.size());
    for (std::size_t index = 0U; index < input.size(); ++index) {
      result.leave_one_out_prediction[index] = detail::local_quadratic_value(
          input, result.weights, index, radius, sigma_bins, true);
      residuals.push_back(input[index] -
                          result.leave_one_out_prediction[index]);
    }
    result.residual_center = detail::median(residuals);
    std::vector<double> absolute_deviations;
    absolute_deviations.reserve(residuals.size());
    for (const double residual : residuals) {
      absolute_deviations.push_back(
          std::abs(residual - result.residual_center));
    }
    result.residual_scale =
        1.4826 * detail::median(std::move(absolute_deviations));
    result.rejection_cutoff =
        std::max(numerical_floor,
                 std::max(tukey_cut_sigma * result.residual_scale,
                          minimum_cutoff_fraction * dynamic_range));
    if (!std::isfinite(result.rejection_cutoff)) {
      throw std::invalid_argument("robust smoothing cutoff is not finite");
    }

    for (std::size_t index = 0U; index < input.size(); ++index) {
      const double centered_residual =
          input[index] - result.leave_one_out_prediction[index] -
          result.residual_center;
      const double scaled = centered_residual / result.rejection_cutoff;
      if (std::abs(scaled) >= 1.0) {
        result.weights[index] = 0.0;
      } else {
        const double complement = 1.0 - scaled * scaled;
        result.weights[index] = complement * complement;
      }
    }
  }

  result.rejected_count = 0U;
  for (std::size_t index = 0U; index < input.size(); ++index) {
    result.rejected_count += result.weights[index] == 0.0;
    result.values[index] = detail::local_quadratic_value(
        input, result.weights, index, radius, sigma_bins, false);
  }
  return result;
}

enum class PhaseOrdering { forward, reverse };

inline std::size_t ordered_phase(const std::size_t phase,
                                 const PhaseOrdering ordering,
                                 const std::size_t rotation = 0U) {
  if (phase >= kPhaseCount) {
    throw std::out_of_range("phase index must be in [0,15]");
  }
  if (rotation >= kPhaseCount) {
    throw std::out_of_range("phase rotation must be in [0,15]");
  }
  const std::size_t base = ordering == PhaseOrdering::forward
                               ? phase
                               : kPhaseCount - 1U - phase;
  return (base + rotation) % kPhaseCount;
}

inline std::size_t fine_index(const std::size_t sample,
                              const std::size_t phase,
                              const PhaseOrdering ordering,
                              const std::size_t rotation = 0U) {
  if (sample >= kSampleCount) {
    throw std::out_of_range("sample index must be in [0,19]");
  }
  return sample * kPhaseCount + ordered_phase(phase, ordering, rotation);
}

inline double fine_coordinate(const std::size_t index) {
  if (index >= kFineSampleCount) {
    throw std::out_of_range("fine-template index is out of range");
  }
  return static_cast<double>(index) / static_cast<double>(kPhaseCount);
}

// Interleave phase p at sample s onto the fine lattice s + p/16 in forward
// ordering. Reverse ordering maps phase p to s + (15-p)/16. A constant time
// offset between these two conventions is intentionally left for the fitted
// shift to absorb.
inline FineTemplate interleave(const PhaseWaveforms& waveforms,
                               const PhaseOrdering ordering,
                               const std::size_t rotation = 0U) {
  FineTemplate result{};
  for (std::size_t phase = 0U; phase < kPhaseCount; ++phase) {
    for (std::size_t sample = 0U; sample < kSampleCount; ++sample) {
      const double value = waveforms[phase][sample];
      if (!std::isfinite(value)) {
        throw std::invalid_argument(
            "phase waveforms must contain only finite values");
      }
      result[fine_index(sample, phase, ordering, rotation)] = value;
    }
  }
  return result;
}

inline double interpolate(const FineTemplate& templ,
                          const double sample_coordinate) {
  if (!std::isfinite(sample_coordinate)) {
    throw std::invalid_argument("template coordinate must be finite");
  }
  const double fine_position =
      sample_coordinate * static_cast<double>(kPhaseCount);
  const double maximum = static_cast<double>(kFineSampleCount - 1U);
  const double tolerance =
      32.0 * std::numeric_limits<double>::epsilon() * maximum;
  if (fine_position < -tolerance || fine_position > maximum + tolerance) {
    throw std::out_of_range("template coordinate is outside its support");
  }
  const double bounded = std::max(0.0, std::min(maximum, fine_position));
  const std::size_t lower = static_cast<std::size_t>(std::floor(bounded));
  const std::size_t upper = std::min(lower + 1U, kFineSampleCount - 1U);
  const double lower_value = templ[lower];
  const double upper_value = templ[upper];
  if (!std::isfinite(lower_value) || !std::isfinite(upper_value)) {
    throw std::invalid_argument(
        "fine template must contain only finite interpolation values");
  }
  const double fraction = bounded - static_cast<double>(lower);
  return lower_value + fraction * (upper_value - lower_value);
}

enum class FitStatus {
  valid,
  out_of_support,
  degenerate_template,
  no_valid_shift
};

struct ProfileFit {
  FitStatus status = FitStatus::no_valid_shift;
  double shift = std::numeric_limits<double>::quiet_NaN();
  double amplitude = std::numeric_limits<double>::quiet_NaN();
  double baseline = std::numeric_limits<double>::quiet_NaN();
  double chi2 = std::numeric_limits<double>::infinity();
  int sample_count = 0;
  int ndf = 0;

  bool valid() const { return status == FitStatus::valid; }

  double reduced_chi2() const {
    return valid() && ndf > 0
               ? chi2 / static_cast<double>(ndf)
               : std::numeric_limits<double>::quiet_NaN();
  }
};

inline void validate_fit_inputs(const Waveform& samples,
                                const FineTemplate& templ,
                                const std::size_t first_sample,
                                const std::size_t last_sample,
                                const double shift,
                                const double white_noise_sigma) {
  if (first_sample > last_sample || last_sample >= kSampleCount ||
      last_sample - first_sample + 1U < 3U) {
    throw std::invalid_argument(
        "fit window must contain at least three samples in [0,19]");
  }
  if (!std::isfinite(shift)) {
    throw std::invalid_argument("template shift must be finite");
  }
  if (!(white_noise_sigma > 0.0) ||
      !std::isfinite(white_noise_sigma)) {
    throw std::invalid_argument(
        "white-noise sigma must be finite and positive");
  }
  for (std::size_t sample = first_sample; sample <= last_sample; ++sample) {
    if (!std::isfinite(samples[sample])) {
      throw std::invalid_argument("fit samples must be finite");
    }
  }
  for (const double value : templ) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("fine template must be finite");
    }
  }
}

// Profile y(s) = baseline + amplitude * template(s - shift). For a positive
// shift, the observed pulse is delayed relative to the template. Amplitude and
// constant baseline are solved analytically for uniform, independent noise.
inline ProfileFit profile_amplitude_baseline(
    const Waveform& samples, const FineTemplate& templ,
    const std::size_t first_sample, const std::size_t last_sample,
    const double shift, const double white_noise_sigma = 1.0) {
  validate_fit_inputs(samples, templ, first_sample, last_sample, shift,
                      white_noise_sigma);

  ProfileFit result;
  result.shift = shift;
  result.sample_count = static_cast<int>(last_sample - first_sample + 1U);
  result.ndf = result.sample_count - 2;

  double sum_template = 0.0;
  double sum_observed = 0.0;
  double sum_template_squared = 0.0;
  double sum_template_observed = 0.0;
  std::array<double, kSampleCount> evaluated{};
  for (std::size_t sample = first_sample; sample <= last_sample; ++sample) {
    const double coordinate = static_cast<double>(sample) - shift;
    try {
      evaluated[sample] = interpolate(templ, coordinate);
    } catch (const std::out_of_range&) {
      result.status = FitStatus::out_of_support;
      return result;
    }
    const double value = evaluated[sample];
    const double observed = samples[sample];
    sum_template += value;
    sum_observed += observed;
    sum_template_squared += value * value;
    sum_template_observed += value * observed;
  }

  const double count = static_cast<double>(result.sample_count);
  const double denominator =
      count * sum_template_squared - sum_template * sum_template;
  const double scale = std::max(
      1.0, std::max(count * sum_template_squared,
                    sum_template * sum_template));
  const double tolerance =
      128.0 * std::numeric_limits<double>::epsilon() * scale;
  if (!(denominator > tolerance) || !std::isfinite(denominator)) {
    result.status = FitStatus::degenerate_template;
    return result;
  }

  result.amplitude =
      (count * sum_template_observed - sum_template * sum_observed) /
      denominator;
  result.baseline =
      (sum_observed - result.amplitude * sum_template) / count;
  if (!std::isfinite(result.amplitude) || !std::isfinite(result.baseline)) {
    result.status = FitStatus::degenerate_template;
    return result;
  }

  double residual_sum_squared = 0.0;
  for (std::size_t sample = first_sample; sample <= last_sample; ++sample) {
    const double prediction =
        result.baseline + result.amplitude * evaluated[sample];
    const double residual = samples[sample] - prediction;
    residual_sum_squared += residual * residual;
  }
  result.chi2 = residual_sum_squared /
                (white_noise_sigma * white_noise_sigma);
  if (!std::isfinite(result.chi2)) {
    result.status = FitStatus::degenerate_template;
    return result;
  }
  result.status = FitStatus::valid;
  return result;
}

inline std::vector<double> make_shift_grid(const double minimum,
                                           const double maximum,
                                           const double step) {
  if (!std::isfinite(minimum) || !std::isfinite(maximum) ||
      !std::isfinite(step) || !(step > 0.0) || minimum > maximum) {
    throw std::invalid_argument(
        "shift-grid bounds must be finite, ordered, and have positive step");
  }
  const double approximate_steps = (maximum - minimum) / step;
  if (!std::isfinite(approximate_steps) || approximate_steps > 1000000.0) {
    throw std::invalid_argument("shift grid is unreasonably large");
  }
  const std::size_t steps =
      static_cast<std::size_t>(std::floor(approximate_steps + 1.0e-12));
  std::vector<double> result;
  result.reserve(steps + 2U);
  for (std::size_t index = 0U; index <= steps; ++index) {
    result.push_back(minimum + static_cast<double>(index) * step);
  }
  const double tolerance =
      32.0 * std::numeric_limits<double>::epsilon() *
      std::max(1.0, std::max(std::abs(minimum), std::abs(maximum)));
  if (result.back() < maximum - tolerance) {
    result.push_back(maximum);
  } else if (std::abs(result.back() - maximum) <= tolerance) {
    result.back() = maximum;
  }
  return result;
}

inline bool prefer_fit(const ProfileFit& candidate,
                       const ProfileFit& current) {
  if (!candidate.valid()) {
    return false;
  }
  if (!current.valid() || candidate.chi2 < current.chi2) {
    return true;
  }
  if (candidate.chi2 > current.chi2) {
    return false;
  }
  const double candidate_distance = std::abs(candidate.shift);
  const double current_distance = std::abs(current.shift);
  return candidate_distance < current_distance ||
         (candidate_distance == current_distance &&
          candidate.shift < current.shift);
}

inline ProfileFit scan_profiled_fit(
    const Waveform& samples, const FineTemplate& templ,
    const std::size_t first_sample, const std::size_t last_sample,
    const std::vector<double>& shifts,
    const double white_noise_sigma = 1.0) {
  if (shifts.empty()) {
    throw std::invalid_argument("shift grid must not be empty");
  }
  ProfileFit best;
  for (const double shift : shifts) {
    if (!std::isfinite(shift)) {
      throw std::invalid_argument("shift grid must contain finite values");
    }
    const ProfileFit candidate = profile_amplitude_baseline(
        samples, templ, first_sample, last_sample, shift, white_noise_sigma);
    if (prefer_fit(candidate, best)) {
      best = candidate;
    }
  }
  return best;
}

inline ProfileFit scan_profiled_fit(
    const Waveform& samples, const FineTemplate& templ,
    const std::size_t first_sample, const std::size_t last_sample,
    const double minimum_shift, const double maximum_shift,
    const double shift_step, const double white_noise_sigma = 1.0) {
  return scan_profiled_fit(
      samples, templ, first_sample, last_sample,
      make_shift_grid(minimum_shift, maximum_shift, shift_step),
      white_noise_sigma);
}

struct DensityAmplitudeScales {
  double event = 1.0;
  double templ = 1.0;
};

inline DensityAmplitudeScales density_amplitude_scales(
    const double run_equalization, const double channel_normalization,
    const bool normalized) {
  const double safe_run_equalization =
      std::isfinite(run_equalization) ? run_equalization : 1.0;
  const double safe_normalization =
      channel_normalization > 0.0 && std::isfinite(channel_normalization)
          ? channel_normalization
          : 1.0;
  return normalized
             ? DensityAmplitudeScales{safe_run_equalization /
                                          safe_normalization,
                                      1.0}
             : DensityAmplitudeScales{safe_run_equalization,
                                      safe_normalization};
}

}  // namespace phase_scan_template

#endif  // PHASE_SCAN_TEMPLATE_HPP
