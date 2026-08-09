/**
 * @file toa_energy_correction.hpp
 * @brief ToA extraction and periodic energy-correlation fit helpers.
 *
 * Inputs are channel ToA/ToT sample arrays and energy-versus-ToA observations.
 * Outputs are validated timing observations, Fourier-model coefficients,
 * predictions, and fit diagnostics in memory; this header writes no files.
 *
 * Build with
 * `make build/analyze_toa_energy_correlation build/test_toa_energy_correction`
 * and run `./run_toa_energy_correlation_study.sh [options]`.  The routines are
 * used to evaluate a candidate timing correction, not by nominal
 * reconstruction.
 */
#ifndef EEE_MCAL_TOA_ENERGY_CORRECTION_HPP
#define EEE_MCAL_TOA_ENERGY_CORRECTION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace toa_energy_correction {

constexpr int kSampleCount = 20;
constexpr int kAdcToaFirstSample = 5;
constexpr int kAdcToaLastSample = 9;
constexpr unsigned int kMinimumToaCode = 1U;
constexpr unsigned int kMaximumToaCode = 1023U;
constexpr unsigned int kToaPeriod = 1024U;
constexpr int kMaximumFourierOrder = 3;
constexpr std::size_t kMaximumCoefficientCount =
    1U + 2U * static_cast<std::size_t>(kMaximumFourierOrder);

inline bool valid_toa_code(const unsigned int code) {
  return code >= kMinimumToaCode && code <= kMaximumToaCode;
}

struct AdcToaObservation {
  unsigned int code = 0U;
  int sample = -1;
  int total_count = 0;
  int signal_window_count = 0;
  int invalid_count = 0;
  int first_signal_sample = kAdcToaFirstSample;
  int last_signal_sample = kAdcToaLastSample;

  bool absent() const { return total_count == 0; }
  bool multiple() const { return total_count > 1; }
  bool usable() const {
    return total_count == 1 && signal_window_count == 1 &&
           invalid_count == 0 && sample >= first_signal_sample &&
           sample <= last_signal_sample && valid_toa_code(code);
  }
};

// ADC timing is accepted only when exactly one non-zero ToA word exists in the
// complete waveform and that word is in the expected signal window.
template <typename Sample>
inline AdcToaObservation extract_adc_toa(
    const Sample* toa, const int sample_count = kSampleCount,
    const int first_signal_sample = kAdcToaFirstSample,
    const int last_signal_sample = kAdcToaLastSample) {
  if (toa == nullptr || sample_count <= 0 || sample_count > kSampleCount ||
      first_signal_sample < 0 || last_signal_sample < first_signal_sample ||
      last_signal_sample >= sample_count) {
    throw std::invalid_argument("invalid ADC ToA sample array or window");
  }

  AdcToaObservation result;
  result.first_signal_sample = first_signal_sample;
  result.last_signal_sample = last_signal_sample;
  for (int sample = 0; sample < sample_count; ++sample) {
    const unsigned int code = static_cast<unsigned int>(toa[sample]);
    if (code == 0U) {
      continue;
    }
    ++result.total_count;
    const bool in_window = sample >= first_signal_sample &&
                           sample <= last_signal_sample;
    result.signal_window_count += in_window;
    result.invalid_count += !valid_toa_code(code);
    if (in_window && result.sample < 0 && valid_toa_code(code)) {
      result.code = code;
      result.sample = sample;
    }
  }
  return result;
}

struct TotMatchedToaObservation {
  unsigned int code = 0U;
  int sample = -1;
  int tot_count = 0;
  int total_toa_count = 0;
  int extra_toa_count = 0;
  int invalid_toa_count = 0;
  bool toa_present_at_tot = false;

  bool single_tot() const { return tot_count == 1; }
  bool multiple_tot() const { return tot_count > 1; }
  bool has_extra_toa() const { return extra_toa_count > 0; }
  bool usable() const {
    return single_tot() && toa_present_at_tot && valid_toa_code(code);
  }
};

// A ToT-region channel uses the ToA word at the unique ToT sample. Additional
// ToA words are counted and flagged but do not invalidate a valid matched word.
template <typename ToaSample, typename TotSample>
inline TotMatchedToaObservation extract_tot_matched_toa(
    const ToaSample* toa, const TotSample* tot,
    const int sample_count = kSampleCount) {
  if (toa == nullptr || tot == nullptr || sample_count <= 0 ||
      sample_count > kSampleCount) {
    throw std::invalid_argument("invalid ToA/ToT sample arrays");
  }

  TotMatchedToaObservation result;
  int tot_sample = -1;
  for (int sample = 0; sample < sample_count; ++sample) {
    if (static_cast<unsigned int>(tot[sample]) != 0U) {
      ++result.tot_count;
      if (result.tot_count == 1) {
        tot_sample = sample;
      }
    }
    const unsigned int code = static_cast<unsigned int>(toa[sample]);
    if (code != 0U) {
      ++result.total_toa_count;
      result.invalid_toa_count += !valid_toa_code(code);
    }
  }

  if (result.single_tot()) {
    result.sample = tot_sample;
    const unsigned int matched_code =
        static_cast<unsigned int>(toa[tot_sample]);
    result.toa_present_at_tot = matched_code != 0U;
    if (valid_toa_code(matched_code)) {
      result.code = matched_code;
    }
    result.extra_toa_count =
        result.total_toa_count - (result.toa_present_at_tot ? 1 : 0);
  } else {
    result.extra_toa_count = result.total_toa_count;
  }
  return result;
}

struct EnergyToaPoint {
  unsigned int code = 0U;
  double energy = std::numeric_limits<double>::quiet_NaN();
};

struct FourierFitOptions {
  int maximum_order = kMaximumFourierOrder;
  double minimum_bic_improvement = 2.0;
  bool robust_preclip = true;
  double clipping_sigma = 6.0;
};

struct FourierFitDiagnostics {
  std::size_t input_n = 0U;
  std::size_t n = 0U;
  std::size_t clipped_n = 0U;
  int order = -1;
  double bic = std::numeric_limits<double>::quiet_NaN();
  double bic_improvement = std::numeric_limits<double>::quiet_NaN();
  double r2 = std::numeric_limits<double>::quiet_NaN();
  double peak_to_peak = std::numeric_limits<double>::quiet_NaN();
};

namespace detail {

constexpr double kPi = 3.141592653589793238462643383279502884;

inline double median(std::vector<double> values) {
  if (values.empty()) {
    throw std::invalid_argument("cannot find the median of an empty sample");
  }
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2U;
  return values.size() % 2U == 0U
             ? 0.5 * (values[middle - 1U] + values[middle])
             : values[middle];
}

inline double angle(const unsigned int code) {
  if (!valid_toa_code(code)) {
    throw std::out_of_range("ToA code must be in [1,1023]");
  }
  return 2.0 * kPi * static_cast<double>(code) /
         static_cast<double>(kToaPeriod);
}

inline std::array<double, kMaximumCoefficientCount> features(
    const unsigned int code, const int order) {
  if (order < 0 || order > kMaximumFourierOrder) {
    throw std::out_of_range("Fourier order must be in [0,3]");
  }
  std::array<double, kMaximumCoefficientCount> result{};
  result[0] = 1.0;
  const double phase = angle(code);
  for (int harmonic = 1; harmonic <= order; ++harmonic) {
    result[static_cast<std::size_t>(2 * harmonic - 1)] =
        std::cos(static_cast<double>(harmonic) * phase);
    result[static_cast<std::size_t>(2 * harmonic)] =
        std::sin(static_cast<double>(harmonic) * phase);
  }
  return result;
}

struct LeastSquaresResult {
  bool valid = false;
  std::array<double, kMaximumCoefficientCount> coefficients{};
  double rss = std::numeric_limits<double>::quiet_NaN();
};

// Column-pivoted Householder QR for the at-most-seven-parameter systems used
// here. This avoids forming the normal equations and detects rank deficiency.
inline LeastSquaresResult least_squares(const std::vector<EnergyToaPoint>& data,
                                        const int order) {
  LeastSquaresResult result;
  const std::size_t rows = data.size();
  const std::size_t columns = 1U + 2U * static_cast<std::size_t>(order);
  if (rows < columns || columns == 0U ||
      columns > kMaximumCoefficientCount) {
    return result;
  }

  std::vector<std::array<double, kMaximumCoefficientCount>> matrix(rows);
  std::vector<double> response(rows, 0.0);
  for (std::size_t row = 0U; row < rows; ++row) {
    matrix[row] = features(data[row].code, order);
    response[row] = data[row].energy;
  }
  std::array<std::size_t, kMaximumCoefficientCount> permutation{};
  for (std::size_t column = 0U; column < columns; ++column) {
    permutation[column] = column;
  }

  double largest_initial_norm = 0.0;
  for (std::size_t column = 0U; column < columns; ++column) {
    double squared_norm = 0.0;
    for (std::size_t row = 0U; row < rows; ++row) {
      squared_norm += matrix[row][column] * matrix[row][column];
    }
    largest_initial_norm = std::max(largest_initial_norm,
                                    std::sqrt(squared_norm));
  }
  const double tolerance =
      1024.0 * std::numeric_limits<double>::epsilon() *
      std::max(1.0, largest_initial_norm) * static_cast<double>(rows);

  for (std::size_t step = 0U; step < columns; ++step) {
    std::size_t pivot = step;
    double pivot_squared_norm = -1.0;
    for (std::size_t column = step; column < columns; ++column) {
      double squared_norm = 0.0;
      for (std::size_t row = step; row < rows; ++row) {
        squared_norm += matrix[row][column] * matrix[row][column];
      }
      if (squared_norm > pivot_squared_norm) {
        pivot_squared_norm = squared_norm;
        pivot = column;
      }
    }
    if (!(std::sqrt(std::max(0.0, pivot_squared_norm)) > tolerance)) {
      return result;
    }
    if (pivot != step) {
      for (std::size_t row = 0U; row < rows; ++row) {
        std::swap(matrix[row][step], matrix[row][pivot]);
      }
      std::swap(permutation[step], permutation[pivot]);
    }

    double norm = 0.0;
    for (std::size_t row = step; row < rows; ++row) {
      norm = std::hypot(norm, matrix[row][step]);
    }
    const double alpha = -std::copysign(norm, matrix[step][step]);
    std::vector<double> reflector(rows - step, 0.0);
    for (std::size_t row = step; row < rows; ++row) {
      reflector[row - step] = matrix[row][step];
    }
    reflector[0] -= alpha;
    double reflector_norm2 = 0.0;
    for (const double value : reflector) {
      reflector_norm2 += value * value;
    }
    if (!(reflector_norm2 > tolerance * tolerance)) {
      return result;
    }
    const double beta = 2.0 / reflector_norm2;
    for (std::size_t column = step; column < columns; ++column) {
      double projection = 0.0;
      for (std::size_t row = step; row < rows; ++row) {
        projection += reflector[row - step] * matrix[row][column];
      }
      projection *= beta;
      for (std::size_t row = step; row < rows; ++row) {
        matrix[row][column] -= projection * reflector[row - step];
      }
    }
    double response_projection = 0.0;
    for (std::size_t row = step; row < rows; ++row) {
      response_projection += reflector[row - step] * response[row];
    }
    response_projection *= beta;
    for (std::size_t row = step; row < rows; ++row) {
      response[row] -= response_projection * reflector[row - step];
    }
    matrix[step][step] = alpha;
    for (std::size_t row = step + 1U; row < rows; ++row) {
      matrix[row][step] = 0.0;
    }
  }

  std::array<double, kMaximumCoefficientCount> pivoted_coefficients{};
  for (std::size_t reverse = columns; reverse > 0U; --reverse) {
    const std::size_t row = reverse - 1U;
    double value = response[row];
    for (std::size_t column = row + 1U; column < columns; ++column) {
      value -= matrix[row][column] * pivoted_coefficients[column];
    }
    if (!(std::abs(matrix[row][row]) > tolerance)) {
      return result;
    }
    pivoted_coefficients[row] = value / matrix[row][row];
  }
  for (std::size_t column = 0U; column < columns; ++column) {
    result.coefficients[permutation[column]] = pivoted_coefficients[column];
  }

  result.rss = 0.0;
  for (const EnergyToaPoint& point : data) {
    const auto point_features = features(point.code, order);
    double prediction = 0.0;
    for (std::size_t column = 0U; column < columns; ++column) {
      prediction += result.coefficients[column] * point_features[column];
    }
    const double residual = point.energy - prediction;
    result.rss += residual * residual;
  }
  result.valid = std::isfinite(result.rss);
  return result;
}

inline double raw_prediction(
    const std::array<double, kMaximumCoefficientCount>& coefficients,
    const int order, const unsigned int code) {
  const auto point_features = features(code, order);
  double result = 0.0;
  const std::size_t columns = 1U + 2U * static_cast<std::size_t>(order);
  for (std::size_t column = 0U; column < columns; ++column) {
    result += coefficients[column] * point_features[column];
  }
  return result;
}

inline double residual_floor(const std::vector<EnergyToaPoint>& data) {
  double mean_square = 0.0;
  for (const EnergyToaPoint& point : data) {
    mean_square += point.energy * point.energy;
  }
  mean_square /= static_cast<double>(data.size());
  const double scale = std::max(1.0, mean_square);
  return static_cast<double>(data.size()) *
         std::numeric_limits<double>::epsilon() *
         std::numeric_limits<double>::epsilon() * scale;
}

inline double bic(const double rss, const std::size_t n,
                  const std::size_t parameter_count, const double floor) {
  return static_cast<double>(n) *
             std::log(std::max(rss, floor) / static_cast<double>(n)) +
         static_cast<double>(parameter_count) *
             std::log(static_cast<double>(n));
}

}  // namespace detail

class CircularFourierCorrection {
 public:
  bool valid() const { return diagnostics_.order >= 0; }

  double fitted_energy(const unsigned int code) const {
    require_valid();
    return detail::raw_prediction(coefficients_, diagnostics_.order, code);
  }

  // The phase-dependent term has zero mean over the retained training sample.
  double correction(const unsigned int code) const {
    return fitted_energy(code) - training_prediction_mean_;
  }

  double correct_energy(const double energy, const unsigned int code) const {
    if (!std::isfinite(energy)) {
      throw std::invalid_argument("energy must be finite");
    }
    return energy - correction(code);
  }

  const std::array<double, kMaximumCoefficientCount>& coefficients() const {
    return coefficients_;
  }
  double training_prediction_mean() const {
    return training_prediction_mean_;
  }
  const FourierFitDiagnostics& diagnostics() const { return diagnostics_; }

 private:
  friend CircularFourierCorrection fit_circular_fourier_correction(
      const std::vector<EnergyToaPoint>&, const FourierFitOptions&);

  void require_valid() const {
    if (!valid()) {
      throw std::logic_error("circular Fourier correction is not fitted");
    }
  }

  std::array<double, kMaximumCoefficientCount> coefficients_{};
  double training_prediction_mean_ =
      std::numeric_limits<double>::quiet_NaN();
  FourierFitDiagnostics diagnostics_{};
};

inline CircularFourierCorrection fit_circular_fourier_correction(
    const std::vector<EnergyToaPoint>& points,
    const FourierFitOptions& options = FourierFitOptions{}) {
  if (options.maximum_order < 0 ||
      options.maximum_order > kMaximumFourierOrder ||
      !(options.minimum_bic_improvement >= 0.0) ||
      !std::isfinite(options.minimum_bic_improvement) ||
      !(options.clipping_sigma > 0.0) ||
      !std::isfinite(options.clipping_sigma)) {
    throw std::invalid_argument("invalid circular Fourier fit options");
  }

  CircularFourierCorrection result;
  result.diagnostics_.input_n = points.size();
  std::vector<EnergyToaPoint> retained;
  retained.reserve(points.size());
  for (const EnergyToaPoint& point : points) {
    if (valid_toa_code(point.code) && std::isfinite(point.energy)) {
      retained.push_back(point);
    }
  }
  if (retained.size() < 2U) {
    return result;
  }

  if (options.robust_preclip) {
    for (int pilot_order = options.maximum_order; pilot_order >= 0;
         --pilot_order) {
      const std::size_t parameter_count =
          1U + 2U * static_cast<std::size_t>(pilot_order);
      if (retained.size() <= parameter_count) {
        continue;
      }
      const detail::LeastSquaresResult pilot =
          detail::least_squares(retained, pilot_order);
      if (!pilot.valid) {
        continue;
      }
      std::vector<double> residuals;
      residuals.reserve(retained.size());
      for (const EnergyToaPoint& point : retained) {
        residuals.push_back(
            point.energy - detail::raw_prediction(
                               pilot.coefficients, pilot_order, point.code));
      }
      const double residual_median = detail::median(residuals);
      std::vector<double> deviations;
      deviations.reserve(residuals.size());
      for (const double residual : residuals) {
        deviations.push_back(std::abs(residual - residual_median));
      }
      const double robust_scale = 1.4826 * detail::median(deviations);
      double energy_scale = 1.0;
      for (const EnergyToaPoint& point : retained) {
        energy_scale = std::max(energy_scale, std::abs(point.energy));
      }
      const double numerical_floor =
          4096.0 * std::numeric_limits<double>::epsilon() * energy_scale;
      if (robust_scale > numerical_floor && std::isfinite(robust_scale)) {
        const double cutoff = options.clipping_sigma * robust_scale;
        std::vector<EnergyToaPoint> clipped;
        clipped.reserve(retained.size());
        for (std::size_t index = 0U; index < retained.size(); ++index) {
          if (std::abs(residuals[index] - residual_median) <= cutoff) {
            clipped.push_back(retained[index]);
          }
        }
        if (clipped.size() >= 2U) {
          retained = std::move(clipped);
        }
      }
      break;
    }
  }

  result.diagnostics_.n = retained.size();
  result.diagnostics_.clipped_n =
      result.diagnostics_.input_n - result.diagnostics_.n;
  if (retained.size() < 2U) {
    return result;
  }

  std::array<detail::LeastSquaresResult,
             static_cast<std::size_t>(kMaximumFourierOrder + 1)>
      fits{};
  std::array<double, static_cast<std::size_t>(kMaximumFourierOrder + 1)>
      bics{};
  bics.fill(std::numeric_limits<double>::infinity());
  const double rss_floor = detail::residual_floor(retained);
  int best_order = -1;
  for (int order = 0; order <= options.maximum_order; ++order) {
    const std::size_t parameter_count =
        1U + 2U * static_cast<std::size_t>(order);
    if (retained.size() <= parameter_count) {
      continue;
    }
    fits[static_cast<std::size_t>(order)] =
        detail::least_squares(retained, order);
    if (!fits[static_cast<std::size_t>(order)].valid) {
      continue;
    }
    bics[static_cast<std::size_t>(order)] = detail::bic(
        fits[static_cast<std::size_t>(order)].rss, retained.size(),
        parameter_count, rss_floor);
    if (best_order < 0 ||
        bics[static_cast<std::size_t>(order)] <
            bics[static_cast<std::size_t>(best_order)]) {
      best_order = order;
    }
  }
  if (!fits[0].valid || best_order < 0) {
    return result;
  }

  const double best_improvement =
      bics[0] - bics[static_cast<std::size_t>(best_order)];
  if (best_order > 0 &&
      best_improvement < options.minimum_bic_improvement) {
    best_order = 0;
  }
  result.coefficients_ = fits[static_cast<std::size_t>(best_order)].coefficients;
  result.diagnostics_.order = best_order;
  result.diagnostics_.bic = bics[static_cast<std::size_t>(best_order)];
  result.diagnostics_.bic_improvement =
      bics[0] - result.diagnostics_.bic;

  result.training_prediction_mean_ = 0.0;
  double mean_energy = 0.0;
  for (const EnergyToaPoint& point : retained) {
    result.training_prediction_mean_ += detail::raw_prediction(
        result.coefficients_, best_order, point.code);
    mean_energy += point.energy;
  }
  result.training_prediction_mean_ /= static_cast<double>(retained.size());
  mean_energy /= static_cast<double>(retained.size());

  double total_sum_squares = 0.0;
  for (const EnergyToaPoint& point : retained) {
    const double centered = point.energy - mean_energy;
    total_sum_squares += centered * centered;
  }
  const double rss = fits[static_cast<std::size_t>(best_order)].rss;
  result.diagnostics_.r2 =
      total_sum_squares > rss_floor ? 1.0 - rss / total_sum_squares
                                    : (rss <= rss_floor ? 1.0 : 0.0);

  double minimum_correction = std::numeric_limits<double>::infinity();
  double maximum_correction = -std::numeric_limits<double>::infinity();
  for (unsigned int code = kMinimumToaCode; code <= kMaximumToaCode; ++code) {
    const double correction =
        detail::raw_prediction(result.coefficients_, best_order, code) -
        result.training_prediction_mean_;
    minimum_correction = std::min(minimum_correction, correction);
    maximum_correction = std::max(maximum_correction, correction);
  }
  result.diagnostics_.peak_to_peak =
      maximum_correction - minimum_correction;
  return result;
}

}  // namespace toa_energy_correction

#endif
