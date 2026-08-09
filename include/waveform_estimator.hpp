/**
 * @file waveform_estimator.hpp
 * @brief Validated generalized least-squares waveform-estimator construction.
 *
 * Inputs are finite design columns, a symmetric positive-definite precision
 * matrix, and waveform sample vectors.  Outputs are in-memory parameter-weight
 * matrices and fitted parameter vectors; this header performs no file I/O.
 *
 * Build with `make build/optimize_waveform_estimator` and
 * `make build/test_waveform_estimator`; run the study with
 * `./run_waveform_estimator_optimization.sh [options]`.  These helpers support
 * estimator tuning and do not alter the nominal charge definition.
 */
#ifndef EEE_MCAL_WAVEFORM_ESTIMATOR_HPP
#define EEE_MCAL_WAVEFORM_ESTIMATOR_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace waveform_estimator {

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;

struct GlsEstimator {
  // One sample-weight vector per fitted parameter, in design-column order.
  Matrix parameter_weights;

  Vector estimate(const Vector& samples) const {
    if (parameter_weights.empty() || parameter_weights.front().empty()) {
      throw std::logic_error("cannot use an empty GLS estimator");
    }
    const std::size_t sample_count = parameter_weights.front().size();
    if (samples.size() != sample_count) {
      throw std::invalid_argument(
          "GLS sample count does not match the estimator");
    }
    for (const double sample : samples) {
      if (!std::isfinite(sample)) {
        throw std::invalid_argument("GLS samples must be finite");
      }
    }

    Vector parameters(parameter_weights.size(), 0.0);
    for (std::size_t parameter = 0; parameter < parameter_weights.size();
         ++parameter) {
      const Vector& weights = parameter_weights[parameter];
      if (weights.size() != sample_count) {
        throw std::logic_error(
            "GLS estimator contains inconsistent weight dimensions");
      }
      for (std::size_t sample = 0; sample < sample_count; ++sample) {
        if (!std::isfinite(weights[sample])) {
          throw std::logic_error("GLS estimator contains non-finite weights");
        }
        parameters[parameter] += weights[sample] * samples[sample];
      }
    }
    return parameters;
  }
};

namespace detail {

inline double matrix_scale(const Matrix& matrix) {
  double scale = 0.0;
  for (const Vector& row : matrix) {
    for (const double value : row) {
      scale = std::max(scale, std::abs(value));
    }
  }
  return scale;
}

inline void validate_precision(const Matrix& precision,
                               const std::size_t sample_count) {
  if (precision.size() != sample_count) {
    throw std::invalid_argument(
        "GLS precision matrix must have one row per sample");
  }
  for (const Vector& row : precision) {
    if (row.size() != sample_count) {
      throw std::invalid_argument("GLS precision matrix must be square");
    }
    for (const double value : row) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument(
            "GLS precision matrix entries must be finite");
      }
    }
  }

  const double scale = matrix_scale(precision);
  if (!(scale > 0.0)) {
    throw std::invalid_argument(
        "GLS precision matrix must be positive definite");
  }
  const double tolerance =
      1.0e-12 * scale * static_cast<double>(sample_count);
  for (std::size_t row = 0; row < sample_count; ++row) {
    for (std::size_t column = row + 1U; column < sample_count; ++column) {
      if (std::abs(precision[row][column] - precision[column][row]) >
          tolerance) {
        throw std::invalid_argument(
            "GLS precision matrix must be symmetric");
      }
    }
  }

  // A precision matrix is expected to be positive definite. Cholesky
  // validation also rejects singular and numerically singular inputs before
  // they enter the normal equations.
  Matrix cholesky(sample_count, Vector(sample_count, 0.0));
  for (std::size_t row = 0; row < sample_count; ++row) {
    for (std::size_t column = 0; column <= row; ++column) {
      double value = precision[row][column];
      for (std::size_t previous = 0; previous < column; ++previous) {
        value -= cholesky[row][previous] * cholesky[column][previous];
      }
      if (row == column) {
        if (!(value > tolerance)) {
          throw std::invalid_argument(
              "GLS precision matrix is singular or not positive definite");
        }
        cholesky[row][column] = std::sqrt(value);
      } else {
        cholesky[row][column] = value / cholesky[column][column];
      }
    }
  }
}

inline Matrix invert_matrix(const Matrix& matrix) {
  const std::size_t size = matrix.size();
  if (size == 0U) {
    throw std::invalid_argument("cannot invert an empty GLS normal matrix");
  }
  Matrix augmented(size, Vector(2U * size, 0.0));
  for (std::size_t row = 0; row < size; ++row) {
    if (matrix[row].size() != size) {
      throw std::invalid_argument("GLS normal matrix must be square");
    }
    for (std::size_t column = 0; column < size; ++column) {
      augmented[row][column] = matrix[row][column];
    }
    augmented[row][size + row] = 1.0;
  }

  const double scale = matrix_scale(matrix);
  if (!(scale > 0.0) || !std::isfinite(scale)) {
    throw std::invalid_argument("GLS design matrix is singular");
  }
  const double tolerance =
      1.0e-12 * scale * static_cast<double>(size);
  for (std::size_t column = 0; column < size; ++column) {
    std::size_t pivot = column;
    for (std::size_t row = column + 1U; row < size; ++row) {
      if (std::abs(augmented[row][column]) >
          std::abs(augmented[pivot][column])) {
        pivot = row;
      }
    }
    if (!(std::abs(augmented[pivot][column]) > tolerance)) {
      throw std::invalid_argument(
          "GLS design columns are singular or linearly dependent");
    }
    if (pivot != column) {
      std::swap(augmented[pivot], augmented[column]);
    }

    const double diagonal = augmented[column][column];
    for (double& value : augmented[column]) {
      value /= diagonal;
    }
    for (std::size_t row = 0; row < size; ++row) {
      if (row == column) {
        continue;
      }
      const double factor = augmented[row][column];
      for (std::size_t entry = 0; entry < 2U * size; ++entry) {
        augmented[row][entry] -= factor * augmented[column][entry];
      }
    }
  }

  Matrix inverse(size, Vector(size, 0.0));
  for (std::size_t row = 0; row < size; ++row) {
    for (std::size_t column = 0; column < size; ++column) {
      inverse[row][column] = augmented[row][size + column];
    }
  }
  return inverse;
}

}  // namespace detail

inline GlsEstimator make_gls_estimator(const Matrix& design_columns,
                                       const Matrix& precision) {
  if (design_columns.empty() || design_columns.size() > 3U) {
    throw std::invalid_argument(
        "GLS estimator requires between one and three design columns");
  }
  const std::size_t sample_count = design_columns.front().size();
  if (sample_count == 0U || sample_count < design_columns.size()) {
    throw std::invalid_argument(
        "GLS design must have at least as many samples as parameters");
  }
  for (const Vector& column : design_columns) {
    if (column.size() != sample_count) {
      throw std::invalid_argument(
          "GLS design columns must have equal sample counts");
    }
    for (const double value : column) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("GLS design entries must be finite");
      }
    }
  }
  detail::validate_precision(precision, sample_count);

  const std::size_t parameter_count = design_columns.size();
  // X is represented by columns. Compute X^T P, then X^T P X.
  Matrix design_transpose_precision(parameter_count,
                                    Vector(sample_count, 0.0));
  for (std::size_t parameter = 0; parameter < parameter_count; ++parameter) {
    for (std::size_t output_sample = 0; output_sample < sample_count;
         ++output_sample) {
      for (std::size_t input_sample = 0; input_sample < sample_count;
           ++input_sample) {
        design_transpose_precision[parameter][output_sample] +=
            design_columns[parameter][input_sample] *
            precision[input_sample][output_sample];
      }
    }
  }

  Matrix normal(parameter_count, Vector(parameter_count, 0.0));
  for (std::size_t row = 0; row < parameter_count; ++row) {
    for (std::size_t column = 0; column < parameter_count; ++column) {
      for (std::size_t sample = 0; sample < sample_count; ++sample) {
        normal[row][column] +=
            design_transpose_precision[row][sample] *
            design_columns[column][sample];
      }
    }
  }
  const Matrix inverse_normal = detail::invert_matrix(normal);

  GlsEstimator estimator;
  estimator.parameter_weights.assign(parameter_count,
                                     Vector(sample_count, 0.0));
  for (std::size_t parameter = 0; parameter < parameter_count; ++parameter) {
    for (std::size_t sample = 0; sample < sample_count; ++sample) {
      for (std::size_t component = 0; component < parameter_count;
           ++component) {
        estimator.parameter_weights[parameter][sample] +=
            inverse_normal[parameter][component] *
            design_transpose_precision[component][sample];
      }
    }
  }
  return estimator;
}

}  // namespace waveform_estimator

#endif
