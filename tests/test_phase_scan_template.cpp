#include "phase_scan_template.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

bool close_to(const double lhs, const double rhs,
              const double tolerance = 1.0e-10) {
  return std::abs(lhs - rhs) <=
         tolerance * std::max(1.0, std::max(std::abs(lhs), std::abs(rhs)));
}

template <typename Function>
bool rejects(Function function) {
  try {
    function();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

phase_scan_template::FineTemplate curved_template() {
  phase_scan_template::FineTemplate result{};
  for (std::size_t index = 0U; index < result.size(); ++index) {
    const double x = phase_scan_template::fine_coordinate(index);
    const double displacement = (x - 9.0) / 1.7;
    result[index] = std::exp(-0.5 * displacement * displacement);
  }
  return result;
}

phase_scan_template::FineTemplate asymmetric_pulse_template() {
  phase_scan_template::FineTemplate result{};
  constexpr double peak = 7.5;
  constexpr double rise_width = 0.85;
  constexpr double fall_width = 2.3;
  for (std::size_t index = 0U; index < result.size(); ++index) {
    const double x = phase_scan_template::fine_coordinate(index);
    const double width = x < peak ? rise_width : fall_width;
    const double displacement = (x - peak) / width;
    result[index] = std::exp(-0.5 * displacement * displacement);
  }
  return result;
}

double maximum_difference(const phase_scan_template::FineTemplate& lhs,
                          const phase_scan_template::FineTemplate& rhs) {
  double result = 0.0;
  for (std::size_t index = 0U; index < lhs.size(); ++index) {
    result = std::max(result, std::abs(lhs[index] - rhs[index]));
  }
  return result;
}

double integral(const phase_scan_template::FineTemplate& values) {
  double result = 0.0;
  for (const double value : values) {
    result += value;
  }
  return result;
}

std::size_t maximum_index(const phase_scan_template::FineTemplate& values) {
  return static_cast<std::size_t>(
      std::max_element(values.begin(), values.end()) - values.begin());
}

}  // namespace

int main() {
  using namespace phase_scan_template;

  PhaseWaveforms phases{};
  for (std::size_t phase = 0U; phase < kPhaseCount; ++phase) {
    for (std::size_t sample = 0U; sample < kSampleCount; ++sample) {
      phases[phase][sample] =
          1000.0 * static_cast<double>(sample) + static_cast<double>(phase);
    }
  }
  const FineTemplate forward = interleave(phases, PhaseOrdering::forward);
  const FineTemplate reverse = interleave(phases, PhaseOrdering::reverse);
  for (std::size_t phase = 0U; phase < kPhaseCount; ++phase) {
    for (std::size_t sample = 0U; sample < kSampleCount; ++sample) {
      const double expected = phases[phase][sample];
      assert(forward[fine_index(sample, phase, PhaseOrdering::forward)] ==
             expected);
      assert(reverse[fine_index(sample, phase, PhaseOrdering::reverse)] ==
             expected);
    }
  }
  assert(fine_index(4U, 3U, PhaseOrdering::forward) == 67U);
  assert(fine_index(4U, 3U, PhaseOrdering::reverse) == 76U);
  assert(ordered_phase(6U, PhaseOrdering::forward, 10U) == 0U);
  assert(ordered_phase(5U, PhaseOrdering::forward, 10U) == 15U);
  const FineTemplate rotated =
      interleave(phases, PhaseOrdering::forward, 10U);
  assert(rotated[fine_index(4U, 6U, PhaseOrdering::forward, 10U)] ==
         phases[6U][4U]);
  assert(rejects([] {
    fine_index(kSampleCount, 0U, PhaseOrdering::forward);
  }));
  assert(rejects([] {
    fine_index(0U, kPhaseCount, PhaseOrdering::forward);
  }));
  assert(rejects([] {
    fine_index(0U, 0U, PhaseOrdering::forward, kPhaseCount);
  }));

  FineTemplate linear{};
  for (std::size_t index = 0U; index < linear.size(); ++index) {
    linear[index] = 3.0 + 2.0 * fine_coordinate(index);
  }
  assert(close_to(interpolate(linear, 0.0), 3.0));
  assert(close_to(interpolate(linear, 4.375), 11.75));
  assert(close_to(interpolate(linear, fine_coordinate(kFineSampleCount - 1U)),
                  linear.back()));
  assert(rejects([&linear] { interpolate(linear, -0.1); }));
  assert(rejects([&linear] {
    interpolate(linear, std::numeric_limits<double>::quiet_NaN());
  }));

  const FineTemplate clean_pulse = asymmetric_pulse_template();
  const RobustSmoothResult clean_smooth =
      robust_smooth_template(clean_pulse, 1.5);
  assert(clean_smooth.rejected_count == 0U);
  assert(maximum_difference(clean_smooth.values, clean_pulse) < 0.01);
  assert(std::abs(integral(clean_smooth.values) / integral(clean_pulse) - 1.0) <
         0.01);
  const std::size_t clean_input_peak = maximum_index(clean_pulse);
  const std::size_t clean_output_peak = maximum_index(clean_smooth.values);
  assert(clean_output_peak + 1U >= clean_input_peak &&
         clean_output_peak <= clean_input_peak + 1U);
  for (const double weight : clean_smooth.weights) {
    assert(std::isfinite(weight));
    assert(weight > 0.0 && weight <= 1.0);
  }

  FineTemplate pulse_with_spike = clean_pulse;
  const std::size_t spike_index =
      fine_index(5U, 6U, PhaseOrdering::forward, 10U);
  pulse_with_spike[spike_index] += 0.5;
  const RobustSmoothResult spike_smooth =
      robust_smooth_template(pulse_with_spike, 1.5);
  assert(spike_smooth.weights[spike_index] < 0.1);
  assert(spike_smooth.rejected_count >= 1U);
  assert(maximum_difference(spike_smooth.values, clean_pulse) < 0.03);
  assert(std::abs(integral(spike_smooth.values) / integral(clean_pulse) - 1.0) <
         0.01);
  const std::size_t clean_peak = maximum_index(clean_pulse);
  const std::size_t recovered_peak = maximum_index(spike_smooth.values);
  assert(recovered_peak + 1U >= clean_peak &&
         recovered_peak <= clean_peak + 1U);
  assert(std::abs(spike_smooth.leave_one_out_prediction[spike_index] -
                  clean_pulse[spike_index]) < 0.03);
  assert(spike_smooth.rejection_cutoff > 0.0);
  assert(spike_smooth.residual_scale >= 0.0);
  assert(rejects([&clean_pulse] {
    robust_smooth_template(clean_pulse, 0.0);
  }));
  assert(rejects([&clean_pulse] {
    robust_smooth_template(clean_pulse, 1.5, -0.01);
  }));
  assert(rejects([&clean_pulse] {
    robust_smooth_template(clean_pulse, 1.5, 0.02, 6.0, 0U);
  }));
  FineTemplate nonfinite_template = clean_pulse;
  nonfinite_template[spike_index] =
      std::numeric_limits<double>::quiet_NaN();
  assert(rejects([&nonfinite_template] {
    robust_smooth_template(nonfinite_template, 1.5);
  }));

  const DensityAmplitudeScales normalized_density =
      density_amplitude_scales(1.05, 2000.0, true);
  const DensityAmplitudeScales adc_density =
      density_amplitude_scales(1.05, 2000.0, false);
  assert(close_to(normalized_density.event, 1.05 / 2000.0));
  assert(close_to(normalized_density.templ, 1.0));
  assert(close_to(adc_density.event, 1.05));
  assert(close_to(adc_density.templ, 2000.0));
  assert(close_to(400.0 * normalized_density.event * 2000.0,
                  400.0 * adc_density.event));
  assert(close_to(0.2 * normalized_density.templ * 2000.0,
                  0.2 * adc_density.templ));

  const FineTemplate templ = curved_template();
  constexpr double true_shift = 0.25;
  constexpr double true_amplitude = 12.5;
  constexpr double true_baseline = 7.0;
  Waveform observed{};
  for (std::size_t sample = 0U; sample < kSampleCount; ++sample) {
    double template_value = 0.0;
    const double coordinate = static_cast<double>(sample) - true_shift;
    if (coordinate >= 0.0 &&
        coordinate <= fine_coordinate(kFineSampleCount - 1U)) {
      template_value = interpolate(templ, coordinate);
    }
    observed[sample] = true_baseline + true_amplitude * template_value;
  }

  const ProfileFit exact = profile_amplitude_baseline(
      observed, templ, 3U, 16U, true_shift, 2.0);
  assert(exact.valid());
  assert(exact.status == FitStatus::valid);
  assert(exact.sample_count == 14);
  assert(exact.ndf == 12);
  assert(close_to(exact.amplitude, true_amplitude));
  assert(close_to(exact.baseline, true_baseline));
  assert(close_to(exact.chi2, 0.0, 1.0e-9));
  assert(close_to(exact.reduced_chi2(), 0.0, 1.0e-9));

  const ProfileFit wrong = profile_amplitude_baseline(
      observed, templ, 3U, 16U, -0.25, 2.0);
  assert(wrong.valid());
  assert(wrong.chi2 > exact.chi2 + 1.0);

  const std::vector<double> grid = make_shift_grid(-0.5, 0.5, 0.05);
  assert(grid.size() == 21U);
  assert(close_to(grid.front(), -0.5));
  assert(close_to(grid.back(), 0.5));
  const ProfileFit scanned =
      scan_profiled_fit(observed, templ, 3U, 16U, grid, 2.0);
  assert(scanned.valid());
  assert(close_to(scanned.shift, true_shift));
  assert(close_to(scanned.amplitude, true_amplitude));
  assert(close_to(scanned.baseline, true_baseline));

  const ProfileFit scanned_bounds = scan_profiled_fit(
      observed, templ, 3U, 16U, -0.5, 0.5, 0.05, 2.0);
  assert(scanned_bounds.valid());
  assert(close_to(scanned_bounds.shift, true_shift));

  constexpr double early_shift = -0.60;
  Waveform early_observed{};
  for (std::size_t sample = 0U; sample < kSampleCount; ++sample) {
    double template_value = 0.0;
    const double coordinate = static_cast<double>(sample) - early_shift;
    if (coordinate >= 0.0 &&
        coordinate <= fine_coordinate(kFineSampleCount - 1U)) {
      template_value = interpolate(templ, coordinate);
    }
    early_observed[sample] =
        true_baseline + true_amplitude * template_value;
  }
  const ProfileFit early_scanned = scan_profiled_fit(
      early_observed, templ, 3U, 16U, -0.75, 0.75, 0.05, 2.0);
  assert(early_scanned.valid());
  assert(close_to(early_scanned.shift, early_shift));
  assert(close_to(early_scanned.amplitude, true_amplitude));
  assert(close_to(early_scanned.baseline, true_baseline));
  assert(early_scanned.shift < scanned.shift);
  const auto peak_sample = [](const Waveform& waveform) {
    return static_cast<std::size_t>(
        std::max_element(waveform.begin(), waveform.end()) - waveform.begin());
  };
  assert(peak_sample(early_observed) < peak_sample(observed));

  FineTemplate constant{};
  constant.fill(4.0);
  const ProfileFit degenerate =
      profile_amplitude_baseline(observed, constant, 3U, 16U, 0.0);
  assert(!degenerate.valid());
  assert(degenerate.status == FitStatus::degenerate_template);
  const ProfileFit no_valid =
      scan_profiled_fit(observed, constant, 3U, 16U, {-0.2, 0.0, 0.2});
  assert(!no_valid.valid());
  assert(no_valid.status == FitStatus::no_valid_shift);

  const ProfileFit unsupported =
      profile_amplitude_baseline(observed, templ, 0U, 10U, 0.5);
  assert(!unsupported.valid());
  assert(unsupported.status == FitStatus::out_of_support);

  Waveform nonfinite = observed;
  nonfinite[5] = std::numeric_limits<double>::quiet_NaN();
  assert(rejects([&] {
    profile_amplitude_baseline(nonfinite, templ, 3U, 16U, 0.0);
  }));
  assert(rejects([&] {
    profile_amplitude_baseline(observed, templ, 3U, 16U,
                               std::numeric_limits<double>::infinity());
  }));
  assert(rejects([&] {
    profile_amplitude_baseline(observed, templ, 3U, 16U, 0.0, 0.0);
  }));
  assert(rejects([] { make_shift_grid(1.0, -1.0, 0.1); }));
  assert(rejects([] { make_shift_grid(-1.0, 1.0, 0.0); }));
  assert(rejects([&] {
    scan_profiled_fit(observed, templ, 3U, 16U,
                      std::vector<double>{});
  }));
  assert(rejects([&] {
    scan_profiled_fit(
        observed, templ, 3U, 16U,
        {0.0, std::numeric_limits<double>::quiet_NaN()});
  }));

  std::cout << "phase-scan template tests passed\n";
  return 0;
}
