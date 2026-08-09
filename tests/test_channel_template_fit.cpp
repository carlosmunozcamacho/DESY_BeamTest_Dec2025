#include "channel_template_fit.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

namespace {

bool close_to(const double left, const double right,
              const double tolerance = 1.0e-10) {
  return std::abs(left - right) <= tolerance;
}

}  // namespace

int main() {
  namespace ctf = channel_template_fit;
  namespace pst = phase_scan_template;

  pst::FineTemplate templ{};
  for (std::size_t index = 0U; index < templ.size(); ++index) {
    const double x = pst::fine_coordinate(index);
    const double rise = std::exp(-0.5 * std::pow((x - 7.1) / 0.85, 2));
    const double tail =
        x >= 7.1 ? 0.35 * std::exp(-(x - 7.1) / 3.0) : 0.0;
    templ[index] = rise + tail;
  }

  constexpr double kAmplitude = 237.5;
  constexpr double kShift = 0.3125;
  pst::Waveform waveform{};
  for (std::size_t sample = 6U; sample <= 9U; ++sample) {
    waveform[sample] =
        kAmplitude *
        pst::interpolate(templ, static_cast<double>(sample) - kShift);
  }
  const std::vector<double> shifts =
      pst::make_shift_grid(-1.0, 1.0, 0.0625);
  const ctf::Fit fit = ctf::scan_amplitude_time(
      waveform, templ, 6U, 9U, shifts);
  assert(fit.valid);
  assert(close_to(fit.shift, kShift));
  assert(close_to(fit.amplitude, kAmplitude));
  assert(close_to(fit.chi2, 0.0));
  assert(fit.sample_count == 4);
  assert(fit.ndf == 2);
  assert(!fit.shift_at_boundary);

  const ctf::Fit boundary = ctf::scan_amplitude_time(
      waveform, templ, 6U, 9U, pst::make_shift_grid(-1.0, 0.0, 0.0625));
  assert(boundary.valid);
  assert(boundary.shift_at_boundary);

  std::cout << "Channel-template amplitude/time fit tests passed\n";
  return 0;
}
