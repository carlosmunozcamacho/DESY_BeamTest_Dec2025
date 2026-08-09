#include "phase_correction.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

bool close_to(const double lhs, const double rhs,
              const double tolerance = 1.0e-12) {
  return std::abs(lhs - rhs) <= tolerance;
}

template <typename Callable>
bool rejects(Callable callable) {
  try {
    callable();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  using phase_correction::PhaseTag;

  std::array<double, 20> waveform{};
  waveform[2] = 1000.0;
  waveform[6] = 10.0;
  waveform[7] = 10.0;
  waveform[13] = 2000.0;
  assert(phase_correction::first_argmax_sample(waveform) == 6);
  assert(phase_correction::phase_tag(waveform) == PhaseTag::early);
  assert(phase_correction::first_argmax_sample(waveform.data(),
                                               waveform.size()) == 6);
  assert(phase_correction::phase_tag(waveform.data(), waveform.size()) ==
         PhaseTag::early);

  waveform[7] = 10.1;
  assert(phase_correction::first_argmax_sample(waveform) == 7);
  assert(phase_correction::phase_tag(waveform) == PhaseTag::late);

  waveform.fill(0.0);
  waveform[12] = 5.0;
  assert(phase_correction::phase_tag(waveform) == PhaseTag::late);
  waveform.fill(0.0);
  waveform[5] = 5.0;
  assert(phase_correction::phase_tag(waveform) == PhaseTag::other);
  assert(phase_correction::phase_tag_from_peak_sample(3) == PhaseTag::other);
  assert(phase_correction::phase_tag_from_peak_sample(6) == PhaseTag::early);
  assert(phase_correction::phase_tag_from_peak_sample(7) == PhaseTag::late);
  assert(rejects([] { phase_correction::phase_tag_from_peak_sample(2); }));
  assert(rejects([] { phase_correction::phase_tag_from_peak_sample(13); }));
  assert(rejects([] {
    phase_correction::phase_tag(std::vector<double>(12U, 0.0));
  }));
  assert(rejects([] {
    const std::array<double, 12> too_short{};
    phase_correction::phase_tag(too_short.data(), too_short.size());
  }));
  assert(rejects([] {
    phase_correction::phase_tag(static_cast<const double*>(nullptr), 20U);
  }));
  assert(rejects([] {
    std::array<double, 20> invalid{};
    invalid[8] = std::numeric_limits<double>::quiet_NaN();
    phase_correction::phase_tag(invalid);
  }));

  const double scale = phase_correction::phase_scale(102.0, 100.0);
  assert(close_to(scale, 1.02));
  assert(close_to(phase_correction::apply(500.0, PhaseTag::other, scale),
                  500.0));
  assert(close_to(phase_correction::apply(500.0, PhaseTag::early, scale),
                  500.0));
  assert(close_to(phase_correction::apply(500.0, PhaseTag::late, scale),
                  510.0));
  assert(rejects([] { phase_correction::phase_scale(0.0, 1.0); }));
  assert(rejects([] { phase_correction::phase_scale(1.0, -1.0); }));
  assert(rejects([] {
    phase_correction::apply(
        std::numeric_limits<double>::quiet_NaN(), PhaseTag::early, 1.0);
  }));
  assert(rejects([] {
    phase_correction::apply(1.0, PhaseTag::late,
                            std::numeric_limits<double>::infinity());
  }));
  assert(rejects([] {
    phase_correction::apply(1.0, static_cast<PhaseTag>(99), 1.0);
  }));

  assert(close_to(phase_correction::matched_coefficient(1200.0, 1000.0),
                  1.2));
  assert(close_to(1000.0 *
                      phase_correction::matched_coefficient(1200.0, 1000.0),
                  1200.0));
  assert(rejects([] {
    phase_correction::matched_coefficient(0.0, 1000.0);
  }));
  assert(rejects([] {
    phase_correction::matched_coefficient(1200.0,
                                          std::numeric_limits<double>::quiet_NaN());
  }));

  std::cout << "phase correction unit tests passed\n";
  return 0;
}
