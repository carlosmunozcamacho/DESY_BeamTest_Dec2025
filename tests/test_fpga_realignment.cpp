#define FPGA_REALIGN_NO_MAIN
#include "../src/realign_fpga_root.cpp"
#undef FPGA_REALIGN_NO_MAIN

#include <cassert>
#include <cstddef>
#include <iostream>

int main() {
  using fpga_realign_app::EventBuffer;
  EventBuffer aligned;
  aligned.event_number = 17U;
  aligned.num_samples = 20U;

  std::array<EventBuffer, fpga_realign_app::kFpgaCount> source{};
  for (std::size_t fpga = 0; fpga < source.size(); ++fpga) {
    source[fpga].timestamps[fpga] =
        static_cast<UInt_t>(100U + 20U * fpga);
    for (std::size_t cell = 0; cell < source[fpga].adc.size(); ++cell) {
      const UInt_t value =
          static_cast<UInt_t>(100000U * fpga + cell);
      source[fpga].adc[cell] = value;
      source[fpga].toa[cell] = value + 1U;
      source[fpga].tot[cell] = value + 2U;
      source[fpga].hamming[cell] = value + 3U;
    }
    for (std::size_t channel = 0;
         channel < source[fpga].hit_crystal.size(); ++channel) {
      const UInt_t value =
          static_cast<UInt_t>(1000U * fpga + channel);
      source[fpga].hit_crystal[channel] = value;
      source[fpga].hit_sipm_16i[channel] = value + 1U;
      source[fpga].good_channel_16i[channel] =
          static_cast<Bool_t>((channel + fpga) % 2U);
      source[fpga].hit_max[channel] = value + 2U;
      source[fpga].hit_pedestal[channel] = value + 3U;
    }
    fpga_realign_app::copy_fpga_payload(aligned, source[fpga], fpga);
  }

  assert(aligned.event_number == 17U);
  assert(aligned.num_samples == 20U);
  for (std::size_t fpga = 0; fpga < source.size(); ++fpga) {
    assert(aligned.timestamps[fpga] == source[fpga].timestamps[fpga]);
  }
  for (std::size_t channel = 0;
       channel < fpga_realign_app::kHardwareChannels; ++channel) {
    const std::size_t fpga = channel / fpga_realign_app::kChannelsPerFpga;
    assert(aligned.hit_crystal[channel] == source[fpga].hit_crystal[channel]);
    assert(aligned.hit_sipm_16i[channel] ==
           source[fpga].hit_sipm_16i[channel]);
    assert(aligned.good_channel_16i[channel] ==
           source[fpga].good_channel_16i[channel]);
    assert(aligned.hit_max[channel] == source[fpga].hit_max[channel]);
    assert(aligned.hit_pedestal[channel] ==
           source[fpga].hit_pedestal[channel]);
    for (std::size_t sample = 0; sample < fpga_realign_app::kSamples;
         ++sample) {
      const std::size_t cell =
          channel * fpga_realign_app::kSamples + sample;
      assert(aligned.adc[cell] == source[fpga].adc[cell]);
      assert(aligned.toa[cell] == source[fpga].toa[cell]);
      assert(aligned.tot[cell] == source[fpga].tot[cell]);
      assert(aligned.hamming[cell] == source[fpga].hamming[cell]);
    }
  }

  std::cout << "FPGA payload-slice tests passed\n";
  return 0;
}
