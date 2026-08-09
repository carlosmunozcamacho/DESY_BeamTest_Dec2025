/**
 * @file audit_adc_linearity_target.C
 * @brief Identify which crystal is illuminated in one ADC-linearity run.
 *
 * This focused diagnostic integrates ADC samples [5,14] after subtracting
 * samples 0--2, rejects crystal sums containing ToT, ranks the median response
 * of all 25 crystals, and prints the eight largest.  It was used to catch
 * incorrect crystal/run assignments before the channel-linearity fits; it is
 * not part of the nominal energy reconstruction.
 *
 * Run from the repository root, for example:
 *   root -l -b -q \
 *     'macros/audit_adc_linearity_target.C(450,"eeemcal_desy_dec2025_mapping.csv",1000,"/data/Run%03d.root")'
 * The final argument is a printf-style raw-run path.  The macro only prints a
 * ranking and does not create output files.
 */
#include <TFile.h>
#include <TTree.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kCrystals = 25;
constexpr int kSipms = 16;
constexpr int kHardwareChannels = 576;
constexpr int kSamples = 20;

double median(std::vector<double> values) {
  if (values.empty()) {
    return 0.0;
  }
  const std::size_t middle = values.size() / 2U;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  return values[middle];
}

}  // namespace

void audit_adc_linearity_target(
    int run,
    const char* mapping_path = "eeemcal_desy_dec2025_mapping.csv",
    int max_events = 1000,
    const char* input_template = "data/raw/Run%03d.root") {
  std::array<std::array<int, kSipms>, kCrystals> hardware{};
  for (auto& crystal : hardware) {
    crystal.fill(-1);
  }
  std::ifstream mapping(mapping_path);
  std::string line;
  std::getline(mapping, line);
  while (std::getline(mapping, line)) {
    int fpga = 0;
    int asic = 0;
    int connector = 0;
    int crystal = -1;
    int sipm = -1;
    int channel = -1;
    if (std::sscanf(line.c_str(), "%d,%d,%d,%d,%d,%d", &fpga, &asic,
                    &connector, &crystal, &sipm, &channel) != 6 ||
        crystal < 0 || crystal >= kCrystals || sipm < 0 || sipm >= kSipms) {
      throw std::runtime_error("invalid mapping row");
    }
    hardware[crystal][sipm] = channel;
  }

  const std::string path = Form(input_template, run);
  TFile input(path.c_str(), "READ");
  TTree* tree = nullptr;
  input.GetObject("events", tree);
  if (input.IsZombie() || tree == nullptr) {
    throw std::runtime_error("cannot read " + path);
  }
  UInt_t num_samples = 0;
  std::array<UInt_t, kHardwareChannels * kSamples> adc{};
  std::array<UInt_t, kHardwareChannels * kSamples> tot{};
  tree->SetBranchStatus("*", 0);
  tree->SetBranchStatus("num_samples", 1);
  tree->SetBranchStatus("adc", 1);
  tree->SetBranchStatus("tot", 1);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  const Long64_t entries = std::min<Long64_t>(tree->GetEntries(), max_events);
  std::array<std::vector<double>, kCrystals> sums;
  std::array<long long, kCrystals> clean{};
  for (Long64_t entry = 0; entry < entries; ++entry) {
    tree->GetEntry(entry);
    if (num_samples < kSamples) {
      continue;
    }
    for (int crystal = 0; crystal < kCrystals; ++crystal) {
      bool any_tot = false;
      double sum = 0.0;
      for (int sipm = 0; sipm < kSipms; ++sipm) {
        const int channel = hardware[crystal][sipm];
        const std::size_t offset = static_cast<std::size_t>(channel * kSamples);
        const double pedestal =
            (adc[offset] + adc[offset + 1U] + adc[offset + 2U]) / 3.0;
        for (int sample = 0; sample < kSamples; ++sample) {
          any_tot = any_tot || tot[offset + static_cast<std::size_t>(sample)] != 0U;
        }
        for (int sample = 5; sample <= 14; ++sample) {
          sum += adc[offset + static_cast<std::size_t>(sample)] - pedestal;
        }
      }
      if (!any_tot) {
        sums[crystal].push_back(sum);
        ++clean[crystal];
      }
    }
  }
  std::vector<std::pair<double, int>> ranking;
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    ranking.emplace_back(median(sums[crystal]), crystal);
  }
  std::sort(ranking.rbegin(), ranking.rend());
  std::cout << "Run " << run << " top no-ToT crystal sums (first " << entries
            << " entries):\n";
  for (int index = 0; index < 8; ++index) {
    const int crystal = ranking[static_cast<std::size_t>(index)].second;
    std::cout << "  C" << crystal << " median="
              << ranking[static_cast<std::size_t>(index)].first
              << " clean=" << clean[crystal] << '\n';
  }
}
