/*
 * Baseline ADC calibration executable for the low-energy analysis.
 * It maps calibration runs to crystals, rejects incomplete/bad, ToT, Hamming,
 * or saturated events, pedestal-subtracts and integrates each 20-sample SiPM
 * waveform, fits its signal peak, and equalizes valid channels to one global
 * response.  Even/odd fits provide a held-out stability check.
 * Inputs: detector/run-map CSVs and raw ROOT event trees.  Outputs: detailed
 * and compact calibration CSVs, run summaries, calibration.root, and PDF/PNG
 * diagnostics under --output.
 * Build/run: `make build/calibrate_adc`; `./build/calibrate_adc --help`.
 */
#include "adc_calibration.hpp"

#include <limits>

#include <TAttLine.h>
#include <TBox.h>
#include <TCanvas.h>
#include <TError.h>
#include <TFile.h>
#include <TF1.h>
#include <TFitResult.h>
#include <TFitResultPtr.h>
#include <TH1.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TLegend.h>
#include <TLine.h>
#include <TLatex.h>
#include <TGraph.h>
#include <TROOT.h>
#include <TStyle.h>
#include <TSystem.h>
#include <TTree.h>
#include <TVirtualPad.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr int kHardwareChannels = 576;
constexpr int kSipmsPerCrystal = 16;
constexpr std::uint32_t kAdcSaturation = 1023U;

using StoredWaveform =
    std::array<std::uint16_t, adc_calibration::kNumSamples>;

// Paint all events through one transient pad primitive. Creating one ROOT
// object per event would retain millions of objects while building the report.
class WaveformOverlay : public TObject, public TAttLine {
 public:
  WaveformOverlay(const std::vector<StoredWaveform>& waveforms,
                  const int pedestal_samples)
      : waveforms_(&waveforms), pedestal_samples_(pedestal_samples) {
    SetLineColorAlpha(kAzure + 1, 0.035F);
    SetLineWidth(1);
  }

  void Paint(Option_t*) override {
    if (gPad == nullptr) {
      return;
    }
    Modify();
    std::array<double, 2 * adc_calibration::kNumSamples> x{};
    std::array<double, 2 * adc_calibration::kNumSamples> y{};
    for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
      x[static_cast<std::size_t>(2 * sample)] =
          static_cast<double>(sample) - 0.5;
      x[static_cast<std::size_t>(2 * sample + 1)] =
          static_cast<double>(sample) + 0.5;
    }
    for (const auto& waveform : *waveforms_) {
      const double pedestal = adc_calibration::pedestal_mean(
          waveform.data(), pedestal_samples_);
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const double amplitude =
            static_cast<double>(waveform[static_cast<std::size_t>(sample)]) -
            pedestal;
        y[static_cast<std::size_t>(2 * sample)] = amplitude;
        y[static_cast<std::size_t>(2 * sample + 1)] = amplitude;
      }
      gPad->PaintPolyLine(2 * adc_calibration::kNumSamples, x.data(), y.data());
    }
  }

 private:
  const std::vector<StoredWaveform>* waveforms_;
  int pedestal_samples_;
};

void filtered_root_error_handler(Int_t level,
                                 Bool_t abort,
                                 const char* location,
                                 const char* message) {
  const std::string where = location == nullptr ? "" : location;
  if (where == "TList::Clear" || where == "THashList::Delete") {
    return;
  }
  DefaultErrorHandler(level, abort, location, message);
}

struct Options {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string run_map = "config/calibration_runs.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output = "outputs/adc_s3_s10_gaussian";
  std::string tree = "events";
  int window_start = 3;
  int window_end = 10;
  int pedestal_samples = 3;
  double fit_window_sigma = 2.0;
  long long max_events = -1;
  int only_run = -1;
  bool output_explicit = false;
};

struct MappingRow {
  int fpga = -1;
  int asic = -1;
  int connector = -1;
  int crystal = -1;
  int sipm = -1;
  int channel = -1;
};

struct RunSpec {
  int run = -1;
  int crystal = -1;
};

struct Moments {
  std::uint64_t count = 0;
  double sum = 0.0;
  double sum_squares = 0.0;

  void add(const double value) {
    ++count;
    sum += value;
    sum_squares += value * value;
  }

  double mean() const {
    return count == 0 ? std::numeric_limits<double>::quiet_NaN()
                      : sum / static_cast<double>(count);
  }

  double rms() const {
    if (count == 0) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double value = sum_squares / static_cast<double>(count) - mean() * mean();
    return std::sqrt(std::max(0.0, value));
  }

  double sem() const {
    return count == 0 ? std::numeric_limits<double>::quiet_NaN()
                      : rms() / std::sqrt(static_cast<double>(count));
  }
};

struct GaussianFitResult {
  bool valid = false;
  bool mean_at_limit = false;
  bool sigma_at_limit = false;
  int status = -1;
  int covariance_status = 0;
  std::uint64_t entries = 0;
  std::uint64_t entries_in_range = 0;
  double peak_seed = std::numeric_limits<double>::quiet_NaN();
  double sigma_seed = std::numeric_limits<double>::quiet_NaN();
  double amplitude = std::numeric_limits<double>::quiet_NaN();
  double mean = std::numeric_limits<double>::quiet_NaN();
  double mean_error = std::numeric_limits<double>::quiet_NaN();
  double sigma = std::numeric_limits<double>::quiet_NaN();
  double sigma_error = std::numeric_limits<double>::quiet_NaN();
  double chi2_ndf = std::numeric_limits<double>::quiet_NaN();
  double range_low = std::numeric_limits<double>::quiet_NaN();
  double range_high = std::numeric_limits<double>::quiet_NaN();
  double histogram_bin_width = std::numeric_limits<double>::quiet_NaN();
};

struct ChannelData {
  MappingRow map;
  int run = -1;
  Moments signal;
  Moments even_signal;
  Moments odd_signal;
  Moments pedestal;
  GaussianFitResult fit;
  GaussianFitResult even_fit;
  GaussianFitResult odd_fit;
  std::array<Moments, adc_calibration::kNumSamples> waveform;
  std::vector<StoredWaveform> event_waveforms;
  std::vector<double> signals;
  std::vector<double> even_signals;
  std::vector<double> odd_signals;
  std::vector<double> pedestals;
  bool calibratable = false;
  bool validation_available = false;
  double crystal_mean = 0.0;
  double local_coefficient = 0.0;
  double run_scale = 0.0;
  double coefficient = 0.0;
  double even_coefficient = 0.0;
  double odd_calibrated_mean = 0.0;
  double heldout_residual = 0.0;
  double heldout_local_residual = 0.0;
  double window_fraction = 0.0;
  int peak_sample = -1;
};

struct RunResult {
  RunSpec spec;
  std::string input_file;
  std::vector<std::size_t> channels;
  std::vector<std::uint32_t> event_numbers;
  long long total_entries = 0;
  long long processed_entries = 0;
  long long selected_events = 0;
  long long reject_num_samples = 0;
  long long reject_bad_channel = 0;
  long long reject_tot = 0;
  long long reject_hamming = 0;
  long long reject_saturation = 0;
  double crystal_mean = 0.0;
  double even_crystal_mean = 0.0;
  double odd_crystal_mean = 0.0;
  double run_scale = 0.0;
};

std::string trim(std::string value) {
  while (!value.empty() && (value.back() == '\r' || value.back() == ' ' ||
                             value.back() == '\t')) {
    value.pop_back();
  }
  std::size_t first = 0;
  while (first < value.size() && (value[first] == ' ' || value[first] == '\t')) {
    ++first;
  }
  return value.substr(first);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) {
    fields.push_back(trim(field));
  }
  return fields;
}

std::string join_path(const std::initializer_list<std::string>& parts) {
  std::string result;
  for (const auto& raw_part : parts) {
    std::string part = raw_part;
    while (!part.empty() && part.front() == '/') {
      if (result.empty()) {
        break;
      }
      part.erase(part.begin());
    }
    while (!result.empty() && result.back() == '/') {
      result.pop_back();
    }
    if (!result.empty() && !part.empty()) {
      result += '/';
    }
    result += part;
  }
  return result;
}

std::string shell_quote(const std::string& value) {
  std::string result = "'";
  for (const char character : value) {
    if (character == '\'') {
      result += "'\"'\"'";
    } else {
      result += character;
    }
  }
  result += '\'';
  return result;
}

void create_directories(const std::string& path) {
  if (!gSystem->AccessPathName(path.c_str())) {
    return;
  }
  gSystem->mkdir(path.c_str(), kTRUE);
  if (gSystem->AccessPathName(path.c_str())) {
    throw std::runtime_error("cannot create output directory: " + path);
  }
}

int parse_int(const std::string& value, const std::string& context) {
  std::size_t used = 0;
  int result = 0;
  try {
    result = std::stoi(value, &used);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid integer '" + value + "' in " + context);
  }
  if (used != value.size()) {
    throw std::runtime_error("invalid integer '" + value + "' in " + context);
  }
  return result;
}

double parse_double(const std::string& value, const std::string& context) {
  std::size_t used = 0;
  double result = 0.0;
  try {
    result = std::stod(value, &used);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid number '" + value + "' in " + context);
  }
  if (used != value.size() || !std::isfinite(result)) {
    throw std::runtime_error("invalid number '" + value + "' in " + context);
  }
  return result;
}

std::vector<MappingRow> read_mapping(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open mapping CSV: " + path);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty mapping CSV: " + path);
  }
  const std::vector<std::string> expected =
      {"FPGA", "ASIC", "Connector", "Crystal", "SiPM", "Channel"};
  if (split_csv(line) != expected) {
    throw std::runtime_error("unexpected mapping header in " + path);
  }

  std::vector<MappingRow> rows;
  std::set<std::pair<int, int>> detector_ids;
  std::set<int> hardware_channels;
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != expected.size()) {
      throw std::runtime_error("mapping CSV line " + std::to_string(line_number) +
                               " does not have six fields");
    }
    MappingRow row;
    const std::string context = path + ":" + std::to_string(line_number);
    row.fpga = parse_int(fields[0], context);
    row.asic = parse_int(fields[1], context);
    row.connector = parse_int(fields[2], context);
    row.crystal = parse_int(fields[3], context);
    row.sipm = parse_int(fields[4], context);
    row.channel = parse_int(fields[5], context);
    if (row.crystal < 0 || row.crystal >= 25 || row.sipm < 0 ||
        row.sipm >= kSipmsPerCrystal || row.channel < 0 ||
        row.channel >= kHardwareChannels) {
      throw std::runtime_error("out-of-range mapping value at " + context);
    }
    if (!detector_ids.insert({row.crystal, row.sipm}).second) {
      throw std::runtime_error("duplicate crystal/SiPM mapping at " + context);
    }
    if (!hardware_channels.insert(row.channel).second) {
      throw std::runtime_error("duplicate hardware channel at " + context);
    }
    rows.push_back(row);
  }
  if (rows.size() != 25U * kSipmsPerCrystal) {
    throw std::runtime_error("mapping must contain exactly 25 x 16 rows");
  }
  std::sort(rows.begin(), rows.end(), [](const MappingRow& lhs, const MappingRow& rhs) {
    return std::tie(lhs.crystal, lhs.sipm) < std::tie(rhs.crystal, rhs.sipm);
  });
  for (int crystal = 0; crystal < 25; ++crystal) {
    for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
      const auto& row = rows[static_cast<std::size_t>(crystal * kSipmsPerCrystal + sipm)];
      if (row.crystal != crystal || row.sipm != sipm) {
        throw std::runtime_error("mapping does not cover every crystal/SiPM pair");
      }
    }
  }
  return rows;
}

std::vector<RunSpec> read_run_map(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open run map CSV: " + path);
  }
  std::string line;
  if (!std::getline(input, line) || split_csv(line) != std::vector<std::string>{"run", "crystal"}) {
    throw std::runtime_error("run map header must be: run,crystal");
  }
  std::vector<RunSpec> specs;
  std::set<int> runs;
  std::set<int> crystals;
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != 2) {
      throw std::runtime_error("run map line " + std::to_string(line_number) +
                               " does not have two fields");
    }
    RunSpec spec{parse_int(fields[0], path), parse_int(fields[1], path)};
    if (spec.run < 0 || spec.crystal < 0 || spec.crystal >= 25 ||
        !runs.insert(spec.run).second || !crystals.insert(spec.crystal).second) {
      throw std::runtime_error("duplicate or invalid run map value on line " +
                               std::to_string(line_number));
    }
    specs.push_back(spec);
  }
  if (specs.size() != 25U || crystals.size() != 25U) {
    throw std::runtime_error("run map must cover all 25 crystals exactly once");
  }
  return specs;
}

std::string format_input_path(const std::string& pattern, const int run) {
  const int size = std::snprintf(nullptr, 0, pattern.c_str(), run);
  if (size < 0) {
    throw std::runtime_error("invalid input template: " + pattern);
  }
  std::vector<char> buffer(static_cast<std::size_t>(size) + 1U);
  std::snprintf(buffer.data(), buffer.size(), pattern.c_str(), run);
  return std::string(buffer.data());
}

std::string require_value(const int argc, char** argv, int& index) {
  if (index + 1 >= argc) {
    throw std::runtime_error(std::string("missing value after ") + argv[index]);
  }
  return argv[++index];
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --mapping FILE          Detector mapping CSV\n"
      << "  --run-map FILE          CSV with run,crystal columns\n"
      << "  --input-template PATH   printf-style input path (default Run%03d.root)\n"
      << "  --output DIR            Output directory\n"
      << "  --tree NAME             Input TTree name (default: events)\n"
      << "  --window-start N        First integrated sample, inclusive (default: 3)\n"
      << "  --window-end N          Last integrated sample, inclusive (default: 10)\n"
      << "  --pedestal-samples N    Average ADC samples [0,N-1] (default: 3)\n"
      << "  --fit-window-sigma X    Gaussian half-range in sigma (default: 2.0)\n"
      << "  --max-events N          Process at most N events per run; -1 means all\n"
      << "  --only-run N            Process one configured run (diagnostic mode)\n"
      << "  --help                  Show this help\n";
}

std::pair<Options, bool> parse_options(const int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--mapping") {
      options.mapping = require_value(argc, argv, index);
    } else if (argument == "--run-map") {
      options.run_map = require_value(argc, argv, index);
    } else if (argument == "--input-template") {
      options.input_template = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
      options.output_explicit = true;
    } else if (argument == "--tree") {
      options.tree = require_value(argc, argv, index);
    } else if (argument == "--window-start") {
      options.window_start = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--window-end") {
      options.window_end = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--pedestal-samples") {
      options.pedestal_samples =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--fit-window-sigma") {
      options.fit_window_sigma =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.max_events = std::stoll(require_value(argc, argv, index));
    } else if (argument == "--only-run") {
      options.only_run = parse_int(require_value(argc, argv, index), argument);
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  adc_calibration::validate_window(options.window_start, options.window_end);
  adc_calibration::validate_pedestal_samples(options.pedestal_samples,
                                              options.window_start);
  if (options.fit_window_sigma < 1.0 || options.fit_window_sigma > 4.0) {
    throw std::runtime_error("--fit-window-sigma must be between 1 and 4");
  }
  if (options.max_events == 0 || options.max_events < -1) {
    throw std::runtime_error("--max-events must be positive or -1");
  }
  if ((options.only_run >= 0 || options.max_events >= 0) &&
      !options.output_explicit) {
    throw std::runtime_error(
        "diagnostic runs require an explicit --output directory");
  }
  return {options, help};
}

std::vector<std::size_t> channel_indices_for_crystal(
    const std::vector<ChannelData>& channels, const int crystal) {
  std::vector<std::size_t> result;
  for (std::size_t index = 0; index < channels.size(); ++index) {
    if (channels[index].map.crystal == crystal) {
      result.push_back(index);
    }
  }
  std::sort(result.begin(), result.end(), [&channels](const std::size_t lhs,
                                                       const std::size_t rhs) {
    return channels[lhs].map.sipm < channels[rhs].map.sipm;
  });
  if (result.size() != kSipmsPerCrystal) {
    throw std::runtime_error("crystal " + std::to_string(crystal) +
                             " does not have 16 mapped channels");
  }
  return result;
}

void require_branch(TTree& tree, const std::string& branch) {
  if (tree.GetBranch(branch.c_str()) == nullptr) {
    throw std::runtime_error("missing branch '" + branch + "' in tree " + tree.GetName());
  }
}

RunResult process_run(const Options& options,
                      const RunSpec& spec,
                      std::vector<ChannelData>& channels) {
  RunResult result;
  result.spec = spec;
  result.input_file = format_input_path(options.input_template, spec.run);
  result.channels = channel_indices_for_crystal(channels, spec.crystal);

  std::unique_ptr<TFile> input(TFile::Open(result.input_file.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open ROOT file: " + result.input_file);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("cannot find tree '" + options.tree + "' in " +
                             result.input_file);
  }
  for (const std::string branch :
       {"event_number", "num_samples", "adc", "tot", "hamming"}) {
    require_branch(*tree, branch);
  }
  std::string good_branch = "good_channel_16i";
  if (tree->GetBranch(good_branch.c_str()) == nullptr) {
    good_branch = "good";
    require_branch(*tree, good_branch);
  }

  tree->SetBranchStatus("*", 0);
  const std::vector<std::string> enabled_branches =
      {"event_number", "num_samples", "adc", "tot", "hamming", good_branch};
  for (const std::string& branch : enabled_branches) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }

  std::uint32_t event_number = 0;
  std::uint32_t num_samples = 0;
  std::array<std::uint32_t, kHardwareChannels * adc_calibration::kNumSamples> adc{};
  std::array<std::uint32_t, kHardwareChannels * adc_calibration::kNumSamples> tot{};
  std::array<std::uint32_t, kHardwareChannels * adc_calibration::kNumSamples> hamming{};
  std::array<Bool_t, kHardwareChannels> good{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(64LL * 1024LL * 1024LL);

  result.total_entries = tree->GetEntries();
  result.processed_entries = options.max_events < 0
                                 ? result.total_entries
                                 : std::min(result.total_entries, options.max_events);
  result.event_numbers.reserve(static_cast<std::size_t>(result.processed_entries));
  for (const std::size_t channel_index : result.channels) {
    auto& channel = channels[channel_index];
    channel.run = spec.run;
    channel.signals.reserve(static_cast<std::size_t>(result.processed_entries));
    channel.even_signals.reserve(
        static_cast<std::size_t>(result.processed_entries / 2 + 1));
    channel.odd_signals.reserve(
        static_cast<std::size_t>(result.processed_entries / 2 + 1));
    channel.pedestals.reserve(static_cast<std::size_t>(result.processed_entries));
    channel.event_waveforms.reserve(
        static_cast<std::size_t>(result.processed_entries));
  }

  for (long long entry = 0; entry < result.processed_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read entry " + std::to_string(entry) +
                               " from " + result.input_file);
    }
    const bool bad_num_samples = num_samples < adc_calibration::kNumSamples;
    bool bad_channel = false;
    bool has_tot = false;
    bool has_hamming = false;
    bool saturated = false;
    for (const std::size_t channel_index : result.channels) {
      const int hardware_channel = channels[channel_index].map.channel;
      bad_channel = bad_channel || !good[static_cast<std::size_t>(hardware_channel)];
      const std::size_t offset =
          static_cast<std::size_t>(hardware_channel * adc_calibration::kNumSamples);
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || adc[cell] >= kAdcSaturation;
      }
    }
    result.reject_num_samples += bad_num_samples;
    result.reject_bad_channel += bad_channel;
    result.reject_tot += has_tot;
    result.reject_hamming += has_hamming;
    result.reject_saturation += saturated;
    if (bad_num_samples || bad_channel || has_tot || has_hamming || saturated) {
      continue;
    }

    ++result.selected_events;
    result.event_numbers.push_back(event_number);
    for (const std::size_t channel_index : result.channels) {
      auto& channel = channels[channel_index];
      const auto* samples = adc.data() +
                            channel.map.channel * adc_calibration::kNumSamples;
      const double signal = adc_calibration::integrate_signal(
          samples, options.window_start, options.window_end,
          options.pedestal_samples);
      const double pedestal =
          adc_calibration::pedestal_mean(samples, options.pedestal_samples);
      channel.signal.add(signal);
      if ((event_number & 1U) == 0U) {
        channel.even_signal.add(signal);
        channel.even_signals.push_back(signal);
      } else {
        channel.odd_signal.add(signal);
        channel.odd_signals.push_back(signal);
      }
      channel.pedestal.add(pedestal);
      channel.signals.push_back(signal);
      channel.pedestals.push_back(pedestal);
      StoredWaveform event_waveform{};
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const double amplitude = static_cast<double>(samples[sample]) - pedestal;
        channel.waveform[static_cast<std::size_t>(sample)].add(amplitude);
        event_waveform[static_cast<std::size_t>(sample)] =
            static_cast<std::uint16_t>(samples[sample]);
      }
      channel.event_waveforms.push_back(event_waveform);
    }
  }
  if (result.selected_events == 0) {
    throw std::runtime_error("no clean ADC events selected in " + result.input_file);
  }
  std::cout << "Run " << spec.run << ", crystal " << spec.crystal << ": selected "
            << result.selected_events << "/" << result.processed_entries << " events\n";
  return result;
}

double average(const std::vector<double>& values) {
  if (values.empty()) {
    throw std::runtime_error("cannot average an empty vector");
  }
  return std::accumulate(values.begin(), values.end(), 0.0) /
         static_cast<double>(values.size());
}

double quantile(std::vector<double> values, const double probability) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const double position = probability * static_cast<double>(values.size() - 1U);
  const std::size_t lower = static_cast<std::size_t>(std::floor(position));
  const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(lower);
  return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

GaussianFitResult fit_high_energy_peak(const std::vector<double>& values,
                                       const double window_sigma,
                                       const std::string& name,
                                       const GaussianFitResult* anchor = nullptr) {
  GaussianFitResult result;
  result.entries = values.size();
  if (values.size() < 500U) {
    result.status = -2;
    return result;
  }

  double histogram_low = quantile(values, 0.001);
  double histogram_high = quantile(values, 0.999);
  if (!(histogram_high > histogram_low)) {
    result.status = -3;
    return result;
  }
  const double initial_span = histogram_high - histogram_low;
  histogram_low -= 0.02 * initial_span;
  histogram_high += 0.02 * initial_span;
  const bool anchored = anchor != nullptr;
  if (anchored) {
    if (!anchor->valid || !std::isfinite(anchor->mean) ||
        !std::isfinite(anchor->sigma) || !std::isfinite(anchor->range_low) ||
        !std::isfinite(anchor->range_high) || !(anchor->sigma > 0.0) ||
        !(anchor->range_high > anchor->range_low)) {
      result.status = -4;
      return result;
    }
    const double anchor_span = anchor->range_high - anchor->range_low;
    histogram_low =
        std::min(histogram_low, anchor->range_low - 0.02 * anchor_span);
    histogram_high =
        std::max(histogram_high, anchor->range_high + 0.02 * anchor_span);
  }
  constexpr int kFitBins = 120;
  TH1D histogram((name + "_hist").c_str(), "", kFitBins, histogram_low,
                 histogram_high);
  for (const double value : values) {
    histogram.Fill(value);
  }

  const double bin_width = histogram.GetBinWidth(1);
  result.histogram_bin_width = bin_width;
  double peak = std::numeric_limits<double>::quiet_NaN();
  double sigma_seed = std::numeric_limits<double>::quiet_NaN();
  if (anchored) {
    peak = anchor->mean;
    sigma_seed = anchor->sigma;
  } else {
    std::vector<double> contents(static_cast<std::size_t>(kFitBins), 0.0);
    for (int bin = 1; bin <= kFitBins; ++bin) {
      contents[static_cast<std::size_t>(bin - 1)] = histogram.GetBinContent(bin);
    }
    const auto smoothed = adc_calibration::smooth_gaussian_bins(contents, 2.4);
    const std::size_t peak_index =
        adc_calibration::rightmost_significant_peak(smoothed, 0.30, 5.0);
    const int peak_bin = static_cast<int>(peak_index + 1U);
    peak = histogram.GetBinCenter(peak_bin);
    const double peak_height = smoothed[peak_index];
    const double crossing_height = peak_height * std::exp(-0.5);
    double crossing = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t index = peak_index + 1U; index < smoothed.size(); ++index) {
      if (smoothed[index] > crossing_height) {
        continue;
      }
      const double previous = smoothed[index - 1U];
      const double current = smoothed[index];
      const double fraction =
          previous == current
              ? 0.0
              : (previous - crossing_height) / (previous - current);
      crossing = histogram.GetBinCenter(static_cast<int>(index)) +
                 fraction * bin_width;
      break;
    }
    const double minimum_sigma = 1.5 * bin_width;
    const double sigma_cap =
        std::min(0.12 * (histogram_high - histogram_low),
                 0.25 * std::abs(peak));
    if (!(sigma_cap > minimum_sigma)) {
      result.status = -5;
      return result;
    }
    sigma_seed =
        std::isfinite(crossing) ? crossing - peak : 0.06 * initial_span;
    sigma_seed = std::max(minimum_sigma, std::min(sigma_seed, sigma_cap));
  }
  result.peak_seed = peak;
  result.sigma_seed = sigma_seed;

  const double first_low = anchored
                               ? anchor->range_low
                               : std::max(histogram_low,
                                          peak - window_sigma * sigma_seed);
  const double first_high = anchored
                                ? anchor->range_high
                                : std::min(histogram_high,
                                           peak + window_sigma * sigma_seed);
  TF1 first((name + "_first").c_str(), "gaus", first_low, first_high);
  const int range_first_bin = histogram.FindBin(first_low + 0.01 * bin_width);
  const int range_last_bin = histogram.FindBin(first_high - 0.01 * bin_width);
  double peak_height = 0.0;
  for (int bin = range_first_bin; bin <= range_last_bin; ++bin) {
    peak_height = std::max(peak_height, histogram.GetBinContent(bin));
  }
  first.SetParameters(peak_height, peak, sigma_seed);
  first.SetParLimits(0, 0.0, 10.0 * std::max(1.0, peak_height));
  const double mean_limit_low = peak - 0.50 * sigma_seed;
  const double mean_limit_high = peak + 0.50 * sigma_seed;
  const double sigma_limit_low = 0.50 * sigma_seed;
  const double sigma_limit_high = 1.50 * sigma_seed;
  first.SetParLimits(1, mean_limit_low, mean_limit_high);
  first.SetParLimits(2, sigma_limit_low, sigma_limit_high);
  // ROOT requires option B for limits on parameters of predefined functions
  // such as "gaus". Without it, broad low-energy populations can pull the
  // fitted width outside the intended high-Q peak constraints.
  const TFitResultPtr first_fit = histogram.Fit(&first, "LBQ0SNR");
  result.status =
      first_fit.Get() == nullptr ? -5 : static_cast<int>(first_fit);
  if (first_fit.Get() == nullptr) {
    return result;
  }

  result.covariance_status = first_fit->CovMatrixStatus();
  result.amplitude = first.GetParameter(0);
  result.mean = first.GetParameter(1);
  result.mean_error = first.GetParError(1);
  result.sigma = std::abs(first.GetParameter(2));
  result.sigma_error = first.GetParError(2);
  result.range_low = first_low;
  result.range_high = first_high;
  result.mean_at_limit =
      std::abs(result.mean - mean_limit_low) <= 0.02 * sigma_seed ||
      std::abs(result.mean - mean_limit_high) <= 0.02 * sigma_seed;
  result.sigma_at_limit =
      std::abs(result.sigma - sigma_limit_low) <= 0.02 * sigma_seed ||
      std::abs(result.sigma - sigma_limit_high) <= 0.02 * sigma_seed;
  result.chi2_ndf =
      first.GetNDF() > 0
          ? first.GetChisquare() / first.GetNDF()
          : std::numeric_limits<double>::quiet_NaN();
  result.entries_in_range = static_cast<std::uint64_t>(
      std::llround(histogram.Integral(range_first_bin, range_last_bin)));
  const bool finite =
      std::isfinite(result.amplitude) && std::isfinite(result.mean) &&
      std::isfinite(result.mean_error) && std::isfinite(result.sigma) &&
      std::isfinite(result.sigma_error);
  const double limit_tolerance = 1.0e-6 * std::max(1.0, sigma_seed);
  const bool limits_preserved =
      result.mean >= mean_limit_low - limit_tolerance &&
      result.mean <= mean_limit_high + limit_tolerance &&
      result.sigma >= sigma_limit_low - limit_tolerance &&
      result.sigma <= sigma_limit_high + limit_tolerance;
  result.valid =
      result.status == 0 && result.covariance_status >= 2 && finite &&
      result.entries_in_range >= 100U && result.amplitude > 0.0 &&
      result.mean > 0.0 && result.sigma >= 0.5 * bin_width &&
      result.mean_error > 0.0 && result.mean_error / result.mean < 0.02 &&
      result.mean - first_low >= 0.25 * result.sigma &&
      first_high - result.mean >= 0.25 * result.sigma && limits_preserved;
  return result;
}

bool fit_chi2_warning(const GaussianFitResult& fit) {
  return fit.valid && std::isfinite(fit.chi2_ndf) && fit.chi2_ndf > 5.0;
}

bool fit_resolution_warning(const GaussianFitResult& fit) {
  return fit.valid && fit.mean > 0.0 && fit.sigma / fit.mean > 0.30;
}

bool fit_quality_warning(const GaussianFitResult& fit) {
  return fit.valid &&
         (fit.mean_at_limit || fit.sigma_at_limit || fit_chi2_warning(fit) ||
          fit_resolution_warning(fit));
}

const char* fit_performance_label(const GaussianFitResult& fit) {
  if (!fit.valid) {
    return "invalid";
  }
  return fit_quality_warning(fit) ? "provisional" : "recommended";
}

void derive_calibration(const Options& options,
                        std::vector<ChannelData>& channels,
                        std::vector<RunResult>& runs,
                        double& global_mean,
                        double& global_even_mean,
                        double& global_odd_mean) {
  std::vector<double> all_means;
  std::vector<double> all_even_means;
  std::vector<double> all_odd_means;
  for (auto& run : runs) {
    std::vector<double> means;
    std::vector<double> even_means;
    std::vector<double> odd_means;
    for (const std::size_t index : run.channels) {
      auto& channel = channels[index];
      const std::string fit_name =
          "fit_run" + std::to_string(run.spec.run) + "_crystal" +
          std::to_string(run.spec.crystal) + "_sipm" +
          std::to_string(channel.map.sipm);
      channel.fit = fit_high_energy_peak(
          channel.signals, options.fit_window_sigma, fit_name + "_all");
      // Refit both event halves inside the production fit's peak and range.
      // This tests gain closure without allowing a broad/multimodal spectrum
      // to switch to a different physical peak in one subset.
      channel.even_fit = fit_high_energy_peak(
          channel.even_signals, options.fit_window_sigma, fit_name + "_even",
          channel.fit.valid ? &channel.fit : nullptr);
      channel.odd_fit = fit_high_energy_peak(
          channel.odd_signals, options.fit_window_sigma, fit_name + "_odd",
          channel.fit.valid ? &channel.fit : nullptr);
      channel.calibratable = channel.fit.valid;
      channel.validation_available =
          channel.calibratable && !fit_quality_warning(channel.fit) &&
          channel.even_fit.valid && !fit_quality_warning(channel.even_fit) &&
          channel.odd_fit.valid && !fit_quality_warning(channel.odd_fit);
      if (channel.calibratable) {
        means.push_back(channel.fit.mean);
        all_means.push_back(channel.fit.mean);
      } else {
        std::cerr << "warning: non-calibratable channel: run " << channel.run
                  << ", crystal " << channel.map.crystal << ", SiPM "
                  << channel.map.sipm << ", hardware channel "
                  << channel.map.channel << ", arithmetic mean Q="
                  << channel.signal.mean() << ", fit status=" << channel.fit.status
                  << ", fit mean=" << channel.fit.mean
                  << '\n';
      }
      if (channel.validation_available) {
        even_means.push_back(channel.even_fit.mean);
        odd_means.push_back(channel.odd_fit.mean);
        all_even_means.push_back(channel.even_fit.mean);
        all_odd_means.push_back(channel.odd_fit.mean);
      }
    }
    if (means.empty()) {
      throw std::runtime_error("no calibratable channels in crystal " +
                               std::to_string(run.spec.crystal));
    }
    run.crystal_mean = average(means);
    run.even_crystal_mean =
        even_means.empty() ? std::numeric_limits<double>::quiet_NaN()
                           : average(even_means);
    run.odd_crystal_mean =
        odd_means.empty() ? std::numeric_limits<double>::quiet_NaN()
                          : average(odd_means);
  }
  global_mean = average(all_means);
  global_even_mean =
      all_even_means.empty() ? std::numeric_limits<double>::quiet_NaN()
                             : average(all_even_means);
  global_odd_mean =
      all_odd_means.empty() ? std::numeric_limits<double>::quiet_NaN()
                            : average(all_odd_means);

  // Keep the factorization explicit: the local term equalizes SiPMs within a
  // crystal, while the run term puts crystals recorded in different runs on
  // the detector-wide target.  Their product is global_mean/channel_mean.
  for (auto& run : runs) {
    run.run_scale = global_mean / run.crystal_mean;
    for (const std::size_t index : run.channels) {
      auto& channel = channels[index];
      channel.crystal_mean = run.crystal_mean;
      const double missing = std::numeric_limits<double>::quiet_NaN();
      if (channel.calibratable) {
        const auto parts = adc_calibration::coefficient_parts(
            channel.fit.mean, run.crystal_mean, global_mean);
        channel.local_coefficient = parts.local;
        channel.run_scale = parts.run_scale;
        channel.coefficient = parts.total;
      } else {
        channel.local_coefficient = missing;
        channel.run_scale = run.run_scale;
        channel.coefficient = missing;
      }
      if (channel.validation_available) {
        channel.even_coefficient = global_even_mean / channel.even_fit.mean;
        channel.odd_calibrated_mean =
            channel.odd_fit.mean * channel.even_coefficient;
        channel.heldout_residual =
            channel.odd_calibrated_mean / global_odd_mean - 1.0;
        const double even_local = run.even_crystal_mean / channel.even_fit.mean;
        channel.heldout_local_residual =
            channel.odd_fit.mean * even_local / run.odd_crystal_mean - 1.0;
      } else {
        channel.even_coefficient = missing;
        channel.odd_calibrated_mean = missing;
        channel.heldout_residual = missing;
        channel.heldout_local_residual = missing;
      }

      double full_integral = 0.0;
      double largest = -std::numeric_limits<double>::infinity();
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const double value = channel.waveform[static_cast<std::size_t>(sample)].mean();
        if (sample >= options.window_start) {
          full_integral += value;
        }
        if (value > largest) {
          largest = value;
          channel.peak_sample = sample;
        }
      }
      channel.window_fraction =
          channel.calibratable && full_integral != 0.0
              ? channel.signal.mean() / full_integral
              : std::numeric_limits<double>::quiet_NaN();
    }
  }
}

void write_csv_outputs(const Options& options,
                       const std::vector<ChannelData>& channels,
                       const std::vector<RunResult>& runs,
                       const double global_mean,
                       const double global_even_mean,
                       const double global_odd_mean) {
  std::ofstream calibration(join_path({options.output, "calibration.csv"}));
  calibration
      << "run,crystal,sipm,channel,FPGA,ASIC,Connector,calibratable,"
         "coefficient_recommended,validation_available,fit_quality_warning,n_events,"
         "arithmetic_mean_raw,arithmetic_rms_raw,arithmetic_sem_raw,"
         "fit_valid,fit_status,fit_covariance_status,fit_mean_at_limit,"
         "fit_sigma_at_limit,"
         "fit_entries_in_range,"
         "fit_peak_seed,fit_sigma_seed,fit_mean,fit_mean_error,fit_sigma,"
         "fit_sigma_error,fit_chi2_ndf,fit_range_low,fit_range_high,"
         "pedestal_mean,pedestal_rms,crystal_fit_mean,global_fit_target,"
         "local_coefficient,crystal_run_scale,calibration_coefficient,"
         "arithmetic_mean_calibrated,fit_mean_calibrated,"
         "even_arithmetic_mean,odd_arithmetic_mean,"
         "even_fit_valid,even_fit_quality_warning,even_fit_status,"
         "even_fit_covariance_status,"
         "even_fit_mean_at_limit,even_fit_sigma_at_limit,"
         "even_fit_entries_in_range,even_fit_peak_seed,even_fit_sigma_seed,"
         "even_fit_mean,even_fit_mean_error,even_fit_sigma,even_fit_sigma_error,"
         "even_fit_chi2_ndf,even_fit_range_low,even_fit_range_high,"
         "odd_fit_valid,odd_fit_quality_warning,odd_fit_status,"
         "odd_fit_covariance_status,"
         "odd_fit_mean_at_limit,odd_fit_sigma_at_limit,"
         "odd_fit_entries_in_range,odd_fit_peak_seed,odd_fit_sigma_seed,"
         "odd_fit_mean,odd_fit_mean_error,odd_fit_sigma,odd_fit_sigma_error,"
         "odd_fit_chi2_ndf,odd_fit_range_low,odd_fit_range_high,"
         "even_fit_coefficient,odd_fit_calibrated_mean,"
         "odd_global_fit_target,heldout_residual,heldout_local_residual,"
         "window_fraction,waveform_peak_sample\n";
  calibration << std::setprecision(12);
  for (const auto& channel : channels) {
    const double missing = std::numeric_limits<double>::quiet_NaN();
    calibration << channel.run << ',' << channel.map.crystal << ',' << channel.map.sipm
                << ',' << channel.map.channel << ',' << channel.map.fpga << ','
                << channel.map.asic << ',' << channel.map.connector << ','
                << static_cast<int>(channel.calibratable) << ','
                << static_cast<int>(channel.calibratable &&
                                    !fit_quality_warning(channel.fit))
                << ','
                << static_cast<int>(channel.validation_available) << ','
                << static_cast<int>(fit_quality_warning(channel.fit)) << ','
                << channel.signal.count << ',' << channel.signal.mean() << ','
                << channel.signal.rms() << ',' << channel.signal.sem() << ','
                << static_cast<int>(channel.fit.valid) << ','
                << channel.fit.status << ',' << channel.fit.covariance_status << ','
                << static_cast<int>(channel.fit.mean_at_limit) << ','
                << static_cast<int>(channel.fit.sigma_at_limit) << ','
                << channel.fit.entries_in_range << ',' << channel.fit.peak_seed << ','
                << channel.fit.sigma_seed << ',' << channel.fit.mean << ','
                << channel.fit.mean_error << ',' << channel.fit.sigma << ','
                << channel.fit.sigma_error << ',' << channel.fit.chi2_ndf << ','
                << channel.fit.range_low << ',' << channel.fit.range_high << ','
                << channel.pedestal.mean() << ',' << channel.pedestal.rms() << ','
                << channel.crystal_mean << ',' << global_mean << ','
                << channel.local_coefficient << ',' << channel.run_scale << ','
                << channel.coefficient << ','
                << (channel.calibratable
                        ? channel.signal.mean() * channel.coefficient
                        : missing)
                << ','
                << (channel.calibratable
                        ? channel.fit.mean * channel.coefficient
                        : missing)
                << ','
                << channel.even_signal.mean() << ',' << channel.odd_signal.mean() << ','
                << static_cast<int>(channel.even_fit.valid) << ','
                << static_cast<int>(fit_quality_warning(channel.even_fit)) << ','
                << channel.even_fit.status << ','
                << channel.even_fit.covariance_status << ','
                << static_cast<int>(channel.even_fit.mean_at_limit) << ','
                << static_cast<int>(channel.even_fit.sigma_at_limit) << ','
                << channel.even_fit.entries_in_range << ','
                << channel.even_fit.peak_seed << ',' << channel.even_fit.sigma_seed << ','
                << channel.even_fit.mean << ',' << channel.even_fit.mean_error << ','
                << channel.even_fit.sigma << ',' << channel.even_fit.sigma_error << ','
                << channel.even_fit.chi2_ndf << ',' << channel.even_fit.range_low << ','
                << channel.even_fit.range_high << ','
                << static_cast<int>(channel.odd_fit.valid) << ','
                << static_cast<int>(fit_quality_warning(channel.odd_fit)) << ','
                << channel.odd_fit.status << ','
                << channel.odd_fit.covariance_status << ','
                << static_cast<int>(channel.odd_fit.mean_at_limit) << ','
                << static_cast<int>(channel.odd_fit.sigma_at_limit) << ','
                << channel.odd_fit.entries_in_range << ','
                << channel.odd_fit.peak_seed << ',' << channel.odd_fit.sigma_seed << ','
                << channel.odd_fit.mean << ',' << channel.odd_fit.mean_error << ','
                << channel.odd_fit.sigma << ',' << channel.odd_fit.sigma_error << ','
                << channel.odd_fit.chi2_ndf << ',' << channel.odd_fit.range_low << ','
                << channel.odd_fit.range_high << ','
                << channel.even_coefficient << ',' << channel.odd_calibrated_mean << ','
                << global_odd_mean << ',' << channel.heldout_residual << ','
                << channel.heldout_local_residual << ',' << channel.window_fraction << ','
                << channel.peak_sample << '\n';
  }

  // Compact, stable interface for downstream channel selection. The dense
  // detector_channel is crystal * 16 + SiPM; hardware_channel remains the
  // sparse ADC-array index from the mapping CSV.
  std::vector<const ChannelData*> ordered_channels;
  ordered_channels.reserve(channels.size());
  for (const auto& channel : channels) {
    ordered_channels.push_back(&channel);
  }
  std::sort(ordered_channels.begin(), ordered_channels.end(),
            [](const ChannelData* lhs, const ChannelData* rhs) {
              return std::tie(lhs->map.crystal, lhs->map.sipm,
                              lhs->map.channel) <
                     std::tie(rhs->map.crystal, rhs->map.sipm,
                              rhs->map.channel);
            });
  std::ofstream channel_calibration(
      join_path({options.output, "channel_calibration.csv"}));
  channel_calibration
      << "detector_channel,crystal,sipm,hardware_channel,fpga,asic,connector,"
         "run,calibration_coefficient,fit_sigma_over_mean,fit_performance,"
         "fit_valid,coefficient_recommended,n_events,fit_mean,fit_sigma,"
         "fit_chi2_ndf,warn_mean_at_limit,warn_sigma_at_limit,"
         "warn_chi2_ndf,warn_resolution\n";
  channel_calibration << std::setprecision(12);
  for (const ChannelData* channel : ordered_channels) {
    const double missing = std::numeric_limits<double>::quiet_NaN();
    const bool calibratable = channel->fit.valid;
    const bool recommended = calibratable && !fit_quality_warning(channel->fit);
    const double resolution =
        calibratable ? channel->fit.sigma / channel->fit.mean : missing;
    const int detector_channel =
        channel->map.crystal * kSipmsPerCrystal + channel->map.sipm;
    channel_calibration
        << detector_channel << ',' << channel->map.crystal << ','
        << channel->map.sipm << ',' << channel->map.channel << ','
        << channel->map.fpga << ',' << channel->map.asic << ','
        << channel->map.connector << ',' << channel->run << ','
        << (calibratable ? channel->coefficient : missing) << ','
        << resolution << ',' << fit_performance_label(channel->fit) << ','
        << static_cast<int>(calibratable) << ','
        << static_cast<int>(recommended) << ',' << channel->signal.count << ','
        << channel->fit.mean << ',' << channel->fit.sigma << ','
        << channel->fit.chi2_ndf << ','
        << static_cast<int>(calibratable && channel->fit.mean_at_limit) << ','
        << static_cast<int>(calibratable && channel->fit.sigma_at_limit) << ','
        << static_cast<int>(fit_chi2_warning(channel->fit)) << ','
        << static_cast<int>(fit_resolution_warning(channel->fit)) << '\n';
  }

  std::ofstream run_summary(join_path({options.output, "run_summary.csv"}));
  run_summary
      << "run,crystal,input_file,total_entries,processed_entries,selected_events,"
         "selected_fraction,reject_num_samples,reject_bad_channel,reject_tot,"
         "reject_hamming,reject_saturation,crystal_fit_mean,crystal_run_scale\n";
  run_summary << std::setprecision(12);
  for (const auto& run : runs) {
    run_summary << run.spec.run << ',' << run.spec.crystal << ',' << run.input_file << ','
                << run.total_entries << ',' << run.processed_entries << ','
                << run.selected_events << ','
                << static_cast<double>(run.selected_events) /
                       static_cast<double>(run.processed_entries)
                << ',' << run.reject_num_samples << ',' << run.reject_bad_channel << ','
                << run.reject_tot << ',' << run.reject_hamming << ','
                << run.reject_saturation << ',' << run.crystal_mean << ','
                << run.run_scale << '\n';
  }

  std::vector<double> coefficients;
  std::vector<double> heldout;
  std::vector<double> local_heldout;
  std::vector<double> fractions;
  std::vector<std::string> invalid_channels;
  std::size_t fit_quality_warnings = 0;
  std::size_t recommended_coefficients = 0;
  std::size_t validation_channels = 0;
  for (const auto& channel : channels) {
    if (channel.calibratable) {
      coefficients.push_back(channel.coefficient);
      fit_quality_warnings += fit_quality_warning(channel.fit);
      recommended_coefficients += !fit_quality_warning(channel.fit);
    } else {
      const std::string reason =
          std::isfinite(channel.fit.mean) && channel.fit.mean <= 0.0
              ? "non-positive fitted response"
              : "invalid Gaussian fit";
      invalid_channels.push_back("crystal " + std::to_string(channel.map.crystal) +
                                 " SiPM " + std::to_string(channel.map.sipm) +
                                 " channel " + std::to_string(channel.map.channel) +
                                 " reason " + reason +
                                 " arithmetic mean " +
                                 std::to_string(channel.signal.mean()) +
                                 " ROOT fit status " +
                                 std::to_string(channel.fit.status) +
                                 " fit mean " + std::to_string(channel.fit.mean));
    }
    if (channel.validation_available) {
      ++validation_channels;
      heldout.push_back(channel.heldout_residual);
      local_heldout.push_back(channel.heldout_local_residual);
    }
    if (std::isfinite(channel.window_fraction)) {
      fractions.push_back(channel.window_fraction);
    }
  }
  const auto coefficient_range = std::minmax_element(coefficients.begin(), coefficients.end());
  const auto fraction_range = std::minmax_element(fractions.begin(), fractions.end());
  const double heldout_rms =
      heldout.empty()
          ? std::numeric_limits<double>::quiet_NaN()
          : std::sqrt(std::inner_product(heldout.begin(), heldout.end(),
                                         heldout.begin(), 0.0) /
                      heldout.size());
  const double local_heldout_rms =
      local_heldout.empty()
          ? std::numeric_limits<double>::quiet_NaN()
          : std::sqrt(std::inner_product(local_heldout.begin(), local_heldout.end(),
                                         local_heldout.begin(), 0.0) /
                      local_heldout.size());

  std::ofstream summary(join_path({options.output, "summary.txt"}));
  summary << std::setprecision(8)
          << "ADC cross-calibration summary\n"
          << "mapping: " << options.mapping << '\n'
          << "run map: " << options.run_map << '\n'
          << "input template: " << options.input_template << '\n'
          << "tree: " << options.tree << '\n'
          << "integration window: [" << options.window_start << ','
          << options.window_end << "] inclusive ("
          << options.window_end - options.window_start + 1 << " samples)\n"
          << "pedestal: mean of ADC samples 0-"
          << options.pedestal_samples - 1
          << ", subtracted once per integrated sample\n"
          << "response estimator: rightmost significant high-Q peak; single "
             "fixed Gaussian fit with half-range "
          << options.fit_window_sigma << " sigma\n"
          << "quality: common 16-channel mask; good flag, ToT=0, hamming=0, "
             "ADC<1023 for all 20 samples\n"
          << "compact per-channel constants: channel_calibration.csv\n"
          << "global Gaussian-fit target: " << global_mean << '\n'
          << "global even-event Gaussian-fit target: " << global_even_mean << '\n'
          << "global odd-event Gaussian-fit target: " << global_odd_mean << '\n'
          << "calibratable channels: " << coefficients.size() << '/' << channels.size()
          << '\n'
          << "recommended coefficients (valid fit without warning): "
          << recommended_coefficients << '/' << coefficients.size() << '\n'
          << "fit quality warnings (parameter at bound, chi2/ndf>5, or "
             "sigma/mean>0.30): "
          << fit_quality_warnings << '\n'
          << "coefficient range: [" << *coefficient_range.first << ", "
          << *coefficient_range.second << "]\n"
          << "window/full-recorded-integral median: " << quantile(fractions, 0.5)
          << " (range " << *fraction_range.first << " to " << *fraction_range.second
          << ")\n"
          << "held-out validation channels: " << validation_channels << '/'
          << coefficients.size() << '\n'
          << "held-out global residual RMS: " << heldout_rms << '\n'
          << "held-out within-crystal residual RMS: " << local_heldout_rms << '\n';
  for (const auto& invalid : invalid_channels) {
    summary << "non-calibratable: " << invalid << '\n';
  }
}

void write_root_trees(TFile& output,
                      const std::vector<ChannelData>& channels,
                      const std::vector<RunResult>& runs,
                      const double global_mean,
                      const double global_odd_mean) {
  output.cd();
  TTree calibration("calibration", "ADC cross-calibration constants");
  Int_t run = 0, crystal = 0, sipm = 0, channel_number = 0;
  Int_t fit_status = 0, fit_covariance_status = 0;
  Int_t even_fit_status = 0, odd_fit_status = 0;
  Int_t even_fit_covariance_status = 0, odd_fit_covariance_status = 0;
  Bool_t calibratable = false, coefficient_recommended = false;
  Bool_t validation_available = false, fit_valid = false;
  Bool_t fit_warning = false, fit_mean_at_limit = false;
  Bool_t fit_sigma_at_limit = false;
  Bool_t even_fit_valid = false, odd_fit_valid = false;
  Bool_t even_fit_warning = false, odd_fit_warning = false;
  Bool_t even_fit_mean_at_limit = false, odd_fit_mean_at_limit = false;
  Bool_t even_fit_sigma_at_limit = false, odd_fit_sigma_at_limit = false;
  ULong64_t n_events = 0, fit_entries_in_range = 0;
  ULong64_t even_fit_entries_in_range = 0, odd_fit_entries_in_range = 0;
  Double_t arithmetic_mean_raw = 0.0, arithmetic_rms_raw = 0.0;
  Double_t arithmetic_sem_raw = 0.0, fit_peak_seed = 0.0;
  Double_t fit_sigma_seed = 0.0, fit_mean = 0.0, fit_mean_error = 0.0;
  Double_t fit_sigma = 0.0, fit_sigma_error = 0.0, fit_chi2_ndf = 0.0;
  Double_t fit_range_low = 0.0, fit_range_high = 0.0;
  Double_t pedestal_mean = 0.0, pedestal_rms = 0.0, crystal_fit_mean = 0.0;
  Double_t global_target = global_mean, local_coefficient = 0.0;
  Double_t crystal_run_scale = 0.0, coefficient = 0.0;
  Double_t arithmetic_mean_calibrated = 0.0, fit_mean_calibrated = 0.0;
  Double_t even_arithmetic_mean = 0.0, odd_arithmetic_mean = 0.0;
  Double_t even_fit_peak_seed = 0.0, even_fit_sigma_seed = 0.0;
  Double_t even_fit_mean = 0.0, even_fit_mean_error = 0.0;
  Double_t even_fit_sigma = 0.0, even_fit_sigma_error = 0.0;
  Double_t even_fit_chi2_ndf = 0.0, even_fit_range_low = 0.0;
  Double_t even_fit_range_high = 0.0;
  Double_t odd_fit_peak_seed = 0.0, odd_fit_sigma_seed = 0.0;
  Double_t odd_fit_mean = 0.0, odd_fit_mean_error = 0.0;
  Double_t odd_fit_sigma = 0.0, odd_fit_sigma_error = 0.0;
  Double_t odd_fit_chi2_ndf = 0.0, odd_fit_range_low = 0.0;
  Double_t odd_fit_range_high = 0.0;
  Double_t even_coefficient = 0.0, odd_fit_calibrated_mean = 0.0;
  Double_t odd_global_target = global_odd_mean;
  Double_t heldout_residual = 0.0, heldout_local_residual = 0.0;
  Double_t window_fraction = 0.0;
  Int_t waveform_peak_sample = 0;
  calibration.Branch("run", &run, "run/I");
  calibration.Branch("crystal", &crystal, "crystal/I");
  calibration.Branch("sipm", &sipm, "sipm/I");
  calibration.Branch("channel", &channel_number, "channel/I");
  calibration.Branch("calibratable", &calibratable, "calibratable/O");
  calibration.Branch("coefficient_recommended", &coefficient_recommended,
                     "coefficient_recommended/O");
  calibration.Branch("validation_available", &validation_available,
                     "validation_available/O");
  calibration.Branch("fit_quality_warning", &fit_warning,
                     "fit_quality_warning/O");
  calibration.Branch("n_events", &n_events, "n_events/l");
  calibration.Branch("arithmetic_mean_raw", &arithmetic_mean_raw,
                     "arithmetic_mean_raw/D");
  calibration.Branch("arithmetic_rms_raw", &arithmetic_rms_raw,
                     "arithmetic_rms_raw/D");
  calibration.Branch("arithmetic_sem_raw", &arithmetic_sem_raw,
                     "arithmetic_sem_raw/D");
  calibration.Branch("fit_valid", &fit_valid, "fit_valid/O");
  calibration.Branch("fit_status", &fit_status, "fit_status/I");
  calibration.Branch("fit_covariance_status", &fit_covariance_status,
                     "fit_covariance_status/I");
  calibration.Branch("fit_mean_at_limit", &fit_mean_at_limit,
                     "fit_mean_at_limit/O");
  calibration.Branch("fit_sigma_at_limit", &fit_sigma_at_limit,
                     "fit_sigma_at_limit/O");
  calibration.Branch("fit_entries_in_range", &fit_entries_in_range,
                     "fit_entries_in_range/l");
  calibration.Branch("fit_peak_seed", &fit_peak_seed, "fit_peak_seed/D");
  calibration.Branch("fit_sigma_seed", &fit_sigma_seed, "fit_sigma_seed/D");
  calibration.Branch("fit_mean", &fit_mean, "fit_mean/D");
  calibration.Branch("fit_mean_error", &fit_mean_error, "fit_mean_error/D");
  calibration.Branch("fit_sigma", &fit_sigma, "fit_sigma/D");
  calibration.Branch("fit_sigma_error", &fit_sigma_error, "fit_sigma_error/D");
  calibration.Branch("fit_chi2_ndf", &fit_chi2_ndf, "fit_chi2_ndf/D");
  calibration.Branch("fit_range_low", &fit_range_low, "fit_range_low/D");
  calibration.Branch("fit_range_high", &fit_range_high, "fit_range_high/D");
  calibration.Branch("pedestal_mean", &pedestal_mean, "pedestal_mean/D");
  calibration.Branch("pedestal_rms", &pedestal_rms, "pedestal_rms/D");
  calibration.Branch("crystal_fit_mean", &crystal_fit_mean,
                     "crystal_fit_mean/D");
  calibration.Branch("global_fit_target", &global_target, "global_fit_target/D");
  calibration.Branch("local_coefficient", &local_coefficient,
                     "local_coefficient/D");
  calibration.Branch("crystal_run_scale", &crystal_run_scale,
                     "crystal_run_scale/D");
  calibration.Branch("calibration_coefficient", &coefficient,
                     "calibration_coefficient/D");
  calibration.Branch("arithmetic_mean_calibrated", &arithmetic_mean_calibrated,
                     "arithmetic_mean_calibrated/D");
  calibration.Branch("fit_mean_calibrated", &fit_mean_calibrated,
                     "fit_mean_calibrated/D");
  calibration.Branch("even_arithmetic_mean", &even_arithmetic_mean,
                     "even_arithmetic_mean/D");
  calibration.Branch("odd_arithmetic_mean", &odd_arithmetic_mean,
                     "odd_arithmetic_mean/D");
  calibration.Branch("even_fit_valid", &even_fit_valid, "even_fit_valid/O");
  calibration.Branch("even_fit_quality_warning", &even_fit_warning,
                     "even_fit_quality_warning/O");
  calibration.Branch("even_fit_status", &even_fit_status, "even_fit_status/I");
  calibration.Branch("even_fit_covariance_status", &even_fit_covariance_status,
                     "even_fit_covariance_status/I");
  calibration.Branch("even_fit_mean_at_limit", &even_fit_mean_at_limit,
                     "even_fit_mean_at_limit/O");
  calibration.Branch("even_fit_sigma_at_limit", &even_fit_sigma_at_limit,
                     "even_fit_sigma_at_limit/O");
  calibration.Branch("even_fit_entries_in_range", &even_fit_entries_in_range,
                     "even_fit_entries_in_range/l");
  calibration.Branch("even_fit_peak_seed", &even_fit_peak_seed,
                     "even_fit_peak_seed/D");
  calibration.Branch("even_fit_sigma_seed", &even_fit_sigma_seed,
                     "even_fit_sigma_seed/D");
  calibration.Branch("even_fit_mean", &even_fit_mean, "even_fit_mean/D");
  calibration.Branch("even_fit_mean_error", &even_fit_mean_error,
                     "even_fit_mean_error/D");
  calibration.Branch("even_fit_sigma", &even_fit_sigma, "even_fit_sigma/D");
  calibration.Branch("even_fit_sigma_error", &even_fit_sigma_error,
                     "even_fit_sigma_error/D");
  calibration.Branch("even_fit_chi2_ndf", &even_fit_chi2_ndf,
                     "even_fit_chi2_ndf/D");
  calibration.Branch("even_fit_range_low", &even_fit_range_low,
                     "even_fit_range_low/D");
  calibration.Branch("even_fit_range_high", &even_fit_range_high,
                     "even_fit_range_high/D");
  calibration.Branch("odd_fit_valid", &odd_fit_valid, "odd_fit_valid/O");
  calibration.Branch("odd_fit_quality_warning", &odd_fit_warning,
                     "odd_fit_quality_warning/O");
  calibration.Branch("odd_fit_status", &odd_fit_status, "odd_fit_status/I");
  calibration.Branch("odd_fit_covariance_status", &odd_fit_covariance_status,
                     "odd_fit_covariance_status/I");
  calibration.Branch("odd_fit_mean_at_limit", &odd_fit_mean_at_limit,
                     "odd_fit_mean_at_limit/O");
  calibration.Branch("odd_fit_sigma_at_limit", &odd_fit_sigma_at_limit,
                     "odd_fit_sigma_at_limit/O");
  calibration.Branch("odd_fit_entries_in_range", &odd_fit_entries_in_range,
                     "odd_fit_entries_in_range/l");
  calibration.Branch("odd_fit_peak_seed", &odd_fit_peak_seed,
                     "odd_fit_peak_seed/D");
  calibration.Branch("odd_fit_sigma_seed", &odd_fit_sigma_seed,
                     "odd_fit_sigma_seed/D");
  calibration.Branch("odd_fit_mean", &odd_fit_mean, "odd_fit_mean/D");
  calibration.Branch("odd_fit_mean_error", &odd_fit_mean_error,
                     "odd_fit_mean_error/D");
  calibration.Branch("odd_fit_sigma", &odd_fit_sigma, "odd_fit_sigma/D");
  calibration.Branch("odd_fit_sigma_error", &odd_fit_sigma_error,
                     "odd_fit_sigma_error/D");
  calibration.Branch("odd_fit_chi2_ndf", &odd_fit_chi2_ndf,
                     "odd_fit_chi2_ndf/D");
  calibration.Branch("odd_fit_range_low", &odd_fit_range_low,
                     "odd_fit_range_low/D");
  calibration.Branch("odd_fit_range_high", &odd_fit_range_high,
                     "odd_fit_range_high/D");
  calibration.Branch("even_fit_coefficient", &even_coefficient,
                     "even_fit_coefficient/D");
  calibration.Branch("odd_fit_calibrated_mean", &odd_fit_calibrated_mean,
                     "odd_fit_calibrated_mean/D");
  calibration.Branch("odd_global_fit_target", &odd_global_target,
                     "odd_global_fit_target/D");
  calibration.Branch("heldout_residual", &heldout_residual, "heldout_residual/D");
  calibration.Branch("heldout_local_residual", &heldout_local_residual,
                     "heldout_local_residual/D");
  calibration.Branch("window_fraction", &window_fraction, "window_fraction/D");
  calibration.Branch("waveform_peak_sample", &waveform_peak_sample,
                     "waveform_peak_sample/I");
  for (const auto& data : channels) {
    run = data.run;
    crystal = data.map.crystal;
    sipm = data.map.sipm;
    channel_number = data.map.channel;
    calibratable = data.calibratable;
    coefficient_recommended =
        data.calibratable && !fit_quality_warning(data.fit);
    validation_available = data.validation_available;
    fit_valid = data.fit.valid;
    fit_warning = fit_quality_warning(data.fit);
    n_events = data.signal.count;
    arithmetic_mean_raw = data.signal.mean();
    arithmetic_rms_raw = data.signal.rms();
    arithmetic_sem_raw = data.signal.sem();
    fit_status = data.fit.status;
    fit_covariance_status = data.fit.covariance_status;
    fit_mean_at_limit = data.fit.mean_at_limit;
    fit_sigma_at_limit = data.fit.sigma_at_limit;
    fit_entries_in_range = data.fit.entries_in_range;
    fit_peak_seed = data.fit.peak_seed;
    fit_sigma_seed = data.fit.sigma_seed;
    fit_mean = data.fit.mean;
    fit_mean_error = data.fit.mean_error;
    fit_sigma = data.fit.sigma;
    fit_sigma_error = data.fit.sigma_error;
    fit_chi2_ndf = data.fit.chi2_ndf;
    fit_range_low = data.fit.range_low;
    fit_range_high = data.fit.range_high;
    pedestal_mean = data.pedestal.mean();
    pedestal_rms = data.pedestal.rms();
    crystal_fit_mean = data.crystal_mean;
    local_coefficient = data.local_coefficient;
    crystal_run_scale = data.run_scale;
    coefficient = data.coefficient;
    arithmetic_mean_calibrated =
        data.calibratable
            ? data.signal.mean() * data.coefficient
            : std::numeric_limits<double>::quiet_NaN();
    fit_mean_calibrated =
        data.calibratable
            ? data.fit.mean * data.coefficient
            : std::numeric_limits<double>::quiet_NaN();
    even_arithmetic_mean = data.even_signal.mean();
    odd_arithmetic_mean = data.odd_signal.mean();
    even_fit_valid = data.even_fit.valid;
    even_fit_warning = fit_quality_warning(data.even_fit);
    even_fit_status = data.even_fit.status;
    even_fit_covariance_status = data.even_fit.covariance_status;
    even_fit_mean_at_limit = data.even_fit.mean_at_limit;
    even_fit_sigma_at_limit = data.even_fit.sigma_at_limit;
    even_fit_entries_in_range = data.even_fit.entries_in_range;
    even_fit_peak_seed = data.even_fit.peak_seed;
    even_fit_sigma_seed = data.even_fit.sigma_seed;
    even_fit_mean = data.even_fit.mean;
    even_fit_mean_error = data.even_fit.mean_error;
    even_fit_sigma = data.even_fit.sigma;
    even_fit_sigma_error = data.even_fit.sigma_error;
    even_fit_chi2_ndf = data.even_fit.chi2_ndf;
    even_fit_range_low = data.even_fit.range_low;
    even_fit_range_high = data.even_fit.range_high;
    odd_fit_valid = data.odd_fit.valid;
    odd_fit_warning = fit_quality_warning(data.odd_fit);
    odd_fit_status = data.odd_fit.status;
    odd_fit_covariance_status = data.odd_fit.covariance_status;
    odd_fit_mean_at_limit = data.odd_fit.mean_at_limit;
    odd_fit_sigma_at_limit = data.odd_fit.sigma_at_limit;
    odd_fit_entries_in_range = data.odd_fit.entries_in_range;
    odd_fit_peak_seed = data.odd_fit.peak_seed;
    odd_fit_sigma_seed = data.odd_fit.sigma_seed;
    odd_fit_mean = data.odd_fit.mean;
    odd_fit_mean_error = data.odd_fit.mean_error;
    odd_fit_sigma = data.odd_fit.sigma;
    odd_fit_sigma_error = data.odd_fit.sigma_error;
    odd_fit_chi2_ndf = data.odd_fit.chi2_ndf;
    odd_fit_range_low = data.odd_fit.range_low;
    odd_fit_range_high = data.odd_fit.range_high;
    even_coefficient = data.even_coefficient;
    odd_fit_calibrated_mean = data.odd_calibrated_mean;
    heldout_residual = data.heldout_residual;
    heldout_local_residual = data.heldout_local_residual;
    window_fraction = data.window_fraction;
    waveform_peak_sample = data.peak_sample;
    calibration.Fill();
  }
  calibration.Write();

  TTree signals("signals", "Selected pedestal-subtracted ADC signals");
  UInt_t event_number = 0;
  Double_t raw_signal = 0.0, calibrated_signal = 0.0, pedestal_adc = 0.0;
  signals.Branch("run", &run, "run/I");
  signals.Branch("crystal", &crystal, "crystal/I");
  signals.Branch("sipm", &sipm, "sipm/I");
  signals.Branch("channel", &channel_number, "channel/I");
  signals.Branch("event_number", &event_number, "event_number/i");
  signals.Branch("pedestal_adc", &pedestal_adc, "pedestal_adc/D");
  signals.Branch("raw_signal", &raw_signal, "raw_signal/D");
  signals.Branch("calibration_coefficient", &coefficient,
                 "calibration_coefficient/D");
  signals.Branch("calibrated_signal", &calibrated_signal, "calibrated_signal/D");
  signals.SetAutoFlush(250000);
  for (const auto& run_data : runs) {
    run = run_data.spec.run;
    crystal = run_data.spec.crystal;
    for (std::size_t event = 0; event < run_data.event_numbers.size(); ++event) {
      event_number = run_data.event_numbers[event];
      for (const std::size_t index : run_data.channels) {
        const auto& data = channels[index];
        if (data.signals.size() != run_data.event_numbers.size() ||
            data.pedestals.size() != run_data.event_numbers.size()) {
          throw std::runtime_error("internal signal/event alignment error");
        }
        sipm = data.map.sipm;
        channel_number = data.map.channel;
        pedestal_adc = data.pedestals[event];
        raw_signal = data.signals[event];
        coefficient = data.coefficient;
        calibrated_signal = data.calibratable
                                ? raw_signal * coefficient
                                : std::numeric_limits<double>::quiet_NaN();
        signals.Fill();
      }
    }
  }
  signals.Write();
}

struct ReportWriter {
  std::string pdf;
  std::string temporary_directory;
  std::vector<std::string> pages;

  explicit ReportWriter(std::string path)
      : pdf(std::move(path)),
        temporary_directory(
            join_path({gSystem->TempDirectory(),
                       "adc_calibration_report_" +
                           std::to_string(gSystem->GetPid()) + "_" +
                           std::to_string(std::hash<std::string>{}(pdf))})) {
    create_directories(temporary_directory);
  }

  std::string next_page_path(const std::string& suffix) const {
    std::ostringstream path;
    path << temporary_directory << "/page_" << std::setw(3)
         << std::setfill('0') << pages.size() << suffix;
    return path.str();
  }

  void finish() {
    if (pages.empty()) {
      throw std::runtime_error("cannot create an empty PDF report");
    }
    gSystem->Unlink(pdf.c_str());
    std::string command =
        "mutool merge -O compress,compress-images,garbage=compact -o " +
        shell_quote(pdf);
    for (const auto& page : pages) {
      command += " " + shell_quote(page);
    }
    if (gSystem->Exec(command.c_str()) != 0 ||
        gSystem->AccessPathName(pdf.c_str())) {
      throw std::runtime_error(
          "MuPDF failed to assemble PDF report; page files kept in " +
          temporary_directory);
    }
    for (const auto& page : pages) {
      gSystem->Unlink(page.c_str());
    }
    std::remove(temporary_directory.c_str());
  }

  void save(TCanvas& canvas, const std::string& png, const bool last = false) {
    canvas.SaveAs(png.c_str());
    const std::string page = next_page_path(".pdf");
    canvas.Print(page.c_str());
    if (gSystem->AccessPathName(page.c_str())) {
      throw std::runtime_error("ROOT failed to create report page: " + page);
    }
    pages.push_back(page);
    canvas.Write();
    if (last) {
      finish();
    }
  }

  void save_rasterized(TCanvas& canvas,
                       const std::string& png,
                       const bool last = false) {
    // ROOT 6.22 cannot paint TImage into PDF. MuPDF embeds the already-rendered
    // PNG losslessly, keeping dense all-event pages compact and non-blank.
    canvas.SaveAs(png.c_str());
    const std::string image_path = next_page_path(".png");
    const std::string recipe_path = next_page_path(".txt");
    const std::string page = next_page_path(".pdf");
    if (gSystem->CopyFile(png.c_str(), image_path.c_str(), kTRUE) != 0) {
      throw std::runtime_error("cannot stage rasterized report page: " + png);
    }
    std::ofstream recipe(recipe_path);
    recipe << "%%MediaBox 0 0 567 425\n"
           << "%%Image Im0 " << image_path << "\n"
           << "q\n567 0 0 425 0 0 cm\n/Im0 Do\nQ\n";
    recipe.close();
    if (!recipe) {
      throw std::runtime_error("cannot create MuPDF page recipe: " + recipe_path);
    }
    const std::string command =
        "mutool create -O compress,compress-images,garbage=compact -o " +
        shell_quote(page) + " " + shell_quote(recipe_path);
    if (gSystem->Exec(command.c_str()) != 0 ||
        gSystem->AccessPathName(page.c_str())) {
      throw std::runtime_error("MuPDF failed to create rasterized report page: " +
                               page);
    }
    gSystem->Unlink(image_path.c_str());
    gSystem->Unlink(recipe_path.c_str());
    pages.push_back(page);
    if (last) {
      finish();
    }
  }
};

void style_heatmap(TH2D& histogram) {
  histogram.GetXaxis()->SetTitle("SiPM index");
  histogram.GetYaxis()->SetTitle("Crystal index");
  histogram.GetXaxis()->CenterLabels();
  histogram.GetYaxis()->CenterLabels();
  histogram.SetStats(false);
}

void draw_global_overview(TFile& output,
                          const Options& options,
                          const std::vector<ChannelData>& channels,
                          ReportWriter& report) {
  output.cd();
  TCanvas canvas("calibration_overview", "Detector calibration overview", 1700, 1200);
  canvas.Divide(2, 2, 0.01, 0.01);
  TH2D raw("raw_response_map",
           "Gaussian high-Q peak mean;SiPM index;Crystal index", 16, -0.5,
           15.5, 25, -0.5, 24.5);
  TH2D coefficients("coefficient_map", "Final calibration coefficient;SiPM index;Crystal index",
                    16, -0.5, 15.5, 25, -0.5, 24.5);
  TH2D window("window_fraction_map",
              "Q window / Q[start,19];SiPM index;Crystal index", 16, -0.5, 15.5,
              25, -0.5, 24.5);
  TH2D validation("heldout_residual_map",
                  "Held-out residual (%);SiPM index;Crystal index", 16, -0.5, 15.5,
                  25, -0.5, 24.5);
  for (const auto& channel : channels) {
    const int x = channel.map.sipm + 1;
    const int y = channel.map.crystal + 1;
    raw.SetBinContent(
        x, y, channel.calibratable
                  ? channel.fit.mean
                  : std::numeric_limits<double>::quiet_NaN());
    coefficients.SetBinContent(
        x, y, channel.calibratable ? channel.coefficient
                                   : std::numeric_limits<double>::quiet_NaN());
    window.SetBinContent(x, y, channel.window_fraction);
    validation.SetBinContent(
        x, y, channel.validation_available
                  ? 100.0 * channel.heldout_residual
                  : std::numeric_limits<double>::quiet_NaN());
  }
  for (TH2D* histogram : {&raw, &coefficients, &window, &validation}) {
    style_heatmap(*histogram);
  }
  canvas.cd(1);
  gPad->SetRightMargin(0.14);
  raw.Draw("COLZ");
  canvas.cd(2);
  gPad->SetRightMargin(0.14);
  coefficients.Draw("COLZ");
  canvas.cd(3);
  gPad->SetRightMargin(0.14);
  window.Draw("COLZ");
  canvas.cd(4);
  gPad->SetRightMargin(0.14);
  validation.Draw("COLZ");
  raw.Write();
  coefficients.Write();
  window.Write();
  validation.Write();
  report.save(canvas, join_path({options.output, "plots", "calibration_overview.png"}));
}

void draw_pedestal_summary(TFile& output,
                           const Options& options,
                           const std::vector<ChannelData>& channels,
                           ReportWriter& report) {
  output.cd();
  const std::string pedestal_label =
      "mean ADC samples 0-" + std::to_string(options.pedestal_samples - 1);
  TCanvas canvas("pedestal_summary", "ADC pedestal summary", 1700, 1000);
  canvas.Divide(2, 2, 0.01, 0.01);
  TH2D mean_map("pedestal_mean_map", "Pedestal mean;SiPM index;Crystal index",
                16, -0.5, 15.5, 25, -0.5, 24.5);
  TH2D rms_map("pedestal_rms_map", "Pedestal RMS;SiPM index;Crystal index",
               16, -0.5, 15.5, 25, -0.5, 24.5);
  std::vector<double> means;
  std::vector<double> rms_values;
  means.reserve(channels.size());
  rms_values.reserve(channels.size());
  for (const auto& channel : channels) {
    mean_map.SetBinContent(channel.map.sipm + 1, channel.map.crystal + 1,
                           channel.pedestal.mean());
    rms_map.SetBinContent(channel.map.sipm + 1, channel.map.crystal + 1,
                          channel.pedestal.rms());
    means.push_back(channel.pedestal.mean());
    rms_values.push_back(channel.pedestal.rms());
  }
  style_heatmap(mean_map);
  style_heatmap(rms_map);
  const double mean_low = quantile(means, 0.0);
  const double mean_high = quantile(means, 1.0);
  const double rms_low = quantile(rms_values, 0.0);
  const double rms_high = quantile(rms_values, 1.0);
  TH1D mean_distribution("pedestal_mean_distribution",
                         ("Pedestal means;" + pedestal_label + ";Channels").c_str(), 60,
                         mean_low - 1.0, mean_high + 1.0);
  TH1D rms_distribution("pedestal_rms_distribution",
                        ("Pedestal RMS values;RMS of " + pedestal_label +
                         ";Channels").c_str(), 60,
                        std::max(0.0, rms_low - 0.5), rms_high + 0.5);
  for (const double value : means) {
    mean_distribution.Fill(value);
  }
  for (const double value : rms_values) {
    rms_distribution.Fill(value);
  }
  canvas.cd(1);
  gPad->SetRightMargin(0.14);
  mean_map.Draw("COLZ");
  canvas.cd(2);
  gPad->SetRightMargin(0.14);
  rms_map.Draw("COLZ");
  canvas.cd(3);
  mean_distribution.SetStats(false);
  mean_distribution.SetFillColor(kAzure - 9);
  mean_distribution.Draw("hist");
  canvas.cd(4);
  rms_distribution.SetStats(false);
  rms_distribution.SetFillColor(kViolet - 8);
  rms_distribution.Draw("hist");
  mean_map.Write();
  rms_map.Write();
  mean_distribution.Write();
  rms_distribution.Write();
  report.save(canvas, join_path({options.output, "plots", "pedestal_summary.png"}));
}

std::pair<double, double> waveform_range(const Options& options,
                                         const RunResult& run,
                                         const std::vector<ChannelData>& channels) {
  double low = 0.0;
  double high = 0.0;
  for (const std::size_t index : run.channels) {
    const auto& channel = channels[index];
    if (channel.event_waveforms.size() != run.event_numbers.size() ||
        channel.signals.size() != run.event_numbers.size() ||
        channel.pedestals.size() != run.event_numbers.size()) {
      throw std::runtime_error("waveform/event count mismatch for channel " +
                               std::to_string(channel.map.channel));
    }
    for (const auto& waveform : channel.event_waveforms) {
      const double pedestal = adc_calibration::pedestal_mean(
          waveform.data(), options.pedestal_samples);
      for (const std::uint16_t sample : waveform) {
        const double amplitude = static_cast<double>(sample) - pedestal;
        low = std::min(low, amplitude);
        high = std::max(high, amplitude);
      }
    }
  }
  const double span = std::max(1.0, high - low);
  return {low - 0.08 * span, high + 0.16 * span};
}

void draw_run_waveforms(TFile& output,
                        const Options& options,
                        const RunResult& run,
                        const std::vector<ChannelData>& channels,
                        ReportWriter& report) {
  output.cd();
  const std::string name = "waveforms_run" + std::to_string(run.spec.run) +
                           "_crystal" + std::to_string(run.spec.crystal);
  std::vector<std::unique_ptr<WaveformOverlay>> overlays;
  overlays.reserve(run.channels.size());
  TCanvas canvas(name.c_str(), name.c_str(), 1600, 1200);
  canvas.SetCanvasSize(1600, 1200);
  canvas.Divide(4, 4, 0.002, 0.002);
  const auto range = waveform_range(options, run, channels);
  for (std::size_t pad = 0; pad < run.channels.size(); ++pad) {
    const auto& channel = channels[run.channels[pad]];
    canvas.cd(static_cast<int>(pad + 1));
    gPad->SetGridx();
    gPad->SetGridy();
    TH1D frame((name + "_frame_" + std::to_string(pad)).c_str(),
               ("Crystal " + std::to_string(run.spec.crystal) + ", run " +
                std::to_string(run.spec.run) + ", SiPM " +
                std::to_string(channel.map.sipm) + ", channel " +
                std::to_string(channel.map.channel) +
                ";Sample number;ADC - mean(s0-s" +
                std::to_string(options.pedestal_samples - 1) + ")")
                   .c_str(),
               20, -0.5, 19.5);
    frame.SetMinimum(range.first);
    frame.SetMaximum(range.second);
    frame.SetStats(false);
    frame.GetXaxis()->SetLabelSize(0.045);
    frame.GetXaxis()->SetTitleSize(0.05);
    frame.GetYaxis()->SetLabelSize(0.045);
    frame.GetYaxis()->SetTitleSize(0.05);
    frame.GetYaxis()->SetTitleOffset(1.05);
    for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
      frame.GetXaxis()->SetBinLabel(sample + 1, std::to_string(sample).c_str());
    }
    frame.DrawCopy();

    overlays.emplace_back(
        new WaveformOverlay(channel.event_waveforms, options.pedestal_samples));
    overlays.back()->Draw("same");

    TH1D mean_waveform(
        (name + "_mean_sipm" + std::to_string(channel.map.sipm)).c_str(),
        ("Mean pedestal-subtracted waveform, run " +
         std::to_string(run.spec.run) + ", crystal " +
         std::to_string(run.spec.crystal) + ", SiPM " +
         std::to_string(channel.map.sipm) +
         ";Sample number;ADC - mean(s0-s" +
         std::to_string(options.pedestal_samples - 1) + ")")
            .c_str(),
        adc_calibration::kNumSamples, -0.5, 19.5);
    for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
      const auto& moment = channel.waveform[static_cast<std::size_t>(sample)];
      mean_waveform.SetBinContent(sample + 1, moment.mean());
      mean_waveform.SetBinError(sample + 1, moment.sem());
    }
    mean_waveform.SetStats(false);
    mean_waveform.SetLineWidth(3);
    mean_waveform.SetLineColor(kRed + 1);
    mean_waveform.DrawCopy("hist same");

    TLine zero(-0.5, 0.0, 19.5, 0.0);
    zero.SetLineStyle(2);
    zero.SetLineColor(kGray + 2);
    zero.DrawClone();
    for (const double boundary :
         {static_cast<double>(options.window_start) - 0.5,
          static_cast<double>(options.window_end) + 0.5}) {
      TLine integration(boundary, range.first, boundary, range.second);
      integration.SetLineStyle(3);
      integration.SetLineWidth(3);
      integration.SetLineColor(kOrange + 7);
      integration.DrawClone();
    }

    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.045);
    std::ostringstream text;
    text << "N=" << channel.event_waveforms.size() << ", mean peak s"
         << channel.peak_sample;
    label.DrawLatex(0.13, 0.84, text.str().c_str());
    text.str("");
    text.clear();
    text << "window/full ";
    if (channel.calibratable) {
      text << std::fixed << std::setprecision(1)
           << 100.0 * channel.window_fraction << "%";
    } else {
      text << "N/A";
    }
    label.DrawLatex(0.13, 0.78, text.str().c_str());
    mean_waveform.Write();
  }
  const std::string png =
      join_path({options.output, "plots", "waveforms", name + ".png"});
  report.save_rasterized(canvas, png);
  canvas.Clear();
}

std::pair<double, double> signal_range(const RunResult& run,
                                       const std::vector<ChannelData>& channels) {
  std::vector<double> values;
  values.reserve(run.event_numbers.size() * run.channels.size() * 2U);
  for (const std::size_t index : run.channels) {
    const auto& channel = channels[index];
    for (const double signal : channel.signals) {
      values.push_back(signal);
      if (channel.calibratable) {
        values.push_back(signal * channel.coefficient);
      }
    }
  }
  double low = quantile(values, 0.002);
  double high = quantile(values, 0.998);
  if (!(high > low)) {
    low -= 1.0;
    high += 1.0;
  }
  const double margin = 0.08 * (high - low);
  return {low - margin, high + margin};
}

void draw_run_signals(TFile& output,
                      const Options& options,
                      const RunResult& run,
                      const std::vector<ChannelData>& channels,
                      const double global_mean,
                      ReportWriter& report) {
  output.cd();
  const std::string name = "signals_run" + std::to_string(run.spec.run) +
                           "_crystal" + std::to_string(run.spec.crystal);
  TCanvas canvas(name.c_str(), name.c_str(), 1600, 1200);
  canvas.Divide(4, 4, 0.002, 0.002);
  const auto range = signal_range(run, channels);
  for (std::size_t pad = 0; pad < run.channels.size(); ++pad) {
    const auto& data = channels[run.channels[pad]];
    canvas.cd(static_cast<int>(pad + 1));
    gPad->SetGridy();
    TH1D raw((name + "_raw_sipm" + std::to_string(data.map.sipm)).c_str(),
             ("Crystal " + std::to_string(run.spec.crystal) + ", run " +
              std::to_string(run.spec.run) + ", SiPM " +
              std::to_string(data.map.sipm) + ", channel " +
              std::to_string(data.map.channel) + ";Integrated ADC;Normalized events")
                 .c_str(),
             80, range.first, range.second);
    TH1D calibrated((name + "_cal_sipm" + std::to_string(data.map.sipm)).c_str(),
                    raw.GetTitle(), 80, range.first, range.second);
    for (const double signal : data.signals) {
      raw.Fill(signal);
      if (data.calibratable) {
        calibrated.Fill(signal * data.coefficient);
      }
    }
    const double raw_integral = raw.Integral();
    if (raw_integral > 0.0) {
      raw.Scale(1.0 / raw_integral);
    }
    if (calibrated.Integral() > 0.0) {
      calibrated.Scale(1.0 / calibrated.Integral());
    }
    raw.SetStats(false);
    raw.SetFillColorAlpha(kGray + 1, 0.45);
    raw.SetLineColor(kGray + 2);
    calibrated.SetLineColor(kBlue + 1);
    calibrated.SetLineWidth(2);
    const double maximum = 1.22 * std::max(raw.GetMaximum(), calibrated.GetMaximum());
    raw.SetMaximum(maximum);
    raw.DrawCopy("hist");
    calibrated.DrawCopy("hist same");
    std::unique_ptr<TF1> fitted_model;
    std::unique_ptr<TF1> display_gaussian;
    TF1* gaussian_drawn = nullptr;
    if (data.fit.valid) {
      fitted_model.reset(new TF1(
          (name + "_fit_model_sipm" + std::to_string(data.map.sipm)).c_str(),
          "gaus", data.fit.range_low, data.fit.range_high));
      fitted_model->SetParameters(data.fit.amplitude, data.fit.mean,
                                  data.fit.sigma);
      fitted_model->Write();

      display_gaussian.reset(new TF1(
          (name + "_fit_display_sipm" + std::to_string(data.map.sipm)).c_str(),
          "gaus", data.fit.range_low, data.fit.range_high));
      const double display_amplitude =
          raw_integral > 0.0 && data.fit.histogram_bin_width > 0.0
              ? data.fit.amplitude * raw.GetBinWidth(1) /
                    (data.fit.histogram_bin_width * raw_integral)
              : 0.0;
      display_gaussian->SetParameters(display_amplitude, data.fit.mean,
                                      data.fit.sigma);
      display_gaussian->SetLineColor(kMagenta + 2);
      display_gaussian->SetLineWidth(3);
      gaussian_drawn =
          static_cast<TF1*>(display_gaussian->DrawCopy("same"));
      for (const double boundary : {data.fit.range_low, data.fit.range_high}) {
        TLine fit_boundary(boundary, 0.0, boundary, maximum);
        fit_boundary.SetLineColor(kMagenta + 2);
        fit_boundary.SetLineStyle(3);
        fit_boundary.DrawClone();
      }
    }
    TLine target(global_mean, 0.0, global_mean, maximum);
    target.SetLineColor(kRed + 1);
    target.SetLineStyle(2);
    target.DrawClone();
    if (pad == 0) {
      TLegend legend(0.52, 0.65, 0.89, 0.89);
      legend.SetBorderSize(0);
      legend.SetTextSize(0.042);
      legend.AddEntry(&raw, "Raw", "f");
      legend.AddEntry(&calibrated, "Calibrated", "l");
      if (gaussian_drawn != nullptr) {
        legend.AddEntry(gaussian_drawn, "Right-peak Gaussian", "l");
      }
      legend.AddEntry(&target, "Global fit target", "l");
      legend.DrawClone();
    }
    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.043);
    std::ostringstream text;
    if (data.calibratable) {
      text << "#mu_{G}=" << std::fixed << std::setprecision(1) << data.fit.mean
           << " #pm " << data.fit.mean_error;
      label.DrawLatex(0.13, 0.85, text.str().c_str());
      text.str("");
      text.clear();
      text << "#sigma_{G}=" << std::fixed << std::setprecision(1)
           << data.fit.sigma << ", C=" << std::setprecision(3)
           << data.coefficient;
      label.DrawLatex(0.13, 0.79, text.str().c_str());
      text.str("");
      text.clear();
      text << "#chi^{2}/ndf=" << std::fixed << std::setprecision(2)
           << data.fit.chi2_ndf;
      if (fit_quality_warning(data.fit)) {
        text << "  PROVISIONAL";
      }
      label.DrawLatex(0.13, 0.73, text.str().c_str());
    } else {
      text << "INVALID: ";
      if (std::isfinite(data.fit.mean) && data.fit.mean <= 0.0) {
        text << "non-positive fitted response";
      } else {
        text << "Gaussian fit (status " << data.fit.status << ")";
      }
      label.DrawLatex(0.13, 0.84, text.str().c_str());
    }
    raw.Write();
    calibrated.Write();
  }
  const std::string png =
      join_path({options.output, "plots", "signals", name + ".png"});
  report.save(canvas, png);
}

void draw_run_means(TFile& output,
                    const Options& options,
                    const RunResult& run,
                    const std::vector<ChannelData>& channels,
                    const double global_mean,
                    ReportWriter& report) {
  output.cd();
  const std::string name = "means_run" + std::to_string(run.spec.run) +
                           "_crystal" + std::to_string(run.spec.crystal);
  TCanvas canvas(name.c_str(), name.c_str(), 1600, 520);
  canvas.Divide(3, 1, 0.01, 0.01);
  const std::string crystal_run =
      "Crystal " + std::to_string(run.spec.crystal) + ", run " +
      std::to_string(run.spec.run);
  TH1D raw((name + "_fit_means").c_str(),
           (crystal_run + ": fitted high-Q peak;SiPM;Integrated ADC").c_str(),
           16, -0.5, 15.5);
  TH1D arithmetic((name + "_arithmetic_means").c_str(), "", 16, -0.5, 15.5);
  TH1D coefficients((name + "_coefficients").c_str(),
                    (crystal_run + ": calibration factors;SiPM;Coefficient").c_str(),
                    16, -0.5, 15.5);
  TH1D validation((name + "_validation").c_str(),
                  (crystal_run +
                   ": odd-event Gaussian-fit closure;SiPM;Residual (%)").c_str(),
                  16, -0.5, 15.5);
  TH1D local((name + "_local_coefficients").c_str(), "", 16, -0.5, 15.5);
  std::vector<double> coefficient_values;
  std::vector<double> validation_values;
  for (const std::size_t index : run.channels) {
    const auto& data = channels[index];
    const int bin = data.map.sipm + 1;
    raw.SetBinContent(bin, data.calibratable ? data.fit.mean : 0.0);
    raw.SetBinError(bin, data.calibratable ? data.fit.mean_error : 0.0);
    arithmetic.SetBinContent(bin, data.signal.mean());
    arithmetic.SetBinError(bin, data.signal.sem());
    coefficients.SetBinContent(
        bin, data.calibratable ? data.coefficient : 0.0);
    local.SetBinContent(bin, data.calibratable
                                ? data.local_coefficient
                                : 0.0);
    validation.SetBinContent(
        bin, data.validation_available
                 ? 100.0 * data.heldout_residual
                 : 1.0e9);
    if (data.calibratable) {
      coefficient_values.push_back(data.coefficient);
      coefficient_values.push_back(data.local_coefficient);
    }
    if (data.validation_available) {
      validation_values.push_back(100.0 * data.heldout_residual);
    }
  }
  canvas.cd(1);
  gPad->SetLeftMargin(0.13);
  gPad->SetGridy();
  raw.SetStats(false);
  raw.SetMarkerStyle(20);
  raw.Draw("E1");
  arithmetic.SetLineColor(kGray + 2);
  arithmetic.SetMarkerColor(kGray + 2);
  arithmetic.SetMarkerStyle(24);
  arithmetic.Draw("E1 same");
  TLine crystal_line(-0.5, run.crystal_mean, 15.5, run.crystal_mean);
  crystal_line.SetLineColor(kOrange + 7);
  crystal_line.SetLineWidth(2);
  crystal_line.Draw();
  TLine target(-0.5, global_mean, 15.5, global_mean);
  target.SetLineColor(kRed + 1);
  target.SetLineStyle(2);
  target.Draw();
  TLegend response_legend(0.55, 0.68, 0.89, 0.88);
  response_legend.SetBorderSize(0);
  response_legend.AddEntry(&raw, "Gaussian peak", "p");
  response_legend.AddEntry(&arithmetic, "Arithmetic mean", "p");
  response_legend.AddEntry(&crystal_line, "Crystal fit mean", "l");
  response_legend.AddEntry(&target, "Global fit target", "l");
  response_legend.Draw();
  canvas.cd(2);
  gPad->SetLeftMargin(0.13);
  gPad->SetGridy();
  coefficients.SetStats(false);
  coefficients.SetLineColor(kBlue + 1);
  coefficients.SetMarkerColor(kBlue + 1);
  coefficients.SetMarkerStyle(20);
  const auto coefficient_limits =
      std::minmax_element(coefficient_values.begin(), coefficient_values.end());
  const double coefficient_span =
      std::max(0.05, *coefficient_limits.second - *coefficient_limits.first);
  coefficients.SetMinimum(*coefficient_limits.first - 0.12 * coefficient_span);
  coefficients.SetMaximum(*coefficient_limits.second + 0.20 * coefficient_span);
  coefficients.Draw("P");
  local.SetLineColor(kOrange + 7);
  local.SetMarkerColor(kOrange + 7);
  local.SetMarkerStyle(24);
  local.Draw("P same");
  TLegend legend(0.58, 0.72, 0.89, 0.88);
  legend.SetBorderSize(0);
  legend.AddEntry(&coefficients, "Final C", "p");
  legend.AddEntry(&local, "Local L", "p");
  legend.Draw();
  canvas.cd(3);
  gPad->SetLeftMargin(0.13);
  gPad->SetGridy();
  validation.SetStats(false);
  validation.SetMarkerStyle(20);
  validation.SetMarkerColor(kGreen + 2);
  const auto validation_limits =
      std::minmax_element(validation_values.begin(), validation_values.end());
  const double validation_low =
      validation_values.empty() ? -1.0 : std::min(0.0, *validation_limits.first);
  const double validation_high =
      validation_values.empty() ? 1.0 : std::max(0.0, *validation_limits.second);
  const double validation_span = std::max(0.05, validation_high - validation_low);
  validation.SetMinimum(validation_low - 0.12 * validation_span);
  validation.SetMaximum(validation_high + 0.12 * validation_span);
  validation.Draw("P");
  TLine zero(-0.5, 0.0, 15.5, 0.0);
  zero.SetLineStyle(2);
  zero.Draw();
  raw.Write();
  arithmetic.Write();
  coefficients.Write();
  local.Write();
  validation.Write();
  const std::string png =
      join_path({options.output, "plots", "means", name + ".png"});
  report.save(canvas, png);
}

void draw_fit_quality_summary(TFile& output,
                              const Options& options,
                              const std::vector<ChannelData>& channels,
                              ReportWriter& report) {
  output.cd();
  TCanvas canvas("fit_quality_summary", "Gaussian peak-fit quality", 1700, 1000);
  canvas.Divide(2, 2, 0.01, 0.01);
  TH2D chi2("fit_chi2_ndf_map",
            "Gaussian fit #chi^{2}/ndf;SiPM index;Crystal index", 16, -0.5,
            15.5, 25, -0.5, 24.5);
  TH2D relative_width("fit_relative_width_map",
                      "Gaussian #sigma/#mu;SiPM index;Crystal index", 16,
                      -0.5, 15.5, 25, -0.5, 24.5);
  TH2D arithmetic_bias(
      "fit_vs_arithmetic_map",
      "Fit peak / arithmetic mean - 1 (%);SiPM index;Crystal index", 16,
      -0.5, 15.5, 25, -0.5, 24.5);
  TH2D warnings("fit_warning_map",
                "Fit flag (-1 invalid, 0 pass, 1 provisional);SiPM index;Crystal index",
                16, -0.5, 15.5,
                25, -0.5, 24.5);
  for (const auto& channel : channels) {
    const int x = channel.map.sipm + 1;
    const int y = channel.map.crystal + 1;
    const double missing = std::numeric_limits<double>::quiet_NaN();
    chi2.SetBinContent(x, y,
                       channel.fit.valid ? channel.fit.chi2_ndf : missing);
    relative_width.SetBinContent(
        x, y, channel.fit.valid ? channel.fit.sigma / channel.fit.mean : missing);
    arithmetic_bias.SetBinContent(
        x, y,
        channel.fit.valid && channel.signal.mean() != 0.0
            ? 100.0 * (channel.fit.mean / channel.signal.mean() - 1.0)
            : missing);
    warnings.SetBinContent(x, y,
                           channel.fit.valid
                               ? static_cast<int>(fit_quality_warning(channel.fit))
                               : -1.0);
  }
  for (TH2D* histogram : {&chi2, &relative_width, &arithmetic_bias, &warnings}) {
    style_heatmap(*histogram);
  }
  canvas.cd(1);
  gPad->SetRightMargin(0.14);
  chi2.Draw("COLZ");
  canvas.cd(2);
  gPad->SetRightMargin(0.14);
  relative_width.Draw("COLZ");
  canvas.cd(3);
  gPad->SetRightMargin(0.14);
  arithmetic_bias.Draw("COLZ");
  canvas.cd(4);
  gPad->SetRightMargin(0.14);
  warnings.SetMinimum(-1.0);
  warnings.SetMaximum(1.0);
  warnings.Draw("COLZ TEXT");
  chi2.Write();
  relative_width.Write();
  arithmetic_bias.Write();
  warnings.Write();
  report.save(canvas,
              join_path({options.output, "plots", "fit_quality_summary.png"}));
}

void draw_channel_resolution_summary(TFile& output,
                                     const Options& options,
                                     const std::vector<ChannelData>& channels,
                                     ReportWriter& report) {
  output.cd();
  constexpr int kCrystals = 25;
  constexpr int kChannels = kCrystals * kSipmsPerCrystal;
  std::vector<std::unique_ptr<TGraph>> recommended;
  std::vector<std::unique_ptr<TGraph>> provisional;
  std::vector<double> valid_resolutions;
  std::vector<double> invalid_positions;
  recommended.reserve(kCrystals);
  provisional.reserve(kCrystals);
  valid_resolutions.reserve(channels.size());
  invalid_positions.reserve(channels.size());
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    recommended.emplace_back(new TGraph());
    provisional.emplace_back(new TGraph());
    recommended.back()->SetName(
        ("channel_resolution_recommended_crystal" +
         std::to_string(crystal))
            .c_str());
    provisional.back()->SetName(
        ("channel_resolution_provisional_crystal" +
         std::to_string(crystal))
            .c_str());
    const int palette_size = std::max(1, gStyle->GetNumberOfColors());
    const int palette_index = static_cast<int>(std::lround(
        0.82 * static_cast<double>(crystal) *
        static_cast<double>(palette_size - 1) /
        static_cast<double>(kCrystals - 1)));
    const int color = gStyle->GetColorPalette(palette_index);
    recommended.back()->SetMarkerColor(color);
    recommended.back()->SetLineColor(color);
    recommended.back()->SetMarkerStyle(20);
    recommended.back()->SetMarkerSize(0.85);
    provisional.back()->SetMarkerColor(color);
    provisional.back()->SetLineColor(color);
    provisional.back()->SetMarkerStyle(24);
    provisional.back()->SetMarkerSize(1.0);
  }

  int recommended_count = 0;
  int provisional_count = 0;
  int invalid_count = 0;
  for (const auto& channel : channels) {
    const int crystal = channel.map.crystal;
    if (crystal < 0 || crystal >= kCrystals || channel.map.sipm < 0 ||
        channel.map.sipm >= kSipmsPerCrystal) {
      throw std::runtime_error(
          "invalid crystal/SiPM index in channel resolution plot");
    }
    const double x = crystal * kSipmsPerCrystal + channel.map.sipm;
    if (!channel.fit.valid || !(channel.fit.mean > 0.0) ||
        !std::isfinite(channel.fit.sigma) ||
        !std::isfinite(channel.fit.mean)) {
      invalid_positions.push_back(x);
      ++invalid_count;
      continue;
    }
    const double resolution = 100.0 * channel.fit.sigma / channel.fit.mean;
    valid_resolutions.push_back(resolution);
    TGraph& graph = fit_quality_warning(channel.fit)
                        ? *provisional[static_cast<std::size_t>(crystal)]
                        : *recommended[static_cast<std::size_t>(crystal)];
    graph.SetPoint(graph.GetN(), x, resolution);
    if (fit_quality_warning(channel.fit)) {
      ++provisional_count;
    } else {
      ++recommended_count;
    }
  }
  if (valid_resolutions.empty()) {
    throw std::runtime_error(
        "no valid Gaussian resolutions for channel summary plot");
  }

  const double resolution_min = quantile(valid_resolutions, 0.0);
  const double resolution_max = quantile(valid_resolutions, 1.0);
  const double full_span = std::max(1.0, resolution_max - resolution_min);
  const double full_low =
      std::max(0.0, std::floor(resolution_min - 0.10 * full_span));
  const double full_high =
      5.0 * std::ceil((resolution_max + 0.08 * full_span) / 5.0);
  const double zoom_low =
      std::max(0.0, std::floor(quantile(valid_resolutions, 0.01) - 1.0));
  const double zoom_high = std::min(
      full_high,
      std::max(20.0,
               std::ceil(1.25 * quantile(valid_resolutions, 0.90))));

  const std::string canvas_name = "channel_resolution_summary";
  TCanvas canvas(canvas_name.c_str(),
                 "Gaussian signal-peak resolution for all channels", 1900,
                 1200);
  canvas.Divide(1, 2, 0.0, 0.01);
  TH1D full_frame(
      "channel_resolution_full_range",
      "All fitted signal-peak resolutions;Crystal number (SiPM 0-15 within each block);#sigma_{G}/#mu_{G} (%)",
      kChannels, -0.5, kChannels - 0.5);
  TH1D zoom_frame(
      "channel_resolution_zoom",
      "Zoom on the main resolution band;Crystal number (SiPM 0-15 within each block);#sigma_{G}/#mu_{G} (%)",
      kChannels, -0.5, kChannels - 0.5);

  auto draw_panel = [&](const int pad_number, TH1D& frame,
                        const double low, const double high,
                        const bool draw_legend) {
    canvas.cd(pad_number);
    gPad->SetLeftMargin(0.065);
    gPad->SetRightMargin(0.018);
    gPad->SetBottomMargin(0.15);
    gPad->SetTopMargin(0.08);
    gPad->SetGridy();
    frame.SetStats(false);
    frame.SetMinimum(low);
    frame.SetMaximum(high);
    frame.GetYaxis()->SetTitleOffset(0.72);
    frame.GetXaxis()->SetLabelSize(0.052);
    frame.GetXaxis()->SetTitleSize(0.050);
    frame.GetYaxis()->SetLabelSize(0.043);
    frame.GetYaxis()->SetTitleSize(0.050);
    for (int crystal = 0; crystal < kCrystals; ++crystal) {
      const int label_bin = crystal * kSipmsPerCrystal + 8;
      frame.GetXaxis()->SetBinLabel(label_bin,
                                    std::to_string(crystal).c_str());
    }
    frame.GetXaxis()->LabelsOption("h");
    frame.DrawCopy("axis");
    for (int crystal = 0; crystal < kCrystals; ++crystal) {
      if ((crystal & 1) == 0) {
        continue;
      }
      TBox band(crystal * kSipmsPerCrystal - 0.5, low,
                (crystal + 1) * kSipmsPerCrystal - 0.5, high);
      band.SetFillColorAlpha(kGray + 1, 0.10F);
      band.SetLineColorAlpha(kGray + 1, 0.0F);
      band.DrawClone("same");
    }
    for (int crystal = 1; crystal < kCrystals; ++crystal) {
      const double boundary = crystal * kSipmsPerCrystal - 0.5;
      TLine separator(boundary, low, boundary, high);
      separator.SetLineColor(kGray + 2);
      separator.SetLineStyle(3);
      separator.DrawClone();
    }
    for (int crystal = 0; crystal < kCrystals; ++crystal) {
      if (recommended[static_cast<std::size_t>(crystal)]->GetN() > 0) {
        recommended[static_cast<std::size_t>(crystal)]->DrawClone("P same");
      }
      if (provisional[static_cast<std::size_t>(crystal)]->GetN() > 0) {
        provisional[static_cast<std::size_t>(crystal)]->DrawClone("P same");
      }
    }
    TGraph invalid;
    invalid.SetName((std::string("channel_resolution_invalid_") +
                     (pad_number == 1 ? "full" : "zoom"))
                        .c_str());
    const double invalid_y = low + 0.035 * (high - low);
    for (const double x : invalid_positions) {
      invalid.SetPoint(invalid.GetN(), x, invalid_y);
    }
    invalid.SetMarkerStyle(5);
    invalid.SetMarkerSize(1.2);
    invalid.SetMarkerColor(kRed + 1);
    if (invalid.GetN() > 0) {
      invalid.DrawClone("P same");
    }
    frame.DrawCopy("axis same");

    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.038);
    label.SetTextAlign(31);
    std::ostringstream counts;
    counts << "Color = crystal; filled = recommended (" << recommended_count
           << "), open = provisional (" << provisional_count
           << "), red #times at lower edge = invalid (" << invalid_count
           << ")";
    label.DrawLatex(0.975, 0.935, counts.str().c_str());

    if (draw_legend) {
      TGraph recommended_key;
      recommended_key.SetMarkerStyle(20);
      recommended_key.SetMarkerColor(kBlack);
      TGraph provisional_key;
      provisional_key.SetMarkerStyle(24);
      provisional_key.SetMarkerColor(kBlack);
      TGraph invalid_key;
      invalid_key.SetMarkerStyle(5);
      invalid_key.SetMarkerColor(kRed + 1);
      TLegend legend(0.075, 0.67, 0.235, 0.88);
      legend.SetBorderSize(0);
      legend.SetFillStyle(0);
      legend.SetTextSize(0.039);
      legend.AddEntry(&recommended_key, "Recommended fit", "p");
      legend.AddEntry(&provisional_key, "Provisional fit", "p");
      legend.AddEntry(&invalid_key, "Invalid fit (lower edge)", "p");
      legend.DrawClone();
    }
    output.cd();
    invalid.Write();
  };

  draw_panel(1, full_frame, full_low, full_high, true);
  draw_panel(2, zoom_frame, zoom_low, zoom_high, false);
  output.cd();
  full_frame.Write();
  zoom_frame.Write();
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    recommended[static_cast<std::size_t>(crystal)]->Write();
    provisional[static_cast<std::size_t>(crystal)]->Write();
  }
  report.save(
      canvas,
      join_path({options.output, "plots", "channel_resolution_summary.png"}));
}

void draw_quality_summary(TFile& output,
                          const Options& options,
                          const std::vector<ChannelData>& channels,
                          const std::vector<RunResult>& runs,
                          const double global_mean,
                          ReportWriter& report) {
  output.cd();
  TCanvas canvas("quality_summary", "Run quality and calibration validation", 1700, 1000);
  canvas.Divide(2, 2, 0.01, 0.01);
  TH1D clean("clean_event_fraction",
             "Clean ADC event fraction;Run / crystal;Fraction", 25, -0.5,
             24.5);
  TH1D response("crystal_response",
                "Gaussian peak response by centered run;Run / crystal;Crystal fit mean Q",
                25, -0.5, 24.5);
  std::vector<double> coefficients_values;
  std::vector<double> residual_values;
  coefficients_values.reserve(channels.size());
  residual_values.reserve(channels.size());
  for (std::size_t index = 0; index < runs.size(); ++index) {
    const auto& run = runs[index];
    clean.SetBinContent(static_cast<int>(index + 1),
                        static_cast<double>(run.selected_events) /
                            static_cast<double>(run.processed_entries));
    response.SetBinContent(static_cast<int>(index + 1), run.crystal_mean);
    const std::string label = std::to_string(run.spec.run) + "/c" +
                              std::to_string(run.spec.crystal);
    clean.GetXaxis()->SetBinLabel(static_cast<int>(index + 1), label.c_str());
    response.GetXaxis()->SetBinLabel(static_cast<int>(index + 1), label.c_str());
  }
  for (const auto& channel : channels) {
    if (channel.calibratable) {
      coefficients_values.push_back(channel.coefficient);
    }
    if (channel.validation_available) {
      residual_values.push_back(100.0 * channel.heldout_residual);
    }
  }
  const double coeff_low = quantile(coefficients_values, 0.0);
  const double coeff_high = quantile(coefficients_values, 1.0);
  const double residual_abs =
      std::max(0.1, std::max(std::abs(quantile(residual_values, 0.005)),
                             std::abs(quantile(residual_values, 0.995))));
  TH1D coefficient_hist("coefficient_distribution",
                        "Final coefficient distribution;Coefficient;Channels", 60,
                        coeff_low * 0.95, coeff_high * 1.05);
  TH1D residual_hist("heldout_residual_distribution",
                     "Odd-event held-out residual;Residual (%);Channels", 60,
                     -1.15 * residual_abs, 1.15 * residual_abs);
  for (const double value : coefficients_values) {
    coefficient_hist.Fill(value);
  }
  for (const double value : residual_values) {
    residual_hist.Fill(value);
  }
  canvas.cd(1);
  gPad->SetGridy();
  clean.SetStats(false);
  clean.SetMinimum(0.0);
  clean.SetMaximum(1.05);
  clean.SetFillColor(kBlue - 9);
  clean.GetXaxis()->LabelsOption("v");
  clean.Draw("hist");
  canvas.cd(2);
  gPad->SetGridy();
  response.SetStats(false);
  response.SetMarkerStyle(20);
  response.GetXaxis()->LabelsOption("v");
  response.Draw("P");
  TLine target(-0.5, global_mean, 24.5, global_mean);
  target.SetLineColor(kRed + 1);
  target.SetLineStyle(2);
  target.Draw();
  canvas.cd(3);
  coefficient_hist.SetStats(false);
  coefficient_hist.SetFillColor(kOrange - 2);
  coefficient_hist.Draw("hist");
  canvas.cd(4);
  residual_hist.SetStats(false);
  residual_hist.SetFillColor(kGreen - 7);
  residual_hist.Draw("hist");
  clean.Write();
  response.Write();
  coefficient_hist.Write();
  residual_hist.Write();
  report.save(canvas, join_path({options.output, "plots", "quality_summary.png"}), true);
}

void make_plots(TFile& output,
                const Options& options,
                const std::vector<ChannelData>& channels,
                const std::vector<RunResult>& runs,
                const double global_mean) {
  create_directories(join_path({options.output, "plots", "waveforms"}));
  create_directories(join_path({options.output, "plots", "signals"}));
  create_directories(join_path({options.output, "plots", "means"}));
  ReportWriter report(join_path({options.output, "adc_calibration_report.pdf"}));
  draw_global_overview(output, options, channels, report);
  draw_pedestal_summary(output, options, channels, report);
  for (const auto& run : runs) {
    draw_run_waveforms(output, options, run, channels, report);
    draw_run_signals(output, options, run, channels, global_mean, report);
    draw_run_means(output, options, run, channels, global_mean, report);
  }
  draw_fit_quality_summary(output, options, channels, report);
  draw_channel_resolution_summary(output, options, channels, report);
  draw_quality_summary(output, options, channels, runs, global_mean, report);
}

int run_analysis(const Options& options) {
  const auto mapping = read_mapping(options.mapping);
  const auto configured_runs = read_run_map(options.run_map);
  std::vector<RunSpec> run_specs;
  for (const auto& spec : configured_runs) {
    if (options.only_run < 0 || spec.run == options.only_run) {
      run_specs.push_back(spec);
    }
  }
  if (run_specs.empty()) {
    throw std::runtime_error("--only-run is not present in the run map");
  }
  std::set<int> selected_crystals;
  for (const auto& spec : run_specs) {
    selected_crystals.insert(spec.crystal);
  }
  std::vector<ChannelData> channels;
  channels.reserve(selected_crystals.size() * kSipmsPerCrystal);
  for (const auto& row : mapping) {
    if (selected_crystals.count(row.crystal) == 0U) {
      continue;
    }
    ChannelData channel;
    channel.map = row;
    channels.push_back(std::move(channel));
  }

  create_directories(options.output);
  std::vector<RunResult> runs;
  runs.reserve(run_specs.size());
  for (const auto& spec : run_specs) {
    runs.push_back(process_run(options, spec, channels));
  }

  double global_mean = 0.0;
  double global_even_mean = 0.0;
  double global_odd_mean = 0.0;
  derive_calibration(options, channels, runs, global_mean, global_even_mean,
                     global_odd_mean);
  write_csv_outputs(options, channels, runs, global_mean, global_even_mean,
                    global_odd_mean);

  const std::string root_path = join_path({options.output, "calibration.root"});
  TFile output(root_path.c_str(), "RECREATE", "ADC calibration outputs", 4);
  if (output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_trees(output, channels, runs, global_mean, global_odd_mean);
  make_plots(output, options, channels, runs, global_mean);
  output.Write();
  output.Close();

  std::cout << "Global target: " << global_mean << " integrated ADC counts\n"
            << "Outputs written to " << options.output << '\n';
  return 0;
}

}  // namespace

#ifndef ADC_CALIBRATION_NO_MAIN
int main(int argc, char** argv) {
  try {
    const auto parsed = parse_options(argc, argv);
    if (parsed.second) {
      print_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return run_analysis(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
#endif
