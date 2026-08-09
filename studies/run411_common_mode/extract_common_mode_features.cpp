/**
 * @file extract_common_mode_features.cpp
 * @brief Export pulse-safe pedestal features and the frozen 3x3 signal.
 *
 * This study-stage program reads an aligned Run 430/579/411 ROOT file and the
 * frozen channel policy, then writes compact binary arrays for the exact
 * dual-window 3x3 signal and candidate common-mode predictors.  Predictors use
 * only ADC samples 0--2; same-time unused/mapped/outer estimators are exported
 * for leakage diagnostics.  It does not train or apply a correction.
 *
 * Build and inspect usage from the repository root:
 *   make build/extract_run411_common_mode
 *   ./build/extract_run411_common_mode --help
 * The normal end-to-end entry point is studies/run411_common_mode/run.sh.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <TError.h>
#include <TFile.h>
#include <TSystem.h>
#include <TTree.h>

namespace {

constexpr int kHardwareChannels = 576;
constexpr int kDetectorChannels = 400;
constexpr int kSamples = 20;
constexpr int kGroups = 16;
constexpr int kPedestalSamples = 3;
constexpr std::uint32_t kAdcSaturation = 1023U;
constexpr int kNeighborWindowId = 48;

const std::array<int, 9> kCluster{{6, 7, 8, 11, 12, 13, 16, 17, 18}};

struct Options {
  std::string input;
  std::string output;
  std::string policy =
      "outputs/run411_neighbor_window_scan/channel_policy.csv";
  std::string neighbor =
      "outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv";
  std::string tree = "events";
};

struct Channel {
  int detector = -1;
  int crystal = -1;
  int sipm = -1;
  int hardware = -1;
  bool enabled = false;
  double correction = std::numeric_limits<double>::quiet_NaN();
  double coefficient = std::numeric_limits<double>::quiet_NaN();
};

struct Configuration {
  std::array<Channel, kDetectorChannels> channels{};
  std::vector<int> cluster_detectors;
  std::array<bool, kHardwareChannels> mapped{};
};

void filtered_root_error_handler(Int_t level, Bool_t abort,
                                 const char* location, const char* message) {
  const std::string where = location == nullptr ? "" : location;
  if (where == "TList::Clear" || where == "THashList::Delete") {
    return;
  }
  DefaultErrorHandler(level, abort, location, message);
}

std::string trim(const std::string& value) {
  const std::size_t first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const std::size_t last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1U);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::size_t begin = 0U;
  while (begin <= line.size()) {
    const std::size_t comma = line.find(',', begin);
    fields.push_back(trim(line.substr(
        begin, comma == std::string::npos ? std::string::npos : comma - begin)));
    if (comma == std::string::npos) {
      break;
    }
    begin = comma + 1U;
  }
  return fields;
}

std::map<std::string, std::size_t> columns(
    const std::vector<std::string>& header) {
  std::map<std::string, std::size_t> result;
  for (std::size_t index = 0U; index < header.size(); ++index) {
    result.emplace(header[index], index);
  }
  return result;
}

std::size_t column(const std::map<std::string, std::size_t>& available,
                   const std::string& name, const std::string& path) {
  const auto found = available.find(name);
  if (found == available.end()) {
    throw std::runtime_error(path + ": missing CSV column '" + name + "'");
  }
  return found->second;
}

int integer(const std::string& value, const std::string& context) {
  std::size_t used = 0U;
  const int result = std::stoi(value, &used);
  if (used != value.size()) {
    throw std::runtime_error(context + ": invalid integer '" + value + "'");
  }
  return result;
}

double number(const std::string& value, const std::string& context) {
  std::size_t used = 0U;
  const double result = std::stod(value, &used);
  if (used != value.size()) {
    throw std::runtime_error(context + ": invalid number '" + value + "'");
  }
  return result;
}

bool boolean(const std::string& value, const std::string& context) {
  if (value == "1" || value == "true" || value == "True") {
    return true;
  }
  if (value == "0" || value == "false" || value == "False") {
    return false;
  }
  throw std::runtime_error(context + ": invalid boolean '" + value + "'");
}

bool in_cluster(const int crystal) {
  return std::find(kCluster.begin(), kCluster.end(), crystal) != kCluster.end();
}

bool is_neighbor(const int crystal) {
  return in_cluster(crystal) && crystal != 12;
}

Configuration load_configuration(const std::string& policy_path,
                                 const std::string& neighbor_path) {
  Configuration result;
  std::ifstream policy(policy_path);
  if (!policy) {
    throw std::runtime_error("cannot open channel policy: " + policy_path);
  }
  std::string line;
  if (!std::getline(policy, line)) {
    throw std::runtime_error("empty channel policy: " + policy_path);
  }
  const std::vector<std::string> header = split_csv(line);
  const auto available = columns(header);
  const std::size_t detector_column =
      column(available, "detector_channel", policy_path);
  const std::size_t crystal_column = column(available, "crystal", policy_path);
  const std::size_t sipm_column = column(available, "sipm", policy_path);
  const std::size_t hardware_column =
      column(available, "hardware_channel", policy_path);
  const std::size_t enabled_column =
      column(available, "frozen_enabled", policy_path);
  const std::size_t correction_column =
      column(available, "missing_channel_correction", policy_path);
  const std::size_t coefficient_column =
      column(available, "reference_s5_s14_coefficient", policy_path);

  std::array<bool, kDetectorChannels> seen{};
  int line_number = 1;
  while (std::getline(policy, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context =
        policy_path + ":" + std::to_string(line_number);
    if (fields.size() != header.size()) {
      throw std::runtime_error(context + ": wrong number of CSV fields");
    }
    const int detector = integer(fields[detector_column], context);
    if (detector < 0 || detector >= kDetectorChannels || seen[detector]) {
      throw std::runtime_error(context + ": invalid/duplicate detector channel");
    }
    Channel& channel = result.channels[static_cast<std::size_t>(detector)];
    channel.detector = detector;
    channel.crystal = integer(fields[crystal_column], context);
    channel.sipm = integer(fields[sipm_column], context);
    channel.hardware = integer(fields[hardware_column], context);
    channel.enabled = boolean(fields[enabled_column], context);
    channel.correction = number(fields[correction_column], context);
    channel.coefficient = number(fields[coefficient_column], context);
    if (channel.crystal < 0 || channel.crystal >= 25 || channel.sipm < 0 ||
        channel.sipm >= 16 || channel.hardware < 0 ||
        channel.hardware >= kHardwareChannels ||
        result.mapped[static_cast<std::size_t>(channel.hardware)]) {
      throw std::runtime_error(context + ": invalid/duplicate mapping value");
    }
    result.mapped[static_cast<std::size_t>(channel.hardware)] = true;
    seen[static_cast<std::size_t>(detector)] = true;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error(policy_path +
                             ": expected detector channels 0 through 399");
  }

  std::ifstream neighbor(neighbor_path);
  if (!neighbor) {
    throw std::runtime_error("cannot open neighbor calibration: " +
                             neighbor_path);
  }
  if (!std::getline(neighbor, line)) {
    throw std::runtime_error("empty neighbor calibration: " + neighbor_path);
  }
  const std::vector<std::string> neighbor_header = split_csv(line);
  const auto neighbor_available = columns(neighbor_header);
  const std::size_t window_column =
      column(neighbor_available, "window_id", neighbor_path);
  const std::size_t start_column =
      column(neighbor_available, "start", neighbor_path);
  const std::size_t end_column =
      column(neighbor_available, "end", neighbor_path);
  const std::size_t neighbor_detector_column =
      column(neighbor_available, "detector_channel", neighbor_path);
  const std::size_t valid_column =
      column(neighbor_available, "fit_valid", neighbor_path);
  const std::size_t neighbor_coefficient_column =
      column(neighbor_available, "window_coefficient", neighbor_path);

  std::array<bool, kDetectorChannels> neighbor_seen{};
  line_number = 1;
  while (std::getline(neighbor, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context =
        neighbor_path + ":" + std::to_string(line_number);
    if (fields.size() != neighbor_header.size()) {
      throw std::runtime_error(context + ": wrong number of CSV fields");
    }
    if (integer(fields[window_column], context) != kNeighborWindowId) {
      continue;
    }
    if (integer(fields[start_column], context) != 6 ||
        integer(fields[end_column], context) != 9) {
      throw std::runtime_error(context + ": window 48 is not [6,9]");
    }
    const int detector = integer(fields[neighbor_detector_column], context);
    if (detector < 0 || detector >= kDetectorChannels ||
        neighbor_seen[static_cast<std::size_t>(detector)] ||
        !is_neighbor(result.channels[static_cast<std::size_t>(detector)]
                         .crystal)) {
      throw std::runtime_error(context + ": invalid neighbor detector");
    }
    neighbor_seen[static_cast<std::size_t>(detector)] = true;
    Channel& channel = result.channels[static_cast<std::size_t>(detector)];
    if (channel.enabled) {
      if (!boolean(fields[valid_column], context)) {
        throw std::runtime_error(context +
                                 ": enabled neighbor calibration is invalid");
      }
      channel.coefficient =
          number(fields[neighbor_coefficient_column], context);
    }
  }

  for (const Channel& channel : result.channels) {
    if (is_neighbor(channel.crystal) &&
        !neighbor_seen[static_cast<std::size_t>(channel.detector)]) {
      throw std::runtime_error("missing [6,9] coefficient for detector " +
                               std::to_string(channel.detector));
    }
    if (in_cluster(channel.crystal)) {
      if (!channel.enabled || !(channel.coefficient > 0.0) ||
          !(channel.correction > 0.0) ||
          !std::isfinite(channel.coefficient) ||
          !std::isfinite(channel.correction)) {
        throw std::runtime_error(
            "all fixed-3x3 channels must have a valid frozen calibration");
      }
      result.cluster_detectors.push_back(channel.detector);
    }
  }
  if (result.cluster_detectors.size() != 144U) {
    throw std::runtime_error("fixed 3x3 must contain 144 detector channels");
  }
  return result;
}

std::string require_value(const int argc, char** argv, int& index) {
  if (index + 1 >= argc) {
    throw std::runtime_error(std::string("missing value after ") + argv[index]);
  }
  return argv[++index];
}

std::pair<Options, bool> parse_options(const int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--input") {
      options.input = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
    } else if (argument == "--policy") {
      options.policy = require_value(argc, argv, index);
    } else if (argument == "--neighbor") {
      options.neighbor = require_value(argc, argv, index);
    } else if (argument == "--tree") {
      options.tree = require_value(argc, argv, index);
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (!help && (options.input.empty() || options.output.empty())) {
    throw std::runtime_error("--input and --output are required");
  }
  return {options, help};
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program
      << " --input ALIGNED.root --output CACHE [options]\n\n"
      << "  --policy FILE     Frozen Run-411 channel policy\n"
      << "  --neighbor FILE   Frozen neighbor-window calibration scan\n"
      << "  --tree NAME       Input tree (default: events)\n";
}

template <typename Value>
void write_binary(std::ofstream& output, const Value* values,
                  const std::size_t count, const std::string& context) {
  output.write(reinterpret_cast<const char*>(values),
               static_cast<std::streamsize>(count * sizeof(Value)));
  if (!output) {
    throw std::runtime_error("failed writing " + context);
  }
}

float median(std::vector<float> values) {
  if (values.empty()) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2U;
  if (values.size() % 2U == 1U) {
    return values[middle];
  }
  return 0.5F * (values[middle - 1U] + values[middle]);
}

float mean(const std::vector<float>& values) {
  if (values.empty()) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  double sum = 0.0;
  for (const float value : values) {
    sum += value;
  }
  return static_cast<float>(sum / static_cast<double>(values.size()));
}

int run(const Options& options) {
  const Configuration config =
      load_configuration(options.policy, options.neighbor);
  if (gSystem->mkdir(options.output.c_str(), kTRUE) != 0 &&
      gSystem->AccessPathName(options.output.c_str())) {
    throw std::runtime_error("cannot create output directory: " +
                             options.output);
  }

  std::array<std::vector<int>, kGroups> unmapped_by_group;
  std::array<std::vector<int>, kGroups> mapped_by_group;
  std::array<std::vector<int>, kGroups> outer_by_group;
  for (int hardware = 0; hardware < kHardwareChannels; ++hardware) {
    const int group = hardware / 36;
    if (!config.mapped[static_cast<std::size_t>(hardware)]) {
      unmapped_by_group[static_cast<std::size_t>(group)].push_back(hardware);
    }
  }
  for (const Channel& channel : config.channels) {
    if (!channel.enabled) {
      continue;
    }
    const int group = channel.hardware / 36;
    mapped_by_group[static_cast<std::size_t>(group)].push_back(channel.hardware);
    if (!in_cluster(channel.crystal)) {
      outer_by_group[static_cast<std::size_t>(group)].push_back(channel.hardware);
    }
  }

  std::unique_ptr<TFile> input(TFile::Open(options.input.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open ROOT input: " + options.input);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("cannot find tree '" + options.tree + "'");
  }
  for (const char* branch :
       {"event_number", "num_samples", "adc", "tot", "hamming",
        "good_channel_16i"}) {
    if (tree->GetBranch(branch) == nullptr) {
      throw std::runtime_error("missing branch '" + std::string(branch) + "'");
    }
  }
  tree->SetBranchStatus("*", 0);
  for (const char* branch :
       {"event_number", "num_samples", "adc", "tot", "hamming",
        "good_channel_16i"}) {
    tree->SetBranchStatus(branch, 1);
  }

  std::uint32_t event_number = 0U;
  std::uint32_t num_samples = 0U;
  std::array<std::uint32_t, kHardwareChannels * kSamples> adc{};
  std::array<std::uint32_t, kHardwareChannels * kSamples> tot{};
  std::array<std::uint32_t, kHardwareChannels * kSamples> hamming{};
  std::array<Bool_t, kHardwareChannels> good{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress("good_channel_16i", good.data());
  tree->SetCacheSize(128LL * 1024LL * 1024LL);

  std::ofstream event_output(options.output + "/event_u32.bin",
                             std::ios::binary | std::ios::trunc);
  std::ofstream signal_output(options.output + "/baseline_signal_f64.bin",
                              std::ios::binary | std::ios::trunc);
  std::ofstream channel_output(options.output + "/channel_q_f32.bin",
                               std::ios::binary | std::ios::trunc);
  std::ofstream pedestal_output(options.output + "/channel_ped_f32.bin",
                                std::ios::binary | std::ios::trunc);
  std::ofstream unmapped_median_output(
      options.output + "/unmapped_median_f32.bin",
      std::ios::binary | std::ios::trunc);
  std::ofstream unmapped_mean_output(
      options.output + "/unmapped_mean_f32.bin",
      std::ios::binary | std::ios::trunc);
  std::ofstream unmapped_count_output(
      options.output + "/unmapped_count_u8.bin",
      std::ios::binary | std::ios::trunc);
  std::ofstream mapped_median_output(
      options.output + "/mapped_median_f32.bin",
      std::ios::binary | std::ios::trunc);
  std::ofstream outer_median_output(
      options.output + "/outer_median_f32.bin",
      std::ios::binary | std::ios::trunc);
  if (!event_output || !signal_output || !channel_output || !pedestal_output ||
      !unmapped_median_output || !unmapped_mean_output ||
      !unmapped_count_output || !mapped_median_output ||
      !outer_median_output) {
    throw std::runtime_error("cannot create binary cache in " + options.output);
  }

  std::ofstream weights(options.output + "/cluster_channels.csv");
  weights
      << "cluster_index,detector_channel,crystal,sipm,hardware_channel,"
         "half_asic,window_start,window_end,coefficient,"
         "missing_channel_correction,weight\n";
  weights << std::setprecision(15);
  for (std::size_t index = 0U; index < config.cluster_detectors.size(); ++index) {
    const Channel& channel =
        config.channels[static_cast<std::size_t>(
            config.cluster_detectors[index])];
    const int start = channel.crystal == 12 ? 5 : 6;
    const int end = channel.crystal == 12 ? 14 : 9;
    weights << index << ',' << channel.detector << ',' << channel.crystal << ','
            << channel.sipm << ',' << channel.hardware << ','
            << channel.hardware / 36 << ',' << start << ',' << end << ','
            << channel.coefficient << ',' << channel.correction << ','
            << channel.coefficient * channel.correction << '\n';
  }

  const long long total_entries = tree->GetEntries();
  long long selected_entries = 0;
  long long reject_num_samples = 0;
  long long reject_bad_channel = 0;
  long long reject_tot = 0;
  long long reject_hamming = 0;
  long long reject_saturation = 0;
  std::array<std::uint64_t, kGroups> monitor_count_sum{};
  std::array<std::uint64_t, kGroups> monitor_event_count{};

  std::array<float, 144> channel_q{};
  std::array<float, 144 * kPedestalSamples> channel_pedestal{};
  std::array<float, kGroups * kSamples> unmapped_median{};
  std::array<float, kGroups * kSamples> unmapped_mean{};
  std::array<std::uint8_t, kGroups> unmapped_count{};
  std::array<float, kGroups * kSamples> mapped_median{};
  std::array<float, kGroups * kSamples> outer_median{};

  for (long long entry = 0; entry < total_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read entry " + std::to_string(entry));
    }
    const bool bad_num_samples = num_samples < kSamples;
    bool bad_channel = false;
    bool has_tot = false;
    bool has_hamming = false;
    bool saturated = false;
    for (const Channel& channel : config.channels) {
      if (!channel.enabled) {
        continue;
      }
      const int hardware = channel.hardware;
      bad_channel =
          bad_channel || !good[static_cast<std::size_t>(hardware)];
      const std::size_t offset =
          static_cast<std::size_t>(hardware * kSamples);
      for (int sample = 0; sample < kSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || adc[cell] >= kAdcSaturation;
      }
    }
    reject_num_samples += static_cast<long long>(bad_num_samples);
    reject_bad_channel += static_cast<long long>(bad_channel);
    reject_tot += static_cast<long long>(has_tot);
    reject_hamming += static_cast<long long>(has_hamming);
    reject_saturation += static_cast<long long>(saturated);
    if (bad_num_samples || bad_channel || has_tot || has_hamming || saturated) {
      continue;
    }

    double baseline_signal = 0.0;
    for (std::size_t index = 0U; index < config.cluster_detectors.size();
         ++index) {
      const Channel& channel =
          config.channels[static_cast<std::size_t>(
              config.cluster_detectors[index])];
      const std::size_t offset =
          static_cast<std::size_t>(channel.hardware * kSamples);
      double pedestal = 0.0;
      for (int sample = 0; sample < kPedestalSamples; ++sample) {
        const float value = static_cast<float>(adc[offset + sample]);
        channel_pedestal[index * kPedestalSamples +
                         static_cast<std::size_t>(sample)] = value;
        pedestal += value;
      }
      pedestal /= kPedestalSamples;
      const int first = channel.crystal == 12 ? 5 : 6;
      const int last = channel.crystal == 12 ? 14 : 9;
      double integrated = 0.0;
      for (int sample = first; sample <= last; ++sample) {
        integrated += static_cast<double>(adc[offset + sample]) - pedestal;
      }
      channel_q[index] = static_cast<float>(integrated);
      baseline_signal +=
          channel.coefficient * channel.correction * integrated;
    }

    for (int group = 0; group < kGroups; ++group) {
      std::vector<int> valid_monitors;
      for (const int hardware :
           unmapped_by_group[static_cast<std::size_t>(group)]) {
        bool valid = true;
        const std::size_t offset =
            static_cast<std::size_t>(hardware * kSamples);
        for (int sample = 0; sample < kSamples; ++sample) {
          const std::size_t cell = offset + static_cast<std::size_t>(sample);
          valid = valid && tot[cell] == 0U && hamming[cell] == 0U &&
                  adc[cell] < kAdcSaturation;
        }
        if (valid) {
          valid_monitors.push_back(hardware);
        }
      }
      const std::size_t group_index = static_cast<std::size_t>(group);
      unmapped_count[group_index] = static_cast<std::uint8_t>(
          std::min<std::size_t>(valid_monitors.size(), 255U));
      monitor_count_sum[group_index] += valid_monitors.size();
      monitor_event_count[group_index] +=
          static_cast<std::uint64_t>(!valid_monitors.empty());
      for (int sample = 0; sample < kSamples; ++sample) {
        std::vector<float> values;
        values.reserve(valid_monitors.size());
        for (const int hardware : valid_monitors) {
          values.push_back(static_cast<float>(
              adc[static_cast<std::size_t>(hardware * kSamples + sample)]));
        }
        const std::size_t cell =
            static_cast<std::size_t>(group * kSamples + sample);
        unmapped_median[cell] = median(values);
        unmapped_mean[cell] = mean(values);

        values.clear();
        for (const int hardware :
             mapped_by_group[static_cast<std::size_t>(group)]) {
          values.push_back(static_cast<float>(
              adc[static_cast<std::size_t>(hardware * kSamples + sample)]));
        }
        mapped_median[cell] = median(values);

        values.clear();
        for (const int hardware :
             outer_by_group[static_cast<std::size_t>(group)]) {
          values.push_back(static_cast<float>(
              adc[static_cast<std::size_t>(hardware * kSamples + sample)]));
        }
        outer_median[cell] = median(values);
      }
    }

    write_binary(event_output, &event_number, 1U, "event number");
    write_binary(signal_output, &baseline_signal, 1U, "baseline signal");
    write_binary(channel_output, channel_q.data(), channel_q.size(),
                 "channel integrals");
    write_binary(pedestal_output, channel_pedestal.data(),
                 channel_pedestal.size(), "channel pedestal samples");
    write_binary(unmapped_median_output, unmapped_median.data(),
                 unmapped_median.size(), "unmapped medians");
    write_binary(unmapped_mean_output, unmapped_mean.data(),
                 unmapped_mean.size(), "unmapped means");
    write_binary(unmapped_count_output, unmapped_count.data(),
                 unmapped_count.size(), "unmapped counts");
    write_binary(mapped_median_output, mapped_median.data(),
                 mapped_median.size(), "mapped medians");
    write_binary(outer_median_output, outer_median.data(),
                 outer_median.size(), "outer medians");
    ++selected_entries;
  }

  std::ofstream summary(options.output + "/extraction_summary.csv");
  summary << "key,value\n"
          << "input," << options.input << '\n'
          << "total_entries," << total_entries << '\n'
          << "selected_entries," << selected_entries << '\n'
          << "reject_num_samples," << reject_num_samples << '\n'
          << "reject_bad_channel," << reject_bad_channel << '\n'
          << "reject_tot," << reject_tot << '\n'
          << "reject_hamming," << reject_hamming << '\n'
          << "reject_saturation," << reject_saturation << '\n'
          << "cluster_channels," << config.cluster_detectors.size() << '\n'
          << "samples," << kSamples << '\n'
          << "half_asic_groups," << kGroups << '\n';
  for (int group = 0; group < kGroups; ++group) {
    const double average =
        selected_entries == 0
            ? 0.0
            : static_cast<double>(
                  monitor_count_sum[static_cast<std::size_t>(group)]) /
                  static_cast<double>(selected_entries);
    const double available =
        selected_entries == 0
            ? 0.0
            : static_cast<double>(
                  monitor_event_count[static_cast<std::size_t>(group)]) /
                  static_cast<double>(selected_entries);
    summary << "group_" << group << "_unmapped_hardware,"
            << unmapped_by_group[static_cast<std::size_t>(group)].size() << '\n'
            << "group_" << group << "_average_valid_monitors," << average
            << '\n'
            << "group_" << group << "_monitor_available_fraction," << available
            << '\n';
  }

  std::cout << "Selected " << selected_entries << " / " << total_entries
            << " entries with the frozen Run-411 quality selection.\n"
            << "Feature cache written to " << options.output << '\n';
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto parsed = parse_options(argc, argv);
    if (parsed.second) {
      print_help(argv[0]);
      return 0;
    }
    SetErrorHandler(filtered_root_error_handler);
    return run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
