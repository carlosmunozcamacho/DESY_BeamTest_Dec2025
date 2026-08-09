/**
 * @file extract_pedestal_noise.cpp
 * @brief Extract a compact, channel-ordered cache for pedestal-noise studies.
 *
 * Inputs are an aligned pedestal-run ROOT tree and the detector mapping CSV.
 * Outputs in `--output` are ADC, validity, and event-number binary caches plus
 * extraction_summary.csv and channel_quality.csv for downstream noise plots.
 *
 * Build/run from the project root with `make build/extract_pedestal_noise` and
 * `./run_pedestal_noise_analysis.sh [RAW_ROOT] [OUTPUT_DIR]`; the wrapper first
 * aligns the input when necessary and then runs the Python reporting stage.
 * This cache extractor supports a detector-noise diagnostic and is not a
 * nominal reconstruction executable.
 */
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <TFile.h>
#include <TError.h>
#include <TSystem.h>
#include <TTree.h>

namespace {

constexpr int kHardwareChannels = 576;
constexpr int kDetectorChannels = 400;
constexpr int kSamples = 20;
constexpr std::uint32_t kAdcSaturation = 1023U;

struct Options {
  std::string input;
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string output = "outputs/pedestal_noise_run430/cache";
  std::string tree = "events";
  long long max_events = -1;
};

struct MappingRow {
  int fpga = -1;
  int asic = -1;
  int connector = -1;
  int crystal = -1;
  int sipm = -1;
  int channel = -1;
};

struct ChannelQuality {
  std::uint64_t events = 0;
  std::uint64_t valid = 0;
  std::uint64_t reject_good = 0;
  std::uint64_t reject_tot = 0;
  std::uint64_t reject_hamming = 0;
  std::uint64_t reject_saturation = 0;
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
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) {
    fields.push_back(trim(field));
  }
  return fields;
}

int parse_int(const std::string& value, const std::string& context) {
  std::size_t used = 0U;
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

std::vector<MappingRow> read_mapping(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open mapping CSV: " + path);
  }
  std::string line;
  if (!std::getline(input, line) ||
      split_csv(line) !=
          std::vector<std::string>({"FPGA", "ASIC", "Connector", "Crystal",
                                    "SiPM", "Channel"})) {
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
    if (fields.size() != 6U) {
      throw std::runtime_error("expected six mapping fields at " + path + ":" +
                               std::to_string(line_number));
    }
    const std::string context = path + ":" + std::to_string(line_number);
    MappingRow row{parse_int(fields[0], context),
                   parse_int(fields[1], context),
                   parse_int(fields[2], context),
                   parse_int(fields[3], context),
                   parse_int(fields[4], context),
                   parse_int(fields[5], context)};
    if (row.fpga < 0 || row.fpga >= 4 || row.asic < 0 || row.asic >= 2 ||
        row.connector < 0 || row.connector >= 4 || row.crystal < 0 ||
        row.crystal >= 25 || row.sipm < 0 || row.sipm >= 16 ||
        row.channel < 0 || row.channel >= kHardwareChannels) {
      throw std::runtime_error("out-of-range mapping value at " + context);
    }
    if (row.fpga != row.channel / 144 ||
        row.asic != (row.channel % 144) / 72) {
      throw std::runtime_error("mapping/hardware grouping mismatch at " +
                               context);
    }
    if (!detector_ids.insert({row.crystal, row.sipm}).second ||
        !hardware_channels.insert(row.channel).second) {
      throw std::runtime_error("duplicate detector or hardware channel at " +
                               context);
    }
    rows.push_back(row);
  }
  if (rows.size() != kDetectorChannels) {
    throw std::runtime_error("mapping must contain exactly 400 rows");
  }
  std::sort(rows.begin(), rows.end(),
            [](const MappingRow& lhs, const MappingRow& rhs) {
              return std::tie(lhs.crystal, lhs.sipm) <
                     std::tie(rhs.crystal, rhs.sipm);
            });
  for (int index = 0; index < kDetectorChannels; ++index) {
    if (rows[static_cast<std::size_t>(index)].crystal != index / 16 ||
        rows[static_cast<std::size_t>(index)].sipm != index % 16) {
      throw std::runtime_error(
          "mapping does not cover all crystal/SiPM pairs exactly once");
    }
  }
  return rows;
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
    } else if (argument == "--mapping") {
      options.mapping = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
    } else if (argument == "--tree") {
      options.tree = require_value(argc, argv, index);
    } else if (argument == "--max-events") {
      options.max_events =
          std::stoll(require_value(argc, argv, index));
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (!help && options.input.empty()) {
    throw std::runtime_error("--input is required");
  }
  if (options.max_events == 0 || options.max_events < -1) {
    throw std::runtime_error("--max-events must be -1 or positive");
  }
  return {options, help};
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " --input ALIGNED.root [options]\n\n"
      << "  --mapping FILE     Detector mapping CSV\n"
      << "  --output DIR       Binary cache directory\n"
      << "  --tree NAME        Input tree (default: events)\n"
      << "  --max-events N     Process at most N entries; -1 means all\n";
}

void require_branch(TTree& tree, const char* name) {
  if (tree.GetBranch(name) == nullptr) {
    throw std::runtime_error("missing branch '" + std::string(name) + "'");
  }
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

int run(const Options& options) {
  const auto mapping = read_mapping(options.mapping);
  if (gSystem->mkdir(options.output.c_str(), kTRUE) != 0 &&
      gSystem->AccessPathName(options.output.c_str())) {
    throw std::runtime_error("cannot create output directory: " +
                             options.output);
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
    require_branch(*tree, branch);
    tree->SetBranchStatus(branch, 1);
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
  tree->SetCacheSize(64LL * 1024LL * 1024LL);

  const long long total_entries = tree->GetEntries();
  const long long entries =
      options.max_events < 0 ? total_entries
                             : std::min(total_entries, options.max_events);
  std::ofstream adc_output(options.output + "/adc_u16.bin",
                           std::ios::binary | std::ios::trunc);
  std::ofstream valid_output(options.output + "/valid_u8.bin",
                             std::ios::binary | std::ios::trunc);
  std::ofstream event_output(options.output + "/event_u32.bin",
                             std::ios::binary | std::ios::trunc);
  if (!adc_output || !valid_output || !event_output) {
    throw std::runtime_error("cannot create binary cache files in " +
                             options.output);
  }

  std::array<std::uint16_t, kSamples * kDetectorChannels> ordered_adc{};
  std::array<std::uint8_t, kDetectorChannels> valid{};
  std::array<ChannelQuality, kDetectorChannels> quality{};
  std::uint64_t strict_events = 0U;
  std::uint64_t insufficient_samples = 0U;

  for (long long entry = 0; entry < entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read ROOT entry " +
                               std::to_string(entry));
    }
    const bool short_event = num_samples < kSamples;
    insufficient_samples += static_cast<std::uint64_t>(short_event);
    bool strict = !short_event;
    for (int detector = 0; detector < kDetectorChannels; ++detector) {
      const MappingRow& row = mapping[static_cast<std::size_t>(detector)];
      ChannelQuality& counts = quality[static_cast<std::size_t>(detector)];
      ++counts.events;
      const std::size_t offset =
          static_cast<std::size_t>(row.channel * kSamples);
      bool has_tot = false;
      bool has_hamming = false;
      bool saturated = false;
      for (int sample = 0; sample < kSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        const std::uint32_t value = adc[cell];
        ordered_adc[static_cast<std::size_t>(sample * kDetectorChannels +
                                             detector)] =
            static_cast<std::uint16_t>(
                std::min<std::uint32_t>(
                    value, std::numeric_limits<std::uint16_t>::max()));
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || value >= kAdcSaturation;
      }
      const bool bad_good = !good[static_cast<std::size_t>(row.channel)];
      counts.reject_good += static_cast<std::uint64_t>(bad_good);
      counts.reject_tot += static_cast<std::uint64_t>(has_tot);
      counts.reject_hamming += static_cast<std::uint64_t>(has_hamming);
      counts.reject_saturation += static_cast<std::uint64_t>(saturated);
      const bool channel_valid =
          !short_event && !bad_good && !has_tot && !has_hamming && !saturated;
      valid[static_cast<std::size_t>(detector)] =
          static_cast<std::uint8_t>(channel_valid);
      counts.valid += static_cast<std::uint64_t>(channel_valid);
      strict = strict && channel_valid;
    }
    strict_events += static_cast<std::uint64_t>(strict);
    write_binary(adc_output, ordered_adc.data(), ordered_adc.size(),
                 "ADC cache");
    write_binary(valid_output, valid.data(), valid.size(), "validity cache");
    write_binary(event_output, &event_number, 1U, "event-number cache");
  }

  std::ofstream summary(options.output + "/extraction_summary.csv");
  summary << "key,value\n"
          << "input_entries," << total_entries << '\n'
          << "events_written," << entries << '\n'
          << "strict_clean_events," << strict_events << '\n'
          << "insufficient_sample_events," << insufficient_samples << '\n'
          << "samples," << kSamples << '\n'
          << "detector_channels," << kDetectorChannels << '\n';

  std::ofstream channel_output(options.output + "/channel_quality.csv");
  channel_output
      << "physical_index,crystal,sipm,hardware_channel,fpga,asic,half_asic,"
         "block18,connector,events,valid,valid_fraction,reject_good,reject_tot,"
         "reject_hamming,reject_saturation\n";
  channel_output << std::setprecision(12);
  for (int detector = 0; detector < kDetectorChannels; ++detector) {
    const MappingRow& row = mapping[static_cast<std::size_t>(detector)];
    const ChannelQuality& counts = quality[static_cast<std::size_t>(detector)];
    const int local = row.channel % 144;
    const double fraction =
        counts.events == 0U
            ? 0.0
            : static_cast<double>(counts.valid) /
                  static_cast<double>(counts.events);
    channel_output
        << detector << ',' << row.crystal << ',' << row.sipm << ','
        << row.channel << ',' << row.fpga << ',' << row.asic << ','
        << (local % 72) / 36 << ',' << (local % 72) / 18 << ','
        << row.connector << ',' << counts.events << ',' << counts.valid << ','
        << fraction << ',' << counts.reject_good << ',' << counts.reject_tot
        << ',' << counts.reject_hamming << ',' << counts.reject_saturation
        << '\n';
  }

  std::cout << "Extracted " << entries << " aligned events; " << strict_events
            << " pass the common 400-channel clean selection.\n"
            << "Cache written to " << options.output << '\n';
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
