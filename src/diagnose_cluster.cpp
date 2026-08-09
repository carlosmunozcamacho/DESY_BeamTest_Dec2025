/*
 * Baseline validation/diagnostic stage for low-energy cluster reconstruction.
 * It applies frozen per-channel calibration and channel policies to beam and
 * pedestal ROOT runs, reconstructs corrected crystal signals, fits a reference
 * peak, scans all 2^8 subsets around the central crystal, and decomposes signal
 * and pedestal covariance with even/odd stability checks.
 * Inputs: mapping and calibration CSVs plus signal/pedestal event trees.
 * Outputs: cluster/covariance/variance CSVs, cluster_diagnostics.root, and a
 * PDF/PNG report under --output; it does not rewrite event data.
 * Build/run: `make build/diagnose_cluster`; `./build/diagnose_cluster --help`.
 */
#define ADC_CALIBRATION_NO_MAIN
#include "calibrate_adc.cpp"
#undef ADC_CALIBRATION_NO_MAIN

#include "cluster_diagnostics.hpp"
#include "energy_reconstruction.hpp"

#include <TGraph.h>
#include <TGraphErrors.h>
#include <TProfile.h>

#include <bitset>

namespace cluster_diagnostics_app {

constexpr int kCrystalCount = 25;
constexpr int kChannelsPerCrystal = 16;
constexpr int kDetectorChannelCount = kCrystalCount * kChannelsPerCrystal;
constexpr int kHardwareChannelCount = 576;

struct DiagnosticOptions {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string calibration =
      "outputs/adc_s3_s16_gaussian/channel_calibration.csv";
  std::string detailed_calibration =
      "outputs/adc_s3_s16_gaussian/calibration.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output = "outputs/run411_cluster_diagnostics";
  std::string tree = "events";
  int signal_run = 411;
  int pedestal_run = 430;
  int central_crystal = 12;
  std::vector<int> neighbors = {6, 7, 8, 11, 13, 16, 17, 18};
  int window_start = 3;
  int window_end = 16;
  int pedestal_samples = 3;
  double fit_window_sigma = 2.0;
  double strict_resolution = 0.15;
  long long max_events = -1;
  cluster_diagnostics::CoefficientMode coefficient_mode =
      cluster_diagnostics::CoefficientMode::final;
  bool run_valid_policy = true;
  bool run_strict_policy = true;
  bool output_explicit = false;
};

struct DiagnosticChannel {
  MappingRow mapping;
  int detector_channel = -1;
  double coefficient = std::numeric_limits<double>::quiet_NaN();
  double fractional_resolution = std::numeric_limits<double>::quiet_NaN();
  bool fit_valid = false;
  bool coefficient_recommended = false;
};

struct PolicyDefinition {
  std::string key;
  std::string label;
  std::array<bool, kDetectorChannelCount> enabled{};
  std::array<int, kCrystalCount> enabled_per_crystal{};
  std::array<double, kCrystalCount> correction_per_crystal{};
  std::vector<int> active_crystals;
};

struct DetectorEvent {
  std::uint32_t event_number = 0;
  std::array<double, kCrystalCount> crystal_signal{};
};

struct RunSelectionCounts {
  long long processed = 0;
  long long selected = 0;
  long long reject_num_samples = 0;
  long long reject_bad_channel = 0;
  long long reject_tot = 0;
  long long reject_hamming = 0;
  long long reject_saturation = 0;
};

struct PolicyRunData {
  int run = -1;
  std::string input_file;
  long long total_entries = 0;
  RunSelectionCounts counts;
  std::vector<DetectorEvent> events;
};

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --mapping FILE              Detector mapping CSV\n"
      << "  --calibration FILE          Compact channel calibration CSV\n"
      << "  --detailed-calibration FILE Detailed calibration CSV for local mode\n"
      << "  --coefficient-mode MODE     final or local (default: final)\n"
      << "  --input-template PATH       printf-style ROOT input path\n"
      << "  --output DIR                Dedicated diagnostic output\n"
      << "  --tree NAME                 Input TTree (default: events)\n"
      << "  --signal-run N              Beam run (default: 411)\n"
      << "  --pedestal-run N            Pedestal run (default: 430)\n"
      << "  --central-crystal N         Central crystal (default: 12)\n"
      << "  --neighbors LIST            Eight comma-separated neighbors\n"
      << "  --window-start N            First integrated sample, inclusive\n"
      << "  --window-end N              Last integrated sample, inclusive\n"
      << "  --pedestal-samples N        Mean of ADC samples [0,N-1]\n"
      << "  --fit-window-sigma X        Gaussian half-range in sigma\n"
      << "  --strict-resolution X       Strict calibration resolution limit\n"
      << "  --policies MODE             both, valid, or strict (default: both)\n"
      << "  --max-events N              Maximum events per input; -1 means all\n"
      << "  --help                      Show this help\n";
}

std::vector<int> parse_crystal_list(const std::string& value,
                                    const std::string& context) {
  const auto fields = split_csv(value);
  std::vector<int> result;
  result.reserve(fields.size());
  for (const auto& field : fields) {
    result.push_back(parse_int(field, context));
  }
  return result;
}

std::pair<DiagnosticOptions, bool> parse_options(const int argc, char** argv) {
  DiagnosticOptions options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--mapping") {
      options.mapping = require_value(argc, argv, index);
    } else if (argument == "--calibration") {
      options.calibration = require_value(argc, argv, index);
    } else if (argument == "--detailed-calibration") {
      options.detailed_calibration = require_value(argc, argv, index);
    } else if (argument == "--coefficient-mode") {
      options.coefficient_mode = cluster_diagnostics::parse_coefficient_mode(
          require_value(argc, argv, index));
    } else if (argument == "--input-template") {
      options.input_template = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
      options.output_explicit = true;
    } else if (argument == "--tree") {
      options.tree = require_value(argc, argv, index);
    } else if (argument == "--signal-run") {
      options.signal_run =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--pedestal-run") {
      options.pedestal_run =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--central-crystal") {
      options.central_crystal =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--neighbors") {
      options.neighbors =
          parse_crystal_list(require_value(argc, argv, index), argument);
    } else if (argument == "--window-start") {
      options.window_start =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--window-end") {
      options.window_end =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--pedestal-samples") {
      options.pedestal_samples =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--fit-window-sigma") {
      options.fit_window_sigma =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--strict-resolution") {
      options.strict_resolution =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.max_events =
          std::stoll(require_value(argc, argv, index));
    } else if (argument == "--policies") {
      const std::string mode = require_value(argc, argv, index);
      if (mode == "both") {
        options.run_valid_policy = true;
        options.run_strict_policy = true;
      } else if (mode == "valid") {
        options.run_valid_policy = true;
        options.run_strict_policy = false;
      } else if (mode == "strict") {
        options.run_valid_policy = false;
        options.run_strict_policy = true;
      } else {
        throw std::runtime_error("--policies must be both, valid, or strict");
      }
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }

  if (options.signal_run < 0 || options.pedestal_run < 0) {
    throw std::runtime_error("run numbers must be non-negative");
  }
  if (options.central_crystal < 0 ||
      options.central_crystal >= kCrystalCount) {
    throw std::runtime_error("--central-crystal must be between 0 and 24");
  }
  energy_reconstruction::validate_crystal_list(options.neighbors,
                                                kCrystalCount);
  if (options.neighbors.size() != 8U ||
      std::find(options.neighbors.begin(), options.neighbors.end(),
                options.central_crystal) != options.neighbors.end()) {
    throw std::runtime_error(
        "--neighbors must contain eight unique crystals excluding the center");
  }
  for (const int neighbor : options.neighbors) {
    const int dx = std::abs(neighbor % 5 - options.central_crystal % 5);
    const int dy = std::abs(neighbor / 5 - options.central_crystal / 5);
    if (dx > 1 || dy > 1 || dx + dy == 0) {
      throw std::runtime_error(
          "--neighbors must be the geometric eight-neighbor ring");
    }
  }
  adc_calibration::validate_window(options.window_start, options.window_end);
  adc_calibration::validate_pedestal_samples(options.pedestal_samples,
                                              options.window_start);
  if (options.fit_window_sigma < 1.0 || options.fit_window_sigma > 4.0) {
    throw std::runtime_error("--fit-window-sigma must be between 1 and 4");
  }
  if (!(options.strict_resolution >= 0.0) ||
      !std::isfinite(options.strict_resolution)) {
    throw std::runtime_error(
        "--strict-resolution must be finite and non-negative");
  }
  if (options.max_events == 0 || options.max_events < -1) {
    throw std::runtime_error("--max-events must be positive or -1");
  }
  if (!options.output_explicit) {
    options.output = "outputs/run" + std::to_string(options.signal_run) +
                     "_cluster_diagnostics" +
                     (options.coefficient_mode ==
                              cluster_diagnostics::CoefficientMode::local
                          ? "_local"
                          : "");
  }
  return {options, help};
}

std::size_t required_column(const std::map<std::string, std::size_t>& columns,
                            const std::string& name,
                            const std::string& path) {
  const auto found = columns.find(name);
  if (found == columns.end()) {
    throw std::runtime_error("missing column '" + name + "' in " + path);
  }
  return found->second;
}

double parse_csv_number(const std::string& value,
                        const std::string& context) {
  std::size_t used = 0U;
  double result = 0.0;
  try {
    result = std::stod(value, &used);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid number '" + value + "' in " + context);
  }
  if (used != value.size() || std::isinf(result)) {
    throw std::runtime_error("invalid number '" + value + "' in " + context);
  }
  return result;
}

bool parse_csv_bool(const std::string& value, const std::string& context) {
  if (value == "0") {
    return false;
  }
  if (value == "1") {
    return true;
  }
  throw std::runtime_error("expected 0 or 1 in " + context);
}

std::vector<DiagnosticChannel> read_calibration(
    const DiagnosticOptions& options,
    const std::vector<MappingRow>& mapping) {
  std::ifstream input(options.calibration);
  if (!input) {
    throw std::runtime_error("cannot open calibration CSV: " +
                             options.calibration);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty calibration CSV: " + options.calibration);
  }
  const auto header = split_csv(line);
  std::map<std::string, std::size_t> columns;
  for (std::size_t index = 0; index < header.size(); ++index) {
    if (!columns.emplace(header[index], index).second) {
      throw std::runtime_error("duplicate calibration column: " +
                               header[index]);
    }
  }
  const std::vector<std::string> required = {
      "detector_channel", "crystal", "sipm", "hardware_channel", "fpga",
      "asic", "connector", "calibration_coefficient",
      "fit_sigma_over_mean", "fit_valid", "coefficient_recommended"};
  for (const auto& name : required) {
    required_column(columns, name, options.calibration);
  }

  std::vector<DiagnosticChannel> channels(
      static_cast<std::size_t>(kDetectorChannelCount));
  std::array<bool, kDetectorChannelCount> seen{};
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != header.size()) {
      throw std::runtime_error(options.calibration + ":" +
                               std::to_string(line_number) +
                               " has the wrong number of fields");
    }
    const std::string context =
        options.calibration + ":" + std::to_string(line_number);
    auto field = [&](const std::string& name) -> const std::string& {
      return fields[required_column(columns, name, options.calibration)];
    };
    DiagnosticChannel channel;
    channel.detector_channel =
        parse_int(field("detector_channel"), context);
    if (channel.detector_channel < 0 ||
        channel.detector_channel >= kDetectorChannelCount ||
        seen[static_cast<std::size_t>(channel.detector_channel)]) {
      throw std::runtime_error("duplicate or invalid detector channel at " +
                               context);
    }
    seen[static_cast<std::size_t>(channel.detector_channel)] = true;
    channel.mapping.crystal = parse_int(field("crystal"), context);
    channel.mapping.sipm = parse_int(field("sipm"), context);
    channel.mapping.channel = parse_int(field("hardware_channel"), context);
    channel.mapping.fpga = parse_int(field("fpga"), context);
    channel.mapping.asic = parse_int(field("asic"), context);
    channel.mapping.connector = parse_int(field("connector"), context);
    channel.coefficient =
        parse_csv_number(field("calibration_coefficient"), context);
    channel.fractional_resolution =
        parse_csv_number(field("fit_sigma_over_mean"), context);
    channel.fit_valid = parse_csv_bool(field("fit_valid"), context);
    channel.coefficient_recommended =
        parse_csv_bool(field("coefficient_recommended"), context);

    const auto& expected =
        mapping[static_cast<std::size_t>(channel.detector_channel)];
    if (channel.detector_channel !=
            channel.mapping.crystal * kChannelsPerCrystal +
                channel.mapping.sipm ||
        std::tie(channel.mapping.crystal, channel.mapping.sipm,
                 channel.mapping.channel, channel.mapping.fpga,
                 channel.mapping.asic, channel.mapping.connector) !=
            std::tie(expected.crystal, expected.sipm, expected.channel,
                     expected.fpga, expected.asic, expected.connector)) {
      throw std::runtime_error("mapping/calibration mismatch at " + context);
    }
    channels[static_cast<std::size_t>(channel.detector_channel)] = channel;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error(
        "calibration CSV must contain every detector channel 0-399");
  }
  return channels;
}

void apply_local_coefficients(
    const DiagnosticOptions& options,
    const std::vector<MappingRow>& mapping,
    std::vector<DiagnosticChannel>& channels) {
  std::ifstream input(options.detailed_calibration);
  if (!input) {
    throw std::runtime_error("cannot open detailed calibration CSV: " +
                             options.detailed_calibration);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty detailed calibration CSV: " +
                             options.detailed_calibration);
  }
  const auto header = split_csv(line);
  std::map<std::string, std::size_t> columns;
  for (std::size_t index = 0; index < header.size(); ++index) {
    if (!columns.emplace(header[index], index).second) {
      throw std::runtime_error("duplicate detailed calibration column: " +
                               header[index]);
    }
  }
  const std::vector<std::string> required = {
      "crystal", "sipm", "channel", "FPGA", "ASIC", "Connector",
      "calibratable", "local_coefficient"};
  for (const auto& name : required) {
    required_column(columns, name, options.detailed_calibration);
  }

  std::array<bool, kDetectorChannelCount> seen{};
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != header.size()) {
      throw std::runtime_error(options.detailed_calibration + ":" +
                               std::to_string(line_number) +
                               " has the wrong number of fields");
    }
    const std::string context =
        options.detailed_calibration + ":" + std::to_string(line_number);
    auto field = [&](const std::string& name) -> const std::string& {
      return fields[required_column(columns, name,
                                    options.detailed_calibration)];
    };
    MappingRow row;
    row.crystal = parse_int(field("crystal"), context);
    row.sipm = parse_int(field("sipm"), context);
    row.channel = parse_int(field("channel"), context);
    row.fpga = parse_int(field("FPGA"), context);
    row.asic = parse_int(field("ASIC"), context);
    row.connector = parse_int(field("Connector"), context);
    if (row.crystal < 0 || row.crystal >= kCrystalCount || row.sipm < 0 ||
        row.sipm >= kChannelsPerCrystal) {
      throw std::runtime_error("invalid crystal or SiPM at " + context);
    }
    const int detector_channel =
        row.crystal * kChannelsPerCrystal + row.sipm;
    if (seen[static_cast<std::size_t>(detector_channel)]) {
      throw std::runtime_error("duplicate detector channel at " + context);
    }
    seen[static_cast<std::size_t>(detector_channel)] = true;
    const auto& expected =
        mapping[static_cast<std::size_t>(detector_channel)];
    if (std::tie(row.crystal, row.sipm, row.channel, row.fpga, row.asic,
                 row.connector) !=
        std::tie(expected.crystal, expected.sipm, expected.channel,
                 expected.fpga, expected.asic, expected.connector)) {
      throw std::runtime_error("mapping/detailed-calibration mismatch at " +
                               context);
    }

    const bool calibratable =
        parse_csv_bool(field("calibratable"), context);
    const double local_coefficient =
        parse_csv_number(field("local_coefficient"), context);
    auto& channel = channels[static_cast<std::size_t>(detector_channel)];
    if (calibratable != channel.fit_valid) {
      throw std::runtime_error(
          "compact/detailed fit-validity mismatch at " + context);
    }
    if (calibratable &&
        (!(local_coefficient > 0.0) || !std::isfinite(local_coefficient))) {
      throw std::runtime_error("invalid local coefficient at " + context);
    }
    if (!calibratable && std::isfinite(local_coefficient)) {
      throw std::runtime_error(
          "non-calibratable channel has a finite local coefficient at " +
          context);
    }
    channel.coefficient = calibratable
                              ? local_coefficient
                              : std::numeric_limits<double>::quiet_NaN();
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error(
        "detailed calibration CSV must contain every detector channel 0-399");
  }
}

std::vector<PolicyDefinition> make_policies(
    const DiagnosticOptions& options,
    const std::vector<DiagnosticChannel>& channels) {
  std::vector<PolicyDefinition> policies;
  if (options.run_valid_policy) {
    PolicyDefinition policy;
    policy.key = "valid";
    policy.label = "All valid calibration coefficients";
    policies.push_back(policy);
  }
  if (options.run_strict_policy) {
    PolicyDefinition policy;
    policy.key = "recommended_res15";
    policy.label = "Recommended fits with calibration resolution <= 15%";
    policies.push_back(policy);
  }
  for (auto& policy : policies) {
    const bool strict = policy.key == "recommended_res15";
    for (const auto& channel : channels) {
      const bool enabled = energy_reconstruction::channel_eligible(
          channel.fit_valid, channel.coefficient_recommended,
          channel.coefficient, channel.fractional_resolution,
          strict ? energy_reconstruction::ChannelPolicy::recommended
                 : energy_reconstruction::ChannelPolicy::valid,
          strict ? options.strict_resolution
                 : std::numeric_limits<double>::infinity());
      policy.enabled[static_cast<std::size_t>(channel.detector_channel)] =
          enabled;
      if (enabled) {
        ++policy.enabled_per_crystal[
            static_cast<std::size_t>(channel.mapping.crystal)];
      }
    }
    for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
      const int enabled = policy.enabled_per_crystal[
          static_cast<std::size_t>(crystal)];
      if (enabled > 0) {
        policy.correction_per_crystal[static_cast<std::size_t>(crystal)] =
            energy_reconstruction::missing_channel_scale(
                enabled, kChannelsPerCrystal);
        policy.active_crystals.push_back(crystal);
      } else {
        policy.correction_per_crystal[static_cast<std::size_t>(crystal)] =
            std::numeric_limits<double>::quiet_NaN();
      }
    }
    if (policy.enabled_per_crystal[
            static_cast<std::size_t>(options.central_crystal)] == 0) {
      throw std::runtime_error("central crystal has no channels for policy " +
                               policy.key);
    }
    for (const int neighbor : options.neighbors) {
      if (policy.enabled_per_crystal[static_cast<std::size_t>(neighbor)] == 0) {
        throw std::runtime_error("3x3 neighbor crystal " +
                                 std::to_string(neighbor) +
                                 " has no channels for policy " + policy.key);
      }
    }
  }
  return policies;
}

std::vector<PolicyRunData> scan_run(
    const DiagnosticOptions& options,
    const int run,
    const std::vector<DiagnosticChannel>& channels,
    const std::vector<PolicyDefinition>& policies) {
  const std::string input_file = format_input_path(options.input_template, run);
  std::unique_ptr<TFile> input(TFile::Open(input_file.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open ROOT file: " + input_file);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("cannot find tree '" + options.tree + "' in " +
                             input_file);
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
  const std::vector<std::string> enabled_branches = {
      "event_number", "num_samples", "adc", "tot", "hamming",
      good_branch};
  for (const std::string& branch : enabled_branches) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }

  std::uint32_t event_number = 0;
  std::uint32_t num_samples = 0;
  std::array<std::uint32_t,
             kHardwareChannelCount * adc_calibration::kNumSamples>
      adc{};
  std::array<std::uint32_t,
             kHardwareChannelCount * adc_calibration::kNumSamples>
      tot{};
  std::array<std::uint32_t,
             kHardwareChannelCount * adc_calibration::kNumSamples>
      hamming{};
  std::array<Bool_t, kHardwareChannelCount> good{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(64LL * 1024LL * 1024LL);

  std::vector<PolicyRunData> results(policies.size());
  const long long total_entries = tree->GetEntries();
  const long long processed_entries =
      options.max_events < 0
          ? total_entries
          : std::min(total_entries, options.max_events);
  for (auto& result : results) {
    result.run = run;
    result.input_file = input_file;
    result.total_entries = total_entries;
    result.events.reserve(static_cast<std::size_t>(processed_entries));
  }

  for (long long entry = 0; entry < processed_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read entry " +
                               std::to_string(entry) + " from " + input_file);
    }
    std::vector<std::array<double, kCrystalCount>> crystal_sums(
        policies.size());
    std::vector<std::array<bool, kCrystalCount>> bad_channel(policies.size());
    std::vector<std::array<bool, kCrystalCount>> has_tot(policies.size());
    std::vector<std::array<bool, kCrystalCount>> has_hamming(policies.size());
    std::vector<std::array<bool, kCrystalCount>> saturated(policies.size());

    for (const auto& channel : channels) {
      bool used = false;
      for (std::size_t policy = 0; policy < policies.size(); ++policy) {
        used = used || policies[policy].enabled[
                           static_cast<std::size_t>(channel.detector_channel)];
      }
      if (!used) {
        continue;
      }
      const std::size_t hardware =
          static_cast<std::size_t>(channel.mapping.channel);
      const std::size_t crystal =
          static_cast<std::size_t>(channel.mapping.crystal);
      const std::size_t offset =
          hardware * static_cast<std::size_t>(adc_calibration::kNumSamples);
      bool channel_tot = false;
      bool channel_hamming = false;
      bool channel_saturated = false;
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        channel_tot = channel_tot || tot[cell] != 0U;
        channel_hamming = channel_hamming || hamming[cell] != 0U;
        channel_saturated = channel_saturated || adc[cell] >= kAdcSaturation;
      }
      const double signal =
          channel.coefficient * adc_calibration::integrate_signal(
                                    adc.data() + offset, options.window_start,
                                    options.window_end,
                                    options.pedestal_samples);
      for (std::size_t policy = 0; policy < policies.size(); ++policy) {
        if (!policies[policy].enabled[
                static_cast<std::size_t>(channel.detector_channel)]) {
          continue;
        }
        crystal_sums[policy][crystal] += signal;
        bad_channel[policy][crystal] =
            bad_channel[policy][crystal] || !good[hardware];
        has_tot[policy][crystal] =
            has_tot[policy][crystal] || channel_tot;
        has_hamming[policy][crystal] =
            has_hamming[policy][crystal] || channel_hamming;
        saturated[policy][crystal] =
            saturated[policy][crystal] || channel_saturated;
      }
    }

    const bool bad_num_samples =
        num_samples < static_cast<std::uint32_t>(adc_calibration::kNumSamples);
    for (std::size_t policy = 0; policy < policies.size(); ++policy) {
      auto& result = results[policy];
      ++result.counts.processed;
      bool event_bad_channel = false;
      bool event_tot = false;
      bool event_hamming = false;
      bool event_saturated = false;
      for (const int crystal_number : policies[policy].active_crystals) {
        const std::size_t crystal =
            static_cast<std::size_t>(crystal_number);
        event_bad_channel = event_bad_channel || bad_channel[policy][crystal];
        event_tot = event_tot || has_tot[policy][crystal];
        event_hamming = event_hamming || has_hamming[policy][crystal];
        event_saturated = event_saturated || saturated[policy][crystal];
      }
      result.counts.reject_num_samples += bad_num_samples;
      result.counts.reject_bad_channel += event_bad_channel;
      result.counts.reject_tot += event_tot;
      result.counts.reject_hamming += event_hamming;
      result.counts.reject_saturation += event_saturated;
      if (bad_num_samples || event_bad_channel || event_tot || event_hamming ||
          event_saturated) {
        continue;
      }
      DetectorEvent event;
      event.event_number = event_number;
      for (const int crystal_number : policies[policy].active_crystals) {
        const std::size_t crystal =
            static_cast<std::size_t>(crystal_number);
        event.crystal_signal[crystal] =
            crystal_sums[policy][crystal] *
            policies[policy].correction_per_crystal[crystal];
      }
      result.events.push_back(event);
      ++result.counts.selected;
    }
  }
  return results;
}

double gaussian_resolution(const GaussianFitResult& fit) {
  return fit.valid && fit.mean > 0.0
             ? fit.sigma / fit.mean
             : std::numeric_limits<double>::quiet_NaN();
}

double gaussian_resolution_error(const GaussianFitResult& fit) {
  if (!fit.valid || !(fit.mean > 0.0) || !(fit.sigma > 0.0) ||
      !(fit.mean_error >= 0.0) || !(fit.sigma_error >= 0.0)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double resolution = gaussian_resolution(fit);
  return resolution *
         std::sqrt(std::pow(fit.sigma_error / fit.sigma, 2) +
                   std::pow(fit.mean_error / fit.mean, 2));
}

std::string crystal_list_string(const std::vector<int>& crystals,
                                const char separator = ';') {
  std::ostringstream output;
  for (std::size_t index = 0; index < crystals.size(); ++index) {
    if (index != 0U) {
      output << separator;
    }
    output << crystals[index];
  }
  return output.str();
}

std::vector<double> collect_sum(
    const std::vector<DetectorEvent>& events,
    const cluster_diagnostics::CrystalMask& mask,
    const int parity = -1) {
  std::vector<double> values;
  values.reserve(events.size());
  for (const auto& event : events) {
    if (parity >= 0 &&
        static_cast<int>(event.event_number % 2U) != parity) {
      continue;
    }
    values.push_back(
        cluster_diagnostics::sum_crystals(event.crystal_signal, mask));
  }
  return values;
}

cluster_diagnostics::CrystalMask make_mask(
    const std::vector<int>& crystals) {
  cluster_diagnostics::CrystalMask mask;
  for (const int crystal : crystals) {
    mask.set(static_cast<std::size_t>(crystal));
  }
  return mask;
}

double covariance_of_sums(
    const cluster_diagnostics::RunningCovariance<kCrystalCount>& covariance,
    const std::vector<int>& first,
    const std::vector<int>& second) {
  double result = 0.0;
  for (const int row : first) {
    for (const int column : second) {
      result += covariance.covariance(static_cast<std::size_t>(row),
                                      static_cast<std::size_t>(column));
    }
  }
  return result;
}

double mean_of_sum(
    const cluster_diagnostics::RunningCovariance<kCrystalCount>& covariance,
    const std::vector<int>& crystals) {
  double result = 0.0;
  for (const int crystal : crystals) {
    result += covariance.mean(static_cast<std::size_t>(crystal));
  }
  return result;
}

struct ConfigurationResult {
  std::uint16_t neighbor_bits = 0U;
  cluster_diagnostics::CrystalMask mask;
  std::vector<int> crystals;
  std::size_t number_of_neighbors = 0U;
  GaussianFitResult fit;
  GaussianFitResult even_fit;
  GaussianFitResult odd_fit;
  double resolution = std::numeric_limits<double>::quiet_NaN();
  double resolution_error = std::numeric_limits<double>::quiet_NaN();
  double even_resolution = std::numeric_limits<double>::quiet_NaN();
  double odd_resolution = std::numeric_limits<double>::quiet_NaN();
  double reference_peak_r68 = std::numeric_limits<double>::quiet_NaN();
  double reference_peak_rms90 = std::numeric_limits<double>::quiet_NaN();
  double containment = std::numeric_limits<double>::quiet_NaN();
  double pedestal_mean = std::numeric_limits<double>::quiet_NaN();
  double pedestal_rms = std::numeric_limits<double>::quiet_NaN();
  double pedestal_robust_sigma = std::numeric_limits<double>::quiet_NaN();
  double pedestal_variance_fraction =
      std::numeric_limits<double>::quiet_NaN();
  bool selected_even_best = false;
};

struct VarianceTerms {
  double central_mean = 0.0;
  double ring_mean = 0.0;
  double sum_mean = 0.0;
  double central_variance = 0.0;
  double ring_variance = 0.0;
  double twice_covariance = 0.0;
  double sum_variance = 0.0;
  double correlation = std::numeric_limits<double>::quiet_NaN();
};

struct PolicyAnalysis {
  const PolicyDefinition* policy = nullptr;
  const PolicyRunData* signal = nullptr;
  const PolicyRunData* pedestal = nullptr;
  std::vector<int> reference_crystals;
  cluster_diagnostics::CrystalMask reference_mask;
  GaussianFitResult reference_fit;
  std::vector<double> reference_signals;
  std::vector<const DetectorEvent*> reference_peak_events;
  cluster_diagnostics::RunningCovariance<kCrystalCount> signal_covariance;
  cluster_diagnostics::RunningCovariance<kCrystalCount> pedestal_covariance;
  std::vector<ConfigurationResult> configurations;
  VarianceTerms signal_terms;
  VarianceTerms pedestal_terms;
  std::vector<double> central_peak_signals;
  std::vector<double> ring_peak_signals;
  std::vector<double> cluster_peak_signals;
  std::vector<double> outer_peak_signals;
};

VarianceTerms make_variance_terms(
    const cluster_diagnostics::RunningCovariance<kCrystalCount>& covariance,
    const std::vector<int>& central,
    const std::vector<int>& ring) {
  VarianceTerms terms;
  terms.central_mean = mean_of_sum(covariance, central);
  terms.ring_mean = mean_of_sum(covariance, ring);
  terms.sum_mean = terms.central_mean + terms.ring_mean;
  terms.central_variance = covariance.variance_of_sum(central);
  terms.ring_variance = covariance.variance_of_sum(ring);
  terms.twice_covariance = 2.0 * covariance_of_sums(covariance, central, ring);
  std::vector<int> combined = central;
  combined.insert(combined.end(), ring.begin(), ring.end());
  terms.sum_variance = covariance.variance_of_sum(combined);
  const double denominator =
      std::sqrt(std::max(0.0, terms.central_variance) *
                std::max(0.0, terms.ring_variance));
  terms.correlation =
      denominator > 0.0 ? 0.5 * terms.twice_covariance / denominator
                        : std::numeric_limits<double>::quiet_NaN();
  const double closure = terms.central_variance + terms.ring_variance +
                         terms.twice_covariance;
  const double tolerance = 1.0e-9 * std::max(1.0, std::abs(terms.sum_variance));
  if (std::abs(closure - terms.sum_variance) > tolerance) {
    throw std::runtime_error("variance decomposition failed algebraic closure");
  }
  return terms;
}

PolicyAnalysis analyze_policy(
    const DiagnosticOptions& options,
    const PolicyDefinition& policy,
    const PolicyRunData& signal,
    const PolicyRunData& pedestal) {
  if (signal.events.size() < 500U) {
    throw std::runtime_error("not enough clean signal events for " +
                             policy.key);
  }
  if (pedestal.events.size() < 100U) {
    throw std::runtime_error("not enough clean pedestal events for " +
                             policy.key);
  }
  PolicyAnalysis analysis;
  analysis.policy = &policy;
  analysis.signal = &signal;
  analysis.pedestal = &pedestal;
  analysis.reference_crystals = policy.active_crystals;
  analysis.reference_mask = make_mask(analysis.reference_crystals);
  analysis.reference_signals =
      collect_sum(signal.events, analysis.reference_mask);
  analysis.reference_fit = fit_high_energy_peak(
      analysis.reference_signals, options.fit_window_sigma,
      "diagnostic_reference_" + policy.key);
  if (!analysis.reference_fit.valid) {
    throw std::runtime_error("invalid reference peak fit for policy " +
                             policy.key);
  }

  for (const auto& event : signal.events) {
    const double reference = cluster_diagnostics::sum_crystals(
        event.crystal_signal, analysis.reference_mask);
    if (reference < analysis.reference_fit.range_low ||
        reference > analysis.reference_fit.range_high) {
      continue;
    }
    analysis.reference_peak_events.push_back(&event);
    analysis.signal_covariance.add(event.crystal_signal);
  }
  for (const auto& event : pedestal.events) {
    analysis.pedestal_covariance.add(event.crystal_signal);
  }
  if (analysis.reference_peak_events.size() < 500U) {
    throw std::runtime_error("not enough reference-peak events for " +
                             policy.key);
  }

  const std::vector<int> central = {options.central_crystal};
  analysis.signal_terms = make_variance_terms(
      analysis.signal_covariance, central, options.neighbors);
  analysis.pedestal_terms = make_variance_terms(
      analysis.pedestal_covariance, central, options.neighbors);
  std::vector<int> cluster = central;
  cluster.insert(cluster.end(), options.neighbors.begin(),
                 options.neighbors.end());
  std::vector<int> outer;
  for (const int crystal : policy.active_crystals) {
    if (std::find(cluster.begin(), cluster.end(), crystal) == cluster.end()) {
      outer.push_back(crystal);
    }
  }
  analysis.central_peak_signals.reserve(analysis.reference_peak_events.size());
  analysis.ring_peak_signals.reserve(analysis.reference_peak_events.size());
  analysis.cluster_peak_signals.reserve(analysis.reference_peak_events.size());
  analysis.outer_peak_signals.reserve(analysis.reference_peak_events.size());
  for (const auto* event : analysis.reference_peak_events) {
    const double central_signal = cluster_diagnostics::sum_crystals(
        event->crystal_signal, central);
    const double ring_signal = cluster_diagnostics::sum_crystals(
        event->crystal_signal, options.neighbors);
    analysis.central_peak_signals.push_back(central_signal);
    analysis.ring_peak_signals.push_back(ring_signal);
    analysis.cluster_peak_signals.push_back(central_signal + ring_signal);
    analysis.outer_peak_signals.push_back(cluster_diagnostics::sum_crystals(
        event->crystal_signal, outer));
  }

  std::array<int, cluster_diagnostics::kNeighborCount> neighbors{};
  std::copy(options.neighbors.begin(), options.neighbors.end(),
            neighbors.begin());
  const auto subsets = cluster_diagnostics::enumerate_neighbor_subsets(
      options.central_crystal, neighbors);
  analysis.configurations.reserve(subsets.size());
  for (const auto& subset : subsets) {
    ConfigurationResult configuration;
    configuration.neighbor_bits = subset.neighbor_bits;
    configuration.mask = subset.mask;
    configuration.crystals = subset.crystals;
    configuration.number_of_neighbors = subset.number_of_neighbors();
    const std::string fit_stem =
        "diagnostic_" + policy.key + "_mask" +
        std::to_string(subset.neighbor_bits);
    const auto values = collect_sum(signal.events, subset.mask);
    const auto even_values = collect_sum(signal.events, subset.mask, 0);
    const auto odd_values = collect_sum(signal.events, subset.mask, 1);
    configuration.fit = fit_high_energy_peak(
        values, options.fit_window_sigma, fit_stem + "_all");
    configuration.even_fit = fit_high_energy_peak(
        even_values, options.fit_window_sigma, fit_stem + "_even");
    configuration.odd_fit = fit_high_energy_peak(
        odd_values, options.fit_window_sigma, fit_stem + "_odd",
        configuration.even_fit.valid ? &configuration.even_fit : nullptr);
    configuration.resolution = gaussian_resolution(configuration.fit);
    configuration.resolution_error =
        gaussian_resolution_error(configuration.fit);
    configuration.even_resolution =
        gaussian_resolution(configuration.even_fit);
    configuration.odd_resolution =
        gaussian_resolution(configuration.odd_fit);
    configuration.containment =
        configuration.fit.valid
            ? configuration.fit.mean / analysis.reference_fit.mean
            : std::numeric_limits<double>::quiet_NaN();

    std::vector<double> peak_values;
    peak_values.reserve(analysis.reference_peak_events.size());
    for (const auto* event : analysis.reference_peak_events) {
      peak_values.push_back(cluster_diagnostics::sum_crystals(
          event->crystal_signal, subset.mask));
    }
    if (!peak_values.empty()) {
      const double median = quantile(peak_values, 0.5);
      if (median > 0.0) {
        configuration.reference_peak_r68 =
            cluster_diagnostics::r68_over_median(peak_values);
      }
      const auto robust90 =
          cluster_diagnostics::narrowest_fraction_window(peak_values, 0.90);
      if (robust90.mean > 0.0) {
        configuration.reference_peak_rms90 =
            robust90.rms / robust90.mean;
      }
    }

    std::vector<double> pedestal_values =
        collect_sum(pedestal.events, subset.mask);
    const double pedestal_variance =
        analysis.pedestal_covariance.variance_of_sum(subset.crystals);
    configuration.pedestal_mean =
        std::accumulate(pedestal_values.begin(), pedestal_values.end(), 0.0) /
        static_cast<double>(pedestal_values.size());
    configuration.pedestal_rms =
        std::sqrt(std::max(0.0, pedestal_variance));
    configuration.pedestal_robust_sigma =
        cluster_diagnostics::r68(pedestal_values);
    if (configuration.fit.valid && configuration.fit.sigma > 0.0) {
      configuration.pedestal_variance_fraction =
          pedestal_variance /
          (configuration.fit.sigma * configuration.fit.sigma);
    }
    analysis.configurations.push_back(std::move(configuration));
  }

  for (std::size_t count = 0U; count <= options.neighbors.size(); ++count) {
    ConfigurationResult* best = nullptr;
    for (auto& configuration : analysis.configurations) {
      if (configuration.number_of_neighbors != count ||
          !configuration.even_fit.valid ||
          !configuration.odd_fit.valid ||
          fit_quality_warning(configuration.even_fit) ||
          fit_quality_warning(configuration.odd_fit) ||
          !std::isfinite(configuration.even_resolution)) {
        continue;
      }
      if (best == nullptr ||
          configuration.even_resolution < best->even_resolution) {
        best = &configuration;
      }
    }
    if (best == nullptr) {
      for (auto& configuration : analysis.configurations) {
        if (configuration.number_of_neighbors != count ||
            !configuration.even_fit.valid ||
            !configuration.odd_fit.valid ||
            !std::isfinite(configuration.even_resolution)) {
          continue;
        }
        if (best == nullptr ||
            configuration.even_resolution < best->even_resolution) {
          best = &configuration;
        }
      }
    }
    if (best != nullptr) {
      best->selected_even_best = true;
    }
  }
  return analysis;
}

std::string crystal_role(const DiagnosticOptions& options,
                         const int crystal) {
  if (crystal == options.central_crystal) {
    return "central";
  }
  if (std::find(options.neighbors.begin(), options.neighbors.end(), crystal) !=
      options.neighbors.end()) {
    const int dx = std::abs(crystal % 5 - options.central_crystal % 5);
    const int dy = std::abs(crystal / 5 - options.central_crystal / 5);
    return dx + dy == 1 ? "edge" : "diagonal";
  }
  return "outer";
}

const ConfigurationResult& configuration_by_bits(
    const PolicyAnalysis& analysis,
    const std::uint16_t bits) {
  const auto found = std::find_if(
      analysis.configurations.begin(), analysis.configurations.end(),
      [bits](const ConfigurationResult& configuration) {
        return configuration.neighbor_bits == bits;
      });
  if (found == analysis.configurations.end()) {
    throw std::runtime_error("internal error: missing subset configuration");
  }
  return *found;
}

void write_csv_outputs(const DiagnosticOptions& options,
                       const std::vector<PolicyAnalysis>& analyses) {
  std::ofstream crystals(
      join_path({options.output, "crystal_diagnostics.csv"}));
  crystals
      << "coefficient_mode,policy,signal_run,pedestal_run,reference_peak_events,crystal,x,y,"
         "role,active,enabled_channels,missing_channel_correction,"
         "signal_peak_mean,pedestal_mean,signal_excess_mean,signal_peak_rms,"
         "signal_fraction,pedestal_rms,pedestal_robust_sigma,signal_to_noise,"
         "correlation_with_central\n";
  crystals << std::setprecision(12);
  for (const auto& analysis : analyses) {
    double total_excess = 0.0;
    for (const int crystal : analysis.policy->active_crystals) {
      total_excess +=
          analysis.signal_covariance.mean(static_cast<std::size_t>(crystal)) -
          analysis.pedestal_covariance.mean(
              static_cast<std::size_t>(crystal));
    }
    for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
      const std::size_t index = static_cast<std::size_t>(crystal);
      const bool active =
          analysis.policy->enabled_per_crystal[index] > 0;
      const double signal_mean = analysis.signal_covariance.mean(index);
      const double pedestal_mean = analysis.pedestal_covariance.mean(index);
      const double excess = signal_mean - pedestal_mean;
      const double pedestal_rms = analysis.pedestal_covariance.rms(index);
      std::vector<double> pedestal_values;
      pedestal_values.reserve(analysis.pedestal->events.size());
      for (const auto& event : analysis.pedestal->events) {
        pedestal_values.push_back(event.crystal_signal[index]);
      }
      const double robust_sigma =
          active ? cluster_diagnostics::r68(pedestal_values) : 0.0;
      crystals
          << cluster_diagnostics::coefficient_mode_name(
                 options.coefficient_mode)
          << ',' << analysis.policy->key << ',' << options.signal_run << ','
          << options.pedestal_run << ','
          << analysis.reference_peak_events.size() << ',' << crystal << ','
          << crystal % 5 << ',' << crystal / 5 << ','
          << crystal_role(options, crystal) << ',' << static_cast<int>(active)
          << ',' << analysis.policy->enabled_per_crystal[index] << ','
          << (active ? analysis.policy->correction_per_crystal[index]
                     : std::numeric_limits<double>::quiet_NaN())
          << ',' << signal_mean << ',' << pedestal_mean << ',' << excess << ','
          << analysis.signal_covariance.rms(index) << ','
          << (total_excess != 0.0 ? excess / total_excess
                                  : std::numeric_limits<double>::quiet_NaN())
          << ',' << pedestal_rms << ',' << robust_sigma << ','
          << (pedestal_rms > 0.0
                  ? excess / pedestal_rms
                  : std::numeric_limits<double>::quiet_NaN())
          << ','
          << analysis.signal_covariance.correlation(
                 static_cast<std::size_t>(options.central_crystal), index)
          << '\n';
    }
  }
  crystals.close();
  if (!crystals) {
    throw std::runtime_error("failed to write crystal_diagnostics.csv");
  }

  std::ofstream covariance(
      join_path({options.output, "pedestal_covariance.csv"}));
  covariance << "coefficient_mode,policy,pedestal_run,row_crystal,column_crystal,covariance,"
                "correlation\n";
  covariance << std::setprecision(12);
  for (const auto& analysis : analyses) {
    for (int row = 0; row < kCrystalCount; ++row) {
      for (int column = 0; column < kCrystalCount; ++column) {
        covariance
            << cluster_diagnostics::coefficient_mode_name(
                   options.coefficient_mode)
            << ',' << analysis.policy->key << ',' << options.pedestal_run << ','
            << row << ',' << column << ','
            << analysis.pedestal_covariance.covariance(
                   static_cast<std::size_t>(row),
                   static_cast<std::size_t>(column))
            << ','
            << analysis.pedestal_covariance.correlation(
                   static_cast<std::size_t>(row),
                   static_cast<std::size_t>(column))
            << '\n';
      }
    }
  }
  covariance.close();
  if (!covariance) {
    throw std::runtime_error("failed to write pedestal_covariance.csv");
  }

  std::ofstream scan(join_path({options.output, "cluster_scan.csv"}));
  scan
      << "coefficient_mode,policy,neighbor_bits,crystals,n_neighbors,common_events,fit_valid,"
         "fit_performance,fit_mean,fit_sigma,fit_sigma_over_mean,"
         "fit_sigma_over_mean_error,fit_chi2_ndf,even_fit_performance,"
         "even_sigma_over_mean,odd_fit_performance,odd_sigma_over_mean,"
         "selected_even_best_for_n,reference_peak_r68_over_median,"
         "reference_peak_rms90_over_mean,reference_peak_containment,"
         "pedestal_mean,pedestal_rms,pedestal_robust_sigma,"
         "pedestal_variance_over_fit_variance\n";
  scan << std::setprecision(12);
  for (const auto& analysis : analyses) {
    for (const auto& configuration : analysis.configurations) {
      scan << cluster_diagnostics::coefficient_mode_name(
                  options.coefficient_mode)
           << ',' << analysis.policy->key << ','
           << configuration.neighbor_bits << ','
           << crystal_list_string(configuration.crystals) << ','
           << configuration.number_of_neighbors << ','
           << analysis.signal->events.size() << ','
           << static_cast<int>(configuration.fit.valid) << ','
           << fit_performance_label(configuration.fit) << ','
           << configuration.fit.mean << ',' << configuration.fit.sigma << ','
           << configuration.resolution << ','
           << configuration.resolution_error << ','
           << configuration.fit.chi2_ndf << ','
           << fit_performance_label(configuration.even_fit) << ','
           << configuration.even_resolution << ','
           << fit_performance_label(configuration.odd_fit) << ','
           << configuration.odd_resolution << ','
           << static_cast<int>(configuration.selected_even_best) << ','
           << configuration.reference_peak_r68 << ','
           << configuration.reference_peak_rms90 << ','
           << configuration.containment << ','
           << configuration.pedestal_mean << ','
           << configuration.pedestal_rms << ','
           << configuration.pedestal_robust_sigma << ','
           << configuration.pedestal_variance_fraction << '\n';
    }
  }
  scan.close();
  if (!scan) {
    throw std::runtime_error("failed to write cluster_scan.csv");
  }

  std::ofstream decomposition(
      join_path({options.output, "variance_decomposition.csv"}));
  decomposition
      << "coefficient_mode,policy,dataset,central_mean,ring_mean,sum_mean,central_variance,"
         "ring_variance,twice_covariance,sum_variance,central_ring_correlation"
         "\n";
  decomposition << std::setprecision(12);
  for (const auto& analysis : analyses) {
    for (const auto& item :
         std::vector<std::pair<std::string, VarianceTerms>>{
             {"run411_reference_peak", analysis.signal_terms},
             {"run430_pedestal", analysis.pedestal_terms}}) {
      const auto& terms = item.second;
      decomposition << cluster_diagnostics::coefficient_mode_name(
                           options.coefficient_mode)
                    << ',' << analysis.policy->key << ',' << item.first << ','
                    << terms.central_mean << ',' << terms.ring_mean << ','
                    << terms.sum_mean << ',' << terms.central_variance << ','
                    << terms.ring_variance << ',' << terms.twice_covariance
                    << ',' << terms.sum_variance << ',' << terms.correlation
                    << '\n';
    }
  }
  decomposition.close();
  if (!decomposition) {
    throw std::runtime_error("failed to write variance_decomposition.csv");
  }
}

void write_summary(const DiagnosticOptions& options,
                   const std::vector<PolicyAnalysis>& analyses) {
  std::ofstream summary(join_path({options.output, "summary.txt"}));
  summary << "Cluster reconstruction diagnostics\n"
          << "coefficient mode: "
          << cluster_diagnostics::coefficient_mode_name(
                 options.coefficient_mode)
          << '\n'
          << "compact calibration: " << options.calibration << '\n';
  if (options.coefficient_mode ==
      cluster_diagnostics::CoefficientMode::local) {
    summary << "detailed calibration: " << options.detailed_calibration
            << '\n';
  }
  summary
          << "signal run: " << options.signal_run << '\n'
          << "pedestal run: " << options.pedestal_run << '\n'
          << "integration window: [" << options.window_start << ','
          << options.window_end << "] inclusive\n"
          << "pedestal: mean of ADC samples 0-"
          << options.pedestal_samples - 1 << '\n'
          << "central crystal: " << options.central_crystal << '\n'
          << "neighbor ring: " << crystal_list_string(options.neighbors)
          << "\n\n";
  summary << std::setprecision(8);
  for (const auto& analysis : analyses) {
    const auto& central = configuration_by_bits(analysis, 0U);
    const auto& cluster = configuration_by_bits(analysis, 255U);
    std::uint16_t edge_bits = 0U;
    for (std::size_t index = 0; index < options.neighbors.size(); ++index) {
      if (crystal_role(options, options.neighbors[index]) == "edge") {
        edge_bits |= static_cast<std::uint16_t>(1U << index);
      }
    }
    const auto& cross = configuration_by_bits(analysis, edge_bits);
    const double observed_variance_increase =
        cluster.fit.sigma * cluster.fit.sigma -
        central.fit.sigma * central.fit.sigma;
    const double pedestal_variance_increase =
        cluster.pedestal_rms * cluster.pedestal_rms -
        central.pedestal_rms * central.pedestal_rms;
    summary << '[' << analysis.policy->key << "] "
            << analysis.policy->label << '\n'
            << "  enabled channels: "
            << std::accumulate(
                   analysis.policy->enabled_per_crystal.begin(),
                   analysis.policy->enabled_per_crystal.end(), 0)
            << "/400 in " << analysis.policy->active_crystals.size()
            << " active crystals\n"
            << "  Run " << options.signal_run << " common clean events: "
            << analysis.signal->events.size() << '/'
            << analysis.signal->counts.processed << '\n'
            << "    rejected by ToT/hamming/saturation: "
            << analysis.signal->counts.reject_tot << '/'
            << analysis.signal->counts.reject_hamming << '/'
            << analysis.signal->counts.reject_saturation << '\n'
            << "  Run " << options.pedestal_run << " common clean events: "
            << analysis.pedestal->events.size() << '/'
            << analysis.pedestal->counts.processed << '\n'
            << "    rejected by ToT/hamming/saturation: "
            << analysis.pedestal->counts.reject_tot << '/'
            << analysis.pedestal->counts.reject_hamming << '/'
            << analysis.pedestal->counts.reject_saturation << '\n'
            << "  reference right-peak fit: mean="
            << analysis.reference_fit.mean << ", sigma/mean="
            << gaussian_resolution(analysis.reference_fit) << " ("
            << fit_performance_label(analysis.reference_fit) << ")\n"
            << "  reference-peak-conditioned events: "
            << analysis.reference_peak_events.size() << '\n'
            << "  central fit: mean=" << central.fit.mean
            << ", sigma/mean=" << central.resolution << " ("
            << fit_performance_label(central.fit) << ")\n"
            << "  3x3 fit: mean=" << cluster.fit.mean
            << ", sigma/mean=" << cluster.resolution << " ("
            << fit_performance_label(cluster.fit) << ")\n"
            << "  center + four edge-neighbor fit: mean=" << cross.fit.mean
            << ", sigma/mean=" << cross.resolution << " ("
            << fit_performance_label(cross.fit) << ")\n"
            << "  Run430 pedestal RMS: central=" << central.pedestal_rms
            << ", 3x3=" << cluster.pedestal_rms << '\n'
            << "  Run430 robust sigma: central="
            << central.pedestal_robust_sigma << ", 3x3="
            << cluster.pedestal_robust_sigma << '\n'
            << "  pedestal share of observed central-to-3x3 variance "
               "increase: "
            << (observed_variance_increase > 0.0
                    ? pedestal_variance_increase /
                          observed_variance_increase
                    : std::numeric_limits<double>::quiet_NaN())
            << '\n'
            << "  reference-peak C12/ring correlation: "
            << analysis.signal_terms.correlation << '\n'
            << "  Run430 C12/ring correlation: "
            << analysis.pedestal_terms.correlation << '\n';
    summary << "  even-trained subset envelope (n: crystals, even -> odd):\n";
    const ConfigurationResult* best_validated = nullptr;
    for (std::size_t count = 0U; count <= options.neighbors.size(); ++count) {
      const auto found = std::find_if(
          analysis.configurations.begin(), analysis.configurations.end(),
          [count](const ConfigurationResult& configuration) {
            return configuration.selected_even_best &&
                   configuration.number_of_neighbors == count;
          });
      if (found == analysis.configurations.end()) {
        continue;
      }
      summary << "    " << found->number_of_neighbors << ": "
              << crystal_list_string(found->crystals) << ", "
              << found->even_resolution << " -> "
              << found->odd_resolution << '\n';
      if (best_validated == nullptr ||
          found->odd_resolution < best_validated->odd_resolution) {
        best_validated = &*found;
      }
    }
    if (best_validated != nullptr) {
      summary << "  best held-out envelope point: "
              << crystal_list_string(best_validated->crystals)
              << ", odd sigma/mean=" << best_validated->odd_resolution
              << ", containment=" << best_validated->containment << '\n';
    }
    summary << '\n';
  }
  summary.close();
  if (!summary) {
    throw std::runtime_error("failed to write summary.txt");
  }
}

std::pair<double, double> plot_range(const std::vector<double>& values,
                                     const double low_probability = 0.005,
                                     const double high_probability = 0.995) {
  if (values.empty()) {
    return {0.0, 1.0};
  }
  double low = quantile(values, low_probability);
  double high = quantile(values, high_probability);
  if (!(high > low)) {
    const double padding = std::max(1.0, 0.1 * std::abs(low));
    low -= padding;
    high += padding;
  } else {
    const double padding = 0.06 * (high - low);
    low -= padding;
    high += padding;
  }
  return {low, high};
}

void style_crystal_map(TH2D& histogram) {
  histogram.SetStats(false);
  histogram.GetXaxis()->SetTitle("x crystal coordinate");
  histogram.GetYaxis()->SetTitle("y crystal coordinate");
  for (int bin = 1; bin <= 5; ++bin) {
    const std::string label = std::to_string(bin - 1);
    histogram.GetXaxis()->SetBinLabel(bin, label.c_str());
    histogram.GetYaxis()->SetBinLabel(bin, label.c_str());
  }
  histogram.GetXaxis()->CenterLabels();
  histogram.GetYaxis()->CenterLabels();
  histogram.GetZaxis()->SetTitleOffset(1.15);
}

void draw_inactive_crystals(const PolicyDefinition& policy) {
  TLatex label;
  label.SetTextAlign(22);
  label.SetTextSize(0.055);
  label.SetTextColor(kGray + 2);
  for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
    if (policy.enabled_per_crystal[static_cast<std::size_t>(crystal)] > 0) {
      continue;
    }
    label.DrawLatex(static_cast<double>(crystal % 5),
                    static_cast<double>(crystal / 5), "X");
  }
}

void draw_ring_crystal_labels(const DiagnosticOptions& options) {
  TLatex label;
  label.SetTextAlign(22);
  label.SetTextSize(0.032);
  label.SetTextColor(kBlack);
  std::vector<int> crystals = options.neighbors;
  crystals.push_back(options.central_crystal);
  for (const int crystal : crystals) {
    const std::string text = "c" + std::to_string(crystal);
    label.DrawLatex(static_cast<double>(crystal % 5),
                    static_cast<double>(crystal / 5) + 0.27,
                    text.c_str());
  }
}

void draw_fit_panel(const int pad,
                    const std::string& histogram_name,
                    const std::string& title,
                    const std::vector<double>& values,
                    const GaussianFitResult& fit) {
  gPad->GetCanvas()->cd(pad);
  gPad->SetGridy();
  gPad->SetLeftMargin(0.13);
  gPad->SetRightMargin(0.04);
  auto range = plot_range(values);
  if (fit.valid) {
    range.first = std::min(range.first, fit.range_low);
    range.second = std::max(range.second, fit.range_high);
  }
  TH1D histogram(histogram_name.c_str(), title.c_str(), 120, range.first,
                 range.second);
  for (const double value : values) {
    histogram.Fill(value);
  }
  histogram.SetStats(false);
  histogram.SetFillColorAlpha(kAzure - 9, 0.72);
  histogram.SetLineColor(kBlue + 2);
  histogram.SetLineWidth(2);
  histogram.SetMaximum(1.30 * histogram.GetMaximum());
  histogram.DrawCopy("hist");
  if (fit.valid) {
    TF1 gaussian((histogram_name + "_gaussian").c_str(), "gaus",
                 fit.range_low, fit.range_high);
    gaussian.SetParameters(histogram.GetMaximum(), fit.mean, fit.sigma);
    gaussian.SetLineColor(kMagenta + 2);
    gaussian.SetLineWidth(3);
    gaussian.DrawClone("same");
    for (const double boundary : {fit.range_low, fit.range_high}) {
      TLine line(boundary, 0.0, boundary, histogram.GetMaximum());
      line.SetLineColor(kMagenta + 2);
      line.SetLineStyle(3);
      line.SetLineWidth(2);
      line.DrawClone();
    }
  }
  TLatex label;
  label.SetNDC();
  label.SetTextSize(0.038);
  std::ostringstream text;
  text << "N = " << values.size() << ", fit "
       << fit_performance_label(fit);
  label.DrawLatex(0.16, 0.86, text.str().c_str());
  if (fit.valid) {
    text.str("");
    text.clear();
    text << std::fixed << std::setprecision(1) << "#mu = " << fit.mean
         << ", #sigma = " << fit.sigma;
    label.DrawLatex(0.16, 0.80, text.str().c_str());
    text.str("");
    text.clear();
    text << std::fixed << std::setprecision(2)
         << "#sigma/#mu = " << 100.0 * gaussian_resolution(fit)
         << "%, #chi^{2}/ndf = " << fit.chi2_ndf;
    label.DrawLatex(0.16, 0.74, text.str().c_str());
  }
}

void draw_fit_overview(TFile& output,
                       const DiagnosticOptions& options,
                       const PolicyAnalysis& analysis,
                       ReportWriter& report) {
  output.cd(analysis.policy->key.c_str());
  const auto& central = configuration_by_bits(analysis, 0U);
  const auto& full = configuration_by_bits(analysis, 255U);
  std::uint16_t edge_bits = 0U;
  for (std::size_t index = 0; index < options.neighbors.size(); ++index) {
    if (crystal_role(options, options.neighbors[index]) == "edge") {
      edge_bits |= static_cast<std::uint16_t>(1U << index);
    }
  }
  const auto& cross = configuration_by_bits(analysis, edge_bits);
  const auto central_values = collect_sum(analysis.signal->events, central.mask);
  const auto cross_values = collect_sum(analysis.signal->events, cross.mask);
  const auto full_values = collect_sum(analysis.signal->events, full.mask);

  const std::string name = analysis.policy->key + "_fit_overview";
  TCanvas canvas(name.c_str(), name.c_str(), 1800, 1100);
  canvas.Divide(2, 2, 0.005, 0.005);
  draw_fit_panel(1, name + "_central",
                 "[" + analysis.policy->key + "] Crystal " +
                     std::to_string(options.central_crystal) +
                     ";Corrected integrated ADC;Events",
                 central_values, central.fit);
  draw_fit_panel(2, name + "_cross",
                 "Center + four edge neighbors;Corrected integrated ADC;Events",
                 cross_values, cross.fit);
  draw_fit_panel(3, name + "_cluster",
                 "Corrected 3x3;Corrected integrated ADC;Events", full_values,
                 full.fit);
  draw_fit_panel(4, name + "_reference",
                 "All active crystals;Corrected integrated ADC;Events",
                 analysis.reference_signals, analysis.reference_fit);
  report.save(canvas,
              join_path({options.output, "plots", name + ".png"}));
}

void draw_crystal_maps(TFile& output,
                       const DiagnosticOptions& options,
                       const PolicyAnalysis& analysis,
                       ReportWriter& report) {
  output.cd(analysis.policy->key.c_str());
  const std::string prefix = analysis.policy->key + "_crystal_maps";
  TH2D fraction((prefix + "_signal_fraction").c_str(),
                ("[" + analysis.policy->key + "] Run " +
                 std::to_string(options.signal_run) +
                 " reference-peak mean signal fraction (%);x;y")
                    .c_str(),
                5, -0.5, 4.5, 5, -0.5, 4.5);
  TH2D noise((prefix + "_pedestal_rms").c_str(),
             ("Run " + std::to_string(options.pedestal_run) +
              " integrated pedestal RMS;x;y")
                 .c_str(),
             5, -0.5, 4.5, 5, -0.5, 4.5);
  TH2D snr((prefix + "_signal_to_noise").c_str(),
           "Mean signal / pedestal RMS;x;y", 5, -0.5, 4.5, 5, -0.5,
           4.5);
  TH2D correlation((prefix + "_central_correlation").c_str(),
                   ("Run " + std::to_string(options.signal_run) +
                    " correlation with crystal " +
                    std::to_string(options.central_crystal) + ";x;y")
                       .c_str(),
                   5, -0.5, 4.5, 5, -0.5, 4.5);
  double total_excess = 0.0;
  for (const int crystal : analysis.policy->active_crystals) {
    const std::size_t index = static_cast<std::size_t>(crystal);
    total_excess += analysis.signal_covariance.mean(index) -
                    analysis.pedestal_covariance.mean(index);
  }
  for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
    const std::size_t index = static_cast<std::size_t>(crystal);
    const int xbin = crystal % 5 + 1;
    const int ybin = crystal / 5 + 1;
    const double excess = analysis.signal_covariance.mean(index) -
                          analysis.pedestal_covariance.mean(index);
    const double rms = analysis.pedestal_covariance.rms(index);
    fraction.SetBinContent(xbin, ybin,
                           total_excess != 0.0
                               ? 100.0 * excess / total_excess
                               : 0.0);
    noise.SetBinContent(xbin, ybin, rms);
    snr.SetBinContent(xbin, ybin, rms > 0.0 ? excess / rms : 0.0);
    const double rho = analysis.signal_covariance.correlation(
        static_cast<std::size_t>(options.central_crystal), index);
    correlation.SetBinContent(xbin, ybin,
                              std::isfinite(rho) ? rho : 0.0);
  }
  for (TH2D* histogram : {&fraction, &noise, &snr, &correlation}) {
    style_crystal_map(*histogram);
    histogram->Write();
  }
  correlation.SetMinimum(-1.0);
  correlation.SetMaximum(1.0);
  const std::string canvas_name = analysis.policy->key + "_crystal_snr";
  TCanvas canvas(canvas_name.c_str(), canvas_name.c_str(), 1800, 1000);
  canvas.Divide(2, 2, 0.006, 0.006);
  gStyle->SetPaintTextFormat(".3g");
  const std::array<TH2D*, 4> maps = {{&fraction, &noise, &snr, &correlation}};
  for (std::size_t index = 0; index < maps.size(); ++index) {
    canvas.cd(static_cast<int>(index + 1U));
    gPad->SetRightMargin(0.16);
    gPad->SetLeftMargin(0.10);
    maps[index]->DrawCopy("COLZ TEXT");
    draw_inactive_crystals(*analysis.policy);
  }
  report.save(canvas,
              join_path({options.output, "plots", canvas_name + ".png"}));
}

void style_matrix(TH2D& histogram) {
  histogram.SetStats(false);
  histogram.GetXaxis()->SetTitle("Crystal j");
  histogram.GetYaxis()->SetTitle("Crystal i");
  histogram.GetXaxis()->SetNdivisions(25);
  histogram.GetYaxis()->SetNdivisions(25);
}

void draw_covariance_page(TFile& output,
                          const DiagnosticOptions& options,
                          const PolicyAnalysis& analysis,
                          ReportWriter& report) {
  output.cd(analysis.policy->key.c_str());
  const std::string prefix = analysis.policy->key + "_covariance";
  TH2D signal_cov((prefix + "_signal_contribution").c_str(),
                  ("[" + analysis.policy->key +
                   "] Reference-peak covariance contribution (10^{-4});j;i")
                      .c_str(),
                  25,
                  -0.5, 24.5, 25, -0.5, 24.5);
  TH2D signal_corr((prefix + "_signal_correlation").c_str(),
                   "Reference-peak crystal correlation;j;i", 25, -0.5,
                   24.5, 25, -0.5, 24.5);
  TH2D pedestal_cov((prefix + "_pedestal_contribution").c_str(),
                    "Run 430 covariance contribution (10^{-4});j;i", 25,
                    -0.5, 24.5, 25, -0.5, 24.5);
  TH2D pedestal_corr((prefix + "_pedestal_correlation").c_str(),
                     "Run 430 crystal correlation;j;i", 25, -0.5, 24.5, 25,
                     -0.5, 24.5);
  const double normalization =
      analysis.reference_fit.mean * analysis.reference_fit.mean;
  for (int row = 0; row < kCrystalCount; ++row) {
    for (int column = 0; column < kCrystalCount; ++column) {
      const std::size_t i = static_cast<std::size_t>(row);
      const std::size_t j = static_cast<std::size_t>(column);
      signal_cov.SetBinContent(column + 1, row + 1,
                               1.0e4 *
                                   analysis.signal_covariance.covariance(i, j) /
                                   normalization);
      pedestal_cov.SetBinContent(
          column + 1, row + 1,
          1.0e4 * analysis.pedestal_covariance.covariance(i, j) /
              normalization);
      const double signal_rho = analysis.signal_covariance.correlation(i, j);
      const double pedestal_rho =
          analysis.pedestal_covariance.correlation(i, j);
      signal_corr.SetBinContent(column + 1, row + 1,
                                std::isfinite(signal_rho) ? signal_rho : 0.0);
      pedestal_corr.SetBinContent(
          column + 1, row + 1,
          std::isfinite(pedestal_rho) ? pedestal_rho : 0.0);
    }
  }
  signal_corr.SetMinimum(-1.0);
  signal_corr.SetMaximum(1.0);
  pedestal_corr.SetMinimum(-1.0);
  pedestal_corr.SetMaximum(1.0);
  for (TH2D* histogram :
       {&signal_cov, &signal_corr, &pedestal_cov, &pedestal_corr}) {
    style_matrix(*histogram);
    histogram->Write();
  }
  const std::string canvas_name = analysis.policy->key + "_covariance_matrices";
  TCanvas canvas(canvas_name.c_str(), canvas_name.c_str(), 1800, 1000);
  canvas.Divide(2, 2, 0.005, 0.005);
  const std::array<TH2D*, 4> maps =
      {{&signal_cov, &signal_corr, &pedestal_cov, &pedestal_corr}};
  for (std::size_t index = 0; index < maps.size(); ++index) {
    canvas.cd(static_cast<int>(index + 1U));
    gPad->SetRightMargin(0.16);
    gPad->SetLeftMargin(0.10);
    maps[index]->DrawCopy("COLZ");
  }
  report.save(canvas,
              join_path({options.output, "plots", canvas_name + ".png"}));
}

void draw_scatter_panel(const int pad,
                        const std::string& name,
                        const std::string& title,
                        const std::vector<double>& x_values,
                        const std::vector<double>& y_values,
                        const double correlation) {
  if (x_values.size() != y_values.size() || x_values.empty()) {
    throw std::runtime_error("invalid scatter inputs");
  }
  gPad->GetCanvas()->cd(pad);
  gPad->SetRightMargin(0.16);
  gPad->SetLeftMargin(0.12);
  const auto x_range = plot_range(x_values, 0.01, 0.99);
  const auto y_range = plot_range(y_values, 0.01, 0.99);
  TH2D histogram(name.c_str(), title.c_str(), 130, x_range.first,
                 x_range.second, 130, y_range.first, y_range.second);
  for (std::size_t event = 0; event < x_values.size(); ++event) {
    histogram.Fill(x_values[event], y_values[event]);
  }
  histogram.SetStats(false);
  histogram.DrawCopy("COLZ");
  std::unique_ptr<TProfile> profile(histogram.ProfileX(
      (name + "_profile").c_str(), 1, -1, "s"));
  profile->SetLineColor(kRed + 1);
  profile->SetMarkerColor(kRed + 1);
  profile->SetMarkerStyle(20);
  profile->SetMarkerSize(0.45);
  profile->DrawClone("same");
  TLatex label;
  label.SetNDC();
  label.SetTextSize(0.043);
  std::ostringstream text;
  text << "#rho = " << std::fixed << std::setprecision(3) << correlation
       << ", N = " << x_values.size();
  label.DrawLatex(0.16, 0.87, text.str().c_str());
}

void draw_variance_bars(const int pad,
                        const std::string& name,
                        const std::string& title,
                        const VarianceTerms& terms,
                        const double normalization) {
  gPad->GetCanvas()->cd(pad);
  gPad->SetGridy();
  gPad->SetLeftMargin(0.14);
  TH1D histogram(name.c_str(), title.c_str(), 4, -0.5, 3.5);
  histogram.GetXaxis()->SetBinLabel(1, "Var(C12)");
  histogram.GetXaxis()->SetBinLabel(2, "Var(ring)");
  histogram.GetXaxis()->SetBinLabel(3, "2 Cov");
  histogram.GetXaxis()->SetBinLabel(4, "Var(3x3)");
  const std::array<double, 4> values = {{
      terms.central_variance, terms.ring_variance, terms.twice_covariance,
      terms.sum_variance}};
  double minimum = 0.0;
  double maximum = 0.0;
  for (std::size_t index = 0; index < values.size(); ++index) {
    const double value = 1.0e4 * values[index] / normalization;
    histogram.SetBinContent(static_cast<int>(index + 1U), value);
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  const double span = std::max(1.0e-6, maximum - minimum);
  histogram.SetMinimum(minimum - 0.18 * span);
  histogram.SetMaximum(maximum + 0.25 * span);
  histogram.SetStats(false);
  histogram.SetFillColor(kAzure - 4);
  histogram.SetLineColor(kBlue + 2);
  histogram.SetLineWidth(2);
  histogram.DrawCopy("hist text0");
  TLine zero(-0.5, 0.0, 3.5, 0.0);
  zero.SetLineColor(kBlack);
  zero.SetLineWidth(2);
  zero.DrawClone();
  TLatex label;
  label.SetNDC();
  label.SetTextSize(0.041);
  std::ostringstream text;
  text << "#rho(C12,ring) = " << std::fixed << std::setprecision(3)
       << terms.correlation;
  label.DrawLatex(0.18, 0.86, text.str().c_str());
}

void draw_variance_page(TFile& output,
                        const DiagnosticOptions& options,
                        const PolicyAnalysis& analysis,
                        ReportWriter& report) {
  output.cd(analysis.policy->key.c_str());
  std::vector<double> pedestal_central;
  std::vector<double> pedestal_ring;
  pedestal_central.reserve(analysis.pedestal->events.size());
  pedestal_ring.reserve(analysis.pedestal->events.size());
  const std::vector<int> central = {options.central_crystal};
  for (const auto& event : analysis.pedestal->events) {
    pedestal_central.push_back(cluster_diagnostics::sum_crystals(
        event.crystal_signal, central));
    pedestal_ring.push_back(cluster_diagnostics::sum_crystals(
        event.crystal_signal, options.neighbors));
  }
  const std::string canvas_name =
      analysis.policy->key + "_ring_variance_decomposition";
  TCanvas canvas(canvas_name.c_str(), canvas_name.c_str(), 1800, 1000);
  canvas.Divide(2, 2, 0.005, 0.005);
  draw_scatter_panel(
      1, canvas_name + "_signal_scatter",
      ("[" + analysis.policy->key + "] Run " +
       std::to_string(options.signal_run) +
       " reference-peak conditioned;Crystal 12 signal;Eight-neighbor signal")
          .c_str(),
      analysis.central_peak_signals, analysis.ring_peak_signals,
      analysis.signal_terms.correlation);
  draw_scatter_panel(
      2, canvas_name + "_pedestal_scatter",
      ("Run " + std::to_string(options.pedestal_run) +
       " common clean events;Crystal 12 pedestal integral;Eight-neighbor "
       "pedestal integral")
          .c_str(),
      pedestal_central, pedestal_ring, analysis.pedestal_terms.correlation);
  const auto& cluster = configuration_by_bits(analysis, 255U);
  const double normalization = cluster.fit.mean * cluster.fit.mean;
  draw_variance_bars(
      3, canvas_name + "_signal_terms",
      "Run 411 peak variance terms;Term;Contribution to (sigma/mu)^{2} "
      "(10^{-4})",
      analysis.signal_terms, normalization);
  draw_variance_bars(
      4, canvas_name + "_pedestal_terms",
      "Run 430 noise variance terms, normalized to Run 411 3x3 peak;Term;"
      "Contribution to (sigma/mu)^{2} (10^{-4})",
      analysis.pedestal_terms, normalization);
  report.save(canvas,
              join_path({options.output, "plots", canvas_name + ".png"}));
}

double finite_minimum(const std::vector<double>& values) {
  double result = std::numeric_limits<double>::infinity();
  for (const double value : values) {
    if (std::isfinite(value)) {
      result = std::min(result, value);
    }
  }
  return result;
}

double finite_maximum(const std::vector<double>& values) {
  double result = -std::numeric_limits<double>::infinity();
  for (const double value : values) {
    if (std::isfinite(value)) {
      result = std::max(result, value);
    }
  }
  return result;
}

void draw_scan_page(TFile& output,
                    const DiagnosticOptions& options,
                    const PolicyAnalysis& analysis,
                    ReportWriter& report) {
  output.cd(analysis.policy->key.c_str());
  const std::string prefix = analysis.policy->key + "_inclusion_scan";
  TH2D add_map((prefix + "_add_one").c_str(),
               ("[" + analysis.policy->key +
                "] Add one neighbor: delta resolution (percentage points);x;y")
                   .c_str(),
               5, -0.5, 4.5, 5, -0.5, 4.5);
  TH2D remove_map(
      (prefix + "_remove_one").c_str(),
      "Full 3x3 minus one: full-minus-removed resolution (points);x;y", 5,
      -0.5, 4.5, 5, -0.5, 4.5);
  const auto& baseline = configuration_by_bits(analysis, 0U);
  const auto& full = configuration_by_bits(analysis, 255U);
  std::vector<double> map_values;
  add_map.SetBinContent(options.central_crystal % 5 + 1,
                        options.central_crystal / 5 + 1, 0.0);
  remove_map.SetBinContent(options.central_crystal % 5 + 1,
                           options.central_crystal / 5 + 1, 0.0);
  for (std::size_t index = 0; index < options.neighbors.size(); ++index) {
    const int crystal = options.neighbors[index];
    const std::uint16_t bit = static_cast<std::uint16_t>(1U << index);
    const auto& added = configuration_by_bits(analysis, bit);
    const auto& removed =
        configuration_by_bits(analysis, static_cast<std::uint16_t>(255U ^ bit));
    const double add_delta =
        100.0 * (added.resolution - baseline.resolution);
    const double remove_delta =
        100.0 * (full.resolution - removed.resolution);
    add_map.SetBinContent(crystal % 5 + 1, crystal / 5 + 1, add_delta);
    remove_map.SetBinContent(crystal % 5 + 1, crystal / 5 + 1,
                             remove_delta);
    map_values.push_back(add_delta);
    map_values.push_back(remove_delta);
  }
  const double map_limit =
      1.10 * std::max(std::abs(finite_minimum(map_values)),
                      std::abs(finite_maximum(map_values)));
  for (TH2D* histogram : {&add_map, &remove_map}) {
    style_crystal_map(*histogram);
    histogram->SetMinimum(-map_limit);
    histogram->SetMaximum(map_limit);
    histogram->Write();
  }

  const std::string canvas_name = analysis.policy->key + "_inclusion_scans";
  TCanvas canvas(canvas_name.c_str(), canvas_name.c_str(), 1800, 1000);
  canvas.Divide(2, 2, 0.005, 0.005);
  gStyle->SetPaintTextFormat("+.3f");
  canvas.cd(1);
  gPad->SetRightMargin(0.16);
  add_map.DrawCopy("COLZ TEXT");
  draw_ring_crystal_labels(options);
  canvas.cd(2);
  gPad->SetRightMargin(0.16);
  remove_map.DrawCopy("COLZ TEXT");
  draw_ring_crystal_labels(options);

  canvas.cd(3);
  gPad->SetGridy();
  TH1D envelope_frame((prefix + "_envelope_frame").c_str(),
                      "Even-trained best subset, odd-event validation;"
                      "Number of neighbors;Gaussian sigma/mean (%)",
                      9, -0.5, 8.5);
  std::vector<double> even_resolution(9,
      std::numeric_limits<double>::quiet_NaN());
  std::vector<double> odd_resolution(9,
      std::numeric_limits<double>::quiet_NaN());
  std::vector<double> all_resolution(9,
      std::numeric_limits<double>::quiet_NaN());
  for (const auto& configuration : analysis.configurations) {
    if (!configuration.selected_even_best) {
      continue;
    }
    const std::size_t count = configuration.number_of_neighbors;
    even_resolution[count] = 100.0 * configuration.even_resolution;
    odd_resolution[count] = 100.0 * configuration.odd_resolution;
    all_resolution[count] = 100.0 * configuration.resolution;
  }
  std::vector<double> combined = even_resolution;
  combined.insert(combined.end(), odd_resolution.begin(), odd_resolution.end());
  const double resolution_low = finite_minimum(combined);
  const double resolution_high = finite_maximum(combined);
  const double resolution_span = std::max(0.1, resolution_high-resolution_low);
  envelope_frame.SetMinimum(resolution_low - 0.20 * resolution_span);
  envelope_frame.SetMaximum(resolution_high + 0.25 * resolution_span);
  envelope_frame.SetStats(false);
  envelope_frame.DrawCopy("axis");
  TGraph even_graph;
  TGraph odd_graph;
  TGraph all_graph;
  for (int count = 0; count <= 8; ++count) {
    if (std::isfinite(even_resolution[static_cast<std::size_t>(count)])) {
      even_graph.SetPoint(even_graph.GetN(), count,
                          even_resolution[static_cast<std::size_t>(count)]);
      odd_graph.SetPoint(odd_graph.GetN(), count,
                         odd_resolution[static_cast<std::size_t>(count)]);
      all_graph.SetPoint(all_graph.GetN(), count,
                         all_resolution[static_cast<std::size_t>(count)]);
    }
  }
  even_graph.SetLineColor(kBlue + 1);
  even_graph.SetMarkerColor(kBlue + 1);
  even_graph.SetMarkerStyle(20);
  even_graph.SetLineWidth(2);
  odd_graph.SetLineColor(kRed + 1);
  odd_graph.SetMarkerColor(kRed + 1);
  odd_graph.SetMarkerStyle(21);
  odd_graph.SetLineWidth(2);
  all_graph.SetLineColor(kGray + 2);
  all_graph.SetMarkerColor(kGray + 2);
  all_graph.SetMarkerStyle(24);
  all_graph.SetLineStyle(2);
  even_graph.DrawClone("LP same");
  odd_graph.DrawClone("LP same");
  all_graph.DrawClone("LP same");
  TLegend envelope_legend(0.55, 0.69, 0.89, 0.88);
  envelope_legend.SetBorderSize(0);
  envelope_legend.AddEntry(&even_graph, "Training (even)", "lp");
  envelope_legend.AddEntry(&odd_graph, "Validation (odd)", "lp");
  envelope_legend.AddEntry(&all_graph, "All events", "lp");
  envelope_legend.DrawClone();

  canvas.cd(4);
  gPad->SetGrid();
  std::vector<double> containments;
  std::vector<double> resolutions;
  for (const auto& configuration : analysis.configurations) {
    containments.push_back(100.0 * configuration.containment);
    resolutions.push_back(100.0 * configuration.resolution);
  }
  const double containment_low = finite_minimum(containments);
  const double containment_high = finite_maximum(containments);
  const double pareto_low = finite_minimum(resolutions);
  const double pareto_high = finite_maximum(resolutions);
  TH2D pareto_frame((prefix + "_pareto_frame").c_str(),
                    "Resolution-containment scan (all 256 subsets);"
                    "Peak containment relative to reference (%);"
                    "Gaussian sigma/mean (%)",
                    100, containment_low - 1.0, containment_high + 1.0, 100,
                    pareto_low - 0.3, pareto_high + 0.3);
  pareto_frame.SetStats(false);
  pareto_frame.DrawCopy("axis");
  std::array<TGraph, 9> pareto_graphs;
  for (const auto& configuration : analysis.configurations) {
    auto& graph =
        pareto_graphs[configuration.number_of_neighbors];
    graph.SetPoint(graph.GetN(), 100.0 * configuration.containment,
                   100.0 * configuration.resolution);
  }
  for (std::size_t count = 0; count < pareto_graphs.size(); ++count) {
    auto& graph = pareto_graphs[count];
    graph.SetMarkerStyle(count == 0U || count == 8U ? 20 : 7);
    graph.SetMarkerSize(count == 0U || count == 8U ? 1.2 : 0.7);
    graph.SetMarkerColor(TColor::GetColorPalette(
        static_cast<int>(count * (gStyle->GetNumberOfColors() - 1) / 8U)));
    graph.DrawClone("P same");
  }
  TLatex note;
  note.SetNDC();
  note.SetTextSize(0.038);
  note.DrawLatex(0.16, 0.87,
                 "Color: number of neighbors (blue 0, yellow 8)");
  report.save(canvas,
              join_path({options.output, "plots", canvas_name + ".png"}));
}

void write_root_trees(TFile& output,
                      const DiagnosticOptions& options,
                      const std::vector<PolicyAnalysis>& analyses) {
  output.cd();
  TTree metadata("metadata", "Cluster diagnostics configuration");
  int signal_run = options.signal_run;
  int pedestal_run = options.pedestal_run;
  int central_crystal = options.central_crystal;
  int window_start = options.window_start;
  int window_end = options.window_end;
  int pedestal_samples = options.pedestal_samples;
  double fit_window_sigma = options.fit_window_sigma;
  double strict_resolution = options.strict_resolution;
  char coefficient_mode[16] = {};
  std::snprintf(coefficient_mode, sizeof(coefficient_mode), "%s",
                cluster_diagnostics::coefficient_mode_name(
                    options.coefficient_mode));
  char neighbor_crystals[128] = {};
  std::snprintf(neighbor_crystals, sizeof(neighbor_crystals), "%s",
                crystal_list_string(options.neighbors, ',').c_str());
  metadata.Branch("signal_run", &signal_run, "signal_run/I");
  metadata.Branch("pedestal_run", &pedestal_run, "pedestal_run/I");
  metadata.Branch("central_crystal", &central_crystal,
                  "central_crystal/I");
  metadata.Branch("window_start", &window_start, "window_start/I");
  metadata.Branch("window_end", &window_end, "window_end/I");
  metadata.Branch("pedestal_samples", &pedestal_samples,
                  "pedestal_samples/I");
  metadata.Branch("fit_window_sigma", &fit_window_sigma,
                  "fit_window_sigma/D");
  metadata.Branch("strict_resolution", &strict_resolution,
                  "strict_resolution/D");
  metadata.Branch("coefficient_mode", coefficient_mode,
                  "coefficient_mode/C");
  metadata.Branch("neighbor_crystals", neighbor_crystals,
                  "neighbor_crystals/C");
  metadata.Fill();
  metadata.Write();

  for (const auto& analysis : analyses) {
    TDirectory* directory = output.GetDirectory(analysis.policy->key.c_str());
    if (directory == nullptr) {
      directory = output.mkdir(analysis.policy->key.c_str());
    }
    if (directory == nullptr) {
      throw std::runtime_error("cannot create ROOT directory for " +
                               analysis.policy->key);
    }
    directory->cd();
    TTree signal_tree("signal_events", "Common-quality Run 411 events");
    std::uint32_t event_number = 0;
    std::array<double, kCrystalCount> crystal_signal{};
    double reference_signal = 0.0;
    Bool_t reference_peak = false;
    signal_tree.Branch("event_number", &event_number, "event_number/i");
    signal_tree.Branch("crystal_signal", crystal_signal.data(),
                       "crystal_signal[25]/D");
    signal_tree.Branch("reference_signal", &reference_signal,
                       "reference_signal/D");
    signal_tree.Branch("reference_peak", &reference_peak,
                       "reference_peak/O");
    for (const auto& event : analysis.signal->events) {
      event_number = event.event_number;
      crystal_signal = event.crystal_signal;
      reference_signal = cluster_diagnostics::sum_crystals(
          event.crystal_signal, analysis.reference_mask);
      reference_peak = reference_signal >= analysis.reference_fit.range_low &&
                       reference_signal <= analysis.reference_fit.range_high;
      signal_tree.Fill();
    }
    signal_tree.Write();

    TTree pedestal_tree("pedestal_events", "Common-quality Run 430 events");
    pedestal_tree.Branch("event_number", &event_number, "event_number/i");
    pedestal_tree.Branch("crystal_signal", crystal_signal.data(),
                         "crystal_signal[25]/D");
    pedestal_tree.Branch("reference_signal", &reference_signal,
                         "reference_signal/D");
    for (const auto& event : analysis.pedestal->events) {
      event_number = event.event_number;
      crystal_signal = event.crystal_signal;
      reference_signal = cluster_diagnostics::sum_crystals(
          event.crystal_signal, analysis.reference_mask);
      pedestal_tree.Fill();
    }
    pedestal_tree.Write();

    TTree scan_tree("cluster_scan", "All central-plus-neighbor subsets");
    unsigned int neighbor_bits = 0U;
    int number_of_neighbors = 0;
    Bool_t fit_valid = false;
    Bool_t selected_even_best = false;
    double fit_mean = 0.0;
    double fit_sigma = 0.0;
    double resolution = 0.0;
    double even_resolution = 0.0;
    double odd_resolution = 0.0;
    double containment = 0.0;
    double pedestal_rms = 0.0;
    double pedestal_robust_sigma = 0.0;
    char crystals[128] = {};
    scan_tree.Branch("neighbor_bits", &neighbor_bits, "neighbor_bits/i");
    scan_tree.Branch("number_of_neighbors", &number_of_neighbors,
                     "number_of_neighbors/I");
    scan_tree.Branch("crystals", crystals, "crystals/C");
    scan_tree.Branch("fit_valid", &fit_valid, "fit_valid/O");
    scan_tree.Branch("fit_mean", &fit_mean, "fit_mean/D");
    scan_tree.Branch("fit_sigma", &fit_sigma, "fit_sigma/D");
    scan_tree.Branch("resolution", &resolution, "resolution/D");
    scan_tree.Branch("even_resolution", &even_resolution,
                     "even_resolution/D");
    scan_tree.Branch("odd_resolution", &odd_resolution,
                     "odd_resolution/D");
    scan_tree.Branch("containment", &containment, "containment/D");
    scan_tree.Branch("pedestal_rms", &pedestal_rms, "pedestal_rms/D");
    scan_tree.Branch("pedestal_robust_sigma", &pedestal_robust_sigma,
                     "pedestal_robust_sigma/D");
    scan_tree.Branch("selected_even_best", &selected_even_best,
                     "selected_even_best/O");
    for (const auto& configuration : analysis.configurations) {
      neighbor_bits = configuration.neighbor_bits;
      number_of_neighbors =
          static_cast<int>(configuration.number_of_neighbors);
      std::snprintf(crystals, sizeof(crystals), "%s",
                    crystal_list_string(configuration.crystals, ',').c_str());
      fit_valid = configuration.fit.valid;
      fit_mean = configuration.fit.mean;
      fit_sigma = configuration.fit.sigma;
      resolution = configuration.resolution;
      even_resolution = configuration.even_resolution;
      odd_resolution = configuration.odd_resolution;
      containment = configuration.containment;
      pedestal_rms = configuration.pedestal_rms;
      pedestal_robust_sigma = configuration.pedestal_robust_sigma;
      selected_even_best = configuration.selected_even_best;
      scan_tree.Fill();
    }
    scan_tree.Write();
  }
}

int run_diagnostics(const DiagnosticOptions& options) {
  create_directories(options.output);
  create_directories(join_path({options.output, "plots"}));
  const auto mapping = read_mapping(options.mapping);
  auto channels = read_calibration(options, mapping);
  if (options.coefficient_mode ==
      cluster_diagnostics::CoefficientMode::local) {
    apply_local_coefficients(options, mapping, channels);
  }
  const auto policies = make_policies(options, channels);
  std::cout << "Coefficient mode: "
            << cluster_diagnostics::coefficient_mode_name(
                   options.coefficient_mode)
            << '\n';
  std::cout << "Reading signal Run " << options.signal_run << "...\n";
  const auto signal_data =
      scan_run(options, options.signal_run, channels, policies);
  std::cout << "Reading pedestal Run " << options.pedestal_run << "...\n";
  const auto pedestal_data =
      scan_run(options, options.pedestal_run, channels, policies);

  std::vector<PolicyAnalysis> analyses;
  analyses.reserve(policies.size());
  for (std::size_t policy = 0; policy < policies.size(); ++policy) {
    std::cout << "Analyzing policy " << policies[policy].key << ": Run "
              << options.signal_run << " selected "
              << signal_data[policy].events.size() << "/"
              << signal_data[policy].counts.processed << ", Run "
              << options.pedestal_run << " selected "
              << pedestal_data[policy].events.size() << "/"
              << pedestal_data[policy].counts.processed << " events\n";
    analyses.push_back(analyze_policy(options, policies[policy],
                                      signal_data[policy],
                                      pedestal_data[policy]));
  }
  write_csv_outputs(options, analyses);
  write_summary(options, analyses);

  const std::string root_path =
      join_path({options.output, "cluster_diagnostics.root"});
  TFile output(root_path.c_str(), "RECREATE");
  if (output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  for (const auto& policy : policies) {
    if (output.mkdir(policy.key.c_str()) == nullptr) {
      throw std::runtime_error("cannot create ROOT policy directory");
    }
  }
  write_root_trees(output, options, analyses);
  ReportWriter report(
      join_path({options.output, "cluster_diagnostics_report.pdf"}));
  for (const auto& analysis : analyses) {
    draw_fit_overview(output, options, analysis, report);
    draw_crystal_maps(output, options, analysis, report);
    draw_covariance_page(output, options, analysis, report);
    draw_variance_page(output, options, analysis, report);
    draw_scan_page(output, options, analysis, report);
  }
  report.finish();
  output.Write();
  output.Close();
  std::cout << "Outputs written to " << options.output << '\n';
  return 0;
}

}  // namespace cluster_diagnostics_app

#ifndef CLUSTER_DIAGNOSTICS_NO_MAIN
int main(int argc, char** argv) {
  try {
    const auto parsed =
        cluster_diagnostics_app::parse_options(argc, argv);
    if (parsed.second) {
      cluster_diagnostics_app::print_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return cluster_diagnostics_app::run_diagnostics(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
#endif
