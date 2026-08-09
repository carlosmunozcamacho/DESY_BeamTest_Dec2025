/**
 * @file audit_timestamps.cpp
 * @brief Timestamp audit with a scanned coherent anchor for exceptional Run 997.
 *
 * This isolated variant searches beyond source row zero for a stable same-row
 * FPGA block before determining integer trigger phases.  It is compiled only
 * through build/realign_fpga_root_scanned_anchor; ordinary December runs use
 * src/audit_timestamps.cpp.  See the parent README for assumptions and usage.
 */
#define CLUSTER_DIAGNOSTICS_NO_MAIN
#include "diagnose_cluster.cpp"
#undef CLUSTER_DIAGNOSTICS_NO_MAIN

#include "timestamp_reassociation.hpp"

#include <TDirectory.h>
#include <TGraph.h>
#include <TLegend.h>
#include <TLine.h>
#include <TMultiGraph.h>

#include <unordered_map>

namespace timestamp_audit_app {

constexpr std::size_t kFpgaCount = 4U;
constexpr std::size_t kScopeCount = 5U;
constexpr int kCrystalCount = cluster_diagnostics_app::kCrystalCount;
constexpr int kDetectorChannelCount =
    cluster_diagnostics_app::kDetectorChannelCount;
constexpr int kHardwareChannelCount =
    cluster_diagnostics_app::kHardwareChannelCount;

using TimestampArray = std::array<std::uint32_t, kFpgaCount>;
using TriggerArray = std::array<std::int64_t, kFpgaCount>;
using EntryArray = std::array<long long, kFpgaCount>;
using CrystalSignals = std::array<double, kCrystalCount>;

struct Options {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string channel_policy =
      "outputs/run411_neighbor_window_scan_strict/channel_policy.csv";
  std::string neighbor_calibration =
      "outputs/run411_neighbor_window_scan_strict/neighbor_calibration_scan.csv";
  std::string baseline_scan =
      "outputs/run411_neighbor_window_scan_strict/neighbor_window_scan.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output = "outputs/run411_timestamp_audit";
  std::string tree = "events";
  int signal_run = 411;
  int pedestal_run = 430;
  int reference_fpga = 2;
  int central_crystal = 12;
  std::vector<int> neighbors = {6, 7, 8, 11, 13, 16, 17, 18};
  std::vector<int> candidate_neighbors = {7, 8, 11, 16, 18};
  int central_window_start = 5;
  int central_window_end = 14;
  int neighbor_window_start = 6;
  int neighbor_window_end = 9;
  int neighbor_window_id = 48;
  int pedestal_samples = 3;
  double fit_window_sigma = 2.0;
  long long max_events = -1;
  bool output_explicit = false;
};

struct AuditChannel {
  MappingRow mapping;
  int detector_channel = -1;
  bool enabled = false;
  double coefficient = std::numeric_limits<double>::quiet_NaN();
};

struct CalibrationModel {
  std::vector<AuditChannel> channels;
  std::array<int, kCrystalCount> enabled_per_crystal{};
  std::array<double, kCrystalCount> correction_per_crystal{};
};

struct TimestampRow {
  long long entry = -1;
  std::uint32_t event_number = 0U;
  TimestampArray raw{};
  TriggerArray trigger_id{};
  bool coherent = false;
};

struct AlignmentCandidate {
  std::int64_t shift = 0;
  std::size_t overlap = 0U;
};

struct AlignmentAnchorChoice {
  TriggerArray shift{};
  long long start_entry = -1;
  long long length = 0;
  long long total_matches = 0;
  std::size_t minimum_pair_overlap = 0U;
  std::size_t pair_overlap_sum = 0U;
};

struct TimestampRun {
  int run = -1;
  std::string input_file;
  long long total_entries = 0;
  long long processed_entries = 0;
  std::uint64_t cadence = 0U;
  std::array<std::uint32_t, kFpgaCount> base_timestamp{};
  std::array<std::uint32_t, kFpgaCount> phase{};
  std::array<std::int64_t, kFpgaCount> lattice_shift{};
  std::array<std::size_t, kFpgaCount> unique_ids{};
  std::array<std::size_t, kFpgaCount> duplicate_ids{};
  std::array<std::size_t, kFpgaCount> missing_inside_span{};
  std::array<std::int64_t, kFpgaCount> minimum_id{};
  std::array<std::int64_t, kFpgaCount> maximum_id{};
  std::array<std::vector<AlignmentCandidate>, kFpgaCount> alignment_candidates;
  std::vector<TimestampRow> rows;
  std::array<std::map<std::int64_t, long long>, kFpgaCount> source_entry;
  std::vector<std::int64_t> common_trigger_ids;
  long long coherent_entries = 0;
  long long coherent_prefix_entries = 0;
  long long alignment_anchor_start = -1;
  long long alignment_anchor_entries = 0;
  long long first_incoherent_entry = -1;
  bool event_number_equals_entry = true;
  std::array<long long, kFpgaCount> minimum_source_displacement{};
  std::array<long long, kFpgaCount> maximum_source_displacement{};
};

struct Fragment {
  long long source_entry = -1;
  std::uint32_t source_event_number = 0U;
  std::int64_t trigger_id = 0;
  bool bad_num_samples = false;
  bool bad_channel = false;
  bool has_tot = false;
  bool has_hamming = false;
  bool saturated = false;
  CrystalSignals crystal_signal{};
};

using FragmentRow = std::array<Fragment, kFpgaCount>;

struct FragmentRun {
  int run = -1;
  std::vector<FragmentRow> rows;
};

struct AssembledEvent {
  std::int64_t trigger_id = -1;
  EntryArray source_entry{{-1, -1, -1, -1}};
  std::array<std::uint32_t, kFpgaCount> source_event_number{};
  TimestampArray source_timestamp{};
  bool coherent_source_row = false;
  bool selected = false;
  bool bad_num_samples = false;
  bool bad_channel = false;
  bool has_tot = false;
  bool has_hamming = false;
  bool saturated = false;
  CrystalSignals crystal_signal{};
};

struct SelectionCounts {
  long long processed = 0;
  long long selected = 0;
  long long reject_num_samples = 0;
  long long reject_bad_channel = 0;
  long long reject_tot = 0;
  long long reject_hamming = 0;
  long long reject_saturation = 0;
};

struct AssemblyData {
  std::string key;
  std::string label;
  std::vector<AssembledEvent> events;
  SelectionCounts counts;
};

struct ScopeDefinition {
  std::string key;
  std::string label;
  std::vector<int> crystals;
};

struct ScopeFit {
  GaussianFitResult full;
  GaussianFitResult even;
  GaussianFitResult odd;
  double full_resolution = std::numeric_limits<double>::quiet_NaN();
  double even_resolution = std::numeric_limits<double>::quiet_NaN();
  double odd_resolution = std::numeric_limits<double>::quiet_NaN();
};

struct ScopeSamples {
  std::vector<double> full;
  std::vector<double> even;
  std::vector<double> odd;
};

struct AssemblyAnalysis {
  const AssemblyData* assembly = nullptr;
  std::vector<ScopeSamples> samples;
  std::vector<ScopeFit> fits;
  std::array<double, kCrystalCount> central_correlation{};
  std::array<double, kCrystalCount> crystal_mean{};
  double central_ring_correlation =
      std::numeric_limits<double>::quiet_NaN();
  long long correlation_events = 0;
};

struct PedestalScope {
  double mean = std::numeric_limits<double>::quiet_NaN();
  double rms = std::numeric_limits<double>::quiet_NaN();
  double robust_sigma = std::numeric_limits<double>::quiet_NaN();
  long long entries = 0;
};

struct BaselineReference {
  bool available = false;
  long long common_events = 0;
  double full_resolution = std::numeric_limits<double>::quiet_NaN();
  double even_resolution = std::numeric_limits<double>::quiet_NaN();
  double odd_resolution = std::numeric_limits<double>::quiet_NaN();
};

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --mapping FILE                 Detector mapping CSV\n"
      << "  --channel-policy FILE          Frozen strict channel-policy CSV\n"
      << "  --neighbor-calibration FILE    Matched neighbor calibration scan\n"
      << "  --baseline-scan FILE           Existing dual-window baseline CSV\n"
      << "  --input-template PATH          printf-style ROOT input path\n"
      << "  --output DIR                   Dedicated output directory\n"
      << "  --tree NAME                    Input TTree (default: events)\n"
      << "  --signal-run N                 Beam run (default: 411)\n"
      << "  --pedestal-run N               Pedestal run (default: 430)\n"
      << "  --reference-fpga N             Trigger anchor FPGA (default: 2)\n"
      << "  --central-crystal N            Central crystal (default: 12)\n"
      << "  --neighbors LIST               Eight 3x3 neighbors\n"
      << "  --candidate-neighbors LIST     Five selected neighbors\n"
      << "  --central-window-start N       Central/outer first sample\n"
      << "  --central-window-end N         Central/outer last sample\n"
      << "  --neighbor-window-start N      Neighbor first sample\n"
      << "  --neighbor-window-end N        Neighbor last sample\n"
      << "  --neighbor-window-id N         Calibration window row ID\n"
      << "  --pedestal-samples N           Mean ADC samples [0,N-1]\n"
      << "  --fit-window-sigma X           Gaussian half-range\n"
      << "  --max-events N                 Process at most N rows per run\n"
      << "  --help                         Show this help\n";
}

std::vector<int> parse_crystal_list(const std::string& value,
                                    const std::string& context) {
  std::vector<int> result;
  for (const auto& field : split_csv(value)) {
    if (field.empty()) {
      throw std::runtime_error("empty crystal in " + context);
    }
    result.push_back(parse_int(field, context));
  }
  return result;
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
    } else if (argument == "--channel-policy") {
      options.channel_policy = require_value(argc, argv, index);
    } else if (argument == "--neighbor-calibration") {
      options.neighbor_calibration = require_value(argc, argv, index);
    } else if (argument == "--baseline-scan") {
      options.baseline_scan = require_value(argc, argv, index);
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
    } else if (argument == "--reference-fpga") {
      options.reference_fpga =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--central-crystal") {
      options.central_crystal =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--neighbors") {
      options.neighbors = parse_crystal_list(
          require_value(argc, argv, index), argument);
    } else if (argument == "--candidate-neighbors") {
      options.candidate_neighbors = parse_crystal_list(
          require_value(argc, argv, index), argument);
    } else if (argument == "--central-window-start") {
      options.central_window_start =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--central-window-end") {
      options.central_window_end =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--neighbor-window-start") {
      options.neighbor_window_start =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--neighbor-window-end") {
      options.neighbor_window_end =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--neighbor-window-id") {
      options.neighbor_window_id =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--pedestal-samples") {
      options.pedestal_samples =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--fit-window-sigma") {
      options.fit_window_sigma =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.max_events = std::stoll(require_value(argc, argv, index));
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }

  if (options.reference_fpga < 0 ||
      options.reference_fpga >= static_cast<int>(kFpgaCount)) {
    throw std::runtime_error("--reference-fpga must be in [0,3]");
  }
  if (options.central_crystal < 0 || options.central_crystal >= kCrystalCount) {
    throw std::runtime_error("invalid --central-crystal");
  }
  energy_reconstruction::validate_crystal_list(options.neighbors,
                                                kCrystalCount);
  energy_reconstruction::validate_crystal_list(options.candidate_neighbors,
                                                kCrystalCount);
  if (options.neighbors.size() != 8U ||
      options.candidate_neighbors.size() != 5U) {
    throw std::runtime_error(
        "the audit expects eight 3x3 neighbors and five candidate neighbors");
  }
  for (const int crystal : options.candidate_neighbors) {
    if (std::find(options.neighbors.begin(), options.neighbors.end(), crystal) ==
        options.neighbors.end()) {
      throw std::runtime_error("candidate neighbor is outside the 3x3 ring");
    }
  }
  adc_calibration::validate_window(options.central_window_start,
                                   options.central_window_end);
  adc_calibration::validate_window(options.neighbor_window_start,
                                   options.neighbor_window_end);
  adc_calibration::validate_pedestal_samples(options.pedestal_samples,
                                              options.central_window_start);
  adc_calibration::validate_pedestal_samples(options.pedestal_samples,
                                              options.neighbor_window_start);
  if (!(options.fit_window_sigma >= 1.0 && options.fit_window_sigma <= 4.0) ||
      !std::isfinite(options.fit_window_sigma)) {
    throw std::runtime_error("--fit-window-sigma must be in [1,4]");
  }
  if (options.max_events == 0 || options.max_events < -1) {
    throw std::runtime_error("--max-events must be positive or -1");
  }
  if (!options.output_explicit) {
    options.output = "outputs/run" + std::to_string(options.signal_run) +
                     "_timestamp_audit" +
                     (options.max_events >= 0 ? "_smoke" : "");
  }
  return {options, help};
}

std::map<std::string, std::size_t> csv_columns(
    const std::vector<std::string>& header,
    const std::string& path) {
  std::map<std::string, std::size_t> columns;
  for (std::size_t index = 0; index < header.size(); ++index) {
    if (!columns.emplace(header[index], index).second) {
      throw std::runtime_error("duplicate column '" + header[index] +
                               "' in " + path);
    }
  }
  return columns;
}

std::size_t required_column(
    const std::map<std::string, std::size_t>& columns,
    const std::string& name,
    const std::string& path) {
  const auto found = columns.find(name);
  if (found == columns.end()) {
    throw std::runtime_error("missing column '" + name + "' in " + path);
  }
  return found->second;
}

double csv_number(const std::string& value, const std::string& context) {
  return cluster_diagnostics_app::parse_csv_number(value, context);
}

bool csv_bool(const std::string& value, const std::string& context) {
  return cluster_diagnostics_app::parse_csv_bool(value, context);
}

bool contains_crystal(const std::vector<int>& crystals, const int crystal) {
  return std::find(crystals.begin(), crystals.end(), crystal) !=
         crystals.end();
}

std::string crystal_list(const std::vector<int>& crystals,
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

CalibrationModel read_calibration_model(const Options& options) {
  CalibrationModel model;
  const auto mapping = read_mapping(options.mapping);
  model.channels.resize(static_cast<std::size_t>(kDetectorChannelCount));
  for (int detector = 0; detector < kDetectorChannelCount; ++detector) {
    auto& channel = model.channels[static_cast<std::size_t>(detector)];
    channel.detector_channel = detector;
    channel.mapping = mapping[static_cast<std::size_t>(detector)];
  }

  std::ifstream input(options.channel_policy);
  if (!input) {
    throw std::runtime_error("cannot open channel policy: " +
                             options.channel_policy);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty channel policy: " +
                             options.channel_policy);
  }
  const auto header = split_csv(line);
  const auto columns = csv_columns(header, options.channel_policy);
  for (const std::string name :
       {"detector_channel", "crystal", "sipm", "hardware_channel",
        "frozen_enabled", "enabled_in_crystal",
        "missing_channel_correction", "reference_s5_s14_coefficient"}) {
    required_column(columns, name, options.channel_policy);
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
      throw std::runtime_error(options.channel_policy + ":" +
                               std::to_string(line_number) +
                               " has the wrong number of fields");
    }
    const std::string context =
        options.channel_policy + ":" + std::to_string(line_number);
    auto field = [&](const std::string& name) -> const std::string& {
      return fields[required_column(columns, name, options.channel_policy)];
    };
    const int detector = parse_int(field("detector_channel"), context);
    if (detector < 0 || detector >= kDetectorChannelCount ||
        seen[static_cast<std::size_t>(detector)]) {
      throw std::runtime_error("duplicate or invalid detector channel at " +
                               context);
    }
    seen[static_cast<std::size_t>(detector)] = true;
    auto& channel = model.channels[static_cast<std::size_t>(detector)];
    if (parse_int(field("crystal"), context) != channel.mapping.crystal ||
        parse_int(field("sipm"), context) != channel.mapping.sipm ||
        parse_int(field("hardware_channel"), context) !=
            channel.mapping.channel) {
      throw std::runtime_error("mapping/channel-policy mismatch at " +
                               context);
    }
    channel.enabled = csv_bool(field("frozen_enabled"), context);
    channel.coefficient =
        csv_number(field("reference_s5_s14_coefficient"), context);
    const int enabled_in_crystal =
        parse_int(field("enabled_in_crystal"), context);
    const double correction =
        csv_number(field("missing_channel_correction"), context);
    const std::size_t crystal =
        static_cast<std::size_t>(channel.mapping.crystal);
    if (model.enabled_per_crystal[crystal] == 0) {
      model.enabled_per_crystal[crystal] = enabled_in_crystal;
      model.correction_per_crystal[crystal] = correction;
    } else if (model.enabled_per_crystal[crystal] != enabled_in_crystal ||
               std::abs(model.correction_per_crystal[crystal] - correction) >
                   1.0e-12) {
      throw std::runtime_error("inconsistent crystal policy at " + context);
    }
    if (channel.enabled &&
        (!(channel.coefficient > 0.0) ||
         !std::isfinite(channel.coefficient))) {
      throw std::runtime_error("enabled channel has invalid coefficient at " +
                               context);
    }
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error("channel policy must contain channels 0-399");
  }
  for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
    int counted = 0;
    for (int sipm = 0; sipm < 16; ++sipm) {
      counted += model.channels[static_cast<std::size_t>(16 * crystal + sipm)]
                     .enabled;
    }
    if (counted != model.enabled_per_crystal[static_cast<std::size_t>(crystal)]) {
      throw std::runtime_error("enabled-channel count mismatch for crystal " +
                               std::to_string(crystal));
    }
    if (counted > 0) {
      const double expected = energy_reconstruction::missing_channel_scale(
          counted, cluster_diagnostics_app::kChannelsPerCrystal);
      if (std::abs(expected - model.correction_per_crystal[
                                  static_cast<std::size_t>(crystal)]) >
          1.0e-10) {
        throw std::runtime_error("missing-channel correction mismatch for c" +
                                 std::to_string(crystal));
      }
    }
  }

  std::ifstream neighbor_input(options.neighbor_calibration);
  if (!neighbor_input) {
    throw std::runtime_error("cannot open neighbor calibration: " +
                             options.neighbor_calibration);
  }
  if (!std::getline(neighbor_input, line)) {
    throw std::runtime_error("empty neighbor calibration: " +
                             options.neighbor_calibration);
  }
  const auto neighbor_header = split_csv(line);
  const auto neighbor_columns =
      csv_columns(neighbor_header, options.neighbor_calibration);
  for (const std::string name :
       {"window_id", "start", "end", "detector_channel", "crystal",
        "sipm", "hardware_channel", "frozen_enabled", "fit_valid",
        "window_coefficient"}) {
    required_column(neighbor_columns, name, options.neighbor_calibration);
  }
  std::array<bool, kDetectorChannelCount> neighbor_seen{};
  line_number = 1;
  while (std::getline(neighbor_input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != neighbor_header.size()) {
      throw std::runtime_error(options.neighbor_calibration + ":" +
                               std::to_string(line_number) +
                               " has the wrong number of fields");
    }
    const std::string context =
        options.neighbor_calibration + ":" + std::to_string(line_number);
    auto field = [&](const std::string& name) -> const std::string& {
      return fields[required_column(neighbor_columns, name,
                                    options.neighbor_calibration)];
    };
    if (parse_int(field("window_id"), context) !=
        options.neighbor_window_id) {
      continue;
    }
    if (parse_int(field("start"), context) != options.neighbor_window_start ||
        parse_int(field("end"), context) != options.neighbor_window_end) {
      throw std::runtime_error("neighbor window ID/configuration mismatch");
    }
    const int detector = parse_int(field("detector_channel"), context);
    if (detector < 0 || detector >= kDetectorChannelCount ||
        neighbor_seen[static_cast<std::size_t>(detector)]) {
      throw std::runtime_error("duplicate/invalid neighbor row at " + context);
    }
    auto& channel = model.channels[static_cast<std::size_t>(detector)];
    if (!contains_crystal(options.neighbors, channel.mapping.crystal)) {
      throw std::runtime_error("selected window contains a non-ring channel");
    }
    neighbor_seen[static_cast<std::size_t>(detector)] = true;
    if (parse_int(field("crystal"), context) != channel.mapping.crystal ||
        parse_int(field("sipm"), context) != channel.mapping.sipm ||
        parse_int(field("hardware_channel"), context) !=
            channel.mapping.channel ||
        csv_bool(field("frozen_enabled"), context) != channel.enabled) {
      throw std::runtime_error("neighbor calibration mapping/policy mismatch at " +
                               context);
    }
    const bool valid = csv_bool(field("fit_valid"), context);
    const double coefficient =
        csv_number(field("window_coefficient"), context);
    if (channel.enabled &&
        (!valid || !(coefficient > 0.0) || !std::isfinite(coefficient))) {
      throw std::runtime_error("enabled neighbor has invalid matched coefficient at " +
                               context);
    }
    if (channel.enabled) {
      channel.coefficient = coefficient;
    }
  }
  for (const int crystal : options.neighbors) {
    for (int sipm = 0; sipm < 16; ++sipm) {
      const std::size_t detector =
          static_cast<std::size_t>(16 * crystal + sipm);
      if (!neighbor_seen[detector]) {
        throw std::runtime_error("missing selected-window coefficient for c" +
                                 std::to_string(crystal) + " SiPM " +
                                 std::to_string(sipm));
      }
    }
  }
  const auto& central_mapping =
      model.channels[static_cast<std::size_t>(16 * options.central_crystal)]
          .mapping;
  if (central_mapping.fpga != options.reference_fpga) {
    throw std::runtime_error("reference FPGA does not contain central crystal");
  }
  return model;
}

BaselineReference read_baseline_reference(const Options& options) {
  BaselineReference result;
  std::ifstream input(options.baseline_scan);
  if (!input) {
    return result;
  }
  std::string line;
  if (!std::getline(input, line)) {
    return result;
  }
  const auto header = split_csv(line);
  const auto columns = csv_columns(header, options.baseline_scan);
  for (const std::string name :
       {"scope", "neighbor_window_id", "selected_primary",
        "common_signal_events", "full_sigma_over_mean",
        "even_sigma_over_mean", "odd_anchored_sigma_over_mean"}) {
    required_column(columns, name, options.baseline_scan);
  }
  int matches = 0;
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != header.size()) {
      throw std::runtime_error(options.baseline_scan + ":" +
                               std::to_string(line_number) +
                               " has the wrong number of fields");
    }
    const std::string context =
        options.baseline_scan + ":" + std::to_string(line_number);
    auto field = [&](const std::string& name) -> const std::string& {
      return fields[required_column(columns, name, options.baseline_scan)];
    };
    if (field("scope") != "candidate6" ||
        parse_int(field("neighbor_window_id"), context) !=
            options.neighbor_window_id ||
        !csv_bool(field("selected_primary"), context)) {
      continue;
    }
    ++matches;
    result.available = true;
    result.common_events = std::stoll(field("common_signal_events"));
    result.full_resolution =
        csv_number(field("full_sigma_over_mean"), context);
    result.even_resolution =
        csv_number(field("even_sigma_over_mean"), context);
    result.odd_resolution =
        csv_number(field("odd_anchored_sigma_over_mean"), context);
  }
  if (matches != 1) {
    throw std::runtime_error("expected exactly one selected candidate6 baseline");
  }
  return result;
}

std::vector<AlignmentCandidate> rank_alignment_candidates(
    const std::map<std::int64_t, long long>& reference,
    const std::map<std::int64_t, long long>& other,
    const std::vector<std::int64_t>& observed_same_row_shifts) {
  if (reference.empty() || other.empty()) {
    throw std::runtime_error("cannot align an empty timestamp stream");
  }
  std::vector<std::int64_t> reference_ids;
  std::vector<std::int64_t> other_ids;
  reference_ids.reserve(reference.size());
  other_ids.reserve(other.size());
  for (const auto& item : reference) {
    reference_ids.push_back(item.first);
  }
  for (const auto& item : other) {
    other_ids.push_back(item.first);
  }
  std::set<std::int64_t> candidate_shifts{0};
  // Same-row states are valuable anchor proposals, but a pathological run can
  // contain many transient offsets.  Keep only the most frequent states so
  // candidate scoring remains O(N), not O(N^2).
  std::map<std::int64_t, std::size_t> observed_frequency;
  for (const std::int64_t shift : observed_same_row_shifts) {
    ++observed_frequency[shift];
  }
  std::vector<std::pair<std::int64_t, std::size_t>> frequent_observed(
      observed_frequency.begin(), observed_frequency.end());
  std::sort(frequent_observed.begin(), frequent_observed.end(),
            [](const std::pair<std::int64_t, std::size_t>& lhs,
               const std::pair<std::int64_t, std::size_t>& rhs) {
              if (lhs.second != rhs.second) {
                return lhs.second > rhs.second;
              }
              if (std::abs(lhs.first) != std::abs(rhs.first)) {
                return std::abs(lhs.first) < std::abs(rhs.first);
              }
              return lhs.first < rhs.first;
            });
  const std::size_t observed_limit =
      std::min<std::size_t>(32U, frequent_observed.size());
  for (std::size_t index = 0; index < observed_limit; ++index) {
    candidate_shifts.insert(frequent_observed[index].first);
  }
  const std::size_t edge =
      std::min<std::size_t>(16U, std::min(reference_ids.size(),
                                          other_ids.size()));
  for (std::size_t i = 0; i < edge; ++i) {
    for (std::size_t j = 0; j < edge; ++j) {
      candidate_shifts.insert(reference_ids[i] - other_ids[j]);
      candidate_shifts.insert(
          reference_ids[reference_ids.size() - 1U - i] -
          other_ids[other_ids.size() - 1U - j]);
    }
  }
  for (const double fraction : {0.1, 0.25, 0.5, 0.75, 0.9}) {
    const std::size_t ri = static_cast<std::size_t>(
        fraction * static_cast<double>(reference_ids.size() - 1U));
    const std::size_t oi = static_cast<std::size_t>(
        fraction * static_cast<double>(other_ids.size() - 1U));
    for (int offset = -4; offset <= 4; ++offset) {
      const long long shifted = static_cast<long long>(oi) + offset;
      if (shifted >= 0 &&
          shifted < static_cast<long long>(other_ids.size())) {
        candidate_shifts.insert(
            reference_ids[ri] - other_ids[static_cast<std::size_t>(shifted)]);
      }
    }
  }
  std::unordered_map<std::int64_t, bool> reference_lookup;
  reference_lookup.reserve(reference.size() * 2U);
  for (const auto& item : reference) {
    reference_lookup.emplace(item.first, true);
  }
  std::vector<AlignmentCandidate> result;
  result.reserve(candidate_shifts.size());
  for (const std::int64_t shift : candidate_shifts) {
    AlignmentCandidate candidate;
    candidate.shift = shift;
    for (const auto& item : other) {
      candidate.overlap += reference_lookup.count(item.first + shift);
    }
    result.push_back(candidate);
  }
  std::sort(result.begin(), result.end(),
            [](const AlignmentCandidate& lhs,
               const AlignmentCandidate& rhs) {
              if (lhs.overlap != rhs.overlap) {
                return lhs.overlap > rhs.overlap;
              }
              if (std::abs(lhs.shift) != std::abs(rhs.shift)) {
                return std::abs(lhs.shift) < std::abs(rhs.shift);
              }
              return lhs.shift < rhs.shift;
            });
  if (result.size() > 10U) {
    const auto zero = std::find_if(
        result.begin(), result.end(),
        [](const AlignmentCandidate& candidate) { return candidate.shift == 0; });
    const AlignmentCandidate zero_candidate = *zero;
    result.resize(10U);
    if (std::none_of(
            result.begin(), result.end(),
            [](const AlignmentCandidate& candidate) {
              return candidate.shift == 0;
            })) {
      result.back() = zero_candidate;
    }
  }
  return result;
}

std::uint32_t shift_base_timestamp(const std::uint32_t base,
                                   const std::uint32_t cadence,
                                   const std::int64_t trigger_shift) {
  // Adding trigger_shift to every normalized ID is equivalent to moving the
  // timestamp base backwards by trigger_shift * cadence.  UInt32 subtraction
  // deliberately provides the timestamp-ring wraparound.
  const std::int64_t signed_offset =
      trigger_shift * static_cast<std::int64_t>(cadence);
  const std::uint32_t wrapped_offset =
      static_cast<std::uint32_t>(signed_offset);
  return base - wrapped_offset;
}

AlignmentAnchorChoice choose_scanned_alignment_anchor(
    const std::vector<TimestampRow>& rows,
    const std::array<std::vector<AlignmentCandidate>, kFpgaCount>& candidates,
    const std::array<std::size_t, kFpgaCount>& unique_ids,
    const std::size_t reference) {
  if (rows.empty()) {
    throw std::runtime_error("cannot choose an alignment anchor from no rows");
  }

  std::array<std::map<std::int64_t, std::size_t>, kFpgaCount>
      acceptable_overlap;
  acceptable_overlap[reference].emplace(0, unique_ids[reference]);

  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    if (fpga == reference) {
      continue;
    }
    if (candidates[fpga].empty()) {
      throw std::runtime_error("timestamp alignment candidate list is empty");
    }
    const std::size_t minimum_stream_size =
        std::min(unique_ids[reference], unique_ids[fpga]);
    const std::size_t minimum_required =
        static_cast<std::size_t>(0.95 * minimum_stream_size);
    // Use the ceiling of 0.1%: floor division rejected Run 997's strongly
    // same-row-anchored zero-shift state by one event (100 versus 99).
    const std::size_t allowed_loss = std::max<std::size_t>(
        10U, (minimum_stream_size + 999U) / 1000U);
    const std::size_t best_overlap = candidates[fpga].front().overlap;

    for (const AlignmentCandidate& candidate : candidates[fpga]) {
      if (candidate.overlap >= minimum_required &&
          best_overlap - candidate.overlap <= allowed_loss) {
        acceptable_overlap[fpga].emplace(candidate.shift,
                                         candidate.overlap);
      }
    }
    if (acceptable_overlap[fpga].empty()) {
      throw std::runtime_error(
          "no timestamp shift passes the full-stream overlap quality "
          "requirements for FPGA " +
          std::to_string(fpga));
    }
  }

  struct StateStatistics {
    AlignmentAnchorChoice choice;
    long long current_start = -1;
    long long current_length = 0;
    long long previous_entry = -2;
  };

  std::map<TriggerArray, StateStatistics> states;
  for (const TimestampRow& row : rows) {
    TriggerArray shift{};
    bool acceptable = true;
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      if (fpga == reference) {
        shift[fpga] = 0;
        continue;
      }
      shift[fpga] =
          row.trigger_id[reference] - row.trigger_id[fpga];
      if (acceptable_overlap[fpga].count(shift[fpga]) == 0U) {
        acceptable = false;
        break;
      }
    }
    if (!acceptable) {
      continue;
    }

    auto inserted = states.emplace(shift, StateStatistics{});
    StateStatistics& state = inserted.first->second;
    if (inserted.second) {
      state.choice.shift = shift;
      state.choice.minimum_pair_overlap =
          std::numeric_limits<std::size_t>::max();
      state.choice.pair_overlap_sum = 0U;
      for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
        if (fpga == reference) {
          continue;
        }
        const std::size_t overlap =
            acceptable_overlap[fpga].at(shift[fpga]);
        state.choice.minimum_pair_overlap =
            std::min(state.choice.minimum_pair_overlap, overlap);
        state.choice.pair_overlap_sum += overlap;
      }
    }

    ++state.choice.total_matches;
    if (state.previous_entry + 1 == row.entry) {
      ++state.current_length;
    } else {
      state.current_start = row.entry;
      state.current_length = 1;
    }
    state.previous_entry = row.entry;
    if (state.current_length > state.choice.length) {
      state.choice.length = state.current_length;
      state.choice.start_entry = state.current_start;
    }
  }

  if (states.empty()) {
    throw std::runtime_error(
        "no same-row timestamp state is compatible with the full-stream "
        "overlap candidates");
  }

  std::vector<AlignmentAnchorChoice> ranked;
  ranked.reserve(states.size());
  for (const auto& item : states) {
    ranked.push_back(item.second.choice);
  }
  auto absolute_shift_sum = [reference](const AlignmentAnchorChoice& choice) {
    std::uint64_t result = 0U;
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      if (fpga == reference) {
        continue;
      }
      const std::int64_t value = choice.shift[fpga];
      result += value < 0
                    ? static_cast<std::uint64_t>(-value)
                    : static_cast<std::uint64_t>(value);
    }
    return result;
  };
  std::sort(ranked.begin(), ranked.end(),
            [&](const AlignmentAnchorChoice& lhs,
                const AlignmentAnchorChoice& rhs) {
              if (lhs.length != rhs.length) {
                return lhs.length > rhs.length;
              }
              if (lhs.total_matches != rhs.total_matches) {
                return lhs.total_matches > rhs.total_matches;
              }
              if (lhs.minimum_pair_overlap != rhs.minimum_pair_overlap) {
                return lhs.minimum_pair_overlap >
                       rhs.minimum_pair_overlap;
              }
              if (lhs.pair_overlap_sum != rhs.pair_overlap_sum) {
                return lhs.pair_overlap_sum > rhs.pair_overlap_sum;
              }
              const std::uint64_t lhs_abs = absolute_shift_sum(lhs);
              const std::uint64_t rhs_abs = absolute_shift_sum(rhs);
              if (lhs_abs != rhs_abs) {
                return lhs_abs < rhs_abs;
              }
              return lhs.shift < rhs.shift;
            });

  const AlignmentAnchorChoice& best = ranked.front();
  if (best.length < 5) {
    throw std::runtime_error(
        "no five-row same-entry block validates a common timestamp phase");
  }

  // Refuse a genuinely unresolved phase choice.  This is intentionally
  // conservative: an exact tie means that timestamps alone do not identify
  // which repeated same-row state is the physical one.
  if (ranked.size() > 1U) {
    const AlignmentAnchorChoice& second = ranked[1];
    if (second.length == best.length &&
        second.total_matches == best.total_matches &&
        second.minimum_pair_overlap == best.minimum_pair_overlap &&
        second.pair_overlap_sum == best.pair_overlap_sum) {
      throw std::runtime_error(
          "multiple timestamp phase choices have indistinguishable "
          "same-row anchors and set overlaps");
    }
  }

  return best;
}

TimestampRun read_timestamp_run(const Options& options, const int run) {
  TimestampRun result;
  result.run = run;
  result.input_file = format_input_path(options.input_template, run);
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
  for (const std::string branch : {"event_number", "timestamps"}) {
    require_branch(*tree, branch);
  }
  tree->SetBranchStatus("*", 0);
  tree->SetBranchStatus("event_number", 1);
  tree->SetBranchStatus("timestamps", 1);
  std::uint32_t event_number = 0U;
  TimestampArray timestamps{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("timestamps", timestamps.data());

  result.total_entries = tree->GetEntries();
  result.processed_entries =
      options.max_events < 0
          ? result.total_entries
          : std::min(result.total_entries, options.max_events);
  if (result.processed_entries < 20) {
    throw std::runtime_error("timestamp audit requires at least 20 entries");
  }
  result.rows.reserve(static_cast<std::size_t>(result.processed_entries));
  std::vector<TimestampArray> raw_rows;
  raw_rows.reserve(static_cast<std::size_t>(result.processed_entries));
  timestamp_reassociation::TimestampStreams streams;
  for (auto& stream : streams) {
    stream.reserve(static_cast<std::size_t>(result.processed_entries));
  }
  for (long long entry = 0; entry < result.processed_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read timestamp entry " +
                               std::to_string(entry));
    }
    TimestampRow row;
    row.entry = entry;
    row.event_number = event_number;
    row.raw = timestamps;
    result.event_number_equals_entry =
        result.event_number_equals_entry &&
        event_number == static_cast<std::uint32_t>(entry);
    result.rows.push_back(row);
    raw_rows.push_back(timestamps);
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      timestamp_reassociation::SourceProvenance provenance;
      provenance.timestamp = timestamps[fpga];
      provenance.source_entry = entry;
      provenance.event_number = event_number;
      streams[fpga].push_back(provenance);
    }
  }
  result.cadence = timestamp_reassociation::infer_cadence(streams);
  if (result.cadence > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("timestamp cadence exceeds uint32 range");
  }
  const std::uint32_t cadence =
      static_cast<std::uint32_t>(result.cadence);
  const std::size_t reference =
      static_cast<std::size_t>(options.reference_fpga);

  // First construct a provisional lattice from source row zero.  These bases
  // need not represent one physical trigger: they are only used to express
  // all four streams on integer timestamp lattices and to discover the
  // relative integer trigger shifts.
  std::array<std::uint32_t, kFpgaCount> provisional_base{};
  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    provisional_base[fpga] = raw_rows.front()[fpga];
    timestamp_reassociation::validate_stream_base_phase(
        streams[fpga], provisional_base[fpga], cadence);
  }

  for (auto& row : result.rows) {
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      row.trigger_id[fpga] =
          timestamp_reassociation::normalized_trigger_id(
              row.raw[fpga], provisional_base[fpga], cadence);
    }
  }

  const auto provisional_indices =
      timestamp_reassociation::index_unique_trigger_ids(
          streams, provisional_base, cadence);
  std::array<std::map<std::int64_t, long long>, kFpgaCount>
      provisional_source_entry;
  std::array<std::size_t, kFpgaCount> provisional_unique_ids{};
  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    for (const auto& item : provisional_indices[fpga].unique) {
      provisional_source_entry[fpga].emplace(
          item.first, item.second.source_entry);
    }
    provisional_unique_ids[fpga] =
        provisional_source_entry[fpga].size();
    if (provisional_source_entry[fpga].empty()) {
      throw std::runtime_error(
          "timestamp stream has no unambiguous trigger IDs");
    }
  }

  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    if (fpga == reference) {
      result.alignment_candidates[fpga] = {
          {0, provisional_unique_ids[fpga]}};
      continue;
    }
    std::vector<std::int64_t> observed_same_row_shifts;
    observed_same_row_shifts.reserve(result.rows.size());
    for (const TimestampRow& row : result.rows) {
      observed_same_row_shifts.push_back(
          row.trigger_id[reference] - row.trigger_id[fpga]);
    }
    result.alignment_candidates[fpga] = rank_alignment_candidates(
        provisional_source_entry[reference],
        provisional_source_entry[fpga],
        observed_same_row_shifts);
  }

  const AlignmentAnchorChoice anchor =
      choose_scanned_alignment_anchor(
          result.rows, result.alignment_candidates,
          provisional_unique_ids, reference);
  result.lattice_shift = anchor.shift;
  result.alignment_anchor_start = anchor.start_entry;
  result.alignment_anchor_entries = anchor.length;

  // Convert the chosen integer shifts into actual bases.  From this point on,
  // equal normalized IDs mean equal physical trigger identity.
  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    result.base_timestamp[fpga] =
        shift_base_timestamp(provisional_base[fpga], cadence,
                             result.lattice_shift[fpga]);
    const auto validation =
        timestamp_reassociation::validate_stream_base_phase(
            streams[fpga], result.base_timestamp[fpga], cadence);
    result.phase[fpga] = validation.phase;
  }

  const auto trigger_indices =
      timestamp_reassociation::index_unique_trigger_ids(
          streams, result.base_timestamp, cadence);

  for (auto& row : result.rows) {
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      row.trigger_id[fpga] =
          timestamp_reassociation::normalized_trigger_id(
              row.raw[fpga], result.base_timestamp[fpga], cadence);
    }
  }

  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    for (const auto& item : trigger_indices[fpga].unique) {
      result.source_entry[fpga].emplace(item.first,
                                        item.second.source_entry);
    }
    result.duplicate_ids[fpga] = trigger_indices[fpga].ambiguous.size();
    result.unique_ids[fpga] = result.source_entry[fpga].size();
    if (result.source_entry[fpga].empty()) {
      throw std::runtime_error("timestamp stream has no unambiguous trigger IDs");
    }
    const auto& index = result.source_entry[fpga];
    result.minimum_id[fpga] = index.begin()->first;
    result.maximum_id[fpga] = index.rbegin()->first;
    const std::int64_t span =
        result.maximum_id[fpga] - result.minimum_id[fpga] + 1;
    std::size_t ambiguous_inside_span = 0U;
    for (const auto& item : trigger_indices[fpga].ambiguous) {
      ambiguous_inside_span +=
          item.first >= result.minimum_id[fpga] &&
          item.first <= result.maximum_id[fpga];
    }
    result.missing_inside_span[fpga] = static_cast<std::size_t>(span) -
                                       result.unique_ids[fpga] -
                                       ambiguous_inside_span;
  }

  long long coherent_prefix = 0;
  bool prefix_open = true;
  for (auto& row : result.rows) {
    row.coherent = true;
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      row.coherent =
          row.coherent && row.trigger_id[fpga] == row.trigger_id[reference];
    }
    if (row.coherent) {
      ++result.coherent_entries;
      if (prefix_open) {
        ++coherent_prefix;
      }
    } else {
      prefix_open = false;
      if (result.first_incoherent_entry < 0) {
        result.first_incoherent_entry = row.entry;
      }
    }
  }
  result.coherent_prefix_entries = coherent_prefix;

  // The selected anchor must remain coherent after the shifted bases are
  // applied.  This closes the loop between the scanned state and the final
  // trigger IDs used to build events.
  if (result.alignment_anchor_start < 0 ||
      result.alignment_anchor_entries < 5 ||
      result.alignment_anchor_start + result.alignment_anchor_entries >
          result.processed_entries) {
    throw std::logic_error("invalid timestamp alignment anchor accounting");
  }
  for (long long entry = result.alignment_anchor_start;
       entry < result.alignment_anchor_start +
                   result.alignment_anchor_entries;
       ++entry) {
    if (!result.rows[static_cast<std::size_t>(entry)].coherent) {
      throw std::logic_error(
          "selected timestamp anchor is not coherent after base shifting");
    }
  }

  const auto matches =
      timestamp_reassociation::intersect_unique_trigger_ids(trigger_indices);
  for (const auto& match : matches) {
    result.common_trigger_ids.push_back(match.trigger_id);
  }
  if (result.common_trigger_ids.empty()) {
    throw std::runtime_error("no complete all-FPGA trigger intersection");
  }
  std::array<std::set<long long>, kFpgaCount> reused_entries;
  result.minimum_source_displacement.fill(
      std::numeric_limits<long long>::max());
  result.maximum_source_displacement.fill(
      std::numeric_limits<long long>::min());
  for (const std::int64_t trigger_id : result.common_trigger_ids) {
    const long long reference_entry =
        result.source_entry[reference].at(trigger_id);
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      const long long source = result.source_entry[fpga].at(trigger_id);
      if (!reused_entries[fpga].insert(source).second) {
        throw std::runtime_error("timestamp reassociation reuses a fragment");
      }
      const long long displacement = source - reference_entry;
      result.minimum_source_displacement[fpga] = std::min(
          result.minimum_source_displacement[fpga], displacement);
      result.maximum_source_displacement[fpga] = std::max(
          result.maximum_source_displacement[fpga], displacement);
    }
  }
  tree->ResetBranchAddresses();
  const int previous_error_level = gErrorIgnoreLevel;
  gErrorIgnoreLevel = kFatal;
  input->Close();
  input.reset();
  gErrorIgnoreLevel = previous_error_level;
  return result;
}

FragmentRun scan_fragments(const Options& options,
                           const TimestampRun& timestamp_run,
                           const CalibrationModel& calibration) {
  FragmentRun result;
  result.run = timestamp_run.run;
  result.rows.resize(
      static_cast<std::size_t>(timestamp_run.processed_entries));
  std::unique_ptr<TFile> input(
      TFile::Open(timestamp_run.input_file.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open ROOT file: " +
                             timestamp_run.input_file);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("cannot find tree '" + options.tree + "'");
  }
  for (const std::string branch :
       {"event_number", "timestamps", "num_samples", "adc", "tot",
        "hamming"}) {
    require_branch(*tree, branch);
  }
  std::string good_branch = "good_channel_16i";
  if (tree->GetBranch(good_branch.c_str()) == nullptr) {
    good_branch = "good";
    require_branch(*tree, good_branch);
  }
  tree->SetBranchStatus("*", 0);
  const std::vector<std::string> enabled_branches = {
      "event_number", "timestamps", "num_samples", "adc", "tot",
      "hamming", good_branch};
  for (const std::string& branch : enabled_branches) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }
  std::uint32_t event_number = 0U;
  TimestampArray timestamps{};
  std::uint32_t num_samples = 0U;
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
  tree->SetBranchAddress("timestamps", timestamps.data());
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(64LL * 1024LL * 1024LL);

  for (long long entry = 0; entry < timestamp_run.processed_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read fragment entry " +
                               std::to_string(entry));
    }
    const auto& timestamp_row =
        timestamp_run.rows[static_cast<std::size_t>(entry)];
    if (event_number != timestamp_row.event_number ||
        timestamps != timestamp_row.raw) {
      throw std::runtime_error("timestamp first/second pass mismatch");
    }
    auto& fragments = result.rows[static_cast<std::size_t>(entry)];
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      fragments[fpga].source_entry = entry;
      fragments[fpga].source_event_number = event_number;
      fragments[fpga].trigger_id = timestamp_row.trigger_id[fpga];
      fragments[fpga].bad_num_samples =
          num_samples <
          static_cast<std::uint32_t>(adc_calibration::kNumSamples);
    }

    for (const auto& channel : calibration.channels) {
      if (!channel.enabled) {
        continue;
      }
      const int fpga_number = channel.mapping.fpga;
      if (fpga_number < 0 ||
          fpga_number >= static_cast<int>(kFpgaCount)) {
        throw std::runtime_error("mapping contains an invalid FPGA");
      }
      const std::size_t fpga = static_cast<std::size_t>(fpga_number);
      const int hardware_number = channel.mapping.channel;
      if (hardware_number < 144 * fpga_number ||
          hardware_number >= 144 * (fpga_number + 1)) {
        throw std::runtime_error(
            "mapping hardware channel lies outside its FPGA slice");
      }
      const std::size_t hardware =
          static_cast<std::size_t>(hardware_number);
      const std::size_t offset =
          hardware * static_cast<std::size_t>(adc_calibration::kNumSamples);
      auto& fragment = fragments[fpga];
      fragment.bad_channel = fragment.bad_channel || !good[hardware];
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        fragment.has_tot = fragment.has_tot || tot[cell] != 0U;
        fragment.has_hamming =
            fragment.has_hamming || hamming[cell] != 0U;
        fragment.saturated =
            fragment.saturated || adc[cell] >= kAdcSaturation;
      }
      const int crystal_number = channel.mapping.crystal;
      const bool immediate_neighbor =
          contains_crystal(options.neighbors, crystal_number);
      const int window_start = immediate_neighbor
                                   ? options.neighbor_window_start
                                   : options.central_window_start;
      const int window_end = immediate_neighbor
                                 ? options.neighbor_window_end
                                 : options.central_window_end;
      const double signal =
          channel.coefficient * adc_calibration::integrate_signal(
                                    adc.data() + offset, window_start,
                                    window_end, options.pedestal_samples);
      fragment.crystal_signal[static_cast<std::size_t>(crystal_number)] +=
          signal;
    }
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      auto& fragment = fragments[fpga];
      for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
        if (fragment.crystal_signal[static_cast<std::size_t>(crystal)] == 0.0) {
          continue;
        }
        fragment.crystal_signal[static_cast<std::size_t>(crystal)] *=
            calibration.correction_per_crystal[
                static_cast<std::size_t>(crystal)];
      }
    }
  }
  tree->ResetBranchAddresses();
  const int previous_error_level = gErrorIgnoreLevel;
  gErrorIgnoreLevel = kFatal;
  input->Close();
  input.reset();
  gErrorIgnoreLevel = previous_error_level;
  return result;
}

AssembledEvent assemble_event(
    const TimestampRun& timestamps,
    const FragmentRun& fragments,
    const std::int64_t trigger_id,
    const EntryArray& source_entries,
    const bool require_matching_trigger) {
  AssembledEvent event;
  event.trigger_id = trigger_id;
  event.source_entry = source_entries;
  event.coherent_source_row = true;
  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    const long long source = source_entries[fpga];
    if (source < 0 ||
        source >= static_cast<long long>(fragments.rows.size())) {
      throw std::runtime_error("source entry is outside fragment run");
    }
    event.coherent_source_row =
        event.coherent_source_row && source == source_entries[0];
    const auto& fragment =
        fragments.rows[static_cast<std::size_t>(source)][fpga];
    if (require_matching_trigger && fragment.trigger_id != trigger_id) {
      throw std::runtime_error("reassociated fragment trigger mismatch");
    }
    event.source_event_number[fpga] = fragment.source_event_number;
    event.source_timestamp[fpga] =
        timestamps.rows[static_cast<std::size_t>(source)].raw[fpga];
    event.bad_num_samples =
        event.bad_num_samples || fragment.bad_num_samples;
    event.bad_channel = event.bad_channel || fragment.bad_channel;
    event.has_tot = event.has_tot || fragment.has_tot;
    event.has_hamming = event.has_hamming || fragment.has_hamming;
    event.saturated = event.saturated || fragment.saturated;
    for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
      event.crystal_signal[static_cast<std::size_t>(crystal)] +=
          fragment.crystal_signal[static_cast<std::size_t>(crystal)];
    }
  }
  event.selected = !(event.bad_num_samples || event.bad_channel ||
                     event.has_tot || event.has_hamming || event.saturated);
  return event;
}

void count_event(const AssembledEvent& event, SelectionCounts& counts) {
  ++counts.processed;
  counts.reject_num_samples += event.bad_num_samples;
  counts.reject_bad_channel += event.bad_channel;
  counts.reject_tot += event.has_tot;
  counts.reject_hamming += event.has_hamming;
  counts.reject_saturation += event.saturated;
  counts.selected += event.selected;
}

std::pair<AssemblyData, AssemblyData> assemble_run(
    const Options& options,
    const TimestampRun& timestamps,
    const FragmentRun& fragments) {
  AssemblyData original;
  original.key = "entry_original";
  original.label = "Original same-entry assembly";
  original.events.reserve(timestamps.rows.size());
  const std::size_t reference =
      static_cast<std::size_t>(options.reference_fpga);
  for (const auto& row : timestamps.rows) {
    EntryArray entries{};
    entries.fill(row.entry);
    AssembledEvent event = assemble_event(
        timestamps, fragments, row.trigger_id[reference], entries, false);
    event.coherent_source_row = row.coherent;
    count_event(event, original.counts);
    original.events.push_back(std::move(event));
  }

  AssemblyData reassociated;
  reassociated.key = "timestamp_reassociated";
  reassociated.label = "Timestamp-reassociated assembly";
  reassociated.events.reserve(timestamps.common_trigger_ids.size());
  for (const std::int64_t trigger_id : timestamps.common_trigger_ids) {
    EntryArray entries{};
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      entries[fpga] = timestamps.source_entry[fpga].at(trigger_id);
    }
    AssembledEvent event = assemble_event(
        timestamps, fragments, trigger_id, entries, true);
    count_event(event, reassociated.counts);
    reassociated.events.push_back(std::move(event));
  }
  return {std::move(original), std::move(reassociated)};
}

AssemblyData coherent_subset(const AssemblyData& original) {
  AssemblyData result;
  result.key = "coherent_only";
  result.label = "Original entries with all timestamps coherent";
  for (const auto& event : original.events) {
    if (!event.coherent_source_row) {
      continue;
    }
    count_event(event, result.counts);
    result.events.push_back(event);
  }
  return result;
}

const AssembledEvent& original_reference_anchor(
    const AssemblyData& original,
    const AssembledEvent& reassociated,
    const int reference_fpga) {
  const long long source = reassociated.source_entry[
      static_cast<std::size_t>(reference_fpga)];
  if (source < 0 || source >= static_cast<long long>(original.events.size())) {
    throw std::runtime_error("reassociated trigger lacks an original anchor");
  }
  const AssembledEvent& anchor =
      original.events[static_cast<std::size_t>(source)];
  if (anchor.trigger_id != reassociated.trigger_id) {
    throw std::runtime_error("original reference anchor has the wrong trigger ID");
  }
  return anchor;
}

std::pair<AssemblyData, AssemblyData> paired_quality_samples(
    const AssemblyData& original,
    const AssemblyData& reassociated,
    const int reference_fpga) {
  AssemblyData paired_original;
  paired_original.key = "paired_original";
  paired_original.label = "Original assembly, paired common-quality events";
  AssemblyData paired_reassociated;
  paired_reassociated.key = "paired_reassociated";
  paired_reassociated.label =
      "Reassociated assembly, paired common-quality events";
  for (const auto& corrected : reassociated.events) {
    const AssembledEvent& raw = original_reference_anchor(
        original, corrected, reference_fpga);
    ++paired_original.counts.processed;
    ++paired_reassociated.counts.processed;
    if (!raw.selected || !corrected.selected) {
      continue;
    }
    AssembledEvent raw_copy = raw;
    AssembledEvent corrected_copy = corrected;
    raw_copy.selected = true;
    corrected_copy.selected = true;
    paired_original.events.push_back(std::move(raw_copy));
    paired_reassociated.events.push_back(std::move(corrected_copy));
    ++paired_original.counts.selected;
    ++paired_reassociated.counts.selected;
  }
  return {std::move(paired_original), std::move(paired_reassociated)};
}

double same_fpga_closure(const AssemblyData& original,
                         const AssemblyData& reassociated,
                         const std::vector<int>& crystals,
                         const int reference_fpga) {
  double maximum_difference = 0.0;
  for (const auto& corrected : reassociated.events) {
    const AssembledEvent& raw = original_reference_anchor(
        original, corrected, reference_fpga);
    for (const int crystal : crystals) {
      maximum_difference = std::max(
          maximum_difference,
          std::abs(raw.crystal_signal[static_cast<std::size_t>(crystal)] -
                   corrected.crystal_signal[
                       static_cast<std::size_t>(crystal)]));
    }
  }
  return maximum_difference;
}

int crystal_fpga(const CalibrationModel& calibration, const int crystal) {
  int result = -1;
  for (int sipm = 0; sipm < 16; ++sipm) {
    const int fpga = calibration
                         .channels[static_cast<std::size_t>(16 * crystal + sipm)]
                         .mapping.fpga;
    if (result < 0) {
      result = fpga;
    } else if (fpga != result) {
      throw std::runtime_error("one crystal spans multiple FPGA mappings");
    }
  }
  return result;
}

std::vector<int> active_crystals_on_fpga(
    const CalibrationModel& calibration,
    const int fpga) {
  std::vector<int> result;
  for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
    if (calibration.enabled_per_crystal[static_cast<std::size_t>(crystal)] > 0 &&
        crystal_fpga(calibration, crystal) == fpga) {
      result.push_back(crystal);
    }
  }
  return result;
}

std::vector<ScopeDefinition> make_scopes(
    const Options& options,
    const CalibrationModel& calibration) {
  std::vector<int> same_fpga = {options.central_crystal};
  for (const int crystal : options.neighbors) {
    if (crystal_fpga(calibration, crystal) == options.reference_fpga) {
      same_fpga.push_back(crystal);
    }
  }
  std::vector<int> candidate = {options.central_crystal};
  candidate.insert(candidate.end(), options.candidate_neighbors.begin(),
                   options.candidate_neighbors.end());
  std::vector<int> full = {options.central_crystal};
  full.insert(full.end(), options.neighbors.begin(), options.neighbors.end());
  std::vector<int> all_available;
  std::vector<int> unavailable;
  for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
    if (calibration.enabled_per_crystal[static_cast<std::size_t>(crystal)] > 0) {
      all_available.push_back(crystal);
    } else {
      unavailable.push_back(crystal);
    }
  }
  if (all_available.empty()) {
    throw std::runtime_error("no crystal has an enabled channel");
  }
  const std::string all_key =
      all_available.size() == static_cast<std::size_t>(kCrystalCount)
          ? "all25"
          : "all" + std::to_string(all_available.size()) + "_excluding_c" +
                crystal_list(unavailable, '_');
  const std::string all_label =
      all_available.size() == static_cast<std::size_t>(kCrystalCount)
          ? "All 25 crystals"
          : "All " + std::to_string(all_available.size()) +
                " available crystals (excluding c" +
                crystal_list(unavailable, '/') + ")";
  return {{"c12", "Crystal " + std::to_string(options.central_crystal),
           {options.central_crystal}},
          {"same_fpga3", "Same-FPGA crystals " + crystal_list(same_fpga, '+'),
           same_fpga},
          {"candidate6", "Optimized six-crystal subset", candidate},
          {"full3x3", "Complete central 3x3", full},
          {all_key, all_label, all_available}};
}

double sum_scope(const AssembledEvent& event,
                 const ScopeDefinition& scope) {
  double result = 0.0;
  for (const int crystal : scope.crystals) {
    result += event.crystal_signal[static_cast<std::size_t>(crystal)];
  }
  return result;
}

bool even_event(const AssembledEvent& event,
                const AssemblyData& assembly,
                const int reference_fpga) {
  if (assembly.key == "entry_original") {
    return event.source_event_number[
               static_cast<std::size_t>(reference_fpga)] %
               2U ==
           0U;
  }
  const std::int64_t parity = ((event.trigger_id % 2) + 2) % 2;
  return parity == 0;
}

ScopeFit fit_scope_samples(const Options& options,
                           const std::string& name,
                           const ScopeSamples& samples) {
  ScopeFit result;
  if (samples.full.size() >= 500U) {
    result.full = fit_high_energy_peak(
        samples.full, options.fit_window_sigma, name + "_full");
  } else {
    result.full.entries = samples.full.size();
    result.full.status = -10;
  }
  if (samples.even.size() >= 500U) {
    result.even = fit_high_energy_peak(
        samples.even, options.fit_window_sigma, name + "_even");
  } else {
    result.even.entries = samples.even.size();
    result.even.status = -10;
  }
  if (result.even.valid && samples.odd.size() >= 500U) {
    result.odd = fit_high_energy_peak(
        samples.odd, options.fit_window_sigma, name + "_odd",
        &result.even);
  } else {
    result.odd.entries = samples.odd.size();
    result.odd.status = -10;
  }
  result.full_resolution =
      cluster_diagnostics_app::gaussian_resolution(result.full);
  result.even_resolution =
      cluster_diagnostics_app::gaussian_resolution(result.even);
  result.odd_resolution =
      cluster_diagnostics_app::gaussian_resolution(result.odd);
  return result;
}

AssemblyAnalysis analyze_signal_assembly(
    const Options& options,
    const AssemblyData& assembly,
    const std::vector<ScopeDefinition>& scopes) {
  AssemblyAnalysis result;
  result.assembly = &assembly;
  result.samples.resize(scopes.size());
  result.fits.resize(scopes.size());
  result.central_correlation.fill(
      std::numeric_limits<double>::quiet_NaN());
  result.crystal_mean.fill(std::numeric_limits<double>::quiet_NaN());
  for (const auto& event : assembly.events) {
    if (!event.selected) {
      continue;
    }
    const bool is_even = even_event(event, assembly, options.reference_fpga);
    for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
      const double signal = sum_scope(event, scopes[scope]);
      result.samples[scope].full.push_back(signal);
      (is_even ? result.samples[scope].even : result.samples[scope].odd)
          .push_back(signal);
    }
  }
  for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
    result.fits[scope] = fit_scope_samples(
        options, "timestamp_" + assembly.key + "_" + scopes[scope].key,
        result.samples[scope]);
  }

  const auto candidate = std::find_if(
      scopes.begin(), scopes.end(),
      [](const ScopeDefinition& scope) { return scope.key == "candidate6"; });
  if (candidate == scopes.end()) {
    throw std::runtime_error("candidate6 scope is absent");
  }
  const std::size_t candidate_index =
      static_cast<std::size_t>(std::distance(scopes.begin(), candidate));
  const auto& candidate_fit = result.fits[candidate_index].full;
  if (!candidate_fit.valid) {
    return result;
  }
  cluster_diagnostics::RunningCovariance<kCrystalCount> covariance;
  for (const auto& event : assembly.events) {
    if (!event.selected) {
      continue;
    }
    const double signal = sum_scope(event, *candidate);
    if (signal < candidate_fit.range_low || signal > candidate_fit.range_high) {
      continue;
    }
    covariance.add(event.crystal_signal);
  }
  result.correlation_events = static_cast<long long>(covariance.count());
  if (covariance.count() < 2U) {
    return result;
  }
  const std::size_t central =
      static_cast<std::size_t>(options.central_crystal);
  for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
    const std::size_t index = static_cast<std::size_t>(crystal);
    result.crystal_mean[index] = covariance.mean(index);
    result.central_correlation[index] =
        covariance.correlation(central, index);
  }
  double ring_variance = 0.0;
  double central_ring_covariance = 0.0;
  for (const int lhs : options.neighbors) {
    central_ring_covariance += covariance.covariance(
        central, static_cast<std::size_t>(lhs));
    for (const int rhs : options.neighbors) {
      ring_variance += covariance.covariance(
          static_cast<std::size_t>(lhs), static_cast<std::size_t>(rhs));
    }
  }
  const double denominator = std::sqrt(
      std::max(0.0, covariance.covariance(central, central)) *
      std::max(0.0, ring_variance));
  if (denominator > 0.0) {
    result.central_ring_correlation =
        central_ring_covariance / denominator;
  }
  return result;
}

std::vector<PedestalScope> analyze_pedestal_assembly(
    const AssemblyData& assembly,
    const std::vector<ScopeDefinition>& scopes) {
  std::vector<std::vector<double>> samples(scopes.size());
  for (const auto& event : assembly.events) {
    if (!event.selected) {
      continue;
    }
    for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
      samples[scope].push_back(sum_scope(event, scopes[scope]));
    }
  }
  std::vector<PedestalScope> result(scopes.size());
  for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
    Moments moments;
    for (const double value : samples[scope]) {
      moments.add(value);
    }
    result[scope].entries = static_cast<long long>(samples[scope].size());
    result[scope].mean = moments.mean();
    result[scope].rms = moments.rms();
    if (!samples[scope].empty()) {
      result[scope].robust_sigma = cluster_diagnostics::r68(samples[scope]);
    }
  }
  return result;
}

void validate_baseline_closure(const Options& options,
                               const BaselineReference& baseline,
                               const AssemblyData& original,
                               const AssemblyAnalysis& analysis,
                               const std::vector<ScopeDefinition>& scopes) {
  if (options.max_events >= 0 || !baseline.available) {
    return;
  }
  const auto found = std::find_if(
      scopes.begin(), scopes.end(),
      [](const ScopeDefinition& scope) { return scope.key == "candidate6"; });
  const std::size_t index =
      static_cast<std::size_t>(std::distance(scopes.begin(), found));
  const auto& fit = analysis.fits[index];
  const double tolerance = 1.0e-9;
  if (original.counts.selected != baseline.common_events ||
      !fit.full.valid || !fit.even.valid || !fit.odd.valid ||
      std::abs(fit.full_resolution - baseline.full_resolution) > tolerance ||
      std::abs(fit.even_resolution - baseline.even_resolution) > tolerance ||
      std::abs(fit.odd_resolution - baseline.odd_resolution) > tolerance) {
    throw std::runtime_error(
        "original-entry reconstruction does not close to the existing "
        "selected dual-window baseline");
  }
}

const AssemblyAnalysis& find_analysis(
    const std::vector<AssemblyAnalysis>& analyses,
    const std::string& key) {
  const auto found = std::find_if(
      analyses.begin(), analyses.end(), [&](const AssemblyAnalysis& analysis) {
        return analysis.assembly != nullptr &&
               analysis.assembly->key == key;
      });
  if (found == analyses.end()) {
    throw std::runtime_error("missing assembly analysis: " + key);
  }
  return *found;
}

std::size_t scope_index(const std::vector<ScopeDefinition>& scopes,
                        const std::string& key) {
  const auto found = std::find_if(
      scopes.begin(), scopes.end(),
      [&](const ScopeDefinition& scope) { return scope.key == key; });
  if (found == scopes.end()) {
    throw std::runtime_error("missing scope: " + key);
  }
  return static_cast<std::size_t>(std::distance(scopes.begin(), found));
}

void write_timestamp_csv(const Options& options,
                         const std::vector<const TimestampRun*>& runs) {
  const std::string summary_path =
      join_path({options.output, "timestamp_summary.csv"});
  std::ofstream summary(summary_path);
  summary
      << "run,input,total_entries,processed_entries,cadence,reference_fpga,"
         "event_number_equals_entry,coherent_entries,coherent_fraction,"
         "coherent_prefix_entries,alignment_anchor_start,"
         "alignment_anchor_entries,alignment_anchor,first_incoherent_entry,"
         "common_trigger_ids,common_fraction\n";
  summary << std::setprecision(12);
  for (const auto* run : runs) {
    summary << run->run << ',' << run->input_file << ',' << run->total_entries
            << ',' << run->processed_entries << ',' << run->cadence << ','
            << options.reference_fpga << ','
            << static_cast<int>(run->event_number_equals_entry) << ','
            << run->coherent_entries << ','
            << static_cast<double>(run->coherent_entries) /
                   static_cast<double>(run->processed_entries)
            << ',' << run->coherent_prefix_entries << ','
            << run->alignment_anchor_start << ','
            << run->alignment_anchor_entries
            << ",scanned_same_row_coherent_block,"
            << run->first_incoherent_entry << ','
            << run->common_trigger_ids.size() << ','
            << static_cast<double>(run->common_trigger_ids.size()) /
                   static_cast<double>(run->processed_entries)
            << '\n';
  }
  summary.close();
  if (!summary) {
    throw std::runtime_error("failed to write " + summary_path);
  }

  const std::string streams_path =
      join_path({options.output, "timestamp_streams.csv"});
  std::ofstream streams(streams_path);
  streams
      << "run,fpga,base_timestamp,phase,cadence,unique_ids,ambiguous_ids,"
         "minimum_trigger_id,maximum_trigger_id,missing_ids_inside_span,"
         "chosen_alignment_shift,chosen_alignment_overlap,"
         "chosen_is_blind_optimum,blind_optimum_tied,"
         "best_alignment_shift,best_alignment_overlap,"
         "second_alignment_shift,second_alignment_overlap,"
         "minimum_source_entry_displacement,"
         "maximum_source_entry_displacement\n";
  for (const auto* run : runs) {
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      const auto& candidates = run->alignment_candidates[fpga];
      const AlignmentCandidate best = candidates.front();
      const AlignmentCandidate second =
          candidates.size() > 1U ? candidates[1] : best;
      const auto chosen_iterator = std::find_if(
          candidates.begin(), candidates.end(), [&](const AlignmentCandidate& candidate) {
            return candidate.shift == run->lattice_shift[fpga];
          });
      if (chosen_iterator == candidates.end()) {
        throw std::runtime_error(
            "chosen timestamp alignment is absent from candidate list");
      }
      const AlignmentCandidate chosen = *chosen_iterator;
      const std::size_t best_tie_count = static_cast<std::size_t>(std::count_if(
          candidates.begin(), candidates.end(),
          [&](const AlignmentCandidate& candidate) {
            return candidate.overlap == best.overlap;
          }));
      streams << run->run << ',' << fpga << ',' << run->base_timestamp[fpga]
              << ',' << run->phase[fpga] << ',' << run->cadence << ','
              << run->unique_ids[fpga] << ',' << run->duplicate_ids[fpga]
              << ',' << run->minimum_id[fpga] << ',' << run->maximum_id[fpga]
              << ',' << run->missing_inside_span[fpga] << ',' << chosen.shift
              << ',' << chosen.overlap << ','
              << static_cast<int>(chosen.overlap == best.overlap) << ','
              << static_cast<int>(best_tie_count > 1U) << ',' << best.shift << ','
              << best.overlap << ',' << second.shift << ','
              << second.overlap << ','
              << run->minimum_source_displacement[fpga] << ','
              << run->maximum_source_displacement[fpga] << '\n';
    }
  }
  streams.close();
  if (!streams) {
    throw std::runtime_error("failed to write " + streams_path);
  }

  const std::string states_path =
      join_path({options.output, "timestamp_states.csv"});
  std::ofstream states(states_path);
  states << "run,residual_fpga0,residual_fpga1,residual_fpga2,"
            "residual_fpga3,entries,fraction\n";
  states << std::setprecision(12);
  for (const auto* run : runs) {
    std::map<TriggerArray, long long> counts;
    const std::size_t reference =
        static_cast<std::size_t>(options.reference_fpga);
    for (const auto& row : run->rows) {
      TriggerArray residual{};
      for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
        residual[fpga] = row.trigger_id[fpga] - row.trigger_id[reference];
      }
      ++counts[residual];
    }
    for (const auto& item : counts) {
      states << run->run;
      for (const auto residual : item.first) {
        states << ',' << residual;
      }
      states << ',' << item.second << ','
             << static_cast<double>(item.second) /
                    static_cast<double>(run->processed_entries)
             << '\n';
    }
  }
  states.close();
  if (!states) {
    throw std::runtime_error("failed to write " + states_path);
  }

  const std::string rows_path =
      join_path({options.output, "timestamp_rows.csv"});
  std::ofstream rows(rows_path);
  rows << "run,entry,event_number,timestamp_fpga0,timestamp_fpga1,"
          "timestamp_fpga2,timestamp_fpga3,trigger_id_fpga0,"
          "trigger_id_fpga1,trigger_id_fpga2,trigger_id_fpga3,"
          "coherent\n";
  for (const auto* run : runs) {
    for (const auto& row : run->rows) {
      rows << run->run << ',' << row.entry << ',' << row.event_number;
      for (const auto value : row.raw) {
        rows << ',' << value;
      }
      for (const auto value : row.trigger_id) {
        rows << ',' << value;
      }
      rows << ',' << static_cast<int>(row.coherent) << '\n';
    }
  }
  rows.close();
  if (!rows) {
    throw std::runtime_error("failed to write " + rows_path);
  }

  const std::string map_path =
      join_path({options.output, "reassociation_map.csv"});
  std::ofstream map_output(map_path);
  map_output
      << "run,trigger_id,source_entry_fpga0,source_entry_fpga1,"
         "source_entry_fpga2,source_entry_fpga3,minimum_source_entry,"
         "maximum_source_entry,source_entry_span,originally_same_entry\n";
  for (const auto* run : runs) {
    for (const std::int64_t trigger_id : run->common_trigger_ids) {
      EntryArray entries{};
      for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
        entries[fpga] = run->source_entry[fpga].at(trigger_id);
      }
      const auto limits = std::minmax_element(entries.begin(), entries.end());
      const bool same = *limits.first == *limits.second;
      map_output << run->run << ',' << trigger_id;
      for (const auto entry : entries) {
        map_output << ',' << entry;
      }
      map_output << ',' << *limits.first << ',' << *limits.second << ','
                 << *limits.second - *limits.first << ','
                 << static_cast<int>(same) << '\n';
    }
  }
  map_output.close();
  if (!map_output) {
    throw std::runtime_error("failed to write " + map_path);
  }
}

void write_analysis_csv(
    const Options& options,
    const std::vector<ScopeDefinition>& scopes,
    const std::vector<AssemblyAnalysis>& signal_analyses,
    const std::vector<const AssemblyData*>& pedestal_assemblies,
    const std::vector<std::vector<PedestalScope>>& pedestal_results,
    const CalibrationModel& calibration) {
  const std::string energy_path =
      join_path({options.output, "energy_comparison.csv"});
  std::ofstream energy(energy_path);
  energy
      << "run,assembly,scope,crystals,processed_events,selected_events,"
         "full_entries,full_fit_performance,full_mean,full_sigma,"
         "full_sigma_over_mean,full_chi2_ndf,even_entries,"
         "even_fit_performance,even_mean,even_sigma,even_sigma_over_mean,"
         "odd_entries,odd_fit_performance,odd_mean,odd_sigma,"
         "odd_sigma_over_mean\n";
  energy << std::setprecision(12);
  for (const auto& analysis : signal_analyses) {
    for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
      const auto& fit = analysis.fits[scope];
      energy
          << options.signal_run << ',' << analysis.assembly->key << ','
          << scopes[scope].key << ',' << crystal_list(scopes[scope].crystals)
          << ',' << analysis.assembly->counts.processed << ','
          << analysis.assembly->counts.selected << ','
          << analysis.samples[scope].full.size() << ','
          << fit_performance_label(fit.full) << ',' << fit.full.mean << ','
          << fit.full.sigma << ',' << fit.full_resolution << ','
          << fit.full.chi2_ndf << ',' << analysis.samples[scope].even.size()
          << ',' << fit_performance_label(fit.even) << ',' << fit.even.mean
          << ',' << fit.even.sigma << ',' << fit.even_resolution << ','
          << analysis.samples[scope].odd.size() << ','
          << fit_performance_label(fit.odd) << ',' << fit.odd.mean << ','
          << fit.odd.sigma << ',' << fit.odd_resolution << '\n';
    }
  }
  energy.close();
  if (!energy) {
    throw std::runtime_error("failed to write " + energy_path);
  }

  const std::string pedestal_path =
      join_path({options.output, "pedestal_comparison.csv"});
  std::ofstream pedestal(pedestal_path);
  pedestal << "run,assembly,scope,crystals,processed_events,selected_events,"
              "entries,mean,rms,robust_sigma\n";
  pedestal << std::setprecision(12);
  for (std::size_t assembly = 0; assembly < pedestal_assemblies.size();
       ++assembly) {
    for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
      const auto& result = pedestal_results[assembly][scope];
      pedestal << options.pedestal_run << ','
               << pedestal_assemblies[assembly]->key << ','
               << scopes[scope].key << ','
               << crystal_list(scopes[scope].crystals) << ','
               << pedestal_assemblies[assembly]->counts.processed << ','
               << pedestal_assemblies[assembly]->counts.selected << ','
               << result.entries << ',' << result.mean << ',' << result.rms
               << ',' << result.robust_sigma << '\n';
    }
  }
  pedestal.close();
  if (!pedestal) {
    throw std::runtime_error("failed to write " + pedestal_path);
  }

  const std::string configuration_path =
      join_path({options.output, "crystal_configuration.csv"});
  std::ofstream configuration(configuration_path);
  configuration
      << "crystal,fpga,enabled_channels,usable,missing_channel_correction,"
         "fragile_correction,window_start,window_end,coefficient_source\n";
  configuration << std::setprecision(12);
  for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
    const std::size_t index = static_cast<std::size_t>(crystal);
    const int enabled = calibration.enabled_per_crystal[index];
    const bool short_window = contains_crystal(options.neighbors, crystal);
    const double correction = calibration.correction_per_crystal[index];
    configuration
        << crystal << ',' << crystal_fpga(calibration, crystal) << ','
        << enabled << ',' << static_cast<int>(enabled > 0) << ','
        << correction << ','
        << static_cast<int>(enabled > 0 && correction > 2.0) << ','
        << (short_window ? options.neighbor_window_start
                         : options.central_window_start)
        << ','
        << (short_window ? options.neighbor_window_end
                         : options.central_window_end)
        << ','
        << (short_window ? "matched_neighbor" : "reference_s5_s14") << '\n';
  }
  configuration.close();
  if (!configuration) {
    throw std::runtime_error("failed to write " + configuration_path);
  }

  const std::string correlations_path =
      join_path({options.output, "crystal_correlations.csv"});
  std::ofstream correlations(correlations_path);
  correlations << "run,assembly,correlation_events,crystal,fpga,"
                  "enabled_channels,active,window_start,window_end,"
                  "mean_signal,correlation_with_central,"
                  "central_ring_correlation\n";
  correlations << std::setprecision(12);
  for (const auto& analysis : signal_analyses) {
    for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
      const std::size_t index = static_cast<std::size_t>(crystal);
      const int detector = 16 * crystal;
      const int enabled = calibration.enabled_per_crystal[index];
      const bool short_window = contains_crystal(options.neighbors, crystal);
      correlations << options.signal_run << ',' << analysis.assembly->key
                   << ',' << analysis.correlation_events << ',' << crystal
                   << ','
                   << calibration.channels[static_cast<std::size_t>(detector)]
                          .mapping.fpga
                   << ',' << enabled << ',' << static_cast<int>(enabled > 0)
                   << ','
                   << (short_window ? options.neighbor_window_start
                                    : options.central_window_start)
                   << ','
                   << (short_window ? options.neighbor_window_end
                                    : options.central_window_end)
                   << ',' << analysis.crystal_mean[index] << ','
                   << analysis.central_correlation[index] << ','
                   << analysis.central_ring_correlation << '\n';
    }
  }
  correlations.close();
  if (!correlations) {
    throw std::runtime_error("failed to write " + correlations_path);
  }
}

const PedestalScope& find_pedestal_scope(
    const std::vector<const AssemblyData*>& assemblies,
    const std::vector<std::vector<PedestalScope>>& results,
    const std::string& assembly_key,
    const std::size_t scope) {
  for (std::size_t index = 0; index < assemblies.size(); ++index) {
    if (assemblies[index]->key == assembly_key) {
      return results[index][scope];
    }
  }
  throw std::runtime_error("missing pedestal assembly: " + assembly_key);
}

void write_summary(
    const Options& options,
    const TimestampRun& signal_timestamps,
    const TimestampRun& pedestal_timestamps,
    const BaselineReference& baseline,
    const std::vector<ScopeDefinition>& scopes,
    const std::vector<AssemblyAnalysis>& signal_analyses,
    const std::vector<const AssemblyData*>& pedestal_assemblies,
    const std::vector<std::vector<PedestalScope>>& pedestal_results,
    const double same_fpga_max_difference,
    const std::vector<int>& closure_crystals) {
  const std::string path = join_path({options.output, "summary.txt"});
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << std::setprecision(10)
         << "Cross-FPGA timestamp audit and conservative reassociation\n"
         << "signal/pedestal runs: " << options.signal_run << '/'
         << options.pedestal_run << '\n'
         << "input template: " << options.input_template << '\n'
         << "reference FPGA: " << options.reference_fpga
         << " (central crystal " << options.central_crystal << ")\n"
         << "timestamp cadence: Run " << options.signal_run << " = "
         << signal_timestamps.cadence << ", Run " << options.pedestal_run
         << " = " << pedestal_timestamps.cadence << '\n'
         << "central/outer integration window: ["
         << options.central_window_start
         << ',' << options.central_window_end << "]\n"
         << "neighbor integration window: [" << options.neighbor_window_start
         << ',' << options.neighbor_window_end << "] (matched calibration ID "
         << options.neighbor_window_id << ")\n"
         << "pedestal samples: 0-" << options.pedestal_samples - 1 << "\n\n";

  auto write_timestamp_run = [&](const TimestampRun& run) {
    output << "Run " << run.run << " timestamp structure\n"
           << "  rows: " << run.processed_entries << '/' << run.total_entries
           << '\n'
           << "  event_number equals source row: "
           << (run.event_number_equals_entry ? "yes" : "no") << '\n'
           << "  stream bases: ";
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      if (fpga != 0U) {
        output << ',';
      }
      output << run.base_timestamp[fpga];
    }
    output << '\n'
           << "  alignment anchor: source rows "
           << run.alignment_anchor_start << ".."
           << run.alignment_anchor_start + run.alignment_anchor_entries - 1
           << " (" << run.alignment_anchor_entries
           << " consecutive same-row matches), selected together with the "
              "full-stream ID-set overlap\n"
           << "  first incoherent source row: "
           << run.first_incoherent_entry << '\n'
           << "  same-row coherent: " << run.coherent_entries << '/'
           << run.processed_entries << " ("
           << 100.0 * static_cast<double>(run.coherent_entries) /
                  static_cast<double>(run.processed_entries)
           << "%)\n"
           << "  unambiguous all-FPGA intersection: "
           << run.common_trigger_ids.size() << '/' << run.processed_entries
           << " ("
           << 100.0 * static_cast<double>(run.common_trigger_ids.size()) /
                  static_cast<double>(run.processed_entries)
           << "%)\n";
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      output << "  FPGA " << fpga << ": IDs " << run.minimum_id[fpga]
             << ".." << run.maximum_id[fpga] << ", unique "
             << run.unique_ids[fpga] << ", ambiguous "
             << run.duplicate_ids[fpga] << ", missing inside span "
             << run.missing_inside_span[fpga]
             << ", chosen normalized-ID shift " << run.lattice_shift[fpga]
             << ", source displacement vs FPGA " << options.reference_fpga
             << " [" << run.minimum_source_displacement[fpga] << ','
             << run.maximum_source_displacement[fpga] << "]\n";
    }
    output << '\n';
  };
  write_timestamp_run(signal_timestamps);
  write_timestamp_run(pedestal_timestamps);

  output << "Reassociation safeguards\n"
         << "  normalized trigger IDs are unique per FPGA; ambiguous IDs are "
            "excluded\n"
         << "  only the four-stream trigger-ID intersection is assembled\n"
         << "  missing fragments are dropped, never zero-filled or scaled\n"
         << "  each source fragment is used at most once\n"
         << "  training/validation parity after reassociation uses trigger_id\n"
         << "  global integer trigger phase is selected from a consecutive "
            "same-row coherent block and independently required to have "
            "near-optimal full-stream set overlap\n"
         << "  same-FPGA crystals ["
         << crystal_list(closure_crystals, ',')
         << "] maximum signal difference: "
         << same_fpga_max_difference << " (required exactly zero)\n"
         << "  existing original-entry baseline closure: "
         << (baseline.available && options.max_events < 0 ? "passed" :
                                                         "not required")
         << "\n\n";

  output << "Run " << options.signal_run << " fitted signal comparison\n";
  for (const auto& analysis : signal_analyses) {
    output << '[' << analysis.assembly->key << "] "
           << analysis.assembly->label << '\n'
           << "  selected: " << analysis.assembly->counts.selected << '/'
           << analysis.assembly->counts.processed << '\n';
    for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
      const auto& fit = analysis.fits[scope];
      output << "  " << scopes[scope].key << " ["
             << crystal_list(scopes[scope].crystals, ',') << "]: full "
             << fit_performance_label(fit.full) << " sigma/mean="
             << fit.full_resolution << ", even "
             << fit_performance_label(fit.even) << "="
             << fit.even_resolution << ", odd anchored "
             << fit_performance_label(fit.odd) << "="
             << fit.odd_resolution << '\n';
    }
    output << "  central/ring correlation in candidate peak: "
           << analysis.central_ring_correlation << '\n';
  }

  const auto& paired_original =
      find_analysis(signal_analyses, "paired_original");
  const auto& paired_reassociated =
      find_analysis(signal_analyses, "paired_reassociated");
  output << "\nPaired common-trigger/common-quality resolution changes\n";
  for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
    const double before = paired_original.fits[scope].odd_resolution;
    const double after = paired_reassociated.fits[scope].odd_resolution;
    output << "  " << scopes[scope].key << " odd anchored: " << before
           << " -> " << after << " ("
           << 100.0 * (after / before - 1.0) << "% relative)\n";
  }

  output << "\nRun " << options.pedestal_run
         << " pedestal RMS comparison\n";
  for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
    const auto& before = find_pedestal_scope(
        pedestal_assemblies, pedestal_results, "paired_original", scope);
    const auto& after = find_pedestal_scope(
        pedestal_assemblies, pedestal_results, "paired_reassociated", scope);
    output << "  " << scopes[scope].key << ": " << before.rms << " -> "
           << after.rms << " (" << 100.0 * (after.rms / before.rms - 1.0)
           << "% relative)\n";
  }
  output
      << "\nInterpretation note: this audit rebuilds compact calibrated crystal "
         "fragments for the resolution study. It does not rewrite the raw "
         "ROOT file. The source-entry provenance needed for a future full "
         "raw-tree rewrite is stored in reassociation_map.csv and the ROOT "
         "reassociation tree.\n";
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

void write_root_trees(
    TFile& output,
    const Options& options,
    const std::vector<const TimestampRun*>& timestamp_runs,
    const AssemblyData& signal_original,
    const AssemblyData& signal_reassociated,
    const std::vector<ScopeDefinition>& scopes,
    const std::vector<AssemblyAnalysis>& signal_analyses) {
  output.cd();
  TTree metadata("metadata", "Timestamp audit configuration");
  int signal_run = options.signal_run;
  int pedestal_run = options.pedestal_run;
  int reference_fpga = options.reference_fpga;
  int central_window_start = options.central_window_start;
  int central_window_end = options.central_window_end;
  int neighbor_window_start = options.neighbor_window_start;
  int neighbor_window_end = options.neighbor_window_end;
  int neighbor_window_id = options.neighbor_window_id;
  int pedestal_samples = options.pedestal_samples;
  metadata.Branch("signal_run", &signal_run, "signal_run/I");
  metadata.Branch("pedestal_run", &pedestal_run, "pedestal_run/I");
  metadata.Branch("reference_fpga", &reference_fpga, "reference_fpga/I");
  metadata.Branch("central_window_start", &central_window_start,
                  "central_window_start/I");
  metadata.Branch("central_window_end", &central_window_end,
                  "central_window_end/I");
  metadata.Branch("neighbor_window_start", &neighbor_window_start,
                  "neighbor_window_start/I");
  metadata.Branch("neighbor_window_end", &neighbor_window_end,
                  "neighbor_window_end/I");
  metadata.Branch("neighbor_window_id", &neighbor_window_id,
                  "neighbor_window_id/I");
  metadata.Branch("pedestal_samples", &pedestal_samples,
                  "pedestal_samples/I");
  metadata.Fill();
  metadata.Write();

  TTree timestamp_tree("timestamp_rows", "Raw and normalized timestamp rows");
  int row_run = 0;
  Long64_t row_entry = -1;
  UInt_t row_event_number = 0U;
  UInt_t row_timestamp[kFpgaCount]{};
  Long64_t row_trigger_id[kFpgaCount]{};
  Bool_t row_coherent = false;
  timestamp_tree.Branch("run", &row_run, "run/I");
  timestamp_tree.Branch("entry", &row_entry, "entry/L");
  timestamp_tree.Branch("event_number", &row_event_number,
                        "event_number/i");
  timestamp_tree.Branch("timestamps", row_timestamp, "timestamps[4]/i");
  timestamp_tree.Branch("trigger_id", row_trigger_id, "trigger_id[4]/L");
  timestamp_tree.Branch("coherent", &row_coherent, "coherent/O");
  for (const auto* run : timestamp_runs) {
    row_run = run->run;
    for (const auto& row : run->rows) {
      row_entry = row.entry;
      row_event_number = row.event_number;
      row_coherent = row.coherent;
      for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
        row_timestamp[fpga] = row.raw[fpga];
        row_trigger_id[fpga] = row.trigger_id[fpga];
      }
      timestamp_tree.Fill();
    }
  }
  timestamp_tree.Write();

  TTree map_tree("reassociation", "One-to-one timestamp fragment map");
  int map_run = 0;
  Long64_t map_trigger_id = -1;
  Long64_t map_source_entry[kFpgaCount]{};
  UInt_t map_source_event[kFpgaCount]{};
  UInt_t map_source_timestamp[kFpgaCount]{};
  Long64_t map_source_span = 0;
  Bool_t map_same_entry = false;
  map_tree.Branch("run", &map_run, "run/I");
  map_tree.Branch("trigger_id", &map_trigger_id, "trigger_id/L");
  map_tree.Branch("source_entry", map_source_entry, "source_entry[4]/L");
  map_tree.Branch("source_event_number", map_source_event,
                  "source_event_number[4]/i");
  map_tree.Branch("source_timestamp", map_source_timestamp,
                  "source_timestamp[4]/i");
  map_tree.Branch("source_entry_span", &map_source_span,
                  "source_entry_span/L");
  map_tree.Branch("originally_same_entry", &map_same_entry,
                  "originally_same_entry/O");
  for (const auto* run : timestamp_runs) {
    map_run = run->run;
    for (const std::int64_t trigger : run->common_trigger_ids) {
      map_trigger_id = trigger;
      Long64_t minimum = std::numeric_limits<Long64_t>::max();
      Long64_t maximum = std::numeric_limits<Long64_t>::min();
      for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
        const long long source = run->source_entry[fpga].at(trigger);
        map_source_entry[fpga] = source;
        map_source_event[fpga] =
            run->rows[static_cast<std::size_t>(source)].event_number;
        map_source_timestamp[fpga] =
            run->rows[static_cast<std::size_t>(source)].raw[fpga];
        minimum = std::min(minimum, map_source_entry[fpga]);
        maximum = std::max(maximum, map_source_entry[fpga]);
      }
      map_source_span = maximum - minimum;
      map_same_entry = map_source_span == 0;
      map_tree.Fill();
    }
  }
  map_tree.Write();

  TTree comparison("signal_event_comparison",
                   "Original and reassociated calibrated scope signals");
  Long64_t comparison_trigger = -1;
  Long64_t comparison_source_entry[kFpgaCount]{};
  Bool_t comparison_original_selected = false;
  Bool_t comparison_reassociated_selected = false;
  Double_t comparison_original_signal[kScopeCount]{};
  Double_t comparison_reassociated_signal[kScopeCount]{};
  comparison.Branch("trigger_id", &comparison_trigger, "trigger_id/L");
  comparison.Branch("source_entry", comparison_source_entry,
                    "source_entry[4]/L");
  comparison.Branch("original_selected", &comparison_original_selected,
                    "original_selected/O");
  comparison.Branch("reassociated_selected", &comparison_reassociated_selected,
                    "reassociated_selected/O");
  comparison.Branch("original_signal", comparison_original_signal,
                    "original_signal[5]/D");
  comparison.Branch("reassociated_signal", comparison_reassociated_signal,
                    "reassociated_signal[5]/D");
  for (const auto& corrected : signal_reassociated.events) {
    const AssembledEvent& original = original_reference_anchor(
        signal_original, corrected, options.reference_fpga);
    comparison_trigger = corrected.trigger_id;
    comparison_original_selected = original.selected;
    comparison_reassociated_selected = corrected.selected;
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      comparison_source_entry[fpga] = corrected.source_entry[fpga];
    }
    for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
      comparison_original_signal[scope] =
          sum_scope(original, scopes[scope]);
      comparison_reassociated_signal[scope] =
          sum_scope(corrected, scopes[scope]);
    }
    comparison.Fill();
  }
  comparison.Write();

  TTree fit_tree("energy_fits", "Timestamp assembly Gaussian fits");
  std::string fit_assembly;
  std::string fit_scope;
  std::string fit_split;
  Long64_t fit_entries = 0;
  Bool_t fit_valid = false;
  Bool_t fit_warning = false;
  Double_t fit_mean = std::numeric_limits<double>::quiet_NaN();
  Double_t fit_sigma = std::numeric_limits<double>::quiet_NaN();
  Double_t fit_resolution = std::numeric_limits<double>::quiet_NaN();
  Double_t fit_chi2_ndf = std::numeric_limits<double>::quiet_NaN();
  fit_tree.Branch("assembly", &fit_assembly);
  fit_tree.Branch("scope", &fit_scope);
  fit_tree.Branch("split", &fit_split);
  fit_tree.Branch("entries", &fit_entries, "entries/L");
  fit_tree.Branch("valid", &fit_valid, "valid/O");
  fit_tree.Branch("warning", &fit_warning, "warning/O");
  fit_tree.Branch("mean", &fit_mean, "mean/D");
  fit_tree.Branch("sigma", &fit_sigma, "sigma/D");
  fit_tree.Branch("sigma_over_mean", &fit_resolution,
                  "sigma_over_mean/D");
  fit_tree.Branch("chi2_ndf", &fit_chi2_ndf, "chi2_ndf/D");
  for (const auto& analysis : signal_analyses) {
    fit_assembly = analysis.assembly->key;
    for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
      fit_scope = scopes[scope].key;
      const std::array<std::pair<const char*, const GaussianFitResult*>, 3>
          fits = {{{"full", &analysis.fits[scope].full},
                   {"even", &analysis.fits[scope].even},
                   {"odd_anchored", &analysis.fits[scope].odd}}};
      for (const auto& split : fits) {
        fit_split = split.first;
        const auto& fit = *split.second;
        fit_entries = static_cast<Long64_t>(fit.entries);
        fit_valid = fit.valid;
        fit_warning = fit_quality_warning(fit);
        fit_mean = fit.mean;
        fit_sigma = fit.sigma;
        fit_resolution = cluster_diagnostics_app::gaussian_resolution(fit);
        fit_chi2_ndf = fit.chi2_ndf;
        fit_tree.Fill();
      }
    }
  }
  fit_tree.Write();
}

void draw_summary_page(
    TFile& output,
    const Options& options,
    const TimestampRun& signal_timestamps,
    const TimestampRun& pedestal_timestamps,
    const std::vector<ScopeDefinition>& scopes,
    const std::vector<AssemblyAnalysis>& analyses,
    const double same_fpga_max_difference,
    const std::vector<int>& closure_crystals,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("timestamp_audit_overview", "Timestamp audit overview",
                 1500, 1000);
  canvas.cd();
  TLatex text;
  text.SetNDC();
  text.SetTextSize(0.035);
  text.SetTextFont(42);
  double y = 0.94;
  text.SetTextSize(0.047);
  text.DrawLatex(0.06, y,
                 ("Run " + std::to_string(options.signal_run) +
                  " cross-FPGA timestamp audit and reassociation")
                     .c_str());
  y -= 0.075;
  text.SetTextSize(0.034);
  auto line = [&](const std::string& value) {
    text.DrawLatex(0.07, y, value.c_str());
    y -= 0.046;
  };
  line("Finding: source row/event_number is not a physical all-FPGA event "
       "after the first timestamp mismatch.");
  line("Run " + std::to_string(options.signal_run) + ": coherent rows " +
       std::to_string(signal_timestamps.coherent_entries) + "/" +
       std::to_string(signal_timestamps.processed_entries) +
       ", unambiguous four-FPGA matches " +
       std::to_string(signal_timestamps.common_trigger_ids.size()) + "/" +
       std::to_string(signal_timestamps.processed_entries) + ".");
  line("Run " + std::to_string(options.pedestal_run) + ": coherent rows " +
       std::to_string(pedestal_timestamps.coherent_entries) + "/" +
       std::to_string(pedestal_timestamps.processed_entries) +
       ", unambiguous four-FPGA matches " +
       std::to_string(pedestal_timestamps.common_trigger_ids.size()) + "/" +
       std::to_string(pedestal_timestamps.processed_entries) + ".");
  line("Missing trigger fragments are dropped; no source fragment is reused "
       "or synthesized.");
  line("Phase anchor: initial coherent rows; blind ID-set overlap may have a "
       "one-trigger alias.");
  line("Same-FPGA crystals " +
       crystal_list(closure_crystals, '/') +
       " signal closure: max |difference| = " +
       std::to_string(same_fpga_max_difference) + ".");
  y -= 0.02;
  text.SetTextSize(0.039);
  text.DrawLatex(0.07, y, "Paired common-trigger/common-quality results");
  y -= 0.055;
  text.SetTextSize(0.034);
  const auto& before = find_analysis(analyses, "paired_original");
  const auto& after = find_analysis(analyses, "paired_reassociated");
  for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
    std::ostringstream value;
    value << scopes[scope].label << ": odd anchored #sigma/#mu "
          << std::fixed << std::setprecision(2)
          << 100.0 * before.fits[scope].odd_resolution << "% #rightarrow "
          << 100.0 * after.fits[scope].odd_resolution << "%";
    line(value.str());
  }
  y -= 0.02;
  text.SetTextSize(0.031);
  line("All detailed rows, fragment provenance, fit status, and correlations "
       "are retained in the CSV and ROOT outputs.");
  report.save(canvas,
              join_path({options.output, "plots", "audit_overview.png"}));
}

void draw_timestamp_ordering(TFile& output,
                             const Options& options,
                             const std::vector<const TimestampRun*>& runs,
                             ReportWriter& report) {
  output.cd();
  TCanvas canvas("timestamp_ordering", "Timestamp ordering", 1900, 1200);
  canvas.Divide(2, 2, 0.005, 0.005);
  const std::array<int, kFpgaCount> colors =
      {{kBlue + 1, kGreen + 2, kRed + 1, kMagenta + 2}};
  std::vector<std::unique_ptr<TGraph>> retained_graphs;
  std::vector<std::unique_ptr<TLegend>> retained_legends;
  for (std::size_t run_index = 0; run_index < runs.size(); ++run_index) {
    const auto& run = *runs[run_index];
    const std::size_t reference =
        static_cast<std::size_t>(options.reference_fpga);
    canvas.cd(static_cast<int>(run_index + 1U));
    gPad->SetGridx();
    gPad->SetGridy();
    std::unique_ptr<TLegend> residual_legend(
        new TLegend(0.70, 0.68, 0.94, 0.90));
    residual_legend->SetBorderSize(0);
    residual_legend->SetFillStyle(0);
    TGraph* first_residual = nullptr;
    double residual_minimum = 0.0;
    double residual_maximum = 0.0;
    for (const auto& row : run.rows) {
      for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
        if (fpga == reference) {
          continue;
        }
        const double value = static_cast<double>(
            row.trigger_id[fpga] - row.trigger_id[reference]);
        residual_minimum = std::min(residual_minimum, value);
        residual_maximum = std::max(residual_maximum, value);
      }
    }
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      if (fpga == reference) {
        continue;
      }
      std::unique_ptr<TGraph> graph(new TGraph(
          static_cast<int>(run.rows.size())));
      graph->SetName(("run" + std::to_string(run.run) + "_residual_f" +
                      std::to_string(fpga))
                         .c_str());
      graph->SetMarkerStyle(7);
      graph->SetMarkerColor(colors[fpga]);
      graph->SetLineColor(colors[fpga]);
      for (std::size_t index = 0; index < run.rows.size(); ++index) {
        const auto& row = run.rows[index];
        graph->SetPoint(
            static_cast<int>(index), static_cast<double>(row.entry),
            static_cast<double>(row.trigger_id[fpga] -
                                row.trigger_id[reference]));
      }
      residual_legend->AddEntry(
          graph.get(), ("FPGA " + std::to_string(fpga)).c_str(), "p");
      if (first_residual == nullptr) {
        first_residual = graph.get();
        graph->SetTitle(
            ("Run " + std::to_string(run.run) +
             " same-row trigger mismatch;source TTree entry;"
             "trigger ID - FPGA " + std::to_string(options.reference_fpga))
                .c_str());
        const double padding =
            std::max(1.0, 0.05 * (residual_maximum - residual_minimum));
        graph->SetMinimum(residual_minimum - padding);
        graph->SetMaximum(residual_maximum + padding);
        graph->Draw("AP");
      } else {
        graph->Draw("P same");
      }
      retained_graphs.push_back(std::move(graph));
    }
    residual_legend->Draw();
    retained_legends.push_back(std::move(residual_legend));
    TLine zero(0.0, 0.0, static_cast<double>(run.processed_entries), 0.0);
    zero.SetLineStyle(2);
    zero.SetLineWidth(2);
    zero.DrawClone();

    canvas.cd(static_cast<int>(run_index + 3U));
    gPad->SetGridx();
    gPad->SetGridy();
    std::unique_ptr<TLegend> displacement_legend(
        new TLegend(0.70, 0.68, 0.94, 0.90));
    displacement_legend->SetBorderSize(0);
    displacement_legend->SetFillStyle(0);
    TGraph* first_displacement = nullptr;
    double displacement_minimum = 0.0;
    double displacement_maximum = 0.0;
    for (const std::int64_t trigger : run.common_trigger_ids) {
      const long long reference_entry =
          run.source_entry[reference].at(trigger);
      for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
        if (fpga == reference) {
          continue;
        }
        const double value = static_cast<double>(
            run.source_entry[fpga].at(trigger) - reference_entry);
        displacement_minimum = std::min(displacement_minimum, value);
        displacement_maximum = std::max(displacement_maximum, value);
      }
    }
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      if (fpga == reference) {
        continue;
      }
      std::unique_ptr<TGraph> graph(new TGraph(
          static_cast<int>(run.common_trigger_ids.size())));
      graph->SetName(("run" + std::to_string(run.run) + "_source_f" +
                      std::to_string(fpga))
                         .c_str());
      graph->SetMarkerStyle(7);
      graph->SetMarkerColor(colors[fpga]);
      graph->SetLineColor(colors[fpga]);
      for (std::size_t index = 0; index < run.common_trigger_ids.size();
           ++index) {
        const std::int64_t trigger = run.common_trigger_ids[index];
        const long long reference_entry =
            run.source_entry[reference].at(trigger);
        const long long source = run.source_entry[fpga].at(trigger);
        graph->SetPoint(static_cast<int>(index),
                        static_cast<double>(trigger),
                        static_cast<double>(source - reference_entry));
      }
      displacement_legend->AddEntry(
          graph.get(), ("FPGA " + std::to_string(fpga)).c_str(), "p");
      if (first_displacement == nullptr) {
        first_displacement = graph.get();
        graph->SetTitle(
            ("Run " + std::to_string(run.run) +
             " reassociation provenance;normalized trigger ID;source entry - "
             "FPGA " + std::to_string(options.reference_fpga) +
             " source entry")
                .c_str());
        const double padding = std::max(
            1.0, 0.05 * (displacement_maximum - displacement_minimum));
        graph->SetMinimum(displacement_minimum - padding);
        graph->SetMaximum(displacement_maximum + padding);
        graph->Draw("AP");
      } else {
        graph->Draw("P same");
      }
      retained_graphs.push_back(std::move(graph));
    }
    displacement_legend->Draw();
    retained_legends.push_back(std::move(displacement_legend));
    TLine displacement_zero(
        static_cast<double>(run.common_trigger_ids.front()), 0.0,
        static_cast<double>(run.common_trigger_ids.back()), 0.0);
    displacement_zero.SetLineStyle(2);
    displacement_zero.SetLineWidth(2);
    displacement_zero.DrawClone();
  }
  report.save(
      canvas,
      join_path({options.output, "plots", "timestamp_ordering.png"}));
}

void draw_timestamp_completeness(
    TFile& output,
    const Options& options,
    const std::vector<const TimestampRun*>& runs,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("timestamp_completeness", "Timestamp completeness", 1700,
                 850);
  canvas.Divide(2, 1, 0.01, 0.01);
  for (std::size_t run_index = 0; run_index < runs.size(); ++run_index) {
    const auto& run = *runs[run_index];
    canvas.cd(static_cast<int>(run_index + 1U));
    gPad->SetGridy();
    TH1D histogram(
        ("run" + std::to_string(run.run) + "_stream_completeness").c_str(),
        ("Run " + std::to_string(run.run) +
         " timestamp-stream audit;stream;fraction of source rows (%)")
            .c_str(),
        6, -0.5, 5.5);
    histogram.SetStats(false);
    histogram.SetFillColor(kAzure - 4);
    histogram.SetLineColor(kBlue + 2);
    histogram.SetLineWidth(2);
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      histogram.GetXaxis()->SetBinLabel(
          static_cast<int>(fpga + 1U),
          ("FPGA " + std::to_string(fpga)).c_str());
      histogram.SetBinContent(
          static_cast<int>(fpga + 1U),
          100.0 * static_cast<double>(run.unique_ids[fpga]) /
              static_cast<double>(run.processed_entries));
    }
    histogram.GetXaxis()->SetBinLabel(5, "same row");
    histogram.SetBinContent(
        5, 100.0 * static_cast<double>(run.coherent_entries) /
               static_cast<double>(run.processed_entries));
    histogram.GetXaxis()->SetBinLabel(6, "matched");
    histogram.SetBinContent(
        6, 100.0 * static_cast<double>(run.common_trigger_ids.size()) /
               static_cast<double>(run.processed_entries));
    histogram.SetMinimum(0.0);
    histogram.SetMaximum(108.0);
    histogram.DrawCopy("hist text0");
    TLatex note;
    note.SetNDC();
    note.SetTextSize(0.035);
    std::ostringstream text;
    text << "first mismatch row " << run.first_incoherent_entry
         << ", cadence " << run.cadence;
    note.DrawLatex(0.14, 0.86, text.str().c_str());
  }
  report.save(
      canvas,
      join_path({options.output, "plots", "timestamp_completeness.png"}));
}

void draw_signal_fit_comparison(
    TFile& output,
    const Options& options,
    const std::vector<ScopeDefinition>& scopes,
    const std::vector<AssemblyAnalysis>& analyses,
    ReportWriter& report) {
  output.cd();
  const auto& before = find_analysis(analyses, "paired_original");
  const auto& after = find_analysis(analyses, "paired_reassociated");
  TCanvas canvas("paired_signal_fits", "Paired signal fits", 2500, 1050);
  canvas.Divide(static_cast<int>(scopes.size()), 2, 0.002, 0.002);
  for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
    cluster_diagnostics_app::draw_fit_panel(
        static_cast<int>(scope + 1U),
        "paired_original_" + scopes[scope].key,
        "Original assembly: " + scopes[scope].label + ";signal;events",
        before.samples[scope].full, before.fits[scope].full);
    cluster_diagnostics_app::draw_fit_panel(
        static_cast<int>(scope + 1U + scopes.size()),
        "paired_reassociated_" + scopes[scope].key,
        "Reassociated: " + scopes[scope].label + ";signal;events",
        after.samples[scope].full, after.fits[scope].full);
  }
  report.save(
      canvas,
      join_path({options.output, "plots", "paired_signal_fits.png"}));

  TCanvas odd_canvas("paired_odd_signal_fits", "Paired held-out odd fits",
                     2500, 1050);
  odd_canvas.Divide(static_cast<int>(scopes.size()), 2, 0.002, 0.002);
  for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
    cluster_diagnostics_app::draw_fit_panel(
        static_cast<int>(scope + 1U),
        "paired_odd_original_" + scopes[scope].key,
        "Original held-out odd: " + scopes[scope].label + ";signal;events",
        before.samples[scope].odd, before.fits[scope].odd);
    cluster_diagnostics_app::draw_fit_panel(
        static_cast<int>(scope + 1U + scopes.size()),
        "paired_odd_reassociated_" + scopes[scope].key,
        "Reassociated held-out odd: " + scopes[scope].label +
            ";signal;events",
        after.samples[scope].odd, after.fits[scope].odd);
  }
  report.save(
      odd_canvas,
      join_path({options.output, "plots", "paired_odd_signal_fits.png"}));
}

void draw_resolution_comparison(
    TFile& output,
    const Options& options,
    const std::vector<ScopeDefinition>& scopes,
    const std::vector<AssemblyAnalysis>& analyses,
    ReportWriter& report) {
  output.cd();
  const auto& raw_all = find_analysis(analyses, "entry_original");
  const auto& corrected_all =
      find_analysis(analyses, "timestamp_reassociated");
  const auto& raw_paired = find_analysis(analyses, "paired_original");
  const auto& corrected_paired =
      find_analysis(analyses, "paired_reassociated");
  TCanvas canvas("resolution_comparison", "Resolution comparison", 1750,
                 850);
  canvas.Divide(2, 1, 0.01, 0.01);
  auto draw_panel = [&](const int pad, const std::string& name,
                        const std::string& title,
                        const AssemblyAnalysis& before,
                        const AssemblyAnalysis& after,
                        const bool odd) {
    canvas.cd(pad);
    gPad->SetGridy();
    TH1D before_hist((name + "_before").c_str(), title.c_str(),
                     static_cast<int>(scopes.size()), -0.5,
                     static_cast<double>(scopes.size()) - 0.5);
    TH1D after_hist((name + "_after").c_str(), title.c_str(),
                    static_cast<int>(scopes.size()), -0.5,
                    static_cast<double>(scopes.size()) - 0.5);
    before_hist.SetStats(false);
    after_hist.SetStats(false);
    before_hist.SetLineColor(kRed + 1);
    before_hist.SetMarkerColor(kRed + 1);
    before_hist.SetMarkerStyle(20);
    before_hist.SetLineWidth(3);
    after_hist.SetLineColor(kBlue + 1);
    after_hist.SetMarkerColor(kBlue + 1);
    after_hist.SetMarkerStyle(21);
    after_hist.SetLineWidth(3);
    double maximum = 0.0;
    for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
      before_hist.GetXaxis()->SetBinLabel(
          static_cast<int>(scope + 1U), scopes[scope].key.c_str());
      after_hist.GetXaxis()->SetBinLabel(
          static_cast<int>(scope + 1U), scopes[scope].key.c_str());
      const double before_value =
          100.0 * (odd ? before.fits[scope].odd_resolution
                       : before.fits[scope].full_resolution);
      const double after_value =
          100.0 * (odd ? after.fits[scope].odd_resolution
                       : after.fits[scope].full_resolution);
      before_hist.SetBinContent(static_cast<int>(scope + 1U), before_value);
      after_hist.SetBinContent(static_cast<int>(scope + 1U), after_value);
      maximum = std::max(maximum, std::max(before_value, after_value));
    }
    before_hist.SetMinimum(0.0);
    before_hist.SetMaximum(1.25 * maximum);
    before_hist.GetYaxis()->SetTitle("Gaussian #sigma/#mu (%)");
    before_hist.DrawCopy("hist p");
    after_hist.DrawCopy("hist p same");
    TLegend legend(0.14, 0.76, 0.52, 0.90);
    legend.SetBorderSize(0);
    legend.SetFillStyle(0);
    legend.AddEntry(&before_hist, "Original same-entry", "lp");
    legend.AddEntry(&after_hist, "Timestamp reassociated", "lp");
    legend.DrawClone();
  };
  draw_panel(1, "all_event_resolution",
             "All selected events;cluster;Gaussian #sigma/#mu (%)", raw_all,
             corrected_all, false);
  draw_panel(2, "paired_odd_resolution",
             "Paired events, held-out odd triggers;cluster;Gaussian "
             "#sigma/#mu (%)",
             raw_paired, corrected_paired, true);
  report.save(
      canvas,
      join_path({options.output, "plots", "resolution_comparison.png"}));
}

void draw_crystal_correlations(
    TFile& output,
    const Options& options,
    const CalibrationModel& calibration,
    const std::vector<AssemblyAnalysis>& analyses,
    ReportWriter& report) {
  output.cd();
  const auto& before = find_analysis(analyses, "paired_original");
  const auto& after = find_analysis(analyses, "paired_reassociated");
  std::vector<int> active_crystals;
  for (int crystal = 0; crystal < kCrystalCount; ++crystal) {
    if (calibration.enabled_per_crystal[static_cast<std::size_t>(crystal)] > 0) {
      active_crystals.push_back(crystal);
    }
  }
  TCanvas canvas("crystal_correlations", "Crystal correlations", 2000, 900);
  canvas.Divide(2, 1, 0.01, 0.01);
  canvas.cd(1);
  gPad->SetGridy();
  gPad->SetBottomMargin(0.25);
  TH1D before_corr("central_neighbor_corr_before",
                   "Candidate-peak energy sharing;active crystal;"
                   "correlation with crystal 12",
                   static_cast<int>(active_crystals.size()), -0.5,
                   static_cast<double>(active_crystals.size()) - 0.5);
  TH1D after_corr("central_neighbor_corr_after",
                  "Candidate-peak energy sharing;active crystal;"
                  "correlation with crystal 12",
                  static_cast<int>(active_crystals.size()), -0.5,
                  static_cast<double>(active_crystals.size()) - 0.5);
  before_corr.SetStats(false);
  after_corr.SetStats(false);
  before_corr.SetLineColor(kRed + 1);
  before_corr.SetMarkerColor(kRed + 1);
  before_corr.SetMarkerStyle(20);
  before_corr.SetLineWidth(3);
  after_corr.SetLineColor(kBlue + 1);
  after_corr.SetMarkerColor(kBlue + 1);
  after_corr.SetMarkerStyle(21);
  after_corr.SetLineWidth(3);
  for (std::size_t index = 0; index < active_crystals.size(); ++index) {
    const int crystal = active_crystals[index];
    const int fpga = calibration
                         .channels[static_cast<std::size_t>(16 * crystal)]
                         .mapping.fpga;
    const std::string label =
        "c" + std::to_string(crystal) + " (F" + std::to_string(fpga) + ")";
    before_corr.GetXaxis()->SetBinLabel(static_cast<int>(index + 1U),
                                        label.c_str());
    after_corr.GetXaxis()->SetBinLabel(static_cast<int>(index + 1U),
                                       label.c_str());
    before_corr.SetBinContent(
        static_cast<int>(index + 1U),
        before.central_correlation[static_cast<std::size_t>(crystal)]);
    after_corr.SetBinContent(
        static_cast<int>(index + 1U),
        after.central_correlation[static_cast<std::size_t>(crystal)]);
  }
  before_corr.GetXaxis()->LabelsOption("v");
  after_corr.GetXaxis()->LabelsOption("v");
  before_corr.GetXaxis()->SetTitleOffset(2.6);
  after_corr.GetXaxis()->SetTitleOffset(2.6);
  before_corr.SetMinimum(-1.05);
  before_corr.SetMaximum(1.05);
  before_corr.DrawCopy("hist p");
  after_corr.DrawCopy("hist p same");
  TLegend correlation_legend(0.14, 0.76, 0.51, 0.90);
  correlation_legend.SetBorderSize(0);
  correlation_legend.SetFillStyle(0);
  correlation_legend.AddEntry(&before_corr, "Original same-entry", "lp");
  correlation_legend.AddEntry(&after_corr, "Timestamp reassociated", "lp");
  correlation_legend.Draw();

  canvas.cd(2);
  gPad->SetGridy();
  gPad->SetBottomMargin(0.25);
  TH1D before_mean("neighbor_mean_before",
                   "Mean calibrated signal in candidate peak;"
                   "active crystal;mean signal",
                   static_cast<int>(active_crystals.size()), -0.5,
                   static_cast<double>(active_crystals.size()) - 0.5);
  TH1D after_mean("neighbor_mean_after",
                  "Mean calibrated signal in candidate peak;"
                  "active crystal;mean signal",
                  static_cast<int>(active_crystals.size()), -0.5,
                  static_cast<double>(active_crystals.size()) - 0.5);
  before_mean.SetStats(false);
  after_mean.SetStats(false);
  before_mean.SetLineColor(kRed + 1);
  before_mean.SetMarkerColor(kRed + 1);
  before_mean.SetMarkerStyle(20);
  before_mean.SetLineWidth(3);
  after_mean.SetLineColor(kBlue + 1);
  after_mean.SetMarkerColor(kBlue + 1);
  after_mean.SetMarkerStyle(21);
  after_mean.SetLineWidth(3);
  double minimum_mean = 0.0;
  double maximum_mean = 0.0;
  for (std::size_t index = 0; index < active_crystals.size(); ++index) {
    const int crystal = active_crystals[index];
    const int fpga = calibration
                         .channels[static_cast<std::size_t>(16 * crystal)]
                         .mapping.fpga;
    const std::string label =
        "c" + std::to_string(crystal) + " (F" + std::to_string(fpga) + ")";
    before_mean.GetXaxis()->SetBinLabel(static_cast<int>(index + 1U),
                                        label.c_str());
    after_mean.GetXaxis()->SetBinLabel(static_cast<int>(index + 1U),
                                       label.c_str());
    const double before_value =
        before.crystal_mean[static_cast<std::size_t>(crystal)];
    const double after_value =
        after.crystal_mean[static_cast<std::size_t>(crystal)];
    before_mean.SetBinContent(static_cast<int>(index + 1U), before_value);
    after_mean.SetBinContent(static_cast<int>(index + 1U), after_value);
    maximum_mean =
        std::max(maximum_mean, std::max(before_value, after_value));
    minimum_mean =
        std::min(minimum_mean, std::min(before_value, after_value));
  }
  before_mean.GetXaxis()->LabelsOption("v");
  after_mean.GetXaxis()->LabelsOption("v");
  before_mean.GetXaxis()->SetTitleOffset(2.6);
  after_mean.GetXaxis()->SetTitleOffset(2.6);
  const double mean_span = std::max(1.0, maximum_mean - minimum_mean);
  before_mean.SetMinimum(minimum_mean - 0.12 * mean_span);
  before_mean.SetMaximum(maximum_mean + 0.25 * mean_span);
  before_mean.DrawCopy("hist p");
  after_mean.DrawCopy("hist p same");
  TLegend mean_legend(0.14, 0.76, 0.51, 0.90);
  mean_legend.SetBorderSize(0);
  mean_legend.SetFillStyle(0);
  mean_legend.AddEntry(&before_mean, "Original same-entry", "lp");
  mean_legend.AddEntry(&after_mean, "Timestamp reassociated", "lp");
  mean_legend.Draw();
  report.save(
      canvas,
      join_path({options.output, "plots", "crystal_correlations.png"}));
}

void draw_central_ring_scatter(
    TFile& output,
    const Options& options,
    const std::vector<ScopeDefinition>& scopes,
    const std::vector<AssemblyAnalysis>& analyses,
    ReportWriter& report) {
  output.cd();
  const std::array<const AssemblyAnalysis*, 2> selected =
      {{&find_analysis(analyses, "paired_original"),
        &find_analysis(analyses, "paired_reassociated")}};
  const std::size_t candidate = scope_index(scopes, "candidate6");
  TCanvas canvas("central_ring_scatter", "Central/ring scatter", 1750, 850);
  canvas.Divide(2, 1, 0.01, 0.01);
  for (std::size_t panel = 0; panel < selected.size(); ++panel) {
    const auto& analysis = *selected[panel];
    std::vector<double> central_values;
    std::vector<double> ring_values;
    const auto& fit = analysis.fits[candidate].full;
    for (const auto& event : analysis.assembly->events) {
      if (!event.selected) {
        continue;
      }
      const double candidate_signal = sum_scope(event, scopes[candidate]);
      if (!fit.valid || candidate_signal < fit.range_low ||
          candidate_signal > fit.range_high) {
        continue;
      }
      central_values.push_back(
          event.crystal_signal[static_cast<std::size_t>(
              options.central_crystal)]);
      double ring = 0.0;
      for (const int crystal : options.neighbors) {
        ring += event.crystal_signal[static_cast<std::size_t>(crystal)];
      }
      ring_values.push_back(ring);
    }
    const auto x_range = cluster_diagnostics_app::plot_range(central_values,
                                                              0.01, 0.99);
    const auto y_range =
        cluster_diagnostics_app::plot_range(ring_values, 0.01, 0.99);
    TH2D histogram(
        ("central_ring_" + analysis.assembly->key).c_str(),
        ((panel == 0U ? "Original same-entry" : "Timestamp reassociated") +
         std::string(";crystal 12 signal;sum of eight neighbor signals"))
            .c_str(),
        110, x_range.first, x_range.second, 110, y_range.first,
        y_range.second);
    histogram.SetStats(false);
    for (std::size_t index = 0; index < central_values.size(); ++index) {
      histogram.Fill(central_values[index], ring_values[index]);
    }
    canvas.cd(static_cast<int>(panel + 1U));
    gPad->SetRightMargin(0.14);
    histogram.DrawCopy("colz");
    TLatex text;
    text.SetNDC();
    text.SetTextSize(0.038);
    std::ostringstream label;
    label << "N = " << central_values.size() << ", #rho = " << std::fixed
          << std::setprecision(3) << analysis.central_ring_correlation;
    text.DrawLatex(0.14, 0.86, label.str().c_str());
  }
  report.save(
      canvas,
      join_path({options.output, "plots", "central_ring_scatter.png"}));
}

void draw_pedestal_comparison(
    TFile& output,
    const Options& options,
    const std::vector<ScopeDefinition>& scopes,
    const std::vector<const AssemblyData*>& assemblies,
    const std::vector<std::vector<PedestalScope>>& results,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("pedestal_comparison", "Pedestal comparison", 1550, 850);
  canvas.cd();
  gPad->SetGridy();
  TH1D before("pedestal_rms_before",
              ("Run " + std::to_string(options.pedestal_run) +
               " paired pedestal noise;cluster;pedestal RMS")
                  .c_str(),
              static_cast<int>(scopes.size()), -0.5,
              static_cast<double>(scopes.size()) - 0.5);
  TH1D after("pedestal_rms_after", "", static_cast<int>(scopes.size()),
             -0.5, static_cast<double>(scopes.size()) - 0.5);
  before.SetStats(false);
  after.SetStats(false);
  before.SetLineColor(kRed + 1);
  before.SetMarkerColor(kRed + 1);
  before.SetMarkerStyle(20);
  before.SetLineWidth(3);
  after.SetLineColor(kBlue + 1);
  after.SetMarkerColor(kBlue + 1);
  after.SetMarkerStyle(21);
  after.SetLineWidth(3);
  double maximum = 0.0;
  for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
    before.GetXaxis()->SetBinLabel(static_cast<int>(scope + 1U),
                                   scopes[scope].key.c_str());
    after.GetXaxis()->SetBinLabel(static_cast<int>(scope + 1U),
                                  scopes[scope].key.c_str());
    const double before_value = find_pedestal_scope(
                                    assemblies, results, "paired_original",
                                    scope)
                                    .rms;
    const double after_value = find_pedestal_scope(
                                   assemblies, results,
                                   "paired_reassociated", scope)
                                   .rms;
    before.SetBinContent(static_cast<int>(scope + 1U), before_value);
    after.SetBinContent(static_cast<int>(scope + 1U), after_value);
    maximum = std::max(maximum, std::max(before_value, after_value));
  }
  before.SetMinimum(0.0);
  before.SetMaximum(1.25 * maximum);
  before.DrawCopy("hist p");
  after.DrawCopy("hist p same");
  TLegend legend(0.14, 0.76, 0.51, 0.90);
  legend.SetBorderSize(0);
  legend.SetFillStyle(0);
  legend.AddEntry(&before, "Original same-entry", "lp");
  legend.AddEntry(&after, "Timestamp reassociated", "lp");
  legend.Draw();
  report.save(
      canvas,
      join_path({options.output, "plots", "pedestal_comparison.png"}), true);
}

int run_audit(const Options& options) {
  create_directories(options.output);
  create_directories(join_path({options.output, "plots"}));
  gStyle->SetOptStat(0);
  gStyle->SetPalette(kViridis);

  std::cout << "Reading frozen dual-window calibration...\n";
  const CalibrationModel calibration = read_calibration_model(options);
  const BaselineReference baseline = read_baseline_reference(options);
  const auto scopes = make_scopes(options, calibration);
  if (scopes.size() != kScopeCount) {
    throw std::runtime_error("ROOT output schema requires exactly five scopes");
  }

  std::cout << "Auditing Run " << options.signal_run
            << " timestamp streams...\n";
  const TimestampRun signal_timestamps =
      read_timestamp_run(options, options.signal_run);
  std::cout << "Auditing Run " << options.pedestal_run
            << " timestamp streams...\n";
  const TimestampRun pedestal_timestamps =
      read_timestamp_run(options, options.pedestal_run);
  std::cout << "Run " << options.signal_run << ": matched "
            << signal_timestamps.common_trigger_ids.size() << '/'
            << signal_timestamps.processed_entries << " trigger IDs; Run "
            << options.pedestal_run << ": matched "
            << pedestal_timestamps.common_trigger_ids.size() << '/'
            << pedestal_timestamps.processed_entries << "\n";

  std::cout << "Reconstructing calibrated per-FPGA fragments for Run "
            << options.signal_run << "...\n";
  std::pair<AssemblyData, AssemblyData> signal_pair;
  {
    const FragmentRun fragments =
        scan_fragments(options, signal_timestamps, calibration);
    signal_pair =
        assemble_run(options, signal_timestamps, fragments);
  }
  AssemblyData signal_original = std::move(signal_pair.first);
  AssemblyData signal_reassociated = std::move(signal_pair.second);
  AssemblyData signal_coherent = coherent_subset(signal_original);
  auto signal_paired_pair =
      paired_quality_samples(signal_original, signal_reassociated,
                             options.reference_fpga);
  AssemblyData signal_paired_original = std::move(signal_paired_pair.first);
  AssemblyData signal_paired_reassociated =
      std::move(signal_paired_pair.second);

  std::cout << "Reconstructing calibrated per-FPGA fragments for Run "
            << options.pedestal_run << "...\n";
  std::pair<AssemblyData, AssemblyData> pedestal_pair;
  {
    const FragmentRun fragments =
        scan_fragments(options, pedestal_timestamps, calibration);
    pedestal_pair =
        assemble_run(options, pedestal_timestamps, fragments);
  }
  AssemblyData pedestal_original = std::move(pedestal_pair.first);
  AssemblyData pedestal_reassociated = std::move(pedestal_pair.second);
  AssemblyData pedestal_coherent = coherent_subset(pedestal_original);
  auto pedestal_paired_pair =
      paired_quality_samples(pedestal_original, pedestal_reassociated,
                             options.reference_fpga);
  AssemblyData pedestal_paired_original =
      std::move(pedestal_paired_pair.first);
  AssemblyData pedestal_paired_reassociated =
      std::move(pedestal_paired_pair.second);

  const std::vector<int> closure_crystals =
      active_crystals_on_fpga(calibration, options.reference_fpga);
  const double same_fpga_max_difference = same_fpga_closure(
      signal_original, signal_reassociated, closure_crystals,
      options.reference_fpga);
  if (same_fpga_max_difference != 0.0) {
    throw std::runtime_error(
        "same-FPGA negative-control signals changed during reassociation");
  }

  const std::vector<const AssemblyData*> signal_assemblies = {
      &signal_original, &signal_coherent, &signal_reassociated,
      &signal_paired_original, &signal_paired_reassociated};
  std::vector<AssemblyAnalysis> signal_analyses;
  signal_analyses.reserve(signal_assemblies.size());
  for (const auto* assembly : signal_assemblies) {
    std::cout << "Fitting Run " << options.signal_run << ' '
              << assembly->key << " signals...\n";
    signal_analyses.push_back(
        analyze_signal_assembly(options, *assembly, scopes));
  }
  validate_baseline_closure(options, baseline, signal_original,
                            find_analysis(signal_analyses, "entry_original"),
                            scopes);

  const std::vector<const AssemblyData*> pedestal_assemblies = {
      &pedestal_original, &pedestal_coherent, &pedestal_reassociated,
      &pedestal_paired_original, &pedestal_paired_reassociated};
  std::vector<std::vector<PedestalScope>> pedestal_results;
  pedestal_results.reserve(pedestal_assemblies.size());
  for (const auto* assembly : pedestal_assemblies) {
    pedestal_results.push_back(analyze_pedestal_assembly(*assembly, scopes));
  }

  const std::vector<const TimestampRun*> timestamp_runs = {
      &signal_timestamps, &pedestal_timestamps};
  write_timestamp_csv(options, timestamp_runs);
  write_analysis_csv(options, scopes, signal_analyses,
                     pedestal_assemblies, pedestal_results, calibration);
  write_summary(options, signal_timestamps, pedestal_timestamps, baseline,
                scopes, signal_analyses, pedestal_assemblies,
                pedestal_results, same_fpga_max_difference,
                closure_crystals);

  const std::string root_path =
      join_path({options.output, "timestamp_audit.root"});
  TFile root_output(root_path.c_str(), "RECREATE");
  if (root_output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_trees(root_output, options, timestamp_runs, signal_original,
                   signal_reassociated, scopes, signal_analyses);
  ReportWriter report(
      join_path({options.output, "timestamp_audit_report.pdf"}));
  draw_summary_page(root_output, options, signal_timestamps,
                    pedestal_timestamps, scopes, signal_analyses,
                    same_fpga_max_difference, closure_crystals, report);
  draw_timestamp_ordering(root_output, options, timestamp_runs, report);
  draw_timestamp_completeness(root_output, options, timestamp_runs, report);
  draw_signal_fit_comparison(root_output, options, scopes, signal_analyses,
                             report);
  draw_resolution_comparison(root_output, options, scopes, signal_analyses,
                             report);
  draw_crystal_correlations(root_output, options, calibration,
                            signal_analyses, report);
  draw_central_ring_scatter(root_output, options, scopes, signal_analyses,
                            report);
  draw_pedestal_comparison(root_output, options, scopes, pedestal_assemblies,
                           pedestal_results, report);
  root_output.Write();
  root_output.Close();

  const auto& paired_before =
      find_analysis(signal_analyses, "paired_original");
  const auto& paired_after =
      find_analysis(signal_analyses, "paired_reassociated");
  const std::size_t candidate = scope_index(scopes, "candidate6");
  const std::size_t full = scope_index(scopes, "full3x3");
  const std::size_t all = scopes.size() - 1U;
  std::cout << std::setprecision(6)
            << "Timestamp audit complete. Paired held-out candidate6: "
            << 100.0 * paired_before.fits[candidate].odd_resolution << "% -> "
            << 100.0 * paired_after.fits[candidate].odd_resolution
            << "%; full3x3: "
            << 100.0 * paired_before.fits[full].odd_resolution << "% -> "
            << 100.0 * paired_after.fits[full].odd_resolution << "%; "
            << scopes[all].key << ": "
            << 100.0 * paired_before.fits[all].odd_resolution << "% -> "
            << 100.0 * paired_after.fits[all].odd_resolution << "%\n"
            << "Outputs: " << options.output << '\n';
  return 0;
}

}  // namespace timestamp_audit_app

#ifndef TIMESTAMP_AUDIT_NO_MAIN
int main(int argc, char** argv) {
  try {
    const auto parsed = timestamp_audit_app::parse_options(argc, argv);
    if (parsed.second) {
      timestamp_audit_app::print_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return timestamp_audit_app::run_audit(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
#endif
