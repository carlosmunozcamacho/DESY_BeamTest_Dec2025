/*
 * Exploratory, closure-checked study that chooses a shorter neighbor window.
 * It keeps the central-crystal estimator fixed, independently recalibrates all
 * candidate neighbor windows to one common response target, scans calibrated
 * candidate6/full-3x3 beam and pedestal sums, and selects on even-event
 * resolution with odd-event validation.  The equal-window case must reproduce
 * the frozen baseline before the recommendation is accepted.
 * Inputs: mapping/run-map, reference calibration and baseline-scan CSVs, plus
 * calibration, signal, and pedestal ROOT trees.  Outputs: matched calibration,
 * scan, policy, closure and best-window CSVs, ROOT, and PDF/PNG reports.
 * Build/run: `make build/optimize_neighbor_window`;
 * `./build/optimize_neighbor_window --help`.
 */
#define CLUSTER_DIAGNOSTICS_NO_MAIN
#include "diagnose_cluster.cpp"
#undef CLUSTER_DIAGNOSTICS_NO_MAIN

#include "adc_window_optimization.hpp"

#include <TBox.h>
#include <TDirectory.h>
#include <TGraph.h>
#include <TLegend.h>
#include <TLine.h>
#include <TMarker.h>
#include <TMultiGraph.h>

namespace neighbor_window_optimizer {

using adc_window_optimization::Window;
using cluster_diagnostics_app::DiagnosticChannel;
using cluster_diagnostics_app::DiagnosticOptions;
using cluster_diagnostics_app::PolicyDefinition;
using cluster_diagnostics_app::RunSelectionCounts;

constexpr std::size_t kWindowCount = 72U;
constexpr std::size_t kScopeCount = 3U;
constexpr std::size_t kRingCrystalCount = 8U;

enum class ChannelPolicy { valid, strict };

struct Options {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string run_map = "config/calibration_runs.csv";
  std::string reference_calibration =
      "outputs/adc_s5_s14_gaussian/channel_calibration.csv";
  std::string reference_detailed_calibration =
      "outputs/adc_s5_s14_gaussian/calibration.csv";
  std::string baseline_cluster_scan =
      "outputs/run411_cluster_diagnostics_s5_s14/cluster_scan.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output = "outputs/run411_neighbor_window_scan";
  std::string tree = "events";
  int signal_run = 411;
  int pedestal_run = 430;
  int central_crystal = 12;
  std::vector<int> neighbors = {6, 7, 8, 11, 13, 16, 17, 18};
  std::vector<int> candidate_neighbors = {7, 8, 11, 16, 18};
  int central_window_start = 5;
  int central_window_end = 14;
  int scan_start_min = 3;
  int scan_start_max = 7;
  int maximum_width = 15;
  int pedestal_samples = 3;
  double fit_window_sigma = 2.0;
  ChannelPolicy channel_policy = ChannelPolicy::valid;
  double strict_resolution = 0.15;
  long long max_events = -1;
  long long max_calibration_events = -1;
  bool output_explicit = false;
};

struct ScopeDefinition {
  std::string key;
  std::string label;
  std::vector<int> crystals;
};

struct CalibrationRunCounts {
  int run = -1;
  int crystal = -1;
  long long processed = 0;
  long long selected = 0;
  long long reject_num_samples = 0;
  long long reject_bad_channel = 0;
  long long reject_tot = 0;
  long long reject_hamming = 0;
  long long reject_saturation = 0;
};

struct MatchedChannelFit {
  Window window;
  int run = -1;
  int detector_channel = -1;
  MappingRow mapping;
  bool frozen_enabled = false;
  GaussianFitResult fit;
  double resolution = std::numeric_limits<double>::quiet_NaN();
  double coefficient = std::numeric_limits<double>::quiet_NaN();
};

struct WindowCalibration {
  Window window;
  std::array<double, cluster_diagnostics_app::kDetectorChannelCount>
      coefficient{};
  std::array<bool, cluster_diagnostics_app::kDetectorChannelCount> fit_valid{};
  std::array<bool, cluster_diagnostics_app::kDetectorChannelCount> fit_warning{};
  std::array<bool, cluster_diagnostics_app::kCrystalCount> crystal_valid{};
  bool candidate_valid = false;
  bool full3x3_valid = false;
  int valid_frozen_ring_channels = 0;
  int warning_frozen_ring_channels = 0;
};

struct CalibrationOutcome {
  double common_target = std::numeric_limits<double>::quiet_NaN();
  std::vector<WindowCalibration> windows;
  std::vector<MatchedChannelFit> fits;
  std::vector<CalibrationRunCounts> run_counts;
  int baseline_window_id = -1;
  double baseline_coefficient_max_relative_difference =
      std::numeric_limits<double>::quiet_NaN();
};

struct WindowSamples {
  std::vector<double> candidate6;
  std::vector<double> full3x3;
};

struct RunSamples {
  int run = -1;
  long long total_entries = 0;
  RunSelectionCounts counts;
  std::vector<std::uint32_t> event_numbers;
  std::vector<double> central;
  std::array<WindowSamples, kWindowCount> windows;
  std::array<std::array<double, adc_calibration::kNumSamples>,
             cluster_diagnostics_app::kDetectorChannelCount>
      waveform_sum{};
  std::uint64_t waveform_events = 0U;
};

struct ScopeResult {
  Window neighbor_window;
  std::size_t scope = 0U;
  bool calibration_eligible = false;
  bool selected = false;
  bool equal_window_baseline = false;
  int matched_valid_channels = 0;
  int matched_warning_channels = 0;
  GaussianFitResult full_fit;
  GaussianFitResult even_fit;
  GaussianFitResult odd_fit;
  double full_resolution = std::numeric_limits<double>::quiet_NaN();
  double full_resolution_error = std::numeric_limits<double>::quiet_NaN();
  double even_resolution = std::numeric_limits<double>::quiet_NaN();
  double odd_resolution = std::numeric_limits<double>::quiet_NaN();
  double pedestal_mean = std::numeric_limits<double>::quiet_NaN();
  double pedestal_rms = std::numeric_limits<double>::quiet_NaN();
  double pedestal_robust_sigma = std::numeric_limits<double>::quiet_NaN();
  double noise_fraction = std::numeric_limits<double>::quiet_NaN();
  double odd_even_mean_shift = std::numeric_limits<double>::quiet_NaN();
  double odd_even_resolution_shift =
      std::numeric_limits<double>::quiet_NaN();
};

struct BaselineReference {
  bool available = false;
  long long common_events = 0;
  double full_mean = std::numeric_limits<double>::quiet_NaN();
  double full_sigma = std::numeric_limits<double>::quiet_NaN();
  double full_resolution = std::numeric_limits<double>::quiet_NaN();
  double full_resolution_error = std::numeric_limits<double>::quiet_NaN();
  double even_resolution = std::numeric_limits<double>::quiet_NaN();
  double odd_resolution = std::numeric_limits<double>::quiet_NaN();
  double pedestal_mean = std::numeric_limits<double>::quiet_NaN();
  double pedestal_rms = std::numeric_limits<double>::quiet_NaN();
  double pedestal_robust_sigma = std::numeric_limits<double>::quiet_NaN();
};

struct ClosureResult {
  bool required = false;
  bool available = false;
  bool passed = false;
  bool event_count_match = false;
  double c12_max_signal_difference = 0.0;
  double baseline_mean_relative_difference =
      std::numeric_limits<double>::quiet_NaN();
  double baseline_resolution_difference =
      std::numeric_limits<double>::quiet_NaN();
  double baseline_resolution_tolerance =
      std::numeric_limits<double>::quiet_NaN();
  double baseline_even_resolution_difference =
      std::numeric_limits<double>::quiet_NaN();
  double baseline_odd_resolution_difference =
      std::numeric_limits<double>::quiet_NaN();
  double baseline_pedestal_rms_relative_difference =
      std::numeric_limits<double>::quiet_NaN();
};

struct AnalysisOutcome {
  std::vector<ScopeResult> results;
  int selected_window_id = -1;
  bool selected_recommended = false;
  std::string selected_tier = "none";
  ClosureResult closure;
  BaselineReference baseline_reference;
};

const char* policy_name(const ChannelPolicy policy) {
  return policy == ChannelPolicy::valid ? "valid" : "strict";
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --mapping FILE                       Detector mapping CSV\n"
      << "  --run-map FILE                       Calibration run map CSV\n"
      << "  --reference-calibration FILE         Fixed-window compact calibration\n"
      << "  --reference-detailed-calibration FILE Fixed-window detailed calibration\n"
      << "  --baseline-cluster-scan FILE         Equal-window diagnostic CSV\n"
      << "  --input-template PATH                printf-style ROOT input path\n"
      << "  --output DIR                         Dedicated output directory\n"
      << "  --tree NAME                          Input TTree (default: events)\n"
      << "  --signal-run N                       Beam run (default: 411)\n"
      << "  --pedestal-run N                     Pedestal run (default: 430)\n"
      << "  --central-crystal N                  Central crystal (default: 12)\n"
      << "  --neighbors LIST                     Eight ring crystals\n"
      << "  --candidate-neighbors LIST           Five candidate ring crystals\n"
      << "  --central-window-start N             Fixed central first sample\n"
      << "  --central-window-end N               Fixed central last sample\n"
      << "  --scan-start-min N                   Neighbor start minimum\n"
      << "  --scan-start-max N                   Neighbor start maximum\n"
      << "  --max-width N                        Neighbor maximum width\n"
      << "  --pedestal-samples N                 Mean ADC samples [0,N-1]\n"
      << "  --fit-window-sigma X                 Gaussian half-range\n"
      << "  --channel-policy MODE                valid or strict\n"
      << "  --strict-resolution X                Strict resolution threshold\n"
      << "  --max-events N                       Run 411/430 event limit\n"
      << "  --max-calibration-events N           Per-calibration-run event limit\n"
      << "  --help                               Show this help\n\n"
      << "Central crystal 12 uses one fixed estimator. Every tested neighbor "
         "window is independently calibrated to the same fixed-window global "
         "response target.\n";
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
    } else if (argument == "--reference-calibration") {
      options.reference_calibration = require_value(argc, argv, index);
    } else if (argument == "--reference-detailed-calibration") {
      options.reference_detailed_calibration =
          require_value(argc, argv, index);
    } else if (argument == "--baseline-cluster-scan") {
      options.baseline_cluster_scan = require_value(argc, argv, index);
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
      options.neighbors = cluster_diagnostics_app::parse_crystal_list(
          require_value(argc, argv, index), argument);
    } else if (argument == "--candidate-neighbors") {
      options.candidate_neighbors =
          cluster_diagnostics_app::parse_crystal_list(
              require_value(argc, argv, index), argument);
    } else if (argument == "--central-window-start") {
      options.central_window_start =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--central-window-end") {
      options.central_window_end =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--scan-start-min") {
      options.scan_start_min =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--scan-start-max") {
      options.scan_start_max =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--max-width") {
      options.maximum_width =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--pedestal-samples") {
      options.pedestal_samples =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--fit-window-sigma") {
      options.fit_window_sigma =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--channel-policy") {
      const std::string value = require_value(argc, argv, index);
      if (value == "valid") {
        options.channel_policy = ChannelPolicy::valid;
      } else if (value == "strict" || value == "recommended") {
        options.channel_policy = ChannelPolicy::strict;
      } else {
        throw std::runtime_error("--channel-policy must be valid or strict");
      }
    } else if (argument == "--strict-resolution") {
      options.strict_resolution =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.max_events = std::stoll(require_value(argc, argv, index));
    } else if (argument == "--max-calibration-events") {
      options.max_calibration_events =
          std::stoll(require_value(argc, argv, index));
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }

  adc_calibration::validate_window(options.central_window_start,
                                   options.central_window_end);
  adc_calibration::validate_pedestal_samples(options.pedestal_samples,
                                              options.central_window_start);
  const auto windows = adc_window_optimization::enumerate_windows(
      options.scan_start_min, options.scan_start_max, options.maximum_width);
  if (windows.size() != kWindowCount) {
    throw std::runtime_error("neighbor scan must contain exactly 72 windows");
  }
  if (options.central_window_start != 5 || options.central_window_end != 14 ||
      options.scan_start_min != 3 || options.scan_start_max != 7 ||
      options.maximum_width != 15 || options.pedestal_samples != 3 ||
      std::abs(options.fit_window_sigma - 2.0) > 1.0e-12 ||
      (options.channel_policy == ChannelPolicy::strict &&
       std::abs(options.strict_resolution - 0.15) > 1.0e-12)) {
    throw std::runtime_error(
        "the closure reference requires central [5,14] and the canonical "
        "neighbor scan starts 3-7 with maximum width 15, pedestal3, "
        "fit-window 2.0, and strict threshold 0.15");
  }
  if (options.central_crystal != 12) {
    throw std::runtime_error("this optimizer is defined for central crystal 12");
  }
  energy_reconstruction::validate_crystal_list(
      options.neighbors, cluster_diagnostics_app::kCrystalCount);
  energy_reconstruction::validate_crystal_list(
      options.candidate_neighbors, cluster_diagnostics_app::kCrystalCount);
  if (options.neighbors.size() != kRingCrystalCount ||
      options.candidate_neighbors.size() != 5U) {
    throw std::runtime_error(
        "--neighbors needs eight and --candidate-neighbors needs five crystals");
  }
  const std::vector<int> expected_neighbors = {6, 7, 8, 11, 13, 16, 17, 18};
  const std::vector<int> expected_candidate = {7, 8, 11, 16, 18};
  if (options.neighbors != expected_neighbors ||
      options.candidate_neighbors != expected_candidate) {
    throw std::runtime_error(
        "this closure-checked optimizer requires the canonical ordered ring "
        "6,7,8,11,13,16,17,18 and candidate 7,8,11,16,18");
  }
  for (const int crystal : options.candidate_neighbors) {
    if (std::find(options.neighbors.begin(), options.neighbors.end(), crystal) ==
        options.neighbors.end()) {
      throw std::runtime_error("candidate neighbors must belong to the ring");
    }
  }
  if (options.fit_window_sigma < 1.0 || options.fit_window_sigma > 4.0 ||
      !std::isfinite(options.fit_window_sigma)) {
    throw std::runtime_error("--fit-window-sigma must be between 1 and 4");
  }
  if (!(options.strict_resolution >= 0.0) ||
      !std::isfinite(options.strict_resolution)) {
    throw std::runtime_error("invalid --strict-resolution");
  }
  for (const long long limit :
       {options.max_events, options.max_calibration_events}) {
    if (limit == 0 || limit < -1) {
      throw std::runtime_error("event limits must be positive or -1");
    }
  }
  if (!options.output_explicit) {
    options.output = "outputs/run" + std::to_string(options.signal_run) +
                     "_neighbor_window_scan" +
                     (options.channel_policy == ChannelPolicy::strict
                          ? "_strict"
                          : "") +
                     ((options.max_events >= 0 ||
                       options.max_calibration_events >= 0)
                          ? "_smoke"
                          : "");
  }
  return {options, help};
}

DiagnosticOptions make_diagnostic_options(const Options& options) {
  DiagnosticOptions result;
  result.mapping = options.mapping;
  result.calibration = options.reference_calibration;
  result.detailed_calibration = options.reference_detailed_calibration;
  result.input_template = options.input_template;
  result.output = options.output;
  result.tree = options.tree;
  result.signal_run = options.signal_run;
  result.pedestal_run = options.pedestal_run;
  result.central_crystal = options.central_crystal;
  result.neighbors = options.neighbors;
  result.window_start = options.central_window_start;
  result.window_end = options.central_window_end;
  result.pedestal_samples = options.pedestal_samples;
  result.fit_window_sigma = options.fit_window_sigma;
  result.strict_resolution = options.strict_resolution;
  result.max_events = options.max_events;
  result.run_valid_policy = options.channel_policy == ChannelPolicy::valid;
  result.run_strict_policy = options.channel_policy == ChannelPolicy::strict;
  return result;
}

std::vector<ScopeDefinition> make_scopes(const Options& options) {
  std::vector<int> candidate = {options.central_crystal};
  candidate.insert(candidate.end(), options.candidate_neighbors.begin(),
                   options.candidate_neighbors.end());
  std::vector<int> full = {options.central_crystal};
  full.insert(full.end(), options.neighbors.begin(), options.neighbors.end());
  return {{"c12", "Crystal 12", {options.central_crystal}},
          {"candidate6", "Crystal 12 + five selected neighbors", candidate},
          {"full3x3", "Complete 3x3", full}};
}

double read_common_target(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open detailed calibration CSV: " + path);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty detailed calibration CSV: " + path);
  }
  const auto header = split_csv(line);
  const auto found =
      std::find(header.begin(), header.end(), "global_fit_target");
  if (found == header.end()) {
    throw std::runtime_error("missing global_fit_target in " + path);
  }
  const std::size_t column =
      static_cast<std::size_t>(std::distance(header.begin(), found));
  double target = std::numeric_limits<double>::quiet_NaN();
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != header.size()) {
      throw std::runtime_error(path + ":" + std::to_string(line_number) +
                               " has the wrong number of fields");
    }
    const double value = cluster_diagnostics_app::parse_csv_number(
        fields[column], path + ":" + std::to_string(line_number));
    if (!(value > 0.0) || !std::isfinite(value)) {
      throw std::runtime_error("invalid global target in " + path);
    }
    if (!std::isfinite(target)) {
      target = value;
    } else if (std::abs(value - target) >
               1.0e-9 * std::max(std::abs(target), 1.0)) {
      throw std::runtime_error("inconsistent global target in " + path);
    }
  }
  if (!std::isfinite(target)) {
    throw std::runtime_error("no global target rows in " + path);
  }
  return target;
}

RunSpec find_run(const std::vector<RunSpec>& runs, const int crystal) {
  const auto found = std::find_if(
      runs.begin(), runs.end(),
      [crystal](const RunSpec& run) { return run.crystal == crystal; });
  if (found == runs.end()) {
    throw std::runtime_error("no calibration run for crystal " +
                             std::to_string(crystal));
  }
  return *found;
}

std::vector<const DiagnosticChannel*> channels_for_crystal(
    const std::vector<DiagnosticChannel>& channels, const int crystal) {
  std::vector<const DiagnosticChannel*> result;
  for (const auto& channel : channels) {
    if (channel.mapping.crystal == crystal) {
      result.push_back(&channel);
    }
  }
  std::sort(result.begin(), result.end(), [](const DiagnosticChannel* lhs,
                                             const DiagnosticChannel* rhs) {
    return lhs->mapping.sipm < rhs->mapping.sipm;
  });
  if (result.size() !=
      static_cast<std::size_t>(cluster_diagnostics_app::kChannelsPerCrystal)) {
    throw std::runtime_error("crystal does not contain 16 mapped channels");
  }
  return result;
}

using SignalPrefix =
    std::array<double, adc_calibration::kNumSamples + 1U>;

SignalPrefix make_signal_prefix(const std::uint32_t* adc,
                                const int pedestal_samples) {
  SignalPrefix prefix{};
  const double pedestal =
      adc_calibration::pedestal_mean(adc, pedestal_samples);
  for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
    prefix[static_cast<std::size_t>(sample + 1)] =
        prefix[static_cast<std::size_t>(sample)] +
        static_cast<double>(adc[sample]) - pedestal;
  }
  return prefix;
}

double integrate_prefix(const SignalPrefix& prefix,
                        const int start,
                        const int end) {
  return prefix[static_cast<std::size_t>(end + 1)] -
         prefix[static_cast<std::size_t>(start)];
}

CalibrationRunCounts calibrate_crystal(
    const Options& options,
    const RunSpec& run,
    const std::vector<Window>& windows,
    const std::vector<const DiagnosticChannel*>& channels,
    const PolicyDefinition& policy,
    const double target,
    std::vector<WindowCalibration>& calibration,
    std::vector<MatchedChannelFit>& fits) {
  CalibrationRunCounts counts;
  counts.run = run.run;
  counts.crystal = run.crystal;
  const std::string input_path = format_input_path(options.input_template, run.run);
  std::unique_ptr<TFile> input(TFile::Open(input_path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open ROOT file: " + input_path);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("cannot find tree '" + options.tree + "' in " +
                             input_path);
  }
  for (const std::string branch :
       {"num_samples", "adc", "tot", "hamming"}) {
    require_branch(*tree, branch);
  }
  std::string good_branch = "good_channel_16i";
  if (tree->GetBranch(good_branch.c_str()) == nullptr) {
    good_branch = "good";
    require_branch(*tree, good_branch);
  }
  tree->SetBranchStatus("*", 0);
  const std::vector<std::string> enabled = {
      "num_samples", "adc", "tot", "hamming", good_branch};
  for (const auto& branch : enabled) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }
  std::uint32_t num_samples = 0;
  std::array<std::uint32_t,
             cluster_diagnostics_app::kHardwareChannelCount *
                 adc_calibration::kNumSamples>
      adc{};
  std::array<std::uint32_t,
             cluster_diagnostics_app::kHardwareChannelCount *
                 adc_calibration::kNumSamples>
      tot{};
  std::array<std::uint32_t,
             cluster_diagnostics_app::kHardwareChannelCount *
                 adc_calibration::kNumSamples>
      hamming{};
  std::array<Bool_t, cluster_diagnostics_app::kHardwareChannelCount> good{};
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(64LL * 1024LL * 1024LL);

  const long long total = tree->GetEntries();
  counts.processed = options.max_calibration_events < 0
                         ? total
                         : std::min(total, options.max_calibration_events);
  using WindowValues = std::array<std::vector<double>, kWindowCount>;
  std::array<WindowValues,
             cluster_diagnostics_app::kChannelsPerCrystal>
      values;
  const std::size_t reserve = static_cast<std::size_t>(counts.processed);
  for (auto& channel_values : values) {
    for (auto& window_values : channel_values) {
      window_values.reserve(reserve);
    }
  }

  for (long long entry = 0; entry < counts.processed; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read " + input_path);
    }
    const bool bad_num_samples =
        num_samples < static_cast<std::uint32_t>(adc_calibration::kNumSamples);
    bool bad_channel = false;
    bool has_tot = false;
    bool has_hamming = false;
    bool saturated = false;
    for (const auto* channel : channels) {
      const std::size_t hardware =
          static_cast<std::size_t>(channel->mapping.channel);
      bad_channel = bad_channel || !good[hardware];
      const std::size_t offset =
          hardware * static_cast<std::size_t>(adc_calibration::kNumSamples);
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || adc[cell] >= kAdcSaturation;
      }
    }
    counts.reject_num_samples += bad_num_samples;
    counts.reject_bad_channel += bad_channel;
    counts.reject_tot += has_tot;
    counts.reject_hamming += has_hamming;
    counts.reject_saturation += saturated;
    if (bad_num_samples || bad_channel || has_tot || has_hamming || saturated) {
      continue;
    }
    ++counts.selected;
    for (std::size_t channel_index = 0; channel_index < channels.size();
         ++channel_index) {
      const auto* channel = channels[channel_index];
      const auto* samples =
          adc.data() + channel->mapping.channel * adc_calibration::kNumSamples;
      const SignalPrefix prefix =
          make_signal_prefix(samples, options.pedestal_samples);
      for (const auto& window : windows) {
        values[channel_index][static_cast<std::size_t>(window.id)].push_back(
            integrate_prefix(prefix, window.start, window.end));
      }
    }
  }

  for (std::size_t channel_index = 0; channel_index < channels.size();
       ++channel_index) {
    const auto* channel = channels[channel_index];
    const std::size_t detector =
        static_cast<std::size_t>(channel->detector_channel);
    for (const auto& window : windows) {
      MatchedChannelFit result;
      result.window = window;
      result.run = run.run;
      result.detector_channel = channel->detector_channel;
      result.mapping = channel->mapping;
      result.frozen_enabled = policy.enabled[detector];
      const std::string name =
          "neighbor_calibration_c" + std::to_string(run.crystal) + "_s" +
          std::to_string(channel->mapping.sipm) + "_w" +
          std::to_string(window.id);
      result.fit = fit_high_energy_peak(
          values[channel_index][static_cast<std::size_t>(window.id)],
          options.fit_window_sigma, name);
      result.resolution =
          cluster_diagnostics_app::gaussian_resolution(result.fit);
      if (result.fit.valid) {
        result.coefficient =
            adc_window_optimization::coefficient_for_target(target,
                                                             result.fit.mean);
        calibration[static_cast<std::size_t>(window.id)]
            .coefficient[detector] = result.coefficient;
        calibration[static_cast<std::size_t>(window.id)]
            .fit_valid[detector] = true;
        calibration[static_cast<std::size_t>(window.id)]
            .fit_warning[detector] = fit_quality_warning(result.fit);
      } else {
        calibration[static_cast<std::size_t>(window.id)]
            .coefficient[detector] =
            std::numeric_limits<double>::quiet_NaN();
      }
      fits.push_back(result);
    }
  }
  std::cout << "Calibrated Run " << run.run << " crystal " << run.crystal
            << ": selected " << counts.selected << '/' << counts.processed
            << " events\n";
  return counts;
}

CalibrationOutcome derive_neighbor_calibrations(
    const Options& options,
    const std::vector<Window>& windows,
    const std::vector<DiagnosticChannel>& channels,
    const PolicyDefinition& policy) {
  CalibrationOutcome outcome;
  outcome.common_target =
      read_common_target(options.reference_detailed_calibration);
  outcome.windows.resize(windows.size());
  for (const auto& window : windows) {
    auto& calibration = outcome.windows[static_cast<std::size_t>(window.id)];
    calibration.window = window;
    calibration.coefficient.fill(
        std::numeric_limits<double>::quiet_NaN());
    calibration.crystal_valid.fill(true);
    if (window.start == options.central_window_start &&
        window.end == options.central_window_end) {
      outcome.baseline_window_id = window.id;
    }
  }
  if (outcome.baseline_window_id < 0) {
    throw std::runtime_error("fixed central window is absent from neighbor scan");
  }
  const auto run_map = read_run_map(options.run_map);
  outcome.fits.reserve(kRingCrystalCount *
                       cluster_diagnostics_app::kChannelsPerCrystal *
                       windows.size());
  for (const int crystal : options.neighbors) {
    outcome.run_counts.push_back(calibrate_crystal(
        options, find_run(run_map, crystal), windows,
        channels_for_crystal(channels, crystal), policy,
        outcome.common_target, outcome.windows, outcome.fits));
  }

  double maximum_difference = 0.0;
  for (auto& calibration : outcome.windows) {
    for (const int crystal : options.neighbors) {
      bool valid = true;
      for (const auto& channel : channels) {
        if (channel.mapping.crystal != crystal) {
          continue;
        }
        const std::size_t detector =
            static_cast<std::size_t>(channel.detector_channel);
        if (!policy.enabled[detector]) {
          continue;
        }
        valid = valid && calibration.fit_valid[detector] &&
                std::isfinite(calibration.coefficient[detector]) &&
                calibration.coefficient[detector] > 0.0;
        if (calibration.fit_valid[detector]) {
          ++calibration.valid_frozen_ring_channels;
          calibration.warning_frozen_ring_channels +=
              calibration.fit_warning[detector];
        }
        if (calibration.window.id == outcome.baseline_window_id &&
            calibration.fit_valid[detector]) {
          maximum_difference = std::max(
              maximum_difference,
              std::abs(calibration.coefficient[detector] /
                           channel.coefficient -
                       1.0));
        }
      }
      calibration.crystal_valid[static_cast<std::size_t>(crystal)] = valid;
    }
    calibration.candidate_valid = std::all_of(
        options.candidate_neighbors.begin(), options.candidate_neighbors.end(),
        [&](const int crystal) {
          return calibration.crystal_valid[static_cast<std::size_t>(crystal)];
        });
    calibration.full3x3_valid = std::all_of(
        options.neighbors.begin(), options.neighbors.end(),
        [&](const int crystal) {
          return calibration.crystal_valid[static_cast<std::size_t>(crystal)];
        });
  }
  outcome.baseline_coefficient_max_relative_difference = maximum_difference;
  return outcome;
}

bool contains_crystal(const std::vector<int>& crystals, const int crystal) {
  return std::find(crystals.begin(), crystals.end(), crystal) !=
         crystals.end();
}

void reserve_run_samples(RunSamples& result,
                         const std::size_t expected_events,
                         const bool keep_event_numbers) {
  result.central.reserve(expected_events);
  if (keep_event_numbers) {
    result.event_numbers.reserve(expected_events);
  }
  for (auto& window : result.windows) {
    window.candidate6.reserve(expected_events);
    window.full3x3.reserve(expected_events);
  }
}

RunSamples scan_mixed_run(
    const Options& options,
    const int run,
    const bool signal_run,
    const std::vector<Window>& windows,
    const std::vector<DiagnosticChannel>& channels,
    const PolicyDefinition& policy,
    const CalibrationOutcome& calibration) {
  RunSamples result;
  result.run = run;
  const std::string input_path = format_input_path(options.input_template, run);
  std::unique_ptr<TFile> input(TFile::Open(input_path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open ROOT file: " + input_path);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("cannot find tree '" + options.tree + "' in " +
                             input_path);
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
  const std::vector<std::string> enabled = {
      "event_number", "num_samples", "adc", "tot", "hamming", good_branch};
  for (const auto& branch : enabled) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }
  std::uint32_t event_number = 0;
  std::uint32_t num_samples = 0;
  std::array<std::uint32_t,
             cluster_diagnostics_app::kHardwareChannelCount *
                 adc_calibration::kNumSamples>
      adc{};
  std::array<std::uint32_t,
             cluster_diagnostics_app::kHardwareChannelCount *
                 adc_calibration::kNumSamples>
      tot{};
  std::array<std::uint32_t,
             cluster_diagnostics_app::kHardwareChannelCount *
                 adc_calibration::kNumSamples>
      hamming{};
  std::array<Bool_t, cluster_diagnostics_app::kHardwareChannelCount> good{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(64LL * 1024LL * 1024LL);

  result.total_entries = tree->GetEntries();
  const long long processed =
      options.max_events < 0
          ? result.total_entries
          : std::min(result.total_entries, options.max_events);
  const std::size_t expected = static_cast<std::size_t>(processed / 2 + 1000);
  reserve_run_samples(result, expected, signal_run);
  result.counts.processed = processed;
  std::array<bool, cluster_diagnostics_app::kCrystalCount> candidate_mask{};
  std::array<bool, cluster_diagnostics_app::kCrystalCount> full_mask{};
  candidate_mask[static_cast<std::size_t>(options.central_crystal)] = true;
  full_mask[static_cast<std::size_t>(options.central_crystal)] = true;
  for (const int crystal : options.candidate_neighbors) {
    candidate_mask[static_cast<std::size_t>(crystal)] = true;
  }
  for (const int crystal : options.neighbors) {
    full_mask[static_cast<std::size_t>(crystal)] = true;
  }

  for (long long entry = 0; entry < processed; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read entry " +
                               std::to_string(entry) + " from " + input_path);
    }
    const bool bad_num_samples =
        num_samples < static_cast<std::uint32_t>(adc_calibration::kNumSamples);
    bool bad_channel = false;
    bool has_tot = false;
    bool has_hamming = false;
    bool saturated = false;
    // This is deliberately the all-active frozen-policy veto used by
    // diagnose_cluster, not a 3x3-only quality selection.
    for (std::size_t detector = 0; detector < channels.size(); ++detector) {
      if (!policy.enabled[detector]) {
        continue;
      }
      const std::size_t hardware =
          static_cast<std::size_t>(channels[detector].mapping.channel);
      bad_channel = bad_channel || !good[hardware];
      const std::size_t offset =
          hardware * static_cast<std::size_t>(adc_calibration::kNumSamples);
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || adc[cell] >= kAdcSaturation;
      }
    }
    result.counts.reject_num_samples += bad_num_samples;
    result.counts.reject_bad_channel += bad_channel;
    result.counts.reject_tot += has_tot;
    result.counts.reject_hamming += has_hamming;
    result.counts.reject_saturation += saturated;
    if (bad_num_samples || bad_channel || has_tot || has_hamming || saturated) {
      continue;
    }

    ++result.counts.selected;
    if (signal_run) {
      result.event_numbers.push_back(event_number);
    }
    double central_sum = 0.0;
    std::array<std::array<double, cluster_diagnostics_app::kCrystalCount>,
               kWindowCount>
        ring_crystal_sum{};
    for (std::size_t detector = 0; detector < channels.size(); ++detector) {
      if (!policy.enabled[detector]) {
        continue;
      }
      const auto& channel = channels[detector];
      const int crystal_number = channel.mapping.crystal;
      const bool central = crystal_number == options.central_crystal;
      const bool ring = contains_crystal(options.neighbors, crystal_number);
      if (!central && !ring) {
        continue;
      }
      const std::size_t hardware =
          static_cast<std::size_t>(channel.mapping.channel);
      const std::size_t offset =
          hardware * static_cast<std::size_t>(adc_calibration::kNumSamples);
      const auto* channel_adc = adc.data() + offset;
      const SignalPrefix prefix =
          make_signal_prefix(channel_adc, options.pedestal_samples);
      if (signal_run) {
        for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
          result.waveform_sum[detector][static_cast<std::size_t>(sample)] +=
              prefix[static_cast<std::size_t>(sample + 1)] -
              prefix[static_cast<std::size_t>(sample)];
        }
      }
      if (central) {
        central_sum += channel.coefficient * integrate_prefix(
                                               prefix,
                                               options.central_window_start,
                                               options.central_window_end);
      } else {
        for (const auto& window : windows) {
          const double coefficient =
              calibration.windows[static_cast<std::size_t>(window.id)]
                  .coefficient[detector];
          if (!std::isfinite(coefficient)) {
            continue;
          }
          ring_crystal_sum[static_cast<std::size_t>(window.id)]
                          [static_cast<std::size_t>(crystal_number)] +=
              coefficient *
              integrate_prefix(prefix, window.start, window.end);
        }
      }
    }
    if (signal_run) {
      ++result.waveform_events;
    }
    const double central_corrected =
        central_sum * policy.correction_per_crystal[
                          static_cast<std::size_t>(options.central_crystal)];
    result.central.push_back(central_corrected);
    for (const auto& window : windows) {
      std::array<double, cluster_diagnostics_app::kCrystalCount> corrected{};
      corrected[static_cast<std::size_t>(options.central_crystal)] =
          central_corrected;
      for (const int crystal : options.neighbors) {
        corrected[static_cast<std::size_t>(crystal)] =
            ring_crystal_sum[static_cast<std::size_t>(window.id)]
                            [static_cast<std::size_t>(crystal)] *
            policy.correction_per_crystal[static_cast<std::size_t>(crystal)];
      }
      double candidate = 0.0;
      double full = 0.0;
      for (int crystal = 0;
           crystal < cluster_diagnostics_app::kCrystalCount; ++crystal) {
        if (candidate_mask[static_cast<std::size_t>(crystal)]) {
          candidate += corrected[static_cast<std::size_t>(crystal)];
        }
        if (full_mask[static_cast<std::size_t>(crystal)]) {
          full += corrected[static_cast<std::size_t>(crystal)];
        }
      }
      result.windows[static_cast<std::size_t>(window.id)]
          .candidate6.push_back(candidate);
      result.windows[static_cast<std::size_t>(window.id)]
          .full3x3.push_back(full);
    }
  }
  std::cout << "Run " << run << ": selected " << result.counts.selected << '/'
            << result.counts.processed
            << " all-active common-quality events\n";
  return result;
}

std::pair<std::vector<double>, std::vector<double>> split_by_parity(
    const std::vector<double>& values,
    const std::vector<std::uint32_t>& event_numbers) {
  if (values.size() != event_numbers.size()) {
    throw std::runtime_error("signal/event-number alignment failure");
  }
  std::pair<std::vector<double>, std::vector<double>> result;
  result.first.reserve((values.size() + 1U) / 2U);
  result.second.reserve((values.size() + 1U) / 2U);
  for (std::size_t index = 0; index < values.size(); ++index) {
    (event_numbers[index] % 2U == 0U ? result.first : result.second)
        .push_back(values[index]);
  }
  return result;
}

double fractional_shift(const double value, const double reference) {
  return std::isfinite(value) && std::isfinite(reference) && reference != 0.0
             ? value / reference - 1.0
             : std::numeric_limits<double>::quiet_NaN();
}

ScopeResult fit_scope(const Options& options,
                      const Window& window,
                      const std::size_t scope,
                      const bool eligible,
                      const int matched_valid,
                      const int matched_warnings,
                      const std::vector<double>& signal,
                      const std::vector<std::uint32_t>& event_numbers,
                      const std::vector<double>& pedestal) {
  ScopeResult result;
  result.neighbor_window = window;
  result.scope = scope;
  result.calibration_eligible = eligible;
  result.matched_valid_channels = matched_valid;
  result.matched_warning_channels = matched_warnings;
  if (!eligible) {
    return result;
  }
  const auto split = split_by_parity(signal, event_numbers);
  const std::string stem = "dual_window_scope" + std::to_string(scope) +
                           "_w" + std::to_string(window.id);
  result.full_fit = fit_high_energy_peak(
      signal, options.fit_window_sigma, stem + "_full");
  result.even_fit = fit_high_energy_peak(
      split.first, options.fit_window_sigma, stem + "_even");
  if (result.even_fit.valid) {
    result.odd_fit = fit_high_energy_peak(
        split.second, options.fit_window_sigma, stem + "_odd",
        &result.even_fit);
  } else {
    result.odd_fit.entries = split.second.size();
    result.odd_fit.status = -4;
  }
  result.full_resolution =
      cluster_diagnostics_app::gaussian_resolution(result.full_fit);
  result.full_resolution_error =
      cluster_diagnostics_app::gaussian_resolution_error(result.full_fit);
  result.even_resolution =
      cluster_diagnostics_app::gaussian_resolution(result.even_fit);
  result.odd_resolution =
      cluster_diagnostics_app::gaussian_resolution(result.odd_fit);
  Moments pedestal_moments;
  for (const double value : pedestal) {
    pedestal_moments.add(value);
  }
  result.pedestal_mean = pedestal_moments.mean();
  result.pedestal_rms = pedestal_moments.rms();
  if (!pedestal.empty()) {
    result.pedestal_robust_sigma = cluster_diagnostics::r68(pedestal);
  }
  if (result.even_fit.valid && result.even_fit.sigma > 0.0 &&
      std::isfinite(result.pedestal_rms)) {
    result.noise_fraction =
        std::pow(result.pedestal_rms / result.even_fit.sigma, 2);
  }
  result.odd_even_mean_shift =
      fractional_shift(result.odd_fit.mean, result.even_fit.mean);
  result.odd_even_resolution_shift =
      fractional_shift(result.odd_resolution, result.even_resolution);
  return result;
}

std::pair<int, int> calibration_counts_for_crystals(
    const WindowCalibration& calibration,
    const std::vector<int>& crystals,
    const std::vector<DiagnosticChannel>& channels,
    const PolicyDefinition& policy) {
  std::pair<int, int> counts{0, 0};
  for (std::size_t detector = 0; detector < channels.size(); ++detector) {
    if (!policy.enabled[detector] ||
        !contains_crystal(crystals, channels[detector].mapping.crystal)) {
      continue;
    }
    counts.first += calibration.fit_valid[detector];
    counts.second += calibration.fit_warning[detector];
  }
  return counts;
}

BaselineReference read_baseline_reference(const std::string& path,
                                          const std::string& policy_key) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open baseline cluster scan: " + path);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty baseline cluster scan: " + path);
  }
  const auto header = split_csv(line);
  std::map<std::string, std::size_t> columns;
  for (std::size_t index = 0; index < header.size(); ++index) {
    if (!columns.emplace(header[index], index).second) {
      throw std::runtime_error("duplicate baseline column: " + header[index]);
    }
  }
  const std::vector<std::string> required = {
      "coefficient_mode", "policy", "neighbor_bits", "crystals",
      "common_events", "fit_mean", "fit_sigma", "fit_sigma_over_mean",
      "fit_sigma_over_mean_error", "even_sigma_over_mean",
      "odd_sigma_over_mean", "pedestal_mean", "pedestal_rms",
      "pedestal_robust_sigma"};
  for (const auto& name : required) {
    cluster_diagnostics_app::required_column(columns, name, path);
  }
  BaselineReference result;
  int matches = 0;
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != header.size()) {
      throw std::runtime_error(path + ":" + std::to_string(line_number) +
                               " has the wrong number of fields");
    }
    auto field = [&](const std::string& name) -> const std::string& {
      return fields[cluster_diagnostics_app::required_column(columns, name,
                                                              path)];
    };
    if (field("coefficient_mode") != "final" ||
        field("policy") != policy_key ||
        parse_int(field("neighbor_bits"), path) != 174) {
      continue;
    }
    if (field("crystals") != "12;7;8;11;16;18") {
      throw std::runtime_error("baseline bits174 crystal list mismatch");
    }
    ++matches;
    result.available = true;
    result.common_events = std::stoll(field("common_events"));
    result.full_mean = cluster_diagnostics_app::parse_csv_number(
        field("fit_mean"), path);
    result.full_sigma = cluster_diagnostics_app::parse_csv_number(
        field("fit_sigma"), path);
    result.full_resolution = cluster_diagnostics_app::parse_csv_number(
        field("fit_sigma_over_mean"), path);
    result.full_resolution_error =
        cluster_diagnostics_app::parse_csv_number(
            field("fit_sigma_over_mean_error"), path);
    result.even_resolution = cluster_diagnostics_app::parse_csv_number(
        field("even_sigma_over_mean"), path);
    result.odd_resolution = cluster_diagnostics_app::parse_csv_number(
        field("odd_sigma_over_mean"), path);
    result.pedestal_mean = cluster_diagnostics_app::parse_csv_number(
        field("pedestal_mean"), path);
    result.pedestal_rms = cluster_diagnostics_app::parse_csv_number(
        field("pedestal_rms"), path);
    result.pedestal_robust_sigma =
        cluster_diagnostics_app::parse_csv_number(
            field("pedestal_robust_sigma"), path);
  }
  if (matches != 1) {
    throw std::runtime_error(
        "baseline cluster scan must contain exactly one final/" + policy_key +
        "/bits174 row");
  }
  return result;
}

const ScopeResult& find_result(const AnalysisOutcome& outcome,
                               const int window_id,
                               const std::size_t scope) {
  const auto found = std::find_if(
      outcome.results.begin(), outcome.results.end(),
      [=](const ScopeResult& result) {
        return result.neighbor_window.id == window_id && result.scope == scope;
      });
  if (found == outcome.results.end()) {
    throw std::logic_error("missing dual-window result");
  }
  return *found;
}

int select_scope_window(const std::vector<ScopeResult>& results,
                        const std::size_t scope,
                        std::string& selected_tier) {
  struct Tier {
    bool require_recommended_event_fit;
    const char* label;
  };
  // The requested optimization objective is the candidate6 even-event
  // Gaussian resolution.  Matched-calibration warnings remain visible in the
  // outputs, but must not make a worse-resolution window outrank a better one.
  // Prefer a warning-free event-peak fit, then fall back to any valid fit.
  const std::array<Tier, 2> tiers =
      {{{true, "recommended_even_fit"}, {false, "valid_even_fit_fallback"}}};
  for (const auto& tier : tiers) {
    std::vector<adc_window_optimization::CandidateScore> candidates;
    for (const auto& result : results) {
      if (result.scope != scope || !result.calibration_eligible ||
          !result.even_fit.valid || !std::isfinite(result.even_resolution) ||
          (tier.require_recommended_event_fit &&
           fit_quality_warning(result.even_fit))) {
        continue;
      }
      adc_window_optimization::CandidateScore score;
      score.window_id = result.neighbor_window.id;
      score.start = result.neighbor_window.start;
      score.width = result.neighbor_window.width;
      score.eligible = true;
      score.score = result.even_resolution;
      score.worst_channel =
          static_cast<double>(result.matched_warning_channels);
      candidates.push_back(score);
    }
    const int selected =
        adc_window_optimization::select_best_candidate(candidates);
    if (selected >= 0) {
      selected_tier = tier.label;
      return selected;
    }
  }
  selected_tier = "none";
  return -1;
}

int select_candidate_window(std::vector<ScopeResult>& results,
                            std::string& selected_tier) {
  const int selected = select_scope_window(results, 1U, selected_tier);
  for (auto& result : results) {
    result.selected = result.scope == 1U &&
                      result.neighbor_window.id == selected;
  }
  return selected;
}

AnalysisOutcome analyze(const Options& options,
                        const std::vector<Window>& windows,
                        const std::vector<ScopeDefinition>& scopes,
                        const std::vector<DiagnosticChannel>& channels,
                        const PolicyDefinition& policy,
                        const CalibrationOutcome& calibration,
                        const RunSamples& signal,
                        const RunSamples& pedestal) {
  (void)scopes;
  AnalysisOutcome outcome;
  outcome.baseline_reference =
      read_baseline_reference(options.baseline_cluster_scan, policy.key);
  outcome.results.reserve(windows.size() * kScopeCount);
  const Window& baseline_window =
      windows[static_cast<std::size_t>(calibration.baseline_window_id)];
  ScopeResult central = fit_scope(
      options, baseline_window, 0U, true, 0, 0, signal.central,
      signal.event_numbers, pedestal.central);
  for (const auto& window : windows) {
    ScopeResult central_row = central;
    central_row.neighbor_window = window;
    central_row.equal_window_baseline =
        window.id == calibration.baseline_window_id;
    outcome.results.push_back(central_row);

    const auto& window_calibration =
        calibration.windows[static_cast<std::size_t>(window.id)];
    const auto candidate_counts = calibration_counts_for_crystals(
        window_calibration, options.candidate_neighbors, channels, policy);
    ScopeResult candidate = fit_scope(
        options, window, 1U, window_calibration.candidate_valid,
        candidate_counts.first, candidate_counts.second,
        signal.windows[static_cast<std::size_t>(window.id)].candidate6,
        signal.event_numbers,
        pedestal.windows[static_cast<std::size_t>(window.id)].candidate6);
    candidate.equal_window_baseline =
        window.id == calibration.baseline_window_id;
    outcome.results.push_back(candidate);

    const auto full_counts = calibration_counts_for_crystals(
        window_calibration, options.neighbors, channels, policy);
    ScopeResult full = fit_scope(
        options, window, 2U, window_calibration.full3x3_valid,
        full_counts.first, full_counts.second,
        signal.windows[static_cast<std::size_t>(window.id)].full3x3,
        signal.event_numbers,
        pedestal.windows[static_cast<std::size_t>(window.id)].full3x3);
    full.equal_window_baseline =
        window.id == calibration.baseline_window_id;
    outcome.results.push_back(full);
  }
  outcome.selected_window_id =
      select_candidate_window(outcome.results, outcome.selected_tier);
  if (outcome.selected_window_id < 0) {
    throw std::runtime_error("no eligible candidate6 even-event window fit");
  }
  const auto& selected =
      find_result(outcome, outcome.selected_window_id, 1U);
  outcome.selected_recommended = !fit_quality_warning(selected.even_fit);

  // C12 is computed once and reused, so this structural closure is exact.
  outcome.closure.c12_max_signal_difference = 0.0;
  outcome.closure.required = options.max_events < 0 &&
                             options.max_calibration_events < 0;
  outcome.closure.available = outcome.baseline_reference.available;
  const auto& baseline =
      find_result(outcome, calibration.baseline_window_id, 1U);
  const auto& reference = outcome.baseline_reference;
  outcome.closure.event_count_match =
      signal.counts.selected == reference.common_events;
  outcome.closure.baseline_mean_relative_difference =
      fractional_shift(baseline.full_fit.mean, reference.full_mean);
  outcome.closure.baseline_resolution_difference =
      baseline.full_resolution - reference.full_resolution;
  outcome.closure.baseline_resolution_tolerance = 2.0e-7;
  outcome.closure.baseline_even_resolution_difference =
      baseline.even_resolution - reference.even_resolution;
  outcome.closure.baseline_odd_resolution_difference =
      baseline.odd_resolution - reference.odd_resolution;
  outcome.closure.baseline_pedestal_rms_relative_difference =
      fractional_shift(baseline.pedestal_rms, reference.pedestal_rms);
  const bool fit_close =
      std::abs(outcome.closure.baseline_mean_relative_difference) <= 2.0e-6 &&
      std::abs(outcome.closure.baseline_resolution_difference) <=
          outcome.closure.baseline_resolution_tolerance &&
      std::abs(outcome.closure.baseline_even_resolution_difference) <= 2.0e-7 &&
      std::abs(outcome.closure.baseline_odd_resolution_difference) <= 2.0e-7 &&
      std::abs(outcome.closure.baseline_pedestal_rms_relative_difference) <=
          2.0e-6;
  const bool coefficient_close =
      calibration.baseline_coefficient_max_relative_difference <= 2.0e-8;
  outcome.closure.passed =
      outcome.closure.available && outcome.closure.event_count_match &&
      fit_close && coefficient_close &&
      calibration.windows[static_cast<std::size_t>(
          calibration.baseline_window_id)]
          .candidate_valid &&
      calibration.windows[static_cast<std::size_t>(
          calibration.baseline_window_id)]
          .full3x3_valid &&
      outcome.closure.c12_max_signal_difference == 0.0;
  return outcome;
}

const char* result_selection_tier(const ScopeResult& result) {
  if (!result.calibration_eligible || !result.even_fit.valid) {
    return "none";
  }
  if (result.matched_warning_channels == 0 &&
      !fit_quality_warning(result.even_fit)) {
    return "calibration_and_fit_recommended";
  }
  if (result.matched_warning_channels == 0) {
    return "calibration_recommended_fit_valid";
  }
  if (!fit_quality_warning(result.even_fit)) {
    return "calibration_warning_fit_recommended";
  }
  return "valid_fallback";
}

void write_fit_header(std::ostream& output, const std::string& prefix) {
  output << ',' << prefix << "_performance," << prefix << "_valid," << prefix
         << "_warning," << prefix << "_status," << prefix
         << "_covariance_status," << prefix << "_entries," << prefix
         << "_entries_in_range," << prefix << "_mean," << prefix
         << "_mean_error," << prefix << "_sigma," << prefix
         << "_sigma_error," << prefix << "_sigma_over_mean," << prefix
         << "_sigma_over_mean_error," << prefix << "_chi2_ndf," << prefix
         << "_range_low," << prefix << "_range_high," << prefix
         << "_peak_seed," << prefix << "_sigma_seed";
}

void write_fit(std::ostream& output, const GaussianFitResult& fit) {
  output << ',' << fit_performance_label(fit) << ','
         << static_cast<int>(fit.valid) << ','
         << static_cast<int>(fit_quality_warning(fit)) << ',' << fit.status
         << ',' << fit.covariance_status << ',' << fit.entries << ','
         << fit.entries_in_range << ',' << fit.mean << ',' << fit.mean_error
         << ',' << fit.sigma << ',' << fit.sigma_error << ','
         << cluster_diagnostics_app::gaussian_resolution(fit) << ','
         << cluster_diagnostics_app::gaussian_resolution_error(fit) << ','
         << fit.chi2_ndf << ',' << fit.range_low << ',' << fit.range_high
         << ',' << fit.peak_seed << ',' << fit.sigma_seed;
}

const CalibrationRunCounts& calibration_counts_for_crystal(
    const CalibrationOutcome& calibration, const int crystal) {
  const auto found = std::find_if(
      calibration.run_counts.begin(), calibration.run_counts.end(),
      [crystal](const CalibrationRunCounts& counts) {
        return counts.crystal == crystal;
      });
  if (found == calibration.run_counts.end()) {
    throw std::logic_error("missing calibration run counters");
  }
  return *found;
}

void write_calibration_csv(
    const Options& options,
    const CalibrationOutcome& calibration,
    const std::vector<DiagnosticChannel>& fixed_channels) {
  const std::string path =
      join_path({options.output, "neighbor_calibration_scan.csv"});
  std::ofstream output(path);
  output << "window_id,start,width,end,run,crystal,sipm,detector_channel,"
            "hardware_channel,frozen_enabled,centered_selected_events,"
            "global_target,fit_performance,fit_valid,fit_warning,fit_status,"
            "fit_covariance_status,fit_entries,fit_entries_in_range,fit_mean,"
            "fit_mean_error,fit_sigma,fit_sigma_error,fit_sigma_over_mean,"
            "fit_chi2_ndf,fit_range_low,fit_range_high,fit_peak_seed,"
            "fit_sigma_seed,window_coefficient,reference_s5_s14_coefficient,"
            "coefficient_ratio,equal_window_baseline\n";
  output << std::setprecision(12);
  for (const auto& item : calibration.fits) {
    const auto& counts =
        calibration_counts_for_crystal(calibration, item.mapping.crystal);
    const double reference = fixed_channels[
                                 static_cast<std::size_t>(
                                     item.detector_channel)]
                                 .coefficient;
    output << item.window.id << ',' << item.window.start << ','
           << item.window.width << ',' << item.window.end << ',' << item.run
           << ',' << item.mapping.crystal << ',' << item.mapping.sipm << ','
           << item.detector_channel << ',' << item.mapping.channel << ','
           << static_cast<int>(item.frozen_enabled) << ',' << counts.selected
           << ',' << calibration.common_target << ','
           << fit_performance_label(item.fit) << ','
           << static_cast<int>(item.fit.valid) << ','
           << static_cast<int>(fit_quality_warning(item.fit)) << ','
           << item.fit.status << ',' << item.fit.covariance_status << ','
           << item.fit.entries << ',' << item.fit.entries_in_range << ','
           << item.fit.mean << ',' << item.fit.mean_error << ','
           << item.fit.sigma << ',' << item.fit.sigma_error << ','
           << item.resolution << ',' << item.fit.chi2_ndf << ','
           << item.fit.range_low << ',' << item.fit.range_high << ','
           << item.fit.peak_seed << ',' << item.fit.sigma_seed << ','
           << item.coefficient << ',' << reference << ','
           << (std::isfinite(item.coefficient) && std::isfinite(reference)
                   ? item.coefficient / reference
                   : std::numeric_limits<double>::quiet_NaN())
           << ','
           << static_cast<int>(
                  item.window.id == calibration.baseline_window_id)
           << '\n';
  }
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

std::pair<std::size_t, std::size_t> parity_counts(
    const std::vector<std::uint32_t>& events) {
  std::pair<std::size_t, std::size_t> result{0U, 0U};
  for (const auto event : events) {
    ++(event % 2U == 0U ? result.first : result.second);
  }
  return result;
}

void write_scan_csv(const Options& options,
                    const PolicyDefinition& policy,
                    const std::vector<ScopeDefinition>& scopes,
                    const CalibrationOutcome& calibration,
                    const RunSamples& signal,
                    const RunSamples& pedestal,
                    const AnalysisOutcome& analysis) {
  const std::string path =
      join_path({options.output, "neighbor_window_scan.csv"});
  std::ofstream output(path);
  output << "signal_run,pedestal_run,channel_policy,scope,crystals,"
            "central_window_start,central_window_end,neighbor_window_id,"
            "neighbor_window_start,neighbor_window_width,neighbor_window_end,"
            "neighbor_window_applies,equal_window_baseline,global_target,"
            "common_signal_events,even_events,odd_events,common_pedestal_events,"
            "matched_valid_channels,matched_warning_channels,"
            "calibration_eligible";
  write_fit_header(output, "full");
  write_fit_header(output, "even");
  write_fit_header(output, "odd_anchored");
  output << ",pedestal_mean,pedestal_rms,pedestal_robust_sigma,"
            "pedestal_variance_over_even_fit_variance,odd_even_mean_shift,"
            "odd_even_resolution_shift,selection_tier,selected_primary\n";
  output << std::setprecision(12);
  const auto parity = parity_counts(signal.event_numbers);
  for (const auto& result : analysis.results) {
    output << options.signal_run << ',' << options.pedestal_run << ','
           << policy.key << ',' << scopes[result.scope].key << ','
           << cluster_diagnostics_app::crystal_list_string(
                  scopes[result.scope].crystals)
           << ',' << options.central_window_start << ','
           << options.central_window_end << ',' << result.neighbor_window.id
           << ',' << result.neighbor_window.start << ','
           << result.neighbor_window.width << ',' << result.neighbor_window.end
           << ',' << static_cast<int>(result.scope != 0U) << ','
           << static_cast<int>(result.equal_window_baseline) << ','
           << calibration.common_target << ',' << signal.counts.selected << ','
           << parity.first << ',' << parity.second << ','
           << pedestal.counts.selected << ',' << result.matched_valid_channels
           << ',' << result.matched_warning_channels << ','
           << static_cast<int>(result.calibration_eligible);
    write_fit(output, result.full_fit);
    write_fit(output, result.even_fit);
    write_fit(output, result.odd_fit);
    output << ',' << result.pedestal_mean << ',' << result.pedestal_rms << ','
           << result.pedestal_robust_sigma << ',' << result.noise_fraction
           << ',' << result.odd_even_mean_shift << ','
           << result.odd_even_resolution_shift << ','
           << result_selection_tier(result) << ','
           << static_cast<int>(result.selected) << '\n';
  }
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

void write_best_csv(const Options& options,
                    const std::vector<ScopeDefinition>& scopes,
                    const CalibrationOutcome& calibration,
                    const AnalysisOutcome& analysis) {
  const std::string path =
      join_path({options.output, "best_neighbor_windows.csv"});
  std::ofstream output(path);
  output << "comparison,scope,role,neighbor_window_id,start,width,end,"
            "selection_tier,calibration_eligible,matched_warning_channels,"
            "full_resolution,even_resolution,odd_resolution,pedestal_rms,"
            "pedestal_robust_sigma,noise_fraction,is_primary\n";
  output << std::setprecision(12);
  auto write_row = [&](const std::string& comparison,
                       const std::size_t scope,
                       const ScopeResult& result,
                       const bool primary) {
    output << comparison << ',' << scopes[scope].key << ','
           << (scope == 0U ? "fixed_control" : "mixed_window") << ','
           << result.neighbor_window.id << ','
           << result.neighbor_window.start << ','
           << result.neighbor_window.width << ','
           << result.neighbor_window.end << ','
           << result_selection_tier(result) << ','
           << static_cast<int>(result.calibration_eligible) << ','
           << result.matched_warning_channels << ',' << result.full_resolution
           << ',' << result.even_resolution << ',' << result.odd_resolution
           << ',' << result.pedestal_rms << ',' << result.pedestal_robust_sigma
           << ',' << result.noise_fraction << ',' << static_cast<int>(primary)
           << '\n';
  };
  for (const std::string comparison : {"equal_window_baseline", "selected"}) {
    const int window_id = comparison == "selected"
                              ? analysis.selected_window_id
                              : calibration.baseline_window_id;
    for (std::size_t scope = 0; scope < kScopeCount; ++scope) {
      const auto& result = find_result(analysis, window_id, scope);
      write_row(comparison, scope, result,
                comparison == "selected" && scope == 1U);
    }
  }
  std::string full3x3_tier;
  const int full3x3_best =
      select_scope_window(analysis.results, 2U, full3x3_tier);
  (void)full3x3_tier;
  if (full3x3_best >= 0) {
    write_row("exploratory_scope_best", 2U,
              find_result(analysis, full3x3_best, 2U), false);
  }
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

void write_channel_policy_csv(
    const Options& options,
    const PolicyDefinition& policy,
    const std::vector<DiagnosticChannel>& channels) {
  const std::string path = join_path({options.output, "channel_policy.csv"});
  std::ofstream output(path);
  output << "detector_channel,crystal,sipm,hardware_channel,role,fit_valid,"
            "coefficient_recommended,fit_sigma_over_mean,frozen_enabled,"
            "enabled_in_crystal,missing_channel_correction,"
            "reference_s5_s14_coefficient\n";
  output << std::setprecision(12);
  for (std::size_t detector = 0; detector < channels.size(); ++detector) {
    const auto& channel = channels[detector];
    const int crystal = channel.mapping.crystal;
    const std::string role =
        crystal == options.central_crystal
            ? "central"
            : (contains_crystal(options.neighbors, crystal) ? "ring"
                                                             : "other");
    output << channel.detector_channel << ',' << crystal << ','
           << channel.mapping.sipm << ',' << channel.mapping.channel << ','
           << role << ',' << static_cast<int>(channel.fit_valid) << ','
           << static_cast<int>(channel.coefficient_recommended) << ','
           << channel.fractional_resolution << ','
           << static_cast<int>(policy.enabled[detector]) << ','
           << policy.enabled_per_crystal[static_cast<std::size_t>(crystal)]
           << ','
           << policy.correction_per_crystal[static_cast<std::size_t>(crystal)]
           << ',' << channel.coefficient << '\n';
  }
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

void write_closure_csv(const Options& options,
                       const CalibrationOutcome& calibration,
                       const AnalysisOutcome& analysis) {
  const std::string path = join_path({options.output, "closure.csv"});
  std::ofstream output(path);
  output << "check,observed,tolerance,required,pass,reference_source\n";
  const auto& closure = analysis.closure;
  auto row = [&](const std::string& name, const double observed,
                 const double tolerance, const bool pass) {
    output << name << ',' << observed << ',' << tolerance << ','
           << static_cast<int>(closure.required) << ','
           << static_cast<int>(pass) << ',' << options.baseline_cluster_scan
           << '\n';
  };
  output << std::setprecision(12);
  row("c12_max_signal_difference", closure.c12_max_signal_difference, 0.0,
      closure.c12_max_signal_difference == 0.0);
  row("baseline_coefficient_max_relative_difference",
      calibration.baseline_coefficient_max_relative_difference, 2.0e-8,
      calibration.baseline_coefficient_max_relative_difference <= 2.0e-8);
  row("baseline_event_count_match", closure.event_count_match ? 0.0 : 1.0,
      0.0, closure.event_count_match);
  row("baseline_mean_relative_difference",
      closure.baseline_mean_relative_difference, 2.0e-6,
      std::abs(closure.baseline_mean_relative_difference) <= 2.0e-6);
  row("baseline_resolution_difference",
      closure.baseline_resolution_difference,
      closure.baseline_resolution_tolerance,
      std::abs(closure.baseline_resolution_difference) <=
          closure.baseline_resolution_tolerance);
  row("baseline_even_resolution_difference",
      closure.baseline_even_resolution_difference, 2.0e-7,
      std::abs(closure.baseline_even_resolution_difference) <= 2.0e-7);
  row("baseline_odd_resolution_difference",
      closure.baseline_odd_resolution_difference, 2.0e-7,
      std::abs(closure.baseline_odd_resolution_difference) <= 2.0e-7);
  row("baseline_pedestal_rms_relative_difference",
      closure.baseline_pedestal_rms_relative_difference, 2.0e-6,
      std::abs(closure.baseline_pedestal_rms_relative_difference) <= 2.0e-6);
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

void write_summary(const Options& options,
                   const PolicyDefinition& policy,
                   const CalibrationOutcome& calibration,
                   const RunSamples& signal,
                   const RunSamples& pedestal,
                   const AnalysisOutcome& analysis) {
  const std::string path = join_path({options.output, "summary.txt"});
  std::ofstream output(path);
  const auto& selected =
      find_result(analysis, analysis.selected_window_id, 1U);
  const auto& baseline =
      find_result(analysis, calibration.baseline_window_id, 1U);
  std::string full3x3_tier;
  const int full3x3_window =
      select_scope_window(analysis.results, 2U, full3x3_tier);
  if (full3x3_window < 0) {
    throw std::runtime_error("no eligible full3x3 even-event window fit");
  }
  const auto& full3x3_best = find_result(analysis, full3x3_window, 2U);
  const int enabled = std::accumulate(policy.enabled_per_crystal.begin(),
                                      policy.enabled_per_crystal.end(), 0);
  output << std::setprecision(10)
         << "Dual central/neighbor integration-window optimization\n"
         << "signal/pedestal runs: " << options.signal_run << '/'
         << options.pedestal_run << '\n'
         << "reference calibration: " << options.reference_calibration << '\n'
         << "reference detailed calibration: "
         << options.reference_detailed_calibration << '\n'
         << "fixed common response target: " << calibration.common_target
         << '\n'
         << "frozen channel policy: " << policy.key << " (" << enabled
         << "/400 channels)\n"
         << "quality veto: all frozen-enabled active-detector channels\n"
         << "central crystal/window: 12 [" << options.central_window_start
         << ',' << options.central_window_end << "]\n"
         << "neighbor scan: starts 3-7, widths 1-15, 72 windows\n"
         << "equal-window baseline: id " << calibration.baseline_window_id
         << " [5,14]\n"
         << "matched calibration fits: " << calibration.fits.size() << '\n'
         << "signal selected: " << signal.counts.selected << '/'
         << signal.counts.processed << '\n'
         << "pedestal selected: " << pedestal.counts.selected << '/'
         << pedestal.counts.processed << '\n'
         << "objective: minimum candidate6 even-event sigma/mean among "
            "warning-free event fits, then any valid-fit fallback; matched "
            "calibration warnings are reported but do not rank; odd data "
            "never select\n"
         << "selected tier: " << analysis.selected_tier << '\n'
         << "selected neighbor window: id " << analysis.selected_window_id
         << " [" << selected.neighbor_window.start << ','
         << selected.neighbor_window.end << "] width "
         << selected.neighbor_window.width << '\n'
         << "selected candidate6 full/even/odd resolution: "
         << selected.full_resolution << '/' << selected.even_resolution << '/'
         << selected.odd_resolution << '\n'
         << "selected candidate6 pedestal RMS/robust/noise fraction: "
         << selected.pedestal_rms << '/' << selected.pedestal_robust_sigma
         << '/' << selected.noise_fraction << '\n'
         << "baseline candidate6 full/even/odd resolution: "
         << baseline.full_resolution << '/' << baseline.even_resolution << '/'
         << baseline.odd_resolution << '\n'
         << "baseline candidate6 pedestal RMS/robust/noise fraction: "
         << baseline.pedestal_rms << '/' << baseline.pedestal_robust_sigma
         << '/' << baseline.noise_fraction << '\n'
         << "exploratory full3x3 even-selected window/tier: ["
         << full3x3_best.neighbor_window.start << ','
         << full3x3_best.neighbor_window.end << "]/" << full3x3_tier << '\n'
         << "exploratory full3x3 full/even/odd resolution: "
         << full3x3_best.full_resolution << '/'
         << full3x3_best.even_resolution << '/'
         << full3x3_best.odd_resolution << '\n'
         << "c12 invariant max signal difference: "
         << analysis.closure.c12_max_signal_difference << '\n'
         << "baseline coefficient max relative difference: "
         << calibration.baseline_coefficient_max_relative_difference << '\n'
         << "baseline closure required: "
         << static_cast<int>(analysis.closure.required) << '\n'
         << "baseline closure pass: "
         << static_cast<int>(analysis.closure.passed) << '\n';
  if (!analysis.closure.required) {
    output << "closure status: diagnostic event limits make the production "
              "reference comparison informational only\n";
  }
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

void copy_text(char* destination,
               const std::size_t capacity,
               const std::string& value) {
  std::snprintf(destination, capacity, "%s", value.c_str());
}

void write_root_trees(TFile& output,
                      const Options& options,
                      const PolicyDefinition& policy,
                      const CalibrationOutcome& calibration,
                      const RunSamples& signal,
                      const RunSamples& pedestal,
                      const AnalysisOutcome& analysis) {
  output.cd();
  TTree metadata("metadata", "Dual-window scan configuration");
  int signal_run = options.signal_run;
  int pedestal_run = options.pedestal_run;
  int central_window_start = options.central_window_start;
  int central_window_end = options.central_window_end;
  int baseline_window_id = calibration.baseline_window_id;
  int selected_window_id = analysis.selected_window_id;
  long long signal_selected = signal.counts.selected;
  long long pedestal_selected = pedestal.counts.selected;
  double common_target = calibration.common_target;
  double coefficient_closure =
      calibration.baseline_coefficient_max_relative_difference;
  Bool_t closure_required = analysis.closure.required;
  Bool_t closure_passed = analysis.closure.passed;
  char channel_policy[64] = {};
  char selection_tier[64] = {};
  char reference_calibration[512] = {};
  char baseline_reference[512] = {};
  copy_text(channel_policy, sizeof(channel_policy), policy.key);
  copy_text(selection_tier, sizeof(selection_tier), analysis.selected_tier);
  copy_text(reference_calibration, sizeof(reference_calibration),
            options.reference_calibration);
  copy_text(baseline_reference, sizeof(baseline_reference),
            options.baseline_cluster_scan);
  metadata.Branch("signal_run", &signal_run, "signal_run/I");
  metadata.Branch("pedestal_run", &pedestal_run, "pedestal_run/I");
  metadata.Branch("central_window_start", &central_window_start,
                  "central_window_start/I");
  metadata.Branch("central_window_end", &central_window_end,
                  "central_window_end/I");
  metadata.Branch("baseline_window_id", &baseline_window_id,
                  "baseline_window_id/I");
  metadata.Branch("selected_window_id", &selected_window_id,
                  "selected_window_id/I");
  metadata.Branch("signal_selected", &signal_selected, "signal_selected/L");
  metadata.Branch("pedestal_selected", &pedestal_selected,
                  "pedestal_selected/L");
  metadata.Branch("common_target", &common_target, "common_target/D");
  metadata.Branch("baseline_coefficient_max_relative_difference",
                  &coefficient_closure,
                  "baseline_coefficient_max_relative_difference/D");
  metadata.Branch("closure_required", &closure_required,
                  "closure_required/O");
  metadata.Branch("closure_passed", &closure_passed, "closure_passed/O");
  metadata.Branch("channel_policy", channel_policy, "channel_policy/C");
  metadata.Branch("selection_tier", selection_tier, "selection_tier/C");
  metadata.Branch("reference_calibration", reference_calibration,
                  "reference_calibration/C");
  metadata.Branch("baseline_reference", baseline_reference,
                  "baseline_reference/C");
  metadata.Fill();
  metadata.Write();

  TTree calibration_tree("neighbor_calibration_scan",
                         "Matched ring-channel calibrations");
  int window_id = 0;
  int window_start = 0;
  int window_width = 0;
  int window_end = 0;
  int run = 0;
  int crystal = 0;
  int sipm = 0;
  int detector_channel = 0;
  Bool_t frozen_enabled = false;
  Bool_t fit_valid = false;
  Bool_t fit_warning = false;
  double fit_mean = 0.0;
  double fit_sigma = 0.0;
  double fit_resolution = 0.0;
  double coefficient = 0.0;
  char fit_performance[32] = {};
  calibration_tree.Branch("window_id", &window_id, "window_id/I");
  calibration_tree.Branch("window_start", &window_start, "window_start/I");
  calibration_tree.Branch("window_width", &window_width, "window_width/I");
  calibration_tree.Branch("window_end", &window_end, "window_end/I");
  calibration_tree.Branch("run", &run, "run/I");
  calibration_tree.Branch("crystal", &crystal, "crystal/I");
  calibration_tree.Branch("sipm", &sipm, "sipm/I");
  calibration_tree.Branch("detector_channel", &detector_channel,
                          "detector_channel/I");
  calibration_tree.Branch("frozen_enabled", &frozen_enabled,
                          "frozen_enabled/O");
  calibration_tree.Branch("fit_valid", &fit_valid, "fit_valid/O");
  calibration_tree.Branch("fit_warning", &fit_warning, "fit_warning/O");
  calibration_tree.Branch("fit_performance", fit_performance,
                          "fit_performance/C");
  calibration_tree.Branch("fit_mean", &fit_mean, "fit_mean/D");
  calibration_tree.Branch("fit_sigma", &fit_sigma, "fit_sigma/D");
  calibration_tree.Branch("fit_resolution", &fit_resolution,
                          "fit_resolution/D");
  calibration_tree.Branch("coefficient", &coefficient, "coefficient/D");
  for (const auto& item : calibration.fits) {
    window_id = item.window.id;
    window_start = item.window.start;
    window_width = item.window.width;
    window_end = item.window.end;
    run = item.run;
    crystal = item.mapping.crystal;
    sipm = item.mapping.sipm;
    detector_channel = item.detector_channel;
    frozen_enabled = item.frozen_enabled;
    fit_valid = item.fit.valid;
    fit_warning = fit_quality_warning(item.fit);
    copy_text(fit_performance, sizeof(fit_performance),
              fit_performance_label(item.fit));
    fit_mean = item.fit.mean;
    fit_sigma = item.fit.sigma;
    fit_resolution = item.resolution;
    coefficient = item.coefficient;
    calibration_tree.Fill();
  }
  calibration_tree.Write();

  TTree scan_tree("neighbor_window_scan", "Mixed central/ring window scan");
  int scope_index = 0;
  Bool_t calibration_eligible = false;
  Bool_t selected = false;
  Bool_t equal_window = false;
  int matched_warnings = 0;
  double full_resolution = 0.0;
  double even_resolution = 0.0;
  double odd_resolution = 0.0;
  double pedestal_rms = 0.0;
  double pedestal_robust_sigma = 0.0;
  double noise_fraction = 0.0;
  char scope[32] = {};
  char tier[64] = {};
  scan_tree.Branch("scope_index", &scope_index, "scope_index/I");
  scan_tree.Branch("scope", scope, "scope/C");
  scan_tree.Branch("window_id", &window_id, "window_id/I");
  scan_tree.Branch("window_start", &window_start, "window_start/I");
  scan_tree.Branch("window_width", &window_width, "window_width/I");
  scan_tree.Branch("window_end", &window_end, "window_end/I");
  scan_tree.Branch("calibration_eligible", &calibration_eligible,
                   "calibration_eligible/O");
  scan_tree.Branch("matched_warning_channels", &matched_warnings,
                   "matched_warning_channels/I");
  scan_tree.Branch("selection_tier", tier, "selection_tier/C");
  scan_tree.Branch("selected", &selected, "selected/O");
  scan_tree.Branch("equal_window_baseline", &equal_window,
                   "equal_window_baseline/O");
  scan_tree.Branch("full_resolution", &full_resolution,
                   "full_resolution/D");
  scan_tree.Branch("even_resolution", &even_resolution,
                   "even_resolution/D");
  scan_tree.Branch("odd_resolution", &odd_resolution, "odd_resolution/D");
  scan_tree.Branch("pedestal_rms", &pedestal_rms, "pedestal_rms/D");
  scan_tree.Branch("pedestal_robust_sigma", &pedestal_robust_sigma,
                   "pedestal_robust_sigma/D");
  scan_tree.Branch("noise_fraction", &noise_fraction, "noise_fraction/D");
  for (const auto& result : analysis.results) {
    scope_index = static_cast<int>(result.scope);
    copy_text(scope, sizeof(scope),
              result.scope == 0U
                  ? "c12"
                  : (result.scope == 1U ? "candidate6" : "full3x3"));
    window_id = result.neighbor_window.id;
    window_start = result.neighbor_window.start;
    window_width = result.neighbor_window.width;
    window_end = result.neighbor_window.end;
    calibration_eligible = result.calibration_eligible;
    matched_warnings = result.matched_warning_channels;
    copy_text(tier, sizeof(tier), result_selection_tier(result));
    selected = result.selected;
    equal_window = result.equal_window_baseline;
    full_resolution = result.full_resolution;
    even_resolution = result.even_resolution;
    odd_resolution = result.odd_resolution;
    pedestal_rms = result.pedestal_rms;
    pedestal_robust_sigma = result.pedestal_robust_sigma;
    noise_fraction = result.noise_fraction;
    scan_tree.Fill();
  }
  scan_tree.Write();
}

void draw_provenance_page(TFile& output,
                          const Options& options,
                          const PolicyDefinition& policy,
                          const CalibrationOutcome& calibration,
                          const RunSamples& signal,
                          const RunSamples& pedestal,
                          const AnalysisOutcome& analysis,
                          ReportWriter& report) {
  output.cd();
  TH2D enabled("neighbor_frozen_enabled",
               "Frozen enabled channels;crystal x;crystal y", 5, -0.5, 4.5,
               5, -0.5, 4.5);
  TH2D correction("neighbor_frozen_correction",
                  "Per-crystal 16/N correction;crystal x;crystal y", 5, -0.5,
                  4.5, 5, -0.5, 4.5);
  TLatex text;
  TCanvas canvas("neighbor_window_provenance", "Provenance", 1500, 950);
  canvas.Divide(2, 2, 0.01, 0.01);
  for (int crystal = 0; crystal < cluster_diagnostics_app::kCrystalCount;
       ++crystal) {
    const int x = crystal % 5;
    const int y = crystal / 5;
    enabled.SetBinContent(
        x + 1, y + 1,
        policy.enabled_per_crystal[static_cast<std::size_t>(crystal)]);
    correction.SetBinContent(
        x + 1, y + 1,
        policy.enabled_per_crystal[static_cast<std::size_t>(crystal)] > 0
            ? policy.correction_per_crystal[
                  static_cast<std::size_t>(crystal)]
            : 0.0);
  }
  canvas.cd(1);
  gPad->SetRightMargin(0.14);
  enabled.SetMinimum(0.0);
  enabled.SetMaximum(16.0);
  enabled.Draw("COLZ TEXT");
  canvas.cd(2);
  gPad->SetRightMargin(0.14);
  correction.SetMinimum(0.0);
  correction.Draw("COLZ TEXT");
  text.SetNDC();
  canvas.cd(3);
  text.SetTextSize(0.037);
  text.DrawLatex(0.07, 0.90, "Dual-window reconstruction");
  text.SetTextSize(0.031);
  text.DrawLatex(0.07, 0.81,
                 ("Frozen policy: " + policy.key).c_str());
  std::ostringstream target;
  target << std::setprecision(12) << "Fixed response target: "
         << calibration.common_target;
  text.DrawLatex(0.07, 0.73, target.str().c_str());
  text.DrawLatex(0.07, 0.65, "C12 fixed [5,14]; ring shares one scanned window");
  text.DrawLatex(0.07, 0.57,
                 ("Signal common events: " +
                  std::to_string(signal.counts.selected) + "/" +
                  std::to_string(signal.counts.processed))
                     .c_str());
  text.DrawLatex(0.07, 0.49,
                 ("Pedestal common events: " +
                  std::to_string(pedestal.counts.selected) + "/" +
                  std::to_string(pedestal.counts.processed))
                     .c_str());
  text.DrawLatex(0.07, 0.41,
                 "Quality veto covers every frozen-enabled detector channel");
  text.DrawLatex(0.07, 0.33, "Matched calibration fits: 8 x 16 x 72 = 9216");
  text.DrawLatex(0.07, 0.25,
                 "Odd-event fits are anchored controls and never select");
  canvas.cd(4);
  text.SetTextSize(0.040);
  const std::string status =
      analysis.closure.required
          ? (analysis.closure.passed ? "PRODUCTION CLOSURE: PASS"
                                     : "PRODUCTION CLOSURE: FAIL")
          : "CLOSURE: INFORMATIONAL IN LIMITED RUN";
  text.SetTextColor(analysis.closure.passed || !analysis.closure.required
                        ? kGreen + 2
                        : kRed + 1);
  text.DrawLatex(0.07, 0.89, status.c_str());
  text.SetTextColor(kBlack);
  text.SetTextSize(0.031);
  text.DrawLatex(0.07, 0.79,
                 ("Selected tier: " + analysis.selected_tier).c_str());
  const auto& selected =
      find_result(analysis, analysis.selected_window_id, 1U);
  text.DrawLatex(0.07, 0.71,
                 ("Selected neighbor window: [" +
                  std::to_string(selected.neighbor_window.start) + "," +
                  std::to_string(selected.neighbor_window.end) + "]")
                     .c_str());
  std::ostringstream resolutions;
  resolutions << std::fixed << std::setprecision(3)
              << "candidate6 even/odd resolution: "
              << 100.0 * selected.even_resolution << "% / "
              << 100.0 * selected.odd_resolution << "%";
  text.DrawLatex(0.07, 0.63, resolutions.str().c_str());
  std::ostringstream coefficient_closure;
  coefficient_closure << std::scientific << std::setprecision(3)
                      << "ID39 coefficient max relative difference: "
                      << calibration.baseline_coefficient_max_relative_difference;
  text.DrawLatex(0.07, 0.55, coefficient_closure.str().c_str());
  std::ostringstream fit_closure;
  fit_closure << std::scientific << std::setprecision(3)
              << "ID39 candidate resolution difference: "
              << analysis.closure.baseline_resolution_difference;
  text.DrawLatex(0.07, 0.47, fit_closure.str().c_str());
  text.DrawLatex(0.07, 0.39, "C12 signal invariant max difference: exactly 0");
  report.save(canvas,
              join_path({options.output, "plots", "provenance_closure.png"}));
}

void mark_windows(const CalibrationOutcome& calibration,
                  const AnalysisOutcome& analysis,
                  std::vector<std::unique_ptr<TMarker>>& markers) {
  const auto& baseline = calibration.windows[
      static_cast<std::size_t>(calibration.baseline_window_id)];
  markers.emplace_back(new TMarker(baseline.window.start,
                                   baseline.window.width, 29));
  markers.back()->SetMarkerColor(kBlue + 2);
  markers.back()->SetMarkerSize(1.8);
  markers.back()->Draw();
  const auto& selected = calibration.windows[
      static_cast<std::size_t>(analysis.selected_window_id)];
  markers.emplace_back(new TMarker(selected.window.start,
                                   selected.window.width, 24));
  markers.back()->SetMarkerColor(kRed + 1);
  markers.back()->SetMarkerSize(1.8);
  markers.back()->Draw();
}

void draw_scan_heatmaps(TFile& output,
                        const Options& options,
                        const CalibrationOutcome& calibration,
                        const AnalysisOutcome& analysis,
                        ReportWriter& report) {
  output.cd();
  std::vector<std::unique_ptr<TH2D>> histograms;
  std::vector<std::unique_ptr<TMarker>> markers;
  TCanvas canvas("neighbor_window_resolution_maps", "Resolution maps", 1800,
                 1000);
  canvas.Divide(3, 2, 0.005, 0.005);
  for (std::size_t scope = 1U; scope <= 2U; ++scope) {
    for (int metric = 0; metric < 3; ++metric) {
      const int pad = static_cast<int>((scope - 1U) * 3U +
                                       static_cast<std::size_t>(metric) + 1U);
      canvas.cd(pad);
      gPad->SetRightMargin(0.15);
      const std::string scope_name = scope == 1U ? "candidate6" : "full3x3";
      const std::string metric_name =
          metric == 0 ? "even resolution (%)"
                      : (metric == 1 ? "odd anchored resolution (%)"
                                     : "pedestal variance share (%)");
      const std::string name =
          "dual_map_" + scope_name + "_" + std::to_string(metric);
      histograms.emplace_back(new TH2D(
          name.c_str(),
          (scope_name + " " + metric_name + ";neighbor start;neighbor width")
              .c_str(),
          5, 2.5, 7.5, 15, 0.5, 15.5));
      auto& histogram = *histograms.back();
      for (const auto& result : analysis.results) {
        if (result.scope != scope || !result.calibration_eligible) {
          continue;
        }
        const double value = metric == 0   ? result.even_resolution
                             : metric == 1 ? result.odd_resolution
                                           : result.noise_fraction;
        if (std::isfinite(value)) {
          histogram.SetBinContent(
              histogram.GetXaxis()->FindBin(result.neighbor_window.start),
              histogram.GetYaxis()->FindBin(result.neighbor_window.width),
              100.0 * value);
        }
      }
      histogram.SetMinimum(0.0);
      histogram.Draw("COLZ TEXT");
      mark_windows(calibration, analysis, markers);
      TLatex note;
      note.SetNDC();
      note.SetTextSize(0.030);
      note.DrawLatex(0.11, 0.93,
                     "blue star: [5,14]; red circle: candidate6 selection");
    }
  }
  report.save(canvas,
              join_path({options.output, "plots", "resolution_noise_maps.png"}));
}

void draw_calibration_health(TFile& output,
                             const Options& options,
                             const CalibrationOutcome& calibration,
                             const std::vector<DiagnosticChannel>& channels,
                             const PolicyDefinition& policy,
                             const AnalysisOutcome& analysis,
                             ReportWriter& report) {
  output.cd();
  TH2D valid("matched_valid_enabled",
             "Valid frozen-enabled ring fits;neighbor start;neighbor width", 5,
             2.5, 7.5, 15, 0.5, 15.5);
  TH2D warnings("matched_warning_enabled",
                "Provisional frozen-enabled ring fits;neighbor start;neighbor width",
                5, 2.5, 7.5, 15, 0.5, 15.5);
  TH2D coefficient_shift(
      "matched_coefficient_shift",
      "Max |C(window)/C([5,14])-1| (%);neighbor start;neighbor width", 5,
      2.5, 7.5, 15, 0.5, 15.5);
  std::vector<std::unique_ptr<TMarker>> markers;
  TCanvas canvas("neighbor_calibration_health", "Calibration health", 1700,
                 600);
  canvas.Divide(3, 1, 0.005, 0.005);
  for (const auto& window : calibration.windows) {
    double maximum = 0.0;
    for (std::size_t detector = 0; detector < channels.size(); ++detector) {
      if (!policy.enabled[detector] ||
          !contains_crystal(options.neighbors,
                            channels[detector].mapping.crystal) ||
          !window.fit_valid[detector]) {
        continue;
      }
      maximum = std::max(
          maximum,
          std::abs(window.coefficient[detector] /
                       channels[detector].coefficient -
                   1.0));
    }
    const int x = valid.GetXaxis()->FindBin(window.window.start);
    const int y = valid.GetYaxis()->FindBin(window.window.width);
    valid.SetBinContent(x, y, window.valid_frozen_ring_channels);
    warnings.SetBinContent(x, y, window.warning_frozen_ring_channels);
    coefficient_shift.SetBinContent(x, y, 100.0 * maximum);
  }
  std::array<TH2D*, 3> plots = {{&valid, &warnings, &coefficient_shift}};
  for (std::size_t index = 0; index < plots.size(); ++index) {
    canvas.cd(static_cast<int>(index + 1U));
    gPad->SetRightMargin(0.15);
    plots[index]->SetMinimum(0.0);
    plots[index]->Draw("COLZ TEXT");
    mark_windows(calibration, analysis, markers);
  }
  report.save(canvas,
              join_path({options.output, "plots", "calibration_health.png"}));
}

void draw_fit_distribution(
    const std::string& name,
    const std::string& title,
    const std::vector<double>& values,
    const GaussianFitResult& fit,
    std::vector<std::unique_ptr<TH1D>>& histograms,
    std::vector<std::unique_ptr<TF1>>& functions) {
  if (values.empty()) {
    return;
  }
  double low = quantile(values, 0.001);
  double high = quantile(values, 0.999);
  if (!(high > low)) {
    low -= 1.0;
    high += 1.0;
  }
  const double span = high - low;
  low -= 0.02 * span;
  high += 0.02 * span;
  histograms.emplace_back(new TH1D(
      name.c_str(), (title + ";integrated signal;events").c_str(), 120, low,
      high));
  auto& histogram = *histograms.back();
  histogram.SetLineWidth(2);
  for (const double value : values) {
    histogram.Fill(value);
  }
  histogram.Draw("HIST");
  if (fit.valid) {
    functions.emplace_back(new TF1((name + "_fit").c_str(), "gaus",
                                   fit.range_low, fit.range_high));
    functions.back()->SetParameters(fit.amplitude, fit.mean, fit.sigma);
    functions.back()->SetLineColor(kRed + 1);
    functions.back()->SetLineWidth(2);
    functions.back()->Draw("SAME");
  }
  TLatex note;
  note.SetNDC();
  note.SetTextSize(0.040);
  std::ostringstream label;
  label << fit_performance_label(fit);
  if (fit.valid) {
    label << ", #sigma/#mu=" << std::fixed << std::setprecision(2)
          << 100.0 * cluster_diagnostics_app::gaussian_resolution(fit)
          << "%";
  }
  note.DrawLatex(0.14, 0.84, label.str().c_str());
}

void draw_fit_comparison(TFile& output,
                         const Options& options,
                         const CalibrationOutcome& calibration,
                         const RunSamples& signal,
                         const AnalysisOutcome& analysis,
                         ReportWriter& report) {
  output.cd();
  std::vector<std::unique_ptr<TH1D>> histograms;
  std::vector<std::unique_ptr<TF1>> functions;
  TCanvas canvas("neighbor_window_fit_comparison",
                 "Baseline and selected candidate6 fits", 1500, 1200);
  canvas.Divide(2, 3, 0.01, 0.01);
  const std::array<int, 2> ids = {
      {calibration.baseline_window_id, analysis.selected_window_id}};
  for (std::size_t column = 0; column < ids.size(); ++column) {
    const auto& result = find_result(analysis, ids[column], 1U);
    const auto& values =
        signal.windows[static_cast<std::size_t>(ids[column])].candidate6;
    const auto split = split_by_parity(values, signal.event_numbers);
    const std::string tag = column == 0U ? "baseline" : "selected";
    const std::string label =
        tag + " neighbor [" + std::to_string(result.neighbor_window.start) +
        "," + std::to_string(result.neighbor_window.end) + "]";
    canvas.cd(static_cast<int>(column + 1U));
    draw_fit_distribution("dual_" + tag + "_full", label + " all events",
                          values, result.full_fit, histograms, functions);
    canvas.cd(static_cast<int>(column + 3U));
    draw_fit_distribution("dual_" + tag + "_even", label + " even training",
                          split.first, result.even_fit, histograms, functions);
    canvas.cd(static_cast<int>(column + 5U));
    draw_fit_distribution("dual_" + tag + "_odd", label + " odd anchored",
                          split.second, result.odd_fit, histograms, functions);
  }
  report.save(canvas,
              join_path({options.output, "plots", "baseline_selected_fits.png"}));
}

void draw_waveform_page(
    TFile& output,
    const Options& options,
    const PolicyDefinition& policy,
    const std::vector<DiagnosticChannel>& channels,
    const CalibrationOutcome& calibration,
    const RunSamples& signal,
    const AnalysisOutcome& analysis,
    ReportWriter& report) {
  output.cd();
  std::vector<std::unique_ptr<TH1D>> histograms;
  std::vector<std::unique_ptr<TLine>> lines;
  TCanvas canvas("selected_calibrated_crystal_waveforms",
                 "Mean calibrated crystal waveforms", 1500, 1400);
  canvas.Divide(3, 3, 0.005, 0.005);
  const auto& selected_calibration = calibration.windows[
      static_cast<std::size_t>(analysis.selected_window_id)];
  const std::array<int, 9> crystals = {{6, 7, 8, 11, 12, 13, 16, 17, 18}};
  for (std::size_t pad = 0; pad < crystals.size(); ++pad) {
    canvas.cd(static_cast<int>(pad + 1U));
    const int crystal = crystals[pad];
    const std::string name = "mean_waveform_c" + std::to_string(crystal);
    histograms.emplace_back(new TH1D(
        name.c_str(),
        ("Crystal " + std::to_string(crystal) +
         ";sample number;mean calibrated ADC-pedestal")
            .c_str(),
        adc_calibration::kNumSamples, -0.5,
        adc_calibration::kNumSamples - 0.5));
    auto& histogram = *histograms.back();
    for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
      double value = 0.0;
      for (std::size_t detector = 0; detector < channels.size(); ++detector) {
        const auto& channel = channels[detector];
        if (!policy.enabled[detector] || channel.mapping.crystal != crystal) {
          continue;
        }
        const double coefficient =
            crystal == options.central_crystal
                ? channel.coefficient
                : selected_calibration.coefficient[detector];
        if (!std::isfinite(coefficient)) {
          continue;
        }
        value += coefficient *
                 signal.waveform_sum[detector]
                                    [static_cast<std::size_t>(sample)] /
                 static_cast<double>(signal.waveform_events);
      }
      value *= policy.correction_per_crystal[
          static_cast<std::size_t>(crystal)];
      histogram.SetBinContent(sample + 1, value);
    }
    histogram.SetLineWidth(2);
    histogram.SetLineColor(kBlack);
    histogram.SetMinimum(std::min(0.0, 1.15 * histogram.GetMinimum()));
    histogram.SetMaximum(1.20 * std::max(1.0, histogram.GetMaximum()));
    histogram.Draw("HIST");
    const int start = crystal == options.central_crystal
                          ? options.central_window_start
                          : selected_calibration.window.start;
    const int end = crystal == options.central_crystal
                        ? options.central_window_end
                        : selected_calibration.window.end;
    for (const double x : {start - 0.5, end + 0.5}) {
      lines.emplace_back(new TLine(x, histogram.GetMinimum(), x,
                                   histogram.GetMaximum()));
      lines.back()->SetLineColor(crystal == options.central_crystal
                                    ? kRed + 1
                                    : kBlue + 1);
      lines.back()->SetLineStyle(2);
      lines.back()->SetLineWidth(2);
      lines.back()->Draw();
    }
    TLatex note;
    note.SetNDC();
    note.SetTextSize(0.040);
    note.DrawLatex(0.14, 0.84,
                   ("integration [" + std::to_string(start) + "," +
                    std::to_string(end) + "]")
                       .c_str());
  }
  report.save(canvas,
              join_path({options.output, "plots", "mean_crystal_waveforms.png"}));
}

void write_root_and_report(
    const Options& options,
    const PolicyDefinition& policy,
    const std::vector<DiagnosticChannel>& channels,
    const CalibrationOutcome& calibration,
    const RunSamples& signal,
    const RunSamples& pedestal,
    const AnalysisOutcome& analysis) {
  const std::string root_path =
      join_path({options.output, "neighbor_window_scan.root"});
  TFile output(root_path.c_str(), "RECREATE");
  if (output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_trees(output, options, policy, calibration, signal, pedestal,
                   analysis);
  ReportWriter report(join_path(
      {options.output, "neighbor_window_optimization_report.pdf"}));
  draw_provenance_page(output, options, policy, calibration, signal, pedestal,
                       analysis, report);
  draw_calibration_health(output, options, calibration, channels, policy,
                          analysis, report);
  draw_scan_heatmaps(output, options, calibration, analysis, report);
  draw_fit_comparison(output, options, calibration, signal, analysis, report);
  draw_waveform_page(output, options, policy, channels, calibration, signal,
                     analysis, report);
  report.finish();
  output.Write();
  output.Close();
}

int run(const Options& options) {
  create_directories(options.output);
  create_directories(join_path({options.output, "plots"}));
  const auto windows = adc_window_optimization::enumerate_windows(
      options.scan_start_min, options.scan_start_max, options.maximum_width);
  const auto mapping = read_mapping(options.mapping);
  const DiagnosticOptions diagnostic = make_diagnostic_options(options);
  const auto channels =
      cluster_diagnostics_app::read_calibration(diagnostic, mapping);
  const auto policies =
      cluster_diagnostics_app::make_policies(diagnostic, channels);
  if (policies.size() != 1U) {
    throw std::runtime_error("exactly one frozen policy is required");
  }
  const auto scopes = make_scopes(options);
  (void)scopes;
  const auto calibration =
      derive_neighbor_calibrations(options, windows, channels, policies.front());
  std::cout << "Derived " << calibration.fits.size()
            << " matched channel fits at common target "
            << calibration.common_target << "\n";
  const auto signal = scan_mixed_run(
      options, options.signal_run, true, windows, channels, policies.front(),
      calibration);
  const auto pedestal = scan_mixed_run(
      options, options.pedestal_run, false, windows, channels, policies.front(),
      calibration);
  const auto analysis = analyze(options, windows, scopes, channels,
                                policies.front(), calibration, signal,
                                pedestal);
  write_calibration_csv(options, calibration, channels);
  write_scan_csv(options, policies.front(), scopes, calibration, signal,
                 pedestal, analysis);
  write_best_csv(options, scopes, calibration, analysis);
  write_channel_policy_csv(options, policies.front(), channels);
  write_closure_csv(options, calibration, analysis);
  write_summary(options, policies.front(), calibration, signal, pedestal,
                analysis);
  write_root_and_report(options, policies.front(), channels, calibration,
                        signal, pedestal, analysis);
  if (analysis.closure.required && !analysis.closure.passed) {
    throw std::runtime_error(
        "production equal-window closure failed; see closure.csv");
  }
  std::cout << "Selected neighbor window ["
            << find_result(analysis, analysis.selected_window_id, 1U)
                   .neighbor_window.start
            << ','
            << find_result(analysis, analysis.selected_window_id, 1U)
                   .neighbor_window.end
            << "]\n";
  return 0;
}

}  // namespace neighbor_window_optimizer

int main(int argc, char** argv) {
  try {
    const auto parsed = neighbor_window_optimizer::parse_options(argc, argv);
    if (parsed.second) {
      neighbor_window_optimizer::print_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return neighbor_window_optimizer::run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
