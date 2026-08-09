/*
 * Exploratory common-window study for low-energy cluster reconstruction.
 * With one frozen channel mask it scans 72 ADC windows for signal and pedestal
 * runs, compares final and within-crystal coefficient modes across four
 * cluster scopes, and selects the final/candidate6 window on even-event
 * Gaussian resolution; odd events are an anchored holdout, not a selector.
 * Inputs: mapping/calibration CSVs and signal/pedestal ROOT event trees.
 * Outputs: scan/best-window/channel-policy CSVs, cluster_window_scan.root, and
 * a PDF/PNG report under --output.  Recommendations are study products.
 * Build/run: `make build/optimize_cluster_window`;
 * `./build/optimize_cluster_window --help`.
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

namespace cluster_window_optimizer {

using adc_window_optimization::Window;
using cluster_diagnostics_app::DiagnosticChannel;
using cluster_diagnostics_app::DiagnosticOptions;
using cluster_diagnostics_app::PolicyDefinition;
using cluster_diagnostics_app::RunSelectionCounts;

constexpr std::size_t kModeCount = 2U;
constexpr std::size_t kScopeCount = 4U;

enum class ChannelPolicy { valid, strict };

struct ScanOptions {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string calibration =
      "outputs/adc_s3_s16_gaussian/channel_calibration.csv";
  std::string detailed_calibration =
      "outputs/adc_s3_s16_gaussian/calibration.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output = "outputs/run411_cluster_window_scan";
  std::string tree = "events";
  int signal_run = 411;
  int pedestal_run = 430;
  int central_crystal = 12;
  std::vector<int> neighbors = {6, 7, 8, 11, 13, 16, 17, 18};
  int scan_start_min = 3;
  int scan_start_max = 7;
  int maximum_width = 15;
  int pedestal_samples = 3;
  double fit_window_sigma = 2.0;
  ChannelPolicy channel_policy = ChannelPolicy::valid;
  double strict_resolution = 0.15;
  long long max_events = -1;
  bool output_explicit = false;
};

struct ScopeDefinition {
  std::string key;
  std::string label;
  std::vector<int> crystals;
};

struct SeriesSamples {
  std::vector<double> signal;
  std::vector<double> pedestal;
};

using ScopeSamples = std::array<SeriesSamples, kScopeCount>;

struct WindowSamples {
  std::array<ScopeSamples, kModeCount> mode;
};

struct ScanSamples {
  std::vector<WindowSamples> windows;
  std::vector<std::uint32_t> signal_event_numbers;
  RunSelectionCounts signal_counts;
  RunSelectionCounts pedestal_counts;
  long long signal_total_entries = 0;
  long long pedestal_total_entries = 0;
};

struct WindowResult {
  Window window;
  std::size_t mode = 0U;
  std::size_t scope = 0U;
  GaussianFitResult full_fit;
  GaussianFitResult even_fit;
  GaussianFitResult odd_fit;
  double full_resolution = std::numeric_limits<double>::quiet_NaN();
  double even_resolution = std::numeric_limits<double>::quiet_NaN();
  double odd_resolution = std::numeric_limits<double>::quiet_NaN();
  double pedestal_mean = std::numeric_limits<double>::quiet_NaN();
  double pedestal_rms = std::numeric_limits<double>::quiet_NaN();
  double pedestal_robust_sigma = std::numeric_limits<double>::quiet_NaN();
  double noise_fraction = std::numeric_limits<double>::quiet_NaN();
  double odd_even_mean_shift = std::numeric_limits<double>::quiet_NaN();
  double odd_even_resolution_shift =
      std::numeric_limits<double>::quiet_NaN();
  bool current_window = false;
  bool series_best = false;
  bool primary_best = false;
};

struct ScanOutcome {
  std::vector<WindowResult> results;
  int current_window_id = -1;
  int primary_window_id = -1;
  bool primary_used_recommended_fit = false;
};

const char* policy_name(const ChannelPolicy policy) {
  return policy == ChannelPolicy::valid ? "valid" : "strict";
}

const char* mode_name(const std::size_t mode) {
  if (mode == 0U) {
    return "final";
  }
  if (mode == 1U) {
    return "local";
  }
  throw std::logic_error("invalid coefficient-mode index");
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --mapping FILE              Detector mapping CSV\n"
      << "  --calibration FILE          Compact channel calibration CSV\n"
      << "  --detailed-calibration FILE Detailed CSV with local coefficients\n"
      << "  --input-template PATH       printf-style ROOT input path\n"
      << "  --output DIR                Dedicated scan output directory\n"
      << "  --tree NAME                 Input TTree (default: events)\n"
      << "  --signal-run N              Beam run (default: 411)\n"
      << "  --pedestal-run N            Pedestal run (default: 430)\n"
      << "  --central-crystal N         Central crystal (default: 12)\n"
      << "  --neighbors LIST            Eight comma-separated neighbors\n"
      << "  --scan-start-min N          Lowest first sample (default: 3)\n"
      << "  --scan-start-max N          Highest first sample (default: 7)\n"
      << "  --max-width N               Maximum width (default: 15)\n"
      << "  --pedestal-samples N        Mean of ADC samples [0,N-1]\n"
      << "  --fit-window-sigma X        Gaussian half-range in sigma\n"
      << "  --channel-policy MODE       valid or strict (default: valid)\n"
      << "  --strict-resolution X       Strict channel resolution limit\n"
      << "  --max-events N              Maximum events per run; -1 means all\n"
      << "  --help                      Show this help\n\n"
      << "Both final and within-crystal local coefficients are scanned with "
         "the same frozen channel mask.\n";
}

std::pair<ScanOptions, bool> parse_options(const int argc, char** argv) {
  ScanOptions options;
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
        throw std::runtime_error(
            "--channel-policy must be valid, strict, or recommended");
      }
    } else if (argument == "--strict-resolution") {
      options.strict_resolution =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.max_events = std::stoll(require_value(argc, argv, index));
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }

  if (options.signal_run < 0 || options.pedestal_run < 0) {
    throw std::runtime_error("run numbers must be non-negative");
  }
  if (options.central_crystal < 0 ||
      options.central_crystal >= cluster_diagnostics_app::kCrystalCount) {
    throw std::runtime_error("--central-crystal must be between 0 and 24");
  }
  energy_reconstruction::validate_crystal_list(
      options.neighbors, cluster_diagnostics_app::kCrystalCount);
  if (options.neighbors.size() != cluster_diagnostics::kNeighborCount ||
      std::find(options.neighbors.begin(), options.neighbors.end(),
                options.central_crystal) != options.neighbors.end()) {
    throw std::runtime_error(
        "--neighbors must contain eight unique crystals excluding the center");
  }
  const auto windows = adc_window_optimization::enumerate_windows(
      options.scan_start_min, options.scan_start_max, options.maximum_width);
  if (windows.size() != 72U) {
    throw std::runtime_error(
        "scan bounds must enumerate the required 72 integration windows");
  }
  adc_calibration::validate_pedestal_samples(options.pedestal_samples,
                                              options.scan_start_min);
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
                     "_cluster_window_scan" +
                     (options.max_events >= 0 ? "_smoke" : "");
  }
  return {options, help};
}

DiagnosticOptions make_diagnostic_options(const ScanOptions& options) {
  DiagnosticOptions result;
  result.mapping = options.mapping;
  result.calibration = options.calibration;
  result.detailed_calibration = options.detailed_calibration;
  result.input_template = options.input_template;
  result.output = options.output;
  result.tree = options.tree;
  result.signal_run = options.signal_run;
  result.pedestal_run = options.pedestal_run;
  result.central_crystal = options.central_crystal;
  result.neighbors = options.neighbors;
  result.pedestal_samples = options.pedestal_samples;
  result.fit_window_sigma = options.fit_window_sigma;
  result.strict_resolution = options.strict_resolution;
  result.max_events = options.max_events;
  result.run_valid_policy = options.channel_policy == ChannelPolicy::valid;
  result.run_strict_policy = options.channel_policy == ChannelPolicy::strict;
  return result;
}

std::vector<ScopeDefinition> make_scopes(
    const ScanOptions& options, const PolicyDefinition& policy) {
  const std::vector<int> candidate = {12, 7, 8, 11, 16, 18};
  if (options.central_crystal != 12) {
    throw std::runtime_error(
        "candidate6 is defined for the Run 411 center at crystal 12");
  }
  std::vector<int> full = {options.central_crystal};
  full.insert(full.end(), options.neighbors.begin(), options.neighbors.end());
  for (const int crystal : candidate) {
    if (std::find(full.begin(), full.end(), crystal) == full.end()) {
      throw std::runtime_error(
          "candidate6 must be contained in the configured 3x3 cluster");
    }
  }
  return {{"c12", "Crystal 12", {12}},
          {"candidate6", "Candidate {7,8,11,12,16,18}", candidate},
          {"full3x3", "Full 3x3", full},
          {"all_active", "All active crystals", policy.active_crystals}};
}

std::pair<std::vector<DiagnosticChannel>, std::vector<DiagnosticChannel>>
load_coefficient_sets(const DiagnosticOptions& options,
                      const std::vector<MappingRow>& mapping) {
  auto final_channels =
      cluster_diagnostics_app::read_calibration(options, mapping);
  auto local_channels = final_channels;
  cluster_diagnostics_app::apply_local_coefficients(
      options, mapping, local_channels);
  for (std::size_t index = 0; index < final_channels.size(); ++index) {
    const auto& final_channel = final_channels[index];
    const auto& local_channel = local_channels[index];
    if (final_channel.detector_channel != local_channel.detector_channel ||
        std::tie(final_channel.mapping.crystal, final_channel.mapping.sipm,
                 final_channel.mapping.channel) !=
            std::tie(local_channel.mapping.crystal, local_channel.mapping.sipm,
                     local_channel.mapping.channel)) {
      throw std::runtime_error(
          "internal final/local detector-channel mapping mismatch");
    }
  }
  return {std::move(final_channels), std::move(local_channels)};
}

PolicyDefinition make_frozen_policy(
    const DiagnosticOptions& options,
    const std::vector<DiagnosticChannel>& final_channels,
    const std::vector<DiagnosticChannel>& local_channels) {
  const auto policies =
      cluster_diagnostics_app::make_policies(options, final_channels);
  if (policies.size() != 1U) {
    throw std::runtime_error("exactly one frozen channel policy is required");
  }
  const auto& policy = policies.front();
  for (std::size_t detector = 0; detector < policy.enabled.size(); ++detector) {
    if (!policy.enabled[detector]) {
      continue;
    }
    if (!(final_channels[detector].coefficient > 0.0) ||
        !std::isfinite(final_channels[detector].coefficient) ||
        !(local_channels[detector].coefficient > 0.0) ||
        !std::isfinite(local_channels[detector].coefficient)) {
      throw std::runtime_error(
          "enabled channel lacks a finite positive coefficient in both modes");
    }
  }
  return policy;
}

void reserve_samples(ScanSamples& samples,
                     const std::size_t expected_signal,
                     const std::size_t expected_pedestal) {
  samples.signal_event_numbers.reserve(expected_signal);
  for (auto& window : samples.windows) {
    for (auto& mode : window.mode) {
      for (auto& scope : mode) {
        scope.signal.reserve(expected_signal);
        scope.pedestal.reserve(expected_pedestal);
      }
    }
  }
}

void scan_run(const ScanOptions& options,
              const int run,
              const bool signal_run,
              const std::vector<Window>& windows,
              const std::vector<ScopeDefinition>& scopes,
              const PolicyDefinition& policy,
              const std::vector<DiagnosticChannel>& final_channels,
              const std::vector<DiagnosticChannel>& local_channels,
              ScanSamples& output) {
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
  const std::vector<std::string> enabled_branches = {
      "event_number", "num_samples", "adc", "tot", "hamming", good_branch};
  for (const std::string& branch : enabled_branches) {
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

  const long long total_entries = tree->GetEntries();
  const long long processed_entries =
      options.max_events < 0
          ? total_entries
          : std::min(total_entries, options.max_events);
  if (signal_run) {
    output.signal_total_entries = total_entries;
  } else {
    output.pedestal_total_entries = total_entries;
  }
  auto& counts = signal_run ? output.signal_counts : output.pedestal_counts;

  using SampleArray =
      std::array<double, adc_calibration::kNumSamples>;
  using CrystalSamples =
      std::array<SampleArray, cluster_diagnostics_app::kCrystalCount>;
  for (long long entry = 0; entry < processed_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read entry " +
                               std::to_string(entry) + " from " + input_path);
    }
    ++counts.processed;
    std::array<CrystalSamples, kModeCount> weighted_samples{};
    std::array<std::array<double, cluster_diagnostics_app::kCrystalCount>,
               kModeCount>
        weighted_pedestals{};
    bool bad_channel = false;
    bool has_tot = false;
    bool has_hamming = false;
    bool saturated = false;

    for (std::size_t detector = 0; detector < final_channels.size();
         ++detector) {
      if (!policy.enabled[detector]) {
        continue;
      }
      const auto& channel = final_channels[detector];
      const std::size_t hardware =
          static_cast<std::size_t>(channel.mapping.channel);
      const std::size_t crystal =
          static_cast<std::size_t>(channel.mapping.crystal);
      const std::size_t offset =
          hardware * static_cast<std::size_t>(adc_calibration::kNumSamples);
      bad_channel = bad_channel || !good[hardware];
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || adc[cell] >= kAdcSaturation;
      }
      const double pedestal = adc_calibration::pedestal_mean(
          adc.data() + offset, options.pedestal_samples);
      const std::array<double, kModeCount> coefficients = {
          final_channels[detector].coefficient,
          local_channels[detector].coefficient};
      for (std::size_t mode = 0; mode < kModeCount; ++mode) {
        weighted_pedestals[mode][crystal] += coefficients[mode] * pedestal;
        for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
          weighted_samples[mode][crystal]
                          [static_cast<std::size_t>(sample)] +=
              coefficients[mode] *
              static_cast<double>(adc[offset +
                                      static_cast<std::size_t>(sample)]);
        }
      }
    }

    const bool bad_num_samples =
        num_samples < static_cast<std::uint32_t>(
                          adc_calibration::kNumSamples);
    counts.reject_num_samples += bad_num_samples;
    counts.reject_bad_channel += bad_channel;
    counts.reject_tot += has_tot;
    counts.reject_hamming += has_hamming;
    counts.reject_saturation += saturated;
    if (bad_num_samples || bad_channel || has_tot || has_hamming || saturated) {
      continue;
    }

    ++counts.selected;
    if (signal_run) {
      output.signal_event_numbers.push_back(event_number);
    }
    for (std::size_t mode = 0; mode < kModeCount; ++mode) {
      for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
        SampleArray scope_samples{};
        double scope_pedestal = 0.0;
        for (const int crystal_number : scopes[scope].crystals) {
          const std::size_t crystal =
              static_cast<std::size_t>(crystal_number);
          const double correction = policy.correction_per_crystal[crystal];
          scope_pedestal +=
              correction * weighted_pedestals[mode][crystal];
          for (int sample = 0; sample < adc_calibration::kNumSamples;
               ++sample) {
            scope_samples[static_cast<std::size_t>(sample)] +=
                correction *
                weighted_samples[mode][crystal]
                                [static_cast<std::size_t>(sample)];
          }
        }
        SampleArray prefix{};
        double running = 0.0;
        for (int sample = 0; sample < adc_calibration::kNumSamples;
             ++sample) {
          running += scope_samples[static_cast<std::size_t>(sample)];
          prefix[static_cast<std::size_t>(sample)] = running;
        }
        for (const auto& window : windows) {
          const double before =
              window.start == 0
                  ? 0.0
                  : prefix[static_cast<std::size_t>(window.start - 1)];
          const double integrated =
              prefix[static_cast<std::size_t>(window.end)] - before -
              static_cast<double>(window.width) * scope_pedestal;
          auto& series = output.windows[static_cast<std::size_t>(window.id)]
                             .mode[mode][scope];
          if (signal_run) {
            series.signal.push_back(integrated);
          } else {
            series.pedestal.push_back(integrated);
          }
        }
      }
    }
  }
  std::cout << "Run " << run << ": selected " << counts.selected << '/'
            << counts.processed << " common clean events\n";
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

int select_best_window(const std::vector<WindowResult>& results,
                       const std::size_t mode,
                       const std::size_t scope,
                       bool& used_recommended_fit) {
  auto select = [&](const bool require_recommended) {
    const WindowResult* best = nullptr;
    for (const auto& result : results) {
      if (result.mode != mode || result.scope != scope ||
          !result.even_fit.valid ||
          (require_recommended && fit_quality_warning(result.even_fit)) ||
          !std::isfinite(result.even_resolution)) {
        continue;
      }
      if (best == nullptr ||
          result.even_resolution < best->even_resolution - 1.0e-12 ||
          (std::abs(result.even_resolution - best->even_resolution) <=
               1.0e-12 &&
           std::tie(result.window.width, result.window.start,
                    result.window.id) <
               std::tie(best->window.width, best->window.start,
                        best->window.id))) {
        best = &result;
      }
    }
    return best == nullptr ? -1 : best->window.id;
  };
  const int recommended = select(true);
  if (recommended >= 0) {
    used_recommended_fit = true;
    return recommended;
  }
  used_recommended_fit = false;
  return select(false);
}

ScanOutcome analyze(const ScanOptions& options,
                    const std::vector<Window>& windows,
                    const ScanSamples& samples) {
  ScanOutcome outcome;
  outcome.results.reserve(windows.size() * kModeCount * kScopeCount);
  for (const auto& window : windows) {
    if (window.start == 3 && window.end == 16) {
      outcome.current_window_id = window.id;
    }
    for (std::size_t mode = 0; mode < kModeCount; ++mode) {
      for (std::size_t scope = 0; scope < kScopeCount; ++scope) {
        const auto& series =
            samples.windows[static_cast<std::size_t>(window.id)]
                .mode[mode][scope];
        WindowResult result;
        result.window = window;
        result.mode = mode;
        result.scope = scope;
        result.current_window = window.start == 3 && window.end == 16;
        const std::string stem =
            "cluster_window_w" + std::to_string(window.id) + "_" +
            mode_name(mode) + "_scope" + std::to_string(scope);
        // Event-number parity is the fixed train/holdout split: only the even
        // fit selects a window, and the odd fit is anchored to that peak so it
        // cannot improve by drifting to a different mode.
        const auto split =
            split_by_parity(series.signal, samples.signal_event_numbers);
        result.full_fit = fit_high_energy_peak(
            series.signal, options.fit_window_sigma, stem + "_full");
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
        result.even_resolution =
            cluster_diagnostics_app::gaussian_resolution(result.even_fit);
        result.odd_resolution =
            cluster_diagnostics_app::gaussian_resolution(result.odd_fit);
        Moments pedestal;
        for (const double value : series.pedestal) {
          pedestal.add(value);
        }
        result.pedestal_mean = pedestal.mean();
        result.pedestal_rms = pedestal.rms();
        if (!series.pedestal.empty()) {
          result.pedestal_robust_sigma =
              cluster_diagnostics::r68(series.pedestal);
        }
        if (result.even_fit.valid && result.even_fit.sigma > 0.0 &&
            std::isfinite(result.pedestal_rms)) {
          result.noise_fraction =
              std::pow(result.pedestal_rms / result.even_fit.sigma, 2);
        }
        result.odd_even_mean_shift = fractional_shift(
            result.odd_fit.mean, result.even_fit.mean);
        result.odd_even_resolution_shift = fractional_shift(
            result.odd_resolution, result.even_resolution);
        outcome.results.push_back(result);
      }
    }
  }
  if (outcome.current_window_id < 0) {
    throw std::runtime_error("required current window [3,16] is not scanned");
  }
  if (outcome.current_window_id != 13) {
    throw std::runtime_error(
        "the required scan ordering must assign id 13 to [3,16]");
  }
  for (std::size_t mode = 0; mode < kModeCount; ++mode) {
    for (std::size_t scope = 0; scope < kScopeCount; ++scope) {
      bool recommended = false;
      const int best =
          select_best_window(outcome.results, mode, scope, recommended);
      for (auto& result : outcome.results) {
        if (result.mode == mode && result.scope == scope &&
            result.window.id == best) {
          result.series_best = true;
        }
      }
    }
  }
  outcome.primary_window_id = select_best_window(
      outcome.results, 0U, 1U, outcome.primary_used_recommended_fit);
  if (outcome.primary_window_id < 0) {
    throw std::runtime_error(
        "no valid even-event fit for the final candidate6 objective");
  }
  for (auto& result : outcome.results) {
    result.primary_best = result.mode == 0U && result.scope == 1U &&
                          result.window.id == outcome.primary_window_id;
  }
  return outcome;
}

const WindowResult& find_result(const ScanOutcome& outcome,
                                const int window_id,
                                const std::size_t mode,
                                const std::size_t scope) {
  const auto found = std::find_if(
      outcome.results.begin(), outcome.results.end(),
      [=](const WindowResult& result) {
        return result.window.id == window_id && result.mode == mode &&
               result.scope == scope;
      });
  if (found == outcome.results.end()) {
    throw std::logic_error("missing cluster-window scan result");
  }
  return *found;
}

std::pair<std::size_t, std::size_t> parity_counts(
    const std::vector<std::uint32_t>& event_numbers) {
  std::pair<std::size_t, std::size_t> counts{0U, 0U};
  for (const auto event : event_numbers) {
    ++(event % 2U == 0U ? counts.first : counts.second);
  }
  return counts;
}

const char* selection_tier(const GaussianFitResult& fit) {
  if (!fit.valid) {
    return "none";
  }
  return fit_quality_warning(fit) ? "valid_fallback" : "recommended";
}

void write_fit_csv_header(std::ostream& output, const std::string& prefix) {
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

void write_fit_csv(std::ostream& output, const GaussianFitResult& fit) {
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

void write_scan_csv(const ScanOptions& options,
                    const PolicyDefinition& policy,
                    const std::vector<ScopeDefinition>& scopes,
                    const ScanSamples& samples,
                    const ScanOutcome& outcome) {
  const std::string path =
      join_path({options.output, "cluster_window_scan.csv"});
  std::ofstream output(path);
  output << "signal_run,pedestal_run,channel_policy,coefficient_mode,scope,"
            "crystals,n_crystals,window_id,window_start,window_width,window_end,"
            "current_window,common_signal_events,even_events,odd_events,"
            "common_pedestal_events";
  write_fit_csv_header(output, "full");
  write_fit_csv_header(output, "even");
  write_fit_csv_header(output, "odd_anchored");
  output << ",pedestal_mean,pedestal_rms,pedestal_robust_sigma,"
            "pedestal_variance_over_even_fit_variance,odd_even_mean_shift,"
            "odd_even_resolution_shift,selection_tier,selected_series_best,"
            "selected_primary\n";
  output << std::setprecision(12);
  const auto counts = parity_counts(samples.signal_event_numbers);
  for (const auto& result : outcome.results) {
    const auto& scope = scopes[result.scope];
    output << options.signal_run << ',' << options.pedestal_run << ','
           << policy.key << ','
           << mode_name(result.mode) << ',' << scope.key << ','
           << cluster_diagnostics_app::crystal_list_string(scope.crystals)
           << ',' << scope.crystals.size() << ',' << result.window.id << ','
           << result.window.start << ',' << result.window.width << ','
           << result.window.end << ','
           << static_cast<int>(result.current_window) << ','
           << samples.signal_counts.selected << ',' << counts.first << ','
           << counts.second << ',' << samples.pedestal_counts.selected;
    write_fit_csv(output, result.full_fit);
    write_fit_csv(output, result.even_fit);
    write_fit_csv(output, result.odd_fit);
    output << ',' << result.pedestal_mean << ',' << result.pedestal_rms << ','
           << result.pedestal_robust_sigma << ',' << result.noise_fraction
           << ',' << result.odd_even_mean_shift << ','
           << result.odd_even_resolution_shift << ','
           << selection_tier(result.even_fit) << ','
           << static_cast<int>(result.series_best) << ','
           << static_cast<int>(result.primary_best) << '\n';
  }
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

void write_best_csv(const ScanOptions& options,
                    const std::vector<ScopeDefinition>& scopes,
                    const ScanOutcome& outcome) {
  const std::string path = join_path({options.output, "best_windows.csv"});
  std::ofstream output(path);
  output << "coefficient_mode,scope,crystals,selection_tier,window_id,start,"
            "width,end,even_performance,even_mean,even_sigma,even_resolution,"
            "odd_performance,odd_mean,odd_sigma,odd_resolution,"
            "odd_even_mean_shift,odd_even_resolution_shift,pedestal_rms,"
            "pedestal_robust_sigma,noise_fraction,is_primary\n";
  output << std::setprecision(12);
  for (std::size_t mode = 0; mode < kModeCount; ++mode) {
    for (std::size_t scope = 0; scope < kScopeCount; ++scope) {
      const auto found = std::find_if(
          outcome.results.begin(), outcome.results.end(),
          [=](const WindowResult& result) {
            return result.mode == mode && result.scope == scope &&
                   result.series_best;
          });
      if (found == outcome.results.end()) {
        output << mode_name(mode) << ',' << scopes[scope].key << ','
               << cluster_diagnostics_app::crystal_list_string(
                      scopes[scope].crystals)
               << ",none,-1,-1,0,-1,invalid,nan,nan,nan,invalid,nan,nan,nan,"
                  "nan,nan,nan,nan,nan,0\n";
        continue;
      }
      const auto& result = *found;
      output << mode_name(mode) << ',' << scopes[scope].key << ','
             << cluster_diagnostics_app::crystal_list_string(
                    scopes[scope].crystals)
             << ',' << selection_tier(result.even_fit) << ','
             << result.window.id << ',' << result.window.start << ','
             << result.window.width << ',' << result.window.end << ','
             << fit_performance_label(result.even_fit) << ','
             << result.even_fit.mean << ',' << result.even_fit.sigma << ','
             << result.even_resolution << ','
             << fit_performance_label(result.odd_fit) << ','
             << result.odd_fit.mean << ',' << result.odd_fit.sigma << ','
             << result.odd_resolution << ',' << result.odd_even_mean_shift
             << ',' << result.odd_even_resolution_shift << ','
             << result.pedestal_rms << ',' << result.pedestal_robust_sigma
             << ',' << result.noise_fraction << ','
             << static_cast<int>(result.primary_best) << '\n';
    }
  }
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

void write_channel_policy_csv(
    const ScanOptions& options,
    const PolicyDefinition& policy,
    const std::vector<DiagnosticChannel>& final_channels,
    const std::vector<DiagnosticChannel>& local_channels) {
  const std::string path = join_path({options.output, "channel_policy.csv"});
  std::ofstream output(path);
  output << "detector_channel,crystal,sipm,hardware_channel,fpga,asic,connector,"
            "fit_valid,coefficient_recommended,fit_sigma_over_mean,"
            "frozen_enabled,enabled_in_crystal,missing_channel_correction,"
            "final_coefficient,local_coefficient\n";
  output << std::setprecision(12);
  for (std::size_t index = 0; index < final_channels.size(); ++index) {
    const auto& channel = final_channels[index];
    const std::size_t crystal =
        static_cast<std::size_t>(channel.mapping.crystal);
    output << channel.detector_channel << ',' << channel.mapping.crystal << ','
           << channel.mapping.sipm << ',' << channel.mapping.channel << ','
           << channel.mapping.fpga << ',' << channel.mapping.asic << ','
           << channel.mapping.connector << ','
           << static_cast<int>(channel.fit_valid) << ','
           << static_cast<int>(channel.coefficient_recommended) << ','
           << channel.fractional_resolution << ','
           << static_cast<int>(policy.enabled[index]) << ','
           << policy.enabled_per_crystal[crystal] << ','
           << policy.correction_per_crystal[crystal] << ','
           << channel.coefficient << ',' << local_channels[index].coefficient
           << '\n';
  }
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write " + path);
  }
}

void write_selection_counts(std::ostream& output,
                            const std::string& prefix,
                            const RunSelectionCounts& counts) {
  output << prefix << " processed: " << counts.processed << '\n'
         << prefix << " selected: " << counts.selected << '\n'
         << prefix << " rejected num_samples/bad_channel/ToT/hamming/"
                   "saturation: "
         << counts.reject_num_samples << '/' << counts.reject_bad_channel << '/'
         << counts.reject_tot << '/' << counts.reject_hamming << '/'
         << counts.reject_saturation << '\n';
}

void write_summary(const ScanOptions& options,
                   const PolicyDefinition& policy,
                   const std::vector<ScopeDefinition>& scopes,
                   const ScanSamples& samples,
                   const ScanOutcome& outcome) {
  const std::string path = join_path({options.output, "summary.txt"});
  std::ofstream output(path);
  const int enabled_channels = std::accumulate(
      policy.enabled_per_crystal.begin(), policy.enabled_per_crystal.end(), 0);
  const auto parity = parity_counts(samples.signal_event_numbers);
  output << "Cluster integration-window optimization\n"
         << "signal run: " << options.signal_run << '\n'
         << "pedestal run: " << options.pedestal_run << '\n'
         << "compact calibration: " << options.calibration << '\n'
         << "detailed calibration: " << options.detailed_calibration << '\n'
         << "frozen channel policy: " << policy_name(options.channel_policy)
         << '\n'
         << "strict resolution threshold: " << options.strict_resolution
         << '\n'
         << "enabled channels: " << enabled_channels << "/400 in "
         << policy.active_crystals.size() << " active crystals\n"
         << "pedestal: mean of ADC samples 0-"
         << options.pedestal_samples - 1 << '\n'
         << "scan: starts " << options.scan_start_min << '-'
         << options.scan_start_max << ", widths 1-" << options.maximum_width
         << ", end <= 19, 72 windows\n"
         << "current window: id " << outcome.current_window_id
         << " [3,16] inclusive\n"
         << "coefficient modes: final and local, with one shared frozen mask\n"
         << "coefficients are fixed constants from the [3,16] calibration; "
            "they are not re-derived for candidate windows\n"
         << "objective: minimum even-event sigma/mean for final/candidate6; "
            "warning-free preferred, valid fallback; odd data are not used "
            "for selection\n"
         << "primary selection tier: "
         << (outcome.primary_used_recommended_fit ? "recommended"
                                                  : "valid_fallback")
         << '\n'
         << "signal even/odd selected events: " << parity.first << '/'
         << parity.second << '\n';
  write_selection_counts(output, "signal", samples.signal_counts);
  write_selection_counts(output, "pedestal", samples.pedestal_counts);
  output << '\n' << std::setprecision(8);

  const auto& primary =
      find_result(outcome, outcome.primary_window_id, 0U, 1U);
  const auto& current =
      find_result(outcome, outcome.current_window_id, 0U, 1U);
  output << "Primary best window: id " << primary.window.id << " ["
         << primary.window.start << ',' << primary.window.end << "] width "
         << primary.window.width << '\n'
         << "  even fit: " << fit_performance_label(primary.even_fit)
         << ", mean=" << primary.even_fit.mean
         << ", sigma/mean=" << primary.even_resolution << '\n'
         << "  odd anchored validation: "
         << fit_performance_label(primary.odd_fit)
         << ", mean=" << primary.odd_fit.mean
         << ", sigma/mean=" << primary.odd_resolution
         << ", mean shift=" << primary.odd_even_mean_shift << '\n'
         << "  pedestal RMS/robust sigma/noise fraction: "
         << primary.pedestal_rms << '/' << primary.pedestal_robust_sigma << '/'
         << primary.noise_fraction << '\n'
         << "Current [3,16] final/candidate6:\n"
         << "  even fit: " << fit_performance_label(current.even_fit)
         << ", sigma/mean=" << current.even_resolution << '\n'
         << "  odd anchored fit: " << fit_performance_label(current.odd_fit)
         << ", sigma/mean=" << current.odd_resolution << '\n'
         << "  pedestal RMS/robust sigma/noise fraction: "
         << current.pedestal_rms << '/' << current.pedestal_robust_sigma << '/'
         << current.noise_fraction << "\n\n"
         << "Per-mode and per-scope train-selected windows:\n"
         << "mode scope window tier even_resolution odd_resolution "
            "noise_fraction\n";
  for (std::size_t mode = 0; mode < kModeCount; ++mode) {
    for (std::size_t scope = 0; scope < kScopeCount; ++scope) {
      const auto found = std::find_if(
          outcome.results.begin(), outcome.results.end(),
          [=](const WindowResult& result) {
            return result.mode == mode && result.scope == scope &&
                   result.series_best;
          });
      if (found == outcome.results.end()) {
        output << mode_name(mode) << ' ' << scopes[scope].key
               << " none none nan nan nan\n";
        continue;
      }
      output << mode_name(mode) << ' ' << scopes[scope].key << " ["
             << found->window.start << ',' << found->window.end << "] "
             << selection_tier(found->even_fit) << ' '
             << found->even_resolution << ' ' << found->odd_resolution << ' '
             << found->noise_fraction << '\n';
    }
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

void write_root_trees(
    TFile& output,
    const ScanOptions& options,
    const PolicyDefinition& policy,
    const std::vector<ScopeDefinition>& scopes,
    const ScanSamples& samples,
    const ScanOutcome& outcome,
    const std::vector<DiagnosticChannel>& final_channels,
    const std::vector<DiagnosticChannel>& local_channels) {
  output.cd();
  TTree metadata("metadata", "Cluster window scan configuration");
  int signal_run = options.signal_run;
  int pedestal_run = options.pedestal_run;
  int central_crystal = options.central_crystal;
  int scan_start_min = options.scan_start_min;
  int scan_start_max = options.scan_start_max;
  int maximum_width = options.maximum_width;
  int pedestal_samples = options.pedestal_samples;
  int number_of_windows = 72;
  int current_window_id = outcome.current_window_id;
  int primary_window_id = outcome.primary_window_id;
  long long signal_processed = samples.signal_counts.processed;
  long long signal_selected = samples.signal_counts.selected;
  long long pedestal_processed = samples.pedestal_counts.processed;
  long long pedestal_selected = samples.pedestal_counts.selected;
  double fit_window_sigma = options.fit_window_sigma;
  double strict_resolution = options.strict_resolution;
  Bool_t primary_recommended = outcome.primary_used_recommended_fit;
  char channel_policy[64] = {};
  char compact_calibration[512] = {};
  char detailed_calibration[512] = {};
  char scope_crystals[4][128] = {};
  copy_text(channel_policy, sizeof(channel_policy), policy.key);
  copy_text(compact_calibration, sizeof(compact_calibration),
            options.calibration);
  copy_text(detailed_calibration, sizeof(detailed_calibration),
            options.detailed_calibration);
  for (std::size_t scope = 0; scope < scopes.size(); ++scope) {
    copy_text(scope_crystals[scope], sizeof(scope_crystals[scope]),
              cluster_diagnostics_app::crystal_list_string(
                  scopes[scope].crystals, ','));
  }
  metadata.Branch("signal_run", &signal_run, "signal_run/I");
  metadata.Branch("pedestal_run", &pedestal_run, "pedestal_run/I");
  metadata.Branch("central_crystal", &central_crystal,
                  "central_crystal/I");
  metadata.Branch("scan_start_min", &scan_start_min, "scan_start_min/I");
  metadata.Branch("scan_start_max", &scan_start_max, "scan_start_max/I");
  metadata.Branch("maximum_width", &maximum_width, "maximum_width/I");
  metadata.Branch("pedestal_samples", &pedestal_samples,
                  "pedestal_samples/I");
  metadata.Branch("number_of_windows", &number_of_windows,
                  "number_of_windows/I");
  metadata.Branch("current_window_id", &current_window_id,
                  "current_window_id/I");
  metadata.Branch("primary_window_id", &primary_window_id,
                  "primary_window_id/I");
  metadata.Branch("signal_processed", &signal_processed,
                  "signal_processed/L");
  metadata.Branch("signal_selected", &signal_selected,
                  "signal_selected/L");
  metadata.Branch("pedestal_processed", &pedestal_processed,
                  "pedestal_processed/L");
  metadata.Branch("pedestal_selected", &pedestal_selected,
                  "pedestal_selected/L");
  metadata.Branch("fit_window_sigma", &fit_window_sigma,
                  "fit_window_sigma/D");
  metadata.Branch("strict_resolution", &strict_resolution,
                  "strict_resolution/D");
  metadata.Branch("primary_recommended", &primary_recommended,
                  "primary_recommended/O");
  metadata.Branch("channel_policy", channel_policy, "channel_policy/C");
  metadata.Branch("compact_calibration", compact_calibration,
                  "compact_calibration/C");
  metadata.Branch("detailed_calibration", detailed_calibration,
                  "detailed_calibration/C");
  metadata.Branch("c12_crystals", scope_crystals[0], "c12_crystals/C");
  metadata.Branch("candidate6_crystals", scope_crystals[1],
                  "candidate6_crystals/C");
  metadata.Branch("full3x3_crystals", scope_crystals[2],
                  "full3x3_crystals/C");
  metadata.Branch("all_active_crystals", scope_crystals[3],
                  "all_active_crystals/C");
  metadata.Fill();
  metadata.Write();

  TTree channel_tree("channel_policy", "Frozen channel policy and constants");
  int detector_channel = 0;
  int crystal = 0;
  int sipm = 0;
  int hardware_channel = 0;
  int enabled_in_crystal = 0;
  Bool_t frozen_enabled = false;
  double fit_resolution = 0.0;
  double correction = 0.0;
  double final_coefficient = 0.0;
  double local_coefficient = 0.0;
  channel_tree.Branch("detector_channel", &detector_channel,
                      "detector_channel/I");
  channel_tree.Branch("crystal", &crystal, "crystal/I");
  channel_tree.Branch("sipm", &sipm, "sipm/I");
  channel_tree.Branch("hardware_channel", &hardware_channel,
                      "hardware_channel/I");
  channel_tree.Branch("frozen_enabled", &frozen_enabled,
                      "frozen_enabled/O");
  channel_tree.Branch("enabled_in_crystal", &enabled_in_crystal,
                      "enabled_in_crystal/I");
  channel_tree.Branch("fit_sigma_over_mean", &fit_resolution,
                      "fit_sigma_over_mean/D");
  channel_tree.Branch("missing_channel_correction", &correction,
                      "missing_channel_correction/D");
  channel_tree.Branch("final_coefficient", &final_coefficient,
                      "final_coefficient/D");
  channel_tree.Branch("local_coefficient", &local_coefficient,
                      "local_coefficient/D");
  for (std::size_t index = 0; index < final_channels.size(); ++index) {
    const auto& channel = final_channels[index];
    detector_channel = channel.detector_channel;
    crystal = channel.mapping.crystal;
    sipm = channel.mapping.sipm;
    hardware_channel = channel.mapping.channel;
    frozen_enabled = policy.enabled[index];
    enabled_in_crystal =
        policy.enabled_per_crystal[static_cast<std::size_t>(crystal)];
    fit_resolution = channel.fractional_resolution;
    correction =
        policy.correction_per_crystal[static_cast<std::size_t>(crystal)];
    final_coefficient = channel.coefficient;
    local_coefficient = local_channels[index].coefficient;
    channel_tree.Fill();
  }
  channel_tree.Write();

  TTree scan_tree("cluster_window_scan", "Cluster integration-window scan");
  int coefficient_mode = 0;
  int scope_index = 0;
  int window_id = 0;
  int window_start = 0;
  int window_width = 0;
  int window_end = 0;
  Bool_t current_window = false;
  Bool_t selected_series_best = false;
  Bool_t selected_primary = false;
  Bool_t full_valid = false;
  Bool_t even_valid = false;
  Bool_t odd_valid = false;
  Bool_t full_warning = false;
  Bool_t even_warning = false;
  Bool_t odd_warning = false;
  int full_status = 0;
  int even_status = 0;
  int odd_status = 0;
  double full_mean = 0.0;
  double full_sigma = 0.0;
  double full_resolution = 0.0;
  double full_chi2_ndf = 0.0;
  double full_range_low = 0.0;
  double full_range_high = 0.0;
  double even_mean = 0.0;
  double even_sigma = 0.0;
  double even_resolution = 0.0;
  double even_chi2_ndf = 0.0;
  double even_range_low = 0.0;
  double even_range_high = 0.0;
  double odd_mean = 0.0;
  double odd_sigma = 0.0;
  double odd_resolution = 0.0;
  double odd_chi2_ndf = 0.0;
  double odd_range_low = 0.0;
  double odd_range_high = 0.0;
  double pedestal_mean = 0.0;
  double pedestal_rms = 0.0;
  double pedestal_robust_sigma = 0.0;
  double noise_fraction = 0.0;
  double odd_even_mean_shift = 0.0;
  double odd_even_resolution_shift = 0.0;
  char mode[16] = {};
  char scope[32] = {};
  char crystals[128] = {};
  char tier[32] = {};
  char full_performance[32] = {};
  char even_performance[32] = {};
  char odd_performance[32] = {};
  scan_tree.Branch("coefficient_mode_index", &coefficient_mode,
                   "coefficient_mode_index/I");
  scan_tree.Branch("coefficient_mode", mode, "coefficient_mode/C");
  scan_tree.Branch("scope_index", &scope_index, "scope_index/I");
  scan_tree.Branch("scope", scope, "scope/C");
  scan_tree.Branch("crystals", crystals, "crystals/C");
  scan_tree.Branch("window_id", &window_id, "window_id/I");
  scan_tree.Branch("window_start", &window_start, "window_start/I");
  scan_tree.Branch("window_width", &window_width, "window_width/I");
  scan_tree.Branch("window_end", &window_end, "window_end/I");
  scan_tree.Branch("current_window", &current_window, "current_window/O");
  scan_tree.Branch("selection_tier", tier, "selection_tier/C");
  scan_tree.Branch("selected_series_best", &selected_series_best,
                   "selected_series_best/O");
  scan_tree.Branch("selected_primary", &selected_primary,
                   "selected_primary/O");
  scan_tree.Branch("full_valid", &full_valid, "full_valid/O");
  scan_tree.Branch("full_warning", &full_warning, "full_warning/O");
  scan_tree.Branch("full_performance", full_performance,
                   "full_performance/C");
  scan_tree.Branch("full_status", &full_status, "full_status/I");
  scan_tree.Branch("full_mean", &full_mean, "full_mean/D");
  scan_tree.Branch("full_sigma", &full_sigma, "full_sigma/D");
  scan_tree.Branch("full_resolution", &full_resolution,
                   "full_resolution/D");
  scan_tree.Branch("full_chi2_ndf", &full_chi2_ndf, "full_chi2_ndf/D");
  scan_tree.Branch("full_range_low", &full_range_low, "full_range_low/D");
  scan_tree.Branch("full_range_high", &full_range_high,
                   "full_range_high/D");
  scan_tree.Branch("even_valid", &even_valid, "even_valid/O");
  scan_tree.Branch("even_warning", &even_warning, "even_warning/O");
  scan_tree.Branch("even_performance", even_performance,
                   "even_performance/C");
  scan_tree.Branch("even_status", &even_status, "even_status/I");
  scan_tree.Branch("even_mean", &even_mean, "even_mean/D");
  scan_tree.Branch("even_sigma", &even_sigma, "even_sigma/D");
  scan_tree.Branch("even_resolution", &even_resolution,
                   "even_resolution/D");
  scan_tree.Branch("even_chi2_ndf", &even_chi2_ndf, "even_chi2_ndf/D");
  scan_tree.Branch("even_range_low", &even_range_low, "even_range_low/D");
  scan_tree.Branch("even_range_high", &even_range_high,
                   "even_range_high/D");
  scan_tree.Branch("odd_valid", &odd_valid, "odd_valid/O");
  scan_tree.Branch("odd_warning", &odd_warning, "odd_warning/O");
  scan_tree.Branch("odd_performance", odd_performance,
                   "odd_performance/C");
  scan_tree.Branch("odd_status", &odd_status, "odd_status/I");
  scan_tree.Branch("odd_mean", &odd_mean, "odd_mean/D");
  scan_tree.Branch("odd_sigma", &odd_sigma, "odd_sigma/D");
  scan_tree.Branch("odd_resolution", &odd_resolution, "odd_resolution/D");
  scan_tree.Branch("odd_chi2_ndf", &odd_chi2_ndf, "odd_chi2_ndf/D");
  scan_tree.Branch("odd_range_low", &odd_range_low, "odd_range_low/D");
  scan_tree.Branch("odd_range_high", &odd_range_high, "odd_range_high/D");
  scan_tree.Branch("pedestal_mean", &pedestal_mean, "pedestal_mean/D");
  scan_tree.Branch("pedestal_rms", &pedestal_rms, "pedestal_rms/D");
  scan_tree.Branch("pedestal_robust_sigma", &pedestal_robust_sigma,
                   "pedestal_robust_sigma/D");
  scan_tree.Branch("noise_fraction", &noise_fraction, "noise_fraction/D");
  scan_tree.Branch("odd_even_mean_shift", &odd_even_mean_shift,
                   "odd_even_mean_shift/D");
  scan_tree.Branch("odd_even_resolution_shift", &odd_even_resolution_shift,
                   "odd_even_resolution_shift/D");
  for (const auto& result : outcome.results) {
    coefficient_mode = static_cast<int>(result.mode);
    scope_index = static_cast<int>(result.scope);
    copy_text(mode, sizeof(mode), mode_name(result.mode));
    copy_text(scope, sizeof(scope), scopes[result.scope].key);
    copy_text(crystals, sizeof(crystals),
              cluster_diagnostics_app::crystal_list_string(
                  scopes[result.scope].crystals, ','));
    copy_text(tier, sizeof(tier), selection_tier(result.even_fit));
    window_id = result.window.id;
    window_start = result.window.start;
    window_width = result.window.width;
    window_end = result.window.end;
    current_window = result.current_window;
    selected_series_best = result.series_best;
    selected_primary = result.primary_best;
    full_valid = result.full_fit.valid;
    full_warning = fit_quality_warning(result.full_fit);
    copy_text(full_performance, sizeof(full_performance),
              fit_performance_label(result.full_fit));
    full_status = result.full_fit.status;
    full_mean = result.full_fit.mean;
    full_sigma = result.full_fit.sigma;
    full_resolution = result.full_resolution;
    full_chi2_ndf = result.full_fit.chi2_ndf;
    full_range_low = result.full_fit.range_low;
    full_range_high = result.full_fit.range_high;
    even_valid = result.even_fit.valid;
    even_warning = fit_quality_warning(result.even_fit);
    copy_text(even_performance, sizeof(even_performance),
              fit_performance_label(result.even_fit));
    even_status = result.even_fit.status;
    even_mean = result.even_fit.mean;
    even_sigma = result.even_fit.sigma;
    even_resolution = result.even_resolution;
    even_chi2_ndf = result.even_fit.chi2_ndf;
    even_range_low = result.even_fit.range_low;
    even_range_high = result.even_fit.range_high;
    odd_valid = result.odd_fit.valid;
    odd_warning = fit_quality_warning(result.odd_fit);
    copy_text(odd_performance, sizeof(odd_performance),
              fit_performance_label(result.odd_fit));
    odd_status = result.odd_fit.status;
    odd_mean = result.odd_fit.mean;
    odd_sigma = result.odd_fit.sigma;
    odd_resolution = result.odd_resolution;
    odd_chi2_ndf = result.odd_fit.chi2_ndf;
    odd_range_low = result.odd_fit.range_low;
    odd_range_high = result.odd_fit.range_high;
    pedestal_mean = result.pedestal_mean;
    pedestal_rms = result.pedestal_rms;
    pedestal_robust_sigma = result.pedestal_robust_sigma;
    noise_fraction = result.noise_fraction;
    odd_even_mean_shift = result.odd_even_mean_shift;
    odd_even_resolution_shift = result.odd_even_resolution_shift;
    scan_tree.Fill();
  }
  scan_tree.Write();
}

const WindowResult* series_best(const ScanOutcome& outcome,
                                const std::size_t mode,
                                const std::size_t scope) {
  const auto found = std::find_if(
      outcome.results.begin(), outcome.results.end(),
      [=](const WindowResult& result) {
        return result.mode == mode && result.scope == scope &&
               result.series_best;
      });
  return found == outcome.results.end() ? nullptr : &*found;
}

void draw_provenance_page(TFile& output,
                          const ScanOptions& options,
                          const PolicyDefinition& policy,
                          const std::vector<ScopeDefinition>& scopes,
                          const ScanSamples& samples,
                          const ScanOutcome& outcome,
                          ReportWriter& report) {
  output.cd();
  TCanvas canvas("cluster_window_provenance", "Scan provenance", 1500, 950);
  canvas.Divide(2, 2, 0.01, 0.01);
  TH2D enabled("frozen_enabled_channels",
               "Frozen enabled channels;crystal x;crystal y", 5, -0.5, 4.5,
               5, -0.5, 4.5);
  TH2D correction("frozen_missing_channel_correction",
                  "Per-crystal 16/N correction;crystal x;crystal y", 5, -0.5,
                  4.5, 5, -0.5, 4.5);
  for (int crystal = 0; crystal < cluster_diagnostics_app::kCrystalCount;
       ++crystal) {
    const int x = crystal % 5;
    const int y = crystal / 5;
    enabled.SetBinContent(x + 1, y + 1,
                          policy.enabled_per_crystal[
                              static_cast<std::size_t>(crystal)]);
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

  canvas.cd(3);
  TLatex text;
  text.SetNDC();
  text.SetTextSize(0.040);
  text.DrawLatex(0.08, 0.90, "Cluster integration-window scan");
  text.SetTextSize(0.032);
  text.DrawLatex(0.08, 0.81,
                 ("Run " + std::to_string(options.signal_run) +
                  " signal; Run " + std::to_string(options.pedestal_run) +
                  " pedestal")
                     .c_str());
  text.DrawLatex(0.08, 0.73,
                 ("Frozen policy: " + policy.key + ", modes: final + local")
                     .c_str());
  text.DrawLatex(0.08, 0.65,
                 ("Common clean signal events: " +
                  std::to_string(samples.signal_counts.selected) + "/" +
                  std::to_string(samples.signal_counts.processed))
                     .c_str());
  text.DrawLatex(0.08, 0.57,
                 ("Common clean pedestal events: " +
                  std::to_string(samples.pedestal_counts.selected) + "/" +
                  std::to_string(samples.pedestal_counts.processed))
                     .c_str());
  text.DrawLatex(0.08, 0.49,
                 "72 windows: starts 3-7, widths 1-15, end #leq 19");
  text.DrawLatex(0.08, 0.41,
                 ("Current id " + std::to_string(outcome.current_window_id) +
                  " [3,16]; primary id " +
                  std::to_string(outcome.primary_window_id))
                     .c_str());
  text.DrawLatex(0.08, 0.33,
                 "Objective: final/candidate6 even-event #sigma/#mu");
  text.DrawLatex(0.08, 0.25,
                 "Warning-free preferred; valid fallback; odd held out");
  text.DrawLatex(0.08, 0.17,
                 "Coefficients fixed from [3,16], not re-derived per window");

  canvas.cd(4);
  text.SetTextSize(0.036);
  text.DrawLatex(0.08, 0.90, "Scopes");
  text.SetTextSize(0.031);
  double y = 0.81;
  for (const auto& scope : scopes) {
    text.DrawLatex(
        0.08, y,
        (scope.key + ": " +
         cluster_diagnostics_app::crystal_list_string(scope.crystals, ','))
            .c_str());
    y -= 0.085;
  }
  const auto& primary =
      find_result(outcome, outcome.primary_window_id, 0U, 1U);
  y -= 0.03;
  text.DrawLatex(0.08, y,
                 ("Primary: [" + std::to_string(primary.window.start) + "," +
                  std::to_string(primary.window.end) + "] " +
                  selection_tier(primary.even_fit))
                     .c_str());
  y -= 0.085;
  std::ostringstream resolution;
  resolution << std::fixed << std::setprecision(3)
             << "even #sigma/#mu = " << 100.0 * primary.even_resolution
             << "%; odd = " << 100.0 * primary.odd_resolution << "%";
  text.DrawLatex(0.08, y, resolution.str().c_str());
  y -= 0.085;
  std::ostringstream noise;
  noise << std::fixed << std::setprecision(3)
        << "pedestal variance / even fit variance = "
        << 100.0 * primary.noise_fraction << "%";
  text.DrawLatex(0.08, y, noise.str().c_str());

  report.save(canvas,
              join_path({options.output, "plots", "scan_provenance.png"}));
}

void draw_resolution_heatmaps(TFile& output,
                              const ScanOptions& options,
                              const std::vector<ScopeDefinition>& scopes,
                              const ScanOutcome& outcome,
                              const std::size_t mode,
                              const bool held_out,
                              ReportWriter& report) {
  const std::string split = held_out ? "odd_anchored" : "even_training";
  const std::string canvas_name =
      std::string(mode_name(mode)) + "_" + split + "_resolution_heatmaps";
  output.cd();
  TCanvas canvas(canvas_name.c_str(), canvas_name.c_str(), 1500, 1000);
  canvas.Divide(2, 2, 0.005, 0.005);
  std::vector<std::unique_ptr<TH2D>> histograms;
  std::vector<std::unique_ptr<TMarker>> markers;
  histograms.reserve(kScopeCount);
  for (std::size_t scope = 0; scope < kScopeCount; ++scope) {
    canvas.cd(static_cast<int>(scope + 1U));
    gPad->SetRightMargin(0.15);
    const std::string name = canvas_name + "_" + scopes[scope].key;
    histograms.emplace_back(new TH2D(
        name.c_str(),
        (std::string(mode_name(mode)) + " " + scopes[scope].label + " " +
         (held_out ? "odd anchored" : "even training") +
         " #sigma/#mu (%);start sample;width")
            .c_str(),
        5, 2.5, 7.5, 15, 0.5, 15.5));
    auto& histogram = *histograms.back();
    for (const auto& result : outcome.results) {
      if (result.mode != mode || result.scope != scope) {
        continue;
      }
      const double value =
          held_out ? result.odd_resolution : result.even_resolution;
      if (std::isfinite(value)) {
        histogram.SetBinContent(histogram.GetXaxis()->FindBin(
                                    result.window.start),
                                histogram.GetYaxis()->FindBin(
                                    result.window.width),
                                100.0 * value);
      }
    }
    histogram.SetMinimum(0.0);
    histogram.Draw("COLZ TEXT");
    const auto& current =
        find_result(outcome, outcome.current_window_id, mode, scope);
    markers.emplace_back(new TMarker(current.window.start,
                                     current.window.width, 29));
    markers.back()->SetMarkerColor(kBlue + 2);
    markers.back()->SetMarkerSize(1.8);
    markers.back()->Draw();
    const WindowResult* best = series_best(outcome, mode, scope);
    if (best != nullptr) {
      markers.emplace_back(
          new TMarker(best->window.start, best->window.width, 24));
      markers.back()->SetMarkerColor(kRed + 1);
      markers.back()->SetMarkerSize(1.8);
      markers.back()->Draw();
    }
    TLatex note;
    note.SetNDC();
    note.SetTextSize(0.030);
    note.DrawLatex(0.12, 0.93,
                   "blue star: current; red circle: train-selected best");
  }
  report.save(canvas,
              join_path({options.output, "plots", canvas_name + ".png"}));
}

std::vector<double> parity_values(
    const SeriesSamples& samples,
    const std::vector<std::uint32_t>& event_numbers,
    const int parity) {
  const auto split = split_by_parity(samples.signal, event_numbers);
  return parity == 0 ? split.first : split.second;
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
  histograms.emplace_back(
      new TH1D(name.c_str(), (title + ";integrated signal;events").c_str(),
               120, low, high));
  auto& histogram = *histograms.back();
  histogram.SetLineColor(kBlack);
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

void draw_canonical_trends(TFile& output,
                           const ScanOptions& options,
                           const ScanOutcome& outcome,
                           ReportWriter& report) {
  output.cd();
  TCanvas canvas("canonical_candidate6_trends", "Canonical scan trends", 1500,
                 1000);
  canvas.Divide(2, 2, 0.01, 0.01);
  std::vector<double> x_full;
  std::vector<double> y_full;
  std::vector<double> x_even;
  std::vector<double> y_even;
  std::vector<double> x_odd;
  std::vector<double> y_odd;
  std::vector<double> x_noise;
  std::vector<double> y_noise;
  std::vector<double> x_mean_shift;
  std::vector<double> y_mean_shift;
  std::vector<double> x_resolution_shift;
  std::vector<double> y_resolution_shift;
  for (int window = 0; window < 72; ++window) {
    const auto& result = find_result(outcome, window, 0U, 1U);
    auto add = [window](const double value, std::vector<double>& x,
                        std::vector<double>& y) {
      if (std::isfinite(value)) {
        x.push_back(window);
        y.push_back(100.0 * value);
      }
    };
    add(result.full_resolution, x_full, y_full);
    add(result.even_resolution, x_even, y_even);
    add(result.odd_resolution, x_odd, y_odd);
    add(result.noise_fraction, x_noise, y_noise);
    add(result.odd_even_mean_shift, x_mean_shift, y_mean_shift);
    add(result.odd_even_resolution_shift, x_resolution_shift,
        y_resolution_shift);
  }
  TGraph graph_full(static_cast<int>(x_full.size()), x_full.data(),
                    y_full.data());
  TGraph graph_even(static_cast<int>(x_even.size()), x_even.data(),
                    y_even.data());
  TGraph graph_odd(static_cast<int>(x_odd.size()), x_odd.data(), y_odd.data());
  TGraph graph_noise(static_cast<int>(x_noise.size()), x_noise.data(),
                     y_noise.data());
  TGraph graph_mean_shift(static_cast<int>(x_mean_shift.size()),
                          x_mean_shift.data(), y_mean_shift.data());
  TGraph graph_resolution_shift(static_cast<int>(x_resolution_shift.size()),
                                x_resolution_shift.data(),
                                y_resolution_shift.data());
  graph_full.SetName("canonical_full_resolution");
  graph_even.SetName("canonical_even_resolution");
  graph_odd.SetName("canonical_odd_resolution");
  graph_noise.SetName("canonical_noise_fraction");
  graph_mean_shift.SetName("canonical_odd_even_mean_shift");
  graph_resolution_shift.SetName("canonical_odd_even_resolution_shift");
  graph_full.SetLineColor(kGray + 2);
  graph_full.SetMarkerColor(kGray + 2);
  graph_even.SetLineColor(kBlue + 1);
  graph_even.SetMarkerColor(kBlue + 1);
  graph_odd.SetLineColor(kRed + 1);
  graph_odd.SetMarkerColor(kRed + 1);
  for (TGraph* graph : {&graph_full, &graph_even, &graph_odd, &graph_noise,
                        &graph_mean_shift, &graph_resolution_shift}) {
    graph->SetLineWidth(2);
    graph->SetMarkerStyle(20);
    graph->SetMarkerSize(0.55);
  }

  canvas.cd(1);
  TMultiGraph resolution_graphs;
  resolution_graphs.SetTitle(
      "Final candidate6 resolution;window id;#sigma/#mu (%)");
  resolution_graphs.Add(&graph_full, "LP");
  resolution_graphs.Add(&graph_even, "LP");
  resolution_graphs.Add(&graph_odd, "LP");
  resolution_graphs.Draw("A");
  gPad->Modified();
  gPad->Update();
  TLegend resolution_legend(0.62, 0.68, 0.88, 0.88);
  resolution_legend.AddEntry(&graph_full, "all events", "lp");
  resolution_legend.AddEntry(&graph_even, "even training", "lp");
  resolution_legend.AddEntry(&graph_odd, "odd anchored", "lp");
  resolution_legend.Draw();
  TLine current_line(outcome.current_window_id, gPad->GetUymin(),
                     outcome.current_window_id, gPad->GetUymax());
  current_line.SetLineColor(kBlue + 2);
  current_line.SetLineStyle(2);
  current_line.Draw();
  TLine best_line(outcome.primary_window_id, gPad->GetUymin(),
                  outcome.primary_window_id, gPad->GetUymax());
  best_line.SetLineColor(kRed + 1);
  best_line.SetLineStyle(2);
  best_line.Draw();

  canvas.cd(2);
  gPad->SetLogy();
  graph_noise.SetTitle(
      "Pedestal variance share;window id;pedestal variance / even fit variance (%)");
  graph_noise.Draw("ALP");
  canvas.cd(3);
  graph_mean_shift.SetLineColor(kBlue + 1);
  graph_resolution_shift.SetLineColor(kRed + 1);
  TMultiGraph validation_graphs;
  validation_graphs.SetTitle(
      "Held-out odd-even changes;window id;fractional change (%)");
  validation_graphs.Add(&graph_mean_shift, "LP");
  validation_graphs.Add(&graph_resolution_shift, "LP");
  validation_graphs.Draw("A");
  TLegend validation_legend(0.57, 0.72, 0.88, 0.88);
  validation_legend.AddEntry(&graph_mean_shift, "mean shift", "lp");
  validation_legend.AddEntry(&graph_resolution_shift, "resolution shift",
                             "lp");
  validation_legend.Draw();

  canvas.cd(4);
  TLatex text;
  text.SetNDC();
  text.SetTextSize(0.041);
  text.DrawLatex(0.08, 0.90, "Window-ID ordering");
  text.SetTextSize(0.033);
  text.DrawLatex(0.08, 0.81,
                 "IDs increase first with width, then with start sample.");
  text.DrawLatex(0.08, 0.72,
                 ("Current: id " + std::to_string(outcome.current_window_id) +
                  " [3,16]")
                     .c_str());
  const auto& primary =
      find_result(outcome, outcome.primary_window_id, 0U, 1U);
  text.DrawLatex(0.08, 0.63,
                 ("Selected: id " +
                  std::to_string(outcome.primary_window_id) + " [" +
                  std::to_string(primary.window.start) + "," +
                  std::to_string(primary.window.end) + "]")
                     .c_str());
  text.DrawLatex(0.08, 0.54,
                 (std::string("Selection tier: ") +
                  (outcome.primary_used_recommended_fit
                       ? "recommended"
                       : "valid fallback"))
                     .c_str());
  text.DrawLatex(0.08, 0.45,
                 "Only even-event resolution enters the objective.");
  text.DrawLatex(0.08, 0.36,
                 "Odd fits reuse the even fit seed and fit interval.");
  text.DrawLatex(0.08, 0.27,
                 "Full-event fits are controls and do not select a window.");
  report.save(
      canvas,
      join_path({options.output, "plots", "canonical_candidate6_trends.png"}));
}

void draw_current_best_fits(TFile& output,
                            const ScanOptions& options,
                            const ScanSamples& samples,
                            const ScanOutcome& outcome,
                            ReportWriter& report) {
  output.cd();
  TCanvas canvas("canonical_current_best_fits",
                 "Canonical current and selected signal fits", 1500, 1200);
  canvas.Divide(2, 3, 0.01, 0.01);
  std::vector<std::unique_ptr<TH1D>> histograms;
  std::vector<std::unique_ptr<TF1>> functions;
  const std::array<int, 2> windows = {
      {outcome.current_window_id, outcome.primary_window_id}};
  for (std::size_t column = 0; column < windows.size(); ++column) {
    const auto& result = find_result(outcome, windows[column], 0U, 1U);
    const auto& series =
        samples.windows[static_cast<std::size_t>(windows[column])]
            .mode[0][1];
    const auto split =
        split_by_parity(series.signal, samples.signal_event_numbers);
    const std::string tag = column == 0U ? "current" : "selected";
    const std::string window_label =
        tag + " [" + std::to_string(result.window.start) + "," +
        std::to_string(result.window.end) + "]";
    canvas.cd(static_cast<int>(1U + column));
    draw_fit_distribution("canonical_" + tag + "_full",
                          window_label + " all events", series.signal,
                          result.full_fit, histograms, functions);
    canvas.cd(static_cast<int>(3U + column));
    draw_fit_distribution("canonical_" + tag + "_even",
                          window_label + " even training", split.first,
                          result.even_fit, histograms, functions);
    canvas.cd(static_cast<int>(5U + column));
    draw_fit_distribution("canonical_" + tag + "_odd",
                          window_label + " odd anchored", split.second,
                          result.odd_fit, histograms, functions);
  }
  report.save(
      canvas,
      join_path({options.output, "plots", "canonical_current_best_fits.png"}));
}

void draw_primary_scope_comparison(
    TFile& output,
    const ScanOptions& options,
    const std::vector<ScopeDefinition>& scopes,
    const ScanSamples& samples,
    const ScanOutcome& outcome,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("primary_window_scope_comparison",
                 "Primary-window scope and coefficient comparison", 1800,
                 900);
  canvas.Divide(4, 2, 0.005, 0.01);
  std::vector<std::unique_ptr<TH1D>> histograms;
  std::vector<std::unique_ptr<TF1>> functions;
  for (std::size_t mode = 0; mode < kModeCount; ++mode) {
    for (std::size_t scope = 0; scope < kScopeCount; ++scope) {
      const int pad = static_cast<int>(mode * kScopeCount + scope + 1U);
      canvas.cd(pad);
      const auto& result = find_result(
          outcome, outcome.primary_window_id, mode, scope);
      const auto& series =
          samples.windows[static_cast<std::size_t>(outcome.primary_window_id)]
              .mode[mode][scope];
      const auto even = parity_values(series, samples.signal_event_numbers, 0);
      draw_fit_distribution(
          std::string("primary_") + mode_name(mode) + "_" +
              scopes[scope].key,
          std::string(mode_name(mode)) + " " + scopes[scope].label +
              " even events",
          even, result.even_fit, histograms, functions);
    }
  }
  report.save(canvas,
              join_path({options.output, "plots",
                         "primary_window_scope_comparison.png"}));
}

void write_root_and_report(
    const ScanOptions& options,
    const PolicyDefinition& policy,
    const std::vector<ScopeDefinition>& scopes,
    const ScanSamples& samples,
    const ScanOutcome& outcome,
    const std::vector<DiagnosticChannel>& final_channels,
    const std::vector<DiagnosticChannel>& local_channels) {
  const std::string root_path =
      join_path({options.output, "cluster_window_scan.root"});
  TFile output(root_path.c_str(), "RECREATE");
  if (output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_trees(output, options, policy, scopes, samples, outcome,
                   final_channels, local_channels);
  ReportWriter report(join_path(
      {options.output, "cluster_window_optimization_report.pdf"}));
  draw_provenance_page(output, options, policy, scopes, samples, outcome,
                       report);
  draw_resolution_heatmaps(output, options, scopes, outcome, 0U, false,
                           report);
  draw_resolution_heatmaps(output, options, scopes, outcome, 1U, false,
                           report);
  draw_resolution_heatmaps(output, options, scopes, outcome, 0U, true,
                           report);
  draw_resolution_heatmaps(output, options, scopes, outcome, 1U, true,
                           report);
  draw_canonical_trends(output, options, outcome, report);
  draw_current_best_fits(output, options, samples, outcome, report);
  draw_primary_scope_comparison(output, options, scopes, samples, outcome,
                                report);
  report.finish();
  output.Write();
  output.Close();
}

int run(const ScanOptions& options) {
  create_directories(options.output);
  create_directories(join_path({options.output, "plots"}));
  const auto windows = adc_window_optimization::enumerate_windows(
      options.scan_start_min, options.scan_start_max, options.maximum_width);
  const auto mapping = read_mapping(options.mapping);
  const DiagnosticOptions diagnostic = make_diagnostic_options(options);
  auto coefficient_sets = load_coefficient_sets(diagnostic, mapping);
  const PolicyDefinition policy = make_frozen_policy(
      diagnostic, coefficient_sets.first, coefficient_sets.second);
  const auto scopes = make_scopes(options, policy);
  ScanSamples samples;
  samples.windows.resize(windows.size());
  const std::size_t reserve_signal =
      options.max_events >= 0
          ? static_cast<std::size_t>(options.max_events / 2 + 1000)
          : 50000U;
  const std::size_t reserve_pedestal =
      options.max_events >= 0
          ? static_cast<std::size_t>(options.max_events / 2 + 1000)
          : 7000U;
  reserve_samples(samples, reserve_signal, reserve_pedestal);
  scan_run(options, options.signal_run, true, windows, scopes, policy,
           coefficient_sets.first, coefficient_sets.second, samples);
  scan_run(options, options.pedestal_run, false, windows, scopes, policy,
           coefficient_sets.first, coefficient_sets.second, samples);
  const auto outcome = analyze(options, windows, samples);
  write_scan_csv(options, policy, scopes, samples, outcome);
  write_best_csv(options, scopes, outcome);
  write_channel_policy_csv(options, policy, coefficient_sets.first,
                           coefficient_sets.second);
  write_summary(options, policy, scopes, samples, outcome);
  write_root_and_report(options, policy, scopes, samples, outcome,
                        coefficient_sets.first, coefficient_sets.second);
  std::cout << "Primary window: [" << find_result(
                   outcome, outcome.primary_window_id, 0U, 1U)
                   .window.start
            << ',' << find_result(outcome, outcome.primary_window_id, 0U, 1U)
                          .window.end
            << "]\n";
  return 0;
}

}  // namespace cluster_window_optimizer

int main(int argc, char** argv) {
  try {
    const auto parsed = cluster_window_optimizer::parse_options(argc, argv);
    if (parsed.second) {
      cluster_window_optimizer::print_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return cluster_window_optimizer::run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
