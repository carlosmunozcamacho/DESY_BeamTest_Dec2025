/**
 * @file evaluate_phase_corrected_cluster.cpp
 * @brief Evaluate phase-tagged channel corrections in reassociated clusters.
 *
 * Inputs are raw signal and pedestal ROOT runs, detector/run maps, frozen
 * channel policy and neighbor calibration tables, the baseline scan, and the
 * selected reassociated-cluster reference.  The output directory receives
 * phase, crystal, cluster, and event CSV tables plus ROOT/PDF reports, plots,
 * bootstrap comparisons, and summary text.
 *
 * Build/run from the project root with
 * `make build/evaluate_phase_corrected_cluster` and
 * `./run_phase_corrected_cluster.sh [options]`.  This is a split-sample
 * correction study for comparing candidate estimators, not nominal energy
 * reconstruction.
 */
#define TIMESTAMP_AUDIT_NO_MAIN
#include "audit_timestamps.cpp"
#undef TIMESTAMP_AUDIT_NO_MAIN

#include "phase_correction.hpp"
#include "reassociated_cluster_optimization.hpp"

#include <TGraph.h>
#include <TGraphErrors.h>
#include <TProfile.h>

#include <random>

namespace phase_cluster_study {

namespace audit = timestamp_audit_app;
namespace optimization = reassociated_cluster_optimization;

constexpr std::size_t kEstimatorCount = 5U;
constexpr std::size_t kSplitCount = 3U;
constexpr std::size_t kPhaseModeCount = 2U;
constexpr int kChannelsPerCrystal = 16;

enum class Estimator : std::size_t {
  production_dual = 0U,
  matched_dual = 1U,
  phase_dual = 2U,
  matched_box3_16 = 3U,
  phase_box3_16 = 4U
};

enum class PhaseMode : std::size_t { dual = 0U, box3_16 = 1U };

struct Options {
  audit::Options audit;
  std::string run_map = "config/calibration_runs.csv";
  std::string baseline_reference =
      "outputs/run411_reassociated_cluster_optimization_strict/"
      "candidate_results.csv";
  std::string policy_label = "recommended_res15";
  std::int64_t macroblock_width = 200;
  int bootstrap_replicates = 500;
  std::uint32_t random_seed = 411430U;
  double calibration_target = 1970.50272146;

  Options() {
    audit.output = "outputs/run411_phase_corrected_3x3_strict";
  }
};

struct ChannelPhaseModel {
  MappingRow mapping;
  int detector_channel = -1;
  int run = -1;
  int window_start = -1;
  int window_end = -1;
  bool frozen_enabled = false;
  bool eligible = false;
  bool phase_scale_fitted = false;
  std::array<std::size_t, kSplitCount> entries{{0U, 0U, 0U}};
  std::array<std::size_t, kSplitCount> early_entries{{0U, 0U, 0U}};
  std::array<std::size_t, kSplitCount> late_entries{{0U, 0U, 0U}};
  std::array<std::size_t, kSplitCount> other_entries{{0U, 0U, 0U}};
  GaussianFitResult development_raw_fit;
  GaussianFitResult development_early_fit;
  GaussianFitResult development_late_fit;
  GaussianFitResult development_corrected_fit;
  std::array<GaussianFitResult, kSplitCount> raw_fits;
  std::array<GaussianFitResult, kSplitCount> corrected_fits;
  double phase_scale = std::numeric_limits<double>::quiet_NaN();
  double phase_scale_error = std::numeric_limits<double>::quiet_NaN();
  double production_coefficient = std::numeric_limits<double>::quiet_NaN();
  double matched_raw_coefficient = std::numeric_limits<double>::quiet_NaN();
  double phase_coefficient = std::numeric_limits<double>::quiet_NaN();
  std::array<std::vector<double>, kSplitCount> raw_values;
  std::array<std::vector<double>, kSplitCount> corrected_values;
  std::vector<double> development_early_values;
  std::vector<double> development_late_values;
};

struct PhaseCalibration {
  PhaseMode mode = PhaseMode::dual;
  std::string key;
  std::string label;
  std::array<ChannelPhaseModel, audit::kDetectorChannelCount> channels;
  bool eligible = false;
  int enabled_channels = 0;
};

using TagCounts = std::array<std::uint8_t, audit::kCrystalCount>;

struct TagFragment {
  TagCounts late{};
  TagCounts total{};
};

using TagFragmentRow = std::array<TagFragment, audit::kFpgaCount>;

struct TagFragmentRun {
  std::vector<TagFragmentRow> rows;
};

struct MultiFragmentRun {
  std::array<audit::FragmentRun, kEstimatorCount> estimators;
  TagFragmentRun tags;
};

struct EventRecord {
  std::int64_t trigger_id = -1;
  std::size_t split = 0U;
  std::array<double, kEstimatorCount> cluster{};
  std::array<audit::CrystalSignals, kEstimatorCount> crystal;
  TagCounts late{};
  TagCounts total{};
};

struct EstimatorEvaluation {
  Estimator estimator = Estimator::production_dual;
  std::string key;
  std::string label;
  double pedestal_bias = std::numeric_limits<double>::quiet_NaN();
  std::array<std::vector<double>, kSplitCount> signal_values;
  std::array<std::vector<double>, kSplitCount> pedestal_values;
  std::vector<double> full_signal_values;
  GaussianFitResult full_fit;
  std::array<GaussianFitResult, kSplitCount> fits;
  double full_resolution = std::numeric_limits<double>::quiet_NaN();
  double full_robust_resolution = std::numeric_limits<double>::quiet_NaN();
  std::array<double, kSplitCount> resolution;
  std::array<double, kSplitCount> robust_resolution;
  std::array<double, kSplitCount> pedestal_mean;
  std::array<double, kSplitCount> pedestal_rms;
  std::array<double, kSplitCount> pedestal_r68;

  EstimatorEvaluation() {
    resolution.fill(std::numeric_limits<double>::quiet_NaN());
    robust_resolution.fill(std::numeric_limits<double>::quiet_NaN());
    pedestal_mean.fill(std::numeric_limits<double>::quiet_NaN());
    pedestal_rms.fill(std::numeric_limits<double>::quiet_NaN());
    pedestal_r68.fill(std::numeric_limits<double>::quiet_NaN());
  }
};

struct BootstrapResult {
  double observed = std::numeric_limits<double>::quiet_NaN();
  double lower = std::numeric_limits<double>::quiet_NaN();
  double upper = std::numeric_limits<double>::quiet_NaN();
  int replicates = 0;
};

struct BaselineReference {
  bool available = false;
  double pedestal_bias = std::numeric_limits<double>::quiet_NaN();
  std::array<std::size_t, kSplitCount> entries{{0U, 0U, 0U}};
  std::array<double, kSplitCount> resolution;
  std::array<double, kSplitCount> pedestal_rms;

  BaselineReference() {
    resolution.fill(std::numeric_limits<double>::quiet_NaN());
    pedestal_rms.fill(std::numeric_limits<double>::quiet_NaN());
  }
};

const std::array<int, 9>& three_by_three_crystals() {
  static const std::array<int, 9> crystals{{6, 7, 8, 11, 12, 13, 16, 17, 18}};
  return crystals;
}

bool in_three_by_three(const int crystal) {
  const auto& crystals = three_by_three_crystals();
  return std::find(crystals.begin(), crystals.end(), crystal) != crystals.end();
}

std::size_t estimator_index(const Estimator estimator) {
  return static_cast<std::size_t>(estimator);
}

std::size_t phase_mode_index(const PhaseMode mode) {
  return static_cast<std::size_t>(mode);
}

std::size_t split_index(const std::int64_t trigger_id,
                        const std::int64_t macroblock_width) {
  const auto split =
      optimization::macroblock_split(trigger_id, macroblock_width);
  if (split == optimization::DatasetSplit::development) {
    return 0U;
  }
  if (split == optimization::DatasetSplit::validation) {
    return 1U;
  }
  return 2U;
}

const char* split_name(const std::size_t split) {
  if (split == 0U) {
    return "development";
  }
  if (split == 1U) {
    return "validation";
  }
  if (split == 2U) {
    return "lockbox";
  }
  throw std::out_of_range("invalid split index");
}

std::pair<int, int> window_for(const PhaseMode mode,
                               const int crystal,
                               const Options& options) {
  if (mode == PhaseMode::box3_16) {
    return {3, 16};
  }
  if (crystal == options.audit.central_crystal) {
    return {options.audit.central_window_start,
            options.audit.central_window_end};
  }
  return {options.audit.neighbor_window_start,
          options.audit.neighbor_window_end};
}

std::pair<Options, bool> parse_options(const int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    const auto value = [&](const std::string&) {
      return require_value(argc, argv, index);
    };
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--mapping") {
      options.audit.mapping = value(argument);
    } else if (argument == "--run-map") {
      options.run_map = value(argument);
    } else if (argument == "--channel-policy") {
      options.audit.channel_policy = value(argument);
    } else if (argument == "--neighbor-calibration") {
      options.audit.neighbor_calibration = value(argument);
    } else if (argument == "--baseline-scan") {
      options.audit.baseline_scan = value(argument);
    } else if (argument == "--baseline-reference") {
      options.baseline_reference = value(argument);
    } else if (argument == "--policy-label") {
      options.policy_label = value(argument);
    } else if (argument == "--input-template") {
      options.audit.input_template = value(argument);
    } else if (argument == "--output") {
      options.audit.output = value(argument);
      options.audit.output_explicit = true;
    } else if (argument == "--tree") {
      options.audit.tree = value(argument);
    } else if (argument == "--signal-run") {
      options.audit.signal_run = parse_int(value(argument), argument);
    } else if (argument == "--pedestal-run") {
      options.audit.pedestal_run = parse_int(value(argument), argument);
    } else if (argument == "--reference-fpga") {
      options.audit.reference_fpga = parse_int(value(argument), argument);
    } else if (argument == "--central-crystal") {
      options.audit.central_crystal = parse_int(value(argument), argument);
    } else if (argument == "--macroblock-width") {
      options.macroblock_width = std::stoll(value(argument));
    } else if (argument == "--bootstrap-replicates") {
      options.bootstrap_replicates = parse_int(value(argument), argument);
    } else if (argument == "--random-seed") {
      options.random_seed = static_cast<std::uint32_t>(
          std::stoul(value(argument)));
    } else if (argument == "--calibration-target") {
      options.calibration_target = parse_double(value(argument), argument);
    } else if (argument == "--max-events") {
      options.audit.max_events = std::stoll(value(argument));
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (options.audit.central_crystal != 12) {
    throw std::runtime_error("this study currently requires central crystal 12");
  }
  options.audit.neighbors = {6, 7, 8, 11, 13, 16, 17, 18};
  options.audit.candidate_neighbors = {7, 8, 11, 16, 18};
  options.audit.central_window_start = 5;
  options.audit.central_window_end = 14;
  options.audit.neighbor_window_start = 6;
  options.audit.neighbor_window_end = 9;
  options.audit.neighbor_window_id = 48;
  options.audit.pedestal_samples = 3;
  options.audit.fit_window_sigma = 2.0;
  if (options.macroblock_width <= 0 || options.bootstrap_replicates < 0 ||
      !(options.calibration_target > 0.0) ||
      !std::isfinite(options.calibration_target)) {
    throw std::runtime_error("invalid phase-cluster study configuration");
  }
  if (options.audit.max_events == 0 || options.audit.max_events < -1) {
    throw std::runtime_error("--max-events must be positive or -1");
  }
  if (options.audit.max_events >= 0 && !options.audit.output_explicit) {
    throw std::runtime_error(
        "--max-events requires an explicit diagnostic output directory");
  }
  return {options, help};
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "Evaluate per-channel phase correction in a timestamp-reassociated "
         "3x3 cluster.\n\n"
      << "  --mapping FILE\n"
      << "  --run-map FILE\n"
      << "  --channel-policy FILE\n"
      << "  --neighbor-calibration FILE\n"
      << "  --baseline-scan FILE\n"
      << "  --baseline-reference FILE\n"
      << "  --policy-label NAME\n"
      << "  --input-template PATH\n"
      << "  --output DIR\n"
      << "  --signal-run N\n"
      << "  --pedestal-run N\n"
      << "  --macroblock-width N\n"
      << "  --bootstrap-replicates N\n"
      << "  --random-seed N\n"
      << "  --calibration-target X\n"
      << "  --max-events N\n"
      << "  --help\n";
}

double robust_resolution(const std::vector<double>& values) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const auto robust = optimization::robust_location_scale(values);
  return robust.median > 0.0
             ? robust.r68 / robust.median
             : std::numeric_limits<double>::quiet_NaN();
}

std::pair<double, double> mean_rms(const std::vector<double>& values) {
  if (values.empty()) {
    return {std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::quiet_NaN()};
  }
  optimization::RunningMoments moments;
  for (const double value : values) {
    moments.add(value);
  }
  return {moments.mean(), moments.population_rms()};
}

std::vector<ChannelData> make_calibration_channels(
    const std::vector<MappingRow>& mapping) {
  std::vector<ChannelData> channels(mapping.size());
  for (std::size_t index = 0U; index < mapping.size(); ++index) {
    channels[index].map = mapping[index];
  }
  return channels;
}

void initialize_phase_calibration(
    PhaseCalibration& calibration,
    const PhaseMode mode,
    const audit::CalibrationModel& production,
    const Options& options) {
  calibration.mode = mode;
  calibration.key = mode == PhaseMode::dual ? "dual_window" : "box3_16";
  calibration.label = mode == PhaseMode::dual
                          ? "Optimized dual window: c12 [5,14], ring [6,9]"
                          : "Legacy common box [3,16]";
  for (int detector = 0; detector < audit::kDetectorChannelCount; ++detector) {
    auto& model = calibration.channels[static_cast<std::size_t>(detector)];
    const auto& channel = production.channels[static_cast<std::size_t>(detector)];
    model.mapping = channel.mapping;
    model.detector_channel = detector;
    model.frozen_enabled = channel.enabled && in_three_by_three(channel.mapping.crystal);
    model.production_coefficient = channel.coefficient;
    const auto window = window_for(mode, channel.mapping.crystal, options);
    model.window_start = window.first;
    model.window_end = window.second;
  }
}

void fit_channel_phase_model(
    ChannelPhaseModel& model,
    const std::vector<std::uint32_t>& event_numbers,
    const std::vector<StoredWaveform>& waveforms,
    const Options& options,
    const std::string& key) {
  if (event_numbers.size() != waveforms.size()) {
    throw std::runtime_error("calibration waveform/event mismatch");
  }
  std::array<std::vector<double>, kSplitCount> early;
  std::array<std::vector<double>, kSplitCount> late;
  for (std::size_t event = 0U; event < waveforms.size(); ++event) {
    const std::size_t split = split_index(
        static_cast<std::int64_t>(event_numbers[event]),
        options.macroblock_width);
    const auto& waveform = waveforms[event];
    const double raw = adc_calibration::integrate_signal(
        waveform.data(), model.window_start, model.window_end,
        options.audit.pedestal_samples);
    const int peak = phase_correction::first_argmax_sample(waveform);
    const auto tag = phase_correction::phase_tag_from_peak_sample(peak);
    model.raw_values[split].push_back(raw);
    ++model.entries[split];
    if (tag == phase_correction::PhaseTag::early) {
      early[split].push_back(raw);
      ++model.early_entries[split];
    } else if (tag == phase_correction::PhaseTag::late) {
      late[split].push_back(raw);
      ++model.late_entries[split];
    } else {
      ++model.other_entries[split];
    }
  }

  const std::string stem = "phase_calibration_" + key + "_c" +
                           std::to_string(model.mapping.crystal) + "_s" +
                           std::to_string(model.mapping.sipm);
  model.development_raw_fit = fit_high_energy_peak(
      model.raw_values[0], options.audit.fit_window_sigma, stem + "_raw_dev");
  model.raw_fits[0] = model.development_raw_fit;
  if (model.development_raw_fit.valid) {
    model.development_early_fit = fit_high_energy_peak(
        early[0], options.audit.fit_window_sigma, stem + "_early_dev",
        &model.development_raw_fit);
    model.development_late_fit = fit_high_energy_peak(
        late[0], options.audit.fit_window_sigma, stem + "_late_dev",
        &model.development_raw_fit);
  }
  model.development_early_values = early[0];
  model.development_late_values = late[0];
  if (model.development_early_fit.valid && model.development_late_fit.valid) {
    model.phase_scale = phase_correction::phase_scale(
        model.development_early_fit.mean, model.development_late_fit.mean);
    const double early_relative = model.development_early_fit.mean_error /
                                  model.development_early_fit.mean;
    const double late_relative = model.development_late_fit.mean_error /
                                 model.development_late_fit.mean;
    model.phase_scale_error = model.phase_scale *
        std::sqrt(early_relative * early_relative +
                  late_relative * late_relative);
    model.phase_scale_fitted = true;
  }
  if (!model.phase_scale_fitted) {
    // Preserve the frozen channel mask and avoid inventing a pooled scale.
    // This matches the earlier single-crystal study: an unfittable phase
    // population receives the identity correction and remains explicit in
    // phase_calibration.csv.
    model.phase_scale = 1.0;
  }
  if (std::isfinite(model.phase_scale) && model.phase_scale > 0.0) {
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      model.corrected_values[split].reserve(model.raw_values[split].size());
    }
    for (std::size_t event = 0U; event < waveforms.size(); ++event) {
      const std::size_t split = split_index(
          static_cast<std::int64_t>(event_numbers[event]),
          options.macroblock_width);
      const auto tag = phase_correction::phase_tag(waveforms[event]);
      const double raw = adc_calibration::integrate_signal(
          waveforms[event].data(), model.window_start, model.window_end,
          options.audit.pedestal_samples);
      model.corrected_values[split].push_back(
          phase_correction::apply(raw, tag, model.phase_scale));
    }
    model.development_corrected_fit = fit_high_energy_peak(
        model.corrected_values[0], options.audit.fit_window_sigma,
        stem + "_corrected_dev",
        model.development_raw_fit.valid ? &model.development_raw_fit : nullptr);
    model.corrected_fits[0] = model.development_corrected_fit;
  }
  model.eligible = model.development_raw_fit.valid &&
                   model.development_corrected_fit.valid &&
                   std::isfinite(model.phase_scale) &&
                   model.phase_scale > 0.0;
  if (model.eligible) {
    model.matched_raw_coefficient = phase_correction::matched_coefficient(
        options.calibration_target, model.development_raw_fit.mean);
    model.phase_coefficient = phase_correction::matched_coefficient(
        options.calibration_target, model.development_corrected_fit.mean);
  }
  for (std::size_t split = 1U; split < kSplitCount; ++split) {
    model.raw_fits[split] = fit_high_energy_peak(
        model.raw_values[split], options.audit.fit_window_sigma,
        stem + "_raw_" + split_name(split),
        model.development_raw_fit.valid ? &model.development_raw_fit : nullptr);
    if (!model.corrected_values[split].empty()) {
      model.corrected_fits[split] = fit_high_energy_peak(
          model.corrected_values[split], options.audit.fit_window_sigma,
          stem + "_corrected_" + split_name(split),
          model.development_corrected_fit.valid
              ? &model.development_corrected_fit
              : nullptr);
    }
  }
}

std::array<PhaseCalibration, kPhaseModeCount> train_phase_calibrations(
    const Options& options,
    const audit::CalibrationModel& production) {
  // ROOT 6.22 can emit spurious global-list cleanup errors when many local,
  // uniquely named anchored fits are performed in one process. The fit status
  // and covariance are checked explicitly below, so suppress only ROOT's
  // cleanup diagnostics during this bounded training stage.
  const int previous_error_level = gErrorIgnoreLevel;
  gErrorIgnoreLevel = kFatal;
  std::array<PhaseCalibration, kPhaseModeCount> calibrations;
  initialize_phase_calibration(calibrations[0], PhaseMode::dual, production,
                               options);
  initialize_phase_calibration(calibrations[1], PhaseMode::box3_16, production,
                               options);
  const auto mapping = read_mapping(options.audit.mapping);
  const auto run_specs = read_run_map(options.run_map);
  std::map<int, int> run_by_crystal;
  for (const auto& spec : run_specs) {
    run_by_crystal.emplace(spec.crystal, spec.run);
  }
  for (const int crystal : three_by_three_crystals()) {
    const int run = run_by_crystal.at(crystal);
    ::Options calibration_options;
    calibration_options.mapping = options.audit.mapping;
    calibration_options.run_map = options.run_map;
    calibration_options.input_template = options.audit.input_template;
    calibration_options.tree = options.audit.tree;
    calibration_options.window_start = 3;
    calibration_options.window_end = 16;
    calibration_options.pedestal_samples = options.audit.pedestal_samples;
    calibration_options.fit_window_sigma = options.audit.fit_window_sigma;
    calibration_options.max_events = options.audit.max_events;
    calibration_options.output = options.audit.output;
    calibration_options.output_explicit = true;
    auto channels = make_calibration_channels(mapping);
    const RunResult centered = process_run(
        calibration_options, RunSpec{run, crystal}, channels);
    for (const std::size_t detector : centered.channels) {
      for (auto& calibration : calibrations) {
        auto& model = calibration.channels[detector];
        model.run = run;
        fit_channel_phase_model(
            model, centered.event_numbers, channels[detector].event_waveforms,
            options, calibration.key);
      }
    }
  }
  for (auto& calibration : calibrations) {
    calibration.eligible = true;
    for (const int crystal : three_by_three_crystals()) {
      for (int sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
        const auto& model = calibration.channels[
            static_cast<std::size_t>(kChannelsPerCrystal * crystal + sipm)];
        if (model.frozen_enabled) {
          ++calibration.enabled_channels;
          calibration.eligible = calibration.eligible && model.eligible;
        }
      }
    }
  }
  gErrorIgnoreLevel = previous_error_level;
  return calibrations;
}

MultiFragmentRun scan_multi_fragments(
    const Options& options,
    const audit::TimestampRun& timestamp_run,
    const audit::CalibrationModel& production,
    const std::array<PhaseCalibration, kPhaseModeCount>& phase_calibrations) {
  MultiFragmentRun result;
  for (auto& estimator : result.estimators) {
    estimator.run = timestamp_run.run;
    estimator.rows.resize(
        static_cast<std::size_t>(timestamp_run.processed_entries));
  }
  result.tags.rows.resize(
      static_cast<std::size_t>(timestamp_run.processed_entries));

  std::unique_ptr<TFile> input(
      TFile::Open(timestamp_run.input_file.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open ROOT file: " +
                             timestamp_run.input_file);
  }
  TTree* tree = nullptr;
  input->GetObject(options.audit.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("cannot find tree '" + options.audit.tree + "'");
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
  audit::TimestampArray timestamps{};
  std::uint32_t num_samples = 0U;
  std::array<std::uint32_t,
             audit::kHardwareChannelCount * adc_calibration::kNumSamples>
      adc{};
  std::array<std::uint32_t,
             audit::kHardwareChannelCount * adc_calibration::kNumSamples>
      tot{};
  std::array<std::uint32_t,
             audit::kHardwareChannelCount * adc_calibration::kNumSamples>
      hamming{};
  std::array<Bool_t, audit::kHardwareChannelCount> good{};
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
    for (std::size_t estimator = 0U; estimator < kEstimatorCount;
         ++estimator) {
      auto& fragments =
          result.estimators[estimator].rows[static_cast<std::size_t>(entry)];
      for (std::size_t fpga = 0U; fpga < audit::kFpgaCount; ++fpga) {
        fragments[fpga].source_entry = entry;
        fragments[fpga].source_event_number = event_number;
        fragments[fpga].trigger_id = timestamp_row.trigger_id[fpga];
        fragments[fpga].bad_num_samples =
            num_samples <
            static_cast<std::uint32_t>(adc_calibration::kNumSamples);
      }
    }

    for (const auto& channel : production.channels) {
      if (!channel.enabled) {
        continue;
      }
      const int fpga_number = channel.mapping.fpga;
      if (fpga_number < 0 ||
          fpga_number >= static_cast<int>(audit::kFpgaCount)) {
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
      for (std::size_t estimator = 0U; estimator < kEstimatorCount;
           ++estimator) {
        auto& fragment = result.estimators[estimator]
                             .rows[static_cast<std::size_t>(entry)][fpga];
        fragment.bad_channel = fragment.bad_channel || !good[hardware];
        for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
          const std::size_t cell = offset + static_cast<std::size_t>(sample);
          fragment.has_tot = fragment.has_tot || tot[cell] != 0U;
          fragment.has_hamming =
              fragment.has_hamming || hamming[cell] != 0U;
          fragment.saturated =
              fragment.saturated || adc[cell] >= kAdcSaturation;
        }
      }

      const int crystal = channel.mapping.crystal;
      if (!in_three_by_three(crystal)) {
        continue;
      }
      const int detector = kChannelsPerCrystal * crystal +
                           channel.mapping.sipm;
      const auto& dual = phase_calibrations[phase_mode_index(PhaseMode::dual)]
                             .channels[static_cast<std::size_t>(detector)];
      const auto& legacy =
          phase_calibrations[phase_mode_index(PhaseMode::box3_16)]
              .channels[static_cast<std::size_t>(detector)];
      if (!dual.eligible || !legacy.eligible) {
        throw std::runtime_error("enabled channel has no frozen phase model");
      }
      const auto tag = phase_correction::phase_tag(
          adc.data() + offset,
          static_cast<std::size_t>(adc_calibration::kNumSamples));
      auto& tag_fragment =
          result.tags.rows[static_cast<std::size_t>(entry)][fpga];
      ++tag_fragment.total[static_cast<std::size_t>(crystal)];
      if (tag == phase_correction::PhaseTag::late) {
        ++tag_fragment.late[static_cast<std::size_t>(crystal)];
      }
      const double raw_dual = adc_calibration::integrate_signal(
          adc.data() + offset, dual.window_start, dual.window_end,
          options.audit.pedestal_samples);
      const double raw_legacy = adc_calibration::integrate_signal(
          adc.data() + offset, legacy.window_start, legacy.window_end,
          options.audit.pedestal_samples);
      const std::array<double, kEstimatorCount> signals{{
          channel.coefficient * raw_dual,
          dual.matched_raw_coefficient * raw_dual,
          dual.phase_coefficient *
              phase_correction::apply(raw_dual, tag, dual.phase_scale),
          legacy.matched_raw_coefficient * raw_legacy,
          legacy.phase_coefficient *
              phase_correction::apply(raw_legacy, tag, legacy.phase_scale)}};
      for (std::size_t estimator = 0U; estimator < kEstimatorCount;
           ++estimator) {
        result.estimators[estimator]
            .rows[static_cast<std::size_t>(entry)][fpga]
            .crystal_signal[static_cast<std::size_t>(crystal)] +=
            signals[estimator];
      }
    }

    for (std::size_t estimator = 0U; estimator < kEstimatorCount;
         ++estimator) {
      auto& fragments =
          result.estimators[estimator].rows[static_cast<std::size_t>(entry)];
      for (std::size_t fpga = 0U; fpga < audit::kFpgaCount; ++fpga) {
        for (const int crystal : three_by_three_crystals()) {
          fragments[fpga].crystal_signal[static_cast<std::size_t>(crystal)] *=
              production.correction_per_crystal[
                  static_cast<std::size_t>(crystal)];
        }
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

std::array<audit::AssemblyData, kEstimatorCount> assemble_estimators(
    const Options& options,
    const audit::TimestampRun& timestamps,
    const MultiFragmentRun& fragments) {
  std::array<audit::AssemblyData, kEstimatorCount> result;
  for (std::size_t estimator = 0U; estimator < kEstimatorCount; ++estimator) {
    auto pair = audit::assemble_run(
        options.audit, timestamps, fragments.estimators[estimator]);
    result[estimator] = std::move(pair.second);
  }
  return result;
}

void assert_aligned(
    const std::array<audit::AssemblyData, kEstimatorCount>& assemblies) {
  const auto& reference = assemblies[0].events;
  for (std::size_t estimator = 1U; estimator < kEstimatorCount; ++estimator) {
    const auto& candidate = assemblies[estimator].events;
    if (candidate.size() != reference.size()) {
      throw std::runtime_error("estimator event counts are not aligned");
    }
    for (std::size_t event = 0U; event < reference.size(); ++event) {
      if (candidate[event].trigger_id != reference[event].trigger_id ||
          candidate[event].source_entry != reference[event].source_entry ||
          candidate[event].selected != reference[event].selected ||
          candidate[event].bad_num_samples != reference[event].bad_num_samples ||
          candidate[event].bad_channel != reference[event].bad_channel ||
          candidate[event].has_tot != reference[event].has_tot ||
          candidate[event].has_hamming != reference[event].has_hamming ||
          candidate[event].saturated != reference[event].saturated) {
        throw std::runtime_error("estimator event selections/provenance differ");
      }
    }
  }
}

TagFragment assembled_tags(const audit::AssembledEvent& event,
                           const TagFragmentRun& tags) {
  TagFragment result;
  for (std::size_t fpga = 0U; fpga < audit::kFpgaCount; ++fpga) {
    const long long source = event.source_entry[fpga];
    if (source < 0 || source >= static_cast<long long>(tags.rows.size())) {
      throw std::runtime_error("tag source entry is outside the scan");
    }
    const auto& fragment = tags.rows[static_cast<std::size_t>(source)][fpga];
    for (const int crystal : three_by_three_crystals()) {
      const std::size_t index = static_cast<std::size_t>(crystal);
      result.late[index] = static_cast<std::uint8_t>(
          result.late[index] + fragment.late[index]);
      result.total[index] = static_cast<std::uint8_t>(
          result.total[index] + fragment.total[index]);
    }
  }
  return result;
}

double cluster_sum(const audit::CrystalSignals& signals) {
  double result = 0.0;
  for (const int crystal : three_by_three_crystals()) {
    result += signals[static_cast<std::size_t>(crystal)];
  }
  return result;
}

std::vector<EventRecord> make_event_records(
    const std::array<audit::AssemblyData, kEstimatorCount>& assemblies,
    const TagFragmentRun& tags,
    const Options& options) {
  assert_aligned(assemblies);
  std::vector<EventRecord> result;
  result.reserve(assemblies[0].events.size());
  for (std::size_t event = 0U; event < assemblies[0].events.size(); ++event) {
    const auto& reference = assemblies[0].events[event];
    if (!reference.selected) {
      continue;
    }
    EventRecord record;
    record.trigger_id = reference.trigger_id;
    record.split = split_index(reference.trigger_id, options.macroblock_width);
    const TagFragment phase_tags = assembled_tags(reference, tags);
    record.late = phase_tags.late;
    record.total = phase_tags.total;
    for (std::size_t estimator = 0U; estimator < kEstimatorCount; ++estimator) {
      record.crystal[estimator] = assemblies[estimator]
                                      .events[event]
                                      .crystal_signal;
      record.cluster[estimator] = cluster_sum(record.crystal[estimator]);
    }
    result.push_back(std::move(record));
  }
  return result;
}

std::array<EstimatorEvaluation, kEstimatorCount> evaluate_estimators(
    const Options& options,
    const std::vector<EventRecord>& signal,
    const std::vector<EventRecord>& pedestal) {
  const std::array<std::string, kEstimatorCount> keys{{
      "production_dual", "matched_dual", "phase_dual",
      "matched_box3_16", "phase_box3_16"}};
  const std::array<std::string, kEstimatorCount> labels{{
      "Exact production dual-window baseline",
      "Matched uncorrected dual-window",
      "Phase-corrected optimized dual-window",
      "Matched uncorrected box [3,16]",
      "Phase-corrected box [3,16]"}};
  std::array<EstimatorEvaluation, kEstimatorCount> result;
  for (std::size_t estimator = 0U; estimator < kEstimatorCount; ++estimator) {
    auto& evaluation = result[estimator];
    evaluation.estimator = static_cast<Estimator>(estimator);
    evaluation.key = keys[estimator];
    evaluation.label = labels[estimator];
    std::array<std::vector<double>, kSplitCount> raw_pedestal;
    for (const auto& event : pedestal) {
      raw_pedestal[event.split].push_back(event.cluster[estimator]);
    }
    evaluation.pedestal_bias = mean_rms(raw_pedestal[0]).first;
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      evaluation.pedestal_values[split].reserve(raw_pedestal[split].size());
      for (const double value : raw_pedestal[split]) {
        evaluation.pedestal_values[split].push_back(
            value - evaluation.pedestal_bias);
      }
      const auto moments = mean_rms(evaluation.pedestal_values[split]);
      evaluation.pedestal_mean[split] = moments.first;
      evaluation.pedestal_rms[split] = moments.second;
      evaluation.pedestal_r68[split] =
          optimization::robust_location_scale(
              evaluation.pedestal_values[split]).r68;
    }
    for (const auto& event : signal) {
      evaluation.signal_values[event.split].push_back(
          event.cluster[estimator] - evaluation.pedestal_bias);
      evaluation.full_signal_values.push_back(
          event.cluster[estimator] - evaluation.pedestal_bias);
    }
    evaluation.full_fit = fit_high_energy_peak(
        evaluation.full_signal_values, options.audit.fit_window_sigma,
        "phase_cluster_" + evaluation.key + "_full");
    evaluation.full_resolution =
        cluster_diagnostics_app::gaussian_resolution(evaluation.full_fit);
    evaluation.full_robust_resolution =
        robust_resolution(evaluation.full_signal_values);
    evaluation.fits[0] = fit_high_energy_peak(
        evaluation.signal_values[0], options.audit.fit_window_sigma,
        "phase_cluster_" + evaluation.key + "_development");
    for (std::size_t split = 1U; split < kSplitCount; ++split) {
      evaluation.fits[split] = fit_high_energy_peak(
          evaluation.signal_values[split], options.audit.fit_window_sigma,
          "phase_cluster_" + evaluation.key + "_" + split_name(split),
          evaluation.fits[0].valid ? &evaluation.fits[0] : nullptr);
    }
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      evaluation.resolution[split] =
          cluster_diagnostics_app::gaussian_resolution(evaluation.fits[split]);
      evaluation.robust_resolution[split] =
          robust_resolution(evaluation.signal_values[split]);
    }
  }
  return result;
}

BaselineReference read_baseline_reference(const Options& options) {
  BaselineReference result;
  if (options.audit.max_events >= 0 || options.baseline_reference.empty()) {
    return result;
  }
  std::ifstream input(options.baseline_reference);
  if (!input) {
    throw std::runtime_error("cannot open baseline reference: " +
                             options.baseline_reference);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty baseline reference: " +
                             options.baseline_reference);
  }
  const auto header = split_csv(line);
  const auto columns = audit::csv_columns(header, options.baseline_reference);
  for (const std::string column :
       {"key", "development_sigma_over_mean",
        "validation_sigma_over_mean", "lockbox_sigma_over_mean",
        "pedestal_bias", "development_events", "validation_events",
        "lockbox_events",
        "development_pedestal_rms", "validation_pedestal_rms",
        "lockbox_pedestal_rms"}) {
    audit::required_column(columns, column, options.baseline_reference);
  }
  while (std::getline(input, line)) {
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != header.size()) {
      throw std::runtime_error("malformed baseline reference row");
    }
    const auto field = [&](const std::string& name) -> const std::string& {
      return fields[audit::required_column(columns, name,
                                            options.baseline_reference)];
    };
    if (field("key") != "full3x3") {
      continue;
    }
    result.pedestal_bias = audit::csv_number(field("pedestal_bias"), line);
    result.entries[0] = static_cast<std::size_t>(
        std::stoull(field("development_events")));
    result.entries[1] = static_cast<std::size_t>(
        std::stoull(field("validation_events")));
    result.entries[2] = static_cast<std::size_t>(
        std::stoull(field("lockbox_events")));
    result.resolution[0] =
        audit::csv_number(field("development_sigma_over_mean"), line);
    result.resolution[1] =
        audit::csv_number(field("validation_sigma_over_mean"), line);
    result.resolution[2] =
        audit::csv_number(field("lockbox_sigma_over_mean"), line);
    result.pedestal_rms[0] =
        audit::csv_number(field("development_pedestal_rms"), line);
    result.pedestal_rms[1] =
        audit::csv_number(field("validation_pedestal_rms"), line);
    result.pedestal_rms[2] =
        audit::csv_number(field("lockbox_pedestal_rms"), line);
    result.available = true;
    return result;
  }
  throw std::runtime_error("full3x3 is missing from baseline reference");
}

bool baseline_closure_passes(
    const BaselineReference& reference,
    const EstimatorEvaluation& production,
    const double tolerance = 2.0e-7) {
  if (!reference.available) {
    return true;
  }
  if (std::abs(reference.pedestal_bias - production.pedestal_bias) >
      tolerance) {
    return false;
  }
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    if (reference.entries[split] != production.signal_values[split].size() ||
        std::abs(reference.resolution[split] - production.resolution[split]) >
            tolerance ||
        std::abs(reference.pedestal_rms[split] -
                 production.pedestal_rms[split]) > tolerance) {
      return false;
    }
  }
  return true;
}

BootstrapResult paired_macroblock_bootstrap(
    const Options& options,
    const std::vector<EventRecord>& signal,
    const EstimatorEvaluation& baseline,
    const EstimatorEvaluation& phase) {
  BootstrapResult result;
  result.observed = phase.robust_resolution[2] -
                    baseline.robust_resolution[2];
  result.replicates = options.bootstrap_replicates;
  if (options.bootstrap_replicates == 0) {
    return result;
  }
  using Pair = std::pair<double, double>;
  std::map<std::int64_t, std::vector<Pair>> grouped;
  for (const auto& event : signal) {
    if (event.split != 2U) {
      continue;
    }
    grouped[optimization::macroblock_id(event.trigger_id,
                                        options.macroblock_width)]
        .push_back({event.cluster[estimator_index(baseline.estimator)] -
                        baseline.pedestal_bias,
                    event.cluster[estimator_index(phase.estimator)] -
                        phase.pedestal_bias});
  }
  if (grouped.size() < 2U) {
    throw std::runtime_error("too few lockbox macroblocks for bootstrap");
  }
  std::vector<const std::vector<Pair>*> blocks;
  for (const auto& item : grouped) {
    blocks.push_back(&item.second);
  }
  std::mt19937 generator(options.random_seed +
                         static_cast<std::uint32_t>(
                             estimator_index(phase.estimator)));
  std::uniform_int_distribution<std::size_t> choose(0U, blocks.size() - 1U);
  std::vector<double> differences;
  differences.reserve(static_cast<std::size_t>(options.bootstrap_replicates));
  for (int replicate = 0; replicate < options.bootstrap_replicates;
       ++replicate) {
    std::vector<double> baseline_values;
    std::vector<double> phase_values;
    for (std::size_t draw = 0U; draw < blocks.size(); ++draw) {
      const auto& block = *blocks[choose(generator)];
      for (const Pair& values : block) {
        baseline_values.push_back(values.first);
        phase_values.push_back(values.second);
      }
    }
    const double difference = robust_resolution(phase_values) -
                              robust_resolution(baseline_values);
    if (!std::isfinite(difference)) {
      throw std::runtime_error(
          "non-finite paired bootstrap resolution difference");
    }
    differences.push_back(difference);
  }
  result.lower = quantile(differences, 0.025);
  result.upper = quantile(differences, 0.975);
  return result;
}

std::array<double, audit::kCrystalCount> late_fractions(
    const std::vector<EventRecord>& events) {
  std::array<double, audit::kCrystalCount> late{};
  std::array<double, audit::kCrystalCount> total{};
  for (const auto& event : events) {
    for (const int crystal : three_by_three_crystals()) {
      const std::size_t index = static_cast<std::size_t>(crystal);
      late[index] += static_cast<double>(event.late[index]);
      total[index] += static_cast<double>(event.total[index]);
    }
  }
  std::array<double, audit::kCrystalCount> result{};
  result.fill(std::numeric_limits<double>::quiet_NaN());
  for (const int crystal : three_by_three_crystals()) {
    const std::size_t index = static_cast<std::size_t>(crystal);
    if (total[index] > 0.0) {
      result[index] = late[index] / total[index];
    }
  }
  return result;
}

void write_phase_calibration_csv(
    const Options& options,
    const std::array<PhaseCalibration, kPhaseModeCount>& calibrations) {
  std::ofstream output(join_path({options.audit.output,
                                  "phase_calibration.csv"}));
  output << "mode,run,crystal,sipm,detector_channel,hardware_channel,fpga,"
            "window_start,window_end,frozen_enabled,eligible,split,entries,"
            "early_entries,late_entries,other_entries,raw_fit_performance,"
            "raw_fit_mean,raw_fit_sigma,raw_resolution,corrected_fit_performance,"
            "corrected_fit_mean,corrected_fit_sigma,corrected_resolution,"
            "development_early_fit_performance,development_late_fit_performance,"
            "development_early_mean,development_late_mean,phase_scale_fitted,phase_scale,"
            "phase_scale_error,production_coefficient,matched_raw_coefficient,"
            "phase_coefficient\n";
  output << std::setprecision(12);
  for (const auto& calibration : calibrations) {
    for (const int crystal : three_by_three_crystals()) {
      for (int sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
        const auto& model = calibration.channels[
            static_cast<std::size_t>(kChannelsPerCrystal * crystal + sipm)];
        for (std::size_t split = 0U; split < kSplitCount; ++split) {
          const auto& raw = model.raw_fits[split];
          const auto& corrected = model.corrected_fits[split];
          output << calibration.key << ',' << model.run << ',' << crystal << ','
                 << sipm << ',' << model.detector_channel << ','
                 << model.mapping.channel << ',' << model.mapping.fpga << ','
                 << model.window_start << ',' << model.window_end << ','
                 << model.frozen_enabled << ',' << model.eligible << ','
                 << split_name(split) << ',' << model.entries[split] << ','
                 << model.early_entries[split] << ','
                 << model.late_entries[split] << ','
                 << model.other_entries[split] << ','
                 << fit_performance_label(raw) << ',' << raw.mean << ','
                 << raw.sigma << ','
                 << cluster_diagnostics_app::gaussian_resolution(raw) << ','
                 << fit_performance_label(corrected) << ',' << corrected.mean
                 << ',' << corrected.sigma << ','
                 << cluster_diagnostics_app::gaussian_resolution(corrected)
                 << ',' << fit_performance_label(model.development_early_fit)
                 << ',' << fit_performance_label(model.development_late_fit)
                 << ',' << model.development_early_fit.mean << ','
                 << model.development_late_fit.mean << ','
                 << model.phase_scale_fitted << ',' << model.phase_scale << ','
                 << model.phase_scale_error << ','
                 << model.production_coefficient << ','
                 << model.matched_raw_coefficient << ','
                 << model.phase_coefficient << '\n';
        }
      }
    }
  }
}

void write_cluster_results_csv(
    const Options& options,
    const std::array<EstimatorEvaluation, kEstimatorCount>& evaluations) {
  std::ofstream output(join_path({options.audit.output,
                                  "cluster_results.csv"}));
  output << "policy,estimator,label,split,entries,fit_performance,fit_mean,"
            "fit_mean_error,fit_sigma,fit_sigma_error,resolution,"
            "resolution_error,robust_r68_over_median,pedestal_bias,"
            "pedestal_mean,pedestal_rms,pedestal_r68\n";
  output << std::setprecision(12);
  for (const auto& evaluation : evaluations) {
    const auto write = [&](const std::string& split,
                           const std::size_t entries,
                           const GaussianFitResult& fit,
                           const double resolution,
                           const double robust,
                           const double pedestal_mean,
                           const double pedestal_rms,
                           const double pedestal_r68) {
      output << options.policy_label << ',' << evaluation.key << ','
             << '"' << evaluation.label << '"' << ',' << split << ','
             << entries << ',' << fit_performance_label(fit) << ','
             << fit.mean << ',' << fit.mean_error << ',' << fit.sigma << ','
             << fit.sigma_error << ',' << resolution << ','
             << cluster_diagnostics_app::gaussian_resolution_error(fit) << ','
             << robust << ',' << evaluation.pedestal_bias << ','
             << pedestal_mean << ',' << pedestal_rms << ',' << pedestal_r68
             << '\n';
    };
    write("full", evaluation.full_signal_values.size(), evaluation.full_fit,
          evaluation.full_resolution, evaluation.full_robust_resolution,
          std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::quiet_NaN());
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      write(split_name(split), evaluation.signal_values[split].size(),
            evaluation.fits[split], evaluation.resolution[split],
            evaluation.robust_resolution[split],
            evaluation.pedestal_mean[split],
            evaluation.pedestal_rms[split],
            evaluation.pedestal_r68[split]);
    }
  }
}

void write_event_csv(
    const Options& options,
    const std::vector<EventRecord>& signal,
    const std::array<EstimatorEvaluation, kEstimatorCount>& evaluations) {
  std::ofstream output(join_path({options.audit.output,
                                  "event_comparison.csv"}));
  output << "run,trigger_id,split";
  for (const auto& evaluation : evaluations) {
    output << ',' << evaluation.key;
  }
  for (const int crystal : three_by_three_crystals()) {
    output << ",late_channels_c" << crystal
           << ",enabled_channels_c" << crystal;
  }
  output << '\n' << std::setprecision(12);
  for (const auto& event : signal) {
    output << options.audit.signal_run << ',' << event.trigger_id << ','
           << split_name(event.split);
    for (std::size_t estimator = 0U; estimator < kEstimatorCount; ++estimator) {
      output << ',' << event.cluster[estimator] -
                         evaluations[estimator].pedestal_bias;
    }
    for (const int crystal : three_by_three_crystals()) {
      const std::size_t index = static_cast<std::size_t>(crystal);
      output << ',' << static_cast<int>(event.late[index]) << ','
             << static_cast<int>(event.total[index]);
    }
    output << '\n';
  }
}

void write_crystal_results_csv(
    const Options& options,
    const std::vector<EventRecord>& signal,
    const std::vector<EventRecord>& pedestal,
    const audit::CalibrationModel& production,
    const std::array<PhaseCalibration, kPhaseModeCount>& calibrations) {
  const auto signal_late = late_fractions(signal);
  const auto pedestal_late = late_fractions(pedestal);
  std::ofstream output(join_path({options.audit.output,
                                  "crystal_results.csv"}));
  output << "crystal,fpga,enabled_channels,missing_channel_correction,"
            "calibration_late_fraction,run411_late_fraction,run430_late_fraction";
  for (const Estimator estimator :
       {Estimator::production_dual, Estimator::matched_dual,
        Estimator::phase_dual, Estimator::matched_box3_16,
        Estimator::phase_box3_16}) {
    const std::size_t index = estimator_index(estimator);
    (void)index;
    output << ",signal_mean_e" << estimator_index(estimator)
           << ",signal_rms_e" << estimator_index(estimator)
           << ",pedestal_mean_e" << estimator_index(estimator)
           << ",pedestal_rms_e" << estimator_index(estimator);
  }
  output << '\n' << std::setprecision(12);
  for (const int crystal : three_by_three_crystals()) {
    std::size_t calibration_late_count = 0U;
    std::size_t calibration_entry_count = 0U;
    for (int sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
      const auto& model = calibrations[0].channels[
          static_cast<std::size_t>(kChannelsPerCrystal * crystal + sipm)];
      if (!model.frozen_enabled) {
        continue;
      }
      calibration_late_count += model.late_entries[0];
      calibration_entry_count += model.entries[0];
    }
    const auto& first = production.channels[
        static_cast<std::size_t>(kChannelsPerCrystal * crystal)];
    output << crystal << ',' << first.mapping.fpga << ','
           << production.enabled_per_crystal[static_cast<std::size_t>(crystal)]
           << ','
           << production.correction_per_crystal[static_cast<std::size_t>(crystal)]
           << ','
           << (calibration_entry_count == 0U
                   ? std::numeric_limits<double>::quiet_NaN()
                   : static_cast<double>(calibration_late_count) /
                         static_cast<double>(calibration_entry_count))
           << ',' << signal_late[static_cast<std::size_t>(crystal)] << ','
           << pedestal_late[static_cast<std::size_t>(crystal)];
    for (std::size_t estimator = 0U; estimator < kEstimatorCount; ++estimator) {
      std::vector<double> signal_values;
      std::vector<double> pedestal_values;
      signal_values.reserve(signal.size());
      pedestal_values.reserve(pedestal.size());
      for (const auto& event : signal) {
        signal_values.push_back(
            event.crystal[estimator][static_cast<std::size_t>(crystal)]);
      }
      for (const auto& event : pedestal) {
        pedestal_values.push_back(
            event.crystal[estimator][static_cast<std::size_t>(crystal)]);
      }
      const auto signal_moments = mean_rms(signal_values);
      const auto pedestal_moments = mean_rms(pedestal_values);
      output << ',' << signal_moments.first << ',' << signal_moments.second
             << ',' << pedestal_moments.first << ',' << pedestal_moments.second;
    }
    output << '\n';
  }
}

bool recommended_fit(const GaussianFitResult& fit) {
  return fit.valid && !fit_quality_warning(fit);
}

std::pair<int, int> calibration_training_quality(
    const PhaseCalibration& calibration) {
  int recommended = 0;
  int provisional = 0;
  for (const int crystal : three_by_three_crystals()) {
    for (int sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
      const auto& model = calibration.channels[
          static_cast<std::size_t>(kChannelsPerCrystal * crystal + sipm)];
      if (!model.frozen_enabled) {
        continue;
      }
      const bool stable = recommended_fit(model.development_raw_fit) &&
                          recommended_fit(model.development_early_fit) &&
                          recommended_fit(model.development_late_fit) &&
                          recommended_fit(model.development_corrected_fit);
      if (stable) {
        ++recommended;
      } else {
        ++provisional;
      }
    }
  }
  return {recommended, provisional};
}

std::pair<int, int> calibration_phase_scale_counts(
    const PhaseCalibration& calibration) {
  int fitted = 0;
  int identity_fallback = 0;
  for (const int crystal : three_by_three_crystals()) {
    for (int sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
      const auto& model = calibration.channels[
          static_cast<std::size_t>(kChannelsPerCrystal * crystal + sipm)];
      if (!model.frozen_enabled) {
        continue;
      }
      if (model.phase_scale_fitted) {
        ++fitted;
      } else {
        ++identity_fallback;
      }
    }
  }
  return {fitted, identity_fallback};
}

std::string display(const double value, const int precision = 4) {
  if (!std::isfinite(value)) {
    return "nan";
  }
  std::ostringstream output;
  output << std::fixed << std::setprecision(precision) << value;
  return output.str();
}

double maximum_baseline_difference(
    const BaselineReference& reference,
    const EstimatorEvaluation& production) {
  if (!reference.available) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double result = std::abs(reference.pedestal_bias -
                           production.pedestal_bias);
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    result = std::max(result,
                      std::abs(reference.resolution[split] -
                               production.resolution[split]));
    result = std::max(result,
                      std::abs(reference.pedestal_rms[split] -
                               production.pedestal_rms[split]));
  }
  return result;
}

void write_summary(
    const Options& options,
    const std::array<PhaseCalibration, kPhaseModeCount>& calibrations,
    const std::vector<EventRecord>& signal,
    const std::vector<EventRecord>& pedestal,
    const std::array<EstimatorEvaluation, kEstimatorCount>& evaluations,
    const BaselineReference& reference,
    const bool closure_passed,
    const BootstrapResult& dual_bootstrap,
    const BootstrapResult& box_bootstrap) {
  std::ofstream output(join_path({options.audit.output, "summary.txt"}));
  output << std::setprecision(12)
         << "Timestamp-reassociated 3x3 phase-correction study\n\n"
         << "Policy: " << options.policy_label << '\n'
         << "Channel policy: " << options.audit.channel_policy << '\n'
         << "Crystals: 6, 7, 8, 11, 12, 13, 16, 17, 18\n"
         << "Signal/pedestal runs: " << options.audit.signal_run << " / "
         << options.audit.pedestal_run << '\n'
         << "Development/validation/lockbox macroblock split: 60/20/20, width "
         << options.macroblock_width << " normalized trigger IDs\n"
         << "Dual windows: crystal 12 [5,14], neighbors [6,9]\n"
         << "Literal comparison window: [3,16]\n"
         << "Pedestal: average samples 0-2\n"
         << "Phase tag: first argmax in samples 3-12; early = sample 6; "
            "late = sample 7 or later; other is not rescaled\n"
         << "Only late-tagged charges are multiplied by the development-trained "
            "early/late fitted-mean ratio. Coefficients are rederived after "
            "phase correction.\n\n";

  for (const auto& calibration : calibrations) {
    const auto quality = calibration_training_quality(calibration);
    const auto scale_counts = calibration_phase_scale_counts(calibration);
    output << calibration.key << ": frozen enabled "
           << calibration.enabled_channels << ", eligible "
           << (calibration.eligible ? "yes" : "no")
           << ", all-four-training-fits recommended/provisional "
           << quality.first << '/' << quality.second
           << ", fitted/identity-fallback phase scales "
           << scale_counts.first << '/' << scale_counts.second << '\n';
  }
  output << "\nSelected Run " << options.audit.signal_run << " events: "
         << signal.size() << " (";
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    if (split != 0U) {
      output << '/';
    }
    output << evaluations[0].signal_values[split].size();
  }
  output << ")\nSelected Run " << options.audit.pedestal_run << " events: "
         << pedestal.size() << " (";
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    if (split != 0U) {
      output << '/';
    }
    output << evaluations[0].pedestal_values[split].size();
  }
  output << ")\nExact production baseline closure: "
         << (reference.available ? (closure_passed ? "PASS" : "FAIL")
                                 : "not evaluated in limited run")
         << "; maximum numeric difference = "
         << maximum_baseline_difference(reference, evaluations[0]) << "\n\n"
         << "Estimator results (sigma/mean and robust r68/median, percent)\n"
         << "estimator                     full       development   validation    lockbox\n";
  for (const auto& evaluation : evaluations) {
    output << std::left << std::setw(29) << evaluation.key << std::right
           << std::setw(9) << display(100.0 * evaluation.full_resolution, 3)
           << "  ";
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      output << std::setw(7) << display(100.0 * evaluation.resolution[split], 3)
             << " (" << std::setw(6)
             << display(100.0 * evaluation.robust_resolution[split], 3)
             << ") ";
    }
    output << '\n';
  }
  output << "\nPaired lockbox macroblock bootstrap, robust phase-minus-matched "
            "difference (percentage points)\n"
         << "dual window: observed " << 100.0 * dual_bootstrap.observed
         << ", 95% CI [" << 100.0 * dual_bootstrap.lower << ", "
         << 100.0 * dual_bootstrap.upper << "]\n"
         << "box [3,16]: observed " << 100.0 * box_bootstrap.observed
         << ", 95% CI [" << 100.0 * box_bootstrap.lower << ", "
         << 100.0 * box_bootstrap.upper << "]\n\n"
         << "Interpretation guardrails\n"
         << "- Compare phase_dual with matched_dual, and phase_box3_16 with "
            "matched_box3_16; production_dual is a closure/control estimator.\n"
         << "- A positive recommendation requires recommended calibration "
            "training fits, Gaussian and robust validation improvement, and a "
            "lockbox paired-bootstrap interval below zero.\n"
         << "- Run 411 has already been inspected in earlier studies, so its "
            "lockbox remains procedural/exploratory; confirm on an independent "
            "beam run.\n"
         << "- Neighbor and pedestal phase tags can be noise-driven at low "
            "signal; Run 430 controls expose that behavior.\n"
         << "- If a separate early/late Gaussian is invalid, that channel is "
            "kept with phase scale 1.0; it is never dropped or assigned a "
            "pooled scale.\n";
}

void write_root_output(
    TFile& output,
    const Options& options,
    const std::array<PhaseCalibration, kPhaseModeCount>& calibrations,
    const std::vector<EventRecord>& signal,
    const std::vector<EventRecord>& pedestal,
    const std::array<EstimatorEvaluation, kEstimatorCount>& evaluations) {
  output.cd();
  std::string policy = options.policy_label;
  int signal_run = options.audit.signal_run;
  int pedestal_run = options.audit.pedestal_run;
  Long64_t macroblock_width = options.macroblock_width;
  TTree metadata("metadata", "Phase-corrected cluster configuration");
  metadata.Branch("policy", &policy);
  metadata.Branch("signal_run", &signal_run, "signal_run/I");
  metadata.Branch("pedestal_run", &pedestal_run, "pedestal_run/I");
  metadata.Branch("macroblock_width", &macroblock_width,
                  "macroblock_width/L");
  metadata.Fill();
  metadata.Write();

  std::string estimator_key;
  std::string split_key;
  std::string fit_performance;
  Long64_t entries = 0;
  double mean = 0.0;
  double sigma = 0.0;
  double resolution = 0.0;
  double robust = 0.0;
  double pedestal_bias = 0.0;
  double pedestal_rms = 0.0;
  TTree fits("cluster_fits", "Cluster fit and pedestal results");
  fits.Branch("estimator", &estimator_key);
  fits.Branch("split", &split_key);
  fits.Branch("fit_performance", &fit_performance);
  fits.Branch("entries", &entries, "entries/L");
  fits.Branch("mean", &mean, "mean/D");
  fits.Branch("sigma", &sigma, "sigma/D");
  fits.Branch("resolution", &resolution, "resolution/D");
  fits.Branch("robust_resolution", &robust, "robust_resolution/D");
  fits.Branch("pedestal_bias", &pedestal_bias, "pedestal_bias/D");
  fits.Branch("pedestal_rms", &pedestal_rms, "pedestal_rms/D");
  for (const auto& evaluation : evaluations) {
    estimator_key = evaluation.key;
    pedestal_bias = evaluation.pedestal_bias;
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      split_key = split_name(split);
      fit_performance = fit_performance_label(evaluation.fits[split]);
      entries = static_cast<Long64_t>(evaluation.signal_values[split].size());
      mean = evaluation.fits[split].mean;
      sigma = evaluation.fits[split].sigma;
      resolution = evaluation.resolution[split];
      robust = evaluation.robust_resolution[split];
      pedestal_rms = evaluation.pedestal_rms[split];
      fits.Fill();
    }
  }
  fits.Write();

  std::string mode;
  int crystal = 0;
  int sipm = 0;
  int detector_channel = 0;
  int window_start = 0;
  int window_end = 0;
  Bool_t frozen_enabled = false;
  Bool_t eligible = false;
  Bool_t phase_scale_fitted = false;
  double phase_scale = 0.0;
  double matched_coefficient = 0.0;
  double phase_coefficient = 0.0;
  double validation_raw_resolution = 0.0;
  double validation_corrected_resolution = 0.0;
  TTree channels("phase_channels", "Per-channel phase calibration");
  channels.Branch("mode", &mode);
  channels.Branch("crystal", &crystal, "crystal/I");
  channels.Branch("sipm", &sipm, "sipm/I");
  channels.Branch("detector_channel", &detector_channel,
                  "detector_channel/I");
  channels.Branch("window_start", &window_start, "window_start/I");
  channels.Branch("window_end", &window_end, "window_end/I");
  channels.Branch("frozen_enabled", &frozen_enabled, "frozen_enabled/O");
  channels.Branch("eligible", &eligible, "eligible/O");
  channels.Branch("phase_scale_fitted", &phase_scale_fitted,
                  "phase_scale_fitted/O");
  channels.Branch("phase_scale", &phase_scale, "phase_scale/D");
  channels.Branch("matched_coefficient", &matched_coefficient,
                  "matched_coefficient/D");
  channels.Branch("phase_coefficient", &phase_coefficient,
                  "phase_coefficient/D");
  channels.Branch("validation_raw_resolution", &validation_raw_resolution,
                  "validation_raw_resolution/D");
  channels.Branch("validation_corrected_resolution",
                  &validation_corrected_resolution,
                  "validation_corrected_resolution/D");
  for (const auto& calibration : calibrations) {
    mode = calibration.key;
    for (const int crystal_number : three_by_three_crystals()) {
      crystal = crystal_number;
      for (sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
        const auto& model = calibration.channels[
            static_cast<std::size_t>(kChannelsPerCrystal * crystal + sipm)];
        detector_channel = model.detector_channel;
        window_start = model.window_start;
        window_end = model.window_end;
        frozen_enabled = model.frozen_enabled;
        eligible = model.eligible;
        phase_scale_fitted = model.phase_scale_fitted;
        phase_scale = model.phase_scale;
        matched_coefficient = model.matched_raw_coefficient;
        phase_coefficient = model.phase_coefficient;
        validation_raw_resolution =
            cluster_diagnostics_app::gaussian_resolution(model.raw_fits[1]);
        validation_corrected_resolution =
            cluster_diagnostics_app::gaussian_resolution(
                model.corrected_fits[1]);
        channels.Fill();
      }
    }
  }
  channels.Write();

  Int_t event_run = 0;
  Bool_t is_signal = false;
  Long64_t trigger_id = 0;
  Int_t split = 0;
  double cluster[kEstimatorCount]{};
  UChar_t late[9]{};
  UChar_t total[9]{};
  TTree events("events", "Phase estimator event controls");
  events.Branch("run", &event_run, "run/I");
  events.Branch("is_signal", &is_signal, "is_signal/O");
  events.Branch("trigger_id", &trigger_id, "trigger_id/L");
  events.Branch("split", &split, "split/I");
  events.Branch("cluster", cluster, "cluster[5]/D");
  events.Branch("late_channels", late, "late_channels[9]/b");
  events.Branch("enabled_channels", total, "enabled_channels[9]/b");
  const auto fill_events = [&](const std::vector<EventRecord>& records,
                               const int run_number,
                               const bool signal_flag) {
    event_run = run_number;
    is_signal = signal_flag;
    for (const auto& event : records) {
      trigger_id = event.trigger_id;
      split = static_cast<Int_t>(event.split);
      for (std::size_t estimator = 0U; estimator < kEstimatorCount;
           ++estimator) {
        cluster[estimator] = event.cluster[estimator] -
                             evaluations[estimator].pedestal_bias;
      }
      for (std::size_t index = 0U; index < three_by_three_crystals().size();
           ++index) {
        const std::size_t crystal_index = static_cast<std::size_t>(
            three_by_three_crystals()[index]);
        late[index] = event.late[crystal_index];
        total[index] = event.total[crystal_index];
      }
      events.Fill();
    }
  };
  fill_events(signal, options.audit.signal_run, true);
  fill_events(pedestal, options.audit.pedestal_run, false);
  events.Write();
}

void draw_summary_page(
    TFile& output,
    const Options& options,
    const std::array<PhaseCalibration, kPhaseModeCount>& calibrations,
    const std::vector<EventRecord>& signal,
    const std::vector<EventRecord>& pedestal,
    const std::array<EstimatorEvaluation, kEstimatorCount>& evaluations,
    const BaselineReference& reference,
    const bool closure_passed,
    const BootstrapResult& dual_bootstrap,
    const BootstrapResult& box_bootstrap,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("phase_cluster_summary", "Phase cluster summary", 1800, 1100);
  canvas.SetLeftMargin(0.04);
  TLatex text;
  text.SetNDC();
  text.SetTextAlign(13);
  text.SetTextSize(0.033);
  text.DrawLatex(0.05, 0.95,
                 ("Run " + std::to_string(options.audit.signal_run) +
                  " timestamp-reassociated phase-corrected 3x3")
                     .c_str());
  text.SetTextSize(0.022);
  std::vector<std::string> lines;
  lines.push_back("Policy: " + options.policy_label +
                  "; crystals {6,7,8,11,12,13,16,17,18}");
  lines.push_back("Frozen windows: c12 [5,14], ring [6,9]; literal control [3,16]; pedestal samples 0-2");
  lines.push_back("Phase tag from first argmax in samples 3-12: early s6, late s7+; development-trained late scale and new coefficient");
  lines.push_back("Blocked normalized-trigger split 60/20/20, width " +
                  std::to_string(options.macroblock_width));
  lines.push_back("Selected Run411/Run430 events: " +
                  std::to_string(signal.size()) + " / " +
                  std::to_string(pedestal.size()));
  for (const auto& calibration : calibrations) {
    const auto quality = calibration_training_quality(calibration);
    const auto scale_counts = calibration_phase_scale_counts(calibration);
    lines.push_back(calibration.key + ": " +
                    std::to_string(calibration.enabled_channels) +
                    " frozen-enabled channels; recommended/provisional training models " +
                    std::to_string(quality.first) + "/" +
                    std::to_string(quality.second) +
                    "; fitted/identity phase scales " +
                    std::to_string(scale_counts.first) + "/" +
                    std::to_string(scale_counts.second));
  }
  lines.push_back("Exact production closure: " +
                  std::string(reference.available
                                  ? (closure_passed ? "PASS" : "FAIL")
                                  : "not evaluated for limited run") +
                  "; max numeric difference " +
                  display(maximum_baseline_difference(reference,
                                                      evaluations[0]), 9));
  lines.push_back("");
  lines.push_back("Estimator                               development       validation          lockbox   (Gaussian %, robust %)");
  for (const auto& evaluation : evaluations) {
    std::ostringstream line;
    line << std::left << std::setw(25) << evaluation.key;
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      line << "   " << std::setw(6)
           << display(100.0 * evaluation.resolution[split], 3) << ", "
           << std::setw(6)
           << display(100.0 * evaluation.robust_resolution[split], 3);
    }
    lines.push_back(line.str());
  }
  lines.push_back("");
  lines.push_back("Dual robust lockbox phase-matched difference: " +
                  display(100.0 * dual_bootstrap.observed, 3) +
                  " pp, 95% CI [" +
                  display(100.0 * dual_bootstrap.lower, 3) + ", " +
                  display(100.0 * dual_bootstrap.upper, 3) + "]");
  lines.push_back("[3,16] robust lockbox phase-matched difference: " +
                  display(100.0 * box_bootstrap.observed, 3) +
                  " pp, 95% CI [" +
                  display(100.0 * box_bootstrap.lower, 3) + ", " +
                  display(100.0 * box_bootstrap.upper, 3) + "]");
  lines.push_back("");
  lines.push_back("Fair comparisons: phase_dual vs matched_dual; phase_box3_16 vs matched_box3_16.");
  lines.push_back("Run 411 lockbox is procedural after prior inspection; any gain needs independent-run confirmation.");
  double y = 0.90;
  for (const std::string& line : lines) {
    text.DrawLatex(0.06, y, line.c_str());
    y -= 0.039;
  }
  report.save(canvas,
              join_path({options.audit.output, "plots", "summary.png"}));
}

void draw_fit_comparison(
    TFile& output,
    const Options& options,
    const std::array<EstimatorEvaluation, kEstimatorCount>& evaluations,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("phase_cluster_fit_comparison", "Phase fit comparison",
                 2400, 1200);
  canvas.Divide(4, 2, 0.003, 0.004);
  const std::array<std::size_t, 4> estimators{{1U, 2U, 3U, 4U}};
  for (std::size_t column = 0U; column < estimators.size(); ++column) {
    const auto& evaluation = evaluations[estimators[column]];
    for (std::size_t row = 0U; row < 2U; ++row) {
      const std::size_t split = row + 1U;
      cluster_diagnostics_app::draw_fit_panel(
          static_cast<int>(row * estimators.size() + column + 1U),
          "phase_fit_" + evaluation.key + "_" + split_name(split),
          evaluation.key + " - " + split_name(split) +
              ";calibrated 3x3 signal;events",
          evaluation.signal_values[split], evaluation.fits[split]);
    }
  }
  report.save(canvas,
              join_path({options.audit.output, "plots",
                         "cluster_fit_comparison.png"}));
}

void style_channel_map(TH2D& histogram) {
  histogram.SetStats(false);
  histogram.SetMarkerSize(0.72);
  histogram.GetXaxis()->SetTitle("SiPM number");
  histogram.GetYaxis()->SetTitle("crystal");
  histogram.GetXaxis()->CenterLabels();
  histogram.GetYaxis()->CenterLabels();
  for (int sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
    histogram.GetXaxis()->SetBinLabel(sipm + 1,
                                     std::to_string(sipm).c_str());
  }
  for (std::size_t row = 0U; row < three_by_three_crystals().size(); ++row) {
    histogram.GetYaxis()->SetBinLabel(
        static_cast<int>(row + 1U),
        ("c" + std::to_string(three_by_three_crystals()[row])).c_str());
  }
}

void draw_calibration_health(
    TFile& output,
    const Options& options,
    const std::array<PhaseCalibration, kPhaseModeCount>& calibrations,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("phase_calibration_health", "Phase calibration health",
                 2100, 1200);
  canvas.Divide(2, 2, 0.006, 0.006);
  std::array<std::unique_ptr<TH2D>, 4> maps;
  for (std::size_t mode = 0U; mode < kPhaseModeCount; ++mode) {
    maps[mode].reset(new TH2D(
        ("phase_scale_" + calibrations[mode].key).c_str(),
        (calibrations[mode].label + ";SiPM;crystal;late scale").c_str(),
        16, -0.5, 15.5, 9, -0.5, 8.5));
    maps[mode + 2U].reset(new TH2D(
        ("validation_delta_" + calibrations[mode].key).c_str(),
        (calibrations[mode].label +
         ";SiPM;crystal;validation #Delta(#sigma/#mu) [pp]")
            .c_str(),
        16, -0.5, 15.5, 9, -0.5, 8.5));
    for (std::size_t row = 0U; row < three_by_three_crystals().size(); ++row) {
      const int crystal = three_by_three_crystals()[row];
      for (int sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
        const auto& model = calibrations[mode].channels[
            static_cast<std::size_t>(kChannelsPerCrystal * crystal + sipm)];
        maps[mode]->SetBinContent(sipm + 1, static_cast<int>(row + 1U),
                                  model.phase_scale);
        const double raw = cluster_diagnostics_app::gaussian_resolution(
            model.raw_fits[1]);
        const double corrected = cluster_diagnostics_app::gaussian_resolution(
            model.corrected_fits[1]);
        maps[mode + 2U]->SetBinContent(
            sipm + 1, static_cast<int>(row + 1U),
            100.0 * (corrected - raw));
      }
    }
    style_channel_map(*maps[mode]);
    style_channel_map(*maps[mode + 2U]);
  }
  for (std::size_t pad = 0U; pad < maps.size(); ++pad) {
    canvas.cd(static_cast<int>(pad + 1U));
    gPad->SetRightMargin(0.16);
    gPad->SetLeftMargin(0.10);
    maps[pad]->DrawCopy("colz text");
    maps[pad]->Write();
  }
  report.save(canvas,
              join_path({options.audit.output, "plots",
                         "phase_calibration_health.png"}));
}

void draw_event_and_noise_controls(
    TFile& output,
    const Options& options,
    const std::vector<EventRecord>& signal,
    const std::vector<EventRecord>& pedestal,
    const std::array<EstimatorEvaluation, kEstimatorCount>& evaluations,
    const std::array<PhaseCalibration, kPhaseModeCount>& calibrations,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("phase_event_noise_controls", "Phase event/noise controls",
                 2100, 1200);
  canvas.Divide(2, 2, 0.006, 0.006);
  const auto& matched = evaluations[estimator_index(Estimator::matched_dual)];
  const auto& phase = evaluations[estimator_index(Estimator::phase_dual)];
  std::vector<double> lockbox_matched;
  std::vector<double> lockbox_phase;
  for (const auto& event : signal) {
    if (event.split != 2U) {
      continue;
    }
    lockbox_matched.push_back(
        event.cluster[estimator_index(Estimator::matched_dual)] -
        matched.pedestal_bias);
    lockbox_phase.push_back(
        event.cluster[estimator_index(Estimator::phase_dual)] -
        phase.pedestal_bias);
  }
  const auto range = cluster_diagnostics_app::plot_range(lockbox_matched,
                                                         0.005, 0.995);

  canvas.cd(1);
  gPad->SetGrid();
  TGraph correlation;
  correlation.SetName("phase_vs_matched_lockbox");
  correlation.SetTitle("Run 411 lockbox;matched dual-window 3x3;phase-corrected dual-window 3x3");
  const std::size_t stride = std::max<std::size_t>(
      1U, lockbox_matched.size() / 10000U);
  int point = 0;
  for (std::size_t index = 0U; index < lockbox_matched.size();
       index += stride) {
    correlation.SetPoint(point++, lockbox_matched[index],
                         lockbox_phase[index]);
  }
  correlation.SetMarkerStyle(20);
  correlation.SetMarkerSize(0.32);
  correlation.SetMarkerColor(kAzure + 1);
  correlation.GetXaxis()->SetLimits(range.first, range.second);
  correlation.SetMinimum(range.first);
  correlation.SetMaximum(range.second);
  correlation.DrawClone("AP");
  TLine identity(range.first, range.first, range.second, range.second);
  identity.SetLineStyle(2);
  identity.SetLineColor(kGray + 2);
  identity.DrawClone();
  correlation.Write();

  canvas.cd(2);
  gPad->SetGrid();
  TProfile profile("phase_delta_profile",
                   "Run 411 lockbox;matched dual-window 3x3;mean phase - matched",
                   50, range.first, range.second);
  for (std::size_t index = 0U; index < lockbox_matched.size(); ++index) {
    profile.Fill(lockbox_matched[index],
                 lockbox_phase[index] - lockbox_matched[index]);
  }
  profile.SetLineColor(kMagenta + 2);
  profile.SetMarkerColor(kMagenta + 2);
  profile.SetMarkerStyle(20);
  profile.DrawCopy();
  TLine zero(range.first, 0.0, range.second, 0.0);
  zero.SetLineStyle(2);
  zero.DrawClone();
  profile.Write();

  canvas.cd(3);
  gPad->SetGridy();
  const auto signal_late = late_fractions(signal);
  const auto pedestal_late = late_fractions(pedestal);
  TGraph calibration_graph;
  TGraph signal_graph;
  TGraph pedestal_graph;
  for (std::size_t row = 0U; row < three_by_three_crystals().size(); ++row) {
    const int crystal = three_by_three_crystals()[row];
    std::size_t late_entries = 0U;
    std::size_t entries_total = 0U;
    for (int sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
      const auto& model = calibrations[0].channels[
          static_cast<std::size_t>(kChannelsPerCrystal * crystal + sipm)];
      if (model.frozen_enabled) {
        late_entries += model.late_entries[0];
        entries_total += model.entries[0];
      }
    }
    calibration_graph.SetPoint(
        static_cast<int>(row), static_cast<double>(row),
        entries_total == 0U
            ? 0.0
            : static_cast<double>(late_entries) /
                  static_cast<double>(entries_total));
    signal_graph.SetPoint(static_cast<int>(row), static_cast<double>(row),
                          signal_late[static_cast<std::size_t>(crystal)]);
    pedestal_graph.SetPoint(static_cast<int>(row), static_cast<double>(row),
                            pedestal_late[static_cast<std::size_t>(crystal)]);
  }
  calibration_graph.SetTitle("Late-tag fraction by crystal;3x3 crystal;late-tag fraction");
  calibration_graph.SetMarkerStyle(20);
  calibration_graph.SetMarkerColor(kBlack);
  calibration_graph.SetLineColor(kBlack);
  calibration_graph.SetMinimum(0.0);
  calibration_graph.SetMaximum(1.05);
  calibration_graph.GetXaxis()->SetLimits(-0.5, 8.5);
  for (std::size_t row = 0U; row < three_by_three_crystals().size(); ++row) {
    calibration_graph.GetXaxis()->SetBinLabel(
        calibration_graph.GetXaxis()->FindBin(static_cast<double>(row)),
        ("c" + std::to_string(three_by_three_crystals()[row])).c_str());
  }
  auto* calibration_draw =
      static_cast<TGraph*>(calibration_graph.DrawClone("APL"));
  signal_graph.SetMarkerStyle(21);
  signal_graph.SetMarkerColor(kBlue + 1);
  signal_graph.SetLineColor(kBlue + 1);
  auto* signal_draw = static_cast<TGraph*>(signal_graph.DrawClone("PL same"));
  pedestal_graph.SetMarkerStyle(22);
  pedestal_graph.SetMarkerColor(kRed + 1);
  pedestal_graph.SetLineColor(kRed + 1);
  auto* pedestal_draw =
      static_cast<TGraph*>(pedestal_graph.DrawClone("PL same"));
  TLegend phase_legend(0.15, 0.72, 0.50, 0.88);
  phase_legend.AddEntry(calibration_draw, "centered-run development", "pl");
  phase_legend.AddEntry(signal_draw, "Run 411", "pl");
  phase_legend.AddEntry(pedestal_draw, "Run 430", "pl");
  phase_legend.DrawClone();
  calibration_graph.Write("calibration_late_fraction");
  signal_graph.Write("run411_late_fraction");
  pedestal_graph.Write("run430_late_fraction");

  canvas.cd(4);
  gPad->SetGridy();
  TGraph validation_noise;
  TGraph lockbox_noise;
  for (std::size_t estimator = 0U; estimator < kEstimatorCount; ++estimator) {
    validation_noise.SetPoint(static_cast<int>(estimator),
                              static_cast<double>(estimator),
                              evaluations[estimator].pedestal_rms[1]);
    lockbox_noise.SetPoint(static_cast<int>(estimator),
                           static_cast<double>(estimator),
                           evaluations[estimator].pedestal_rms[2]);
  }
  validation_noise.SetTitle("Run 430 held-out 3x3 noise;estimator;pedestal RMS");
  validation_noise.SetMarkerStyle(20);
  validation_noise.SetMarkerColor(kBlue + 1);
  validation_noise.SetLineColor(kBlue + 1);
  validation_noise.GetXaxis()->SetLimits(-0.5, 4.5);
  const std::array<std::string, kEstimatorCount> short_labels{{
      "prod dual", "matched dual", "phase dual", "matched box",
      "phase box"}};
  for (std::size_t estimator = 0U; estimator < kEstimatorCount; ++estimator) {
    validation_noise.GetXaxis()->SetBinLabel(
        validation_noise.GetXaxis()->FindBin(static_cast<double>(estimator)),
        short_labels[estimator].c_str());
  }
  auto* validation_draw =
      static_cast<TGraph*>(validation_noise.DrawClone("APL"));
  lockbox_noise.SetMarkerStyle(22);
  lockbox_noise.SetMarkerColor(kRed + 1);
  lockbox_noise.SetLineColor(kRed + 1);
  auto* lockbox_draw =
      static_cast<TGraph*>(lockbox_noise.DrawClone("PL same"));
  TLegend noise_legend(0.16, 0.74, 0.42, 0.88);
  noise_legend.AddEntry(validation_draw, "validation", "pl");
  noise_legend.AddEntry(lockbox_draw, "lockbox", "pl");
  noise_legend.DrawClone();
  validation_noise.Write("validation_pedestal_rms");
  lockbox_noise.Write("lockbox_pedestal_rms");

  report.save(canvas,
              join_path({options.audit.output, "plots",
                         "event_and_noise_controls.png"}),
              true);
}

std::vector<EventRecord> reconstruct_run(
    const Options& options,
    const int run,
    const audit::CalibrationModel& production,
    const std::array<PhaseCalibration, kPhaseModeCount>& calibrations) {
  const audit::TimestampRun timestamps =
      audit::read_timestamp_run(options.audit, run);
  std::cout << "Run " << run << ": "
            << timestamps.common_trigger_ids.size() << '/'
            << timestamps.processed_entries
            << " common normalized trigger IDs\n";
  const MultiFragmentRun fragments =
      scan_multi_fragments(options, timestamps, production, calibrations);
  const auto assemblies = assemble_estimators(options, timestamps, fragments);
  return make_event_records(assemblies, fragments.tags, options);
}

void release_training_samples(
    std::array<PhaseCalibration, kPhaseModeCount>& calibrations) {
  for (auto& calibration : calibrations) {
    for (auto& model : calibration.channels) {
      for (auto& values : model.raw_values) {
        std::vector<double>().swap(values);
      }
      for (auto& values : model.corrected_values) {
        std::vector<double>().swap(values);
      }
      std::vector<double>().swap(model.development_early_values);
      std::vector<double>().swap(model.development_late_values);
    }
  }
}

int run(const Options& options) {
  create_directories(options.audit.output);
  create_directories(join_path({options.audit.output, "plots"}));
  gStyle->SetOptStat(0);
  gStyle->SetPalette(kViridis);

  std::cout << "Reading frozen production calibration and channel mask...\n";
  const audit::CalibrationModel production =
      audit::read_calibration_model(options.audit);
  const BaselineReference reference = read_baseline_reference(options);

  std::cout << "Training per-SiPM early/late phase scales on centered runs...\n";
  auto calibrations = train_phase_calibrations(options, production);
  for (const auto& calibration : calibrations) {
    if (!calibration.eligible) {
      for (const int crystal : three_by_three_crystals()) {
        for (int sipm = 0; sipm < kChannelsPerCrystal; ++sipm) {
          const auto& model = calibration.channels[
              static_cast<std::size_t>(kChannelsPerCrystal * crystal + sipm)];
          if (model.frozen_enabled && !model.eligible) {
            throw std::runtime_error(
                "missing eligible phase model for " + calibration.key +
                " crystal " + std::to_string(crystal) + " SiPM " +
                std::to_string(sipm));
          }
        }
      }
      throw std::runtime_error("phase calibration is incomplete for " +
                               calibration.key);
    }
  }

  std::cout << "Reconstructing timestamp-reassociated Run "
            << options.audit.signal_run << "...\n";
  const std::vector<EventRecord> signal = reconstruct_run(
      options, options.audit.signal_run, production, calibrations);
  std::cout << "Reconstructing timestamp-reassociated pedestal Run "
            << options.audit.pedestal_run << "...\n";
  const std::vector<EventRecord> pedestal = reconstruct_run(
      options, options.audit.pedestal_run, production, calibrations);
  const auto evaluations = evaluate_estimators(options, signal, pedestal);
  const bool closure_passed =
      baseline_closure_passes(reference, evaluations[0]);
  if (!closure_passed) {
    throw std::runtime_error(
        "exact production baseline closure failed; do not interpret phase results");
  }

  const BootstrapResult dual_bootstrap = paired_macroblock_bootstrap(
      options, signal,
      evaluations[estimator_index(Estimator::matched_dual)],
      evaluations[estimator_index(Estimator::phase_dual)]);
  const BootstrapResult box_bootstrap = paired_macroblock_bootstrap(
      options, signal,
      evaluations[estimator_index(Estimator::matched_box3_16)],
      evaluations[estimator_index(Estimator::phase_box3_16)]);

  write_phase_calibration_csv(options, calibrations);
  write_cluster_results_csv(options, evaluations);
  write_event_csv(options, signal, evaluations);
  write_crystal_results_csv(options, signal, pedestal, production,
                            calibrations);
  write_summary(options, calibrations, signal, pedestal, evaluations,
                reference, closure_passed, dual_bootstrap, box_bootstrap);

  const std::string root_path = join_path(
      {options.audit.output, "phase_corrected_cluster.root"});
  TFile root_output(root_path.c_str(), "RECREATE");
  if (root_output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_output(root_output, options, calibrations, signal, pedestal,
                    evaluations);
  ReportWriter report(join_path(
      {options.audit.output, "phase_corrected_cluster_report.pdf"}));
  draw_summary_page(root_output, options, calibrations, signal, pedestal,
                    evaluations, reference, closure_passed, dual_bootstrap,
                    box_bootstrap, report);
  draw_fit_comparison(root_output, options, evaluations, report);
  draw_calibration_health(root_output, options, calibrations, report);
  draw_event_and_noise_controls(root_output, options, signal, pedestal,
                                evaluations, calibrations, report);
  root_output.Write();
  root_output.Close();

  const auto& matched_dual =
      evaluations[estimator_index(Estimator::matched_dual)];
  const auto& phase_dual =
      evaluations[estimator_index(Estimator::phase_dual)];
  const auto& matched_box =
      evaluations[estimator_index(Estimator::matched_box3_16)];
  const auto& phase_box =
      evaluations[estimator_index(Estimator::phase_box3_16)];
  std::cout << std::setprecision(6)
            << "Phase-corrected 3x3 study complete (" << options.policy_label
            << "). Dual matched -> phase validation/lockbox: "
            << 100.0 * matched_dual.resolution[1] << "% -> "
            << 100.0 * phase_dual.resolution[1] << "% / "
            << 100.0 * matched_dual.resolution[2] << "% -> "
            << 100.0 * phase_dual.resolution[2] << "%\n"
            << "Box [3,16] matched -> phase validation/lockbox: "
            << 100.0 * matched_box.resolution[1] << "% -> "
            << 100.0 * phase_box.resolution[1] << "% / "
            << 100.0 * matched_box.resolution[2] << "% -> "
            << 100.0 * phase_box.resolution[2] << "%\n"
            << "Outputs: " << options.audit.output << '\n';
  release_training_samples(calibrations);
  return 0;
}

}  // namespace phase_cluster_study

int main(int argc, char** argv) {
  try {
    gROOT->SetBatch(kTRUE);
    TH1::AddDirectory(kFALSE);
    TF1::DefaultAddToGlobalList(kFALSE);
    gErrorIgnoreLevel = kFatal;
    const auto parsed = phase_cluster_study::parse_options(argc, argv);
    if (parsed.second) {
      phase_cluster_study::print_help(argv[0]);
      return 0;
    }
    return phase_cluster_study::run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
