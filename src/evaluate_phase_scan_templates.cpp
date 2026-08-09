/**
 * @file evaluate_phase_scan_templates.cpp
 * @brief Train, validate, and visualize fine-sample phase-scan templates.
 *
 * Inputs are the detector mapping and phase-run manifest, raw phase-scan ROOT
 * runs, an aligned validation run, and frozen neighbor policy/calibration
 * tables.  Density-only modes instead also consume a frozen template output
 * directory.  Outputs include template and event CSV tables, ROOT/PDF reports,
 * diagnostic plots, calibration summaries, and text metadata beneath
 * `--output`.
 *
 * Build/run from the project root with
 * `make build/evaluate_phase_scan_templates` and
 * `./run_phase_scan_template_study.sh [options]` (or the dedicated validation
 * wrapper).  Template training and validation are supporting studies rather
 * than the nominal event reconstruction.
 */
#define ADC_CALIBRATION_NO_MAIN
#include "calibrate_adc.cpp"

#include "phase_scan_template.hpp"

#include <TGraph.h>
#include <TGraphErrors.h>
#include <TLine.h>
#include <TMarker.h>
#include <TPaveText.h>

#include <array>
#include <chrono>
#include <fstream>
#include <memory>
#include <random>
#include <unordered_map>

namespace phase_template_study {

namespace pst = phase_scan_template;

constexpr int kCrystals = 25;
constexpr int kSipms = 16;
constexpr int kDetectorChannels = kCrystals * kSipms;
constexpr int kSamples = static_cast<int>(pst::kSampleCount);
constexpr int kPhases = static_cast<int>(pst::kPhaseCount);
constexpr int kPedestalSamples = 3;
constexpr double kFitWindowSigma = 2.0;
constexpr int kNeighborWindowId = 48;

const std::array<int, 9> kCluster{{6, 7, 8, 11, 12, 13, 16, 17, 18}};

struct StudyOptions {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string phase_manifest = "config/phase_scan_runs.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string aligned_input = "outputs/run411_aligned/Run411_aligned.root";
  std::string policy = "outputs/run411_neighbor_window_scan/channel_policy.csv";
  std::string neighbor_calibration =
      "outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv";
  std::string output = "outputs/run411_phase_scan_templates";
  std::string template_input = "outputs/phase_scan_template_validation";
  std::string tree = "events";
  std::string direction = "auto";
  int phase_rotation = -1;
  int run = 411;
  int pedestal_run = 430;
  int fit_start = 4;
  int fit_end = 18;
  double shift_min = -1.5;
  double shift_max = 1.5;
  double shift_step = 0.0625;
  double smoothing_sigma_bins = 3.0;
  long long max_phase_events = -1;
  long long max_run_events = -1;
  bool templates_only = false;
  bool density_plots_only = false;
  bool unnormalized_density_plots_only = false;
  bool output_explicit = false;
};

struct PolicyChannel {
  int detector = -1;
  int crystal = -1;
  int sipm = -1;
  int hardware = -1;
  int fpga = -1;
  bool enabled = false;
  int enabled_in_crystal = 0;
  double crystal_correction = std::numeric_limits<double>::quiet_NaN();
  double box_coefficient = std::numeric_limits<double>::quiet_NaN();
};

struct ReconstructionConfig {
  std::array<PolicyChannel, kDetectorChannels> channels{};
  std::array<double, kCrystals> crystal_correction{};
};

struct PhaseRunSummary {
  int crystal = -1;
  int phase = -1;
  int run = -1;
  long long total = 0;
  long long processed = 0;
  long long clean = 0;
  long long core = 0;
  long long reject_num_samples = 0;
  long long reject_good = 0;
  long long reject_tot = 0;
  long long reject_hamming = 0;
  long long reject_saturation = 0;
  GaussianFitResult crystal_fit;
  double response = std::numeric_limits<double>::quiet_NaN();
  double scale = std::numeric_limits<double>::quiet_NaN();
  bool fallback_selection = false;
  std::array<pst::Waveform, kSipms> mean_waveforms{};
};

struct TemplateChannel {
  MappingRow mapping;
  pst::PhaseWaveforms phase_waveforms{};
  pst::FineTemplate raw_forward{};
  pst::FineTemplate raw_reverse{};
  pst::FineTemplate raw{};
  pst::FineTemplate leave_one_out_prediction{};
  pst::FineTemplate robust_weights{};
  pst::FineTemplate smooth{};
  double roughness_forward = std::numeric_limits<double>::quiet_NaN();
  double roughness_reverse = std::numeric_limits<double>::quiet_NaN();
  double roughness_raw = std::numeric_limits<double>::quiet_NaN();
  double roughness_smooth = std::numeric_limits<double>::quiet_NaN();
  double robust_residual_scale = std::numeric_limits<double>::quiet_NaN();
  double robust_rejection_cutoff = std::numeric_limits<double>::quiet_NaN();
  std::size_t rejected_fine_bins = 0U;
  double normalization = std::numeric_limits<double>::quiet_NaN();
  double noise_sigma = 1.0;
  bool valid_template = false;
  std::vector<double> calibration_amplitudes;
  GaussianFitResult calibration_fit;
  double coefficient = std::numeric_limits<double>::quiet_NaN();
};

struct StoredPhaseEvent {
  std::array<pst::Waveform, kSipms> waveforms{};
  double crystal_signal = 0.0;
};

// Paint every clean waveform through one transient primitive. Keeping one ROOT
// graph per event would retain millions of objects and make the report
// impractically large; this object paints the same histogram-like traces
// directly and the report page is rasterized afterwards.
class PhaseWaveformOverlay : public TObject, public TAttLine {
 public:
  PhaseWaveformOverlay(
      const std::array<std::vector<StoredPhaseEvent>, kPhases>& events,
      const std::array<double, kPhases>& phase_scales,
      const int sipm,
      const double normalization,
      const pst::PhaseOrdering ordering,
      const int rotation)
      : events_(&events),
        phase_scales_(&phase_scales),
        sipm_(sipm),
        normalization_(normalization),
        ordering_(ordering),
        rotation_(rotation) {
    SetLineColorAlpha(kAzure + 1, 0.012F);
    SetLineWidth(1);
  }

  void Paint(Option_t*) override {
    if (gPad == nullptr) {
      return;
    }
    Modify();
    std::array<double, 2 * kSamples> x{};
    std::array<double, 2 * kSamples> y{};
    const double denominator =
        normalization_ > 0.0 && std::isfinite(normalization_)
            ? normalization_
            : 1.0;
    for (int phase = 0; phase < kPhases; ++phase) {
      const double fine_phase = static_cast<double>(pst::ordered_phase(
                                    static_cast<std::size_t>(phase), ordering_,
                                    static_cast<std::size_t>(rotation_))) /
                                static_cast<double>(kPhases);
      for (int sample = 0; sample < kSamples; ++sample) {
        const double center = static_cast<double>(sample) + fine_phase;
        x[static_cast<std::size_t>(2 * sample)] = center - 0.5;
        x[static_cast<std::size_t>(2 * sample + 1)] = center + 0.5;
      }
      const double scale = (*phase_scales_)[static_cast<std::size_t>(phase)] /
                           denominator;
      for (const StoredPhaseEvent& event :
           (*events_)[static_cast<std::size_t>(phase)]) {
        for (int sample = 0; sample < kSamples; ++sample) {
          const double value =
              scale * event.waveforms[static_cast<std::size_t>(sipm_)]
                                     [static_cast<std::size_t>(sample)];
          y[static_cast<std::size_t>(2 * sample)] = value;
          y[static_cast<std::size_t>(2 * sample + 1)] = value;
        }
        gPad->PaintPolyLine(2 * kSamples, x.data(), y.data());
      }
    }
  }

 private:
  const std::array<std::vector<StoredPhaseEvent>, kPhases>* events_;
  const std::array<double, kPhases>* phase_scales_;
  int sipm_;
  double normalization_;
  pst::PhaseOrdering ordering_;
  int rotation_;
};

struct ProfileWeights {
  std::array<double, kSamples> amplitude_weights{};
  std::array<double, kSamples> template_values{};
  double template_mean = 0.0;
  double information = 0.0;
  bool valid = false;
};

enum class Estimator : int {
  baseline = 0,
  central_template = 1,
  neighbor_template = 2,
  all_template = 3
};

constexpr int kEstimatorCount = 4;

const char* estimator_key(const Estimator estimator) {
  switch (estimator) {
    case Estimator::baseline:
      return "dual_box_3x3";
    case Estimator::central_template:
      return "phase_template_c12";
    case Estimator::neighbor_template:
      return "phase_template_neighbors";
    case Estimator::all_template:
      return "phase_template_all_3x3";
  }
  return "unknown";
}

const char* estimator_label(const Estimator estimator) {
  switch (estimator) {
    case Estimator::baseline:
      return "Reference dual box";
    case Estimator::central_template:
      return "Fine template: crystal 12 only";
    case Estimator::neighbor_template:
      return "Fine template: neighbors only";
    case Estimator::all_template:
      return "Fine template: full 3x3";
  }
  return "unknown";
}

struct EstimatorResult {
  Estimator estimator = Estimator::baseline;
  std::vector<double> signals;
  std::vector<double> energies;
  GaussianFitResult signal_fit;
  GaussianFitResult energy_fit;
  double gev_per_signal = std::numeric_limits<double>::quiet_NaN();
  double resolution = std::numeric_limits<double>::quiet_NaN();
  double resolution_error = std::numeric_limits<double>::quiet_NaN();
  double robust_resolution = std::numeric_limits<double>::quiet_NaN();
};

struct EventRecord {
  std::uint32_t event_number = 0U;
  double shift = std::numeric_limits<double>::quiet_NaN();
  bool shift_at_boundary = false;
  std::array<double, kEstimatorCount> signal{};
};

struct ExampleFit {
  bool valid = false;
  int crystal = -1;
  int detector = -1;
  double shift = 0.0;
  double amplitude = 0.0;
  double baseline = 0.0;
  pst::Waveform waveform{};
};

std::string require_argument(const int argc, char** argv, int& index) {
  if (index + 1 >= argc) {
    throw std::runtime_error(std::string("missing value after ") + argv[index]);
  }
  return argv[++index];
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "Build 16-phase, 1/16-sample templates for all 25 crystals and "
         "compare template-amplitude reconstruction with the aligned Run411 "
         "dual-window 3x3 reference.\n\n"
      << "  --mapping FILE                Detector mapping CSV\n"
      << "  --phase-manifest FILE         crystal,phase0_run CSV\n"
      << "  --input-template PATH         printf-style raw Run%03d.root path\n"
      << "  --aligned-input FILE          Aligned Run411 ROOT file\n"
      << "  --policy FILE                 Frozen valid-channel policy CSV\n"
      << "  --neighbor-calibration FILE   Neighbor-window scan CSV\n"
      << "  --output DIR                  Output directory\n"
      << "  --template-input DIR          Frozen validation templates for density plots\n"
      << "  --tree NAME                   Input tree (default: events)\n"
      << "  --run N                       Evaluation run label (default: 411)\n"
      << "  --pedestal-run N              Noise run (default: 430)\n"
      << "  --phase-direction MODE        auto, forward, or reverse\n"
      << "  --phase-rotation N            Cyclic fine-phase rotation; default auto\n"
      << "  --fit-start N                 First template-fit sample (default: 4)\n"
      << "  --fit-end N                   Last template-fit sample (default: 18)\n"
      << "  --shift-min X                 Minimum fitted shift (default: -1.5)\n"
      << "  --shift-max X                 Maximum fitted shift (default: +1.5)\n"
      << "  --shift-step X                Shift scan step (default: 1/16)\n"
      << "  --smoothing-sigma-bins X      Robust local smoothing width (default: 3)\n"
      << "  --templates-only              Build/plot phase templates; skip Run411\n"
      << "  --density-plots-only          Plot COLZ/log-Z densities from frozen templates\n"
      << "  --unnormalized-density-plots-only\n"
      << "                                  Plot separate COLZ/log-Z densities in ADC units\n"
      << "  --max-phase-events N          Diagnostic limit per phase run\n"
      << "  --max-run-events N            Diagnostic Run411 limit\n"
      << "  --help                        Show this help\n";
}

std::pair<StudyOptions, bool> parse_options(const int argc, char** argv) {
  StudyOptions options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--mapping") {
      options.mapping = require_argument(argc, argv, index);
    } else if (argument == "--phase-manifest") {
      options.phase_manifest = require_argument(argc, argv, index);
    } else if (argument == "--input-template") {
      options.input_template = require_argument(argc, argv, index);
    } else if (argument == "--aligned-input") {
      options.aligned_input = require_argument(argc, argv, index);
    } else if (argument == "--policy") {
      options.policy = require_argument(argc, argv, index);
    } else if (argument == "--neighbor-calibration") {
      options.neighbor_calibration = require_argument(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_argument(argc, argv, index);
      options.output_explicit = true;
    } else if (argument == "--template-input") {
      options.template_input = require_argument(argc, argv, index);
    } else if (argument == "--tree") {
      options.tree = require_argument(argc, argv, index);
    } else if (argument == "--run") {
      options.run = parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--pedestal-run") {
      options.pedestal_run =
          parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--phase-direction") {
      options.direction = require_argument(argc, argv, index);
    } else if (argument == "--phase-rotation") {
      options.phase_rotation =
          parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--fit-start") {
      options.fit_start =
          parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--fit-end") {
      options.fit_end = parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--shift-min") {
      options.shift_min =
          parse_double(require_argument(argc, argv, index), argument);
    } else if (argument == "--shift-max") {
      options.shift_max =
          parse_double(require_argument(argc, argv, index), argument);
    } else if (argument == "--shift-step") {
      options.shift_step =
          parse_double(require_argument(argc, argv, index), argument);
    } else if (argument == "--smoothing-sigma-bins") {
      options.smoothing_sigma_bins =
          parse_double(require_argument(argc, argv, index), argument);
    } else if (argument == "--templates-only") {
      options.templates_only = true;
    } else if (argument == "--density-plots-only") {
      options.density_plots_only = true;
    } else if (argument == "--unnormalized-density-plots-only") {
      options.unnormalized_density_plots_only = true;
    } else if (argument == "--max-phase-events") {
      options.max_phase_events =
          std::stoll(require_argument(argc, argv, index));
    } else if (argument == "--max-run-events") {
      options.max_run_events =
          std::stoll(require_argument(argc, argv, index));
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (options.direction != "auto" && options.direction != "forward" &&
      options.direction != "reverse") {
    throw std::runtime_error("--phase-direction must be auto, forward, or reverse");
  }
  if (options.phase_rotation < -1 || options.phase_rotation >= kPhases) {
    throw std::runtime_error("--phase-rotation must be auto (-1) or in [0,15]");
  }
  const int exclusive_modes = static_cast<int>(options.templates_only) +
                              static_cast<int>(options.density_plots_only) +
                              static_cast<int>(
                                  options.unnormalized_density_plots_only);
  if (exclusive_modes > 1) {
    throw std::runtime_error(
        "template/density-only modes are mutually exclusive");
  }
  if (options.fit_start < 3 || options.fit_end >= kSamples ||
      options.fit_start >= options.fit_end) {
    throw std::runtime_error("invalid template-fit sample window");
  }
  if (!(options.shift_step > 0.0) || options.shift_min > options.shift_max ||
      !(options.smoothing_sigma_bins > 0.0)) {
    throw std::runtime_error("invalid shift grid or smoothing width");
  }
  if (static_cast<double>(options.fit_start) - options.shift_max < 0.0 ||
      static_cast<double>(options.fit_end) - options.shift_min >
          pst::fine_coordinate(pst::kFineSampleCount - 1U)) {
    throw std::runtime_error("shift grid moves the fit outside template support");
  }
  if (options.max_phase_events == 0 || options.max_phase_events < -1 ||
      options.max_run_events == 0 || options.max_run_events < -1) {
    throw std::runtime_error("event limits must be positive or -1");
  }
  if ((options.max_phase_events >= 0 || options.max_run_events >= 0) &&
      !options.output_explicit) {
    throw std::runtime_error("diagnostic event limits require an explicit --output");
  }
  return {options, help};
}

std::map<std::string, std::size_t> csv_columns(
    const std::vector<std::string>& header) {
  std::map<std::string, std::size_t> result;
  for (std::size_t index = 0U; index < header.size(); ++index) {
    result.emplace(header[index], index);
  }
  return result;
}

std::size_t required_column(const std::map<std::string, std::size_t>& columns,
                            const std::string& name,
                            const std::string& path) {
  const auto found = columns.find(name);
  if (found == columns.end()) {
    throw std::runtime_error(path + ": missing column '" + name + "'");
  }
  return found->second;
}

bool parse_bool(const std::string& value, const std::string& context) {
  if (value == "1" || value == "true" || value == "True") {
    return true;
  }
  if (value == "0" || value == "false" || value == "False") {
    return false;
  }
  throw std::runtime_error(context + ": invalid boolean '" + value + "'");
}

double parse_optional_number(const std::string& value,
                             const std::string& context) {
  std::size_t used = 0U;
  double result = 0.0;
  try {
    result = std::stod(value, &used);
  } catch (const std::exception&) {
    throw std::runtime_error(context + ": invalid number '" + value + "'");
  }
  if (used != value.size()) {
    throw std::runtime_error(context + ": invalid number '" + value + "'");
  }
  return result;
}

bool in_cluster(const int crystal) {
  return std::find(kCluster.begin(), kCluster.end(), crystal) != kCluster.end();
}

bool is_neighbor(const int crystal) {
  return in_cluster(crystal) && crystal != 12;
}

ReconstructionConfig load_reconstruction_config(
    const StudyOptions& options,
    const std::vector<MappingRow>& mapping) {
  ReconstructionConfig config;
  config.crystal_correction.fill(std::numeric_limits<double>::quiet_NaN());
  std::ifstream input(options.policy);
  if (!input) {
    throw std::runtime_error("cannot open channel policy: " + options.policy);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty channel policy: " + options.policy);
  }
  const auto header = split_csv(line);
  const auto columns = csv_columns(header);
  const std::size_t detector_col =
      required_column(columns, "detector_channel", options.policy);
  const std::size_t crystal_col = required_column(columns, "crystal", options.policy);
  const std::size_t sipm_col = required_column(columns, "sipm", options.policy);
  const std::size_t hardware_col =
      required_column(columns, "hardware_channel", options.policy);
  const std::size_t enabled_col =
      required_column(columns, "frozen_enabled", options.policy);
  const std::size_t count_col =
      required_column(columns, "enabled_in_crystal", options.policy);
  const std::size_t correction_col =
      required_column(columns, "missing_channel_correction", options.policy);
  const std::size_t coefficient_col =
      required_column(columns, "reference_s5_s14_coefficient", options.policy);
  std::array<bool, kDetectorChannels> seen{};
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    const std::string context = options.policy + ":" + std::to_string(line_number);
    if (fields.size() != header.size()) {
      throw std::runtime_error(context + ": wrong field count");
    }
    const int detector = parse_int(fields[detector_col], context);
    if (detector < 0 || detector >= kDetectorChannels || seen[detector]) {
      throw std::runtime_error(context + ": invalid detector channel");
    }
    seen[detector] = true;
    PolicyChannel& channel = config.channels[static_cast<std::size_t>(detector)];
    channel.detector = detector;
    channel.crystal = parse_int(fields[crystal_col], context);
    channel.sipm = parse_int(fields[sipm_col], context);
    channel.hardware = parse_int(fields[hardware_col], context);
    channel.enabled = parse_bool(fields[enabled_col], context);
    channel.enabled_in_crystal = parse_int(fields[count_col], context);
    channel.crystal_correction = parse_double(fields[correction_col], context);
    channel.box_coefficient =
        parse_optional_number(fields[coefficient_col], context);
    channel.fpga = channel.hardware / 144;
    if (channel.detector != 16 * channel.crystal + channel.sipm ||
        channel.hardware < 0 || channel.hardware >= kHardwareChannels) {
      throw std::runtime_error(context + ": inconsistent detector mapping");
    }
    if (channel.enabled &&
        (!(channel.box_coefficient > 0.0) ||
         !std::isfinite(channel.box_coefficient))) {
      throw std::runtime_error(context + ": enabled channel has no coefficient");
    }
    config.crystal_correction[static_cast<std::size_t>(channel.crystal)] =
        channel.crystal_correction;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error("policy does not cover detector channels 0-399");
  }
  for (const MappingRow& row : mapping) {
    const int detector = 16 * row.crystal + row.sipm;
    if (config.channels[static_cast<std::size_t>(detector)].hardware != row.channel) {
      throw std::runtime_error("policy and detector mapping disagree for channel " +
                               std::to_string(detector));
    }
  }

  std::ifstream neighbor(options.neighbor_calibration);
  if (!neighbor || !std::getline(neighbor, line)) {
    throw std::runtime_error("cannot read neighbor calibration: " +
                             options.neighbor_calibration);
  }
  const auto neighbor_header = split_csv(line);
  const auto neighbor_columns = csv_columns(neighbor_header);
  const std::size_t window_col = required_column(
      neighbor_columns, "window_id", options.neighbor_calibration);
  const std::size_t detector_neighbor_col = required_column(
      neighbor_columns, "detector_channel", options.neighbor_calibration);
  const std::size_t valid_col = required_column(
      neighbor_columns, "fit_valid", options.neighbor_calibration);
  const std::size_t neighbor_coefficient_col = required_column(
      neighbor_columns, "window_coefficient", options.neighbor_calibration);
  std::array<bool, kDetectorChannels> neighbor_seen{};
  line_number = 1;
  while (std::getline(neighbor, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    const std::string context = options.neighbor_calibration + ":" +
                                std::to_string(line_number);
    if (fields.size() != neighbor_header.size() ||
        parse_int(fields[window_col], context) != kNeighborWindowId) {
      continue;
    }
    const int detector = parse_int(fields[detector_neighbor_col], context);
    if (detector < 0 || detector >= kDetectorChannels ||
        neighbor_seen[static_cast<std::size_t>(detector)] ||
        !is_neighbor(config.channels[static_cast<std::size_t>(detector)].crystal)) {
      throw std::runtime_error(context + ": invalid neighbor channel");
    }
    neighbor_seen[static_cast<std::size_t>(detector)] = true;
    PolicyChannel& channel = config.channels[static_cast<std::size_t>(detector)];
    if (channel.enabled) {
      if (!parse_bool(fields[valid_col], context)) {
        throw std::runtime_error(context + ": enabled neighbor fit is invalid");
      }
      channel.box_coefficient =
          parse_double(fields[neighbor_coefficient_col], context);
    }
  }
  for (const PolicyChannel& channel : config.channels) {
    if (is_neighbor(channel.crystal) &&
        !neighbor_seen[static_cast<std::size_t>(channel.detector)]) {
      throw std::runtime_error("missing [6,9] neighbor coefficient for detector " +
                               std::to_string(channel.detector));
    }
  }
  return config;
}

std::array<int, kCrystals> load_phase_manifest(const std::string& path) {
  std::array<int, kCrystals> starts{};
  starts.fill(-1);
  std::ifstream input(path);
  std::string line;
  if (!input || !std::getline(input, line)) {
    throw std::runtime_error("cannot read phase manifest: " + path);
  }
  const auto header = split_csv(line);
  const auto columns = csv_columns(header);
  const std::size_t crystal_col = required_column(columns, "crystal", path);
  const std::size_t run_col = required_column(columns, "phase0_run", path);
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    const std::string context = path + ":" + std::to_string(line_number);
    if (fields.size() != header.size()) {
      throw std::runtime_error(context + ": wrong field count");
    }
    const int crystal = parse_int(fields[crystal_col], context);
    const int run = parse_int(fields[run_col], context);
    if (crystal < 0 || crystal >= kCrystals || run < 0 ||
        starts[static_cast<std::size_t>(crystal)] >= 0) {
      throw std::runtime_error(context + ": duplicate or invalid crystal/run");
    }
    starts[static_cast<std::size_t>(crystal)] = run;
  }
  if (std::find(starts.begin(), starts.end(), -1) != starts.end()) {
    throw std::runtime_error("phase manifest must cover all 25 crystals");
  }
  return starts;
}

void load_frozen_template_validation(
    const StudyOptions& options,
    const std::vector<MappingRow>& mapping,
    std::array<TemplateChannel, kDetectorChannels>& templates,
    std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs,
    pst::PhaseOrdering& ordering,
    int& rotation) {
  for (const MappingRow& row : mapping) {
    templates[static_cast<std::size_t>(16 * row.crystal + row.sipm)].mapping =
        row;
  }

  const std::string template_path =
      join_path({options.template_input, "phase_templates.csv"});
  std::ifstream template_input(template_path);
  std::string line;
  if (!template_input || !std::getline(template_input, line)) {
    throw std::runtime_error("cannot read frozen templates: " + template_path);
  }
  const auto template_header = split_csv(line);
  const auto template_columns = csv_columns(template_header);
  const std::size_t crystal_col =
      required_column(template_columns, "crystal", template_path);
  const std::size_t sipm_col =
      required_column(template_columns, "sipm", template_path);
  const std::size_t ordering_col =
      required_column(template_columns, "phase_ordering", template_path);
  const std::size_t rotation_col =
      required_column(template_columns, "phase_rotation", template_path);
  const std::size_t index_col =
      required_column(template_columns, "fine_index", template_path);
  const std::size_t raw_col =
      required_column(template_columns, "raw_interleaved", template_path);
  const std::size_t prediction_col = required_column(
      template_columns, "leave_one_out_prediction", template_path);
  const std::size_t weight_col =
      required_column(template_columns, "robust_weight", template_path);
  const std::size_t smooth_col =
      required_column(template_columns, "smoothed_template", template_path);
  std::vector<bool> seen_template(
      static_cast<std::size_t>(kDetectorChannels) * pst::kFineSampleCount,
      false);
  bool convention_set = false;
  int template_line = 1;
  while (std::getline(template_input, line)) {
    ++template_line;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    const std::string context =
        template_path + ":" + std::to_string(template_line);
    if (fields.size() != template_header.size()) {
      throw std::runtime_error(context + ": wrong field count");
    }
    const int crystal = parse_int(fields[crystal_col], context);
    const int sipm = parse_int(fields[sipm_col], context);
    const int index = parse_int(fields[index_col], context);
    const int row_rotation = parse_int(fields[rotation_col], context);
    const std::string& row_ordering = fields[ordering_col];
    if (crystal < 0 || crystal >= kCrystals || sipm < 0 || sipm >= kSipms ||
        index < 0 || index >= static_cast<int>(pst::kFineSampleCount) ||
        row_rotation < 0 || row_rotation >= kPhases ||
        (row_ordering != "forward" && row_ordering != "reverse")) {
      throw std::runtime_error(context + ": invalid template index/convention");
    }
    const pst::PhaseOrdering row_direction =
        row_ordering == "forward" ? pst::PhaseOrdering::forward
                                  : pst::PhaseOrdering::reverse;
    if (!convention_set) {
      ordering = row_direction;
      rotation = row_rotation;
      convention_set = true;
    } else if (ordering != row_direction || rotation != row_rotation) {
      throw std::runtime_error(context + ": inconsistent phase convention");
    }
    const int detector = 16 * crystal + sipm;
    const std::size_t cell =
        static_cast<std::size_t>(detector) * pst::kFineSampleCount +
        static_cast<std::size_t>(index);
    if (seen_template[cell]) {
      throw std::runtime_error(context + ": duplicate fine-template bin");
    }
    seen_template[cell] = true;
    TemplateChannel& channel = templates[static_cast<std::size_t>(detector)];
    channel.raw[static_cast<std::size_t>(index)] =
        parse_double(fields[raw_col], context);
    channel.leave_one_out_prediction[static_cast<std::size_t>(index)] =
        parse_double(fields[prediction_col], context);
    channel.robust_weights[static_cast<std::size_t>(index)] =
        parse_double(fields[weight_col], context);
    channel.smooth[static_cast<std::size_t>(index)] =
        parse_double(fields[smooth_col], context);
  }
  if (!convention_set ||
      std::find(seen_template.begin(), seen_template.end(), false) !=
          seen_template.end()) {
    throw std::runtime_error(template_path +
                             ": incomplete frozen template coverage");
  }

  // The CSV is human-readable and historically used default stream
  // precision. Override its bin values from the frozen ROOT tree so the red
  // curve is the exact template that was extracted, not a rounded replay.
  const std::string template_root_path = join_path(
      {options.template_input, "phase_scan_template_validation.root"});
  std::unique_ptr<TFile> template_root(
      TFile::Open(template_root_path.c_str(), "READ"));
  if (!template_root || template_root->IsZombie()) {
    throw std::runtime_error("cannot read frozen template ROOT file: " +
                             template_root_path);
  }
  TTree* template_tree = nullptr;
  template_root->GetObject("phase_templates", template_tree);
  if (template_tree == nullptr) {
    throw std::runtime_error("missing phase_templates tree in " +
                             template_root_path);
  }
  for (const char* branch :
       {"crystal", "sipm", "hardware_channel", "fine_index",
        "raw_interleaved", "leave_one_out_prediction", "robust_weight",
        "smoothed_template", "phase_ordering", "phase_rotation"}) {
    require_branch(*template_tree, branch);
  }
  template_tree->SetBranchStatus("*", 0);
  for (const char* branch :
       {"crystal", "sipm", "hardware_channel", "fine_index",
        "raw_interleaved", "leave_one_out_prediction", "robust_weight",
        "smoothed_template", "phase_ordering", "phase_rotation"}) {
    template_tree->SetBranchStatus(branch, 1);
  }
  int root_crystal = -1;
  int root_sipm = -1;
  int root_hardware = -1;
  int root_index = -1;
  int root_rotation = -1;
  double root_raw = 0.0;
  double root_prediction = 0.0;
  double root_weight = 0.0;
  double root_smooth = 0.0;
  std::string* root_ordering = nullptr;
  template_tree->SetBranchAddress("crystal", &root_crystal);
  template_tree->SetBranchAddress("sipm", &root_sipm);
  template_tree->SetBranchAddress("hardware_channel", &root_hardware);
  template_tree->SetBranchAddress("fine_index", &root_index);
  template_tree->SetBranchAddress("raw_interleaved", &root_raw);
  template_tree->SetBranchAddress("leave_one_out_prediction", &root_prediction);
  template_tree->SetBranchAddress("robust_weight", &root_weight);
  template_tree->SetBranchAddress("smoothed_template", &root_smooth);
  template_tree->SetBranchAddress("phase_ordering", &root_ordering);
  template_tree->SetBranchAddress("phase_rotation", &root_rotation);
  std::vector<bool> seen_root(
      static_cast<std::size_t>(kDetectorChannels) * pst::kFineSampleCount,
      false);
  for (long long entry = 0; entry < template_tree->GetEntries(); ++entry) {
    if (template_tree->GetEntry(entry) <= 0 || root_crystal < 0 ||
        root_crystal >= kCrystals || root_sipm < 0 || root_sipm >= kSipms ||
        root_index < 0 ||
        root_index >= static_cast<int>(pst::kFineSampleCount) ||
        root_ordering == nullptr ||
        (*root_ordering != "forward" && *root_ordering != "reverse")) {
      throw std::runtime_error(template_root_path +
                               ": invalid phase-template tree entry");
    }
    const int detector = 16 * root_crystal + root_sipm;
    const TemplateChannel& mapped =
        templates[static_cast<std::size_t>(detector)];
    const pst::PhaseOrdering root_direction =
        *root_ordering == "forward" ? pst::PhaseOrdering::forward
                                    : pst::PhaseOrdering::reverse;
    if (root_hardware != mapped.mapping.channel || root_direction != ordering ||
        root_rotation != rotation || !std::isfinite(root_raw) ||
        !std::isfinite(root_prediction) || !std::isfinite(root_weight) ||
        root_weight < 0.0 || root_weight > 1.0 ||
        !std::isfinite(root_smooth)) {
      throw std::runtime_error(template_root_path +
                               ": inconsistent frozen template metadata");
    }
    const std::size_t cell =
        static_cast<std::size_t>(detector) * pst::kFineSampleCount +
        static_cast<std::size_t>(root_index);
    if (seen_root[cell]) {
      throw std::runtime_error(template_root_path +
                               ": duplicate template tree entry");
    }
    seen_root[cell] = true;
    TemplateChannel& channel = templates[static_cast<std::size_t>(detector)];
    channel.raw[static_cast<std::size_t>(root_index)] = root_raw;
    channel.leave_one_out_prediction[static_cast<std::size_t>(root_index)] =
        root_prediction;
    channel.robust_weights[static_cast<std::size_t>(root_index)] = root_weight;
    channel.smooth[static_cast<std::size_t>(root_index)] = root_smooth;
  }
  template_tree->ResetBranchAddresses();
  if (std::find(seen_root.begin(), seen_root.end(), false) != seen_root.end()) {
    throw std::runtime_error(template_root_path +
                             ": incomplete template tree coverage");
  }

  const std::string calibration_path =
      join_path({options.template_input, "template_channel_calibration.csv"});
  std::ifstream calibration_input(calibration_path);
  if (!calibration_input || !std::getline(calibration_input, line)) {
    throw std::runtime_error("cannot read template calibration: " +
                             calibration_path);
  }
  const auto calibration_header = split_csv(line);
  const auto calibration_columns = csv_columns(calibration_header);
  const std::size_t detector_col = required_column(
      calibration_columns, "detector_channel", calibration_path);
  const std::size_t normalization_col =
      required_column(calibration_columns, "normalization", calibration_path);
  const std::size_t template_valid_col = required_column(
      calibration_columns, "template_valid", calibration_path);
  const std::size_t coefficient_col = required_column(
      calibration_columns, "template_coefficient", calibration_path);
  std::array<bool, kDetectorChannels> seen_channel{};
  int calibration_line = 1;
  while (std::getline(calibration_input, line)) {
    ++calibration_line;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    const std::string context =
        calibration_path + ":" + std::to_string(calibration_line);
    if (fields.size() != calibration_header.size()) {
      throw std::runtime_error(context + ": wrong field count");
    }
    const int detector = parse_int(fields[detector_col], context);
    if (detector < 0 || detector >= kDetectorChannels ||
        seen_channel[static_cast<std::size_t>(detector)]) {
      throw std::runtime_error(context + ": duplicate/invalid detector");
    }
    seen_channel[static_cast<std::size_t>(detector)] = true;
    TemplateChannel& channel = templates[static_cast<std::size_t>(detector)];
    channel.normalization =
        parse_double(fields[normalization_col], context);
    channel.valid_template = parse_bool(fields[template_valid_col], context);
    channel.coefficient = parse_optional_number(fields[coefficient_col], context);
    if (channel.valid_template &&
        (!(channel.normalization > 0.0) ||
         !std::isfinite(channel.normalization))) {
      throw std::runtime_error(context +
                               ": valid template has invalid normalization");
    }
  }
  if (std::find(seen_channel.begin(), seen_channel.end(), false) !=
      seen_channel.end()) {
    throw std::runtime_error(calibration_path +
                             ": incomplete detector coverage");
  }

  const std::string run_path =
      join_path({options.template_input, "phase_scan_run_summary.csv"});
  std::ifstream run_input(run_path);
  if (!run_input || !std::getline(run_input, line)) {
    throw std::runtime_error("cannot read phase-run summary: " + run_path);
  }
  const auto run_header = split_csv(line);
  const auto run_columns = csv_columns(run_header);
  const std::size_t run_crystal_col =
      required_column(run_columns, "crystal", run_path);
  const std::size_t phase_col = required_column(run_columns, "phase", run_path);
  const std::size_t run_col = required_column(run_columns, "run", run_path);
  const std::size_t clean_col = required_column(run_columns, "clean", run_path);
  const std::size_t scale_col =
      required_column(run_columns, "run_scale", run_path);
  std::array<bool, kCrystals * kPhases> seen_run{};
  int run_line = 1;
  while (std::getline(run_input, line)) {
    ++run_line;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    const std::string context = run_path + ":" + std::to_string(run_line);
    if (fields.size() != run_header.size()) {
      throw std::runtime_error(context + ": wrong field count");
    }
    const int crystal = parse_int(fields[run_crystal_col], context);
    const int phase = parse_int(fields[phase_col], context);
    if (crystal < 0 || crystal >= kCrystals || phase < 0 || phase >= kPhases) {
      throw std::runtime_error(context + ": invalid crystal/phase");
    }
    const std::size_t index =
        static_cast<std::size_t>(crystal * kPhases + phase);
    if (seen_run[index]) {
      throw std::runtime_error(context + ": duplicate crystal/phase");
    }
    seen_run[index] = true;
    PhaseRunSummary& summary = phase_runs[index];
    summary.crystal = crystal;
    summary.phase = phase;
    summary.run = parse_int(fields[run_col], context);
    summary.clean = std::stoll(fields[clean_col]);
    summary.scale = parse_double(fields[scale_col], context);
    if (summary.run < 0 || summary.clean < 0 || !(summary.scale > 0.0) ||
        !std::isfinite(summary.scale)) {
      throw std::runtime_error(context + ": invalid frozen run metadata");
    }
  }
  if (std::find(seen_run.begin(), seen_run.end(), false) != seen_run.end()) {
    throw std::runtime_error(run_path + ": incomplete phase-run coverage");
  }
}

std::array<MappingRow, kSipms> crystal_mapping(
    const std::vector<MappingRow>& mapping, const int crystal) {
  std::array<MappingRow, kSipms> result{};
  std::array<bool, kSipms> seen{};
  for (const MappingRow& row : mapping) {
    if (row.crystal != crystal) {
      continue;
    }
    if (row.sipm < 0 || row.sipm >= kSipms || seen[row.sipm]) {
      throw std::runtime_error("invalid SiPM mapping for crystal " +
                               std::to_string(crystal));
    }
    result[static_cast<std::size_t>(row.sipm)] = row;
    seen[static_cast<std::size_t>(row.sipm)] = true;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error("crystal does not contain 16 mapped SiPMs");
  }
  return result;
}

double waveform_pedestal(const std::uint32_t* samples) {
  return (static_cast<double>(samples[0]) + static_cast<double>(samples[1]) +
          static_cast<double>(samples[2])) /
         static_cast<double>(kPedestalSamples);
}

double broad_signal(const pst::Waveform& waveform) {
  return std::accumulate(waveform.begin() + 3, waveform.end(), 0.0);
}

std::string good_branch_name(TTree& tree) {
  if (tree.GetBranch("good_channel_16i") != nullptr) {
    return "good_channel_16i";
  }
  if (tree.GetBranch("good") != nullptr) {
    return "good";
  }
  throw std::runtime_error("missing good-channel branch");
}

void require_input_branches(TTree& tree) {
  for (const char* branch : {"event_number", "num_samples", "adc", "tot",
                             "hamming"}) {
    require_branch(tree, branch);
  }
}

std::vector<StoredPhaseEvent> read_phase_events(
    const StudyOptions& options,
    const ReconstructionConfig& config,
    const std::array<MappingRow, kSipms>& mapping,
    PhaseRunSummary& summary) {
  const std::string path = format_input_path(options.input_template, summary.run);
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open phase-scan file: " + path);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("missing tree in " + path);
  }
  require_input_branches(*tree);
  const std::string good_branch = good_branch_name(*tree);
  tree->SetBranchStatus("*", 0);
  for (const std::string& branch : {std::string("num_samples"),
                                    std::string("adc"), std::string("tot"),
                                    std::string("hamming"), good_branch}) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }
  std::uint32_t num_samples = 0U;
  std::array<std::uint32_t, kHardwareChannels * kSamples> adc{};
  std::array<std::uint32_t, kHardwareChannels * kSamples> tot{};
  std::array<std::uint32_t, kHardwareChannels * kSamples> hamming{};
  std::array<Bool_t, kHardwareChannels> good{};
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(32LL * 1024LL * 1024LL);
  summary.total = tree->GetEntries();
  summary.processed = options.max_phase_events < 0
                          ? summary.total
                          : std::min(summary.total, options.max_phase_events);
  std::vector<StoredPhaseEvent> events;
  events.reserve(static_cast<std::size_t>(summary.processed));
  for (long long entry = 0; entry < summary.processed; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed reading " + path);
    }
    bool bad_samples = num_samples < static_cast<std::uint32_t>(kSamples);
    bool bad_good = false;
    bool has_tot = false;
    bool has_hamming = false;
    bool saturated = false;
    for (const MappingRow& row : mapping) {
      const int detector = 16 * summary.crystal + row.sipm;
      if (!config.channels[static_cast<std::size_t>(detector)].enabled) {
        continue;
      }
      bad_good = bad_good || !good[static_cast<std::size_t>(row.channel)];
      const std::size_t offset =
          static_cast<std::size_t>(row.channel * kSamples);
      for (int sample = 0; sample < kSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || adc[cell] >= kAdcSaturation;
      }
    }
    summary.reject_num_samples += bad_samples;
    summary.reject_good += bad_good;
    summary.reject_tot += has_tot;
    summary.reject_hamming += has_hamming;
    summary.reject_saturation += saturated;
    if (bad_samples || bad_good || has_tot || has_hamming || saturated) {
      continue;
    }
    StoredPhaseEvent event;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const MappingRow& row = mapping[static_cast<std::size_t>(sipm)];
      const std::uint32_t* samples =
          adc.data() + static_cast<std::size_t>(row.channel * kSamples);
      const double pedestal = waveform_pedestal(samples);
      for (int sample = 0; sample < kSamples; ++sample) {
        event.waveforms[static_cast<std::size_t>(sipm)]
                       [static_cast<std::size_t>(sample)] =
            static_cast<double>(samples[sample]) - pedestal;
      }
      const int detector = 16 * summary.crystal + sipm;
      if (config.channels[static_cast<std::size_t>(detector)].enabled) {
        event.crystal_signal +=
            broad_signal(event.waveforms[static_cast<std::size_t>(sipm)]);
      }
    }
    events.push_back(std::move(event));
  }
  summary.clean = static_cast<long long>(events.size());
  tree->ResetBranchAddresses();
  return events;
}

double robust_center(std::vector<double> values) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return quantile(std::move(values), 0.5);
}

PhaseRunSummary build_phase_run_summary(
    const StudyOptions& options,
    const ReconstructionConfig& config,
    const std::array<MappingRow, kSipms>& mapping,
    const int crystal,
    const int phase,
    const int run) {
  PhaseRunSummary summary;
  summary.crystal = crystal;
  summary.phase = phase;
  summary.run = run;
  const std::vector<StoredPhaseEvent> events =
      read_phase_events(options, config, mapping, summary);
  std::vector<double> signals;
  signals.reserve(events.size());
  for (const StoredPhaseEvent& event : events) {
    signals.push_back(event.crystal_signal);
  }
  summary.crystal_fit = fit_high_energy_peak(
      signals, kFitWindowSigma,
      "phase_crystal_fit_c" + std::to_string(crystal) + "_p" +
          std::to_string(phase));
  double low = std::numeric_limits<double>::quiet_NaN();
  double high = std::numeric_limits<double>::quiet_NaN();
  if (summary.crystal_fit.valid) {
    low = summary.crystal_fit.range_low;
    high = summary.crystal_fit.range_high;
    summary.response = summary.crystal_fit.mean;
  } else {
    summary.fallback_selection = true;
    low = quantile(signals, 0.55);
    high = quantile(signals, 0.98);
    std::vector<double> selected;
    for (const double signal : signals) {
      if (signal >= low && signal <= high) {
        selected.push_back(signal);
      }
    }
    summary.response = robust_center(std::move(selected));
  }
  std::array<std::array<Moments, kSamples>, kSipms> moments{};
  for (const StoredPhaseEvent& event : events) {
    if (event.crystal_signal < low || event.crystal_signal > high) {
      continue;
    }
    ++summary.core;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      for (int sample = 0; sample < kSamples; ++sample) {
        moments[static_cast<std::size_t>(sipm)]
               [static_cast<std::size_t>(sample)]
                   .add(event.waveforms[static_cast<std::size_t>(sipm)]
                                       [static_cast<std::size_t>(sample)]);
      }
    }
  }
  if (summary.core < 50 || !(summary.response > 0.0) ||
      !std::isfinite(summary.response)) {
    throw std::runtime_error("insufficient phase-scan core events in run " +
                             std::to_string(run) + " (clean=" +
                             std::to_string(summary.clean) + ", core=" +
                             std::to_string(summary.core) + ", response=" +
                             std::to_string(summary.response) + ")");
  }
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    for (int sample = 0; sample < kSamples; ++sample) {
      summary.mean_waveforms[static_cast<std::size_t>(sipm)]
                            [static_cast<std::size_t>(sample)] =
          moments[static_cast<std::size_t>(sipm)]
                 [static_cast<std::size_t>(sample)]
                     .mean();
    }
  }
  return summary;
}

double roughness(const pst::FineTemplate& values) {
  double minimum = std::numeric_limits<double>::infinity();
  double maximum = -std::numeric_limits<double>::infinity();
  for (std::size_t index = 0U; index < values.size(); ++index) {
    const double coordinate = pst::fine_coordinate(index);
    if (coordinate >= 3.0 && coordinate <= 19.0) {
      minimum = std::min(minimum, values[index]);
      maximum = std::max(maximum, values[index]);
    }
  }
  const double scale = std::max(1.0, maximum - minimum);
  double score = 0.0;
  for (std::size_t index = 1U; index + 1U < values.size(); ++index) {
    const double coordinate = pst::fine_coordinate(index);
    if (coordinate < 3.0 || coordinate > 19.0) {
      continue;
    }
    const double second = values[index - 1U] - 2.0 * values[index] +
                          values[index + 1U];
    score += second * second / (scale * scale);
  }
  return score;
}

pst::FineTemplate subtract_baseline(pst::FineTemplate values) {
  double baseline = 0.0;
  std::size_t count = 0U;
  for (std::size_t index = 0U; index < values.size(); ++index) {
    if (pst::fine_coordinate(index) < 3.0) {
      baseline += values[index];
      ++count;
    }
  }
  baseline /= static_cast<double>(count);
  for (double& value : values) {
    value -= baseline;
  }
  return values;
}

double phase_shift(const int phase,
                   const pst::PhaseOrdering ordering,
                   const int rotation) {
  const std::size_t ordered =
      pst::ordered_phase(static_cast<std::size_t>(phase), ordering,
                         static_cast<std::size_t>(rotation));
  return -static_cast<double>(ordered) / static_cast<double>(kPhases);
}

double template_normalization(const pst::FineTemplate& templ,
                              const pst::PhaseOrdering ordering,
                              const int rotation) {
  double total = 0.0;
  for (int phase = 0; phase < kPhases; ++phase) {
    const double shift = phase_shift(phase, ordering, rotation);
    double integral = 0.0;
    for (int sample = 3; sample < kSamples; ++sample) {
      integral += pst::interpolate(templ, static_cast<double>(sample) - shift);
    }
    total += integral;
  }
  return total / static_cast<double>(kPhases);
}

void prepare_templates(
    const StudyOptions& options,
    const ReconstructionConfig& config,
    std::array<TemplateChannel, kDetectorChannels>& templates,
    std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs,
    pst::PhaseOrdering& ordering,
    int& rotation,
    double& best_score,
    double& second_score) {
  best_score = std::numeric_limits<double>::infinity();
  second_score = std::numeric_limits<double>::infinity();
  for (TemplateChannel& channel : templates) {
    channel.raw_forward = subtract_baseline(
        pst::interleave(channel.phase_waveforms, pst::PhaseOrdering::forward));
    channel.raw_reverse = subtract_baseline(
        pst::interleave(channel.phase_waveforms, pst::PhaseOrdering::reverse));
    channel.roughness_forward = roughness(channel.raw_forward);
    channel.roughness_reverse = roughness(channel.raw_reverse);
  }
  const std::array<pst::PhaseOrdering, 2> orderings{{
      pst::PhaseOrdering::forward, pst::PhaseOrdering::reverse}};
  for (const pst::PhaseOrdering candidate_ordering : orderings) {
    if ((options.direction == "forward" &&
         candidate_ordering != pst::PhaseOrdering::forward) ||
        (options.direction == "reverse" &&
         candidate_ordering != pst::PhaseOrdering::reverse)) {
      continue;
    }
    for (int candidate_rotation = 0; candidate_rotation < kPhases;
         ++candidate_rotation) {
      if (options.phase_rotation >= 0 &&
          candidate_rotation != options.phase_rotation) {
        continue;
      }
      double score = 0.0;
      for (const TemplateChannel& channel : templates) {
        const int detector = 16 * channel.mapping.crystal + channel.mapping.sipm;
        if (!config.channels[static_cast<std::size_t>(detector)].enabled) {
          continue;
        }
        const pst::FineTemplate candidate = subtract_baseline(pst::interleave(
            channel.phase_waveforms, candidate_ordering,
            static_cast<std::size_t>(candidate_rotation)));
        score += roughness(candidate);
      }
      if (score < best_score) {
        second_score = best_score;
        best_score = score;
        ordering = candidate_ordering;
        rotation = candidate_rotation;
      } else if (score < second_score) {
        second_score = score;
      }
    }
  }
  for (TemplateChannel& channel : templates) {
    channel.raw = subtract_baseline(pst::interleave(
        channel.phase_waveforms, ordering, static_cast<std::size_t>(rotation)));
    const pst::RobustSmoothResult robust = pst::robust_smooth_template(
        channel.raw, options.smoothing_sigma_bins);
    channel.leave_one_out_prediction =
        subtract_baseline(robust.leave_one_out_prediction);
    channel.robust_weights = robust.weights;
    channel.smooth = subtract_baseline(robust.values);
    channel.rejected_fine_bins = robust.rejected_count;
    channel.robust_residual_scale = robust.residual_scale;
    channel.robust_rejection_cutoff = robust.rejection_cutoff;
    channel.roughness_raw = roughness(channel.raw);
    channel.roughness_smooth = roughness(channel.smooth);
    channel.normalization =
        template_normalization(channel.smooth, ordering, rotation);
    channel.valid_template = std::isfinite(channel.normalization) &&
                             channel.normalization > 1.0;
    if (channel.valid_template) {
      for (double& value : channel.raw) {
        value /= channel.normalization;
      }
      for (double& value : channel.smooth) {
        value /= channel.normalization;
      }
      for (double& value : channel.leave_one_out_prediction) {
        value /= channel.normalization;
      }
      channel.robust_residual_scale /= channel.normalization;
      channel.robust_rejection_cutoff /= channel.normalization;
    }
  }
  (void)phase_runs;
}

void build_phase_scan_templates(
    const StudyOptions& options,
    const ReconstructionConfig& config,
    const std::vector<MappingRow>& mapping,
    const std::array<int, kCrystals>& phase_starts,
    std::array<TemplateChannel, kDetectorChannels>& templates,
    std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs) {
  for (const MappingRow& row : mapping) {
    TemplateChannel& channel =
        templates[static_cast<std::size_t>(16 * row.crystal + row.sipm)];
    channel.mapping = row;
  }
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    const auto mapped = crystal_mapping(mapping, crystal);
    std::array<double, kPhases> responses{};
    for (int phase = 0; phase < kPhases; ++phase) {
      PhaseRunSummary& summary =
          phase_runs[static_cast<std::size_t>(crystal * kPhases + phase)];
      summary = build_phase_run_summary(
          options, config, mapped, crystal, phase,
          phase_starts[static_cast<std::size_t>(crystal)] + phase);
      responses[static_cast<std::size_t>(phase)] = summary.response;
    }
    const double reference = robust_center(
        std::vector<double>(responses.begin(), responses.end()));
    for (int phase = 0; phase < kPhases; ++phase) {
      PhaseRunSummary& summary =
          phase_runs[static_cast<std::size_t>(crystal * kPhases + phase)];
      summary.scale = reference / summary.response;
      for (int sipm = 0; sipm < kSipms; ++sipm) {
        TemplateChannel& channel = templates[static_cast<std::size_t>(
            16 * crystal + sipm)];
        for (int sample = 0; sample < kSamples; ++sample) {
          channel.phase_waveforms[static_cast<std::size_t>(phase)]
                                   [static_cast<std::size_t>(sample)] =
              summary.scale *
              summary.mean_waveforms[static_cast<std::size_t>(sipm)]
                                    [static_cast<std::size_t>(sample)];
        }
      }
    }
    std::cout << "Built phase means for crystal " << crystal << "\n";
  }
}

void collect_template_calibration(
    const StudyOptions& options,
    const ReconstructionConfig& config,
    const std::vector<MappingRow>& mapping,
    const std::array<int, kCrystals>& phase_starts,
    const std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs,
    const pst::PhaseOrdering ordering,
    const int rotation,
    std::array<TemplateChannel, kDetectorChannels>& templates,
    double& global_target) {
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    const auto mapped = crystal_mapping(mapping, crystal);
    for (int phase = 0; phase < kPhases; ++phase) {
      PhaseRunSummary scratch;
      scratch.crystal = crystal;
      scratch.phase = phase;
      scratch.run = phase_starts[static_cast<std::size_t>(crystal)] + phase;
      const std::vector<StoredPhaseEvent> events =
          read_phase_events(options, config, mapped, scratch);
      const PhaseRunSummary& trained =
          phase_runs[static_cast<std::size_t>(crystal * kPhases + phase)];
      const double shift = phase_shift(phase, ordering, rotation);
      for (const StoredPhaseEvent& event : events) {
        for (int sipm = 0; sipm < kSipms; ++sipm) {
          TemplateChannel& channel = templates[static_cast<std::size_t>(
              16 * crystal + sipm)];
          if (!channel.valid_template) {
            continue;
          }
          pst::Waveform waveform = event.waveforms[static_cast<std::size_t>(sipm)];
          for (double& value : waveform) {
            value *= trained.scale;
          }
          const pst::ProfileFit fit = pst::profile_amplitude_baseline(
              waveform, channel.smooth,
              static_cast<std::size_t>(options.fit_start),
              static_cast<std::size_t>(options.fit_end), shift);
          if (fit.valid() && std::isfinite(fit.amplitude)) {
            channel.calibration_amplitudes.push_back(fit.amplitude);
          }
        }
      }
    }
    std::cout << "Collected template amplitudes for crystal " << crystal << "\n";
  }
  std::vector<double> fitted_means;
  for (TemplateChannel& channel : templates) {
    channel.calibration_fit = fit_high_energy_peak(
        channel.calibration_amplitudes, kFitWindowSigma,
        "template_calibration_c" + std::to_string(channel.mapping.crystal) +
            "_s" + std::to_string(channel.mapping.sipm));
    if (channel.calibration_fit.valid && channel.calibration_fit.mean > 0.0) {
      fitted_means.push_back(channel.calibration_fit.mean);
    }
  }
  if (fitted_means.size() < 350U) {
    throw std::runtime_error("too few valid template-amplitude calibrations");
  }
  global_target = std::accumulate(fitted_means.begin(), fitted_means.end(), 0.0) /
                  static_cast<double>(fitted_means.size());
  for (TemplateChannel& channel : templates) {
    if (channel.calibration_fit.valid && channel.calibration_fit.mean > 0.0) {
      channel.coefficient = global_target / channel.calibration_fit.mean;
    }
  }
}

void measure_pedestal_noise(
    const StudyOptions& options,
    const ReconstructionConfig& config,
    std::array<TemplateChannel, kDetectorChannels>& templates) {
  const std::string path = format_input_path(options.input_template,
                                             options.pedestal_run);
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open pedestal run: " + path);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("missing pedestal tree");
  }
  require_input_branches(*tree);
  const std::string good_branch = good_branch_name(*tree);
  tree->SetBranchStatus("*", 0);
  for (const std::string& branch : {std::string("num_samples"),
                                    std::string("adc"), std::string("tot"),
                                    std::string("hamming"), good_branch}) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }
  std::uint32_t num_samples = 0U;
  std::array<std::uint32_t, kHardwareChannels * kSamples> adc{};
  std::array<std::uint32_t, kHardwareChannels * kSamples> tot{};
  std::array<std::uint32_t, kHardwareChannels * kSamples> hamming{};
  std::array<Bool_t, kHardwareChannels> good{};
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  std::array<Moments, kDetectorChannels> residuals{};
  const long long entries = tree->GetEntries();
  for (long long entry = 0; entry < entries; ++entry) {
    if (tree->GetEntry(entry) <= 0 || num_samples < kSamples) {
      continue;
    }
    for (const PolicyChannel& channel : config.channels) {
      if (!channel.enabled || !in_cluster(channel.crystal) ||
          !good[static_cast<std::size_t>(channel.hardware)]) {
        continue;
      }
      const std::size_t offset =
          static_cast<std::size_t>(channel.hardware * kSamples);
      bool reject = false;
      for (int sample = 0; sample < kSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        reject = reject || tot[cell] != 0U || hamming[cell] != 0U ||
                 adc[cell] >= kAdcSaturation;
      }
      if (reject) {
        continue;
      }
      const double pedestal = waveform_pedestal(adc.data() + offset);
      for (int sample = options.fit_start; sample <= options.fit_end; ++sample) {
        residuals[static_cast<std::size_t>(channel.detector)].add(
            static_cast<double>(adc[offset + static_cast<std::size_t>(sample)]) -
            pedestal);
      }
    }
  }
  for (TemplateChannel& channel : templates) {
    const double sigma =
        residuals[static_cast<std::size_t>(16 * channel.mapping.crystal +
                                           channel.mapping.sipm)]
            .rms();
    channel.noise_sigma = std::isfinite(sigma) && sigma > 0.1 ? sigma : 1.0;
  }
  tree->ResetBranchAddresses();
}

ProfileWeights make_profile_weights(const TemplateChannel& channel,
                                    const StudyOptions& options,
                                    const double shift) {
  ProfileWeights result;
  if (!channel.valid_template) {
    return result;
  }
  const int count = options.fit_end - options.fit_start + 1;
  double sum = 0.0;
  for (int sample = options.fit_start; sample <= options.fit_end; ++sample) {
    const double value = pst::interpolate(
        channel.smooth, static_cast<double>(sample) - shift);
    result.template_values[static_cast<std::size_t>(sample)] = value;
    sum += value;
  }
  result.template_mean = sum / static_cast<double>(count);
  double denominator = 0.0;
  for (int sample = options.fit_start; sample <= options.fit_end; ++sample) {
    const double centered =
        result.template_values[static_cast<std::size_t>(sample)] -
        result.template_mean;
    denominator += centered * centered;
  }
  if (!(denominator > 1.0e-15)) {
    return result;
  }
  for (int sample = options.fit_start; sample <= options.fit_end; ++sample) {
    result.amplitude_weights[static_cast<std::size_t>(sample)] =
        (result.template_values[static_cast<std::size_t>(sample)] -
         result.template_mean) /
        denominator;
  }
  result.information = denominator /
                       (channel.noise_sigma * channel.noise_sigma);
  result.valid = std::isfinite(result.information) && result.information > 0.0;
  return result;
}

double profile_amplitude(const ProfileWeights& profile,
                         const pst::Waveform& waveform,
                         const StudyOptions& options) {
  double amplitude = 0.0;
  for (int sample = options.fit_start; sample <= options.fit_end; ++sample) {
    amplitude += profile.amplitude_weights[static_cast<std::size_t>(sample)] *
                 waveform[static_cast<std::size_t>(sample)];
  }
  return amplitude;
}

double profile_baseline(const ProfileWeights& profile,
                        const pst::Waveform& waveform,
                        const double amplitude,
                        const StudyOptions& options) {
  double mean = 0.0;
  for (int sample = options.fit_start; sample <= options.fit_end; ++sample) {
    mean += waveform[static_cast<std::size_t>(sample)];
  }
  mean /= static_cast<double>(options.fit_end - options.fit_start + 1);
  return mean - amplitude * profile.template_mean;
}

double integrate_box(const pst::Waveform& waveform,
                     const int first,
                     const int last) {
  return std::accumulate(waveform.begin() + first,
                         waveform.begin() + last + 1, 0.0);
}

double robust_resolution(const std::vector<double>& values) {
  if (values.size() < 10U) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double median = quantile(values, 0.5);
  return median > 0.0
             ? 0.5 * (quantile(values, 0.84) - quantile(values, 0.16)) / median
             : std::numeric_limits<double>::quiet_NaN();
}

std::array<EstimatorResult, kEstimatorCount> evaluate_run411(
    const StudyOptions& options,
    const ReconstructionConfig& config,
    const std::array<TemplateChannel, kDetectorChannels>& templates,
    const std::vector<double>& shifts,
    const std::vector<std::array<ProfileWeights, kDetectorChannels>>& profiles,
    std::vector<EventRecord>& records,
    std::array<ExampleFit, kCluster.size()>& examples,
    long long& total_entries,
    std::array<long long, 5>& rejection_counts) {
  std::unique_ptr<TFile> input(TFile::Open(options.aligned_input.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open aligned input: " + options.aligned_input);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("missing aligned events tree");
  }
  require_input_branches(*tree);
  const std::string good_branch = good_branch_name(*tree);
  tree->SetBranchStatus("*", 0);
  for (const std::string& branch : {std::string("event_number"),
                                    std::string("num_samples"),
                                    std::string("adc"), std::string("tot"),
                                    std::string("hamming"), good_branch}) {
    tree->SetBranchStatus(branch.c_str(), 1);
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
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(64LL * 1024LL * 1024LL);
  total_entries = tree->GetEntries();
  const long long processed = options.max_run_events < 0
                                  ? total_entries
                                  : std::min(total_entries,
                                             options.max_run_events);
  std::array<EstimatorResult, kEstimatorCount> results{};
  for (int index = 0; index < kEstimatorCount; ++index) {
    results[static_cast<std::size_t>(index)].estimator =
        static_cast<Estimator>(index);
    results[static_cast<std::size_t>(index)].signals.reserve(
        static_cast<std::size_t>(processed / 2));
  }
  records.reserve(static_cast<std::size_t>(processed / 2));
  for (long long entry = 0; entry < processed; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed reading aligned Run411 entry");
    }
    bool bad_samples = num_samples < static_cast<std::uint32_t>(kSamples);
    bool bad_good = false;
    bool has_tot = false;
    bool has_hamming = false;
    bool saturated = false;
    for (const PolicyChannel& channel : config.channels) {
      if (!channel.enabled) {
        continue;
      }
      bad_good = bad_good || !good[static_cast<std::size_t>(channel.hardware)];
      const std::size_t offset =
          static_cast<std::size_t>(channel.hardware * kSamples);
      for (int sample = 0; sample < kSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || adc[cell] >= kAdcSaturation;
      }
    }
    rejection_counts[0] += bad_samples;
    rejection_counts[1] += bad_good;
    rejection_counts[2] += has_tot;
    rejection_counts[3] += has_hamming;
    rejection_counts[4] += saturated;
    if (bad_samples || bad_good || has_tot || has_hamming || saturated) {
      continue;
    }

    std::array<pst::Waveform, kDetectorChannels> waveforms{};
    for (const PolicyChannel& channel : config.channels) {
      if (!channel.enabled || !in_cluster(channel.crystal)) {
        continue;
      }
      const std::size_t offset =
          static_cast<std::size_t>(channel.hardware * kSamples);
      const double pedestal = waveform_pedestal(adc.data() + offset);
      for (int sample = 0; sample < kSamples; ++sample) {
        waveforms[static_cast<std::size_t>(channel.detector)]
                 [static_cast<std::size_t>(sample)] =
            static_cast<double>(adc[offset + static_cast<std::size_t>(sample)]) -
            pedestal;
      }
    }

    std::size_t best_shift = 0U;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::size_t shift_index = 0U; shift_index < shifts.size(); ++shift_index) {
      double score = 0.0;
      for (const PolicyChannel& channel : config.channels) {
        if (!channel.enabled || channel.crystal != 12) {
          continue;
        }
        const ProfileWeights& profile =
            profiles[shift_index][static_cast<std::size_t>(channel.detector)];
        if (!profile.valid) {
          continue;
        }
        const double amplitude = profile_amplitude(
            profile, waveforms[static_cast<std::size_t>(channel.detector)], options);
        if (amplitude > 0.0) {
          score += amplitude * amplitude * profile.information;
        }
      }
      if (score > best_score ||
          (score == best_score &&
           std::abs(shifts[shift_index]) < std::abs(shifts[best_shift]))) {
        best_score = score;
        best_shift = shift_index;
      }
    }

    std::array<double, kCrystals> box_crystals{};
    std::array<double, kCrystals> template_crystals{};
    for (const PolicyChannel& channel : config.channels) {
      if (!channel.enabled || !in_cluster(channel.crystal)) {
        continue;
      }
      const pst::Waveform& waveform =
          waveforms[static_cast<std::size_t>(channel.detector)];
      const int first = channel.crystal == 12 ? 5 : 6;
      const int last = channel.crystal == 12 ? 14 : 9;
      box_crystals[static_cast<std::size_t>(channel.crystal)] +=
          channel.box_coefficient * integrate_box(waveform, first, last);
      const TemplateChannel& template_channel =
          templates[static_cast<std::size_t>(channel.detector)];
      const ProfileWeights& profile =
          profiles[best_shift][static_cast<std::size_t>(channel.detector)];
      if (profile.valid && std::isfinite(template_channel.coefficient)) {
        const double amplitude = profile_amplitude(profile, waveform, options);
        template_crystals[static_cast<std::size_t>(channel.crystal)] +=
            template_channel.coefficient * amplitude;
      } else {
        template_crystals[static_cast<std::size_t>(channel.crystal)] +=
            channel.box_coefficient * integrate_box(waveform, first, last);
      }
    }
    EventRecord record;
    record.event_number = event_number;
    record.shift = shifts[best_shift];
    record.shift_at_boundary = best_shift == 0U || best_shift + 1U == shifts.size();
    for (const int crystal : kCluster) {
      const double correction =
          config.crystal_correction[static_cast<std::size_t>(crystal)];
      record.signal[static_cast<int>(Estimator::baseline)] +=
          correction * box_crystals[static_cast<std::size_t>(crystal)];
      record.signal[static_cast<int>(Estimator::central_template)] +=
          correction *
          (crystal == 12 ? template_crystals[static_cast<std::size_t>(crystal)]
                         : box_crystals[static_cast<std::size_t>(crystal)]);
      record.signal[static_cast<int>(Estimator::neighbor_template)] +=
          correction *
          (crystal == 12 ? box_crystals[static_cast<std::size_t>(crystal)]
                         : template_crystals[static_cast<std::size_t>(crystal)]);
      record.signal[static_cast<int>(Estimator::all_template)] +=
          correction * template_crystals[static_cast<std::size_t>(crystal)];
    }
    for (int estimator = 0; estimator < kEstimatorCount; ++estimator) {
      results[static_cast<std::size_t>(estimator)].signals.push_back(
          record.signal[static_cast<std::size_t>(estimator)]);
    }
    if (records.empty()) {
      for (std::size_t cluster_index = 0U; cluster_index < kCluster.size();
           ++cluster_index) {
        const int crystal = kCluster[cluster_index];
        double largest = -std::numeric_limits<double>::infinity();
        for (const PolicyChannel& channel : config.channels) {
          if (!channel.enabled || channel.crystal != crystal) {
            continue;
          }
          const ProfileWeights& profile =
              profiles[best_shift][static_cast<std::size_t>(channel.detector)];
          if (!profile.valid) {
            continue;
          }
          const pst::Waveform& waveform =
              waveforms[static_cast<std::size_t>(channel.detector)];
          const double amplitude = profile_amplitude(profile, waveform, options);
          if (amplitude > largest) {
            largest = amplitude;
            ExampleFit& example = examples[cluster_index];
            example.valid = true;
            example.crystal = crystal;
            example.detector = channel.detector;
            example.shift = shifts[best_shift];
            example.amplitude = amplitude;
            example.baseline =
                profile_baseline(profile, waveform, amplitude, options);
            example.waveform = waveform;
          }
        }
      }
    }
    records.push_back(record);
  }
  tree->ResetBranchAddresses();
  if (records.size() < 500U) {
    throw std::runtime_error("fewer than 500 common Run411 events selected");
  }
  for (EstimatorResult& result : results) {
    result.signal_fit = fit_high_energy_peak(
        result.signals, kFitWindowSigma,
        std::string("run411_") + estimator_key(result.estimator));
    if (!result.signal_fit.valid || !(result.signal_fit.mean > 0.0)) {
      throw std::runtime_error(std::string("Run411 fit failed for ") +
                               estimator_key(result.estimator));
    }
    result.gev_per_signal = 1.0 / result.signal_fit.mean;
    result.energies.reserve(result.signals.size());
    for (const double signal : result.signals) {
      result.energies.push_back(signal * result.gev_per_signal);
    }
    result.energy_fit = fit_high_energy_peak(
        result.energies, kFitWindowSigma,
        std::string("run411_energy_") + estimator_key(result.estimator));
    result.resolution = result.energy_fit.sigma / result.energy_fit.mean;
    result.resolution_error =
        result.resolution *
        std::sqrt(std::pow(result.energy_fit.sigma_error /
                               result.energy_fit.sigma,
                           2) +
                  std::pow(result.energy_fit.mean_error /
                               result.energy_fit.mean,
                           2));
    result.robust_resolution = robust_resolution(result.energies);
  }
  return results;
}

std::unique_ptr<TH1D> make_histogram(const std::vector<double>& values,
                                     const std::string& name,
                                     const std::string& title) {
  double low = quantile(values, 0.001);
  double high = quantile(values, 0.999);
  double span = high - low;
  if (!(span > 0.0) || !std::isfinite(span)) {
    span = std::max(1.0, 0.1 * std::max(std::abs(low), std::abs(high)));
    low -= 0.5 * span;
    high += 0.5 * span;
  }
  low -= 0.02 * span;
  high += 0.02 * span;
  auto histogram = std::unique_ptr<TH1D>(
      new TH1D(name.c_str(), title.c_str(), 120, low, high));
  histogram->SetDirectory(nullptr);
  for (const double value : values) {
    histogram->Fill(value);
  }
  histogram->SetStats(kFALSE);
  return histogram;
}

void draw_gaussian(const GaussianFitResult& fit,
                   const std::string& name,
                   const int color = kRed + 1) {
  if (!fit.valid) {
    return;
  }
  TF1 function(name.c_str(), "gaus", fit.range_low, fit.range_high);
  function.SetParameters(fit.amplitude, fit.mean, fit.sigma);
  function.SetLineColor(color);
  function.SetLineWidth(2);
  function.DrawCopy("same");
  TLine low(fit.range_low, 0.0, fit.range_low, gPad->GetUymax());
  TLine high(fit.range_high, 0.0, fit.range_high, gPad->GetUymax());
  low.SetLineStyle(3);
  high.SetLineStyle(3);
  low.SetLineColor(color);
  high.SetLineColor(color);
  low.DrawClone();
  high.DrawClone();
}

void write_csv_outputs(
    const StudyOptions& options,
    const std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs,
    const std::array<TemplateChannel, kDetectorChannels>& templates,
    const pst::PhaseOrdering ordering,
    const int rotation,
    const double global_target,
    const std::array<EstimatorResult, kEstimatorCount>& results,
    const std::vector<EventRecord>& records,
    const bool include_run411 = true) {
  std::ofstream run_csv(join_path({options.output, "phase_scan_run_summary.csv"}));
  run_csv << "crystal,phase,run,total,processed,clean,core,reject_num_samples,"
             "reject_good,reject_tot,reject_hamming,reject_saturation,fit_valid,"
             "fit_performance,fit_mean,fit_sigma,fit_sigma_over_mean,response,"
             "run_scale,fallback_selection\n";
  for (const PhaseRunSummary& run : phase_runs) {
    run_csv << run.crystal << ',' << run.phase << ',' << run.run << ','
            << run.total << ',' << run.processed << ',' << run.clean << ','
            << run.core << ',' << run.reject_num_samples << ','
            << run.reject_good << ',' << run.reject_tot << ','
            << run.reject_hamming << ',' << run.reject_saturation << ','
            << run.crystal_fit.valid << ','
            << fit_performance_label(run.crystal_fit) << ','
            << run.crystal_fit.mean << ',' << run.crystal_fit.sigma << ','
            << (run.crystal_fit.valid
                    ? run.crystal_fit.sigma / run.crystal_fit.mean
                    : std::numeric_limits<double>::quiet_NaN())
            << ',' << run.response << ',' << run.scale << ','
            << run.fallback_selection << '\n';
  }
  std::ofstream template_csv(
      join_path({options.output, "phase_templates.csv"}));
  template_csv << "crystal,sipm,hardware_channel,phase_ordering,phase_rotation,fine_index,"
                  "sample_coordinate,raw_interleaved,leave_one_out_prediction,"
                  "robust_weight,downweighted,smoothed_template\n";
  for (const TemplateChannel& channel : templates) {
    for (std::size_t index = 0U; index < channel.smooth.size(); ++index) {
      template_csv << channel.mapping.crystal << ',' << channel.mapping.sipm
                   << ',' << channel.mapping.channel << ','
                   << (ordering == pst::PhaseOrdering::forward ? "forward"
                                                                : "reverse")
                   << ',' << rotation << ',' << index << ','
                   << pst::fine_coordinate(index) << ','
                   << channel.raw[index] << ','
                   << channel.leave_one_out_prediction[index] << ','
                   << channel.robust_weights[index] << ','
                   << (channel.robust_weights[index] < 0.5) << ','
                   << channel.smooth[index] << '\n';
    }
  }
  std::ofstream phase_weight_csv(
      join_path({options.output, "phase_template_weight_summary.csv"}));
  phase_weight_csv
      << "crystal,sipm,hardware_channel,original_phase,run,fine_phase,"
         "mean_robust_weight,downweighted_bins,rejected_bins\n";
  for (const TemplateChannel& channel : templates) {
    for (int phase = 0; phase < kPhases; ++phase) {
      double weight_sum = 0.0;
      int downweighted = 0;
      int rejected = 0;
      for (int sample = 0; sample < kSamples; ++sample) {
        const std::size_t index = pst::fine_index(
            static_cast<std::size_t>(sample), static_cast<std::size_t>(phase),
            ordering, static_cast<std::size_t>(rotation));
        const double weight = channel.robust_weights[index];
        weight_sum += weight;
        downweighted += weight < 0.5;
        rejected += weight == 0.0;
      }
      phase_weight_csv
          << channel.mapping.crystal << ',' << channel.mapping.sipm << ','
          << channel.mapping.channel << ',' << phase << ','
          << phase_runs[static_cast<std::size_t>(
                 channel.mapping.crystal * kPhases + phase)]
                 .run
          << ','
          << pst::ordered_phase(static_cast<std::size_t>(phase), ordering,
                                static_cast<std::size_t>(rotation))
          << ',' << weight_sum / static_cast<double>(kSamples) << ','
          << downweighted << ',' << rejected << '\n';
    }
  }
  std::ofstream calibration_csv(
      join_path({options.output, "template_channel_calibration.csv"}));
  calibration_csv
      << "detector_channel,crystal,sipm,hardware_channel,template_valid,"
         "normalization,roughness_forward,roughness_reverse,noise_sigma,"
         "roughness_raw,roughness_smooth,rejected_fine_bins,"
         "robust_residual_scale,robust_rejection_cutoff,"
         "amplitude_entries,fit_performance,fit_valid,fit_warning,fit_status,"
         "fit_covariance_status,fit_mean,fit_mean_error,fit_sigma,"
         "fit_sigma_error,fit_sigma_over_mean,fit_chi2_ndf,fit_range_low,"
         "fit_range_high,global_target,template_coefficient\n";
  for (const TemplateChannel& channel : templates) {
    const GaussianFitResult& fit = channel.calibration_fit;
    calibration_csv
        << 16 * channel.mapping.crystal + channel.mapping.sipm << ','
        << channel.mapping.crystal << ',' << channel.mapping.sipm << ','
        << channel.mapping.channel << ',' << channel.valid_template << ','
        << channel.normalization << ',' << channel.roughness_forward << ','
        << channel.roughness_reverse << ',' << channel.noise_sigma << ','
        << channel.roughness_raw << ',' << channel.roughness_smooth << ','
        << channel.rejected_fine_bins << ','
        << channel.robust_residual_scale << ','
        << channel.robust_rejection_cutoff << ','
        << channel.calibration_amplitudes.size() << ','
        << fit_performance_label(fit) << ',' << fit.valid << ','
        << fit_quality_warning(fit) << ',' << fit.status << ','
        << fit.covariance_status << ',' << fit.mean << ',' << fit.mean_error
        << ',' << fit.sigma << ',' << fit.sigma_error << ','
        << (fit.valid ? fit.sigma / fit.mean
                      : std::numeric_limits<double>::quiet_NaN())
        << ',' << fit.chi2_ndf << ',' << fit.range_low << ',' << fit.range_high
        << ',' << global_target << ',' << channel.coefficient << '\n';
  }
  if (!include_run411) {
    return;
  }
  std::ofstream energy_csv(join_path({options.output, "energy_summary.csv"}));
  energy_csv << "run,estimator,events,signal_mean,signal_sigma,gev_per_signal,"
                "energy_mean,energy_mean_error,energy_sigma,energy_sigma_error,"
                "resolution,resolution_error,robust_r68_over_median,"
                "fit_performance,fit_chi2_ndf,fit_range_low,fit_range_high\n";
  for (const EstimatorResult& result : results) {
    energy_csv << options.run << ',' << estimator_key(result.estimator) << ','
               << result.signals.size() << ',' << result.signal_fit.mean << ','
               << result.signal_fit.sigma << ',' << result.gev_per_signal << ','
               << result.energy_fit.mean << ',' << result.energy_fit.mean_error
               << ',' << result.energy_fit.sigma << ','
               << result.energy_fit.sigma_error << ',' << result.resolution
               << ',' << result.resolution_error << ','
               << result.robust_resolution << ','
               << fit_performance_label(result.energy_fit) << ','
               << result.energy_fit.chi2_ndf << ',' << result.energy_fit.range_low
               << ',' << result.energy_fit.range_high << '\n';
  }
  std::ofstream event_csv(join_path({options.output, "event_comparison.csv"}));
  event_csv << "event_number,central_shared_shift,shift_at_boundary";
  for (int estimator = 0; estimator < kEstimatorCount; ++estimator) {
    event_csv << ',' << estimator_key(static_cast<Estimator>(estimator))
              << "_signal," << estimator_key(static_cast<Estimator>(estimator))
              << "_energy_gev";
  }
  event_csv << '\n';
  for (std::size_t index = 0U; index < records.size(); ++index) {
    const EventRecord& record = records[index];
    event_csv << record.event_number << ',' << record.shift << ','
              << record.shift_at_boundary;
    for (int estimator = 0; estimator < kEstimatorCount; ++estimator) {
      const double signal = record.signal[static_cast<std::size_t>(estimator)];
      event_csv << ',' << signal << ','
                << signal * results[static_cast<std::size_t>(estimator)]
                                .gev_per_signal;
    }
    event_csv << '\n';
  }
}

void write_root_trees(
    TFile& output,
    const std::array<TemplateChannel, kDetectorChannels>& templates,
    const pst::PhaseOrdering ordering,
    const int rotation,
    const std::array<EstimatorResult, kEstimatorCount>& results,
    const std::vector<EventRecord>& records,
    const bool include_run411 = true) {
  output.cd();
  TTree template_tree("phase_templates", "Fine phase-scan waveform templates");
  int crystal = 0;
  int sipm = 0;
  int hardware = 0;
  int fine_index = 0;
  double coordinate = 0.0;
  double raw = 0.0;
  double leave_one_out_prediction = 0.0;
  double robust_weight = 0.0;
  Bool_t downweighted = false;
  double smooth = 0.0;
  double coefficient = 0.0;
  std::string phase_ordering;
  int phase_rotation = rotation;
  template_tree.Branch("crystal", &crystal, "crystal/I");
  template_tree.Branch("sipm", &sipm, "sipm/I");
  template_tree.Branch("hardware_channel", &hardware, "hardware_channel/I");
  template_tree.Branch("fine_index", &fine_index, "fine_index/I");
  template_tree.Branch("sample_coordinate", &coordinate,
                       "sample_coordinate/D");
  template_tree.Branch("raw_interleaved", &raw, "raw_interleaved/D");
  template_tree.Branch("leave_one_out_prediction", &leave_one_out_prediction,
                       "leave_one_out_prediction/D");
  template_tree.Branch("robust_weight", &robust_weight, "robust_weight/D");
  template_tree.Branch("downweighted", &downweighted, "downweighted/O");
  template_tree.Branch("smoothed_template", &smooth,
                       "smoothed_template/D");
  template_tree.Branch("template_coefficient", &coefficient,
                       "template_coefficient/D");
  template_tree.Branch("phase_ordering", &phase_ordering);
  template_tree.Branch("phase_rotation", &phase_rotation,
                       "phase_rotation/I");
  phase_ordering = ordering == pst::PhaseOrdering::forward ? "forward" : "reverse";
  for (const TemplateChannel& channel : templates) {
    crystal = channel.mapping.crystal;
    sipm = channel.mapping.sipm;
    hardware = channel.mapping.channel;
    coefficient = channel.coefficient;
    for (std::size_t index = 0U; index < channel.smooth.size(); ++index) {
      fine_index = static_cast<int>(index);
      coordinate = pst::fine_coordinate(index);
      raw = channel.raw[index];
      leave_one_out_prediction = channel.leave_one_out_prediction[index];
      robust_weight = channel.robust_weights[index];
      downweighted = robust_weight < 0.5;
      smooth = channel.smooth[index];
      template_tree.Fill();
    }
  }
  template_tree.Write();

  if (!include_run411) {
    return;
  }

  TTree event_tree("event_comparison", "Common selected Run411 events");
  std::uint32_t event_number = 0U;
  double shift = 0.0;
  Bool_t boundary = false;
  std::array<double, kEstimatorCount> signal{};
  std::array<double, kEstimatorCount> energy{};
  event_tree.Branch("event_number", &event_number, "event_number/i");
  event_tree.Branch("central_shared_shift", &shift, "central_shared_shift/D");
  event_tree.Branch("shift_at_boundary", &boundary, "shift_at_boundary/O");
  for (int estimator = 0; estimator < kEstimatorCount; ++estimator) {
    event_tree.Branch(
        (std::string(estimator_key(static_cast<Estimator>(estimator))) +
         "_signal")
            .c_str(),
        &signal[static_cast<std::size_t>(estimator)]);
    event_tree.Branch(
        (std::string(estimator_key(static_cast<Estimator>(estimator))) +
         "_energy_gev")
            .c_str(),
        &energy[static_cast<std::size_t>(estimator)]);
  }
  for (const EventRecord& record : records) {
    event_number = record.event_number;
    shift = record.shift;
    boundary = record.shift_at_boundary;
    for (int estimator = 0; estimator < kEstimatorCount; ++estimator) {
      signal[static_cast<std::size_t>(estimator)] =
          record.signal[static_cast<std::size_t>(estimator)];
      energy[static_cast<std::size_t>(estimator)] =
          signal[static_cast<std::size_t>(estimator)] *
          results[static_cast<std::size_t>(estimator)].gev_per_signal;
    }
    event_tree.Fill();
  }
  event_tree.Write();
}

void draw_overview(
    TFile& root,
    const StudyOptions& options,
    ReportWriter& report,
    const pst::PhaseOrdering ordering,
    const int rotation,
    const double best_score,
    const double second_score,
    const std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs,
    const std::array<TemplateChannel, kDetectorChannels>& templates) {
  root.cd();
  TCanvas canvas("phase_template_overview", "Phase-template overview", 1500, 850);
  canvas.Divide(2, 1);
  canvas.cd(1);
  auto scales = std::unique_ptr<TH2D>(new TH2D(
      "phase_run_scales", "Run-level equalization;Phase index;Crystal", 16,
      -0.5, 15.5, 25, -0.5, 24.5));
  for (const PhaseRunSummary& run : phase_runs) {
    scales->SetBinContent(run.phase + 1, run.crystal + 1, run.scale);
  }
  scales->SetStats(kFALSE);
  scales->Draw("COLZ TEXT");
  canvas.cd(2);
  TPaveText text(0.05, 0.05, 0.95, 0.95, "NDC");
  text.SetFillColor(0);
  text.SetTextAlign(12);
  text.SetTextSize(0.030);
  text.AddText("16-phase waveform-template study");
  text.AddText("Each step = 25 ns / 16 = 1.5625 ns");
  text.AddText("Pedestal = mean ADC samples 0-2");
  text.AddText("Template fit: amplitude + constant baseline; samples 4-18");
  text.AddText(Form("Selected phase ordering: %s",
                    ordering == pst::PhaseOrdering::forward ? "forward"
                                                             : "reverse"));
  text.AddText(Form("Cyclic rotation: %d (phase %d maps to fine phase 0)",
                    rotation,
                    ordering == pst::PhaseOrdering::forward
                        ? (kPhases - rotation) % kPhases
                        : (kPhases - 1 + rotation) % kPhases));
  text.AddText(Form("Global roughness: best %.5g, runner-up %.5g",
                    best_score, second_score));
  int valid_templates = 0;
  int valid_calibrations = 0;
  int recommended = 0;
  std::size_t rejected_fine_bins = 0U;
  std::size_t downweighted_fine_bins = 0U;
  for (const TemplateChannel& channel : templates) {
    valid_templates += channel.valid_template;
    valid_calibrations += channel.calibration_fit.valid;
    recommended += channel.calibration_fit.valid &&
                   !fit_quality_warning(channel.calibration_fit);
    rejected_fine_bins += channel.rejected_fine_bins;
    downweighted_fine_bins += static_cast<std::size_t>(std::count_if(
        channel.robust_weights.begin(), channel.robust_weights.end(),
        [](const double weight) { return weight < 0.5; }));
  }
  text.AddText(Form("Valid templates/calibrations: %d / %d of 400",
                    valid_templates, valid_calibrations));
  text.AddText(Form("Recommended calibration fits: %d of 400", recommended));
  text.AddText(Form("Robust downweighted/rejected fine bins: %zu / %zu",
                    downweighted_fine_bins, rejected_fine_bins));
  text.AddText("Run-level scale is common to the 16 SiPMs; it removes only run-to-run response drift.");
  text.AddText("Phase direction and smoothing are chosen without Run411.");
  text.Draw();
  report.save(canvas, join_path({options.output, "plots", "overview.png"}));
}

void draw_template_pages(
    TFile& root,
    const StudyOptions& options,
    ReportWriter& report,
    const std::array<TemplateChannel, kDetectorChannels>& templates) {
  root.cd();
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    TCanvas canvas(("templates_crystal_" + std::to_string(crystal)).c_str(),
                   "Fine phase templates", 1800, 1250);
    canvas.Divide(4, 4, 0.001, 0.001);
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      canvas.cd(sipm + 1);
      gPad->SetLeftMargin(0.13);
      gPad->SetBottomMargin(0.13);
      const TemplateChannel& channel = templates[static_cast<std::size_t>(
          16 * crystal + sipm)];
      TGraph raw_graph(static_cast<int>(channel.raw.size()));
      TGraph rejected_graph;
      TGraph smooth_graph(static_cast<int>(channel.smooth.size()));
      int rejected_point = 0;
      for (std::size_t index = 0U; index < channel.raw.size(); ++index) {
        const double x = pst::fine_coordinate(index);
        raw_graph.SetPoint(static_cast<int>(index), x, channel.raw[index]);
        if (channel.robust_weights[index] < 0.5) {
          rejected_graph.SetPoint(rejected_point++, x, channel.raw[index]);
        }
        smooth_graph.SetPoint(static_cast<int>(index), x, channel.smooth[index]);
      }
      raw_graph.SetTitle(Form("C%d SiPM %d (HW %d);ADC sample;Normalized amplitude",
                              crystal, sipm, channel.mapping.channel));
      raw_graph.SetMarkerStyle(7);
      raw_graph.SetMarkerColor(kGray + 2);
      raw_graph.DrawClone("AP");
      rejected_graph.SetMarkerStyle(20);
      rejected_graph.SetMarkerSize(0.7);
      rejected_graph.SetMarkerColor(kOrange + 7);
      if (rejected_point > 0) {
        rejected_graph.DrawClone("P SAME");
      }
      smooth_graph.SetLineColor(kRed + 1);
      smooth_graph.SetLineWidth(2);
      smooth_graph.DrawClone("L SAME");
      TLatex label;
      label.SetNDC();
      label.SetTextSize(0.045);
      label.DrawLatex(0.15, 0.83, Form("norm %.1f", channel.normalization));
      label.DrawLatex(0.15, 0.76,
                      Form("downweighted bins %d", rejected_point));
    }
    report.save(canvas,
                join_path({options.output, "plots", "templates",
                           "templates_crystal_" + std::to_string(crystal) +
                               ".png"}));
  }
}

std::pair<double, double> phase_overlay_range(
    const std::array<std::vector<StoredPhaseEvent>, kPhases>& events,
    const std::array<double, kPhases>& phase_scales,
    const int sipm,
    const TemplateChannel& channel,
    const bool normalized = true) {
  double low = std::numeric_limits<double>::infinity();
  double high = -std::numeric_limits<double>::infinity();
  for (int phase = 0; phase < kPhases; ++phase) {
    const pst::DensityAmplitudeScales scales =
        pst::density_amplitude_scales(
            phase_scales[static_cast<std::size_t>(phase)],
            channel.normalization, normalized);
    for (const StoredPhaseEvent& event :
         events[static_cast<std::size_t>(phase)]) {
      for (const double sample :
           event.waveforms[static_cast<std::size_t>(sipm)]) {
        const double value = scales.event * sample;
        low = std::min(low, value);
        high = std::max(high, value);
      }
    }
  }
  const double template_scale = pst::density_amplitude_scales(
                                    1.0, channel.normalization, normalized)
                                    .templ;
  for (std::size_t index = 0U; index < channel.smooth.size(); ++index) {
    low = std::min(
        low, template_scale * std::min(channel.raw[index], channel.smooth[index]));
    high = std::max(
        high, template_scale * std::max(channel.raw[index], channel.smooth[index]));
  }
  if (!std::isfinite(low) || !std::isfinite(high) || !(high > low)) {
    return normalized ? std::make_pair(-0.1, 0.3)
                      : std::make_pair(-100.0, 800.0);
  }
  const double span = std::max(1.0e-6, high - low);
  return {low - 0.05 * span, high + 0.12 * span};
}

void draw_all_event_overlay_pages(
    TFile& root,
    const StudyOptions& options,
    ReportWriter& report,
    const ReconstructionConfig& config,
    const std::vector<MappingRow>& mapping,
    const std::array<int, kCrystals>& phase_starts,
    const std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs,
    const std::array<TemplateChannel, kDetectorChannels>& templates,
    const pst::PhaseOrdering ordering,
    const int rotation) {
  root.cd();
  create_directories(
      join_path({options.output, "plots", "all_event_overlays"}));
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    const auto mapped = crystal_mapping(mapping, crystal);
    std::array<std::vector<StoredPhaseEvent>, kPhases> events;
    std::array<double, kPhases> phase_scales{};
    long long event_count = 0;
    for (int phase = 0; phase < kPhases; ++phase) {
      PhaseRunSummary scratch;
      scratch.crystal = crystal;
      scratch.phase = phase;
      scratch.run = phase_starts[static_cast<std::size_t>(crystal)] + phase;
      events[static_cast<std::size_t>(phase)] =
          read_phase_events(options, config, mapped, scratch);
      const PhaseRunSummary& trained = phase_runs[static_cast<std::size_t>(
          crystal * kPhases + phase)];
      if (scratch.clean != trained.clean) {
        throw std::runtime_error(
            "phase overlay event count changed for run " +
            std::to_string(scratch.run));
      }
      phase_scales[static_cast<std::size_t>(phase)] = trained.scale;
      event_count += scratch.clean;
    }

    TCanvas canvas(
        ("all_phase_events_crystal_" + std::to_string(crystal)).c_str(),
        "All phase-scan event waveforms", 1800, 1250);
    canvas.Divide(4, 4, 0.001, 0.001);
    std::vector<std::unique_ptr<PhaseWaveformOverlay>> overlays;
    overlays.reserve(kSipms);
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      canvas.cd(sipm + 1);
      gPad->SetLeftMargin(0.13);
      gPad->SetBottomMargin(0.13);
      const TemplateChannel& channel = templates[static_cast<std::size_t>(
          16 * crystal + sipm)];
      const auto range = phase_overlay_range(
          events, phase_scales, sipm, channel);
      TH1D frame(
          ("phase_overlay_frame_c" + std::to_string(crystal) + "_s" +
           std::to_string(sipm))
              .c_str(),
          Form("C%d SiPM %d (HW %d);Fine ADC-sample coordinate;Normalized amplitude",
               crystal, sipm, channel.mapping.channel),
          21, -0.5, 20.5);
      frame.SetStats(kFALSE);
      frame.SetMinimum(range.first);
      frame.SetMaximum(range.second);
      frame.DrawCopy();

      overlays.emplace_back(new PhaseWaveformOverlay(
          events, phase_scales, sipm, channel.normalization, ordering,
          rotation));
      overlays.back()->Draw("SAME");

      TGraph raw_graph(static_cast<int>(channel.raw.size()));
      TGraph rejected_graph;
      TGraph smooth_graph(static_cast<int>(channel.smooth.size()));
      int rejected_point = 0;
      for (std::size_t index = 0U; index < channel.raw.size(); ++index) {
        const double x = pst::fine_coordinate(index);
        raw_graph.SetPoint(static_cast<int>(index), x, channel.raw[index]);
        if (channel.robust_weights[index] < 0.5) {
          rejected_graph.SetPoint(rejected_point++, x, channel.raw[index]);
        }
        smooth_graph.SetPoint(static_cast<int>(index), x,
                              channel.smooth[index]);
      }
      raw_graph.SetMarkerStyle(7);
      raw_graph.SetMarkerColor(kGray + 3);
      raw_graph.DrawClone("P SAME");
      rejected_graph.SetMarkerStyle(20);
      rejected_graph.SetMarkerSize(0.65);
      rejected_graph.SetMarkerColor(kOrange + 7);
      if (rejected_point > 0) {
        rejected_graph.DrawClone("P SAME");
      }
      smooth_graph.SetLineColor(kRed + 1);
      smooth_graph.SetLineWidth(3);
      smooth_graph.DrawClone("L SAME");

      TLatex label;
      label.SetNDC();
      label.SetTextSize(0.036);
      label.DrawLatex(0.15, 0.84,
                      Form("N=%lld clean events (16 phases)", event_count));
      label.DrawLatex(0.15, 0.78,
                      "blue events; gray means; orange downweighted; red template");
    }
    report.save_rasterized(
        canvas,
        join_path({options.output, "plots", "all_event_overlays",
                   "all_phase_events_crystal_" + std::to_string(crystal) +
                       ".png"}));
    std::cout << "Drew all-event phase overlay for crystal " << crystal
              << " (" << event_count << " clean waveforms/channel)\n";
  }
}

void draw_all_event_density_pages(
    TFile& root,
    const StudyOptions& options,
    ReportWriter& report,
    const ReconstructionConfig& config,
    const std::vector<MappingRow>& mapping,
    const std::array<int, kCrystals>& phase_starts,
    const std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs,
    const std::array<TemplateChannel, kDetectorChannels>& templates,
    const pst::PhaseOrdering ordering,
    const int rotation,
    const bool normalized) {
  root.cd();
  const std::string mode_suffix = normalized ? "" : "_unnormalized";
  const std::string plot_directory =
      join_path({options.output, "plots",
                 "all_event_density_colz" + mode_suffix});
  create_directories(plot_directory);
  gStyle->SetPalette(kBird);
  gStyle->SetNumberContours(255);
  gStyle->SetGridStyle(3);

  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    const auto mapped = crystal_mapping(mapping, crystal);
    std::array<std::vector<StoredPhaseEvent>, kPhases> events;
    std::array<double, kPhases> phase_scales{};
    long long event_count = 0;
    for (int phase = 0; phase < kPhases; ++phase) {
      PhaseRunSummary scratch;
      scratch.crystal = crystal;
      scratch.phase = phase;
      scratch.run = phase_starts[static_cast<std::size_t>(crystal)] + phase;
      events[static_cast<std::size_t>(phase)] =
          read_phase_events(options, config, mapped, scratch);
      const PhaseRunSummary& trained = phase_runs[static_cast<std::size_t>(
          crystal * kPhases + phase)];
      if (scratch.run != trained.run || scratch.clean != trained.clean) {
        throw std::runtime_error(
            "frozen density input changed for phase run " +
            std::to_string(scratch.run));
      }
      phase_scales[static_cast<std::size_t>(phase)] = trained.scale;
      event_count += scratch.clean;
    }

    TCanvas canvas(
        ("phase_density_colz" + mode_suffix + "_crystal_" +
         std::to_string(crystal))
            .c_str(),
        "All clean phase-scan event density", 2050, 1100);
    canvas.Divide(4, 4, 0.002, 0.002);
    std::vector<std::unique_ptr<TH2D>> densities;
    densities.reserve(kSipms);
    double page_maximum = 1.0;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const TemplateChannel& channel = templates[static_cast<std::size_t>(
          16 * crystal + sipm)];
      const auto range = phase_overlay_range(events, phase_scales, sipm,
                                             channel, normalized);
      const std::string name = "phase_density" + mode_suffix + "_c" +
                               std::to_string(crystal) + "_s" +
                               std::to_string(sipm);
      const char* y_title = normalized
                                ? "Normalized amplitude"
                                : "Pedestal-subtracted, phase-equalized ADC";
      densities.emplace_back(new TH2D(
          name.c_str(),
          Form("C%d SiPM %d (HW %d);Fine sample index (1.5625 ns/bin);%s",
               crystal, sipm, channel.mapping.channel, y_title),
          static_cast<int>(pst::kFineSampleCount), 0.0,
          static_cast<double>(pst::kFineSampleCount), 512, range.first,
          range.second));
      TH2D& density = *densities.back();
      for (int phase = 0; phase < kPhases; ++phase) {
        const pst::DensityAmplitudeScales scales =
            pst::density_amplitude_scales(
                phase_scales[static_cast<std::size_t>(phase)],
                channel.normalization, normalized);
        for (const StoredPhaseEvent& event :
             events[static_cast<std::size_t>(phase)]) {
          for (int sample = 0; sample < kSamples; ++sample) {
            const std::size_t fine_index = pst::fine_index(
                static_cast<std::size_t>(sample),
                static_cast<std::size_t>(phase), ordering,
                static_cast<std::size_t>(rotation));
            const double value =
                scales.event * event.waveforms[static_cast<std::size_t>(sipm)]
                                              [static_cast<std::size_t>(sample)];
            density.Fill(static_cast<double>(fine_index) + 0.5, value);
          }
        }
      }
      page_maximum = std::max(page_maximum, density.GetMaximum());
    }
    const double common_z_maximum = std::max(
        10.0, std::pow(10.0, std::ceil(std::log10(page_maximum))));

    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const TemplateChannel& channel = templates[static_cast<std::size_t>(
          16 * crystal + sipm)];
      TH2D& density = *densities[static_cast<std::size_t>(sipm)];
      canvas.cd(sipm + 1);
      gPad->SetRightMargin(0.13);
      gPad->SetLeftMargin(0.13);
      gPad->SetBottomMargin(0.15);
      gPad->SetTopMargin(0.11);
      gPad->SetLogz();
      gPad->SetGridx();
      gPad->SetGridy();
      gPad->SetTickx();
      gPad->SetTicky();
      density.SetStats(kFALSE);
      density.SetMinimum(1.0);
      density.SetMaximum(common_z_maximum);
      density.SetContour(255);
      density.GetXaxis()->SetTitleSize(0.045);
      density.GetYaxis()->SetTitleSize(0.045);
      density.GetXaxis()->SetLabelSize(0.038);
      density.GetYaxis()->SetLabelSize(0.038);
      density.GetZaxis()->SetLabelSize(0.035);
      density.Draw("COLZ");

      TGraph template_graph(static_cast<int>(channel.smooth.size()));
      const double template_scale = pst::density_amplitude_scales(
                                        1.0, channel.normalization, normalized)
                                        .templ;
      for (std::size_t index = 0U; index < channel.smooth.size(); ++index) {
        template_graph.SetPoint(static_cast<int>(index),
                                static_cast<double>(index) + 0.5,
                                template_scale * channel.smooth[index]);
      }
      template_graph.SetLineColor(kRed + 1);
      template_graph.SetLineWidth(3);
      template_graph.DrawClone("L SAME");
      root.cd();
      density.Write();
    }
    report.save_rasterized(
        canvas,
        join_path({plot_directory, "phase_density_colz" + mode_suffix +
                                       "_crystal_" + std::to_string(crystal) +
                                       ".png"}));
    std::cout << "Drew " << (normalized ? "normalized" : "unnormalized")
              << " COLZ/log-Z phase density for crystal " << crystal
              << " (" << event_count << " clean events/channel)\n";
  }
}

void draw_calibration_pages(
    TFile& root,
    const StudyOptions& options,
    ReportWriter& report,
    const std::array<TemplateChannel, kDetectorChannels>& templates) {
  root.cd();
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    TCanvas canvas(("template_calibration_crystal_" + std::to_string(crystal)).c_str(),
                   "Template amplitude calibration", 1800, 1250);
    canvas.Divide(4, 4, 0.001, 0.001);
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      canvas.cd(sipm + 1);
      gPad->SetLeftMargin(0.13);
      gPad->SetBottomMargin(0.13);
      const TemplateChannel& channel = templates[static_cast<std::size_t>(
          16 * crystal + sipm)];
      if (channel.calibration_amplitudes.empty()) {
        TPaveText missing(0.12, 0.35, 0.88, 0.65, "NDC");
        missing.SetFillColor(0);
        missing.AddText(Form("C%d SiPM %d", crystal, sipm));
        missing.AddText("No valid template amplitudes");
        missing.DrawClone();
        continue;
      }
      auto histogram = make_histogram(
          channel.calibration_amplitudes,
          "template_amp_hist_c" + std::to_string(crystal) + "_s" +
              std::to_string(sipm),
          Form("C%d SiPM %d;Fitted template amplitude;Events", crystal, sipm));
      histogram->DrawCopy();
      draw_gaussian(channel.calibration_fit,
                    "template_amp_gaus_c" + std::to_string(crystal) + "_s" +
                        std::to_string(sipm));
      TLatex label;
      label.SetNDC();
      label.SetTextSize(0.043);
      if (channel.calibration_fit.valid) {
        label.DrawLatex(0.48, 0.82,
                        Form("#sigma/#mu %.1f%%",
                             100.0 * channel.calibration_fit.sigma /
                                 channel.calibration_fit.mean));
      } else {
        label.SetTextColor(kRed + 1);
        label.DrawLatex(0.55, 0.82, "invalid fit");
      }
      histogram->Write();
    }
    report.save(canvas,
                join_path({options.output, "plots", "calibration",
                           "calibration_crystal_" + std::to_string(crystal) +
                               ".png"}));
  }
}

void draw_energy_comparison(
    TFile& root,
    const StudyOptions& options,
    ReportWriter& report,
    const std::array<EstimatorResult, kEstimatorCount>& results) {
  root.cd();
  TCanvas canvas("run411_energy_comparison", "Run411 energy comparison", 1800,
                 1000);
  canvas.Divide(2, 2);
  for (int estimator = 0; estimator < kEstimatorCount; ++estimator) {
    canvas.cd(estimator + 1);
    gPad->SetLeftMargin(0.13);
    gPad->SetBottomMargin(0.13);
    const EstimatorResult& result = results[static_cast<std::size_t>(estimator)];
    auto histogram = make_histogram(
        result.energies,
        std::string("energy_") + estimator_key(result.estimator),
        std::string(estimator_label(result.estimator)) +
            ";Reconstructed energy [GeV];Events");
    histogram->DrawCopy();
    draw_gaussian(result.energy_fit,
                  std::string("energy_gaus_") + estimator_key(result.estimator));
    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.040);
    label.DrawLatex(0.53, 0.83,
                    Form("#sigma/#mu = %.3f #pm %.3f%%",
                         100.0 * result.resolution,
                         100.0 * result.resolution_error));
    label.DrawLatex(0.53, 0.77,
                    Form("robust = %.3f%%",
                         100.0 * result.robust_resolution));
    label.DrawLatex(0.53, 0.71,
                    Form("#chi^{2}/ndf = %.2f", result.energy_fit.chi2_ndf));
    histogram->Write();
  }
  report.save(canvas,
              join_path({options.output, "plots", "energy_comparison.png"}));
}

void draw_time_and_examples(
    TFile& root,
    const StudyOptions& options,
    ReportWriter& report,
    const std::vector<EventRecord>& records,
    const std::array<ExampleFit, kCluster.size()>& examples,
    const std::array<TemplateChannel, kDetectorChannels>& templates) {
  root.cd();
  TCanvas time_canvas("run411_template_time", "Run411 fitted template time", 1000,
                      700);
  TH1D shift_histogram("central_shared_shift",
                       "Crystal-12 shared template shift;Shift [ADC samples];Events",
                       49, options.shift_min - 0.5 * options.shift_step,
                       options.shift_max + 0.5 * options.shift_step);
  int boundary = 0;
  for (const EventRecord& record : records) {
    shift_histogram.Fill(record.shift);
    boundary += record.shift_at_boundary;
  }
  shift_histogram.SetStats(kFALSE);
  shift_histogram.Draw();
  TLatex time_label;
  time_label.SetNDC();
  time_label.SetTextSize(0.040);
  time_label.DrawLatex(0.58, 0.82,
                       Form("boundary fraction %.3f%%",
                            100.0 * boundary / records.size()));
  shift_histogram.Write();
  report.save(time_canvas,
              join_path({options.output, "plots", "shared_time.png"}));

  TCanvas example_canvas("run411_template_fit_examples",
                         "Run411 template fit examples", 1800, 1250);
  example_canvas.Divide(3, 3, 0.001, 0.001);
  for (std::size_t index = 0U; index < examples.size(); ++index) {
    example_canvas.cd(static_cast<int>(index + 1U));
    gPad->SetLeftMargin(0.13);
    gPad->SetBottomMargin(0.13);
    const ExampleFit& example = examples[index];
    if (!example.valid) {
      continue;
    }
    TGraph waveform(kSamples);
    for (int sample = 0; sample < kSamples; ++sample) {
      waveform.SetPoint(sample, sample,
                        example.waveform[static_cast<std::size_t>(sample)]);
    }
    waveform.SetTitle(Form("C%d detector %d;ADC sample;Pedestal-subtracted ADC",
                           example.crystal, example.detector));
    waveform.SetMarkerStyle(20);
    waveform.SetMarkerSize(0.7);
    waveform.DrawClone("AP");
    TGraph prediction(257);
    const TemplateChannel& channel =
        templates[static_cast<std::size_t>(example.detector)];
    for (int point = 0; point <= 256; ++point) {
      const double x = 3.0 + 16.0 * point / 256.0;
      const double y = example.baseline +
                       example.amplitude *
                           pst::interpolate(channel.smooth, x - example.shift);
      prediction.SetPoint(point, x, y);
    }
    prediction.SetLineColor(kRed + 1);
    prediction.SetLineWidth(2);
    prediction.DrawClone("L SAME");
    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.045);
    label.DrawLatex(0.54, 0.83, Form("shift %.3f", example.shift));
  }
  report.save(example_canvas,
              join_path({options.output, "plots", "fit_examples.png"}));
}

void write_template_validation_summary(
    const StudyOptions& options,
    const pst::PhaseOrdering ordering,
    const int rotation,
    const double best_score,
    const double second_score,
    const double global_target,
    const std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs,
    const std::array<TemplateChannel, kDetectorChannels>& templates) {
  std::ofstream output(join_path({options.output, "summary.txt"}));
  long long clean = 0;
  long long core = 0;
  int fallback_runs = 0;
  int valid_templates = 0;
  int valid_calibrations = 0;
  std::size_t rejected_bins = 0U;
  std::size_t downweighted_bins = 0U;
  for (const PhaseRunSummary& run : phase_runs) {
    clean += run.clean;
    core += run.core;
    fallback_runs += run.fallback_selection;
  }
  for (const TemplateChannel& channel : templates) {
    valid_templates += channel.valid_template;
    valid_calibrations += channel.calibration_fit.valid;
    rejected_bins += channel.rejected_fine_bins;
    downweighted_bins += static_cast<std::size_t>(std::count_if(
        channel.robust_weights.begin(), channel.robust_weights.end(),
        [](const double weight) { return weight < 0.5; }));
  }
  output << std::setprecision(12)
         << "Phase-scan template validation\n"
         << "==============================\n\n"
         << "This pass intentionally does not read or reconstruct Run411.\n"
         << "Phase scans: 25 crystals x 16 runs; fine spacing 1.5625 ns.\n"
         << "All-event overlay pages contain every clean ADC waveform; the "
            "template itself is trained from the selected 1 GeV signal core.\n"
         << "Selected phase ordering: "
         << (ordering == pst::PhaseOrdering::forward ? "forward" : "reverse")
         << ", cyclic rotation " << rotation << ".\n"
         << "Global ordering roughness best/runner-up: " << best_score << '/'
         << second_score << ".\n"
         << "Robust local smoothing width: " << options.smoothing_sigma_bins
         << " fine bins = "
         << options.smoothing_sigma_bins * 25.0 / 16.0 << " ns.\n"
         << "Clean/core phase-scan events: " << clean << '/' << core << ".\n"
         << "Run-level peak-selection fallbacks: " << fallback_runs
         << " of 400.\n"
         << "Robust downweighted/rejected fine bins: " << downweighted_bins
         << '/' << rejected_bins << " of "
         << kDetectorChannels * pst::kFineSampleCount << ".\n"
         << "Valid templates/calibrations: " << valid_templates << '/'
         << valid_calibrations << " of 400.\n"
         << "Template calibration target: " << global_target << ".\n";
}

void write_summary(
    const StudyOptions& options,
    const ReconstructionConfig& config,
    const pst::PhaseOrdering ordering,
    const int rotation,
    const double best_score,
    const double second_score,
    const double global_target,
    const std::array<TemplateChannel, kDetectorChannels>& templates,
    const std::array<EstimatorResult, kEstimatorCount>& results,
    const std::vector<EventRecord>& records,
    const long long total_entries,
    const std::array<long long, 5>& rejection_counts) {
  std::ofstream output(join_path({options.output, "summary.txt"}));
  int boundary = 0;
  int valid_templates = 0;
  int valid_calibrations = 0;
  int template_fallbacks = 0;
  std::size_t rejected_bins = 0U;
  std::size_t downweighted_bins = 0U;
  for (const EventRecord& record : records) {
    boundary += record.shift_at_boundary;
  }
  for (const TemplateChannel& channel : templates) {
    valid_templates += channel.valid_template;
    valid_calibrations += channel.calibration_fit.valid;
    rejected_bins += channel.rejected_fine_bins;
    downweighted_bins += static_cast<std::size_t>(std::count_if(
        channel.robust_weights.begin(), channel.robust_weights.end(),
        [](const double weight) { return weight < 0.5; }));
    const int detector = 16 * channel.mapping.crystal + channel.mapping.sipm;
    if (config.channels[static_cast<std::size_t>(detector)].enabled &&
        in_cluster(channel.mapping.crystal) &&
        (!channel.valid_template || !std::isfinite(channel.coefficient))) {
      ++template_fallbacks;
    }
  }
  output << std::setprecision(12)
         << "Fine phase-scan waveform-template study\n"
         << "=======================================\n\n"
         << "Phase scans: 25 crystals x 16 runs; 25 ns / 16 = 1.5625 ns "
            "fine spacing.\n"
         << "Phase files are intentionally not FPGA-realigned: only the 16 "
            "co-located channels of the illuminated crystal are used, and "
            "event order is irrelevant.\n"
         << "Pedestal: mean of samples 0-2. Common clean mask over the frozen "
            "enabled channels of the illuminated crystal; disabled SiPM "
            "waveforms remain in the control plots but do not veto events.\n"
         << "Run-level response normalization is common to all 16 channels of "
            "a crystal/phase and is derived from the broad [3,19] crystal peak.\n"
         << "Selected phase ordering: "
         << (ordering == pst::PhaseOrdering::forward ? "forward" : "reverse")
         << ", cyclic rotation " << rotation << " (roughness best/runner-up "
         << best_score << " / " << second_score << ").\n"
         << "Robust local template smoothing width: "
         << options.smoothing_sigma_bins
         << " fine bins = "
         << options.smoothing_sigma_bins * 25.0 / 16.0 << " ns.\n"
         << "Robust downweighted/rejected fine bins: " << downweighted_bins
         << '/' << rejected_bins << " of "
         << kDetectorChannels * pst::kFineSampleCount << ".\n"
         << "Template fit: y[n] = baseline + amplitude*T(n-shift), samples "
         << options.fit_start << '-' << options.fit_end << ", shared shift from "
            "the 16 crystal-12 channels over ["
         << options.shift_min << ',' << options.shift_max << "] in steps of "
         << options.shift_step << " samples.\n"
         << "Template coefficient target: " << global_target << " (arbitrary "
            "calibrated signal units).\n"
         << "Valid templates/calibrations: " << valid_templates << '/'
         << valid_calibrations << " of 400.\n\n"
         << "Aligned Run411 entries: " << total_entries << "\n"
         << "Common production-mask events: " << records.size() << "\n"
         << "Overlapping rejection counters (samples/good/ToT/hamming/saturation): "
         << rejection_counts[0] << '/' << rejection_counts[1] << '/'
         << rejection_counts[2] << '/' << rejection_counts[3] << '/'
         << rejection_counts[4] << "\n"
         << "Shared-time boundary fraction: "
         << 100.0 * static_cast<double>(boundary) /
                static_cast<double>(records.size())
         << "%\n"
         << "Template-to-box fallback channels: " << template_fallbacks << "\n\n"
         << "Run411 fixed 3x3 energy results\n"
         << "estimator                         sigma/mean (%)    fit error (%)   robust r68/median (%)\n";
  for (const EstimatorResult& result : results) {
    output << std::left << std::setw(34) << estimator_key(result.estimator)
           << std::right << std::setw(14) << 100.0 * result.resolution
           << std::setw(17) << 100.0 * result.resolution_error
           << std::setw(25) << 100.0 * result.robust_resolution << '\n';
  }
  output << "\nInterpretation:\n"
         << "- dual_box_3x3 is the unchanged valid-channel [5,14] central + "
            "[6,9] neighbor production reference.\n"
         << "- phase_template_c12 replaces only the strong central-crystal "
            "signals and is the cleanest test of fine templates.\n"
         << "- phase_template_neighbors keeps the robust central box and uses "
            "fine templates only for the eight lower-amplitude neighbors.\n"
         << "- phase_template_all_3x3 also fits the low-amplitude neighbors; "
            "their templates were trained with a centered 1 GeV signal, so "
            "amplitude-dependent pulse-shape differences can degrade it.\n"
         << "- Every comparison uses exactly the same selected aligned events, "
            "fixed 3x3 crystals, missing-channel corrections, and an independent "
            "absolute peak normalization to 1 GeV.\n"
         << "- Run411 has informed earlier studies, so this is a procedural "
            "comparison rather than a blind validation.\n";
}

int run(const StudyOptions& options) {
  TH1::AddDirectory(kFALSE);
  gROOT->SetBatch(kTRUE);
  gStyle->SetOptStat(0);
  create_directories(options.output);
  create_directories(join_path({options.output, "plots"}));
  create_directories(join_path({options.output, "plots", "templates"}));
  create_directories(join_path({options.output, "plots", "calibration"}));
  const auto mapping = read_mapping(options.mapping);
  const ReconstructionConfig config =
      load_reconstruction_config(options, mapping);
  const auto phase_starts = load_phase_manifest(options.phase_manifest);
  auto template_storage = std::unique_ptr<
      std::array<TemplateChannel, kDetectorChannels>>(
      new std::array<TemplateChannel, kDetectorChannels>{});
  auto phase_run_storage =
      std::unique_ptr<std::array<PhaseRunSummary, kCrystals * kPhases>>(
          new std::array<PhaseRunSummary, kCrystals * kPhases>{});
  auto& templates = *template_storage;
  auto& phase_runs = *phase_run_storage;

  if (options.density_plots_only ||
      options.unnormalized_density_plots_only) {
    const bool normalized = options.density_plots_only;
    const std::string mode_suffix = normalized ? "" : "_unnormalized";
    pst::PhaseOrdering ordering = pst::PhaseOrdering::forward;
    int rotation = 0;
    load_frozen_template_validation(options, mapping, templates, phase_runs,
                                    ordering, rotation);
    const std::string root_path =
        join_path({options.output,
                   "phase_scan_event_density" + mode_suffix + ".root"});
    std::unique_ptr<TFile> root(TFile::Open(root_path.c_str(), "RECREATE"));
    if (!root || root->IsZombie()) {
      throw std::runtime_error("cannot create density ROOT output: " +
                               root_path);
    }
    ReportWriter report(
        join_path({options.output, "phase_scan_template_density" +
                                       mode_suffix + "_report.pdf"}));
    draw_all_event_density_pages(*root, options, report, config, mapping,
                                 phase_starts, phase_runs, templates, ordering,
                                 rotation, normalized);
    report.finish();
    root->Write();
    root->Close();
    std::cout << (normalized ? "Normalized" : "Unnormalized")
              << " density plots used frozen templates from "
              << options.template_input << "\nOutputs: " << options.output
              << '\n';
    return 0;
  }

  build_phase_scan_templates(options, config, mapping, phase_starts, templates,
                             phase_runs);
  pst::PhaseOrdering ordering = pst::PhaseOrdering::forward;
  int rotation = 0;
  double best_score = 0.0;
  double second_score = 0.0;
  prepare_templates(options, config, templates, phase_runs, ordering,
                    rotation, best_score, second_score);
  double global_target = 0.0;
  collect_template_calibration(options, config, mapping, phase_starts,
                               phase_runs, ordering, rotation, templates,
                               global_target);
  if (options.templates_only) {
    const std::array<EstimatorResult, kEstimatorCount> empty_results{};
    const std::vector<EventRecord> empty_records;
    write_csv_outputs(options, phase_runs, templates, ordering, rotation,
                      global_target, empty_results, empty_records, false);
    write_template_validation_summary(
        options, ordering, rotation, best_score, second_score, global_target,
        phase_runs, templates);

    const std::string root_path =
        join_path({options.output, "phase_scan_template_validation.root"});
    std::unique_ptr<TFile> root(TFile::Open(root_path.c_str(), "RECREATE"));
    if (!root || root->IsZombie()) {
      throw std::runtime_error("cannot create ROOT output: " + root_path);
    }
    write_root_trees(*root, templates, ordering, rotation, empty_results,
                     empty_records, false);
    ReportWriter report(join_path(
        {options.output, "phase_scan_template_validation_report.pdf"}));
    draw_overview(*root, options, report, ordering, rotation, best_score,
                  second_score, phase_runs, templates);
    draw_template_pages(*root, options, report, templates);
    draw_all_event_overlay_pages(*root, options, report, config, mapping,
                                 phase_starts, phase_runs, templates, ordering,
                                 rotation);
    draw_calibration_pages(*root, options, report, templates);
    report.finish();
    root->Write();
    root->Close();
    std::cout << "Template-validation outputs: " << options.output << '\n';
    return 0;
  }
  measure_pedestal_noise(options, config, templates);

  const std::vector<double> shifts = pst::make_shift_grid(
      options.shift_min, options.shift_max, options.shift_step);
  std::vector<std::array<ProfileWeights, kDetectorChannels>> profiles(
      shifts.size());
  for (std::size_t shift = 0U; shift < shifts.size(); ++shift) {
    for (int detector = 0; detector < kDetectorChannels; ++detector) {
      profiles[shift][static_cast<std::size_t>(detector)] =
          make_profile_weights(
              templates[static_cast<std::size_t>(detector)], options,
              shifts[shift]);
    }
  }
  std::vector<EventRecord> records;
  std::array<ExampleFit, kCluster.size()> examples{};
  long long total_entries = 0;
  std::array<long long, 5> rejection_counts{};
  const auto results = evaluate_run411(
      options, config, templates, shifts, profiles, records, examples,
      total_entries, rejection_counts);

  write_csv_outputs(options, phase_runs, templates, ordering, rotation,
                    global_target, results, records);
  write_summary(options, config, ordering, rotation, best_score, second_score,
                global_target, templates, results, records, total_entries,
                rejection_counts);

  const std::string root_path =
      join_path({options.output, "phase_scan_template_study.root"});
  std::unique_ptr<TFile> root(TFile::Open(root_path.c_str(), "RECREATE"));
  if (!root || root->IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_trees(*root, templates, ordering, rotation, results, records);
  ReportWriter report(
      join_path({options.output, "phase_scan_template_report.pdf"}));
  draw_overview(*root, options, report, ordering, rotation, best_score,
                second_score, phase_runs, templates);
  draw_template_pages(*root, options, report, templates);
  draw_all_event_overlay_pages(*root, options, report, config, mapping,
                               phase_starts, phase_runs, templates, ordering,
                               rotation);
  draw_calibration_pages(*root, options, report, templates);
  draw_energy_comparison(*root, options, report, results);
  draw_time_and_examples(*root, options, report, records, examples, templates);
  report.finish();
  root->Write();
  root->Close();

  std::cout << std::setprecision(6)
            << "Selected phase ordering: "
            << (ordering == pst::PhaseOrdering::forward ? "forward" : "reverse")
            << ", rotation " << rotation
            << "\nRun411 selected events: " << records.size() << '\n';
  for (const EstimatorResult& result : results) {
    std::cout << estimator_key(result.estimator) << ": "
              << 100.0 * result.resolution << " +/- "
              << 100.0 * result.resolution_error << "%\n";
  }
  std::cout << "Outputs: " << options.output << '\n';
  return 0;
}

}  // namespace phase_template_study

int main(int argc, char** argv) {
  try {
    SetErrorHandler(filtered_root_error_handler);
    const auto parsed = phase_template_study::parse_options(argc, argv);
    if (parsed.second) {
      phase_template_study::print_help(argv[0]);
      return 0;
    }
    return phase_template_study::run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
