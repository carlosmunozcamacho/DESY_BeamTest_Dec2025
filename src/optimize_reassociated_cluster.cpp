/**
 * @file optimize_reassociated_cluster.cpp
 * @brief Scan reassociated-cluster definitions with frozen data splits.
 *
 * Inputs are signal and pedestal ROOT runs, detector mapping, frozen channel
 * policy and neighbor calibration tables, and the baseline window scan.
 * Outputs beneath `--output` include candidate, event-policy, noise, stability,
 * and directed-cluster tables together with ROOT/PDF reports, plots, and text
 * summaries.
 *
 * Build/run from the project root with
 * `make build/optimize_reassociated_cluster` and
 * `./run_reassociated_cluster_optimization.sh [options]`.  Candidate selection
 * is an optimization study with development/validation/lockbox separation; it
 * does not silently alter the nominal cluster reconstruction.
 */
#define TIMESTAMP_AUDIT_NO_MAIN
#include "audit_timestamps.cpp"
#undef TIMESTAMP_AUDIT_NO_MAIN

#include "reassociated_cluster_optimization.hpp"

#include <TGraphErrors.h>
#include <TH2D.h>
#include <TMarker.h>
#include <TProfile.h>

#include <map>
#include <memory>
#include <random>
#include <utility>

namespace reassociated_cluster_optimizer_app {

namespace optimization = reassociated_cluster_optimization;
using timestamp_audit_app::AssembledEvent;
using timestamp_audit_app::AssemblyData;
using timestamp_audit_app::CalibrationModel;
using timestamp_audit_app::CrystalSignals;

constexpr std::size_t kSplitCount = 3U;

struct Options {
  timestamp_audit_app::Options audit;
  std::int64_t macroblock_width = 200;
  int bootstrap_replicates = 500;
  double minimum_relative_containment = 0.85;
  std::uint32_t random_seed = 411430U;
  std::vector<double> thresholds = {0.0, 0.5, 1.0, 1.5,
                                    2.0, 2.5, 3.0, 4.0};
  std::vector<double> ring_weights = {0.60, 0.70, 0.80,
                                      0.90, 1.10, 1.20};
  std::vector<double> crystal_weights = {0.50, 0.75, 1.25};
  std::vector<double> outer_weights = {0.25, 0.50, 0.75};
  std::vector<double> direction_radii = {0.00, 0.15, 0.25, 0.35, 0.45};
  std::vector<double> direction_z_thresholds = {-5.0, 0.0, 1.0, 2.0, 3.0};
  std::vector<double> direction_weights = {0.25, 0.50, 0.75, 1.00};

  Options() {
    audit.channel_policy =
        "outputs/run411_neighbor_window_scan_strict/channel_policy.csv";
    audit.neighbor_calibration =
        "outputs/run411_neighbor_window_scan_strict/neighbor_calibration_scan.csv";
    audit.baseline_scan =
        "outputs/run411_neighbor_window_scan_strict/neighbor_window_scan.csv";
    audit.output =
        "outputs/run411_reassociated_cluster_optimization_strict";
  }
};

enum class CandidateKind {
  fixed,
  ring_weight,
  neighbor_weight,
  outer_weight,
  adaptive_three_by_three,
  topological_grow,
  position_directed_outer
};

enum class DirectionPool { none, cardinal4, compass8 };

struct CandidateDefinition {
  std::string key;
  std::string label;
  std::string family;
  CandidateKind kind = CandidateKind::fixed;
  optimization::CrystalMask mask;
  int parameter_crystal = -1;
  double parameter = std::numeric_limits<double>::quiet_NaN();
  bool selectable = true;
  double direction_radius = std::numeric_limits<double>::quiet_NaN();
  double direction_z_threshold = std::numeric_limits<double>::quiet_NaN();
  double direction_weight = std::numeric_limits<double>::quiet_NaN();
  DirectionPool direction_pool = DirectionPool::none;
  optimization::GridPoint direction_origin;

  CandidateDefinition() = default;

  CandidateDefinition(
      std::string key_value, std::string label_value,
      std::string family_value, const CandidateKind kind_value,
      const optimization::CrystalMask& mask_value,
      const int parameter_crystal_value, const double parameter_value,
      const bool selectable_value,
      const double direction_radius_value =
          std::numeric_limits<double>::quiet_NaN(),
      const double direction_z_threshold_value =
          std::numeric_limits<double>::quiet_NaN(),
      const double direction_weight_value =
          std::numeric_limits<double>::quiet_NaN(),
      const DirectionPool direction_pool_value = DirectionPool::none,
      const optimization::GridPoint& direction_origin_value =
          optimization::GridPoint())
      : key(std::move(key_value)),
        label(std::move(label_value)),
        family(std::move(family_value)),
        kind(kind_value),
        mask(mask_value),
        parameter_crystal(parameter_crystal_value),
        parameter(parameter_value),
        selectable(selectable_value),
        direction_radius(direction_radius_value),
        direction_z_threshold(direction_z_threshold_value),
        direction_weight(direction_weight_value),
        direction_pool(direction_pool_value),
        direction_origin(direction_origin_value) {}
};

struct EventVector {
  std::int64_t trigger_id = -1;
  CrystalSignals signal{};
};

using SplitEvents = std::array<std::vector<EventVector>, kSplitCount>;
using SplitValues = std::array<std::vector<double>, kSplitCount>;

struct CrystalNoise {
  double mean = 0.0;
  double rms = 0.0;
  double robust_sigma = 0.0;
  std::size_t entries = 0U;
  bool available = false;
};

struct CandidateEvaluation {
  CandidateDefinition definition;
  double pedestal_bias = 0.0;
  SplitValues signal_values;
  SplitValues pedestal_values;
  std::array<GaussianFitResult, kSplitCount> fits;
  std::array<double, kSplitCount> resolution{{
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN()}};
  std::array<double, kSplitCount> robust_resolution{{
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN()}};
  std::array<double, kSplitCount> mean_cluster_size{{0.0, 0.0, 0.0}};
  std::array<double, kSplitCount> pedestal_mean{{0.0, 0.0, 0.0}};
  std::array<double, kSplitCount> pedestal_rms{{0.0, 0.0, 0.0}};
  std::array<std::array<double, optimization::kCrystalCount>, kSplitCount>
      signal_inclusion{};
  std::array<std::array<double, optimization::kCrystalCount>, kSplitCount>
      pedestal_inclusion{};
  double relative_containment =
      std::numeric_limits<double>::quiet_NaN();
};

struct BootstrapResult {
  double observed_difference = std::numeric_limits<double>::quiet_NaN();
  double lower = std::numeric_limits<double>::quiet_NaN();
  double upper = std::numeric_limits<double>::quiet_NaN();
  int replicates = 0;
};

struct TimeBlockPoint {
  std::int64_t block = 0;
  std::size_t events = 0U;
  double baseline_mean = std::numeric_limits<double>::quiet_NaN();
  double selected_mean = std::numeric_limits<double>::quiet_NaN();
  double baseline_robust_resolution =
      std::numeric_limits<double>::quiet_NaN();
  double selected_robust_resolution =
      std::numeric_limits<double>::quiet_NaN();
};

struct DirectionCalibration {
  optimization::GridPoint origin;
  std::size_t peak_events = 0U;
  GaussianFitResult core_fit;
};

std::size_t split_index(const optimization::DatasetSplit split) {
  switch (split) {
    case optimization::DatasetSplit::development:
      return 0U;
    case optimization::DatasetSplit::validation:
      return 1U;
    case optimization::DatasetSplit::lockbox:
      return 2U;
  }
  throw std::logic_error("unknown data split");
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
  throw std::out_of_range("split index is out of range");
}

std::vector<double> parse_double_list(const std::string& value,
                                      const std::string& context) {
  const auto fields = split_csv(value);
  if (fields.empty()) {
    throw std::runtime_error(context + " cannot be empty");
  }
  std::vector<double> result;
  result.reserve(fields.size());
  for (const auto& field : fields) {
    result.push_back(parse_double(field, context));
  }
  return result;
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "Optimize clusters on timestamp-reassociated crystal signals.\n\n"
      << "  --mapping FILE                 Detector mapping CSV\n"
      << "  --channel-policy FILE          Frozen channel policy CSV\n"
      << "  --neighbor-calibration FILE    Dual-window calibration scan CSV\n"
      << "  --baseline-scan FILE           Neighbor-window baseline CSV\n"
      << "  --input-template PATH          printf-style ROOT input path\n"
      << "  --output DIR                   Output directory\n"
      << "  --signal-run N                 Beam run (default: 411)\n"
      << "  --pedestal-run N               Pedestal run (default: 430)\n"
      << "  --macroblock-width N           Trigger IDs per split block\n"
      << "  --thresholds LIST              Adaptive z-threshold grid\n"
      << "  --ring-weights LIST            Common neighbor-ring weights\n"
      << "  --crystal-weights LIST         Single-neighbor weights\n"
      << "  --outer-weights LIST           Added outer-crystal weights\n"
      << "  --direction-radii LIST         Minimum 3x3 COG displacement grid\n"
      << "  --direction-z-thresholds LIST  Directed outer-crystal z thresholds\n"
      << "  --direction-weights LIST       Directed outer-crystal weights\n"
      << "  --min-relative-containment X   Minimum development peak / 3x3 peak\n"
      << "  --bootstrap-replicates N       Paired lockbox bootstrap count\n"
      << "  --max-events N                 Maximum source entries per run\n"
      << "  --help                         Show this help\n";
}

std::pair<Options, bool> parse_options(const int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--mapping") {
      options.audit.mapping = require_value(argc, argv, index);
    } else if (argument == "--channel-policy") {
      options.audit.channel_policy = require_value(argc, argv, index);
    } else if (argument == "--neighbor-calibration") {
      options.audit.neighbor_calibration = require_value(argc, argv, index);
    } else if (argument == "--baseline-scan") {
      options.audit.baseline_scan = require_value(argc, argv, index);
    } else if (argument == "--input-template") {
      options.audit.input_template = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.audit.output = require_value(argc, argv, index);
      options.audit.output_explicit = true;
    } else if (argument == "--signal-run") {
      options.audit.signal_run =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--pedestal-run") {
      options.audit.pedestal_run =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--macroblock-width") {
      options.macroblock_width =
          std::stoll(require_value(argc, argv, index));
    } else if (argument == "--thresholds") {
      options.thresholds =
          parse_double_list(require_value(argc, argv, index), argument);
    } else if (argument == "--ring-weights") {
      options.ring_weights =
          parse_double_list(require_value(argc, argv, index), argument);
    } else if (argument == "--crystal-weights") {
      options.crystal_weights =
          parse_double_list(require_value(argc, argv, index), argument);
    } else if (argument == "--outer-weights") {
      options.outer_weights =
          parse_double_list(require_value(argc, argv, index), argument);
    } else if (argument == "--direction-radii") {
      options.direction_radii =
          parse_double_list(require_value(argc, argv, index), argument);
    } else if (argument == "--direction-z-thresholds") {
      options.direction_z_thresholds =
          parse_double_list(require_value(argc, argv, index), argument);
    } else if (argument == "--direction-weights") {
      options.direction_weights =
          parse_double_list(require_value(argc, argv, index), argument);
    } else if (argument == "--min-relative-containment") {
      options.minimum_relative_containment =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--bootstrap-replicates") {
      options.bootstrap_replicates =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.audit.max_events =
          std::stoll(require_value(argc, argv, index));
    } else if (argument == "--fit-window-sigma") {
      options.audit.fit_window_sigma =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--random-seed") {
      options.random_seed = static_cast<std::uint32_t>(
          std::stoul(require_value(argc, argv, index)));
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (options.audit.signal_run < 0 || options.audit.pedestal_run < 0) {
    throw std::runtime_error("run numbers must be non-negative");
  }
  if (options.macroblock_width <= 0) {
    throw std::runtime_error("--macroblock-width must be positive");
  }
  if (options.bootstrap_replicates < 100) {
    throw std::runtime_error("--bootstrap-replicates must be at least 100");
  }
  if (!(options.minimum_relative_containment > 0.0) ||
      options.minimum_relative_containment > 1.0) {
    throw std::runtime_error(
        "--min-relative-containment must be in (0,1]");
  }
  for (const double threshold : options.thresholds) {
    if (!std::isfinite(threshold)) {
      throw std::runtime_error("adaptive thresholds must be finite");
    }
  }
  for (const double radius : options.direction_radii) {
    if (!(radius >= 0.0) || !std::isfinite(radius)) {
      throw std::runtime_error(
          "directed-cluster COG radii must be finite and non-negative");
    }
  }
  for (const double threshold : options.direction_z_thresholds) {
    if (!std::isfinite(threshold)) {
      throw std::runtime_error(
          "directed-cluster z thresholds must be finite");
    }
  }
  for (const auto* weights : {&options.ring_weights,
                              &options.crystal_weights,
                              &options.outer_weights,
                              &options.direction_weights}) {
    for (const double weight : *weights) {
      if (!(weight >= 0.0) || !std::isfinite(weight)) {
        throw std::runtime_error("cluster weights must be finite and non-negative");
      }
    }
  }
  for (const double weight : options.direction_weights) {
    if (!(weight > 0.0)) {
      throw std::runtime_error(
          "directed-cluster weights must be strictly positive");
    }
  }
  return {options, help};
}

std::array<int, optimization::kNeighborCount> neighbor_array(
    const Options& options) {
  if (options.audit.neighbors.size() != optimization::kNeighborCount) {
    throw std::runtime_error("the audit configuration must define 8 neighbors");
  }
  std::array<int, optimization::kNeighborCount> result{};
  std::copy(options.audit.neighbors.begin(), options.audit.neighbors.end(),
            result.begin());
  cluster_diagnostics::validate_cluster_definition(
      options.audit.central_crystal, result);
  return result;
}

optimization::CrystalMask full_three_by_three_mask(const Options& options) {
  optimization::CrystalMask result;
  result.set(static_cast<std::size_t>(options.audit.central_crystal));
  for (const int crystal : options.audit.neighbors) {
    result.set(static_cast<std::size_t>(crystal));
  }
  return result;
}

optimization::CrystalMask availability_mask(
    const CalibrationModel& calibration) {
  optimization::CrystalMask result;
  for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
       ++crystal) {
    if (calibration.enabled_per_crystal[crystal] > 0) {
      result.set(crystal);
    }
  }
  return result;
}

std::string compact_number(const double value) {
  std::ostringstream output;
  output << std::fixed << std::setprecision(2) << value;
  std::string result = output.str();
  while (!result.empty() && result.back() == '0') {
    result.pop_back();
  }
  if (!result.empty() && result.back() == '.') {
    result.pop_back();
  }
  std::replace(result.begin(), result.end(), '.', 'p');
  return result;
}

std::string display_number(const double value) {
  std::ostringstream output;
  output << std::fixed << std::setprecision(2) << value;
  std::string result = output.str();
  while (!result.empty() && result.back() == '0') {
    result.pop_back();
  }
  if (!result.empty() && result.back() == '.') {
    result.pop_back();
  }
  return result;
}

std::string direction_z_key(const double threshold) {
  return threshold <= -4.0 ? "none" : compact_number(threshold);
}

std::string direction_z_label(const double threshold) {
  return threshold <= -4.0 ? "no z gate" : "z > " + display_number(threshold);
}

const char* direction_pool_name(const DirectionPool pool) {
  switch (pool) {
    case DirectionPool::none:
      return "none";
    case DirectionPool::cardinal4:
      return "cardinal4";
    case DirectionPool::compass8:
      return "compass8";
  }
  throw std::logic_error("unknown direction pool");
}

optimization::CrystalMask direction_pool_mask(const DirectionPool pool) {
  optimization::CrystalMask result;
  if (pool == DirectionPool::cardinal4 || pool == DirectionPool::compass8) {
    for (const std::size_t crystal : {2U, 10U, 14U, 22U}) {
      result.set(crystal);
    }
  }
  if (pool == DirectionPool::compass8) {
    for (const std::size_t crystal : {0U, 4U, 20U, 24U}) {
      result.set(crystal);
    }
  }
  return result;
}

std::vector<int> mask_crystals(const optimization::CrystalMask& mask) {
  std::vector<int> result;
  for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
       ++crystal) {
    if (mask.test(crystal)) {
      result.push_back(static_cast<int>(crystal));
    }
  }
  return result;
}

std::vector<CandidateDefinition> make_candidates(
    const Options& options,
    const optimization::CrystalMask& available,
    const optimization::GridPoint& direction_origin) {
  const optimization::CrystalMask full3x3 = full_three_by_three_mask(options);
  if ((full3x3 & available) != full3x3) {
    throw std::runtime_error("the central 3x3 contains an unavailable crystal");
  }
  std::vector<CandidateDefinition> result;
  result.push_back({"full3x3", "Full 3x3 baseline", "fixed",
                    CandidateKind::fixed, full3x3, -1,
                    std::numeric_limits<double>::quiet_NaN(), true});

  optimization::CrystalMask central;
  central.set(static_cast<std::size_t>(options.audit.central_crystal));
  result.push_back({"c12_only", "Central crystal only", "reference",
                    CandidateKind::fixed, central, -1,
                    std::numeric_limits<double>::quiet_NaN(), false});
  result.push_back({"all_available", "All available crystals", "reference",
                    CandidateKind::fixed, available, -1,
                    std::numeric_limits<double>::quiet_NaN(), false});

  for (const int crystal : options.audit.neighbors) {
    optimization::CrystalMask mask = full3x3;
    mask.reset(static_cast<std::size_t>(crystal));
    result.push_back({"drop_c" + std::to_string(crystal),
                      "3x3 without c" + std::to_string(crystal),
                      "fixed_drop", CandidateKind::fixed, mask, crystal,
                      0.0, true});
  }
  for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
       ++crystal) {
    if (!available.test(crystal) || full3x3.test(crystal)) {
      continue;
    }
    optimization::CrystalMask mask = full3x3;
    mask.set(crystal);
    result.push_back({"add_c" + std::to_string(crystal),
                      "3x3 plus c" + std::to_string(crystal),
                      "fixed_add", CandidateKind::fixed, mask,
                      static_cast<int>(crystal), 1.0, true});
  }
  for (const double weight : options.ring_weights) {
    result.push_back({"ring_w" + compact_number(weight),
                      "c12 + " + display_number(weight) + " x neighbor ring",
                      "ring_weight", CandidateKind::ring_weight, full3x3,
                      -1, weight, true});
  }
  for (const int crystal : options.audit.neighbors) {
    for (const double weight : options.crystal_weights) {
      result.push_back({"neighbor_c" + std::to_string(crystal) + "_w" +
                            compact_number(weight),
                        "3x3 with c" + std::to_string(crystal) +
                            " weight " + display_number(weight),
                        "neighbor_weight", CandidateKind::neighbor_weight,
                        full3x3, crystal, weight, true});
    }
  }
  for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
       ++crystal) {
    if (!available.test(crystal) || full3x3.test(crystal)) {
      continue;
    }
    optimization::CrystalMask mask = full3x3;
    mask.set(crystal);
    for (const double weight : options.outer_weights) {
      result.push_back({"outer_c" + std::to_string(crystal) + "_w" +
                            compact_number(weight),
                        "3x3 + " + display_number(weight) + " x c" +
                            std::to_string(crystal),
                        "outer_weight", CandidateKind::outer_weight, mask,
                        static_cast<int>(crystal), weight, true});
    }
  }
  for (const double threshold : options.thresholds) {
    result.push_back({"adaptive3x3_z" + compact_number(threshold),
                      "Adaptive 3x3 z > " + display_number(threshold),
                      "adaptive3x3", CandidateKind::adaptive_three_by_three,
                      full3x3, -1, threshold, true});
    result.push_back({"grow5x5_z" + compact_number(threshold),
                      "Connected 5x5 growth z > " + display_number(threshold),
                      "grow5x5", CandidateKind::topological_grow, available,
                      -1, threshold, true});
  }
  for (const DirectionPool pool :
       {DirectionPool::cardinal4, DirectionPool::compass8}) {
    if ((direction_pool_mask(pool) & available).none()) {
      continue;
    }
    for (const double radius : options.direction_radii) {
      for (const double threshold : options.direction_z_thresholds) {
        for (const double weight : options.direction_weights) {
          const std::string pool_name = direction_pool_name(pool);
          result.push_back(
              {"directed_" + pool_name + "_r" + compact_number(radius) +
                   "_z" + direction_z_key(threshold) + "_w" +
                   compact_number(weight),
               "Position-directed " + pool_name + ": r > " +
                   display_number(radius) + " | " +
                   direction_z_label(threshold) + " | weight " +
                   display_number(weight),
               "directed_outer", CandidateKind::position_directed_outer,
               full3x3, -1, weight, true, radius, threshold, weight, pool,
               direction_origin});
        }
      }
    }
  }
  return result;
}

AssemblyData load_reassociated_run(const Options& options,
                                   const CalibrationModel& calibration,
                                   const int run) {
  const timestamp_audit_app::TimestampRun timestamps =
      timestamp_audit_app::read_timestamp_run(options.audit, run);
  const timestamp_audit_app::FragmentRun fragments =
      timestamp_audit_app::scan_fragments(options.audit, timestamps,
                                          calibration);
  auto assemblies =
      timestamp_audit_app::assemble_run(options.audit, timestamps, fragments);
  return std::move(assemblies.second);
}

SplitEvents split_selected_events(const AssemblyData& assembly,
                                  const std::int64_t macroblock_width) {
  SplitEvents result;
  for (const AssembledEvent& event : assembly.events) {
    if (!event.selected) {
      continue;
    }
    const std::size_t split = split_index(
        optimization::macroblock_split(event.trigger_id, macroblock_width));
    result[split].push_back({event.trigger_id, event.crystal_signal});
  }
  return result;
}

std::array<CrystalNoise, optimization::kCrystalCount> measure_crystal_noise(
    const SplitEvents& pedestal,
    const optimization::CrystalMask& available) {
  std::array<CrystalNoise, optimization::kCrystalCount> result{};
  const auto& development = pedestal[0];
  if (development.empty()) {
    throw std::runtime_error("no development pedestal events are available");
  }
  for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
       ++crystal) {
    CrystalNoise& noise = result[crystal];
    noise.available = available.test(crystal);
    if (!noise.available) {
      continue;
    }
    optimization::RunningMoments moments;
    std::vector<double> values;
    values.reserve(development.size());
    for (const EventVector& event : development) {
      const double value = event.signal[crystal];
      moments.add(value);
      values.push_back(value);
    }
    const optimization::RobustLocationScale robust =
        optimization::robust_location_scale(values);
    noise.entries = values.size();
    noise.mean = moments.mean();
    noise.rms = moments.population_rms();
    noise.robust_sigma = robust.r68;
    if (!(noise.robust_sigma > 0.0) ||
        !std::isfinite(noise.robust_sigma)) {
      noise.robust_sigma = noise.rms;
    }
    if (!(noise.robust_sigma > 0.0) ||
        !std::isfinite(noise.robust_sigma)) {
      throw std::runtime_error("invalid pedestal scale for crystal " +
                               std::to_string(crystal));
    }
  }
  return result;
}

CrystalSignals noise_means(
    const std::array<CrystalNoise, optimization::kCrystalCount>& noise) {
  CrystalSignals result{};
  for (std::size_t crystal = 0U; crystal < result.size(); ++crystal) {
    result[crystal] = noise[crystal].mean;
  }
  return result;
}

CrystalSignals noise_sigmas(
    const std::array<CrystalNoise, optimization::kCrystalCount>& noise) {
  CrystalSignals result{};
  for (std::size_t crystal = 0U; crystal < result.size(); ++crystal) {
    result[crystal] = noise[crystal].available
                          ? noise[crystal].robust_sigma
                          : 1.0;
  }
  return result;
}

DirectionCalibration calibrate_direction_origin(
    const Options& options,
    const std::vector<EventVector>& development_signal,
    const CrystalSignals& pedestal_mean) {
  const optimization::CrystalMask core = full_three_by_three_mask(options);
  const double core_pedestal = optimization::fixed_mask_sum(pedestal_mean, core);
  std::vector<double> core_values;
  core_values.reserve(development_signal.size());
  for (const EventVector& event : development_signal) {
    core_values.push_back(
        optimization::fixed_mask_sum(event.signal, core) - core_pedestal);
  }

  DirectionCalibration result;
  result.core_fit = fit_high_energy_peak(
      core_values, options.audit.fit_window_sigma,
      "direction_origin_development_core");
  if (!result.core_fit.valid || !(result.core_fit.sigma > 0.0)) {
    throw std::runtime_error(
        "cannot freeze the directed-cluster origin: invalid development 3x3 fit");
  }

  std::vector<double> x_values;
  std::vector<double> y_values;
  CrystalSignals centered{};
  for (std::size_t event_index = 0U;
       event_index < development_signal.size(); ++event_index) {
    if (std::abs(core_values[event_index] - result.core_fit.mean) >
        2.0 * result.core_fit.sigma) {
      continue;
    }
    centered = development_signal[event_index].signal;
    for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
         ++crystal) {
      if (core.test(crystal)) {
        centered[crystal] -= pedestal_mean[crystal];
      }
    }
    const optimization::LogWeightedCogResult cog =
        optimization::log_weighted_cog(centered, core, 4.0);
    if (cog.valid) {
      x_values.push_back(cog.position.x);
      y_values.push_back(cog.position.y);
    }
  }
  if (x_values.size() < 500U) {
    throw std::runtime_error(
        "too few development peak events to freeze direction origin");
  }
  result.origin.x =
      cluster_diagnostics::interpolated_quantile(x_values, 0.5);
  result.origin.y =
      cluster_diagnostics::interpolated_quantile(y_values, 0.5);
  result.peak_events = x_values.size();
  return result;
}

optimization::PositionDirectedClusterConfig direction_config(
    const CandidateDefinition& definition) {
  if (definition.kind != CandidateKind::position_directed_outer) {
    throw std::invalid_argument("candidate is not position-directed");
  }
  optimization::PositionDirectedClusterConfig config;
  config.log_weight_offset = 4.0;
  config.minimum_cog_displacement = definition.direction_radius;
  config.minimum_outer_significance = definition.direction_z_threshold;
  config.outer_weight = definition.direction_weight;
  config.apply_outer_significance_gate =
      definition.direction_z_threshold > -4.0;
  config.allowed_outer_crystals =
      direction_pool_mask(definition.direction_pool);
  config.direction_origin = definition.direction_origin;
  return config;
}

optimization::PositionDirectedClusterResult evaluate_directed_cluster(
    const CandidateDefinition& definition,
    const CrystalSignals& signal,
    const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma,
    const optimization::CrystalMask& available,
    const int central_crystal,
    const std::array<int, optimization::kNeighborCount>& neighbors) {
  optimization::CrystalMask three_by_three;
  three_by_three.set(static_cast<std::size_t>(central_crystal));
  for (const int crystal : neighbors) {
    three_by_three.set(static_cast<std::size_t>(crystal));
  }
  return optimization::position_directed_outer_cluster(
      signal, pedestal_mean, pedestal_sigma, central_crystal,
      three_by_three, available, direction_config(definition));
}

optimization::ClusterResult evaluate_cluster(
    const CandidateDefinition& definition,
    const CrystalSignals& signal,
    const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma,
    const optimization::CrystalMask& available,
    const int central_crystal,
    const std::array<int, optimization::kNeighborCount>& neighbors) {
  if (definition.kind == CandidateKind::fixed) {
    return optimization::fixed_mask_cluster(signal, definition.mask);
  }
  if (definition.kind == CandidateKind::adaptive_three_by_three) {
    return optimization::adaptive_three_by_three_cluster(
        signal, pedestal_mean, pedestal_sigma, central_crystal, neighbors,
        definition.parameter, available);
  }
  if (definition.kind == CandidateKind::topological_grow) {
    return optimization::topological_grow_cluster(
        signal, pedestal_mean, pedestal_sigma, central_crystal,
        definition.parameter, available);
  }
  if (definition.kind == CandidateKind::position_directed_outer) {
    return evaluate_directed_cluster(
               definition, signal, pedestal_mean, pedestal_sigma, available,
               central_crystal, neighbors)
        .cluster;
  }

  optimization::ClusterResult result;
  result.mask = definition.mask;
  const std::size_t central = static_cast<std::size_t>(central_crystal);
  if (definition.kind == CandidateKind::ring_weight) {
    result.signal = signal[central];
    for (const int crystal : neighbors) {
      result.signal += definition.parameter *
                       signal[static_cast<std::size_t>(crystal)];
    }
    return result;
  }

  result.signal = optimization::fixed_mask_sum(signal, definition.mask);
  const std::size_t crystal =
      static_cast<std::size_t>(definition.parameter_crystal);
  if (definition.kind == CandidateKind::neighbor_weight) {
    result.signal += (definition.parameter - 1.0) * signal[crystal];
    return result;
  }
  if (definition.kind == CandidateKind::outer_weight) {
    result.signal += (definition.parameter - 1.0) * signal[crystal];
    return result;
  }
  throw std::logic_error("unknown candidate kind");
}

double robust_fractional_resolution(const std::vector<double>& values) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const optimization::RobustLocationScale robust =
      optimization::robust_location_scale(values);
  return robust.median > 0.0 ? robust.r68 / robust.median
                             : std::numeric_limits<double>::quiet_NaN();
}

std::pair<double, double> mean_and_rms(const std::vector<double>& values) {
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

void normalize_inclusion(
    std::array<double, optimization::kCrystalCount>& inclusion,
    const std::size_t events) {
  if (events == 0U) {
    return;
  }
  for (double& value : inclusion) {
    value /= static_cast<double>(events);
  }
}

CandidateEvaluation evaluate_candidate(
    const Options& options,
    const CandidateDefinition& definition,
    const SplitEvents& signal_events,
    const SplitEvents& pedestal_events,
    const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma,
    const optimization::CrystalMask& available,
    const std::array<int, optimization::kNeighborCount>& neighbors) {
  CandidateEvaluation result;
  result.definition = definition;
  std::array<double, kSplitCount> signal_size_sum{};

  SplitValues raw_pedestal;
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    raw_pedestal[split].reserve(pedestal_events[split].size());
    for (const EventVector& event : pedestal_events[split]) {
      const optimization::ClusterResult cluster = evaluate_cluster(
          definition, event.signal, pedestal_mean, pedestal_sigma, available,
          options.audit.central_crystal, neighbors);
      raw_pedestal[split].push_back(cluster.signal);
      for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
           ++crystal) {
        result.pedestal_inclusion[split][crystal] +=
            cluster.mask.test(crystal) ? 1.0 : 0.0;
      }
    }
    normalize_inclusion(result.pedestal_inclusion[split],
                        pedestal_events[split].size());
  }
  result.pedestal_bias = mean_and_rms(raw_pedestal[0]).first;

  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    result.pedestal_values[split].reserve(raw_pedestal[split].size());
    for (const double value : raw_pedestal[split]) {
      result.pedestal_values[split].push_back(value - result.pedestal_bias);
    }
    const auto pedestal_moments = mean_and_rms(result.pedestal_values[split]);
    result.pedestal_mean[split] = pedestal_moments.first;
    result.pedestal_rms[split] = pedestal_moments.second;

    result.signal_values[split].reserve(signal_events[split].size());
    for (const EventVector& event : signal_events[split]) {
      const optimization::ClusterResult cluster = evaluate_cluster(
          definition, event.signal, pedestal_mean, pedestal_sigma, available,
          options.audit.central_crystal, neighbors);
      result.signal_values[split].push_back(cluster.signal -
                                            result.pedestal_bias);
      signal_size_sum[split] +=
          static_cast<double>(cluster.crystal_count());
      for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
           ++crystal) {
        result.signal_inclusion[split][crystal] +=
            cluster.mask.test(crystal) ? 1.0 : 0.0;
      }
    }
    if (!signal_events[split].empty()) {
      result.mean_cluster_size[split] =
          signal_size_sum[split] /
          static_cast<double>(signal_events[split].size());
    }
    normalize_inclusion(result.signal_inclusion[split],
                        signal_events[split].size());
  }

  result.fits[0] = fit_high_energy_peak(
      result.signal_values[0], options.audit.fit_window_sigma,
      "cluster_" + definition.key + "_development");
  if (result.fits[0].valid) {
    result.fits[1] = fit_high_energy_peak(
        result.signal_values[1], options.audit.fit_window_sigma,
        "cluster_" + definition.key + "_validation", &result.fits[0]);
  } else {
    result.fits[1].entries = result.signal_values[1].size();
    result.fits[1].status = -20;
  }
  for (std::size_t split = 0U; split < 2U; ++split) {
    result.resolution[split] =
        cluster_diagnostics_app::gaussian_resolution(result.fits[split]);
    result.robust_resolution[split] =
        robust_fractional_resolution(result.signal_values[split]);
  }
  return result;
}

void evaluate_lockbox(const Options& options,
                      CandidateEvaluation& evaluation) {
  if (evaluation.fits[0].valid) {
    evaluation.fits[2] = fit_high_energy_peak(
        evaluation.signal_values[2], options.audit.fit_window_sigma,
        "cluster_" + evaluation.definition.key + "_lockbox",
        &evaluation.fits[0]);
  } else {
    evaluation.fits[2].entries = evaluation.signal_values[2].size();
    evaluation.fits[2].status = -20;
  }
  evaluation.resolution[2] =
      cluster_diagnostics_app::gaussian_resolution(evaluation.fits[2]);
  evaluation.robust_resolution[2] =
      robust_fractional_resolution(evaluation.signal_values[2]);
}

std::size_t find_candidate(const std::vector<CandidateEvaluation>& evaluations,
                           const std::string& key) {
  for (std::size_t index = 0U; index < evaluations.size(); ++index) {
    if (evaluations[index].definition.key == key) {
      return index;
    }
  }
  throw std::runtime_error("missing candidate: " + key);
}

bool recommended_fit(const GaussianFitResult& fit) {
  return std::string(fit_performance_label(fit)) == "recommended";
}

bool stable_selection_fit(const GaussianFitResult& fit) {
  return fit.valid && !fit.mean_at_limit && !fit.sigma_at_limit &&
         !fit_resolution_warning(fit);
}

bool validation_confirms_candidate(
    const CandidateEvaluation& baseline,
    const CandidateEvaluation& candidate) {
  return stable_selection_fit(candidate.fits[1]) &&
         std::isfinite(candidate.resolution[1]) &&
         std::isfinite(candidate.robust_resolution[1]) &&
         candidate.resolution[1] + 0.0005 <= baseline.resolution[1] &&
         candidate.robust_resolution[1] < baseline.robust_resolution[1];
}

std::size_t best_development_candidate_in_family(
    const Options& options,
    const std::vector<CandidateEvaluation>& evaluations,
    const std::size_t baseline_index,
    const std::string& family) {
  const CandidateEvaluation& baseline = evaluations[baseline_index];
  std::size_t best = baseline_index;
  double best_resolution = std::numeric_limits<double>::infinity();
  for (std::size_t index = 0U; index < evaluations.size(); ++index) {
    const CandidateEvaluation& candidate = evaluations[index];
    if (candidate.definition.family != family ||
        !stable_selection_fit(candidate.fits[0]) ||
        !std::isfinite(candidate.resolution[0]) ||
        !std::isfinite(candidate.robust_resolution[0]) ||
        !(candidate.relative_containment >=
          options.minimum_relative_containment) ||
        candidate.robust_resolution[0] >
            baseline.robust_resolution[0]) {
      continue;
    }
    if (candidate.resolution[0] < best_resolution) {
      best = index;
      best_resolution = candidate.resolution[0];
    }
  }
  return best;
}

std::size_t tune_on_development_and_validate(
    const Options& options,
    std::vector<CandidateEvaluation>& evaluations,
    const std::size_t baseline_index) {
  const CandidateEvaluation& baseline = evaluations[baseline_index];
  if (!stable_selection_fit(baseline.fits[0]) ||
      !stable_selection_fit(baseline.fits[1])) {
    throw std::runtime_error(
        "full3x3 development/validation fits are not stable");
  }
  const double baseline_mean = baseline.fits[0].mean;
  std::size_t tuned = baseline_index;
  double best_resolution = baseline.resolution[0];
  for (std::size_t index = 0U; index < evaluations.size(); ++index) {
    CandidateEvaluation& candidate = evaluations[index];
    candidate.relative_containment =
        candidate.fits[0].valid && baseline_mean > 0.0
            ? candidate.fits[0].mean / baseline_mean
            : std::numeric_limits<double>::quiet_NaN();
    if (!candidate.definition.selectable ||
        !stable_selection_fit(candidate.fits[0]) ||
        !std::isfinite(candidate.resolution[0]) ||
        !std::isfinite(candidate.robust_resolution[0]) ||
        !(candidate.relative_containment >=
          options.minimum_relative_containment)) {
      continue;
    }
    if (candidate.robust_resolution[0] >
        baseline.robust_resolution[0]) {
      continue;
    }
    if (candidate.resolution[0] < best_resolution) {
      tuned = index;
      best_resolution = candidate.resolution[0];
    }
  }
  if (tuned == baseline_index) {
    return baseline_index;
  }
  const CandidateEvaluation& candidate = evaluations[tuned];
  const bool validation_confirms =
      validation_confirms_candidate(baseline, candidate);
  return validation_confirms ? tuned : baseline_index;
}

BootstrapResult paired_block_bootstrap(
    const Options& options,
    const std::vector<EventVector>& events,
    const std::vector<double>& baseline,
    const std::vector<double>& selected) {
  if (events.size() != baseline.size() || events.size() != selected.size()) {
    throw std::runtime_error("bootstrap inputs are not event-aligned");
  }
  std::map<std::int64_t, std::vector<std::size_t>> grouped;
  for (std::size_t event = 0U; event < events.size(); ++event) {
    grouped[optimization::macroblock_id(
        events[event].trigger_id, options.macroblock_width)]
        .push_back(event);
  }
  if (grouped.size() < 5U) {
    throw std::runtime_error("too few lockbox macroblocks for bootstrap");
  }
  std::vector<const std::vector<std::size_t>*> blocks;
  blocks.reserve(grouped.size());
  for (const auto& item : grouped) {
    blocks.push_back(&item.second);
  }

  BootstrapResult result;
  result.replicates = options.bootstrap_replicates;
  result.observed_difference = robust_fractional_resolution(selected) -
                               robust_fractional_resolution(baseline);
  std::mt19937 generator(options.random_seed);
  std::uniform_int_distribution<std::size_t> choose(0U, blocks.size() - 1U);
  std::vector<double> differences;
  differences.reserve(static_cast<std::size_t>(options.bootstrap_replicates));
  std::vector<double> baseline_sample;
  std::vector<double> selected_sample;
  baseline_sample.reserve(events.size() + 1000U);
  selected_sample.reserve(events.size() + 1000U);
  for (int replicate = 0; replicate < options.bootstrap_replicates;
       ++replicate) {
    baseline_sample.clear();
    selected_sample.clear();
    for (std::size_t draw = 0U; draw < blocks.size(); ++draw) {
      const auto& indices = *blocks[choose(generator)];
      for (const std::size_t index : indices) {
        baseline_sample.push_back(baseline[index]);
        selected_sample.push_back(selected[index]);
      }
    }
    differences.push_back(
        robust_fractional_resolution(selected_sample) -
        robust_fractional_resolution(baseline_sample));
  }
  result.lower = quantile(differences, 0.025);
  result.upper = quantile(differences, 0.975);
  return result;
}

std::vector<TimeBlockPoint> make_time_blocks(
    const Options& options,
    const std::vector<EventVector>& events,
    const std::vector<double>& baseline,
    const std::vector<double>& selected) {
  if (events.size() != baseline.size() || events.size() != selected.size()) {
    throw std::runtime_error("time-block inputs are not event-aligned");
  }
  struct BlockValues {
    std::vector<double> baseline;
    std::vector<double> selected;
  };
  std::map<std::int64_t, BlockValues> grouped;
  for (std::size_t event = 0U; event < events.size(); ++event) {
    const std::int64_t block = optimization::macroblock_id(
        events[event].trigger_id, options.macroblock_width);
    grouped[block].baseline.push_back(baseline[event]);
    grouped[block].selected.push_back(selected[event]);
  }
  std::vector<TimeBlockPoint> result;
  result.reserve(grouped.size());
  for (const auto& item : grouped) {
    TimeBlockPoint point;
    point.block = item.first;
    point.events = item.second.baseline.size();
    point.baseline_mean = mean_and_rms(item.second.baseline).first;
    point.selected_mean = mean_and_rms(item.second.selected).first;
    point.baseline_robust_resolution =
        robust_fractional_resolution(item.second.baseline);
    point.selected_robust_resolution =
        robust_fractional_resolution(item.second.selected);
    result.push_back(point);
  }
  return result;
}

std::string crystal_list_for_csv(const CandidateDefinition& definition) {
  if (definition.kind == CandidateKind::adaptive_three_by_three ||
      definition.kind == CandidateKind::topological_grow ||
      definition.kind == CandidateKind::position_directed_outer) {
    return "event-dependent";
  }
  return cluster_diagnostics_app::crystal_list_string(
      mask_crystals(definition.mask));
}

void write_crystal_noise_csv(
    const Options& options,
    const std::array<CrystalNoise, optimization::kCrystalCount>& noise,
    const CalibrationModel& calibration) {
  std::ofstream output(
      join_path({options.audit.output, "crystal_noise.csv"}));
  if (!output) {
    throw std::runtime_error("cannot create crystal_noise.csv");
  }
  output << "crystal,available,enabled_channels,missing_channel_correction,"
            "development_entries,pedestal_mean,pedestal_rms,robust_sigma\n";
  output << std::setprecision(12);
  for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
       ++crystal) {
    output << crystal << ',' << noise[crystal].available << ','
           << calibration.enabled_per_crystal[crystal] << ','
           << calibration.correction_per_crystal[crystal] << ','
           << noise[crystal].entries << ',' << noise[crystal].mean << ','
           << noise[crystal].rms << ',' << noise[crystal].robust_sigma
           << '\n';
  }
}

void write_candidate_csv(const Options& options,
                         const std::vector<CandidateEvaluation>& evaluations,
                         const std::size_t selected_index,
                         const std::size_t recommended_index) {
  std::ofstream output(
      join_path({options.audit.output, "candidate_results.csv"}));
  if (!output) {
    throw std::runtime_error("cannot create candidate_results.csv");
  }
  output
      << "index,key,label,family,crystals,parameter_crystal,parameter,"
         "direction_pool,direction_radius,direction_z_threshold,direction_weight,"
         "direction_origin_x,direction_origin_y,selectable,"
         "selected_after_validation,recommended_after_lockbox,pedestal_bias,"
         "relative_containment";
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    output << ',' << split_name(split) << "_events,"
           << split_name(split) << "_fit_performance,"
           << split_name(split) << "_mean,"
           << split_name(split) << "_sigma,"
           << split_name(split) << "_sigma_over_mean,"
           << split_name(split) << "_robust_r68_over_median,"
           << split_name(split) << "_mean_cluster_size,"
           << split_name(split) << "_pedestal_mean,"
           << split_name(split) << "_pedestal_rms";
  }
  output << '\n' << std::setprecision(12);
  for (std::size_t index = 0U; index < evaluations.size(); ++index) {
    const CandidateEvaluation& candidate = evaluations[index];
    output << index << ',' << candidate.definition.key << ','
           << candidate.definition.label << ',' << candidate.definition.family
           << ',' << crystal_list_for_csv(candidate.definition) << ','
           << candidate.definition.parameter_crystal << ','
           << candidate.definition.parameter << ','
           << direction_pool_name(candidate.definition.direction_pool) << ','
           << candidate.definition.direction_radius << ','
           << candidate.definition.direction_z_threshold << ','
           << candidate.definition.direction_weight << ','
           << candidate.definition.direction_origin.x << ','
           << candidate.definition.direction_origin.y << ','
           << candidate.definition.selectable << ','
           << (index == selected_index) << ','
           << (index == recommended_index) << ','
           << candidate.pedestal_bias << ','
           << candidate.relative_containment;
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      output << ',' << candidate.signal_values[split].size() << ','
             << fit_performance_label(candidate.fits[split]) << ','
             << candidate.fits[split].mean << ','
             << candidate.fits[split].sigma << ','
             << candidate.resolution[split] << ','
             << candidate.robust_resolution[split] << ','
             << candidate.mean_cluster_size[split] << ','
             << candidate.pedestal_mean[split] << ','
             << candidate.pedestal_rms[split];
    }
    output << '\n';
  }
}

void write_time_csv(const Options& options,
                    const std::vector<TimeBlockPoint>& points) {
  std::ofstream output(
      join_path({options.audit.output, "lockbox_time_stability.csv"}));
  if (!output) {
    throw std::runtime_error("cannot create lockbox_time_stability.csv");
  }
  output << "macroblock,events,baseline_mean,selected_mean,"
            "baseline_robust_resolution,selected_robust_resolution\n";
  output << std::setprecision(12);
  for (const TimeBlockPoint& point : points) {
    output << point.block << ',' << point.events << ','
           << point.baseline_mean << ',' << point.selected_mean << ','
           << point.baseline_robust_resolution << ','
           << point.selected_robust_resolution << '\n';
  }
}

void write_event_policy(const Options& options,
                        const SplitEvents& signal,
                        const SplitEvents& pedestal) {
  std::ofstream output(join_path({options.audit.output, "event_policy.csv"}));
  if (!output) {
    throw std::runtime_error("cannot create event_policy.csv");
  }
  output << "sample,split,run,macroblock_width,selected_events\n";
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    output << "signal," << split_name(split) << ','
           << options.audit.signal_run << ',' << options.macroblock_width
           << ',' << signal[split].size() << '\n';
    output << "pedestal," << split_name(split) << ','
           << options.audit.pedestal_run << ',' << options.macroblock_width
           << ',' << pedestal[split].size() << '\n';
  }
}

void write_summary(const Options& options,
                   const SplitEvents& signal,
                   const SplitEvents& pedestal,
                   const std::vector<CandidateEvaluation>& evaluations,
                   const std::size_t baseline_index,
                   const std::size_t selected_index,
                   const std::size_t recommended_index,
                   const BootstrapResult& bootstrap) {
  std::ofstream output(join_path({options.audit.output, "summary.txt"}));
  if (!output) {
    throw std::runtime_error("cannot create summary.txt");
  }
  const CandidateEvaluation& baseline = evaluations[baseline_index];
  const CandidateEvaluation& selected = evaluations[selected_index];
  const CandidateEvaluation& recommended = evaluations[recommended_index];
  output << std::setprecision(8)
         << "Timestamp-reassociated cluster optimization\n"
         << "Signal run: " << options.audit.signal_run << "\n"
         << "Pedestal run: " << options.audit.pedestal_run << "\n"
         << "Channel policy: " << options.audit.channel_policy << "\n"
         << "Macroblock split: 60% development / 20% validation / 20% lockbox, "
         << options.macroblock_width << " trigger IDs per block\n"
         << "Signal events (development/validation/lockbox): "
         << signal[0].size() << '/' << signal[1].size() << '/'
         << signal[2].size() << "\n"
         << "Pedestal events (development/validation/lockbox): "
         << pedestal[0].size() << '/' << pedestal[1].size() << '/'
         << pedestal[2].size() << "\n"
         << "Candidates tested: " << evaluations.size() << "\n\n"
         << "One candidate was tuned on development data and had to improve "
            "validation before its key was frozen. The lockbox was fitted only "
            "after that freeze.\n"
         << "Stable valid fits are rankable; provisional chi2 warnings remain "
            "reported and do not by themselves remove a high-statistics fit.\n"
         << "Because earlier exploratory Run 411 studies already inspected these "
            "events, this lockbox is procedural; confirm on an independent run.\n"
         << "Baseline: " << baseline.definition.key << "\n"
         << "  validation Gaussian resolution: "
         << 100.0 * baseline.resolution[1] << "%\n"
         << "  lockbox Gaussian resolution: "
         << 100.0 * baseline.resolution[2] << "%\n"
         << "Development-tuned, validation-confirmed candidate: "
         << selected.definition.key
         << " (" << selected.definition.label << ")\n"
         << "  relative development peak containment vs 3x3: "
         << 100.0 * selected.relative_containment << "%\n"
         << "  validation Gaussian resolution: "
         << 100.0 * selected.resolution[1] << "%\n"
         << "  lockbox Gaussian resolution: "
         << 100.0 * selected.resolution[2] << "%\n"
         << "  lockbox robust R68/median: "
         << 100.0 * selected.robust_resolution[2] << "%\n"
         << "  held-out pedestal mean/RMS after development bias subtraction: "
         << selected.pedestal_mean[2] << " / "
         << selected.pedestal_rms[2] << "\n"
         << "Paired lockbox bootstrap (selected - baseline robust resolution): "
         << 100.0 * bootstrap.observed_difference << " percentage points, 95% CI ["
         << 100.0 * bootstrap.lower << ", " << 100.0 * bootstrap.upper
         << "] from " << bootstrap.replicates << " replicates\n\n"
         << "Recommended cluster after the frozen lockbox check: "
         << recommended.definition.key << " (" << recommended.definition.label
         << ")\n";
  if (recommended_index == baseline_index && selected_index != baseline_index) {
    output << "The frozen candidate did not pass all lockbox confirmation checks "
              "(Gaussian and robust improvement, negative 95% bootstrap bound, "
              "and at least 0.05 percentage-point Gaussian improvement).\n";
  } else if (recommended_index == selected_index &&
             selected_index != baseline_index) {
    output << "The development-tuned, validation-confirmed candidate improved "
              "the procedural lockbox "
              "in both Gaussian and robust resolution, with a paired-bootstrap "
              "95% interval below zero.\n";
  } else {
    output << "No development-tuned candidate passed validation.\n";
  }
}

void write_directed_summary(
    const Options& options,
    const std::vector<CandidateEvaluation>& evaluations,
    const std::size_t baseline_index,
    const std::size_t directed_index,
    const bool validation_confirmed,
    const BootstrapResult& bootstrap) {
  std::ofstream output(
      join_path({options.audit.output, "directed_cluster_summary.txt"}));
  if (!output) {
    throw std::runtime_error("cannot create directed_cluster_summary.txt");
  }
  const CandidateEvaluation& baseline = evaluations[baseline_index];
  const CandidateEvaluation& directed = evaluations[directed_index];
  const optimization::CrystalMask directed_pool =
      direction_pool_mask(directed.definition.direction_pool);
  std::array<double, kSplitCount> pedestal_add_fraction{};
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
         ++crystal) {
      if (directed_pool.test(crystal)) {
        pedestal_add_fraction[split] +=
            directed.pedestal_inclusion[split][crystal];
      }
    }
  }
  std::size_t configurations = 0U;
  for (const CandidateEvaluation& candidate : evaluations) {
    configurations += candidate.definition.family == "directed_outer" ? 1U : 0U;
  }
  output << std::setprecision(9)
         << "Event-by-event position-directed outer-crystal trial\n"
         << "The full calibrated 3x3 is always included. Its pedestal-centered "
            "log-weighted COG (w0=4) defines a ray from a development-frozen "
            "origin. The nearest allowed outer crystal is then conditionally "
            "added.\n"
         << "Direction uses no outer-crystal information. Missing target cells "
            "are not replaced. Added signals are pedestal-centered per crystal, "
            "and the residual algorithm bias is measured with Run "
         << options.audit.pedestal_run << ".\n"
         << "Configurations tested: " << configurations
         << " (cardinal4 primary and compass8 control)\n"
         << "Frozen direction origin (x,y): "
         << directed.definition.direction_origin.x << ", "
         << directed.definition.direction_origin.y << "\n\n"
         << "Development-tuned directed candidate: "
         << directed.definition.key << "\n"
         << "  pool: " << direction_pool_name(directed.definition.direction_pool)
         << "\n"
         << "  minimum COG displacement: "
         << directed.definition.direction_radius << " crystal pitch\n"
         << "  outer significance gate: "
         << direction_z_label(directed.definition.direction_z_threshold) << "\n"
         << "  outer weight: " << directed.definition.direction_weight << "\n"
         << "  passed the frozen validation criterion: "
         << (validation_confirmed ? "yes" : "no") << "\n"
         << "  development Gaussian resolution: "
         << 100.0 * directed.resolution[0] << "% (3x3: "
         << 100.0 * baseline.resolution[0] << "%)\n"
         << "  validation Gaussian resolution: "
         << 100.0 * directed.resolution[1] << "% (3x3: "
         << 100.0 * baseline.resolution[1] << "%)\n"
         << "  procedural lockbox Gaussian resolution: "
         << 100.0 * directed.resolution[2] << "% (3x3: "
         << 100.0 * baseline.resolution[2] << "%)\n"
         << "  lockbox robust R68/median: "
         << 100.0 * directed.robust_resolution[2] << "% (3x3: "
         << 100.0 * baseline.robust_resolution[2] << "%)\n"
         << "  relative development peak containment: "
         << 100.0 * directed.relative_containment << "%\n"
         << "  signal outer-add fraction dev/validation/lockbox: "
         << directed.mean_cluster_size[0] - 9.0 << " / "
         << directed.mean_cluster_size[1] - 9.0 << " / "
         << directed.mean_cluster_size[2] - 9.0 << "\n"
         << "  Run 430 outer-add fraction dev/validation/lockbox: "
         << pedestal_add_fraction[0] << " / " << pedestal_add_fraction[1]
         << " / " << pedestal_add_fraction[2] << "\n"
         << "  development Run 430 algorithm bias: "
         << directed.pedestal_bias << " signal units\n"
         << "Paired procedural-lockbox robust difference (directed - 3x3): "
         << 100.0 * bootstrap.observed_difference
         << " percentage points, 95% CI [" << 100.0 * bootstrap.lower << ", "
         << 100.0 * bootstrap.upper << "]\n";
}

struct DirectionSectorAccumulator {
  std::size_t targeted = 0U;
  std::size_t added = 0U;
  double residual_sum = 0.0;
  double increment_sum = 0.0;
  double increment_square_sum = 0.0;
};

void write_directed_event_controls(
    const Options& options,
    const SplitEvents& signal,
    const SplitEvents& pedestal,
    const CandidateEvaluation& baseline,
    const CandidateEvaluation& directed,
    const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma,
    const optimization::CrystalMask& available,
    const std::array<int, optimization::kNeighborCount>& neighbors) {
  std::ofstream events_output(
      join_path({options.audit.output, "directed_event_controls.csv"}));
  std::ofstream sector_output(
      join_path({options.audit.output, "directed_sector_summary.csv"}));
  if (!events_output || !sector_output) {
    throw std::runtime_error("cannot create directed control CSV files");
  }
  events_output
      << "sample,split,run,trigger_id,cog_x,cog_y,cog_displacement,"
         "projection_x,projection_y,target_outer_crystal,outer_significance,"
         "outer_added,baseline_signal,directed_signal,outer_increment\n";
  events_output << std::setprecision(12);

  using SectorArray =
      std::array<DirectionSectorAccumulator, optimization::kCrystalCount>;
  std::array<std::array<SectorArray, kSplitCount>, 2> sectors{};
  const auto process = [&](const std::size_t sample_index,
                           const char* sample_name,
                           const int run_number,
                           const SplitEvents& samples) {
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      for (const EventVector& event : samples[split]) {
        const optimization::ClusterResult baseline_cluster = evaluate_cluster(
            baseline.definition, event.signal, pedestal_mean, pedestal_sigma,
            available, options.audit.central_crystal, neighbors);
        const optimization::PositionDirectedClusterResult result =
            evaluate_directed_cluster(
                directed.definition, event.signal, pedestal_mean,
                pedestal_sigma, available, options.audit.central_crystal,
                neighbors);
        const double baseline_value =
            baseline_cluster.signal - baseline.pedestal_bias;
        const double directed_value =
            result.cluster.signal - directed.pedestal_bias;
        const double increment =
            result.cluster.signal - baseline_cluster.signal;
        events_output
            << sample_name << ',' << split_name(split) << ',' << run_number
            << ',' << event.trigger_id << ',' << result.cog.position.x << ','
            << result.cog.position.y << ',' << result.cog_displacement << ','
            << result.projection.position.x << ','
            << result.projection.position.y << ',' << result.outer_crystal
            << ',' << result.outer_significance << ',' << result.outer_added
            << ',' << baseline_value << ',' << directed_value << ','
            << increment << '\n';
        if (result.outer_crystal < 0) {
          continue;
        }
        DirectionSectorAccumulator& sector =
            sectors[sample_index][split]
                   [static_cast<std::size_t>(result.outer_crystal)];
        ++sector.targeted;
        const std::size_t outer =
            static_cast<std::size_t>(result.outer_crystal);
        sector.residual_sum += event.signal[outer] - pedestal_mean[outer];
        if (result.outer_added) {
          ++sector.added;
        }
        sector.increment_sum += increment;
        sector.increment_square_sum += increment * increment;
      }
    }
  };
  process(0U, "signal", options.audit.signal_run, signal);
  process(1U, "pedestal", options.audit.pedestal_run, pedestal);

  sector_output
      << "sample,split,outer_crystal,targeted_events,added_events,add_fraction,"
         "mean_outer_residual,mean_cluster_increment,rms_cluster_increment\n";
  sector_output << std::setprecision(12);
  for (std::size_t sample = 0U; sample < sectors.size(); ++sample) {
    for (std::size_t split = 0U; split < kSplitCount; ++split) {
      for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
           ++crystal) {
        const DirectionSectorAccumulator& sector =
            sectors[sample][split][crystal];
        if (sector.targeted == 0U) {
          continue;
        }
        const double count = static_cast<double>(sector.targeted);
        const double increment_mean = sector.increment_sum / count;
        const double increment_variance = std::max(
            0.0, sector.increment_square_sum / count -
                     increment_mean * increment_mean);
        sector_output
            << (sample == 0U ? "signal" : "pedestal") << ','
            << split_name(split) << ',' << crystal << ',' << sector.targeted
            << ',' << sector.added << ','
            << static_cast<double>(sector.added) / count << ','
            << sector.residual_sum / count << ',' << increment_mean << ','
            << std::sqrt(increment_variance) << '\n';
      }
    }
  }
}

void write_root_trees(
    TFile& output,
    const Options& options,
    const std::vector<CandidateEvaluation>& evaluations,
    const std::array<CrystalNoise, optimization::kCrystalCount>& noise,
    const SplitEvents& signal,
    const CandidateEvaluation& baseline,
    const CandidateEvaluation& selected,
    const CandidateEvaluation& directed,
    const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma,
    const optimization::CrystalMask& available,
    const std::array<int, optimization::kNeighborCount>& neighbors) {
  output.cd();
  TTree candidates("candidates", "Cluster candidate fit results");
  std::string key;
  std::string family;
  int index = 0;
  int selected_after_validation = 0;
  double parameter = 0.0;
  double direction_radius = 0.0;
  double direction_z_threshold = 0.0;
  double direction_weight = 0.0;
  std::string direction_pool;
  double direction_origin_x = 0.0;
  double direction_origin_y = 0.0;
  double containment = 0.0;
  double pedestal_bias = 0.0;
  std::array<double, kSplitCount> resolution{};
  std::array<double, kSplitCount> robust_resolution{};
  std::array<double, kSplitCount> pedestal_rms{};
  candidates.Branch("index", &index);
  candidates.Branch("key", &key);
  candidates.Branch("family", &family);
  candidates.Branch("parameter", &parameter);
  candidates.Branch("direction_radius", &direction_radius);
  candidates.Branch("direction_z_threshold", &direction_z_threshold);
  candidates.Branch("direction_weight", &direction_weight);
  candidates.Branch("direction_pool", &direction_pool);
  candidates.Branch("direction_origin_x", &direction_origin_x);
  candidates.Branch("direction_origin_y", &direction_origin_y);
  candidates.Branch("relative_containment", &containment);
  candidates.Branch("pedestal_bias", &pedestal_bias);
  candidates.Branch("resolution", resolution.data(), "resolution[3]/D");
  candidates.Branch("robust_resolution", robust_resolution.data(),
                    "robust_resolution[3]/D");
  candidates.Branch("pedestal_rms", pedestal_rms.data(),
                    "pedestal_rms[3]/D");
  candidates.Branch("selected_after_validation", &selected_after_validation);
  for (std::size_t candidate = 0U; candidate < evaluations.size();
       ++candidate) {
    const CandidateEvaluation& evaluation = evaluations[candidate];
    index = static_cast<int>(candidate);
    key = evaluation.definition.key;
    family = evaluation.definition.family;
    parameter = evaluation.definition.parameter;
    direction_radius = evaluation.definition.direction_radius;
    direction_z_threshold =
        evaluation.definition.direction_z_threshold;
    direction_weight = evaluation.definition.direction_weight;
    direction_pool =
        direction_pool_name(evaluation.definition.direction_pool);
    direction_origin_x = evaluation.definition.direction_origin.x;
    direction_origin_y = evaluation.definition.direction_origin.y;
    containment = evaluation.relative_containment;
    pedestal_bias = evaluation.pedestal_bias;
    resolution = evaluation.resolution;
    robust_resolution = evaluation.robust_resolution;
    pedestal_rms = evaluation.pedestal_rms;
    selected_after_validation =
        evaluation.definition.key == selected.definition.key;
    candidates.Fill();
  }
  candidates.Write();

  TTree noise_tree("crystal_noise", "Run 430 development crystal noise");
  int crystal = 0;
  int available_value = 0;
  double mean = 0.0;
  double rms = 0.0;
  double robust_sigma = 0.0;
  noise_tree.Branch("crystal", &crystal);
  noise_tree.Branch("available", &available_value);
  noise_tree.Branch("mean", &mean);
  noise_tree.Branch("rms", &rms);
  noise_tree.Branch("robust_sigma", &robust_sigma);
  for (crystal = 0; crystal < static_cast<int>(optimization::kCrystalCount);
       ++crystal) {
    const CrystalNoise& value = noise[static_cast<std::size_t>(crystal)];
    available_value = value.available;
    mean = value.mean;
    rms = value.rms;
    robust_sigma = value.robust_sigma;
    noise_tree.Fill();
  }
  noise_tree.Write();

  TTree events("signal_events", "Reassociated signal event cluster controls");
  long long trigger_id = 0;
  int split = 0;
  double baseline_signal = 0.0;
  double selected_signal = 0.0;
  int selected_size = 0;
  double directed_signal = 0.0;
  int directed_outer_crystal = -1;
  double directed_outer_significance =
      std::numeric_limits<double>::quiet_NaN();
  int directed_outer_added = 0;
  double directed_cog_displacement =
      std::numeric_limits<double>::quiet_NaN();
  double cog_x = std::numeric_limits<double>::quiet_NaN();
  double cog_y = std::numeric_limits<double>::quiet_NaN();
  events.Branch("trigger_id", &trigger_id);
  events.Branch("split", &split);
  events.Branch("baseline_signal", &baseline_signal);
  events.Branch("selected_signal", &selected_signal);
  events.Branch("selected_size", &selected_size);
  events.Branch("directed_signal", &directed_signal);
  events.Branch("directed_outer_crystal", &directed_outer_crystal);
  events.Branch("directed_outer_significance", &directed_outer_significance);
  events.Branch("directed_outer_added", &directed_outer_added);
  events.Branch("directed_cog_displacement", &directed_cog_displacement);
  events.Branch("cog_x", &cog_x);
  events.Branch("cog_y", &cog_y);
  for (std::size_t split_index_value = 0U; split_index_value < kSplitCount;
       ++split_index_value) {
    split = static_cast<int>(split_index_value);
    for (const EventVector& event : signal[split_index_value]) {
      trigger_id = event.trigger_id;
      const optimization::ClusterResult baseline_cluster = evaluate_cluster(
          baseline.definition, event.signal, pedestal_mean, pedestal_sigma,
          available, options.audit.central_crystal, neighbors);
      const optimization::ClusterResult selected_cluster = evaluate_cluster(
          selected.definition, event.signal, pedestal_mean, pedestal_sigma,
          available, options.audit.central_crystal, neighbors);
      baseline_signal = baseline_cluster.signal - baseline.pedestal_bias;
      selected_signal = selected_cluster.signal - selected.pedestal_bias;
      selected_size = static_cast<int>(selected_cluster.crystal_count());
      const optimization::PositionDirectedClusterResult directed_cluster =
          evaluate_directed_cluster(
              directed.definition, event.signal, pedestal_mean,
              pedestal_sigma, available, options.audit.central_crystal,
              neighbors);
      directed_signal =
          directed_cluster.cluster.signal - directed.pedestal_bias;
      directed_outer_crystal = directed_cluster.outer_crystal;
      directed_outer_significance = directed_cluster.outer_significance;
      directed_outer_added = directed_cluster.outer_added;
      directed_cog_displacement = directed_cluster.cog_displacement;
      cog_x = directed_cluster.cog.valid
                  ? directed_cluster.cog.position.x
                  : std::numeric_limits<double>::quiet_NaN();
      cog_y = directed_cluster.cog.valid
                  ? directed_cluster.cog.position.y
                  : std::numeric_limits<double>::quiet_NaN();
      events.Fill();
    }
  }
  events.Write();
}

void draw_summary_page(TFile& output,
                       const Options& options,
                       const SplitEvents& signal,
                       const SplitEvents& pedestal,
                       const std::vector<CandidateEvaluation>& evaluations,
                       const std::size_t baseline_index,
                       const std::size_t selected_index,
                       const std::size_t recommended_index,
                       const BootstrapResult& bootstrap,
                       const std::size_t directed_index,
                       const bool directed_validation_confirmed,
                       const BootstrapResult& directed_bootstrap,
                       ReportWriter& report) {
  output.cd();
  const CandidateEvaluation& baseline = evaluations[baseline_index];
  const CandidateEvaluation& selected = evaluations[selected_index];
  const CandidateEvaluation& recommended = evaluations[recommended_index];
  const CandidateEvaluation& directed = evaluations[directed_index];
  TCanvas canvas("cluster_optimization_summary", "Cluster optimization summary",
                 1600, 1000);
  canvas.SetLeftMargin(0.05);
  TLatex text;
  text.SetNDC();
  text.SetTextSize(0.034);
  text.SetTextAlign(13);
  text.DrawLatex(0.06, 0.94,
                 ("Run " + std::to_string(options.audit.signal_run) +
                  " timestamp-reassociated cluster optimization")
                     .c_str());
  text.SetTextSize(0.024);
  std::vector<std::string> lines = {
      "Frozen channel policy: " + options.audit.channel_policy,
      "Blocked split: 60% development / 20% validation / 20% lockbox; width " +
          std::to_string(options.macroblock_width) + " trigger IDs",
      "Signal events dev/validation/lockbox: " +
          std::to_string(signal[0].size()) + " / " +
          std::to_string(signal[1].size()) + " / " +
          std::to_string(signal[2].size()),
      "Pedestal events dev/validation/lockbox: " +
          std::to_string(pedestal[0].size()) + " / " +
          std::to_string(pedestal[1].size()) + " / " +
          std::to_string(pedestal[2].size()),
      "Candidate families: fixed/weighted, adaptive/growing, and position-directed event-by-event outer addition",
      "Tune on development, require validation improvement, then freeze before lockbox.",
      "Stable valid fits are rankable; provisional chi2 warnings remain visible.",
      "Run 411 lockbox is procedural after prior exploratory inspection; confirm independently.",
      "",
      "Baseline full3x3: validation " +
          display_number(100.0 * baseline.resolution[1]) +
          "%, lockbox " + display_number(100.0 * baseline.resolution[2]) + "%",
      "Directed-family choice: " + directed.definition.key,
      "Directed validation/lockbox: " +
          display_number(100.0 * directed.resolution[1]) + "% / " +
          display_number(100.0 * directed.resolution[2]) +
          "%; outer-add fraction " +
          display_number(100.0 * (directed.mean_cluster_size[2] - 9.0)) + "%",
      "Directed validation criterion: " +
          std::string(directed_validation_confirmed ? "passed" : "failed") +
          "; lockbox robust #Delta 95% CI [" +
          display_number(100.0 * directed_bootstrap.lower) + ", " +
          display_number(100.0 * directed_bootstrap.upper) + "] pp",
      "Frozen candidate: " + selected.definition.key + " (" +
          selected.definition.label + ")",
      "Candidate: validation " + display_number(100.0 * selected.resolution[1]) +
          "%, lockbox " + display_number(100.0 * selected.resolution[2]) +
          "%, containment " +
          display_number(100.0 * selected.relative_containment) + "%",
      "Paired lockbox bootstrap robust difference: " +
          display_number(100.0 * bootstrap.observed_difference) +
          " pp; 95% CI [" + display_number(100.0 * bootstrap.lower) + ", " +
          display_number(100.0 * bootstrap.upper) + "] pp",
      "",
      "Recommendation after lockbox: " + recommended.definition.key + " (" +
          recommended.definition.label + ")"};
  double y = 0.87;
  for (const std::string& line : lines) {
    text.DrawLatex(0.07, y, line.c_str());
    y -= 0.044;
  }
  report.save(canvas,
              join_path({options.audit.output, "plots", "summary.png"}));
}

void draw_fit_comparison(TFile& output,
                         const Options& options,
                         const CandidateEvaluation& baseline,
                         const CandidateEvaluation& selected,
                         ReportWriter& report) {
  output.cd();
  TCanvas canvas("cluster_fit_comparison", "Cluster fit comparison", 1900,
                 1150);
  canvas.Divide(3, 2, 0.005, 0.005);
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    cluster_diagnostics_app::draw_fit_panel(
        static_cast<int>(split + 1U),
        "baseline_" + std::string(split_name(split)),
        "Full 3x3 baseline - " + std::string(split_name(split)) +
            ";calibrated signal;events",
        baseline.signal_values[split], baseline.fits[split]);
    cluster_diagnostics_app::draw_fit_panel(
        static_cast<int>(split + 4U),
        "selected_" + std::string(split_name(split)),
        selected.definition.label + " - " + std::string(split_name(split)) +
            ";calibrated signal;events",
        selected.signal_values[split], selected.fits[split]);
  }
  report.save(canvas,
              join_path({options.audit.output, "plots", "fit_comparison.png"}));
}

void draw_scan_summary(TFile& output,
                       const Options& options,
                       const std::vector<CandidateEvaluation>& evaluations,
                       const std::size_t baseline_index,
                       const std::size_t selected_index,
                       ReportWriter& report) {
  output.cd();
  TCanvas canvas("candidate_scan_summary", "Candidate scan summary", 1800,
                 1050);
  canvas.Divide(2, 2, 0.008, 0.008);
  const double baseline_validation = evaluations[baseline_index].resolution[1];

  canvas.cd(1);
  gPad->SetGrid();
  TGraph validation;
  validation.SetName("validation_resolution_by_candidate");
  validation.SetTitle(
      "Validation confirmation (lockbox not used);candidate index;#sigma/#mu [%]");
  TGraph selected_graph;
  selected_graph.SetName("validation_selected_candidate");
  for (std::size_t index = 0U; index < evaluations.size(); ++index) {
    if (!std::isfinite(evaluations[index].resolution[1])) {
      continue;
    }
    validation.SetPoint(validation.GetN(), static_cast<double>(index),
                        100.0 * evaluations[index].resolution[1]);
  }
  selected_graph.SetPoint(0, static_cast<double>(selected_index),
                          100.0 * evaluations[selected_index].resolution[1]);
  validation.SetMarkerStyle(20);
  validation.SetMarkerSize(0.75);
  validation.SetMarkerColor(kAzure + 2);
  validation.Draw("AP");
  selected_graph.SetMarkerStyle(29);
  selected_graph.SetMarkerSize(2.0);
  selected_graph.SetMarkerColor(kRed + 1);
  selected_graph.Draw("P same");
  TLine validation_line(0.0, 100.0 * baseline_validation,
                        static_cast<double>(evaluations.size() - 1U),
                        100.0 * baseline_validation);
  validation_line.SetLineStyle(2);
  validation_line.DrawClone();

  canvas.cd(2);
  gPad->SetGrid();
  TGraph lockbox;
  lockbox.SetName("lockbox_resolution_by_candidate");
  lockbox.SetTitle(
      "Post-selection lockbox diagnostics;candidate index;#sigma/#mu [%]");
  for (std::size_t index = 0U; index < evaluations.size(); ++index) {
    if (std::isfinite(evaluations[index].resolution[2])) {
      lockbox.SetPoint(lockbox.GetN(), static_cast<double>(index),
                       100.0 * evaluations[index].resolution[2]);
    }
  }
  lockbox.SetMarkerStyle(24);
  lockbox.SetMarkerSize(0.75);
  lockbox.SetMarkerColor(kGreen + 2);
  lockbox.Draw("AP");
  TGraph selected_lockbox;
  selected_lockbox.SetPoint(
      0, static_cast<double>(selected_index),
      100.0 * evaluations[selected_index].resolution[2]);
  selected_lockbox.SetMarkerStyle(29);
  selected_lockbox.SetMarkerSize(2.0);
  selected_lockbox.SetMarkerColor(kRed + 1);
  selected_lockbox.Draw("P same");

  canvas.cd(3);
  gPad->SetGrid();
  TGraph containment;
  containment.SetName("validation_resolution_vs_containment");
  containment.SetTitle(
      "Resolution-containment tradeoff;development peak / 3x3 peak [%];validation #sigma/#mu [%]");
  for (const CandidateEvaluation& candidate : evaluations) {
    if (candidate.definition.selectable &&
        std::isfinite(candidate.relative_containment) &&
        std::isfinite(candidate.resolution[1])) {
      containment.SetPoint(containment.GetN(),
                           100.0 * candidate.relative_containment,
                           100.0 * candidate.resolution[1]);
    }
  }
  containment.SetMarkerStyle(20);
  containment.SetMarkerColor(kViolet + 1);
  containment.Draw("AP");

  canvas.cd(4);
  gPad->SetGrid();
  TGraph noise_tradeoff;
  noise_tradeoff.SetName("validation_resolution_vs_pedestal_rms");
  noise_tradeoff.SetTitle(
      "Resolution-noise tradeoff;held-out Run 430 RMS;validation #sigma/#mu [%]");
  for (const CandidateEvaluation& candidate : evaluations) {
    if (candidate.definition.selectable &&
        std::isfinite(candidate.pedestal_rms[2]) &&
        std::isfinite(candidate.resolution[1])) {
      noise_tradeoff.SetPoint(noise_tradeoff.GetN(),
                              candidate.pedestal_rms[2],
                              100.0 * candidate.resolution[1]);
    }
  }
  noise_tradeoff.SetMarkerStyle(21);
  noise_tradeoff.SetMarkerColor(kOrange + 7);
  noise_tradeoff.Draw("AP");
  TLatex label;
  label.SetNDC();
  label.SetTextSize(0.035);
  label.DrawLatex(0.15, 0.86,
                  ("Selected index " + std::to_string(selected_index) +
                   ": " + evaluations[selected_index].definition.key)
                      .c_str());
  report.save(canvas,
              join_path({options.audit.output, "plots", "candidate_scan.png"}));
}

TGraph make_family_graph(const std::vector<CandidateEvaluation>& evaluations,
                         const std::string& family,
                         const std::size_t split,
                         const bool cluster_size) {
  TGraph result;
  for (const CandidateEvaluation& candidate : evaluations) {
    if (candidate.definition.family != family) {
      continue;
    }
    const double y = cluster_size
                         ? candidate.mean_cluster_size[split]
                         : 100.0 * candidate.resolution[split];
    if (std::isfinite(candidate.definition.parameter) && std::isfinite(y)) {
      result.SetPoint(result.GetN(), candidate.definition.parameter, y);
    }
  }
  return result;
}

void draw_adaptive_summary(
    TFile& output,
    const Options& options,
    const std::vector<CandidateEvaluation>& evaluations,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("adaptive_cluster_summary", "Adaptive cluster summary", 1800,
                 1050);
  canvas.Divide(2, 2, 0.008, 0.008);
  const std::array<std::string, 2> families = {{"adaptive3x3", "grow5x5"}};
  const std::array<std::string, 2> titles = {{"Adaptive 3x3", "Connected 5x5 growth"}};
  std::array<TGraph, 2> validation_graphs;
  std::array<TGraph, 2> lockbox_graphs;
  std::array<TGraph, 2> size_graphs;
  for (std::size_t family_index = 0U; family_index < families.size();
       ++family_index) {
    canvas.cd(static_cast<int>(family_index + 1U));
    gPad->SetGrid();
    TGraph& validation = validation_graphs[family_index];
    TGraph& lockbox = lockbox_graphs[family_index];
    validation =
        make_family_graph(evaluations, families[family_index], 1U, false);
    lockbox =
        make_family_graph(evaluations, families[family_index], 2U, false);
    validation.SetTitle((titles[family_index] +
                         ";Run 430 significance threshold z;#sigma/#mu [%]")
                            .c_str());
    validation.SetMarkerStyle(20);
    validation.SetLineColor(kBlue + 1);
    validation.SetMarkerColor(kBlue + 1);
    double validation_x_min = 0.0;
    double validation_y_min = 0.0;
    double validation_x_max = 0.0;
    double validation_y_max = 0.0;
    double lockbox_x_min = 0.0;
    double lockbox_y_min = 0.0;
    double lockbox_x_max = 0.0;
    double lockbox_y_max = 0.0;
    validation.ComputeRange(validation_x_min, validation_y_min,
                            validation_x_max, validation_y_max);
    lockbox.ComputeRange(lockbox_x_min, lockbox_y_min,
                         lockbox_x_max, lockbox_y_max);
    const double combined_min = std::min(validation_y_min, lockbox_y_min);
    const double combined_max = std::max(validation_y_max, lockbox_y_max);
    const double combined_span = std::max(0.05, combined_max - combined_min);
    validation.SetMinimum(combined_min - 0.08 * combined_span);
    validation.SetMaximum(combined_max + 0.12 * combined_span);
    validation.Draw("APL");
    lockbox.SetMarkerStyle(24);
    lockbox.SetLineStyle(2);
    lockbox.SetLineColor(kRed + 1);
    lockbox.SetMarkerColor(kRed + 1);
    lockbox.Draw("PL same");
    TLegend legend(0.62, 0.74, 0.90, 0.90);
    legend.AddEntry(&validation, "validation", "lp");
    legend.AddEntry(&lockbox, "lockbox (post-selection)", "lp");
    legend.DrawClone();

    canvas.cd(static_cast<int>(family_index + 3U));
    gPad->SetGrid();
    TGraph& size = size_graphs[family_index];
    size = make_family_graph(evaluations, families[family_index], 2U, true);
    size.SetTitle((titles[family_index] +
                   ";Run 430 significance threshold z;mean included crystals (signal lockbox)")
                      .c_str());
    size.SetMarkerStyle(21);
    size.SetMarkerColor(kGreen + 2);
    size.SetLineColor(kGreen + 2);
    size.Draw("APL");
  }
  report.save(canvas,
              join_path({options.audit.output, "plots", "adaptive_scan.png"}));
}

const CandidateEvaluation* find_directed_point(
    const std::vector<CandidateEvaluation>& evaluations,
    const DirectionPool pool,
    const double radius,
    const double threshold,
    const double weight) {
  const double tolerance = 1.0e-10;
  for (const CandidateEvaluation& candidate : evaluations) {
    const CandidateDefinition& definition = candidate.definition;
    if (definition.family == "directed_outer" &&
        definition.direction_pool == pool &&
        std::abs(definition.direction_radius - radius) < tolerance &&
        std::abs(definition.direction_z_threshold - threshold) < tolerance &&
        std::abs(definition.direction_weight - weight) < tolerance) {
      return &candidate;
    }
  }
  return nullptr;
}

void draw_directed_scan(
    TFile& output,
    const Options& options,
    const std::vector<CandidateEvaluation>& evaluations,
    const CandidateEvaluation& baseline,
    const DirectionPool pool,
    ReportWriter& report) {
  output.cd();
  const int columns = static_cast<int>(options.direction_weights.size());
  if (columns <= 0) {
    return;
  }
  const std::string pool_name = direction_pool_name(pool);
  TCanvas canvas(("directed_" + pool_name + "_scan").c_str(),
                 ("Position-directed " + pool_name + " scan").c_str(),
                 std::max(1600, 580 * columns), 1100);
  canvas.Divide(columns, 2, 0.004, 0.006);
  std::vector<std::unique_ptr<TH2D>> maps;
  maps.reserve(static_cast<std::size_t>(2 * columns));
  for (int row = 0; row < 2; ++row) {
    const std::size_t split = static_cast<std::size_t>(row);
    for (int column = 0; column < columns; ++column) {
      const double weight =
          options.direction_weights[static_cast<std::size_t>(column)];
      const std::string name = "directed_" + pool_name + "_" +
                               split_name(split) + "_w" +
                               compact_number(weight);
      const std::string title =
          pool_name + " " + split_name(split) + ", outer weight " +
          display_number(weight) +
          ";minimum COG displacement;outer significance gate;#sigma/#mu [%]";
      maps.emplace_back(new TH2D(
          name.c_str(), title.c_str(),
          static_cast<int>(options.direction_radii.size()), 0.5,
          static_cast<double>(options.direction_radii.size()) + 0.5,
          static_cast<int>(options.direction_z_thresholds.size()), 0.5,
          static_cast<double>(options.direction_z_thresholds.size()) + 0.5));
      TH2D& map = *maps.back();
      map.SetStats(false);
      map.SetMarkerSize(0.95);
      for (std::size_t radius_index = 0U;
           radius_index < options.direction_radii.size(); ++radius_index) {
        map.GetXaxis()->SetBinLabel(
            static_cast<int>(radius_index + 1U),
            display_number(options.direction_radii[radius_index]).c_str());
      }
      for (std::size_t threshold_index = 0U;
           threshold_index < options.direction_z_thresholds.size();
           ++threshold_index) {
        map.GetYaxis()->SetBinLabel(
            static_cast<int>(threshold_index + 1U),
            direction_z_label(
                options.direction_z_thresholds[threshold_index]).c_str());
      }
      for (std::size_t radius_index = 0U;
           radius_index < options.direction_radii.size(); ++radius_index) {
        for (std::size_t threshold_index = 0U;
             threshold_index < options.direction_z_thresholds.size();
             ++threshold_index) {
          const CandidateEvaluation* candidate = find_directed_point(
              evaluations, pool, options.direction_radii[radius_index],
              options.direction_z_thresholds[threshold_index], weight);
          if (candidate != nullptr &&
              std::isfinite(candidate->resolution[split])) {
            map.SetBinContent(
                static_cast<int>(radius_index + 1U),
                static_cast<int>(threshold_index + 1U),
                100.0 * candidate->resolution[split]);
          }
        }
      }
      canvas.cd(row * columns + column + 1);
      gPad->SetRightMargin(0.17);
      gPad->SetLeftMargin(0.15);
      map.Draw("COLZ TEXT");
      TLatex label;
      label.SetNDC();
      label.SetTextSize(0.032);
      label.DrawLatex(
          0.16, 0.93,
          ("3x3 reference: " +
           display_number(100.0 * baseline.resolution[split]) + "%")
              .c_str());
    }
  }
  report.save(
      canvas,
      join_path({options.audit.output, "plots",
                 "directed_" + pool_name + "_scan.png"}));
}

void draw_directed_fit_comparison(
    TFile& output,
    const Options& options,
    const CandidateEvaluation& baseline,
    const CandidateEvaluation& directed,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("directed_fit_comparison", "Directed cluster fit comparison",
                 1900, 1150);
  canvas.Divide(3, 2, 0.005, 0.005);
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    cluster_diagnostics_app::draw_fit_panel(
        static_cast<int>(split + 1U),
        "directed_reference_" + std::string(split_name(split)),
        "Full 3x3 - " + std::string(split_name(split)) +
            ";calibrated signal;events",
        baseline.signal_values[split], baseline.fits[split]);
    cluster_diagnostics_app::draw_fit_panel(
        static_cast<int>(split + 4U),
        "directed_candidate_" + std::string(split_name(split)),
        directed.definition.label + " - " + std::string(split_name(split)) +
            ";calibrated signal;events",
        directed.signal_values[split], directed.fits[split]);
  }
  report.save(
      canvas,
      join_path({options.audit.output, "plots", "directed_fit_comparison.png"}));
}

TH2D make_map(const std::string& name,
              const std::string& title,
              const std::array<double, optimization::kCrystalCount>& values) {
  TH2D result(name.c_str(), title.c_str(), 5, -0.5, 4.5, 5, -0.5, 4.5);
  result.SetStats(false);
  result.GetXaxis()->SetTitle("crystal x");
  result.GetYaxis()->SetTitle("crystal y");
  for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
       ++crystal) {
    result.SetBinContent(static_cast<int>(crystal % 5U) + 1,
                         static_cast<int>(crystal / 5U) + 1,
                         values[crystal]);
  }
  return result;
}

void draw_directed_controls(
    TFile& output,
    const Options& options,
    const SplitEvents& signal,
    const SplitEvents& pedestal,
    const CandidateEvaluation& baseline,
    const CandidateEvaluation& directed,
    const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma,
    const optimization::CrystalMask& available,
    const std::array<int, optimization::kNeighborCount>& neighbors,
    ReportWriter& report) {
  output.cd();
  const double origin_x = directed.definition.direction_origin.x;
  const double origin_y = directed.definition.direction_origin.y;
  TH2D signal_cog(
      "directed_signal_inner_cog",
      "Run 411 lockbox: inner-3x3 COG;COG x;COG y;events", 60,
      origin_x - 0.8, origin_x + 0.8, 60, origin_y - 0.8,
      origin_y + 0.8);
  TH2D pedestal_cog(
      "directed_pedestal_inner_cog",
      "Run 430 lockbox: inner-3x3 COG;COG x;COG y;events", 60,
      origin_x - 0.8, origin_x + 0.8, 60, origin_y - 0.8,
      origin_y + 0.8);
  std::array<double, optimization::kCrystalCount> target_probability{};
  std::array<double, optimization::kCrystalCount> signal_add_probability{};
  std::array<double, optimization::kCrystalCount> pedestal_add_probability{};
  TProfile baseline_phi(
      "directed_baseline_response_vs_phi",
      "Peak response vs inner-COG direction;direction angle #phi;signal / fitted mean",
      16, -3.14159265358979323846, 3.14159265358979323846);
  TProfile directed_phi(
      "directed_candidate_response_vs_phi",
      "Peak response vs inner-COG direction;direction angle #phi;signal / fitted mean",
      16, -3.14159265358979323846, 3.14159265358979323846);

  for (const EventVector& event : signal[2]) {
    const optimization::ClusterResult baseline_cluster = evaluate_cluster(
        baseline.definition, event.signal, pedestal_mean, pedestal_sigma,
        available, options.audit.central_crystal, neighbors);
    const optimization::PositionDirectedClusterResult result =
        evaluate_directed_cluster(
            directed.definition, event.signal, pedestal_mean, pedestal_sigma,
            available, options.audit.central_crystal, neighbors);
    if (result.cog.valid) {
      signal_cog.Fill(result.cog.position.x, result.cog.position.y);
    }
    if (result.outer_crystal >= 0) {
      target_probability[static_cast<std::size_t>(result.outer_crystal)] += 1.0;
    }
    if (result.outer_added) {
      signal_add_probability[static_cast<std::size_t>(result.outer_crystal)] +=
          1.0;
    }
    const double baseline_value =
        baseline_cluster.signal - baseline.pedestal_bias;
    if (result.cog.valid && baseline.fits[2].valid &&
        std::abs(baseline_value - baseline.fits[2].mean) <=
            2.0 * baseline.fits[2].sigma &&
        baseline.fits[2].mean > 0.0 && directed.fits[2].mean > 0.0) {
      const double phi = std::atan2(result.cog.position.y - origin_y,
                                    result.cog.position.x - origin_x);
      baseline_phi.Fill(phi, baseline_value / baseline.fits[2].mean);
      directed_phi.Fill(
          phi, (result.cluster.signal - directed.pedestal_bias) /
                   directed.fits[2].mean);
    }
  }
  for (const EventVector& event : pedestal[2]) {
    const optimization::PositionDirectedClusterResult result =
        evaluate_directed_cluster(
            directed.definition, event.signal, pedestal_mean, pedestal_sigma,
            available, options.audit.central_crystal, neighbors);
    if (result.cog.valid) {
      pedestal_cog.Fill(result.cog.position.x, result.cog.position.y);
    }
    if (result.outer_added) {
      pedestal_add_probability[static_cast<std::size_t>(result.outer_crystal)] +=
          1.0;
    }
  }
  const double signal_count =
      std::max(1.0, static_cast<double>(signal[2].size()));
  const double pedestal_count =
      std::max(1.0, static_cast<double>(pedestal[2].size()));
  for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
       ++crystal) {
    target_probability[crystal] /= signal_count;
    signal_add_probability[crystal] /= signal_count;
    pedestal_add_probability[crystal] /= pedestal_count;
  }
  TH2D target_map = make_map(
      "directed_target_probability",
      "Run 411 lockbox: projected target before z gate;crystal x;crystal y;event fraction",
      target_probability);
  TH2D signal_add_map = make_map(
      "directed_signal_add_probability",
      "Run 411 lockbox: actual outer addition;crystal x;crystal y;event fraction",
      signal_add_probability);
  TH2D pedestal_add_map = make_map(
      "directed_pedestal_add_probability",
      "Run 430 lockbox: actual outer addition;crystal x;crystal y;event fraction",
      pedestal_add_probability);

  TCanvas canvas("directed_cluster_controls", "Directed cluster controls",
                 1900, 1200);
  canvas.Divide(3, 2, 0.006, 0.006);
  canvas.cd(1);
  gPad->SetRightMargin(0.15);
  signal_cog.Draw("COLZ");
  TMarker signal_origin(origin_x, origin_y, 29);
  signal_origin.SetMarkerColor(kRed + 1);
  signal_origin.SetMarkerSize(1.6);
  signal_origin.DrawClone();

  canvas.cd(2);
  gPad->SetRightMargin(0.15);
  pedestal_cog.Draw("COLZ");
  TMarker pedestal_origin(origin_x, origin_y, 29);
  pedestal_origin.SetMarkerColor(kRed + 1);
  pedestal_origin.SetMarkerSize(1.6);
  pedestal_origin.DrawClone();

  std::array<TH2D*, 3> maps = {{&target_map, &signal_add_map,
                                &pedestal_add_map}};
  for (std::size_t map_index = 0U; map_index < maps.size(); ++map_index) {
    canvas.cd(static_cast<int>(map_index + 3U));
    gPad->SetRightMargin(0.17);
    maps[map_index]->SetMarkerSize(1.25);
    maps[map_index]->Draw("COLZ TEXT");
  }

  canvas.cd(6);
  gPad->SetGrid();
  baseline_phi.SetLineColor(kBlue + 1);
  baseline_phi.SetMarkerColor(kBlue + 1);
  baseline_phi.SetMarkerStyle(20);
  baseline_phi.SetMinimum(0.985);
  baseline_phi.SetMaximum(1.015);
  baseline_phi.Draw("E1");
  directed_phi.SetLineColor(kRed + 1);
  directed_phi.SetMarkerColor(kRed + 1);
  directed_phi.SetMarkerStyle(24);
  directed_phi.Draw("E1 same");
  TLine unity(-3.14159265358979323846, 1.0,
              3.14159265358979323846, 1.0);
  unity.SetLineStyle(2);
  unity.DrawClone();
  TLegend legend(0.62, 0.75, 0.90, 0.90);
  legend.AddEntry(&baseline_phi, "full3x3", "lp");
  legend.AddEntry(&directed_phi, directed.definition.key.c_str(), "lp");
  legend.DrawClone();

  report.save(
      canvas,
      join_path({options.audit.output, "plots", "directed_controls.png"}));
}

void draw_inclusion_and_noise(
    TFile& output,
    const Options& options,
    const CandidateEvaluation& selected,
    const std::array<CrystalNoise, optimization::kCrystalCount>& noise,
    ReportWriter& report) {
  output.cd();
  std::array<double, optimization::kCrystalCount> pedestal_sigma{};
  std::array<double, optimization::kCrystalCount> pedestal_rms{};
  for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
       ++crystal) {
    pedestal_sigma[crystal] = noise[crystal].robust_sigma;
    pedestal_rms[crystal] = noise[crystal].rms;
  }
  TCanvas canvas("selected_cluster_maps", "Selected cluster maps", 1700, 1100);
  canvas.Divide(2, 2, 0.01, 0.01);
  TH2D signal_map = make_map(
      "selected_signal_inclusion",
      (selected.definition.label +
       ";crystal x;crystal y;signal lockbox inclusion probability")
          .c_str(),
      selected.signal_inclusion[2]);
  TH2D pedestal_map = make_map(
      "selected_pedestal_inclusion",
      "Selected algorithm on Run 430 lockbox;crystal x;crystal y;pedestal inclusion probability",
      selected.pedestal_inclusion[2]);
  TH2D sigma_map = make_map(
      "crystal_pedestal_robust_sigma",
      "Run 430 development robust noise;crystal x;crystal y;R68",
      pedestal_sigma);
  TH2D rms_map = make_map(
      "crystal_pedestal_rms",
      "Run 430 development pedestal RMS;crystal x;crystal y;RMS",
      pedestal_rms);
  std::array<TH2D*, 4> maps = {{&signal_map, &pedestal_map, &sigma_map, &rms_map}};
  for (std::size_t pad = 0U; pad < maps.size(); ++pad) {
    canvas.cd(static_cast<int>(pad + 1U));
    gPad->SetRightMargin(0.16);
    maps[pad]->SetMarkerSize(1.3);
    maps[pad]->Draw("COLZ TEXT");
    for (std::size_t crystal = 0U; crystal < optimization::kCrystalCount;
         ++crystal) {
      TLatex label;
      label.SetTextSize(0.025);
      label.SetTextAlign(13);
      label.DrawLatex(static_cast<double>(crystal % 5U) - 0.43,
                      static_cast<double>(crystal / 5U) + 0.43,
                      ("c" + std::to_string(crystal)).c_str());
    }
  }
  report.save(canvas,
              join_path({options.audit.output, "plots", "selected_maps.png"}));
}

void draw_stability_and_position(
    TFile& output,
    const Options& options,
    const std::vector<TimeBlockPoint>& time_points,
    const SplitEvents& signal,
    const CandidateEvaluation& baseline,
    const CandidateEvaluation& selected,
    const CrystalSignals& pedestal_mean,
    const CrystalSignals& pedestal_sigma,
    const optimization::CrystalMask& available,
    const std::array<int, optimization::kNeighborCount>& neighbors,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("lockbox_stability_position", "Lockbox stability and position",
                 1800, 1050);
  canvas.Divide(2, 2, 0.008, 0.008);

  canvas.cd(1);
  gPad->SetGrid();
  TGraph baseline_time;
  TGraph selected_time;
  for (const TimeBlockPoint& point : time_points) {
    if (std::isfinite(point.baseline_robust_resolution)) {
      baseline_time.SetPoint(baseline_time.GetN(),
                             static_cast<double>(point.block),
                             100.0 * point.baseline_robust_resolution);
    }
    if (std::isfinite(point.selected_robust_resolution)) {
      selected_time.SetPoint(selected_time.GetN(),
                             static_cast<double>(point.block),
                             100.0 * point.selected_robust_resolution);
    }
  }
  baseline_time.SetTitle(
      "Lockbox time stability;trigger macroblock;block R68/median [%]");
  baseline_time.SetMarkerStyle(20);
  baseline_time.SetMarkerColor(kBlue + 1);
  baseline_time.Draw("AP");
  selected_time.SetMarkerStyle(24);
  selected_time.SetMarkerColor(kRed + 1);
  selected_time.Draw("P same");
  TLegend time_legend(0.60, 0.75, 0.90, 0.90);
  time_legend.AddEntry(&baseline_time, "full3x3", "p");
  time_legend.AddEntry(&selected_time, selected.definition.key.c_str(), "p");
  time_legend.DrawClone();

  TProfile baseline_x("baseline_vs_cog_x",
                      "Response vs COG x;COG x;signal / fitted mean", 20, 0.0,
                      4.0);
  TProfile selected_x("selected_vs_cog_x",
                      "Response vs COG x;COG x;signal / fitted mean", 20, 0.0,
                      4.0);
  TProfile baseline_y("baseline_vs_cog_y",
                      "Response vs COG y;COG y;signal / fitted mean", 20, 0.0,
                      4.0);
  TProfile selected_y("selected_vs_cog_y",
                      "Response vs COG y;COG y;signal / fitted mean", 20, 0.0,
                      4.0);
  TH1D signal_size("selected_signal_cluster_size",
                   "Selected cluster size;included crystals;events", 26, -0.5,
                   25.5);
  for (const EventVector& event : signal[2]) {
    const energy_reconstruction::LogWeightedCog cog =
        energy_reconstruction::calculate_log_weighted_cog(event.signal, 4.0);
    const optimization::ClusterResult baseline_cluster = evaluate_cluster(
        baseline.definition, event.signal, pedestal_mean, pedestal_sigma,
        available, options.audit.central_crystal, neighbors);
    const optimization::ClusterResult selected_cluster = evaluate_cluster(
        selected.definition, event.signal, pedestal_mean, pedestal_sigma,
        available, options.audit.central_crystal, neighbors);
    signal_size.Fill(static_cast<double>(selected_cluster.crystal_count()));
    if (!cog.valid || !baseline.fits[2].valid || !selected.fits[2].valid) {
      continue;
    }
    const double baseline_response =
        (baseline_cluster.signal - baseline.pedestal_bias) /
        baseline.fits[2].mean;
    const double selected_response =
        (selected_cluster.signal - selected.pedestal_bias) /
        selected.fits[2].mean;
    baseline_x.Fill(cog.x, baseline_response);
    selected_x.Fill(cog.x, selected_response);
    baseline_y.Fill(cog.y, baseline_response);
    selected_y.Fill(cog.y, selected_response);
  }
  for (const auto& panel : std::array<std::pair<TProfile*, TProfile*>, 2>{{
           {&baseline_x, &selected_x}, {&baseline_y, &selected_y}}}) {
    const int pad = panel.first == &baseline_x ? 2 : 3;
    canvas.cd(pad);
    gPad->SetGrid();
    panel.first->SetLineColor(kBlue + 1);
    panel.first->SetMarkerColor(kBlue + 1);
    panel.first->SetMarkerStyle(20);
    panel.first->SetMinimum(0.85);
    panel.first->SetMaximum(1.15);
    panel.first->Draw("E1");
    panel.second->SetLineColor(kRed + 1);
    panel.second->SetMarkerColor(kRed + 1);
    panel.second->SetMarkerStyle(24);
    panel.second->Draw("E1 same");
  }
  canvas.cd(4);
  gPad->SetGridy();
  signal_size.SetLineColor(kGreen + 2);
  signal_size.SetFillColorAlpha(kGreen - 7, 0.65);
  signal_size.Draw("hist");
  report.save(canvas,
              join_path({options.audit.output, "plots", "stability_position.png"}),
              true);
}

int run(const Options& options) {
  create_directories(options.audit.output);
  create_directories(join_path({options.audit.output, "plots"}));
  gStyle->SetOptStat(0);
  gStyle->SetPalette(kViridis);

  std::cout << "Reading the frozen calibration and channel policy...\n";
  const CalibrationModel calibration =
      timestamp_audit_app::read_calibration_model(options.audit);
  const optimization::CrystalMask available =
      availability_mask(calibration);
  const auto neighbors = neighbor_array(options);

  std::cout << "Building timestamp-reassociated Run "
            << options.audit.signal_run << " crystal vectors...\n";
  const AssemblyData signal_assembly =
      load_reassociated_run(options, calibration, options.audit.signal_run);
  std::cout << "Building timestamp-reassociated Run "
            << options.audit.pedestal_run << " crystal vectors...\n";
  const AssemblyData pedestal_assembly =
      load_reassociated_run(options, calibration, options.audit.pedestal_run);
  const SplitEvents signal =
      split_selected_events(signal_assembly, options.macroblock_width);
  const SplitEvents pedestal =
      split_selected_events(pedestal_assembly, options.macroblock_width);
  for (std::size_t split = 0U; split < kSplitCount; ++split) {
    if (signal[split].size() < 500U || pedestal[split].empty()) {
      throw std::runtime_error("insufficient events in split " +
                               std::string(split_name(split)));
    }
  }

  const auto noise = measure_crystal_noise(pedestal, available);
  const CrystalSignals pedestal_mean = noise_means(noise);
  const CrystalSignals pedestal_sigma = noise_sigmas(noise);
  const DirectionCalibration direction_calibration =
      calibrate_direction_origin(options, signal[0], pedestal_mean);
  std::cout << "Frozen development-only 3x3 COG origin: ("
            << direction_calibration.origin.x << ", "
            << direction_calibration.origin.y << ") from "
            << direction_calibration.peak_events << " peak events.\n";
  const std::vector<CandidateDefinition> definitions =
      make_candidates(options, available, direction_calibration.origin);
  std::vector<CandidateEvaluation> evaluations;
  evaluations.reserve(definitions.size());
  for (std::size_t index = 0U; index < definitions.size(); ++index) {
    std::cout << "[" << (index + 1U) << '/' << definitions.size()
              << "] development/validation: " << definitions[index].key
              << '\n';
    evaluations.push_back(evaluate_candidate(
        options, definitions[index], signal, pedestal, pedestal_mean,
        pedestal_sigma, available, neighbors));
  }

  const std::size_t baseline_index = find_candidate(evaluations, "full3x3");
  const std::size_t selected_index =
      tune_on_development_and_validate(options, evaluations, baseline_index);
  std::size_t directed_index = best_development_candidate_in_family(
      options, evaluations, baseline_index, "directed_outer");
  if (directed_index == baseline_index) {
    for (std::size_t index = 0U; index < evaluations.size(); ++index) {
      if (evaluations[index].definition.family == "directed_outer") {
        directed_index = index;
        break;
      }
    }
  }
  if (directed_index == baseline_index) {
    throw std::runtime_error("no position-directed candidates were produced");
  }
  const bool directed_validation_confirmed = validation_confirms_candidate(
      evaluations[baseline_index], evaluations[directed_index]);
  std::cout << "Development tuning and validation complete; frozen: "
            << evaluations[selected_index].definition.key
            << ". Directed-family development choice: "
            << evaluations[directed_index].definition.key
            << " (validation "
            << (directed_validation_confirmed ? "confirmed" : "not confirmed")
            << "). Opening lockbox fits now...\n";
  for (CandidateEvaluation& evaluation : evaluations) {
    evaluate_lockbox(options, evaluation);
  }

  const BootstrapResult bootstrap = paired_block_bootstrap(
      options, signal[2], evaluations[baseline_index].signal_values[2],
      evaluations[selected_index].signal_values[2]);
  const BootstrapResult directed_bootstrap = paired_block_bootstrap(
      options, signal[2], evaluations[baseline_index].signal_values[2],
      evaluations[directed_index].signal_values[2]);
  const CandidateEvaluation& baseline = evaluations[baseline_index];
  const CandidateEvaluation& selected = evaluations[selected_index];
  const double gaussian_improvement =
      baseline.resolution[2] - selected.resolution[2];
  const bool confirmed =
      selected_index != baseline_index &&
      stable_selection_fit(selected.fits[2]) &&
      selected.resolution[2] < baseline.resolution[2] &&
      selected.robust_resolution[2] < baseline.robust_resolution[2] &&
      bootstrap.upper < 0.0 && gaussian_improvement >= 0.0005;
  const std::size_t recommended_index =
      confirmed ? selected_index : baseline_index;
  const std::vector<TimeBlockPoint> time_points = make_time_blocks(
      options, signal[2], baseline.signal_values[2],
      selected.signal_values[2]);

  write_crystal_noise_csv(options, noise, calibration);
  write_candidate_csv(options, evaluations, selected_index,
                      recommended_index);
  write_event_policy(options, signal, pedestal);
  write_time_csv(options, time_points);
  write_summary(options, signal, pedestal, evaluations, baseline_index,
                selected_index, recommended_index, bootstrap);
  write_directed_summary(options, evaluations, baseline_index, directed_index,
                         directed_validation_confirmed, directed_bootstrap);
  write_directed_event_controls(
      options, signal, pedestal, evaluations[baseline_index],
      evaluations[directed_index], pedestal_mean, pedestal_sigma, available,
      neighbors);

  const std::string root_path = join_path(
      {options.audit.output, "reassociated_cluster_optimization.root"});
  TFile root_output(root_path.c_str(), "RECREATE");
  if (root_output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_trees(root_output, options, evaluations, noise, signal, baseline,
                   selected, evaluations[directed_index], pedestal_mean,
                   pedestal_sigma, available, neighbors);
  ReportWriter report(join_path(
      {options.audit.output, "reassociated_cluster_optimization_report.pdf"}));
  draw_summary_page(root_output, options, signal, pedestal, evaluations,
                    baseline_index, selected_index, recommended_index,
                    bootstrap, directed_index,
                    directed_validation_confirmed, directed_bootstrap, report);
  draw_fit_comparison(root_output, options, baseline, selected, report);
  draw_scan_summary(root_output, options, evaluations, baseline_index,
                    selected_index, report);
  draw_adaptive_summary(root_output, options, evaluations, report);
  draw_directed_scan(root_output, options, evaluations, baseline,
                     DirectionPool::cardinal4, report);
  draw_directed_scan(root_output, options, evaluations, baseline,
                     DirectionPool::compass8, report);
  draw_directed_fit_comparison(root_output, options, baseline,
                               evaluations[directed_index], report);
  draw_directed_controls(
      root_output, options, signal, pedestal, baseline,
      evaluations[directed_index], pedestal_mean, pedestal_sigma, available,
      neighbors, report);
  draw_inclusion_and_noise(root_output, options, selected, noise, report);
  draw_stability_and_position(root_output, options, time_points, signal,
                              baseline, selected, pedestal_mean,
                              pedestal_sigma, available, neighbors, report);
  root_output.Write();
  root_output.Close();

  std::cout << std::setprecision(6)
            << "Cluster optimization complete. Baseline validation/lockbox: "
            << 100.0 * baseline.resolution[1] << "% / "
            << 100.0 * baseline.resolution[2] << "%\n"
            << "Development-tuned, validation-confirmed "
            << selected.definition.key << ": "
            << 100.0 * selected.resolution[1] << "% / "
            << 100.0 * selected.resolution[2] << "%\n"
            << "Directed-family "
            << evaluations[directed_index].definition.key << ": "
            << 100.0 * evaluations[directed_index].resolution[1] << "% / "
            << 100.0 * evaluations[directed_index].resolution[2] << "% ("
            << (directed_validation_confirmed ? "validation confirmed"
                                              : "validation not confirmed")
            << ")\n"
            << "Recommendation: "
            << evaluations[recommended_index].definition.key << "\n"
            << "Outputs: " << options.audit.output << '\n';
  return 0;
}

}  // namespace reassociated_cluster_optimizer_app

int main(int argc, char** argv) {
  try {
    const auto parsed =
        reassociated_cluster_optimizer_app::parse_options(argc, argv);
    if (parsed.second) {
      reassociated_cluster_optimizer_app::print_help(argv[0]);
      return 0;
    }
    return reassociated_cluster_optimizer_app::run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
