/*
 * Baseline low-energy ADC reconstruction and absolute-scale measurement.
 * It applies the compact channel calibration and requested quality policy,
 * pedestal-subtracts/integrates clean waveforms, corrects crystal sums for
 * disabled SiPMs, builds central/3x3/reference regions, fits their peaks, and
 * derives GeV-per-signal from the known beam energy.  An optional log-weighted
 * center-of-gravity box cut is evaluated separately.
 * Inputs: mapping/calibration CSVs and one raw or aligned ROOT event tree.
 * Outputs: energy/channel-usage (and optional COG) CSVs, summary text,
 * energy_reconstruction.root, and a PDF/PNG report under --output.
 * Build/run: `make build/reconstruct_energy`;
 * `./build/reconstruct_energy --help`.
 */
#define ADC_CALIBRATION_NO_MAIN
#include "calibrate_adc.cpp"
#undef ADC_CALIBRATION_NO_MAIN

#include "energy_reconstruction.hpp"

#include <cctype>

namespace energy_reconstruction_app {

constexpr int kNumberOfCrystals = 25;
constexpr int kDetectorChannels = kNumberOfCrystals * kSipmsPerCrystal;
constexpr int kNumberOfRegions = 3;

struct ReconstructionOptions {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string calibration =
      "outputs/adc_s3_s16_gaussian/channel_calibration.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output;
  std::string tree = "events";
  int run = 411;
  double beam_energy_gev = 1.0;
  int central_crystal = 12;
  std::vector<int> cluster_crystals = {6, 7, 8, 11, 12, 13, 16, 17, 18};
  int window_start = 3;
  int window_end = 16;
  int pedestal_samples = 3;
  double fit_window_sigma = 2.0;
  long long max_events = -1;
  energy_reconstruction::ChannelPolicy channel_policy =
      energy_reconstruction::ChannelPolicy::valid;
  double max_channel_resolution = std::numeric_limits<double>::infinity();
  double cog_log_weight = 4.0;
  double cog_cut_nsigma = 0.0;
  bool exclude_empty_crystals = false;
  bool allow_calibration_mismatch = false;
  bool output_explicit = false;
};

struct CalibrationChannel {
  MappingRow map;
  int detector_channel = -1;
  int calibration_run = -1;
  double coefficient = std::numeric_limits<double>::quiet_NaN();
  double fractional_resolution = std::numeric_limits<double>::quiet_NaN();
  std::string fit_performance;
  bool fit_valid = false;
  bool coefficient_recommended = false;
  bool enabled = false;
  std::string exclusion_reason;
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

struct RegionResult {
  std::string key;
  std::string label;
  std::vector<int> crystals;
  std::vector<int> excluded_crystals;
  int enabled_channels = 0;
  SelectionCounts counts;
  std::vector<double> signals;
  std::vector<double> common_reference_signals;
  GaussianFitResult fit;
  GaussianFitResult common_reference_fit;
  std::vector<double> cog_cut_signals;
  GaussianFitResult cog_cut_fit;
  double region_gev_per_signal = std::numeric_limits<double>::quiet_NaN();
};

struct EventResult {
  std::uint32_t event_number = 0;
  std::array<Bool_t, kNumberOfRegions> selected{{false, false, false}};
  std::array<double, kNumberOfRegions> signal{{
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN()}};
  energy_reconstruction::LogWeightedCog cog;
  bool cog_selected = false;
};

struct CogAnalysisResult {
  bool enabled = false;
  std::vector<double> x_values;
  std::vector<double> y_values;
  GaussianFitResult x_fit;
  GaussianFitResult y_fit;
  long long reference_quality_events = 0;
  long long valid_events = 0;
  long long selected_events = 0;
  double cut_reference_gev_per_signal =
      std::numeric_limits<double>::quiet_NaN();
};

struct AnalysisResult {
  std::string input_file;
  long long total_entries = 0;
  long long processed_entries = 0;
  std::array<int, kNumberOfCrystals> enabled_per_crystal{};
  std::array<double, kNumberOfCrystals> correction_per_crystal{};
  std::vector<RegionResult> regions;
  std::vector<EventResult> events;
  CogAnalysisResult cog;
  double reference_gev_per_signal = std::numeric_limits<double>::quiet_NaN();
};

std::string lower_copy(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return value;
}

long long parse_long_long(const std::string& value,
                          const std::string& context) {
  std::size_t used = 0;
  long long result = 0;
  try {
    result = std::stoll(value, &used);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid integer '" + value + "' in " + context);
  }
  if (used != value.size()) {
    throw std::runtime_error("invalid integer '" + value + "' in " + context);
  }
  return result;
}

double parse_csv_number(const std::string& value,
                        const std::string& context) {
  std::size_t used = 0;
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
  throw std::runtime_error("expected 0 or 1, found '" + value + "' in " +
                           context);
}

std::vector<int> parse_crystal_list(const std::string& value,
                                    const std::string& context) {
  const auto fields = split_csv(value);
  std::vector<int> crystals;
  crystals.reserve(fields.size());
  for (const auto& field : fields) {
    if (field.empty()) {
      throw std::runtime_error("empty crystal index in " + context);
    }
    crystals.push_back(parse_int(field, context));
  }
  return crystals;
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

const char* channel_policy_name(
    const energy_reconstruction::ChannelPolicy policy) {
  return policy == energy_reconstruction::ChannelPolicy::recommended
             ? "recommended"
             : "valid";
}

void print_reconstruction_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --mapping FILE                 Detector mapping CSV\n"
      << "  --calibration FILE             Compact channel calibration CSV\n"
      << "  --input-template PATH          printf-style ROOT path\n"
      << "  --output DIR                   Output directory\n"
      << "  --tree NAME                    Input TTree (default: events)\n"
      << "  --run N                        Run number (default: 411)\n"
      << "  --beam-energy-gev X            Known beam energy (default: 1)\n"
      << "  --central-crystal N            Central crystal (default: 12)\n"
      << "  --cluster-crystals LIST        Comma-separated 3x3 crystal list\n"
      << "  --window-start N               First integrated sample, inclusive\n"
      << "  --window-end N                 Last integrated sample, inclusive\n"
      << "  --pedestal-samples N           Mean of ADC samples [0,N-1]\n"
      << "  --fit-window-sigma X           Gaussian half-range in sigma\n"
      << "  --channel-policy valid|recommended\n"
      << "                                  Include provisional coefficients or not\n"
      << "  --max-channel-resolution X     Maximum calibration sigma/mean\n"
      << "  --cog-log-weight X             Logarithmic COG weight w0 (default: 4)\n"
      << "  --cog-cut-sigma X              Rectangular x/y COG cut; 0 disables\n"
      << "  --max-events N                 Process at most N events; -1 means all\n"
      << "  --exclude-empty-crystals       Omit crystals with zero selected channels\n"
      << "  --allow-calibration-mismatch   Allow window/pedestal metadata mismatch\n"
      << "  --help                         Show this help\n";
}

std::pair<ReconstructionOptions, bool> parse_reconstruction_options(
    const int argc, char** argv) {
  ReconstructionOptions options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--mapping") {
      options.mapping = require_value(argc, argv, index);
    } else if (argument == "--calibration") {
      options.calibration = require_value(argc, argv, index);
    } else if (argument == "--input-template") {
      options.input_template = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
      options.output_explicit = true;
    } else if (argument == "--tree") {
      options.tree = require_value(argc, argv, index);
    } else if (argument == "--run") {
      options.run = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--beam-energy-gev") {
      options.beam_energy_gev =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--central-crystal") {
      options.central_crystal =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--cluster-crystals") {
      options.cluster_crystals = parse_crystal_list(
          require_value(argc, argv, index), argument);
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
    } else if (argument == "--channel-policy") {
      const std::string policy =
          lower_copy(require_value(argc, argv, index));
      if (policy == "valid") {
        options.channel_policy = energy_reconstruction::ChannelPolicy::valid;
      } else if (policy == "recommended") {
        options.channel_policy =
            energy_reconstruction::ChannelPolicy::recommended;
      } else {
        throw std::runtime_error(
            "--channel-policy must be valid or recommended");
      }
    } else if (argument == "--max-channel-resolution") {
      options.max_channel_resolution =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--cog-log-weight") {
      options.cog_log_weight =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--cog-cut-sigma") {
      options.cog_cut_nsigma =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.max_events =
          parse_long_long(require_value(argc, argv, index), argument);
    } else if (argument == "--exclude-empty-crystals") {
      options.exclude_empty_crystals = true;
    } else if (argument == "--allow-calibration-mismatch") {
      options.allow_calibration_mismatch = true;
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }

  if (options.run < 0) {
    throw std::runtime_error("--run must be non-negative");
  }
  if (!(options.beam_energy_gev > 0.0) ||
      !std::isfinite(options.beam_energy_gev)) {
    throw std::runtime_error("--beam-energy-gev must be finite and positive");
  }
  if (options.central_crystal < 0 ||
      options.central_crystal >= kNumberOfCrystals) {
    throw std::runtime_error("--central-crystal must be between 0 and 24");
  }
  energy_reconstruction::validate_crystal_list(options.cluster_crystals,
                                                kNumberOfCrystals);
  if (options.cluster_crystals.size() != 9U) {
    throw std::runtime_error("--cluster-crystals must contain exactly 9 crystals");
  }
  if (std::find(options.cluster_crystals.begin(),
                options.cluster_crystals.end(),
                options.central_crystal) == options.cluster_crystals.end()) {
    throw std::runtime_error(
        "--cluster-crystals must include --central-crystal");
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
  if (options.max_channel_resolution < 0.0 ||
      std::isnan(options.max_channel_resolution)) {
    throw std::runtime_error(
        "--max-channel-resolution must be finite and non-negative");
  }
  if (!(options.cog_log_weight > 0.0) ||
      !std::isfinite(options.cog_log_weight)) {
    throw std::runtime_error(
        "--cog-log-weight must be finite and positive");
  }
  if (options.cog_cut_nsigma < 0.0 ||
      !std::isfinite(options.cog_cut_nsigma)) {
    throw std::runtime_error(
        "--cog-cut-sigma must be finite and non-negative");
  }
  if (!options.output_explicit) {
    options.output =
        "outputs/run" + std::to_string(options.run) +
        (options.max_events >= 0 ? "_energy_diagnostic" : "_energy") +
        (options.cog_cut_nsigma > 0.0 ? "_cog" : "");
  }
  return {options, help};
}

std::string parent_directory(const std::string& path) {
  const std::size_t separator = path.find_last_of('/');
  if (separator == std::string::npos) {
    return ".";
  }
  return separator == 0U ? "/" : path.substr(0, separator);
}

void verify_calibration_configuration(
    const ReconstructionOptions& options) {
  const std::string metadata_path =
      join_path({parent_directory(options.calibration), "summary.txt"});
  std::ifstream metadata(metadata_path);
  int calibration_start = -1;
  int calibration_end = -1;
  int calibration_pedestal_last = -1;
  if (metadata) {
    std::string line;
    while (std::getline(metadata, line)) {
      int first = -1;
      int last = -1;
      if (std::sscanf(line.c_str(), "integration window: [%d,%d] inclusive",
                      &first, &last) == 2) {
        calibration_start = first;
        calibration_end = last;
      }
      int pedestal_last = -1;
      if (std::sscanf(line.c_str(),
                      "pedestal: mean of ADC samples 0-%d",
                      &pedestal_last) == 1) {
        calibration_pedestal_last = pedestal_last;
      }
    }
  }
  const bool metadata_available = calibration_start >= 0 &&
                                  calibration_end >= calibration_start &&
                                  calibration_pedestal_last >= 0;
  const bool settings_match =
      metadata_available && calibration_start == options.window_start &&
      calibration_end == options.window_end &&
      calibration_pedestal_last + 1 == options.pedestal_samples;
  if (settings_match) {
    return;
  }

  std::ostringstream message;
  if (!metadata_available) {
    message << "cannot verify calibration integration settings from "
            << metadata_path;
  } else {
    message << "calibration settings [" << calibration_start << ','
            << calibration_end << "], pedestal samples 0-"
            << calibration_pedestal_last << " do not match requested ["
            << options.window_start << ',' << options.window_end
            << "], pedestal samples 0-" << options.pedestal_samples - 1;
  }
  message << "; use --allow-calibration-mismatch only if this is deliberate";
  if (!options.allow_calibration_mismatch) {
    throw std::runtime_error(message.str());
  }
  std::cerr << "warning: " << message.str() << '\n';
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

std::vector<CalibrationChannel> read_channel_calibration(
    const ReconstructionOptions& options,
    const std::vector<MappingRow>& mapping) {
  std::ifstream input(options.calibration);
  if (!input) {
    throw std::runtime_error("cannot open channel calibration CSV: " +
                             options.calibration);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty channel calibration CSV: " +
                             options.calibration);
  }
  const auto header = split_csv(line);
  std::map<std::string, std::size_t> columns;
  for (std::size_t index = 0; index < header.size(); ++index) {
    if (!columns.emplace(header[index], index).second) {
      throw std::runtime_error("duplicate column '" + header[index] +
                               "' in " + options.calibration);
    }
  }
  const std::vector<std::string> required = {
      "detector_channel", "crystal", "sipm", "hardware_channel", "fpga",
      "asic", "connector", "run", "calibration_coefficient",
      "fit_sigma_over_mean", "fit_performance", "fit_valid",
      "coefficient_recommended"};
  for (const auto& name : required) {
    required_column(columns, name, options.calibration);
  }

  std::vector<CalibrationChannel> channels(
      static_cast<std::size_t>(kDetectorChannels));
  std::array<bool, kDetectorChannels> seen{};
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
    const int detector_channel =
        parse_int(field("detector_channel"), context);
    if (detector_channel < 0 || detector_channel >= kDetectorChannels ||
        seen[static_cast<std::size_t>(detector_channel)]) {
      throw std::runtime_error("duplicate or invalid detector channel at " +
                               context);
    }
    seen[static_cast<std::size_t>(detector_channel)] = true;
    CalibrationChannel channel;
    channel.detector_channel = detector_channel;
    channel.map.crystal = parse_int(field("crystal"), context);
    channel.map.sipm = parse_int(field("sipm"), context);
    channel.map.channel = parse_int(field("hardware_channel"), context);
    channel.map.fpga = parse_int(field("fpga"), context);
    channel.map.asic = parse_int(field("asic"), context);
    channel.map.connector = parse_int(field("connector"), context);
    channel.calibration_run = parse_int(field("run"), context);
    channel.coefficient =
        parse_csv_number(field("calibration_coefficient"), context);
    channel.fractional_resolution =
        parse_csv_number(field("fit_sigma_over_mean"), context);
    channel.fit_performance = lower_copy(field("fit_performance"));
    channel.fit_valid = parse_csv_bool(field("fit_valid"), context);
    channel.coefficient_recommended =
        parse_csv_bool(field("coefficient_recommended"), context);

    const MappingRow& expected =
        mapping[static_cast<std::size_t>(detector_channel)];
    if (detector_channel !=
            channel.map.crystal * kSipmsPerCrystal + channel.map.sipm ||
        std::tie(channel.map.crystal, channel.map.sipm, channel.map.channel,
                 channel.map.fpga, channel.map.asic, channel.map.connector) !=
            std::tie(expected.crystal, expected.sipm, expected.channel,
                     expected.fpga, expected.asic, expected.connector)) {
      throw std::runtime_error(
          "calibration/mapping mismatch for detector channel " +
          std::to_string(detector_channel));
    }
    if (channel.fit_performance != "recommended" &&
        channel.fit_performance != "provisional" &&
        channel.fit_performance != "invalid") {
      throw std::runtime_error("unknown fit_performance at " + context);
    }
    if ((channel.fit_performance == "invalid") != !channel.fit_valid ||
        (channel.fit_performance == "recommended") !=
            channel.coefficient_recommended) {
      throw std::runtime_error("inconsistent fit status fields at " + context);
    }

    channel.enabled = energy_reconstruction::channel_eligible(
        channel.fit_valid, channel.coefficient_recommended,
        channel.coefficient, channel.fractional_resolution,
        options.channel_policy, options.max_channel_resolution);
    if (channel.enabled) {
      channel.exclusion_reason = "enabled";
    } else if (!channel.fit_valid) {
      channel.exclusion_reason = "invalid_fit";
    } else if (!(channel.coefficient > 0.0) ||
               !std::isfinite(channel.coefficient)) {
      channel.exclusion_reason = "invalid_coefficient";
    } else if (!std::isfinite(channel.fractional_resolution) ||
               channel.fractional_resolution < 0.0) {
      channel.exclusion_reason = "invalid_resolution";
    } else if (options.channel_policy ==
                   energy_reconstruction::ChannelPolicy::recommended &&
               !channel.coefficient_recommended) {
      channel.exclusion_reason = "provisional_fit";
    } else {
      channel.exclusion_reason = "resolution_threshold";
    }
    channels[static_cast<std::size_t>(detector_channel)] =
        std::move(channel);
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error(
        "channel calibration must contain every detector channel 0-399");
  }
  return channels;
}

std::vector<RegionResult> make_regions(const ReconstructionOptions& options) {
  std::vector<RegionResult> regions;
  regions.reserve(kNumberOfRegions);
  RegionResult central;
  central.key = "central";
  central.label =
      "Crystal " + std::to_string(options.central_crystal) + " only";
  central.crystals = {options.central_crystal};
  regions.push_back(std::move(central));
  RegionResult cluster;
  cluster.key = "cluster3x3";
  cluster.label = "Central 3x3 (crystal " +
                  std::to_string(options.central_crystal) + ")";
  cluster.crystals = options.cluster_crystals;
  regions.push_back(std::move(cluster));
  std::vector<int> all_crystals(kNumberOfCrystals);
  std::iota(all_crystals.begin(), all_crystals.end(), 0);
  RegionResult all;
  all.key = "all25";
  all.label = "All 25 crystals";
  all.crystals = std::move(all_crystals);
  regions.push_back(std::move(all));
  return regions;
}

GaussianFitResult fit_cog_projection(const std::vector<double>& values,
                                     const std::string& name) {
  GaussianFitResult result;
  result.entries = values.size();
  if (values.size() < 100U) {
    result.status = -1;
    return result;
  }

  constexpr int kBins = 100;
  constexpr double kCoordinateLow = 0.0;
  constexpr double kCoordinateHigh = 4.0;
  constexpr double kHistogramLow = -0.5;
  constexpr double kHistogramHigh = 4.5;
  TH1D histogram((name + "_hist").c_str(), "", kBins, kHistogramLow,
                 kHistogramHigh);
  for (const double value : values) {
    if (!std::isfinite(value) || value < kCoordinateLow ||
        value > kCoordinateHigh) {
      result.status = -2;
      return result;
    }
    histogram.Fill(value);
  }
  result.histogram_bin_width = histogram.GetBinWidth(1);
  const double peak = histogram.GetBinCenter(histogram.GetMaximumBin());
  result.peak_seed = peak;

  constexpr double kCoreHalfWidth = 0.65;
  double core_sum = 0.0;
  double core_sum_squares = 0.0;
  std::size_t core_count = 0U;
  for (const double value : values) {
    if (std::abs(value - peak) <= kCoreHalfWidth) {
      core_sum += value;
      core_sum_squares += value * value;
      ++core_count;
    }
  }
  if (core_count < 100U) {
    result.status = -3;
    return result;
  }
  const double core_mean = core_sum / static_cast<double>(core_count);
  const double core_variance =
      core_sum_squares / static_cast<double>(core_count) -
      core_mean * core_mean;
  const double sigma_seed = std::max(
      1.5 * result.histogram_bin_width,
      std::min(0.60, std::sqrt(std::max(0.0, core_variance))));
  result.sigma_seed = sigma_seed;

  const double first_low = std::max(kHistogramLow, peak - 2.0 * sigma_seed);
  const double first_high =
      std::min(kHistogramHigh, peak + 2.0 * sigma_seed);
  if (!(first_high > first_low)) {
    result.status = -4;
    return result;
  }
  TF1 first((name + "_first").c_str(), "gaus", first_low, first_high);
  const double maximum = histogram.GetMaximum();
  first.SetParameters(maximum, peak, sigma_seed);
  first.SetParLimits(0, 0.0, 10.0 * std::max(1.0, maximum));
  first.SetParLimits(1, std::max(kCoordinateLow, peak - 0.40),
                     std::min(kCoordinateHigh, peak + 0.40));
  first.SetParLimits(2, 0.5 * sigma_seed, 2.0 * sigma_seed);
  const TFitResultPtr first_result = histogram.Fit(&first, "LBQ0SNR");
  if (first_result.Get() == nullptr || static_cast<int>(first_result) != 0 ||
      first_result->CovMatrixStatus() < 2) {
    result.status =
        first_result.Get() == nullptr ? -5 : static_cast<int>(first_result);
    result.covariance_status =
        first_result.Get() == nullptr ? 0 : first_result->CovMatrixStatus();
    return result;
  }

  const double first_mean = first.GetParameter(1);
  const double first_sigma = std::abs(first.GetParameter(2));
  const double final_low =
      std::max(kHistogramLow, first_mean - 2.0 * first_sigma);
  const double final_high =
      std::min(kHistogramHigh, first_mean + 2.0 * first_sigma);
  if (!(final_high > final_low) || !(first_sigma > 0.0)) {
    result.status = -6;
    return result;
  }
  TF1 final_fit((name + "_final").c_str(), "gaus", final_low, final_high);
  final_fit.SetParameters(first.GetParameter(0), first_mean, first_sigma);
  final_fit.SetParLimits(0, 0.0, 10.0 * std::max(1.0, maximum));
  const double mean_limit_low =
      std::max(kCoordinateLow, first_mean - 0.5 * first_sigma);
  const double mean_limit_high =
      std::min(kCoordinateHigh, first_mean + 0.5 * first_sigma);
  const double sigma_limit_low = 0.5 * first_sigma;
  const double sigma_limit_high = 1.5 * first_sigma;
  final_fit.SetParLimits(1, mean_limit_low, mean_limit_high);
  final_fit.SetParLimits(2, sigma_limit_low, sigma_limit_high);
  const TFitResultPtr final_result = histogram.Fit(&final_fit, "LBQ0SNR");
  result.status =
      final_result.Get() == nullptr ? -7 : static_cast<int>(final_result);
  if (final_result.Get() == nullptr) {
    return result;
  }

  result.covariance_status = final_result->CovMatrixStatus();
  result.amplitude = final_fit.GetParameter(0);
  result.mean = final_fit.GetParameter(1);
  result.mean_error = final_fit.GetParError(1);
  result.sigma = std::abs(final_fit.GetParameter(2));
  result.sigma_error = final_fit.GetParError(2);
  result.range_low = final_low;
  result.range_high = final_high;
  result.chi2_ndf =
      final_fit.GetNDF() > 0
          ? final_fit.GetChisquare() / final_fit.GetNDF()
          : std::numeric_limits<double>::quiet_NaN();
  const int first_bin =
      histogram.FindBin(final_low + 0.01 * result.histogram_bin_width);
  const int last_bin =
      histogram.FindBin(final_high - 0.01 * result.histogram_bin_width);
  result.entries_in_range = static_cast<std::uint64_t>(
      std::llround(histogram.Integral(first_bin, last_bin)));
  result.mean_at_limit =
      std::abs(result.mean - mean_limit_low) <= 0.02 * first_sigma ||
      std::abs(result.mean - mean_limit_high) <= 0.02 * first_sigma;
  result.sigma_at_limit =
      std::abs(result.sigma - sigma_limit_low) <= 0.02 * first_sigma ||
      std::abs(result.sigma - sigma_limit_high) <= 0.02 * first_sigma;
  const bool finite =
      std::isfinite(result.amplitude) && std::isfinite(result.mean) &&
      std::isfinite(result.mean_error) && std::isfinite(result.sigma) &&
      std::isfinite(result.sigma_error);
  result.valid = result.status == 0 && result.covariance_status >= 2 &&
                 finite && result.amplitude > 0.0 && result.sigma > 0.0 &&
                 result.mean >= kCoordinateLow &&
                 result.mean <= kCoordinateHigh &&
                 result.entries_in_range >= 100U;
  return result;
}

AnalysisResult process_events(
    const ReconstructionOptions& options,
    const std::vector<CalibrationChannel>& channels) {
  AnalysisResult result;
  result.input_file = format_input_path(options.input_template, options.run);
  result.regions = make_regions(options);
  for (const auto& channel : channels) {
    if (channel.enabled) {
      ++result.enabled_per_crystal[static_cast<std::size_t>(
          channel.map.crystal)];
    }
  }
  for (int crystal = 0; crystal < kNumberOfCrystals; ++crystal) {
    const int enabled =
        result.enabled_per_crystal[static_cast<std::size_t>(crystal)];
    if (enabled == 0) {
      result.correction_per_crystal[static_cast<std::size_t>(crystal)] =
          std::numeric_limits<double>::quiet_NaN();
      if (!options.exclude_empty_crystals) {
        throw std::runtime_error(
            "crystal " + std::to_string(crystal) +
            " has no enabled channels under the requested policy; use "
            "--exclude-empty-crystals to omit zero-channel crystals "
            "explicitly from requested regions");
      }
      continue;
    }
    result.correction_per_crystal[static_cast<std::size_t>(crystal)] =
        energy_reconstruction::missing_channel_scale(enabled,
                                                      kSipmsPerCrystal);
  }
  for (auto& region : result.regions) {
    std::vector<int> active_crystals;
    active_crystals.reserve(region.crystals.size());
    for (const int crystal : region.crystals) {
      if (result.enabled_per_crystal[static_cast<std::size_t>(crystal)] == 0) {
        region.excluded_crystals.push_back(crystal);
        continue;
      }
      active_crystals.push_back(crystal);
      region.enabled_channels += result.enabled_per_crystal[
          static_cast<std::size_t>(crystal)];
    }
    if (active_crystals.empty()) {
      throw std::runtime_error("region " + region.key +
                               " has no reconstructible crystals");
    }
    region.crystals = std::move(active_crystals);
  }
  RegionResult& reference = result.regions.back();
  if (!reference.excluded_crystals.empty()) {
    reference.key = "all" + std::to_string(reference.crystals.size()) +
                    "_excluding_c" +
                    crystal_list_string(reference.excluded_crystals, '_');
    reference.label =
        "All usable crystals (" + std::to_string(reference.crystals.size()) +
        ", excluding crystal " +
        crystal_list_string(reference.excluded_crystals, ',') + ")";
  }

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
  const std::vector<std::string> enabled_branches = {
      "event_number", "num_samples", "adc", "tot", "hamming",
      good_branch};
  for (const std::string& branch : enabled_branches) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }

  std::uint32_t event_number = 0;
  std::uint32_t num_samples = 0;
  std::array<std::uint32_t,
             kHardwareChannels * adc_calibration::kNumSamples>
      adc{};
  std::array<std::uint32_t,
             kHardwareChannels * adc_calibration::kNumSamples>
      tot{};
  std::array<std::uint32_t,
             kHardwareChannels * adc_calibration::kNumSamples>
      hamming{};
  std::array<Bool_t, kHardwareChannels> good{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(64LL * 1024LL * 1024LL);

  result.total_entries = tree->GetEntries();
  result.processed_entries =
      options.max_events < 0
          ? result.total_entries
          : std::min(result.total_entries, options.max_events);
  result.cog.enabled = options.cog_cut_nsigma > 0.0;
  result.events.reserve(static_cast<std::size_t>(result.processed_entries));
  if (result.cog.enabled) {
    result.cog.x_values.reserve(
        static_cast<std::size_t>(result.processed_entries));
    result.cog.y_values.reserve(
        static_cast<std::size_t>(result.processed_entries));
  }
  for (auto& region : result.regions) {
    region.signals.reserve(
        static_cast<std::size_t>(result.processed_entries));
    region.common_reference_signals.reserve(
        static_cast<std::size_t>(result.processed_entries));
    if (result.cog.enabled) {
      region.cog_cut_signals.reserve(
          static_cast<std::size_t>(result.processed_entries));
    }
  }

  for (long long entry = 0; entry < result.processed_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read entry " +
                               std::to_string(entry) + " from " +
                               result.input_file);
    }
    std::array<double, kNumberOfCrystals> crystal_signal{};
    std::array<bool, kNumberOfCrystals> bad_channel{};
    std::array<bool, kNumberOfCrystals> has_tot{};
    std::array<bool, kNumberOfCrystals> has_hamming{};
    std::array<bool, kNumberOfCrystals> saturated{};

    for (const auto& channel : channels) {
      if (!channel.enabled) {
        continue;
      }
      const std::size_t crystal =
          static_cast<std::size_t>(channel.map.crystal);
      const std::size_t hardware =
          static_cast<std::size_t>(channel.map.channel);
      bad_channel[crystal] = bad_channel[crystal] || !good[hardware];
      const std::size_t offset =
          hardware * static_cast<std::size_t>(adc_calibration::kNumSamples);
      for (int sample = 0; sample < adc_calibration::kNumSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot[crystal] = has_tot[crystal] || tot[cell] != 0U;
        has_hamming[crystal] =
            has_hamming[crystal] || hamming[cell] != 0U;
        saturated[crystal] =
            saturated[crystal] || adc[cell] >= kAdcSaturation;
      }
      const auto* samples = adc.data() + offset;
      crystal_signal[crystal] +=
          channel.coefficient * adc_calibration::integrate_signal(
                                    samples, options.window_start,
                                    options.window_end,
                                    options.pedestal_samples);
    }

    // A crystal's calibration target represents 16 SiPMs.  Restore that
    // convention after summing only the channels admitted by the frozen
    // policy, rather than silently lowering sparsely instrumented crystals.
    std::array<double, kNumberOfCrystals> corrected_crystal_signals{};
    for (int crystal = 0; crystal < kNumberOfCrystals; ++crystal) {
      const std::size_t index = static_cast<std::size_t>(crystal);
      if (result.enabled_per_crystal[index] > 0) {
        corrected_crystal_signals[index] =
            energy_reconstruction::corrected_crystal_signal(
                crystal_signal[index], result.enabled_per_crystal[index],
                kSipmsPerCrystal);
      }
    }

    EventResult event;
    event.event_number = event_number;
    const bool bad_num_samples =
        num_samples < static_cast<std::uint32_t>(adc_calibration::kNumSamples);
    for (std::size_t region_index = 0; region_index < result.regions.size();
         ++region_index) {
      auto& region = result.regions[region_index];
      bool region_bad_channel = false;
      bool region_tot = false;
      bool region_hamming = false;
      bool region_saturated = false;
      double corrected_signal = 0.0;
      for (const int crystal_number : region.crystals) {
        const std::size_t crystal =
            static_cast<std::size_t>(crystal_number);
        region_bad_channel =
            region_bad_channel || bad_channel[crystal];
        region_tot = region_tot || has_tot[crystal];
        region_hamming = region_hamming || has_hamming[crystal];
        region_saturated = region_saturated || saturated[crystal];
        corrected_signal += corrected_crystal_signals[crystal];
      }
      SelectionCounts& counts = region.counts;
      ++counts.processed;
      counts.reject_num_samples += bad_num_samples;
      counts.reject_bad_channel += region_bad_channel;
      counts.reject_tot += region_tot;
      counts.reject_hamming += region_hamming;
      counts.reject_saturation += region_saturated;
      const bool selected =
          !(bad_num_samples || region_bad_channel || region_tot ||
            region_hamming || region_saturated);
      event.selected[region_index] = selected;
      if (selected) {
        ++counts.selected;
        event.signal[region_index] = corrected_signal;
        region.signals.push_back(corrected_signal);
      }
    }
    if (event.selected[2] &&
        (!event.selected[0] || !event.selected[1])) {
      throw std::runtime_error(
          "internal error: nested region selection is inconsistent");
    }
    if (result.cog.enabled && event.selected[2]) {
      ++result.cog.reference_quality_events;
      event.cog = energy_reconstruction::calculate_log_weighted_cog(
          corrected_crystal_signals, options.cog_log_weight);
      if (event.cog.valid) {
        ++result.cog.valid_events;
        result.cog.x_values.push_back(event.cog.x);
        result.cog.y_values.push_back(event.cog.y);
      }
    }
    result.events.push_back(event);
  }

  for (std::size_t region = 0; region < result.regions.size(); ++region) {
    result.regions[region].fit = fit_high_energy_peak(
        result.regions[region].signals, options.fit_window_sigma,
        "energy_fit_run" + std::to_string(options.run) + "_" +
            result.regions[region].key);
    if (!result.regions[region].fit.valid) {
      throw std::runtime_error(
          "the " + result.regions[region].key +
          " high-energy peak fit is invalid (status " +
          std::to_string(result.regions[region].fit.status) + ")");
    }
  }
  for (const auto& event : result.events) {
    if (!event.selected[2]) {
      continue;
    }
    for (std::size_t region = 0; region < result.regions.size(); ++region) {
      result.regions[region].common_reference_signals.push_back(
          event.signal[region]);
    }
  }
  for (auto& region : result.regions) {
    region.common_reference_fit = fit_high_energy_peak(
        region.common_reference_signals, options.fit_window_sigma,
        "energy_common_fit_run" + std::to_string(options.run) + "_" +
            region.key);
    if (!region.common_reference_fit.valid) {
      throw std::runtime_error(
          "the common-event " + region.key +
          " high-energy peak fit is invalid (status " +
          std::to_string(region.common_reference_fit.status) + ")");
    }
    region.region_gev_per_signal = energy_reconstruction::absolute_scale(
        options.beam_energy_gev, region.fit.mean);
  }
  const RegionResult& reference_region = result.regions.back();
  result.reference_gev_per_signal = energy_reconstruction::absolute_scale(
      options.beam_energy_gev, reference_region.fit.mean);
  if (result.cog.enabled) {
    result.cog.x_fit = fit_cog_projection(
        result.cog.x_values,
        "cog_x_run" + std::to_string(options.run) + "_" +
            reference_region.key);
    result.cog.y_fit = fit_cog_projection(
        result.cog.y_values,
        "cog_y_run" + std::to_string(options.run) + "_" +
            reference_region.key);
    if (!result.cog.x_fit.valid || !result.cog.y_fit.valid) {
      throw std::runtime_error(
          "COG projection fit is invalid (x status " +
          std::to_string(result.cog.x_fit.status) + ", y status " +
          std::to_string(result.cog.y_fit.status) + ")");
    }
    for (auto& event : result.events) {
      if (!event.selected[2] || !event.cog.valid) {
        continue;
      }
      event.cog_selected = energy_reconstruction::passes_cog_box_cut(
          event.cog, result.cog.x_fit.mean, result.cog.x_fit.sigma,
          result.cog.y_fit.mean, result.cog.y_fit.sigma,
          options.cog_cut_nsigma);
      if (!event.cog_selected) {
        continue;
      }
      ++result.cog.selected_events;
      for (std::size_t region = 0; region < result.regions.size(); ++region) {
        if (!event.selected[region]) {
          throw std::runtime_error(
              "internal error: COG-selected reference event is not selected "
              "in a contained region");
        }
        result.regions[region].cog_cut_signals.push_back(
            event.signal[region]);
      }
    }
    for (auto& region : result.regions) {
      region.cog_cut_fit = fit_high_energy_peak(
          region.cog_cut_signals, options.fit_window_sigma,
          "energy_cog_cut_fit_run" + std::to_string(options.run) + "_" +
              region.key);
      if (!region.cog_cut_fit.valid) {
        throw std::runtime_error(
            "the COG-selected " + region.key +
            " high-energy peak fit is invalid (status " +
            std::to_string(region.cog_cut_fit.status) + ")");
      }
    }
    result.cog.cut_reference_gev_per_signal =
        energy_reconstruction::absolute_scale(
            options.beam_energy_gev,
            result.regions.back().cog_cut_fit.mean);
  }
  return result;
}

double fit_resolution(const GaussianFitResult& fit) {
  return fit.valid && fit.mean > 0.0
             ? fit.sigma / fit.mean
             : std::numeric_limits<double>::quiet_NaN();
}

int fit_performance_code(const GaussianFitResult& fit) {
  if (!fit.valid) {
    return 0;
  }
  return fit_quality_warning(fit) ? 1 : 2;
}

double safe_ratio(const double numerator, const double denominator) {
  return std::isfinite(numerator) && std::isfinite(denominator) &&
                 denominator != 0.0
             ? numerator / denominator
             : std::numeric_limits<double>::quiet_NaN();
}

void require_output_stream(const std::ofstream& output,
                           const std::string& path) {
  if (!output) {
    throw std::runtime_error("failed while writing " + path);
  }
}

void write_text_outputs(
    const ReconstructionOptions& options,
    const std::vector<CalibrationChannel>& channels,
    const AnalysisResult& result) {
  const std::string summary_csv_path =
      join_path({options.output, "energy_summary.csv"});
  std::ofstream summary_csv(summary_csv_path);
  summary_csv
      << "run,beam_energy_gev,region,crystals,excluded_crystals,"
         "requested_n_crystals,active_n_crystals,nominal_active_channels,"
         "enabled_channels,processed_events,selected_events,selected_fraction,"
         "reject_num_samples,reject_bad_channel,reject_tot,reject_hamming,"
         "reject_saturation,fit_valid,fit_performance,fit_status,"
         "fit_covariance_status,fit_entries,fit_entries_in_range,"
         "signal_peak_mean,signal_peak_mean_error,signal_peak_sigma,"
         "signal_peak_sigma_error,signal_sigma_over_mean,fit_chi2_ndf,"
         "fit_range_low,fit_range_high,region_gev_per_signal,"
         "reference_region,reference_gev_per_signal,"
         "region_normalized_peak_gev,reference_scale_peak_gev,"
         "scope_peak_containment,common_reference_events,common_fit_valid,"
         "common_fit_performance,"
         "common_signal_peak_mean,common_signal_peak_sigma,"
         "common_sigma_over_mean,common_peak_containment\n";
  summary_csv << std::setprecision(12);
  const RegionResult& reference_region = result.regions.back();
  const double common_reference = reference_region.common_reference_fit.mean;
  for (const auto& region : result.regions) {
    const double selected_fraction =
        region.counts.processed > 0
            ? static_cast<double>(region.counts.selected) /
                  static_cast<double>(region.counts.processed)
            : std::numeric_limits<double>::quiet_NaN();
    summary_csv
        << options.run << ',' << options.beam_energy_gev << ',' << region.key
        << ',' << crystal_list_string(region.crystals) << ','
        << crystal_list_string(region.excluded_crystals) << ','
        << region.crystals.size() + region.excluded_crystals.size() << ','
        << region.crystals.size() << ','
        << region.crystals.size() * kSipmsPerCrystal << ','
        << region.enabled_channels << ',' << region.counts.processed << ','
        << region.counts.selected << ',' << selected_fraction << ','
        << region.counts.reject_num_samples << ','
        << region.counts.reject_bad_channel << ','
        << region.counts.reject_tot << ',' << region.counts.reject_hamming
        << ',' << region.counts.reject_saturation << ','
        << static_cast<int>(region.fit.valid) << ','
        << fit_performance_label(region.fit) << ',' << region.fit.status << ','
        << region.fit.covariance_status << ',' << region.fit.entries << ','
        << region.fit.entries_in_range << ',' << region.fit.mean << ','
        << region.fit.mean_error << ',' << region.fit.sigma << ','
        << region.fit.sigma_error << ',' << fit_resolution(region.fit) << ','
        << region.fit.chi2_ndf << ',' << region.fit.range_low << ','
        << region.fit.range_high << ',' << region.region_gev_per_signal << ','
        << reference_region.key << ',' << result.reference_gev_per_signal << ','
        << region.fit.mean * region.region_gev_per_signal << ','
        << region.fit.mean * result.reference_gev_per_signal << ','
        << safe_ratio(region.fit.mean, reference_region.fit.mean) << ','
        << region.common_reference_signals.size() << ','
        << static_cast<int>(region.common_reference_fit.valid) << ','
        << fit_performance_label(region.common_reference_fit) << ','
        << region.common_reference_fit.mean << ','
        << region.common_reference_fit.sigma << ','
        << fit_resolution(region.common_reference_fit) << ','
        << safe_ratio(region.common_reference_fit.mean, common_reference)
        << '\n';
  }
  summary_csv.close();
  require_output_stream(summary_csv, summary_csv_path);

  if (result.cog.enabled) {
    const std::string cog_path =
        join_path({options.output, "cog_summary.csv"});
    std::ofstream cog_output(cog_path);
    cog_output
        << "run,region,reference_region,cog_log_weight,cog_cut_nsigma,"
           "reference_quality_events,cog_valid_events,cog_selected_events,"
           "cog_valid_fraction,cog_cut_efficiency,cog_x_mean,"
           "cog_x_mean_error,cog_x_sigma,cog_x_sigma_error,"
           "cog_x_chi2_ndf,cog_x_fit_performance,cog_x_fit_status,"
           "cog_x_fit_covariance_status,cog_y_mean,cog_y_mean_error,"
           "cog_y_sigma,cog_y_sigma_error,cog_y_chi2_ndf,"
           "cog_y_fit_performance,cog_y_fit_status,"
           "cog_y_fit_covariance_status,reference_quality_precut_events,"
           "reference_quality_precut_fit_performance,"
           "reference_quality_precut_peak_mean,"
           "reference_quality_precut_peak_sigma,"
           "reference_quality_precut_sigma_over_mean,cog_cut_events,"
           "cog_cut_fit_performance,"
           "cog_cut_peak_mean,cog_cut_peak_sigma,"
           "cog_cut_sigma_over_mean,uncut_reference_gev_per_signal,"
           "cog_cut_reference_gev_per_signal,"
           "cog_cut_peak_with_uncut_scale_gev\n";
    cog_output << std::setprecision(12);
    for (const auto& region : result.regions) {
      cog_output
          << options.run << ',' << region.key << ',' << reference_region.key
          << ',' << options.cog_log_weight << ',' << options.cog_cut_nsigma
          << ',' << result.cog.reference_quality_events << ','
          << result.cog.valid_events << ',' << result.cog.selected_events
          << ','
          << safe_ratio(static_cast<double>(result.cog.valid_events),
                        static_cast<double>(
                            result.cog.reference_quality_events))
          << ','
          << safe_ratio(static_cast<double>(result.cog.selected_events),
                        static_cast<double>(result.cog.valid_events))
          << ',' << result.cog.x_fit.mean << ','
          << result.cog.x_fit.mean_error << ',' << result.cog.x_fit.sigma
          << ',' << result.cog.x_fit.sigma_error << ','
          << result.cog.x_fit.chi2_ndf << ','
          << fit_performance_label(result.cog.x_fit) << ','
          << result.cog.x_fit.status << ','
          << result.cog.x_fit.covariance_status << ','
          << result.cog.y_fit.mean << ',' << result.cog.y_fit.mean_error << ','
          << result.cog.y_fit.sigma << ',' << result.cog.y_fit.sigma_error
          << ',' << result.cog.y_fit.chi2_ndf << ','
          << fit_performance_label(result.cog.y_fit) << ','
          << result.cog.y_fit.status << ','
          << result.cog.y_fit.covariance_status << ','
          << region.common_reference_signals.size() << ','
          << fit_performance_label(region.common_reference_fit) << ','
          << region.common_reference_fit.mean << ','
          << region.common_reference_fit.sigma << ','
          << fit_resolution(region.common_reference_fit) << ','
          << region.cog_cut_signals.size() << ','
          << fit_performance_label(region.cog_cut_fit) << ','
          << region.cog_cut_fit.mean << ',' << region.cog_cut_fit.sigma << ','
          << fit_resolution(region.cog_cut_fit) << ','
          << result.reference_gev_per_signal << ','
          << result.cog.cut_reference_gev_per_signal << ','
          << region.cog_cut_fit.mean * result.reference_gev_per_signal
          << '\n';
    }
    cog_output.close();
    require_output_stream(cog_output, cog_path);
  }

  const std::string usage_path =
      join_path({options.output, "channel_usage.csv"});
  std::ofstream usage(usage_path);
  usage
      << "detector_channel,crystal,sipm,hardware_channel,fpga,asic,connector,"
         "calibration_run,calibration_coefficient,fit_sigma_over_mean,"
         "fit_performance,fit_valid,coefficient_recommended,channel_policy,"
         "enabled,selection_reason,enabled_channels_in_crystal,"
         "missing_channel_correction,effective_signal_coefficient,"
         "effective_gev_per_adc_count\n";
  usage << std::setprecision(12);
  for (const auto& channel : channels) {
    const std::size_t crystal =
        static_cast<std::size_t>(channel.map.crystal);
    const double correction = result.correction_per_crystal[crystal];
    const double effective =
        channel.enabled
            ? channel.coefficient * correction
            : std::numeric_limits<double>::quiet_NaN();
    usage << channel.detector_channel << ',' << channel.map.crystal << ','
          << channel.map.sipm << ',' << channel.map.channel << ','
          << channel.map.fpga << ',' << channel.map.asic << ','
          << channel.map.connector << ',' << channel.calibration_run << ','
          << channel.coefficient << ',' << channel.fractional_resolution << ','
          << channel.fit_performance << ','
          << static_cast<int>(channel.fit_valid) << ','
          << static_cast<int>(channel.coefficient_recommended) << ','
          << channel_policy_name(options.channel_policy) << ','
          << static_cast<int>(channel.enabled) << ','
          << channel.exclusion_reason << ','
          << result.enabled_per_crystal[crystal] << ',' << correction << ','
          << effective << ',' << effective * result.reference_gev_per_signal
          << '\n';
  }
  usage.close();
  require_output_stream(usage, usage_path);

  const std::string text_path = join_path({options.output, "summary.txt"});
  std::ofstream text_output(text_path);
  text_output << std::setprecision(10)
              << "Run energy reconstruction summary\n"
              << "run: " << options.run << '\n'
              << "input: " << result.input_file << '\n'
              << "tree: " << options.tree << '\n'
              << "mapping: " << options.mapping << '\n'
              << "relative calibration: " << options.calibration << '\n'
              << "known beam energy: " << options.beam_energy_gev << " GeV\n"
              << "central crystal: " << options.central_crystal << '\n'
              << "central 3x3 crystals: "
              << crystal_list_string(options.cluster_crystals, ',') << '\n'
              << "integration window: [" << options.window_start << ','
              << options.window_end << "] inclusive ("
              << options.window_end - options.window_start + 1
              << " samples)\n"
              << "pedestal: mean of ADC samples 0-"
              << options.pedestal_samples - 1
              << ", subtracted from every integrated sample\n"
              << "channel policy: "
              << channel_policy_name(options.channel_policy) << '\n'
              << "maximum channel sigma/mean: ";
  if (std::isfinite(options.max_channel_resolution)) {
    text_output << options.max_channel_resolution;
  } else {
    text_output << "none";
  }
  text_output
      << '\n'
      << "event quality: scope-specific common mask over enabled channels; "
         "good flag, ToT=0, hamming=0, ADC<1023 for all 20 samples\n"
      << "quality rejection counters overlap and must not be added\n"
      << "missing-channel correction: each crystal sum is multiplied once "
         "by 16/N_enabled\n"
      << "empty-crystal policy: "
      << (options.exclude_empty_crystals
              ? "exclude zero-channel crystals from requested regions"
              : "fail if any requested crystal has zero enabled channels")
      << '\n'
      << "processed entries: " << result.processed_entries << '/'
      << result.total_entries << '\n'
      << "reference region: " << reference_region.key << " ["
      << crystal_list_string(reference_region.crystals, ',') << "]\n"
      << "primary absolute scale: " << result.reference_gev_per_signal
      << " GeV per corrected integrated-ADC count, defined by the reference "
         "region right-peak Gaussian\n"
      << "region-specific scales are also reported as diagnostics; each "
         "closes its own Run "
      << options.run << " peak to " << options.beam_energy_gev << " GeV\n\n";

  for (int crystal = 0; crystal < kNumberOfCrystals; ++crystal) {
    const int enabled =
        result.enabled_per_crystal[static_cast<std::size_t>(crystal)];
    if (enabled != kSipmsPerCrystal) {
      text_output << "crystal " << crystal << " enabled channels: " << enabled
                  << "/16; correction: ";
      if (enabled == 0) {
        text_output << "unavailable (crystal excluded from reference)\n";
      } else {
        text_output << result.correction_per_crystal[
                           static_cast<std::size_t>(crystal)]
                    << '\n';
      }
    }
  }
  text_output << '\n';
  for (const auto& region : result.regions) {
    text_output
        << region.label << " [" << crystal_list_string(region.crystals, ',')
        << "]";
    if (!region.excluded_crystals.empty()) {
      text_output << "; excluded crystals ["
                  << crystal_list_string(region.excluded_crystals, ',') << ']';
    }
    text_output
        << '\n'
        << "  enabled channels: " << region.enabled_channels << '/'
        << region.crystals.size() * kSipmsPerCrystal << '\n'
        << "  selected: " << region.counts.selected << '/'
        << region.counts.processed << '\n'
        << "  rejection counters: short="
        << region.counts.reject_num_samples
        << ", bad_channel=" << region.counts.reject_bad_channel
        << ", ToT=" << region.counts.reject_tot
        << ", hamming=" << region.counts.reject_hamming
        << ", saturation=" << region.counts.reject_saturation << '\n'
        << "  Gaussian fit: " << fit_performance_label(region.fit)
        << ", status=" << region.fit.status << ", mean=" << region.fit.mean
        << " +/- " << region.fit.mean_error << ", sigma=" << region.fit.sigma
        << " +/- " << region.fit.sigma_error
        << ", sigma/mean=" << fit_resolution(region.fit)
        << ", chi2/ndf=" << region.fit.chi2_ndf << '\n'
        << "  region-specific absolute scale: "
        << region.region_gev_per_signal << " GeV/signal\n"
        << "  peak with reference scale: "
        << region.fit.mean * result.reference_gev_per_signal
        << " GeV; scope-specific peak ratio (different event masks)="
        << safe_ratio(region.fit.mean, result.regions.back().fit.mean) << '\n'
        << "  common reference-selected fit (preferred containment comparison): "
           "mean="
        << region.common_reference_fit.mean
        << ", sigma/mean=" << fit_resolution(region.common_reference_fit)
        << ", containment="
        << safe_ratio(region.common_reference_fit.mean,
                      result.regions.back().common_reference_fit.mean)
        << "\n\n";
  }
  if (result.cog.enabled) {
    text_output
        << "Center-of-gravity position selection\n"
        << "  coordinates: x=crystal%5, y=crystal/5 (crystal-index units)\n"
        << "  weight: max(0, " << options.cog_log_weight
        << " + log(E_crystal/E_positive_total))\n"
        << "  corrected crystal signals use the same relative calibration "
           "and 16/N_enabled factor as the energy sum\n"
        << "  non-positive crystal signals are set to zero for the COG only; "
           "the signed energy sums are unchanged\n"
        << "  COG candidates: reference-quality ADC events = "
        << result.cog.reference_quality_events << '\n'
        << "  valid COG events: " << result.cog.valid_events << " ("
        << 100.0 * safe_ratio(
               static_cast<double>(result.cog.valid_events),
               static_cast<double>(result.cog.reference_quality_events))
        << "%)\n"
        << "  x Gaussian (" << fit_performance_label(result.cog.x_fit)
        << "): mean=" << result.cog.x_fit.mean
        << " +/- " << result.cog.x_fit.mean_error
        << ", sigma=" << result.cog.x_fit.sigma
        << " +/- " << result.cog.x_fit.sigma_error
        << ", chi2/ndf=" << result.cog.x_fit.chi2_ndf << '\n'
        << "  y Gaussian (" << fit_performance_label(result.cog.y_fit)
        << "): mean=" << result.cog.y_fit.mean
        << " +/- " << result.cog.y_fit.mean_error
        << ", sigma=" << result.cog.y_fit.sigma
        << " +/- " << result.cog.y_fit.sigma_error
        << ", chi2/ndf=" << result.cog.y_fit.chi2_ndf << '\n'
        << "  rectangular cut: |x-mean_x| <= " << options.cog_cut_nsigma
        << "*sigma_x and |y-mean_y| <= " << options.cog_cut_nsigma
        << "*sigma_y\n"
        << "  selected COG events: " << result.cog.selected_events << " ("
        << 100.0 * safe_ratio(
               static_cast<double>(result.cog.selected_events),
               static_cast<double>(result.cog.valid_events))
        << "% of valid COG events)\n"
        << "  cut-selected reference absolute scale: "
        << result.cog.cut_reference_gev_per_signal << " GeV/signal\n";
    for (const auto& region : result.regions) {
      text_output
          << "  " << region.key << " after COG cut: N="
          << region.cog_cut_signals.size()
          << ", fit=" << fit_performance_label(region.cog_cut_fit)
          << ", mean=" << region.cog_cut_fit.mean
          << ", sigma=" << region.cog_cut_fit.sigma
          << ", sigma/mean=" << fit_resolution(region.cog_cut_fit)
          << ", chi2/ndf=" << region.cog_cut_fit.chi2_ndf << '\n';
    }
    text_output << '\n';
  }
  text_output
      << "Caveat: Run " << options.run
      << " defines the absolute scale at one beam energy. Linearity and "
         "energy dependence require additional beam-energy runs. Events with "
         "any ToT response in a reconstruction scope are excluded from this "
         "ADC-only result. A zero-channel crystal cannot receive a 16/N "
         "correction and is omitted only when explicitly requested.\n";
  text_output.close();
  require_output_stream(text_output, text_path);
}

std::pair<double, double> display_range(const std::vector<double>& values,
                                        const GaussianFitResult& fit,
                                        const double scale = 1.0) {
  if (values.empty() || !(scale > 0.0)) {
    return {0.0, 1.0};
  }
  double low = quantile(values, 0.001);
  double high = quantile(values, 0.999);
  if (fit.valid) {
    low = std::min(low, fit.range_low - 0.5 * fit.sigma);
    high = std::max(high, fit.range_high + 0.5 * fit.sigma);
  }
  if (!(high > low)) {
    low -= 1.0;
    high += 1.0;
  }
  const double margin = 0.04 * (high - low);
  return {(low - margin) * scale, (high + margin) * scale};
}

void write_root_outputs(
    TFile& output,
    const ReconstructionOptions& options,
    const std::vector<CalibrationChannel>& channels,
    const AnalysisResult& result) {
  output.cd();
  TTree metadata("metadata", "Energy reconstruction configuration");
  int run = options.run;
  int central_crystal = options.central_crystal;
  int window_start = options.window_start;
  int window_end = options.window_end;
  int pedestal_samples = options.pedestal_samples;
  double beam_energy_gev = options.beam_energy_gev;
  double fit_window_sigma = options.fit_window_sigma;
  double max_channel_resolution = options.max_channel_resolution;
  double reference_absolute_scale = result.reference_gev_per_signal;
  Bool_t cog_enabled = result.cog.enabled;
  double cog_log_weight = options.cog_log_weight;
  double cog_cut_nsigma = options.cog_cut_nsigma;
  double cog_x_mean = result.cog.x_fit.mean;
  double cog_x_mean_error = result.cog.x_fit.mean_error;
  double cog_x_sigma = result.cog.x_fit.sigma;
  double cog_x_sigma_error = result.cog.x_fit.sigma_error;
  double cog_x_chi2_ndf = result.cog.x_fit.chi2_ndf;
  int cog_x_fit_status = result.cog.x_fit.status;
  int cog_x_fit_covariance_status = result.cog.x_fit.covariance_status;
  int cog_x_fit_performance = fit_performance_code(result.cog.x_fit);
  double cog_y_mean = result.cog.y_fit.mean;
  double cog_y_mean_error = result.cog.y_fit.mean_error;
  double cog_y_sigma = result.cog.y_fit.sigma;
  double cog_y_sigma_error = result.cog.y_fit.sigma_error;
  double cog_y_chi2_ndf = result.cog.y_fit.chi2_ndf;
  int cog_y_fit_status = result.cog.y_fit.status;
  int cog_y_fit_covariance_status = result.cog.y_fit.covariance_status;
  int cog_y_fit_performance = fit_performance_code(result.cog.y_fit);
  long long cog_reference_quality_events =
      result.cog.reference_quality_events;
  long long cog_valid_events = result.cog.valid_events;
  long long cog_selected_events = result.cog.selected_events;
  double cog_cut_reference_gev_per_signal =
      result.cog.cut_reference_gev_per_signal;
  long long total_entries = result.total_entries;
  long long processed_entries = result.processed_entries;
  Bool_t calibration_mismatch_allowed = options.allow_calibration_mismatch;
  Bool_t empty_crystals_excluded = options.exclude_empty_crystals;
  char cluster_crystals[128] = {};
  char reference_region[128] = {};
  char reference_crystals[128] = {};
  char excluded_crystals[128] = {};
  char channel_policy[32] = {};
  char mapping_path[1024] = {};
  char calibration_path[1024] = {};
  char input_path[1024] = {};
  std::snprintf(cluster_crystals, sizeof(cluster_crystals), "%s",
                crystal_list_string(options.cluster_crystals, ',').c_str());
  const RegionResult& reference = result.regions.back();
  std::snprintf(reference_region, sizeof(reference_region), "%s",
                reference.key.c_str());
  std::snprintf(reference_crystals, sizeof(reference_crystals), "%s",
                crystal_list_string(reference.crystals, ',').c_str());
  std::snprintf(excluded_crystals, sizeof(excluded_crystals), "%s",
                crystal_list_string(reference.excluded_crystals, ',').c_str());
  std::snprintf(channel_policy, sizeof(channel_policy), "%s",
                channel_policy_name(options.channel_policy));
  std::snprintf(mapping_path, sizeof(mapping_path), "%s",
                options.mapping.c_str());
  std::snprintf(calibration_path, sizeof(calibration_path), "%s",
                options.calibration.c_str());
  std::snprintf(input_path, sizeof(input_path), "%s",
                result.input_file.c_str());
  metadata.Branch("run", &run, "run/I");
  metadata.Branch("central_crystal", &central_crystal,
                  "central_crystal/I");
  metadata.Branch("window_start", &window_start, "window_start/I");
  metadata.Branch("window_end", &window_end, "window_end/I");
  metadata.Branch("pedestal_samples", &pedestal_samples,
                  "pedestal_samples/I");
  metadata.Branch("beam_energy_gev", &beam_energy_gev,
                  "beam_energy_gev/D");
  metadata.Branch("fit_window_sigma", &fit_window_sigma,
                  "fit_window_sigma/D");
  metadata.Branch("max_channel_resolution", &max_channel_resolution,
                  "max_channel_resolution/D");
  metadata.Branch("reference_gev_per_signal", &reference_absolute_scale,
                  "reference_gev_per_signal/D");
  metadata.Branch("cog_enabled", &cog_enabled, "cog_enabled/O");
  metadata.Branch("cog_log_weight", &cog_log_weight, "cog_log_weight/D");
  metadata.Branch("cog_cut_nsigma", &cog_cut_nsigma,
                  "cog_cut_nsigma/D");
  metadata.Branch("cog_x_mean", &cog_x_mean, "cog_x_mean/D");
  metadata.Branch("cog_x_mean_error", &cog_x_mean_error,
                  "cog_x_mean_error/D");
  metadata.Branch("cog_x_sigma", &cog_x_sigma, "cog_x_sigma/D");
  metadata.Branch("cog_x_sigma_error", &cog_x_sigma_error,
                  "cog_x_sigma_error/D");
  metadata.Branch("cog_x_chi2_ndf", &cog_x_chi2_ndf,
                  "cog_x_chi2_ndf/D");
  metadata.Branch("cog_x_fit_status", &cog_x_fit_status,
                  "cog_x_fit_status/I");
  metadata.Branch("cog_x_fit_covariance_status",
                  &cog_x_fit_covariance_status,
                  "cog_x_fit_covariance_status/I");
  metadata.Branch("cog_x_fit_performance", &cog_x_fit_performance,
                  "cog_x_fit_performance/I");
  metadata.Branch("cog_y_mean", &cog_y_mean, "cog_y_mean/D");
  metadata.Branch("cog_y_mean_error", &cog_y_mean_error,
                  "cog_y_mean_error/D");
  metadata.Branch("cog_y_sigma", &cog_y_sigma, "cog_y_sigma/D");
  metadata.Branch("cog_y_sigma_error", &cog_y_sigma_error,
                  "cog_y_sigma_error/D");
  metadata.Branch("cog_y_chi2_ndf", &cog_y_chi2_ndf,
                  "cog_y_chi2_ndf/D");
  metadata.Branch("cog_y_fit_status", &cog_y_fit_status,
                  "cog_y_fit_status/I");
  metadata.Branch("cog_y_fit_covariance_status",
                  &cog_y_fit_covariance_status,
                  "cog_y_fit_covariance_status/I");
  metadata.Branch("cog_y_fit_performance", &cog_y_fit_performance,
                  "cog_y_fit_performance/I");
  metadata.Branch("cog_reference_quality_events",
                  &cog_reference_quality_events,
                  "cog_reference_quality_events/L");
  metadata.Branch("cog_valid_events", &cog_valid_events,
                  "cog_valid_events/L");
  metadata.Branch("cog_selected_events", &cog_selected_events,
                  "cog_selected_events/L");
  metadata.Branch("cog_cut_reference_gev_per_signal",
                  &cog_cut_reference_gev_per_signal,
                  "cog_cut_reference_gev_per_signal/D");
  metadata.Branch("total_entries", &total_entries, "total_entries/L");
  metadata.Branch("processed_entries", &processed_entries,
                  "processed_entries/L");
  metadata.Branch("calibration_mismatch_allowed",
                  &calibration_mismatch_allowed,
                  "calibration_mismatch_allowed/O");
  metadata.Branch("empty_crystals_excluded", &empty_crystals_excluded,
                  "empty_crystals_excluded/O");
  metadata.Branch("cluster_crystals", cluster_crystals,
                  "cluster_crystals/C");
  metadata.Branch("reference_region", reference_region,
                  "reference_region/C");
  metadata.Branch("reference_crystals", reference_crystals,
                  "reference_crystals/C");
  metadata.Branch("excluded_crystals", excluded_crystals,
                  "excluded_crystals/C");
  metadata.Branch("channel_policy", channel_policy, "channel_policy/C");
  metadata.Branch("mapping_path", mapping_path, "mapping_path/C");
  metadata.Branch("calibration_path", calibration_path,
                  "calibration_path/C");
  metadata.Branch("input_path", input_path, "input_path/C");
  metadata.Fill();
  metadata.Write();

  TTree events("events", "Run energy reconstruction per event");
  std::uint32_t event_number = 0;
  Bool_t selected_central = false;
  Bool_t selected_cluster3x3 = false;
  Bool_t selected_reference = false;
  Bool_t cog_valid = false;
  Bool_t selected_cog = false;
  double cog_x = std::numeric_limits<double>::quiet_NaN();
  double cog_y = std::numeric_limits<double>::quiet_NaN();
  double cog_total_signal = 0.0;
  double cog_total_weight = 0.0;
  int cog_contributing_crystals = 0;
  double signal_central = 0.0;
  double signal_cluster3x3 = 0.0;
  double signal_reference = 0.0;
  double energy_reference_scale_central_gev = 0.0;
  double energy_reference_scale_cluster3x3_gev = 0.0;
  double energy_reference_scale_reference_gev = 0.0;
  double energy_region_scale_central_gev = 0.0;
  double energy_region_scale_cluster3x3_gev = 0.0;
  double energy_region_scale_reference_gev = 0.0;
  events.Branch("event_number", &event_number, "event_number/i");
  events.Branch("selected_central", &selected_central,
                "selected_central/O");
  events.Branch("selected_cluster3x3", &selected_cluster3x3,
                "selected_cluster3x3/O");
  events.Branch("selected_reference", &selected_reference,
                "selected_reference/O");
  events.Branch("cog_valid", &cog_valid, "cog_valid/O");
  events.Branch("selected_cog", &selected_cog, "selected_cog/O");
  events.Branch("cog_x", &cog_x, "cog_x/D");
  events.Branch("cog_y", &cog_y, "cog_y/D");
  events.Branch("cog_total_positive_signal", &cog_total_signal,
                "cog_total_positive_signal/D");
  events.Branch("cog_total_weight", &cog_total_weight,
                "cog_total_weight/D");
  events.Branch("cog_contributing_crystals", &cog_contributing_crystals,
                "cog_contributing_crystals/I");
  events.Branch("signal_central", &signal_central, "signal_central/D");
  events.Branch("signal_cluster3x3", &signal_cluster3x3,
                "signal_cluster3x3/D");
  events.Branch("signal_reference", &signal_reference,
                "signal_reference/D");
  events.Branch("energy_reference_scale_central_gev",
                &energy_reference_scale_central_gev,
                "energy_reference_scale_central_gev/D");
  events.Branch("energy_reference_scale_cluster3x3_gev",
                &energy_reference_scale_cluster3x3_gev,
                "energy_reference_scale_cluster3x3_gev/D");
  events.Branch("energy_reference_scale_reference_gev",
                &energy_reference_scale_reference_gev,
                "energy_reference_scale_reference_gev/D");
  events.Branch("energy_region_scale_central_gev",
                &energy_region_scale_central_gev,
                "energy_region_scale_central_gev/D");
  events.Branch("energy_region_scale_cluster3x3_gev",
                &energy_region_scale_cluster3x3_gev,
                "energy_region_scale_cluster3x3_gev/D");
  events.Branch("energy_region_scale_reference_gev",
                &energy_region_scale_reference_gev,
                "energy_region_scale_reference_gev/D");
  for (const auto& event : result.events) {
    event_number = event.event_number;
    selected_central = event.selected[0];
    selected_cluster3x3 = event.selected[1];
    selected_reference = event.selected[2];
    cog_valid = event.cog.valid;
    selected_cog = event.cog_selected;
    cog_x = event.cog.x;
    cog_y = event.cog.y;
    cog_total_signal = event.cog.total_signal;
    cog_total_weight = event.cog.total_weight;
    cog_contributing_crystals = event.cog.contributing_crystals;
    signal_central = event.signal[0];
    signal_cluster3x3 = event.signal[1];
    signal_reference = event.signal[2];
    energy_reference_scale_central_gev =
        signal_central * result.reference_gev_per_signal;
    energy_reference_scale_cluster3x3_gev =
        signal_cluster3x3 * result.reference_gev_per_signal;
    energy_reference_scale_reference_gev =
        signal_reference * result.reference_gev_per_signal;
    energy_region_scale_central_gev =
        signal_central * result.regions[0].region_gev_per_signal;
    energy_region_scale_cluster3x3_gev =
        signal_cluster3x3 * result.regions[1].region_gev_per_signal;
    energy_region_scale_reference_gev =
        signal_reference * result.regions[2].region_gev_per_signal;
    events.Fill();
  }
  events.Write();

  TTree summary("summary", "Reconstruction region summary");
  char region_name[32] = {};
  char region_excluded_crystals[128] = {};
  int requested_crystals = 0;
  int active_crystals = 0;
  int nominal_active_channels = 0;
  int enabled_channels = 0;
  long long selected_events = 0;
  long long reject_num_samples = 0;
  long long reject_bad_channel = 0;
  long long reject_tot = 0;
  long long reject_hamming = 0;
  long long reject_saturation = 0;
  Bool_t fit_valid = false;
  int fit_performance = 0;
  int fit_status = 0;
  double fit_mean = 0.0;
  double fit_mean_error = 0.0;
  double fit_sigma = 0.0;
  double fit_sigma_error = 0.0;
  double fit_sigma_over_mean = 0.0;
  double fit_chi2_ndf = 0.0;
  double region_gev_per_signal = 0.0;
  double reference_gev_per_signal = result.reference_gev_per_signal;
  double reference_scale_peak_gev = 0.0;
  Bool_t common_fit_valid = false;
  int common_fit_performance = 0;
  double common_fit_mean = 0.0;
  double common_fit_sigma = 0.0;
  double common_fit_sigma_over_mean = 0.0;
  double scope_peak_containment = 0.0;
  double common_peak_containment = 0.0;
  long long cog_cut_events = 0;
  Bool_t cog_cut_fit_valid = false;
  int cog_cut_fit_performance = 0;
  int cog_cut_fit_status = 0;
  double cog_cut_fit_mean = 0.0;
  double cog_cut_fit_sigma = 0.0;
  double cog_cut_fit_sigma_over_mean = 0.0;
  double cog_cut_fit_chi2_ndf = 0.0;
  double cog_cut_peak_with_uncut_reference_scale_gev = 0.0;
  double cog_cut_peak_with_cut_reference_scale_gev = 0.0;
  summary.Branch("region", region_name, "region/C");
  summary.Branch("excluded_crystals", region_excluded_crystals,
                 "excluded_crystals/C");
  summary.Branch("requested_crystals", &requested_crystals,
                 "requested_crystals/I");
  summary.Branch("active_crystals", &active_crystals,
                 "active_crystals/I");
  summary.Branch("nominal_active_channels", &nominal_active_channels,
                 "nominal_active_channels/I");
  summary.Branch("enabled_channels", &enabled_channels,
                 "enabled_channels/I");
  summary.Branch("selected_events", &selected_events,
                 "selected_events/L");
  summary.Branch("reject_num_samples", &reject_num_samples,
                 "reject_num_samples/L");
  summary.Branch("reject_bad_channel", &reject_bad_channel,
                 "reject_bad_channel/L");
  summary.Branch("reject_tot", &reject_tot, "reject_tot/L");
  summary.Branch("reject_hamming", &reject_hamming, "reject_hamming/L");
  summary.Branch("reject_saturation", &reject_saturation,
                 "reject_saturation/L");
  summary.Branch("fit_valid", &fit_valid, "fit_valid/O");
  summary.Branch("fit_performance", &fit_performance,
                 "fit_performance/I");
  summary.Branch("fit_status", &fit_status, "fit_status/I");
  summary.Branch("fit_mean", &fit_mean, "fit_mean/D");
  summary.Branch("fit_mean_error", &fit_mean_error, "fit_mean_error/D");
  summary.Branch("fit_sigma", &fit_sigma, "fit_sigma/D");
  summary.Branch("fit_sigma_error", &fit_sigma_error, "fit_sigma_error/D");
  summary.Branch("fit_sigma_over_mean", &fit_sigma_over_mean,
                 "fit_sigma_over_mean/D");
  summary.Branch("fit_chi2_ndf", &fit_chi2_ndf, "fit_chi2_ndf/D");
  summary.Branch("region_gev_per_signal", &region_gev_per_signal,
                 "region_gev_per_signal/D");
  summary.Branch("reference_gev_per_signal", &reference_gev_per_signal,
                 "reference_gev_per_signal/D");
  summary.Branch("reference_scale_peak_gev", &reference_scale_peak_gev,
                 "reference_scale_peak_gev/D");
  summary.Branch("common_fit_valid", &common_fit_valid,
                 "common_fit_valid/O");
  summary.Branch("common_fit_performance", &common_fit_performance,
                 "common_fit_performance/I");
  summary.Branch("common_fit_mean", &common_fit_mean,
                 "common_fit_mean/D");
  summary.Branch("common_fit_sigma", &common_fit_sigma,
                 "common_fit_sigma/D");
  summary.Branch("common_fit_sigma_over_mean",
                 &common_fit_sigma_over_mean,
                 "common_fit_sigma_over_mean/D");
  summary.Branch("scope_peak_containment", &scope_peak_containment,
                 "scope_peak_containment/D");
  summary.Branch("common_peak_containment", &common_peak_containment,
                 "common_peak_containment/D");
  summary.Branch("cog_cut_events", &cog_cut_events, "cog_cut_events/L");
  summary.Branch("cog_cut_fit_valid", &cog_cut_fit_valid,
                 "cog_cut_fit_valid/O");
  summary.Branch("cog_cut_fit_performance", &cog_cut_fit_performance,
                 "cog_cut_fit_performance/I");
  summary.Branch("cog_cut_fit_status", &cog_cut_fit_status,
                 "cog_cut_fit_status/I");
  summary.Branch("cog_cut_fit_mean", &cog_cut_fit_mean,
                 "cog_cut_fit_mean/D");
  summary.Branch("cog_cut_fit_sigma", &cog_cut_fit_sigma,
                 "cog_cut_fit_sigma/D");
  summary.Branch("cog_cut_fit_sigma_over_mean",
                 &cog_cut_fit_sigma_over_mean,
                 "cog_cut_fit_sigma_over_mean/D");
  summary.Branch("cog_cut_fit_chi2_ndf", &cog_cut_fit_chi2_ndf,
                 "cog_cut_fit_chi2_ndf/D");
  summary.Branch("cog_cut_peak_with_uncut_reference_scale_gev",
                 &cog_cut_peak_with_uncut_reference_scale_gev,
                 "cog_cut_peak_with_uncut_reference_scale_gev/D");
  summary.Branch("cog_cut_peak_with_cut_reference_scale_gev",
                 &cog_cut_peak_with_cut_reference_scale_gev,
                 "cog_cut_peak_with_cut_reference_scale_gev/D");
  for (const auto& region : result.regions) {
    std::snprintf(region_name, sizeof(region_name), "%s", region.key.c_str());
    std::snprintf(region_excluded_crystals,
                  sizeof(region_excluded_crystals), "%s",
                  crystal_list_string(region.excluded_crystals, ',').c_str());
    requested_crystals = static_cast<int>(
        region.crystals.size() + region.excluded_crystals.size());
    active_crystals = static_cast<int>(region.crystals.size());
    nominal_active_channels = active_crystals * kSipmsPerCrystal;
    enabled_channels = region.enabled_channels;
    selected_events = region.counts.selected;
    reject_num_samples = region.counts.reject_num_samples;
    reject_bad_channel = region.counts.reject_bad_channel;
    reject_tot = region.counts.reject_tot;
    reject_hamming = region.counts.reject_hamming;
    reject_saturation = region.counts.reject_saturation;
    fit_valid = region.fit.valid;
    fit_performance = fit_performance_code(region.fit);
    fit_status = region.fit.status;
    fit_mean = region.fit.mean;
    fit_mean_error = region.fit.mean_error;
    fit_sigma = region.fit.sigma;
    fit_sigma_error = region.fit.sigma_error;
    fit_sigma_over_mean = fit_resolution(region.fit);
    fit_chi2_ndf = region.fit.chi2_ndf;
    region_gev_per_signal = region.region_gev_per_signal;
    reference_scale_peak_gev = fit_mean * reference_gev_per_signal;
    common_fit_valid = region.common_reference_fit.valid;
    common_fit_performance = fit_performance_code(region.common_reference_fit);
    common_fit_mean = region.common_reference_fit.mean;
    common_fit_sigma = region.common_reference_fit.sigma;
    common_fit_sigma_over_mean = fit_resolution(region.common_reference_fit);
    scope_peak_containment =
        safe_ratio(region.fit.mean, result.regions.back().fit.mean);
    common_peak_containment = safe_ratio(
        region.common_reference_fit.mean,
        result.regions.back().common_reference_fit.mean);
    cog_cut_events = static_cast<long long>(region.cog_cut_signals.size());
    cog_cut_fit_valid = region.cog_cut_fit.valid;
    cog_cut_fit_performance = fit_performance_code(region.cog_cut_fit);
    cog_cut_fit_status = region.cog_cut_fit.status;
    cog_cut_fit_mean = region.cog_cut_fit.mean;
    cog_cut_fit_sigma = region.cog_cut_fit.sigma;
    cog_cut_fit_sigma_over_mean = fit_resolution(region.cog_cut_fit);
    cog_cut_fit_chi2_ndf = region.cog_cut_fit.chi2_ndf;
    cog_cut_peak_with_uncut_reference_scale_gev =
        region.cog_cut_fit.mean * result.reference_gev_per_signal;
    cog_cut_peak_with_cut_reference_scale_gev =
        region.cog_cut_fit.mean * result.cog.cut_reference_gev_per_signal;
    summary.Fill();
  }
  summary.Write();

  TTree channel_usage("channel_usage", "Calibration channel usage");
  int detector_channel = 0;
  int crystal = 0;
  int sipm = 0;
  int hardware_channel = 0;
  Bool_t enabled = false;
  Bool_t recommended = false;
  Bool_t calibration_fit_valid = false;
  int calibration_fit_performance = 0;
  double coefficient = 0.0;
  double channel_resolution = 0.0;
  int enabled_in_crystal = 0;
  double missing_correction = 0.0;
  double effective_coefficient = 0.0;
  double effective_gev_per_adc_count = 0.0;
  char selection_reason[64] = {};
  channel_usage.Branch("detector_channel", &detector_channel,
                       "detector_channel/I");
  channel_usage.Branch("crystal", &crystal, "crystal/I");
  channel_usage.Branch("sipm", &sipm, "sipm/I");
  channel_usage.Branch("hardware_channel", &hardware_channel,
                       "hardware_channel/I");
  channel_usage.Branch("enabled", &enabled, "enabled/O");
  channel_usage.Branch("recommended", &recommended, "recommended/O");
  channel_usage.Branch("calibration_fit_valid", &calibration_fit_valid,
                       "calibration_fit_valid/O");
  channel_usage.Branch("calibration_fit_performance",
                       &calibration_fit_performance,
                       "calibration_fit_performance/I");
  channel_usage.Branch("calibration_coefficient", &coefficient,
                       "calibration_coefficient/D");
  channel_usage.Branch("fit_sigma_over_mean", &channel_resolution,
                       "fit_sigma_over_mean/D");
  channel_usage.Branch("enabled_in_crystal", &enabled_in_crystal,
                       "enabled_in_crystal/I");
  channel_usage.Branch("missing_channel_correction", &missing_correction,
                       "missing_channel_correction/D");
  channel_usage.Branch("effective_signal_coefficient", &effective_coefficient,
                       "effective_signal_coefficient/D");
  channel_usage.Branch("effective_gev_per_adc_count",
                       &effective_gev_per_adc_count,
                       "effective_gev_per_adc_count/D");
  channel_usage.Branch("selection_reason", selection_reason,
                       "selection_reason/C");
  for (const auto& channel : channels) {
    detector_channel = channel.detector_channel;
    crystal = channel.map.crystal;
    sipm = channel.map.sipm;
    hardware_channel = channel.map.channel;
    enabled = channel.enabled;
    recommended = channel.coefficient_recommended;
    calibration_fit_valid = channel.fit_valid;
    calibration_fit_performance =
        channel.fit_performance == "recommended"
            ? 2
            : (channel.fit_performance == "provisional" ? 1 : 0);
    coefficient = channel.coefficient;
    channel_resolution = channel.fractional_resolution;
    enabled_in_crystal = result.enabled_per_crystal[
        static_cast<std::size_t>(crystal)];
    missing_correction = result.correction_per_crystal[
        static_cast<std::size_t>(crystal)];
    effective_coefficient = enabled ? coefficient * missing_correction
                                    : std::numeric_limits<double>::quiet_NaN();
    effective_gev_per_adc_count =
        effective_coefficient * result.reference_gev_per_signal;
    std::snprintf(selection_reason, sizeof(selection_reason), "%s",
                  channel.exclusion_reason.c_str());
    channel_usage.Fill();
  }
  channel_usage.Write();

  for (const auto& region : result.regions) {
    const auto range = display_range(region.signals, region.fit);
    TH1D signal_hist(
        ("signal_" + region.key).c_str(),
        (region.label + ";Corrected integrated ADC signal;Events").c_str(),
        120, range.first, range.second);
    const auto energy_range =
        display_range(region.signals, region.fit,
                      result.reference_gev_per_signal);
    TH1D energy_hist(
        ("energy_reference_scale_" + region.key).c_str(),
        (region.label + ";Reconstructed energy (GeV);Events").c_str(), 120,
        energy_range.first, energy_range.second);
    const auto region_energy_range =
        display_range(region.signals, region.fit,
                      region.region_gev_per_signal);
    TH1D region_energy_hist(
        ("energy_region_scale_" + region.key).c_str(),
        (region.label + ";Region-normalized energy (GeV);Events").c_str(),
        120, region_energy_range.first, region_energy_range.second);
    for (const double signal : region.signals) {
      signal_hist.Fill(signal);
      energy_hist.Fill(signal * result.reference_gev_per_signal);
      region_energy_hist.Fill(signal * region.region_gev_per_signal);
    }
    signal_hist.Write();
    energy_hist.Write();
    region_energy_hist.Write();
    if (region.fit.valid) {
      TF1 fit_model(("gaussian_fit_" + region.key).c_str(), "gaus",
                    region.fit.range_low, region.fit.range_high);
      const double display_amplitude =
          region.fit.histogram_bin_width > 0.0
              ? region.fit.amplitude * signal_hist.GetBinWidth(1) /
                    region.fit.histogram_bin_width
              : region.fit.amplitude;
      fit_model.SetParameters(display_amplitude, region.fit.mean,
                              region.fit.sigma);
      fit_model.Write();
    }
    if (result.cog.enabled) {
      const auto cog_range =
          display_range(region.cog_cut_signals, region.cog_cut_fit);
      TH1D cog_signal_hist(
          ("signal_cog_cut_" + region.key).c_str(),
          (region.label +
           ";Corrected integrated ADC signal after COG cut;Events")
              .c_str(),
          120, cog_range.first, cog_range.second);
      const auto cog_uncut_energy_range = display_range(
          region.cog_cut_signals, region.cog_cut_fit,
          result.reference_gev_per_signal);
      TH1D cog_uncut_energy_hist(
          ("energy_uncut_reference_scale_cog_cut_" + region.key).c_str(),
          (region.label + ";Energy after COG cut, using uncut reference scale "
                          "(GeV);Events")
              .c_str(),
          120, cog_uncut_energy_range.first, cog_uncut_energy_range.second);
      const auto cog_cut_energy_range = display_range(
          region.cog_cut_signals, region.cog_cut_fit,
          result.cog.cut_reference_gev_per_signal);
      TH1D cog_cut_energy_hist(
          ("energy_cog_cut_reference_scale_" + region.key).c_str(),
          (region.label +
           ";Energy after COG cut, using cut reference scale (GeV);Events")
              .c_str(),
          120, cog_cut_energy_range.first, cog_cut_energy_range.second);
      for (const double signal : region.cog_cut_signals) {
        cog_signal_hist.Fill(signal);
        cog_uncut_energy_hist.Fill(signal * result.reference_gev_per_signal);
        cog_cut_energy_hist.Fill(
            signal * result.cog.cut_reference_gev_per_signal);
      }
      cog_signal_hist.Write();
      cog_uncut_energy_hist.Write();
      cog_cut_energy_hist.Write();
      TF1 cog_fit_model(("gaussian_cog_cut_fit_" + region.key).c_str(),
                        "gaus", region.cog_cut_fit.range_low,
                        region.cog_cut_fit.range_high);
      const double cog_display_amplitude =
          region.cog_cut_fit.histogram_bin_width > 0.0
              ? region.cog_cut_fit.amplitude * cog_signal_hist.GetBinWidth(1) /
                    region.cog_cut_fit.histogram_bin_width
              : region.cog_cut_fit.amplitude;
      cog_fit_model.SetParameters(cog_display_amplitude,
                                  region.cog_cut_fit.mean,
                                  region.cog_cut_fit.sigma);
      cog_fit_model.Write();
    }
  }
}

std::unique_ptr<TH1D> make_normalized_histogram(
    const std::string& name,
    const std::string& title,
    const std::vector<double>& signals,
    const GaussianFitResult& fit,
    const double scale) {
  const auto range = display_range(signals, fit, scale);
  std::unique_ptr<TH1D> histogram(
      new TH1D(name.c_str(), title.c_str(), 100, range.first, range.second));
  for (const double signal : signals) {
    histogram->Fill(signal * scale);
  }
  const double integral = histogram->Integral();
  if (integral > 0.0) {
    histogram->Scale(1.0 / integral);
  }
  histogram->SetDirectory(nullptr);
  histogram->SetStats(false);
  histogram->SetFillColorAlpha(kAzure - 9, 0.65);
  histogram->SetLineColor(kBlue + 2);
  histogram->SetLineWidth(2);
  return histogram;
}

void draw_fit_page(TFile& output,
                   const ReconstructionOptions& options,
                   const AnalysisResult& result,
                   ReportWriter& report,
                   const int scale_mode,
                   const bool cog_cut = false) {
  output.cd();
  const bool is_energy = scale_mode != 0;
  const bool region_normalized = scale_mode == 2;
  const std::string base_canvas_name =
      scale_mode == 0
          ? "signal_peak_fits"
          : (region_normalized ? "region_normalized_energy_fits"
                               : "reconstructed_energy_fits");
  const std::string canvas_name =
      cog_cut ? "cog_cut_" + base_canvas_name : base_canvas_name;
  TCanvas canvas(canvas_name.c_str(), canvas_name.c_str(), 1800, 650);
  canvas.Divide(3, 1, 0.005, 0.005);
  std::vector<std::unique_ptr<TH1D>> histograms;
  std::vector<std::unique_ptr<TF1>> gaussians;
  std::vector<std::unique_ptr<TLine>> beam_lines;
  histograms.reserve(result.regions.size());
  gaussians.reserve(result.regions.size());
  beam_lines.reserve(result.regions.size());
  for (std::size_t index = 0; index < result.regions.size(); ++index) {
    const auto& region = result.regions[index];
    const std::vector<double>& signals =
        cog_cut ? region.cog_cut_signals : region.signals;
    const GaussianFitResult& fit =
        cog_cut ? region.cog_cut_fit : region.fit;
    const double scale =
        scale_mode == 0
            ? 1.0
            : (region_normalized
                   ? energy_reconstruction::absolute_scale(
                         options.beam_energy_gev, fit.mean)
                   : (cog_cut ? result.cog.cut_reference_gev_per_signal
                              : result.reference_gev_per_signal));
    canvas.cd(static_cast<int>(index + 1));
    gPad->SetGridy();
    gPad->SetLeftMargin(0.13);
    gPad->SetRightMargin(0.035);
    std::ostringstream title;
    title << "Run " << options.run << ": " << region.label
          << (cog_cut ? " after COG cut" : "") << ";"
          << (scale_mode == 0
                  ? "Cross-calibrated corrected signal"
                  : (region_normalized ? "Region-normalized energy (GeV)"
                                       : "Energy using " +
                                             result.regions.back().key +
                                             " scale (GeV)"))
          << ";Normalized events";
    histograms.push_back(make_normalized_histogram(
        canvas_name + "_" + region.key, title.str(), signals, fit, scale));
    TH1D& histogram = *histograms.back();
    histogram.SetMaximum(1.28 * histogram.GetMaximum());
    histogram.Draw("hist");

    TF1* gaussian_drawn = nullptr;
    if (fit.valid) {
      gaussians.emplace_back(new TF1(
          (canvas_name + "_gaussian_" + region.key).c_str(), "gaus",
          fit.range_low * scale, fit.range_high * scale));
      TF1& gaussian = *gaussians.back();
      const double display_low = histogram.GetXaxis()->GetXmin();
      const double display_high = histogram.GetXaxis()->GetXmax();
      const double raw_integral = static_cast<double>(std::count_if(
          signals.begin(), signals.end(),
          [scale, display_low, display_high](const double signal) {
            const double value = signal * scale;
            return value >= display_low && value < display_high;
          }));
      const double fit_bin_width = fit.histogram_bin_width * scale;
      const double display_amplitude =
          raw_integral > 0.0 && fit_bin_width > 0.0
              ? fit.amplitude * histogram.GetBinWidth(1) /
                    (fit_bin_width * raw_integral)
              : 0.0;
      gaussian.SetParameters(display_amplitude, fit.mean * scale,
                             fit.sigma * scale);
      gaussian.SetLineColor(kMagenta + 2);
      gaussian.SetLineWidth(3);
      gaussian.Draw("same");
      gaussian_drawn = &gaussian;
      for (const double boundary :
           {fit.range_low * scale, fit.range_high * scale}) {
        TLine fit_boundary(boundary, 0.0, boundary, histogram.GetMaximum());
        fit_boundary.SetLineColor(kMagenta + 2);
        fit_boundary.SetLineStyle(3);
        fit_boundary.SetLineWidth(2);
        fit_boundary.DrawClone();
      }
    } else {
      gaussians.emplace_back();
    }
    if (is_energy) {
      beam_lines.emplace_back(new TLine(options.beam_energy_gev, 0.0,
                                        options.beam_energy_gev,
                                        histogram.GetMaximum()));
      beam_lines.back()->SetLineColor(kRed + 1);
      beam_lines.back()->SetLineStyle(2);
      beam_lines.back()->SetLineWidth(2);
      beam_lines.back()->DrawClone();
    } else {
      beam_lines.emplace_back();
    }
    if (index == 0U) {
      TLegend legend(0.48, 0.69, 0.93, 0.90);
      legend.SetBorderSize(0);
      legend.SetTextSize(0.037);
      legend.AddEntry(&histogram,
                      cog_cut ? "COG-selected ADC events"
                              : "Selected ADC events",
                      "f");
      if (gaussian_drawn != nullptr) {
        legend.AddEntry(gaussian_drawn, "Right-peak Gaussian", "l");
      }
      if (is_energy && beam_lines.back()) {
        legend.AddEntry(beam_lines.back().get(), "Known beam energy", "l");
      }
      legend.DrawClone();
    }

    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.036);
    std::ostringstream annotation;
    annotation << "Crystals: ";
    if (index + 1U == result.regions.size()) {
      annotation << region.crystals.size() << " active";
      if (!region.excluded_crystals.empty()) {
        annotation << ", excludes "
                   << crystal_list_string(region.excluded_crystals, ',');
      }
    } else {
      annotation << crystal_list_string(region.crystals, ',');
    }
    label.DrawLatex(0.14, 0.64, annotation.str().c_str());
    annotation.str("");
    annotation.clear();
    annotation << "N = " << signals.size() << ", fit "
               << fit_performance_label(fit);
    label.DrawLatex(0.14, 0.58, annotation.str().c_str());
    if (fit.valid) {
      annotation.str("");
      annotation.clear();
      annotation << std::fixed << std::setprecision(is_energy ? 4 : 1)
                 << "#mu = " << fit.mean * scale << " #pm "
                 << fit.mean_error * scale;
      label.DrawLatex(0.14, 0.52, annotation.str().c_str());
      annotation.str("");
      annotation.clear();
      annotation << std::fixed << std::setprecision(is_energy ? 4 : 1)
                 << "#sigma = " << fit.sigma * scale
                 << ", #sigma/#mu = " << std::setprecision(2)
                 << 100.0 * fit_resolution(fit) << "%";
      label.DrawLatex(0.14, 0.46, annotation.str().c_str());
      annotation.str("");
      annotation.clear();
      annotation << std::fixed << std::setprecision(2)
                 << "#chi^{2}/ndf = " << fit.chi2_ndf;
      label.DrawLatex(0.14, 0.40, annotation.str().c_str());
    }
  }
  report.save(
      canvas,
      join_path({options.output, "plots", canvas_name + ".png"}));
}

void draw_selection_page(TFile& output,
                         const ReconstructionOptions& options,
                         const AnalysisResult& result,
                         ReportWriter& report) {
  output.cd();
  TCanvas canvas("event_selection", "Scope-specific event selection", 1800,
                 650);
  canvas.Divide(3, 1, 0.005, 0.005);
  std::vector<std::unique_ptr<TH1D>> histograms;
  histograms.reserve(result.regions.size());
  for (std::size_t index = 0; index < result.regions.size(); ++index) {
    const auto& region = result.regions[index];
    canvas.cd(static_cast<int>(index + 1));
    gPad->SetGridy();
    gPad->SetLeftMargin(0.13);
    gPad->SetBottomMargin(0.20);
    histograms.emplace_back(new TH1D(
        ("event_selection_" + region.key).c_str(),
        ("Run " + std::to_string(options.run) + ": " + region.label +
         ";Category;Fraction of processed events (%)")
            .c_str(),
        6, -0.5, 5.5));
    TH1D& histogram = *histograms.back();
    const std::array<std::string, 6> labels = {
        "Selected", "Any ToT", "Hamming", "Saturation", "Bad flag",
        "<20 samples"};
    const std::array<long long, 6> counts = {
        region.counts.selected, region.counts.reject_tot,
        region.counts.reject_hamming, region.counts.reject_saturation,
        region.counts.reject_bad_channel, region.counts.reject_num_samples};
    for (std::size_t bin = 0; bin < labels.size(); ++bin) {
      histogram.GetXaxis()->SetBinLabel(static_cast<int>(bin + 1),
                                        labels[bin].c_str());
      histogram.SetBinContent(
          static_cast<int>(bin + 1),
          region.counts.processed > 0
              ? 100.0 * static_cast<double>(counts[bin]) /
                    static_cast<double>(region.counts.processed)
              : 0.0);
    }
    histogram.SetDirectory(nullptr);
    histogram.SetStats(false);
    histogram.SetMinimum(0.0);
    histogram.SetMaximum(105.0);
    histogram.SetFillColor(kOrange - 2);
    histogram.SetLineColor(kOrange + 7);
    histogram.SetBarWidth(0.72);
    histogram.SetBarOffset(0.14);
    histogram.GetXaxis()->LabelsOption("v");
    histogram.Draw("hist text0");
    TLatex note;
    note.SetNDC();
    note.SetTextSize(0.037);
    note.DrawLatex(0.15, 0.86, "Rejection categories overlap");
    std::ostringstream channels;
    channels << region.enabled_channels << '/'
             << region.crystals.size() * kSipmsPerCrystal
             << " channels enabled";
    note.DrawLatex(0.15, 0.80, channels.str().c_str());
  }
  report.save(canvas,
              join_path({options.output, "plots", "event_selection.png"}));
}

void draw_cog_page(TFile& output,
                   const ReconstructionOptions& options,
                   const AnalysisResult& result,
                   ReportWriter& report) {
  if (!result.cog.enabled) {
    return;
  }
  output.cd();
  TCanvas canvas("cog_impact_position", "Log-weighted impact position", 1800,
                 650);
  canvas.Divide(3, 1, 0.006, 0.005);
  TH2D xy("cog_impact_xy",
          ("Run " + std::to_string(options.run) +
           ": log-weighted impact point;x crystal coordinate;"
           "y crystal coordinate")
              .c_str(),
          100, -0.5, 4.5, 100, -0.5, 4.5);
  TH1D x_projection(
      "cog_x_projection",
      ("Run " + std::to_string(options.run) +
       ": x impact coordinate;x crystal coordinate;Events")
          .c_str(),
      100, -0.5, 4.5);
  TH1D y_projection(
      "cog_y_projection",
      ("Run " + std::to_string(options.run) +
       ": y impact coordinate;y crystal coordinate;Events")
          .c_str(),
      100, -0.5, 4.5);
  for (std::size_t index = 0; index < result.cog.x_values.size(); ++index) {
    xy.Fill(result.cog.x_values[index], result.cog.y_values[index]);
    x_projection.Fill(result.cog.x_values[index]);
    y_projection.Fill(result.cog.y_values[index]);
  }
  for (TH1* histogram : {static_cast<TH1*>(&xy),
                         static_cast<TH1*>(&x_projection),
                         static_cast<TH1*>(&y_projection)}) {
    histogram->SetStats(false);
  }

  const double x_low = result.cog.x_fit.mean -
                       options.cog_cut_nsigma * result.cog.x_fit.sigma;
  const double x_high = result.cog.x_fit.mean +
                        options.cog_cut_nsigma * result.cog.x_fit.sigma;
  const double y_low = result.cog.y_fit.mean -
                       options.cog_cut_nsigma * result.cog.y_fit.sigma;
  const double y_high = result.cog.y_fit.mean +
                        options.cog_cut_nsigma * result.cog.y_fit.sigma;

  canvas.cd(1);
  gPad->SetLeftMargin(0.12);
  gPad->SetRightMargin(0.16);
  gPad->SetBottomMargin(0.12);
  xy.Draw("COLZ");
  for (double boundary = 0.5; boundary < 4.0; boundary += 1.0) {
    TLine vertical(boundary, -0.5, boundary, 4.5);
    vertical.SetLineColor(kGray + 1);
    vertical.SetLineStyle(3);
    vertical.DrawClone();
    TLine horizontal(-0.5, boundary, 4.5, boundary);
    horizontal.SetLineColor(kGray + 1);
    horizontal.SetLineStyle(3);
    horizontal.DrawClone();
  }
  TBox cut_box(x_low, y_low, x_high, y_high);
  cut_box.SetFillStyle(0);
  cut_box.SetLineColor(kRed + 1);
  cut_box.SetLineWidth(3);
  cut_box.DrawClone();
  TLine center_x(result.cog.x_fit.mean, y_low, result.cog.x_fit.mean, y_high);
  TLine center_y(x_low, result.cog.y_fit.mean, x_high,
                 result.cog.y_fit.mean);
  for (TLine* line : {&center_x, &center_y}) {
    line->SetLineColor(kRed + 1);
    line->SetLineStyle(2);
    line->SetLineWidth(2);
    line->DrawClone();
  }
  TLatex xy_note;
  xy_note.SetNDC();
  xy_note.SetTextSize(0.033);
  std::ostringstream note;
  note << "w_{0} = " << std::fixed << std::setprecision(1)
       << options.cog_log_weight << ", rectangular "
       << options.cog_cut_nsigma << "#sigma cut";
  xy_note.DrawLatex(0.14, 0.88, note.str().c_str());
  note.str("");
  note.clear();
  note << "reference clean / valid / pass = "
       << result.cog.reference_quality_events << " / "
       << result.cog.valid_events << " / " << result.cog.selected_events;
  xy_note.DrawLatex(0.14, 0.83, note.str().c_str());
  note.str("");
  note.clear();
  note << "reference: " << result.regions.back().key << " ("
       << result.regions.back().crystals.size() << " active crystals)";
  xy_note.DrawLatex(0.14, 0.78, note.str().c_str());

  auto draw_projection = [&](const int pad,
                             TH1D& histogram,
                             const GaussianFitResult& fit,
                             const double low,
                             const double high,
                             const char coordinate) {
    canvas.cd(pad);
    gPad->SetGridy();
    gPad->SetLeftMargin(0.13);
    histogram.SetFillColorAlpha(kAzure - 9, 0.65);
    histogram.SetLineColor(kBlue + 2);
    histogram.SetLineWidth(2);
    histogram.SetMaximum(1.25 * histogram.GetMaximum());
    histogram.Draw("hist");
    TF1 gaussian((std::string("cog_") + coordinate + "_gaussian").c_str(),
                 "gaus", fit.range_low, fit.range_high);
    gaussian.SetParameters(fit.amplitude, fit.mean, fit.sigma);
    gaussian.SetLineColor(kMagenta + 2);
    gaussian.SetLineWidth(3);
    gaussian.DrawClone("same");
    for (const double boundary : {low, high}) {
      TLine cut_line(boundary, 0.0, boundary, histogram.GetMaximum());
      cut_line.SetLineColor(kRed + 1);
      cut_line.SetLineStyle(3);
      cut_line.SetLineWidth(2);
      cut_line.DrawClone();
    }
    TLine center(fit.mean, 0.0, fit.mean, histogram.GetMaximum());
    center.SetLineColor(kRed + 1);
    center.SetLineStyle(2);
    center.SetLineWidth(2);
    center.DrawClone();
    TLatex projection_note;
    projection_note.SetNDC();
    projection_note.SetTextSize(0.039);
    std::ostringstream label;
    label << "#mu_{" << coordinate << "} = " << std::fixed
          << std::setprecision(4) << fit.mean << " #pm " << fit.mean_error;
    projection_note.DrawLatex(0.16, 0.86, label.str().c_str());
    label.str("");
    label.clear();
    label << "#sigma_{" << coordinate << "} = " << fit.sigma << " #pm "
          << fit.sigma_error;
    projection_note.DrawLatex(0.16, 0.80, label.str().c_str());
    label.str("");
    label.clear();
    label << "fit " << fit_performance_label(fit)
          << ", #chi^{2}/ndf = " << std::setprecision(2) << fit.chi2_ndf;
    projection_note.DrawLatex(0.16, 0.74, label.str().c_str());
    gaussian.Write();
  };
  draw_projection(2, x_projection, result.cog.x_fit, x_low, x_high, 'x');
  draw_projection(3, y_projection, result.cog.y_fit, y_low, y_high, 'y');
  xy.Write();
  x_projection.Write();
  y_projection.Write();
  report.save(
      canvas,
      join_path({options.output, "plots", "cog_impact_position.png"}));
}

void draw_channel_coverage_page(
    TFile& output,
    const ReconstructionOptions& options,
    const AnalysisResult& result,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("channel_coverage", "Enabled channels and correction", 1700,
                 850);
  canvas.Divide(1, 2, 0.005, 0.01);
  TH1D enabled("enabled_channels_by_crystal",
               "Channels used in Run reconstruction;Crystal;Enabled SiPMs",
               kNumberOfCrystals, -0.5, 24.5);
  TH1D correction(
      "missing_channel_correction_by_crystal",
      "Static missing-channel correction;Crystal;16 / N_{enabled}",
      kNumberOfCrystals, -0.5, 24.5);
  for (int crystal = 0; crystal < kNumberOfCrystals; ++crystal) {
    const int bin = crystal + 1;
    enabled.SetBinContent(
        bin, result.enabled_per_crystal[static_cast<std::size_t>(crystal)]);
    const double crystal_correction =
        result.correction_per_crystal[static_cast<std::size_t>(crystal)];
    correction.SetBinContent(
        bin, std::isfinite(crystal_correction) ? crystal_correction : 0.0);
    enabled.GetXaxis()->SetBinLabel(bin, std::to_string(crystal).c_str());
    correction.GetXaxis()->SetBinLabel(bin, std::to_string(crystal).c_str());
  }
  canvas.cd(1);
  gPad->SetGridy();
  gPad->SetLeftMargin(0.08);
  enabled.SetStats(false);
  enabled.SetMinimum(0.0);
  enabled.SetMaximum(17.7);
  enabled.SetFillColor(kBlue - 7);
  enabled.SetLineColor(kBlue + 2);
  enabled.Draw("hist text0");
  TLine nominal(-0.5, 16.0, 24.5, 16.0);
  nominal.SetLineColor(kGreen + 2);
  nominal.SetLineStyle(2);
  nominal.SetLineWidth(2);
  nominal.DrawClone();
  TLine central_left(options.central_crystal - 0.5, 0.0,
                     options.central_crystal - 0.5, 17.7);
  TLine central_right(options.central_crystal + 0.5, 0.0,
                      options.central_crystal + 0.5, 17.7);
  for (TLine* line : {&central_left, &central_right}) {
    line->SetLineColor(kRed + 1);
    line->SetLineStyle(3);
    line->SetLineWidth(2);
    line->DrawClone();
  }
  TLatex central_label;
  central_label.SetNDC();
  central_label.SetTextSize(0.040);
  central_label.DrawLatex(0.75, 0.82,
                          ("Central crystal " +
                           std::to_string(options.central_crystal))
                              .c_str());
  canvas.cd(2);
  gPad->SetGridy();
  gPad->SetLeftMargin(0.08);
  correction.SetStats(false);
  correction.SetMinimum(0.95);
  double correction_max = 1.0;
  for (const double value : result.correction_per_crystal) {
    if (std::isfinite(value)) {
      correction_max = std::max(correction_max, value);
    }
  }
  correction.SetMaximum(std::max(1.10, 1.10 * correction_max));
  correction.SetFillColor(kOrange - 2);
  correction.SetLineColor(kOrange + 7);
  correction.Draw("hist text");
  TLine unity(-0.5, 1.0, 24.5, 1.0);
  unity.SetLineColor(kGreen + 2);
  unity.SetLineStyle(2);
  unity.SetLineWidth(2);
  unity.DrawClone();
  if (!result.regions.back().excluded_crystals.empty()) {
    TLatex excluded;
    excluded.SetNDC();
    excluded.SetTextColor(kRed + 1);
    excluded.SetTextSize(0.040);
    const std::string note =
        "Excluded N=0 crystal(s): " +
        crystal_list_string(result.regions.back().excluded_crystals, ',');
    excluded.DrawLatex(0.70, 0.82, note.c_str());
  }
  enabled.Write();
  correction.Write();
  report.save(canvas,
              join_path({options.output, "plots", "channel_coverage.png"}));
}

void draw_absolute_calibration_page(
    TFile& output,
    const ReconstructionOptions& options,
    const AnalysisResult& result,
    ReportWriter& report) {
  output.cd();
  TCanvas canvas("absolute_calibration_summary",
                 "Absolute scale and containment summary", 1700, 750);
  canvas.Divide(2, 1, 0.01, 0.01);
  TH1D containment_scope(
      "scope_selected_peak_containment",
      ("Peak containment relative to " + result.regions.back().key +
       ";Region;Signal peak / reference peak")
          .c_str(),
      kNumberOfRegions, -0.5, 2.5);
  TH1D containment_common(
      "common_selected_peak_containment", "", kNumberOfRegions, -0.5, 2.5);
  TH1D scales("region_absolute_scales",
              "Absolute conversion from Run peak;Region;GeV per signal (#times10^{-5})",
              kNumberOfRegions, -0.5, 2.5);
  const double reference_mean = result.regions.back().fit.mean;
  const double common_reference_mean =
      result.regions.back().common_reference_fit.mean;
  for (std::size_t index = 0; index < result.regions.size(); ++index) {
    const int bin = static_cast<int>(index + 1);
    const auto& region = result.regions[index];
    containment_scope.SetBinContent(bin,
                                    safe_ratio(region.fit.mean, reference_mean));
    containment_common.SetBinContent(
        bin, safe_ratio(region.common_reference_fit.mean,
                        common_reference_mean));
    scales.SetBinContent(bin, 1.0e5 * region.region_gev_per_signal);
    for (TH1D* histogram :
         {&containment_scope, &containment_common, &scales}) {
      histogram->GetXaxis()->SetBinLabel(bin, region.key.c_str());
    }
  }
  canvas.cd(1);
  gPad->SetGridy();
  gPad->SetLeftMargin(0.12);
  containment_scope.SetStats(false);
  containment_scope.SetMinimum(0.0);
  containment_scope.SetMaximum(1.15);
  containment_scope.SetMarkerStyle(20);
  containment_scope.SetMarkerSize(1.4);
  containment_scope.SetLineColor(kBlue + 1);
  containment_scope.SetMarkerColor(kBlue + 1);
  containment_scope.Draw("P");
  containment_common.SetMarkerStyle(24);
  containment_common.SetMarkerSize(1.5);
  containment_common.SetLineColor(kMagenta + 2);
  containment_common.SetMarkerColor(kMagenta + 2);
  containment_common.Draw("P same");
  TLine full(-0.5, 1.0, 2.5, 1.0);
  full.SetLineColor(kGreen + 2);
  full.SetLineStyle(2);
  full.DrawClone();
  TLegend legend(0.18, 0.21, 0.66, 0.37);
  legend.SetBorderSize(0);
  legend.AddEntry(&containment_scope, "Scope-specific selections", "p");
  legend.AddEntry(&containment_common, "Common reference selection", "p");
  legend.DrawClone();
  canvas.cd(2);
  gPad->SetGridy();
  gPad->SetLeftMargin(0.13);
  scales.SetStats(false);
  scales.SetMinimum(0.0);
  scales.SetFillColor(kGreen - 7);
  scales.SetLineColor(kGreen + 2);
  scales.SetMaximum(1.22 * scales.GetMaximum());
  scales.Draw("hist text");
  TLatex note;
  note.SetNDC();
  note.SetTextSize(0.040);
  std::ostringstream scale_note;
  scale_note << "Primary " << result.regions.back().key
             << " scale = " << std::scientific << std::setprecision(4)
             << result.reference_gev_per_signal
             << " GeV/signal";
  note.DrawLatex(0.18, 0.86, scale_note.str().c_str());
  scale_note.str("");
  scale_note.clear();
  scale_note << "Run " << options.run << " beam = " << std::fixed
             << std::setprecision(3) << options.beam_energy_gev << " GeV";
  note.DrawLatex(0.18, 0.80, scale_note.str().c_str());
  containment_scope.Write();
  containment_common.Write();
  scales.Write();
  report.save(
      canvas,
      join_path({options.output, "plots", "absolute_calibration_summary.png"}));
}

void make_reconstruction_plots(TFile& output,
                               const ReconstructionOptions& options,
                               const AnalysisResult& result) {
  create_directories(join_path({options.output, "plots"}));
  ReportWriter report(
      join_path({options.output, "energy_reconstruction_report.pdf"}));
  draw_fit_page(output, options, result, report, 0);
  draw_fit_page(output, options, result, report, 1);
  draw_fit_page(output, options, result, report, 2);
  draw_selection_page(output, options, result, report);
  draw_cog_page(output, options, result, report);
  if (result.cog.enabled) {
    draw_fit_page(output, options, result, report, 0, true);
  }
  draw_channel_coverage_page(output, options, result, report);
  draw_absolute_calibration_page(output, options, result, report);
  report.finish();
}

int run_energy_reconstruction(const ReconstructionOptions& options) {
  verify_calibration_configuration(options);
  const auto mapping = read_mapping(options.mapping);
  const auto channels = read_channel_calibration(options, mapping);
  create_directories(options.output);
  const AnalysisResult result = process_events(options, channels);
  write_text_outputs(options, channels, result);

  const std::string root_path =
      join_path({options.output, "energy_reconstruction.root"});
  TFile output(root_path.c_str(), "RECREATE", "Run energy reconstruction", 4);
  if (output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_outputs(output, options, channels, result);
  make_reconstruction_plots(output, options, result);
  output.Write();
  output.Close();

  std::cout << "Run " << options.run << " energy reconstruction\n";
  for (const auto& region : result.regions) {
    std::cout << "  " << region.key << ": " << region.counts.selected << '/'
              << region.counts.processed << " events, peak " << region.fit.mean
              << ", sigma/mean " << fit_resolution(region.fit) << " ("
              << fit_performance_label(region.fit) << ")\n";
  }
  if (result.cog.enabled) {
    std::cout << "  COG center: (" << result.cog.x_fit.mean << ", "
              << result.cog.y_fit.mean << "), sigma: ("
              << result.cog.x_fit.sigma << ", " << result.cog.y_fit.sigma
              << "), selected " << result.cog.selected_events << '/'
              << result.cog.valid_events << " valid reference events\n";
    for (const auto& region : result.regions) {
      std::cout << "  " << region.key << " after COG cut: peak "
                << region.cog_cut_fit.mean << ", sigma/mean "
                << fit_resolution(region.cog_cut_fit) << " ("
                << fit_performance_label(region.cog_cut_fit) << ")\n";
    }
  }
  std::cout << result.regions.back().key
            << " absolute scale: " << result.reference_gev_per_signal
            << " GeV per corrected integrated-ADC count\n"
            << "Outputs written to " << options.output << '\n';
  return 0;
}

}  // namespace energy_reconstruction_app

int main(int argc, char** argv) {
  try {
    const auto parsed =
        energy_reconstruction_app::parse_reconstruction_options(argc, argv);
    if (parsed.second) {
      energy_reconstruction_app::print_reconstruction_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return energy_reconstruction_app::run_energy_reconstruction(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
