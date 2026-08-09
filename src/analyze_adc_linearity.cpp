/**
 * @file analyze_adc_linearity.cpp
 * @brief Measure per-channel ADC response linearity across the energy scan.
 *
 * Inputs are the detector mapping and run-manifest CSV files, the frozen ADC
 * calibration CSV, and the raw RunNNN ROOT trees selected by the manifest.
 * The output directory receives per-run and per-channel CSV tables, ROOT and
 * PDF reports, plots, classifications, and a text summary.
 *
 * Build/run from the project root with `make build/analyze_adc_linearity` and
 * `./run_adc_linearity.sh [options]`; the wrapper also supplies release-default
 * paths and rebuilds the executable when needed.  This is a calibration-closure
 * diagnostic study, not the nominal event-energy reconstruction.
 */
#define ADC_CALIBRATION_NO_MAIN
#include "calibrate_adc.cpp"

#include "adc_linearity.hpp"

#include <TGraph.h>
#include <TGraphErrors.h>
#include <TLegend.h>
#include <TMath.h>
#include <TMultiGraph.h>
#include <TPaveText.h>

#include <array>
#include <cctype>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <set>

namespace adc_linearity_study {

namespace al = adc_linearity;

constexpr int kCrystals = 25;
constexpr int kSipms = 16;
constexpr int kDetectorChannels = kCrystals * kSipms;
constexpr int kSamples = 20;
constexpr int kExpectedRuns = kCrystals * 5;

struct Options {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string manifest = "config/adc_linearity_runs.csv";
  std::string calibration =
      "outputs/adc_s5_s14_gaussian/calibration.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output = "outputs/adc_linearity_s5_s14";
  std::string tree = "events";
  int window_start = 5;
  int window_end = 14;
  int pedestal_samples = 3;
  double adc_fraction_threshold = 0.90;
  double max_saturation_fraction = 1.0;
  double peak_fit_window_sigma = 2.0;
  bool use_measured_1gev_anchor = false;
  bool require_recommended_point_fits = false;
  bool write_diagnostics = true;
  long long max_events = -1;
};

struct RunSpec {
  int crystal = -1;
  double energy = std::numeric_limits<double>::quiet_NaN();
  int run = -1;
  bool calibration = false;
  bool target_assignment_valid = true;
};

struct FrozenChannel {
  MappingRow mapping;
  int calibration_run = -1;
  bool fit_valid = false;
  bool coefficient_recommended = false;
  std::string fit_performance = "invalid";
  double coefficient = std::numeric_limits<double>::quiet_NaN();
  double fit_mean = std::numeric_limits<double>::quiet_NaN();
  double fit_mean_error = std::numeric_limits<double>::quiet_NaN();
  double fit_sigma = std::numeric_limits<double>::quiet_NaN();
  double fit_sigma_error = std::numeric_limits<double>::quiet_NaN();
  double fit_chi2_ndf = std::numeric_limits<double>::quiet_NaN();
};

struct PointResult {
  RunSpec spec;
  int detector = -1;
  int sipm = -1;
  int hardware = -1;
  long long total_entries = 0;
  long long processed_entries = 0;
  long long evaluated_events = 0;
  long long no_tot_events = 0;
  long long clean_adc_events = 0;
  long long reject_bad_good = 0;
  long long reject_tot = 0;
  long long reject_hamming = 0;
  long long reject_saturation = 0;
  double adc_fraction = std::numeric_limits<double>::quiet_NaN();
  bool adc_fraction_pass = false;
  double saturation_fraction = std::numeric_limits<double>::quiet_NaN();
  bool saturation_fraction_pass = false;
  GaussianFitResult measured_fit;
  bool uses_frozen_anchor = false;
  bool included = false;
  std::string exclusion_reason;
  double energy_mean = std::numeric_limits<double>::quiet_NaN();
  double energy_mean_error = std::numeric_limits<double>::quiet_NaN();
  double energy_sigma = std::numeric_limits<double>::quiet_NaN();
  double energy_resolution = std::numeric_limits<double>::quiet_NaN();
  double frozen_peak_mean = std::numeric_limits<double>::quiet_NaN();
  std::shared_ptr<TH1D> signal_histogram;
};

struct ChannelResult {
  FrozenChannel calibration;
  std::vector<std::size_t> point_indices;
  al::WeightedLineFit line;
  double p_value = std::numeric_limits<double>::quiet_NaN();
  double max_abs_identity_deviation =
      std::numeric_limits<double>::quiet_NaN();
  double max_abs_fit_residual = std::numeric_limits<double>::quiet_NaN();
  double rms_fit_residual = std::numeric_limits<double>::quiet_NaN();
  double highest_included_energy = std::numeric_limits<double>::quiet_NaN();
};

std::string require_value(const int argc, char** argv, int& index) {
  if (index + 1 >= argc) {
    throw std::runtime_error(std::string("missing value after ") + argv[index]);
  }
  return argv[++index];
}

int parse_int_value(const std::string& text, const std::string& context) {
  std::size_t consumed = 0U;
  int value = 0;
  try {
    value = std::stoi(trim(text), &consumed);
  } catch (const std::exception&) {
    throw std::runtime_error(context + ": invalid integer " + text);
  }
  if (consumed != trim(text).size()) {
    throw std::runtime_error(context + ": invalid integer " + text);
  }
  return value;
}

long long parse_long_long_value(const std::string& text,
                                const std::string& context) {
  std::size_t consumed = 0U;
  long long value = 0;
  try {
    value = std::stoll(trim(text), &consumed);
  } catch (const std::exception&) {
    throw std::runtime_error(context + ": invalid integer " + text);
  }
  if (consumed != trim(text).size()) {
    throw std::runtime_error(context + ": invalid integer " + text);
  }
  return value;
}

double parse_double_value(const std::string& text,
                          const std::string& context) {
  std::size_t consumed = 0U;
  double value = 0.0;
  try {
    value = std::stod(trim(text), &consumed);
  } catch (const std::exception&) {
    throw std::runtime_error(context + ": invalid number " + text);
  }
  if (consumed != trim(text).size()) {
    throw std::runtime_error(context + ": invalid number " + text);
  }
  return value;
}

bool parse_bool_value(const std::string& text, const std::string& context) {
  const int value = parse_int_value(text, context);
  if (value != 0 && value != 1) {
    throw std::runtime_error(context + ": expected zero or one");
  }
  return value != 0;
}

std::map<std::string, std::size_t> column_map(
    const std::vector<std::string>& header) {
  std::map<std::string, std::size_t> result;
  for (std::size_t index = 0U; index < header.size(); ++index) {
    result.emplace(header[index], index);
  }
  return result;
}

std::size_t need_column(const std::map<std::string, std::size_t>& columns,
                        const std::string& name, const std::string& path) {
  const auto found = columns.find(name);
  if (found == columns.end()) {
    throw std::runtime_error(path + ": missing column " + name);
  }
  return found->second;
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "Study per-channel ADC linearity from 1.0 to 1.8 GeV with the "
         "frozen samples-[5,14] calibration.\n\n"
      << "  --mapping FILE\n"
      << "  --manifest FILE\n"
      << "  --calibration FILE\n"
      << "  --input-template FORMAT\n"
      << "  --output DIR\n"
      << "  --tree NAME\n"
      << "  --adc-fraction-threshold X   Strict no-ToT fraction cut (default 0.90)\n"
      << "  --max-saturation-fraction X  Maximum fraction with ADC=1023 "
         "(default 1.0)\n"
      << "  --use-measured-1gev-anchor   Re-anchor each channel with its "
         "same-selection 1 GeV fit\n"
      << "  --require-recommended-point-fits\n"
      << "                               Exclude provisional peak fits\n"
      << "  --skip-diagnostics           Skip the 51-page spectrum/quality report\n"
      << "  --max-events N               Diagnostic entry limit per run\n"
      << "  --help\n";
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
    } else if (argument == "--manifest") {
      options.manifest = require_value(argc, argv, index);
    } else if (argument == "--calibration") {
      options.calibration = require_value(argc, argv, index);
    } else if (argument == "--input-template") {
      options.input_template = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
    } else if (argument == "--tree") {
      options.tree = require_value(argc, argv, index);
    } else if (argument == "--adc-fraction-threshold") {
      options.adc_fraction_threshold = parse_double_value(
          require_value(argc, argv, index), argument);
    } else if (argument == "--max-saturation-fraction") {
      options.max_saturation_fraction = parse_double_value(
          require_value(argc, argv, index), argument);
    } else if (argument == "--use-measured-1gev-anchor") {
      options.use_measured_1gev_anchor = true;
    } else if (argument == "--require-recommended-point-fits") {
      options.require_recommended_point_fits = true;
    } else if (argument == "--skip-diagnostics") {
      options.write_diagnostics = false;
    } else if (argument == "--max-events") {
      options.max_events = parse_long_long_value(
          require_value(argc, argv, index), argument);
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  adc_calibration::validate_window(options.window_start, options.window_end);
  if (options.pedestal_samples != 3 || options.window_start != 5 ||
      options.window_end != 14) {
    throw std::runtime_error("this study requires the frozen [5,14] estimator");
  }
  if (!std::isfinite(options.adc_fraction_threshold) ||
      options.adc_fraction_threshold < 0.0 ||
      options.adc_fraction_threshold >= 1.0) {
    throw std::runtime_error("invalid ADC-fraction threshold");
  }
  if (!std::isfinite(options.max_saturation_fraction) ||
      options.max_saturation_fraction < 0.0 ||
      options.max_saturation_fraction > 1.0) {
    throw std::runtime_error("invalid maximum saturation fraction");
  }
  return {options, help};
}

std::vector<RunSpec> load_manifest(const std::string& path) {
  std::ifstream input(path);
  std::string line;
  if (!input || !std::getline(input, line)) {
    throw std::runtime_error("cannot read run manifest: " + path);
  }
  const auto header = split_csv(line);
  const auto columns = column_map(header);
  const std::size_t crystal_col = need_column(columns, "crystal", path);
  const std::size_t energy_col = need_column(columns, "energy_gev", path);
  const std::size_t run_col = need_column(columns, "run", path);
  const std::size_t role_col = need_column(columns, "role", path);
  std::vector<RunSpec> runs;
  std::set<std::pair<int, double>> seen;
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
    RunSpec spec;
    spec.crystal = parse_int_value(fields[crystal_col], context);
    spec.energy = parse_double_value(fields[energy_col], context);
    spec.run = parse_int_value(fields[run_col], context);
    const std::string role = trim(fields[role_col]);
    if (role != "calibration" && role != "linearity" &&
        role != "target_mismatch") {
      throw std::runtime_error(context + ": invalid role " + role);
    }
    spec.calibration = role == "calibration";
    spec.target_assignment_valid = role != "target_mismatch";
    if (spec.crystal < 0 || spec.crystal >= kCrystals || spec.run <= 0 ||
        !std::isfinite(spec.energy) || spec.energy < 1.0 || spec.energy > 1.8 ||
        !seen.emplace(spec.crystal, spec.energy).second ||
        (spec.calibration != (std::abs(spec.energy - 1.0) < 1.0e-12))) {
      throw std::runtime_error(context + ": invalid/duplicate run specification");
    }
    runs.push_back(spec);
  }
  if (runs.size() != static_cast<std::size_t>(kExpectedRuns)) {
    throw std::runtime_error(path + ": expected 125 run specifications");
  }
  std::sort(runs.begin(), runs.end(), [](const RunSpec& first,
                                         const RunSpec& second) {
    return std::tie(first.crystal, first.energy) <
           std::tie(second.crystal, second.energy);
  });
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    for (int point = 0; point < 5; ++point) {
      const RunSpec& spec =
          runs[static_cast<std::size_t>(5 * crystal + point)];
      const double expected = 1.0 + 0.2 * static_cast<double>(point);
      if (spec.crystal != crystal || std::abs(spec.energy - expected) > 1.0e-9) {
        throw std::runtime_error(path + ": incomplete crystal/energy grid");
      }
    }
  }
  return runs;
}

std::pair<std::array<FrozenChannel, kDetectorChannels>, double>
load_calibration(const std::string& path,
                 const std::vector<MappingRow>& mapping,
                 const std::vector<RunSpec>& runs) {
  std::array<FrozenChannel, kDetectorChannels> channels{};
  std::array<bool, kDetectorChannels> mapped{};
  for (const MappingRow& row : mapping) {
    if (row.crystal < 0 || row.crystal >= kCrystals || row.sipm < 0 ||
        row.sipm >= kSipms) {
      throw std::runtime_error("invalid detector mapping");
    }
    const int detector = kSipms * row.crystal + row.sipm;
    if (mapped[static_cast<std::size_t>(detector)]) {
      throw std::runtime_error("duplicate detector mapping");
    }
    mapped[static_cast<std::size_t>(detector)] = true;
    channels[static_cast<std::size_t>(detector)].mapping = row;
  }
  if (std::find(mapped.begin(), mapped.end(), false) != mapped.end()) {
    throw std::runtime_error("mapping does not cover all 400 detector channels");
  }

  std::ifstream input(path);
  std::string line;
  if (!input || !std::getline(input, line)) {
    throw std::runtime_error("cannot read ADC calibration: " + path);
  }
  const auto header = split_csv(line);
  const auto columns = column_map(header);
  const std::size_t crystal_col = need_column(columns, "crystal", path);
  const std::size_t sipm_col = need_column(columns, "sipm", path);
  const std::size_t hardware_col = need_column(columns, "channel", path);
  const std::size_t run_col = need_column(columns, "run", path);
  const std::size_t coefficient_col =
      need_column(columns, "calibration_coefficient", path);
  const std::size_t valid_col = need_column(columns, "calibratable", path);
  const std::size_t warning_col =
      need_column(columns, "fit_quality_warning", path);
  const std::size_t recommended_col =
      need_column(columns, "coefficient_recommended", path);
  const std::size_t mean_col = need_column(columns, "fit_mean", path);
  const std::size_t sigma_col = need_column(columns, "fit_sigma", path);
  const std::size_t chi2_col = need_column(columns, "fit_chi2_ndf", path);
  std::array<bool, kDetectorChannels> seen{};
  std::vector<double> targets;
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
    const int crystal = parse_int_value(fields[crystal_col], context);
    const int sipm = parse_int_value(fields[sipm_col], context);
    const int detector = kSipms * crystal + sipm;
    if (detector < 0 || detector >= kDetectorChannels ||
        seen[static_cast<std::size_t>(detector)]) {
      throw std::runtime_error(context + ": duplicate/invalid detector");
    }
    seen[static_cast<std::size_t>(detector)] = true;
    FrozenChannel& channel = channels[static_cast<std::size_t>(detector)];
    if (crystal != channel.mapping.crystal || sipm != channel.mapping.sipm ||
        parse_int_value(fields[hardware_col], context) != channel.mapping.channel) {
      throw std::runtime_error(context + ": calibration/mapping mismatch");
    }
    channel.calibration_run = parse_int_value(fields[run_col], context);
    channel.coefficient = parse_double_value(fields[coefficient_col], context);
    channel.fit_valid = parse_bool_value(fields[valid_col], context);
    const bool fit_warning = parse_bool_value(fields[warning_col], context);
    channel.fit_performance =
        !channel.fit_valid ? "invalid" : (fit_warning ? "provisional" : "recommended");
    channel.coefficient_recommended =
        parse_bool_value(fields[recommended_col], context);
    channel.fit_mean = parse_double_value(fields[mean_col], context);
    channel.fit_sigma = parse_double_value(fields[sigma_col], context);
    channel.fit_chi2_ndf = parse_double_value(fields[chi2_col], context);
    const std::size_t mean_error_col =
        need_column(columns, "fit_mean_error", path);
    const std::size_t sigma_error_col =
        need_column(columns, "fit_sigma_error", path);
    channel.fit_mean_error =
        parse_double_value(fields[mean_error_col], context);
    channel.fit_sigma_error =
        parse_double_value(fields[sigma_error_col], context);
    if (channel.fit_valid) {
      if (!(channel.coefficient > 0.0) || !(channel.fit_mean > 0.0) ||
          !(channel.fit_mean_error > 0.0)) {
        throw std::runtime_error(context + ": invalid fitted calibration");
      }
      targets.push_back(channel.coefficient * channel.fit_mean);
    }
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error(path + ": incomplete channel coverage");
  }
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    const int expected_run = runs[static_cast<std::size_t>(5 * crystal)].run;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const FrozenChannel& channel =
          channels[static_cast<std::size_t>(kSipms * crystal + sipm)];
      if (channel.calibration_run != expected_run) {
        throw std::runtime_error("calibration and linearity manifest disagree");
      }
    }
  }
  if (targets.size() < 300U) {
    throw std::runtime_error("too few valid calibration targets");
  }
  const double target = quantile(targets, 0.5);
  for (const double value : targets) {
    if (std::abs(value - target) > 1.0e-6 * target) {
      throw std::runtime_error("calibration target is not common across channels");
    }
  }
  return {channels, target};
}

std::array<std::size_t, kSipms> detector_indices_for_crystal(
    const int crystal) {
  std::array<std::size_t, kSipms> result{};
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    result[static_cast<std::size_t>(sipm)] =
        static_cast<std::size_t>(kSipms * crystal + sipm);
  }
  return result;
}

std::shared_ptr<TH1D> make_signal_histogram(
    const std::vector<double>& values, const std::string& name,
    const std::string& title) {
  if (values.empty()) {
    return nullptr;
  }
  double low = quantile(values, 0.001);
  double high = quantile(values, 0.999);
  if (!(high > low)) {
    const double center = values.front();
    low = center - 0.5;
    high = center + 0.5;
  } else {
    const double margin = 0.02 * (high - low);
    low -= margin;
    high += margin;
  }
  std::shared_ptr<TH1D> histogram(
      new TH1D(name.c_str(), title.c_str(), 120, low, high));
  histogram->SetDirectory(nullptr);
  histogram->SetStats(kFALSE);
  for (const double value : values) {
    histogram->Fill(value);
  }
  return histogram;
}

std::vector<PointResult> process_run(
    const Options& options, const RunSpec& spec,
    const std::array<FrozenChannel, kDetectorChannels>& calibration,
    const double calibration_target) {
  const std::string input_path = format_input_path(options.input_template, spec.run);
  std::unique_ptr<TFile> input(TFile::Open(input_path.c_str(), "READ"));
  if (!input || input->IsZombie() || input->TestBit(TFile::kRecovered)) {
    throw std::runtime_error("cannot read ROOT input: " + input_path);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error(input_path + ": missing tree " + options.tree);
  }
  for (const std::string& branch :
       {std::string("num_samples"), std::string("adc"), std::string("tot"),
        std::string("hamming")}) {
    require_branch(*tree, branch);
  }
  std::string good_branch = "good_channel_16i";
  if (tree->GetBranch(good_branch.c_str()) == nullptr) {
    good_branch = "good";
    require_branch(*tree, good_branch);
  }
  tree->SetBranchStatus("*", 0);
  for (const std::string& branch :
       {std::string("num_samples"), std::string("adc"), std::string("tot"),
        std::string("hamming"), good_branch}) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }

  UInt_t num_samples = 0U;
  std::array<UInt_t, kHardwareChannels * kSamples> adc{};
  std::array<UInt_t, kHardwareChannels * kSamples> tot{};
  std::array<UInt_t, kHardwareChannels * kSamples> hamming{};
  std::array<Bool_t, kHardwareChannels> good{};
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(64LL * 1024LL * 1024LL);

  const long long total_entries = tree->GetEntries();
  const long long processed_entries =
      options.max_events < 0 ? total_entries
                             : std::min(total_entries, options.max_events);
  std::array<std::vector<double>, kSipms> signals;
  std::array<long long, kSipms> evaluated{};
  std::array<long long, kSipms> no_tot{};
  std::array<long long, kSipms> clean{};
  std::array<long long, kSipms> reject_bad_good{};
  std::array<long long, kSipms> reject_tot{};
  std::array<long long, kSipms> reject_hamming{};
  std::array<long long, kSipms> reject_saturation{};
  for (auto& values : signals) {
    values.reserve(static_cast<std::size_t>(processed_entries));
  }

  const auto detector_indices = detector_indices_for_crystal(spec.crystal);
  for (long long entry = 0; entry < processed_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed reading " + input_path + " entry " +
                               std::to_string(entry));
    }
    if (num_samples < static_cast<UInt_t>(kSamples)) {
      continue;
    }
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const FrozenChannel& channel =
          calibration[detector_indices[static_cast<std::size_t>(sipm)]];
      const std::size_t hardware =
          static_cast<std::size_t>(channel.mapping.channel);
      const std::size_t offset = hardware * kSamples;
      bool has_tot = false;
      bool has_hamming = false;
      bool saturated = false;
      for (int sample = 0; sample < kSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || adc[cell] >= kAdcSaturation;
      }
      ++evaluated[static_cast<std::size_t>(sipm)];
      no_tot[static_cast<std::size_t>(sipm)] += !has_tot;
      reject_bad_good[static_cast<std::size_t>(sipm)] += !good[hardware];
      reject_tot[static_cast<std::size_t>(sipm)] += has_tot;
      reject_hamming[static_cast<std::size_t>(sipm)] += has_hamming;
      reject_saturation[static_cast<std::size_t>(sipm)] += saturated;
      if (!good[hardware] || has_tot || has_hamming || saturated) {
        continue;
      }
      ++clean[static_cast<std::size_t>(sipm)];
      signals[static_cast<std::size_t>(sipm)].push_back(
          adc_calibration::integrate_signal(
              adc.data() + offset, options.window_start, options.window_end,
              options.pedestal_samples));
    }
  }
  tree->ResetBranchAddresses();

  std::vector<PointResult> results;
  results.reserve(kSipms);
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    const std::size_t detector_index =
        detector_indices[static_cast<std::size_t>(sipm)];
    const FrozenChannel& channel = calibration[detector_index];
    PointResult result;
    result.spec = spec;
    result.detector = static_cast<int>(detector_index);
    result.sipm = sipm;
    result.hardware = channel.mapping.channel;
    result.frozen_peak_mean = channel.fit_mean;
    result.total_entries = total_entries;
    result.processed_entries = processed_entries;
    result.evaluated_events = evaluated[static_cast<std::size_t>(sipm)];
    result.no_tot_events = no_tot[static_cast<std::size_t>(sipm)];
    result.clean_adc_events = clean[static_cast<std::size_t>(sipm)];
    result.reject_bad_good = reject_bad_good[static_cast<std::size_t>(sipm)];
    result.reject_tot = reject_tot[static_cast<std::size_t>(sipm)];
    result.reject_hamming = reject_hamming[static_cast<std::size_t>(sipm)];
    result.reject_saturation =
        reject_saturation[static_cast<std::size_t>(sipm)];
    if (result.evaluated_events > 0) {
      result.adc_fraction = al::adc_fraction(
          static_cast<std::size_t>(result.no_tot_events),
          static_cast<std::size_t>(result.evaluated_events));
      result.adc_fraction_pass = al::passes_adc_fraction(
          static_cast<std::size_t>(result.no_tot_events),
          static_cast<std::size_t>(result.evaluated_events),
          options.adc_fraction_threshold);
      result.saturation_fraction =
          static_cast<double>(result.reject_saturation) /
          static_cast<double>(result.evaluated_events);
      result.saturation_fraction_pass =
          result.saturation_fraction <= options.max_saturation_fraction;
    }
    result.measured_fit = fit_high_energy_peak(
        signals[static_cast<std::size_t>(sipm)],
        options.peak_fit_window_sigma,
        "linearity_run" + std::to_string(spec.run) + "_c" +
            std::to_string(spec.crystal) + "_s" + std::to_string(sipm));
    result.signal_histogram = make_signal_histogram(
        signals[static_cast<std::size_t>(sipm)],
        "adc_signal_run" + std::to_string(spec.run) + "_c" +
            std::to_string(spec.crystal) + "_s" + std::to_string(sipm),
        "Clean integrated ADC signal");
    result.uses_frozen_anchor =
        spec.calibration && !options.use_measured_1gev_anchor;

    bool response_valid = false;
    double mean = std::numeric_limits<double>::quiet_NaN();
    double mean_error = std::numeric_limits<double>::quiet_NaN();
    double sigma = std::numeric_limits<double>::quiet_NaN();
    if (spec.calibration && !options.use_measured_1gev_anchor) {
      response_valid = channel.fit_valid;
      mean = channel.fit_mean;
      mean_error = channel.fit_mean_error;
      sigma = channel.fit_sigma;
    } else {
      response_valid = result.measured_fit.valid;
      mean = result.measured_fit.mean;
      mean_error = result.measured_fit.mean_error;
      sigma = result.measured_fit.sigma;
    }
    if (channel.fit_valid && response_valid && channel.coefficient > 0.0 &&
        calibration_target > 0.0 && std::isfinite(mean) &&
        std::isfinite(mean_error) && std::isfinite(sigma)) {
      result.energy_mean = al::reconstructed_energy(
          channel.coefficient * mean, calibration_target);
      result.energy_mean_error =
          channel.coefficient * mean_error / calibration_target;
      result.energy_sigma = channel.coefficient * sigma / calibration_target;
      if (result.energy_mean > 0.0) {
        result.energy_resolution = result.energy_sigma / result.energy_mean;
      }
    }
    if (!spec.target_assignment_valid) {
      result.exclusion_reason = "target_crystal_mismatch";
    } else if (!channel.fit_valid) {
      result.exclusion_reason = "invalid_1gev_calibration";
    } else if (!result.saturation_fraction_pass) {
      result.exclusion_reason = "adc_saturation_fraction_above_threshold";
    } else if (!result.adc_fraction_pass) {
      result.exclusion_reason = "adc_fraction_not_above_threshold";
    } else if (!response_valid || !std::isfinite(result.energy_mean) ||
               !(result.energy_mean_error > 0.0)) {
      result.exclusion_reason = "invalid_signal_peak_fit";
    } else if (options.require_recommended_point_fits &&
               std::string(fit_performance_label(result.measured_fit)) !=
                   "recommended") {
      result.exclusion_reason = "signal_peak_fit_not_recommended";
    } else {
      result.included = true;
      result.exclusion_reason = "included";
    }
    results.push_back(std::move(result));
  }
  std::cout << "Run " << spec.run << " C" << spec.crystal << " at "
            << spec.energy << " GeV processed (" << processed_entries
            << " entries)\n";
  return results;
}

void reanchor_to_measured_1gev(std::vector<PointResult>& points) {
  std::array<double, kDetectorChannels> anchor_energy{};
  std::array<bool, kDetectorChannels> valid_anchor{};
  for (const PointResult& point : points) {
    if (!point.spec.calibration) {
      continue;
    }
    if (point.included && std::isfinite(point.energy_mean) &&
        point.energy_mean > 0.0) {
      anchor_energy[static_cast<std::size_t>(point.detector)] =
          point.energy_mean;
      valid_anchor[static_cast<std::size_t>(point.detector)] = true;
    }
  }
  for (PointResult& point : points) {
    const std::size_t detector = static_cast<std::size_t>(point.detector);
    if (!valid_anchor[detector]) {
      point.included = false;
      point.exclusion_reason = "missing_selected_1gev_anchor";
      continue;
    }
    const double scale = 1.0 / anchor_energy[detector];
    point.energy_mean *= scale;
    point.energy_mean_error *= scale;
    point.energy_sigma *= scale;
    if (point.energy_mean > 0.0 && std::isfinite(point.energy_sigma)) {
      point.energy_resolution = point.energy_sigma / point.energy_mean;
    }
  }
}

std::array<ChannelResult, kDetectorChannels> fit_channels(
    const std::array<FrozenChannel, kDetectorChannels>& calibration,
    const std::vector<PointResult>& points) {
  std::array<ChannelResult, kDetectorChannels> channels{};
  for (int detector = 0; detector < kDetectorChannels; ++detector) {
    channels[static_cast<std::size_t>(detector)].calibration =
        calibration[static_cast<std::size_t>(detector)];
  }
  for (std::size_t index = 0U; index < points.size(); ++index) {
    const PointResult& point = points[index];
    channels[static_cast<std::size_t>(point.detector)].point_indices.push_back(
        index);
  }
  for (ChannelResult& channel : channels) {
    std::sort(channel.point_indices.begin(), channel.point_indices.end(),
              [&points](const std::size_t first, const std::size_t second) {
                return points[first].spec.energy < points[second].spec.energy;
              });
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> error;
    for (const std::size_t index : channel.point_indices) {
      const PointResult& point = points[index];
      if (!point.included) {
        continue;
      }
      x.push_back(point.spec.energy);
      y.push_back(point.energy_mean);
      error.push_back(point.energy_mean_error);
      channel.highest_included_energy =
          !std::isfinite(channel.highest_included_energy)
              ? point.spec.energy
              : std::max(channel.highest_included_energy, point.spec.energy);
    }
    channel.line = al::weighted_line_fit(x, y, error);
    if (!channel.line.valid) {
      continue;
    }
    channel.p_value = channel.line.ndf > 0
                          ? TMath::Prob(channel.line.chi2, channel.line.ndf)
                          : std::numeric_limits<double>::quiet_NaN();
    double residual_squares = 0.0;
    channel.max_abs_identity_deviation = 0.0;
    channel.max_abs_fit_residual = 0.0;
    for (std::size_t index = 0U; index < x.size(); ++index) {
      const double identity_deviation = y[index] / x[index] - 1.0;
      const double fit_residual =
          (y[index] -
           (channel.line.intercept + channel.line.slope * x[index])) /
          x[index];
      channel.max_abs_identity_deviation =
          std::max(channel.max_abs_identity_deviation,
                   std::abs(identity_deviation));
      channel.max_abs_fit_residual =
          std::max(channel.max_abs_fit_residual, std::abs(fit_residual));
      residual_squares += fit_residual * fit_residual;
    }
    channel.rms_fit_residual =
        std::sqrt(residual_squares / static_cast<double>(x.size()));
  }
  return channels;
}

void write_point_csv(const std::string& path,
                     const std::vector<PointResult>& points) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "run,crystal,sipm,detector_channel,hardware_channel,beam_energy_gev,"
            "calibration_anchor,target_assignment_valid,total_entries,"
            "processed_entries,evaluated_events,"
            "no_tot_events,adc_fraction,adc_fraction_pass,clean_adc_events,"
            "reject_bad_good,reject_tot,reject_hamming,reject_saturation,"
            "saturation_fraction,saturation_fraction_pass,clean_adc_fraction,"
            "signal_fit_valid,signal_fit_performance,signal_fit_status,"
            "signal_fit_covariance_status,signal_fit_entries,"
            "signal_fit_entries_in_range,signal_fit_range_fraction,"
            "signal_fit_peak_seed,signal_fit_sigma_seed,"
            "signal_fit_range_low,signal_fit_range_high,"
            "signal_fit_mean_at_limit,signal_fit_sigma_at_limit,"
            "signal_fit_mean,signal_fit_mean_error,"
            "signal_fit_sigma,signal_fit_sigma_error,signal_fit_chi2_ndf,"
            "signal_fit_mean_minus_seed_over_mean,"
            "frozen_1gev_peak_mean,signal_fit_mean_over_frozen_1gev_peak,"
            "uses_frozen_1gev_peak,included,exclusion_reason,"
            "reconstructed_energy_gev,reconstructed_energy_error_gev,"
            "reconstructed_sigma_gev,reconstructed_sigma_over_mean\n";
  output << std::setprecision(12);
  for (const PointResult& point : points) {
    const GaussianFitResult& fit = point.measured_fit;
    const double saturation_fraction =
        point.evaluated_events > 0
            ? static_cast<double>(point.reject_saturation) /
                  static_cast<double>(point.evaluated_events)
            : std::numeric_limits<double>::quiet_NaN();
    const double clean_fraction =
        point.evaluated_events > 0
            ? static_cast<double>(point.clean_adc_events) /
                  static_cast<double>(point.evaluated_events)
            : std::numeric_limits<double>::quiet_NaN();
    const double fit_range_fraction =
        fit.entries > 0U
            ? static_cast<double>(fit.entries_in_range) /
                  static_cast<double>(fit.entries)
            : std::numeric_limits<double>::quiet_NaN();
    const double fit_seed_shift =
        fit.mean > 0.0 && std::isfinite(fit.peak_seed)
            ? (fit.mean - fit.peak_seed) / fit.mean
            : std::numeric_limits<double>::quiet_NaN();
    const double measured_to_frozen =
        fit.mean > 0.0 && point.frozen_peak_mean > 0.0
            ? fit.mean / point.frozen_peak_mean
            : std::numeric_limits<double>::quiet_NaN();
    output << point.spec.run << ',' << point.spec.crystal << ',' << point.sipm
           << ',' << point.detector << ',' << point.hardware << ','
           << point.spec.energy << ',' << point.spec.calibration << ','
           << point.spec.target_assignment_valid << ',' << point.total_entries
           << ',' << point.processed_entries << ','
           << point.evaluated_events << ',' << point.no_tot_events << ','
           << point.adc_fraction << ',' << point.adc_fraction_pass << ','
           << point.clean_adc_events << ',' << point.reject_bad_good << ','
           << point.reject_tot << ',' << point.reject_hamming << ','
           << point.reject_saturation << ',' << saturation_fraction << ','
           << point.saturation_fraction_pass << ',' << clean_fraction << ','
           << fit.valid << ','
           << fit_performance_label(fit) << ',' << fit.status << ','
           << fit.covariance_status << ',' << fit.entries << ','
           << fit.entries_in_range << ',' << fit_range_fraction << ','
           << fit.peak_seed << ',' << fit.sigma_seed << ','
           << fit.range_low << ',' << fit.range_high << ','
           << fit.mean_at_limit << ',' << fit.sigma_at_limit << ','
           << fit.mean << ',' << fit.mean_error
           << ',' << fit.sigma << ',' << fit.sigma_error << ','
           << fit.chi2_ndf << ',' << fit_seed_shift << ','
           << point.frozen_peak_mean << ',' << measured_to_frozen << ','
           << point.uses_frozen_anchor << ','
           << point.included << ',' << point.exclusion_reason << ','
           << point.energy_mean << ',' << point.energy_mean_error << ','
           << point.energy_sigma << ',' << point.energy_resolution << '\n';
  }
}

void write_channel_csv(
    const std::string& path,
    const std::array<ChannelResult, kDetectorChannels>& channels) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "detector_channel,crystal,sipm,hardware_channel,calibration_run,"
            "calibration_fit_valid,calibration_fit_performance,"
            "calibration_coefficient_recommended,calibration_coefficient,"
            "calibration_fit_mean,calibration_fit_sigma,available_points,"
            "line_fit_valid,line_fit_ndf,intercept_gev,intercept_error_gev,"
            "slope,slope_error,covariance,chi2,chi2_ndf,p_value,"
            "max_abs_identity_deviation,max_abs_fit_residual,rms_fit_residual,"
            "highest_included_energy_gev\n";
  output << std::setprecision(12);
  for (int detector = 0; detector < kDetectorChannels; ++detector) {
    const ChannelResult& channel =
        channels[static_cast<std::size_t>(detector)];
    const FrozenChannel& calibration = channel.calibration;
    output << detector << ',' << calibration.mapping.crystal << ','
           << calibration.mapping.sipm << ',' << calibration.mapping.channel
           << ',' << calibration.calibration_run << ','
           << calibration.fit_valid << ',' << calibration.fit_performance << ','
           << calibration.coefficient_recommended << ','
           << calibration.coefficient << ',' << calibration.fit_mean << ','
           << calibration.fit_sigma << ',' << channel.line.points << ','
           << channel.line.valid << ',' << channel.line.ndf << ','
           << channel.line.intercept << ',' << channel.line.intercept_error
           << ',' << channel.line.slope << ',' << channel.line.slope_error << ','
           << channel.line.covariance << ',' << channel.line.chi2 << ','
           << channel.line.chi2_ndf << ',' << channel.p_value << ','
           << channel.max_abs_identity_deviation << ','
           << channel.max_abs_fit_residual << ',' << channel.rms_fit_residual
           << ',' << channel.highest_included_energy << '\n';
  }
}

void write_linearity_classification_csv(
    const std::string& path,
    const std::array<ChannelResult, kDetectorChannels>& channels) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "detector_channel,crystal,sipm,hardware_channel,points_used,"
            "highest_energy_gev,slope,slope_error,origin_gev,"
            "origin_error_gev,chi2_ndf,max_abs_fit_residual_percent,"
            "linearity_class\n";
  output << std::setprecision(12);
  for (int detector = 0; detector < kDetectorChannels; ++detector) {
    const ChannelResult& channel =
        channels[static_cast<std::size_t>(detector)];
    std::string classification = "insufficient_or_unqualified";
    if (channel.calibration.coefficient_recommended && channel.line.valid &&
        channel.line.points >= 3U) {
      const double residual_percent =
          100.0 * channel.max_abs_fit_residual;
      if (residual_percent < 0.5) {
        classification = "straight_within_0p5_percent";
      } else if (residual_percent < 1.0) {
        classification = "straight_within_1_percent";
      } else if (residual_percent < 2.0) {
        classification = "nonlinearity_candidate_1_to_2_percent";
      } else {
        classification = "nonlinearity_candidate_above_2_percent";
      }
    }
    output << detector << ',' << channel.calibration.mapping.crystal << ','
           << channel.calibration.mapping.sipm << ','
           << channel.calibration.mapping.channel << ','
           << channel.line.points << ',' << channel.highest_included_energy
           << ',' << channel.line.slope << ',' << channel.line.slope_error
           << ',' << channel.line.intercept << ','
           << channel.line.intercept_error << ',' << channel.line.chi2_ndf
           << ',' << 100.0 * channel.max_abs_fit_residual << ','
           << classification << '\n';
  }
}

void write_root_trees(
    TFile& output, const std::vector<PointResult>& points,
    const std::array<ChannelResult, kDetectorChannels>& channels,
    const double calibration_target, const Options& options) {
  output.cd();
  TTree point_tree("linearity_points", "ADC-linearity run/channel points");
  Int_t run = 0;
  Int_t crystal = 0;
  Int_t sipm = 0;
  Int_t detector = 0;
  Int_t hardware = 0;
  Double_t beam_energy = 0.0;
  Long64_t evaluated_events = 0;
  Long64_t no_tot_events = 0;
  Long64_t clean_events = 0;
  Long64_t saturated_events = 0;
  Double_t adc_fraction = 0.0;
  Double_t saturation_fraction = 0.0;
  Double_t clean_fraction = 0.0;
  Bool_t adc_pass = kFALSE;
  Bool_t saturation_pass = kFALSE;
  Bool_t fit_valid = kFALSE;
  Double_t fit_peak_seed = 0.0;
  Double_t fit_sigma_seed = 0.0;
  Double_t fit_range_low = 0.0;
  Double_t fit_range_high = 0.0;
  Double_t fit_mean = 0.0;
  Double_t fit_sigma = 0.0;
  Double_t fit_chi2_ndf = 0.0;
  Double_t fit_range_fraction = 0.0;
  Double_t frozen_peak_mean = 0.0;
  Bool_t target_assignment_valid = kFALSE;
  Bool_t included = kFALSE;
  Double_t energy = 0.0;
  Double_t energy_error = 0.0;
  Double_t energy_sigma = 0.0;
  point_tree.Branch("run", &run, "run/I");
  point_tree.Branch("crystal", &crystal, "crystal/I");
  point_tree.Branch("sipm", &sipm, "sipm/I");
  point_tree.Branch("detector_channel", &detector, "detector_channel/I");
  point_tree.Branch("hardware_channel", &hardware, "hardware_channel/I");
  point_tree.Branch("beam_energy_gev", &beam_energy, "beam_energy_gev/D");
  point_tree.Branch("evaluated_events", &evaluated_events,
                    "evaluated_events/L");
  point_tree.Branch("no_tot_events", &no_tot_events, "no_tot_events/L");
  point_tree.Branch("clean_adc_events", &clean_events, "clean_adc_events/L");
  point_tree.Branch("saturated_events", &saturated_events,
                    "saturated_events/L");
  point_tree.Branch("adc_fraction", &adc_fraction, "adc_fraction/D");
  point_tree.Branch("saturation_fraction", &saturation_fraction,
                    "saturation_fraction/D");
  point_tree.Branch("saturation_fraction_pass", &saturation_pass,
                    "saturation_fraction_pass/O");
  point_tree.Branch("clean_adc_fraction", &clean_fraction,
                    "clean_adc_fraction/D");
  point_tree.Branch("adc_fraction_pass", &adc_pass, "adc_fraction_pass/O");
  point_tree.Branch("signal_fit_valid", &fit_valid, "signal_fit_valid/O");
  point_tree.Branch("signal_fit_peak_seed", &fit_peak_seed,
                    "signal_fit_peak_seed/D");
  point_tree.Branch("signal_fit_sigma_seed", &fit_sigma_seed,
                    "signal_fit_sigma_seed/D");
  point_tree.Branch("signal_fit_range_low", &fit_range_low,
                    "signal_fit_range_low/D");
  point_tree.Branch("signal_fit_range_high", &fit_range_high,
                    "signal_fit_range_high/D");
  point_tree.Branch("signal_fit_mean", &fit_mean, "signal_fit_mean/D");
  point_tree.Branch("signal_fit_sigma", &fit_sigma, "signal_fit_sigma/D");
  point_tree.Branch("signal_fit_chi2_ndf", &fit_chi2_ndf,
                    "signal_fit_chi2_ndf/D");
  point_tree.Branch("signal_fit_range_fraction", &fit_range_fraction,
                    "signal_fit_range_fraction/D");
  point_tree.Branch("frozen_1gev_peak_mean", &frozen_peak_mean,
                    "frozen_1gev_peak_mean/D");
  point_tree.Branch("target_assignment_valid", &target_assignment_valid,
                    "target_assignment_valid/O");
  point_tree.Branch("included", &included, "included/O");
  point_tree.Branch("reconstructed_energy_gev", &energy,
                    "reconstructed_energy_gev/D");
  point_tree.Branch("reconstructed_energy_error_gev", &energy_error,
                    "reconstructed_energy_error_gev/D");
  point_tree.Branch("reconstructed_sigma_gev", &energy_sigma,
                    "reconstructed_sigma_gev/D");
  for (const PointResult& point : points) {
    run = point.spec.run;
    crystal = point.spec.crystal;
    sipm = point.sipm;
    detector = point.detector;
    hardware = point.hardware;
    beam_energy = point.spec.energy;
    evaluated_events = point.evaluated_events;
    no_tot_events = point.no_tot_events;
    clean_events = point.clean_adc_events;
    saturated_events = point.reject_saturation;
    adc_fraction = point.adc_fraction;
    saturation_fraction =
        point.evaluated_events > 0
            ? static_cast<double>(point.reject_saturation) /
                  static_cast<double>(point.evaluated_events)
            : std::numeric_limits<double>::quiet_NaN();
    clean_fraction =
        point.evaluated_events > 0
            ? static_cast<double>(point.clean_adc_events) /
                  static_cast<double>(point.evaluated_events)
            : std::numeric_limits<double>::quiet_NaN();
    adc_pass = point.adc_fraction_pass;
    saturation_pass = point.saturation_fraction_pass;
    fit_valid = point.measured_fit.valid;
    fit_peak_seed = point.measured_fit.peak_seed;
    fit_sigma_seed = point.measured_fit.sigma_seed;
    fit_range_low = point.measured_fit.range_low;
    fit_range_high = point.measured_fit.range_high;
    fit_mean = point.measured_fit.mean;
    fit_sigma = point.measured_fit.sigma;
    fit_chi2_ndf = point.measured_fit.chi2_ndf;
    fit_range_fraction =
        point.measured_fit.entries > 0U
            ? static_cast<double>(point.measured_fit.entries_in_range) /
                  static_cast<double>(point.measured_fit.entries)
            : std::numeric_limits<double>::quiet_NaN();
    frozen_peak_mean = point.frozen_peak_mean;
    target_assignment_valid = point.spec.target_assignment_valid;
    included = point.included;
    energy = point.energy_mean;
    energy_error = point.energy_mean_error;
    energy_sigma = point.energy_sigma;
    point_tree.Fill();
  }
  point_tree.Write();

  TTree channel_tree("linearity_channels", "Per-channel straight-line fits");
  Bool_t calibration_recommended = kFALSE;
  Int_t points_used = 0;
  Bool_t line_valid = kFALSE;
  Int_t ndf = 0;
  Double_t intercept = 0.0;
  Double_t intercept_error = 0.0;
  Double_t slope = 0.0;
  Double_t slope_error = 0.0;
  Double_t chi2 = 0.0;
  Double_t chi2_ndf = 0.0;
  Double_t p_value = 0.0;
  Double_t max_identity = 0.0;
  Double_t max_residual = 0.0;
  Double_t highest_energy = 0.0;
  channel_tree.Branch("detector_channel", &detector, "detector_channel/I");
  channel_tree.Branch("crystal", &crystal, "crystal/I");
  channel_tree.Branch("sipm", &sipm, "sipm/I");
  channel_tree.Branch("hardware_channel", &hardware, "hardware_channel/I");
  channel_tree.Branch("calibration_recommended", &calibration_recommended,
                      "calibration_recommended/O");
  channel_tree.Branch("points_used", &points_used, "points_used/I");
  channel_tree.Branch("line_fit_valid", &line_valid, "line_fit_valid/O");
  channel_tree.Branch("ndf", &ndf, "ndf/I");
  channel_tree.Branch("intercept_gev", &intercept, "intercept_gev/D");
  channel_tree.Branch("intercept_error_gev", &intercept_error,
                      "intercept_error_gev/D");
  channel_tree.Branch("slope", &slope, "slope/D");
  channel_tree.Branch("slope_error", &slope_error, "slope_error/D");
  channel_tree.Branch("chi2", &chi2, "chi2/D");
  channel_tree.Branch("chi2_ndf", &chi2_ndf, "chi2_ndf/D");
  channel_tree.Branch("p_value", &p_value, "p_value/D");
  channel_tree.Branch("max_abs_identity_deviation", &max_identity,
                      "max_abs_identity_deviation/D");
  channel_tree.Branch("max_abs_fit_residual", &max_residual,
                      "max_abs_fit_residual/D");
  channel_tree.Branch("highest_included_energy_gev", &highest_energy,
                      "highest_included_energy_gev/D");
  for (detector = 0; detector < kDetectorChannels; ++detector) {
    const ChannelResult& channel =
        channels[static_cast<std::size_t>(detector)];
    crystal = channel.calibration.mapping.crystal;
    sipm = channel.calibration.mapping.sipm;
    hardware = channel.calibration.mapping.channel;
    calibration_recommended = channel.calibration.coefficient_recommended;
    points_used = static_cast<Int_t>(channel.line.points);
    line_valid = channel.line.valid;
    ndf = channel.line.ndf;
    intercept = channel.line.intercept;
    intercept_error = channel.line.intercept_error;
    slope = channel.line.slope;
    slope_error = channel.line.slope_error;
    chi2 = channel.line.chi2;
    chi2_ndf = channel.line.chi2_ndf;
    p_value = channel.p_value;
    max_identity = channel.max_abs_identity_deviation;
    max_residual = channel.max_abs_fit_residual;
    highest_energy = channel.highest_included_energy;
    channel_tree.Fill();
  }
  channel_tree.Write();

  TTree metadata("metadata", "ADC-linearity configuration");
  Int_t window_start = options.window_start;
  Int_t window_end = options.window_end;
  Int_t pedestal_samples = options.pedestal_samples;
  Double_t adc_threshold = options.adc_fraction_threshold;
  Double_t saturation_threshold = options.max_saturation_fraction;
  Double_t target = calibration_target;
  Bool_t measured_anchor = options.use_measured_1gev_anchor;
  Bool_t recommended_point_fits = options.require_recommended_point_fits;
  metadata.Branch("window_start", &window_start, "window_start/I");
  metadata.Branch("window_end", &window_end, "window_end/I");
  metadata.Branch("pedestal_samples", &pedestal_samples,
                  "pedestal_samples/I");
  metadata.Branch("adc_fraction_threshold", &adc_threshold,
                  "adc_fraction_threshold/D");
  metadata.Branch("max_saturation_fraction", &saturation_threshold,
                  "max_saturation_fraction/D");
  metadata.Branch("use_measured_1gev_anchor", &measured_anchor,
                  "use_measured_1gev_anchor/O");
  metadata.Branch("require_recommended_point_fits",
                  &recommended_point_fits,
                  "require_recommended_point_fits/O");
  metadata.Branch("calibration_target", &target, "calibration_target/D");
  metadata.Fill();
  metadata.Write();

  TDirectory* spectra = output.mkdir("clean_adc_signal_histograms");
  if (spectra == nullptr) {
    throw std::runtime_error("cannot create signal-histogram ROOT directory");
  }
  spectra->cd();
  for (const PointResult& point : points) {
    if (point.signal_histogram != nullptr) {
      point.signal_histogram->Write();
    }
  }
  output.cd();
}

void style_graph(TGraphErrors& graph, const int color, const int marker) {
  graph.SetMarkerColor(color);
  graph.SetLineColor(color);
  graph.SetMarkerStyle(marker);
  graph.SetMarkerSize(1.0);
  graph.SetLineWidth(1);
}

void draw_channel_pad(
    const int crystal, const int sipm, const ChannelResult& channel,
    const std::vector<PointResult>& points,
    std::vector<std::unique_ptr<TH1D>>& frames,
    std::vector<std::unique_ptr<TGraphErrors>>& graphs) {
  gPad->SetLeftMargin(0.16);
  gPad->SetRightMargin(0.04);
  gPad->SetBottomMargin(0.15);
  gPad->SetTopMargin(0.12);
  const std::string stem = "c" + std::to_string(crystal) + "_s" +
                           std::to_string(sipm);
  double y_low = 0.88;
  double y_high = 1.92;
  for (const std::size_t index : channel.point_indices) {
    const PointResult& point = points[index];
    if (!std::isfinite(point.energy_mean)) {
      continue;
    }
    y_low = std::min(y_low, point.energy_mean - 4.0 * point.energy_mean_error);
    y_high = std::max(y_high, point.energy_mean + 4.0 * point.energy_mean_error);
  }
  const double span = std::max(0.2, y_high - y_low);
  y_low -= 0.08 * span;
  y_high += 0.08 * span;
  frames.emplace_back(new TH1D(
      ("frame_" + stem).c_str(),
      ("C" + std::to_string(crystal) + " SiPM " + std::to_string(sipm) +
       " (HW " + std::to_string(channel.calibration.mapping.channel) +
       ");Beam energy [GeV];Reconstructed energy [GeV]")
          .c_str(),
      10, 0.94, 1.86));
  TH1D& frame = *frames.back();
  frame.SetDirectory(nullptr);
  frame.SetStats(kFALSE);
  frame.SetMinimum(y_low);
  frame.SetMaximum(y_high);
  frame.GetXaxis()->SetTitleSize(0.052);
  frame.GetYaxis()->SetTitleSize(0.052);
  frame.GetXaxis()->SetLabelSize(0.043);
  frame.GetYaxis()->SetLabelSize(0.043);
  frame.GetYaxis()->SetTitleOffset(1.35);
  frame.SetTitleSize(0.05);
  frame.Draw("AXIS");

  TLine identity(0.94, 0.94, 1.86, 1.86);
  identity.SetLineColor(kGray + 1);
  identity.SetLineStyle(2);
  identity.SetLineWidth(2);
  identity.DrawClone();

  graphs.emplace_back(new TGraphErrors());
  TGraphErrors& excluded = *graphs.back();
  graphs.emplace_back(new TGraphErrors());
  TGraphErrors& used = *graphs.back();
  int used_point = 0;
  int excluded_point = 0;
  for (const std::size_t index : channel.point_indices) {
    const PointResult& point = points[index];
    if (!std::isfinite(point.energy_mean)) {
      continue;
    }
    if (point.included) {
      used.SetPoint(used_point, point.spec.energy, point.energy_mean);
      used.SetPointError(used_point, 0.0, point.energy_mean_error);
      ++used_point;
    } else {
      excluded.SetPoint(excluded_point, point.spec.energy, point.energy_mean);
      excluded.SetPointError(excluded_point, 0.0, point.energy_mean_error);
      ++excluded_point;
    }
  }
  style_graph(excluded, kGray + 1, 24);
  style_graph(used, kBlue + 1, 20);
  if (excluded.GetN() > 0) {
    excluded.Draw("P SAME");
  }
  if (used.GetN() > 0) {
    used.Draw("P SAME");
  }
  if (channel.line.valid) {
    TLine fit_line(
        0.97, channel.line.intercept + channel.line.slope * 0.97, 1.83,
        channel.line.intercept + channel.line.slope * 1.83);
    fit_line.SetLineColor(kRed + 1);
    fit_line.SetLineWidth(2);
    fit_line.DrawClone();
  }

  TLatex text;
  text.SetNDC();
  text.SetTextSize(0.047);
  text.SetTextColor(kBlack);
  if (channel.line.valid) {
    text.DrawLatex(0.19, 0.84,
                   Form("slope = %.3f #pm %.3f", channel.line.slope,
                        channel.line.slope_error));
    text.DrawLatex(0.19, 0.77,
                   Form("origin = %.3f #pm %.3f GeV",
                        channel.line.intercept,
                        channel.line.intercept_error));
    if (channel.line.ndf > 0) {
      text.DrawLatex(0.19, 0.70,
                     Form("#chi^{2}/ndf = %.1f/%d = %.2f",
                          channel.line.chi2, channel.line.ndf,
                          channel.line.chi2_ndf));
    } else {
      text.DrawLatex(0.19, 0.70, "#chi^{2}/ndf = n/a (2 points)");
    }
    text.DrawLatex(0.19, 0.63,
                   Form("used %zu/5; max fit residual %.2f%%",
                        channel.line.points,
                        100.0 * channel.max_abs_fit_residual));
  } else {
    text.SetTextColor(kRed + 1);
    text.DrawLatex(0.19, 0.80,
                   channel.calibration.fit_valid
                       ? Form("insufficient points (%zu/5)",
                              channel.line.points)
                       : "invalid 1 GeV calibration");
  }
  text.SetTextColor(kBlue + 1);
  text.SetTextSize(0.038);
  text.DrawLatex(0.19, 0.55, "filled: used; open gray: excluded");
  gPad->RedrawAxis();
}

void draw_crystal_pages(
    TFile& root, const Options& options, ReportWriter& report,
    const std::array<ChannelResult, kDetectorChannels>& channels,
    const std::vector<PointResult>& points) {
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    root.cd();
    TCanvas canvas(("adc_linearity_crystal_" + std::to_string(crystal)).c_str(),
                   ("ADC linearity crystal " + std::to_string(crystal)).c_str(),
                   2100, 1550);
    canvas.Divide(4, 4, 0.001, 0.001);
    std::vector<std::unique_ptr<TH1D>> frames;
    std::vector<std::unique_ptr<TGraphErrors>> graphs;
    frames.reserve(kSipms);
    graphs.reserve(2 * kSipms);
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      canvas.cd(sipm + 1);
      const ChannelResult& channel = channels[static_cast<std::size_t>(
          kSipms * crystal + sipm)];
      draw_channel_pad(crystal, sipm, channel, points, frames, graphs);
    }
    std::ostringstream filename;
    filename << "crystal_" << std::setw(2) << std::setfill('0') << crystal
             << "_adc_linearity.png";
    report.save(canvas, join_path({options.output, "plots", filename.str()}));
  }
}

int energy_color(const double energy) {
  static const std::array<int, 5> colors = {
      kBlack, kBlue + 1, kGreen + 2, kOrange + 7, kRed + 1};
  const int index = static_cast<int>(std::llround((energy - 1.0) / 0.2));
  return index >= 0 && index < static_cast<int>(colors.size())
             ? colors[static_cast<std::size_t>(index)]
             : kGray + 2;
}

double event_fraction(const long long numerator, const long long denominator) {
  return denominator > 0
             ? static_cast<double>(numerator) /
                   static_cast<double>(denominator)
             : std::numeric_limits<double>::quiet_NaN();
}

double profiled_gaussian_amplitude(const TH1D& histogram,
                                   const GaussianFitResult& fit) {
  if (!fit.valid || !(fit.sigma > 0.0)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double numerator = 0.0;
  double denominator = 0.0;
  for (int bin = 1; bin <= histogram.GetNbinsX(); ++bin) {
    const double x = histogram.GetBinCenter(bin);
    if (x < fit.range_low || x > fit.range_high) {
      continue;
    }
    const double pull = (x - fit.mean) / fit.sigma;
    const double shape = std::exp(-0.5 * pull * pull);
    numerator += histogram.GetBinContent(bin) * shape;
    denominator += shape * shape;
  }
  return denominator > 0.0
             ? numerator / denominator
             : std::numeric_limits<double>::quiet_NaN();
}

void draw_signal_distribution_pad(
    const int crystal, const int sipm, const ChannelResult& channel,
    const std::vector<PointResult>& points,
    std::vector<std::unique_ptr<TH1D>>& frames,
    std::vector<std::unique_ptr<TH1D>>& drawn_histograms,
    std::vector<std::unique_ptr<TF1>>& fit_curves) {
  gPad->SetLeftMargin(0.16);
  gPad->SetRightMargin(0.04);
  gPad->SetBottomMargin(0.15);
  gPad->SetTopMargin(0.12);
  gPad->SetGridy();

  const std::string stem =
      "distribution_c" + std::to_string(crystal) + "_s" +
      std::to_string(sipm);
  double x_low = std::numeric_limits<double>::infinity();
  double x_high = -std::numeric_limits<double>::infinity();
  double y_high = 0.0;
  std::vector<TH1D*> pad_histograms;
  std::vector<const PointResult*> pad_points;
  for (const std::size_t index : channel.point_indices) {
    const PointResult& point = points[index];
    if (point.signal_histogram == nullptr ||
        point.signal_histogram->GetEntries() <= 0.0) {
      continue;
    }
    std::unique_ptr<TH1D> histogram(
        static_cast<TH1D*>(point.signal_histogram->Clone(
            (stem + "_run" + std::to_string(point.spec.run)).c_str())));
    histogram->SetDirectory(nullptr);
    const double integral = histogram->Integral(1, histogram->GetNbinsX());
    if (!(integral > 0.0)) {
      continue;
    }
    histogram->Scale(1.0 / integral, "width");
    histogram->SetStats(kFALSE);
    histogram->SetFillStyle(0);
    histogram->SetLineColor(energy_color(point.spec.energy));
    histogram->SetLineWidth(2);
    histogram->SetLineStyle(point.included ? 1 : 2);
    x_low = std::min(x_low, histogram->GetXaxis()->GetXmin());
    x_high = std::max(x_high, histogram->GetXaxis()->GetXmax());
    y_high = std::max(y_high, histogram->GetMaximum());
    pad_histograms.push_back(histogram.get());
    pad_points.push_back(&point);
    drawn_histograms.push_back(std::move(histogram));
  }

  if (!(x_high > x_low) || !(y_high > 0.0)) {
    x_low = -0.5;
    x_high = 0.5;
    y_high = 1.0;
  }
  frames.emplace_back(new TH1D(
      ("frame_" + stem).c_str(),
      ("C" + std::to_string(crystal) + " SiPM " + std::to_string(sipm) +
       " (HW " + std::to_string(channel.calibration.mapping.channel) +
       ");Integrated ADC [counts];Unit-area density")
          .c_str(),
      10, x_low, x_high));
  TH1D& frame = *frames.back();
  frame.SetDirectory(nullptr);
  frame.SetStats(kFALSE);
  frame.SetMinimum(0.0);
  frame.SetMaximum(1.20 * y_high);
  frame.GetXaxis()->SetTitleSize(0.050);
  frame.GetYaxis()->SetTitleSize(0.050);
  frame.GetXaxis()->SetLabelSize(0.040);
  frame.GetYaxis()->SetLabelSize(0.040);
  frame.GetYaxis()->SetTitleOffset(1.48);
  frame.SetTitleSize(0.048);
  frame.Draw("AXIS");

  for (std::size_t index = 0U; index < pad_histograms.size(); ++index) {
    TH1D& histogram = *pad_histograms[index];
    const PointResult& point = *pad_points[index];
    histogram.Draw("HIST SAME");
    const GaussianFitResult& fit = point.measured_fit;
    const double amplitude = profiled_gaussian_amplitude(histogram, fit);
    if (fit.valid && std::isfinite(amplitude) && amplitude > 0.0) {
      const std::string curve_name =
          stem + "_fit_run" + std::to_string(point.spec.run);
      fit_curves.emplace_back(new TF1(
          curve_name.c_str(),
          "[0]*exp(-0.5*((x-[1])/[2])*((x-[1])/[2]))", fit.range_low,
          fit.range_high));
      TF1& curve = *fit_curves.back();
      curve.SetParameters(amplitude, fit.mean, fit.sigma);
      curve.SetLineColor(energy_color(point.spec.energy));
      curve.SetLineStyle(7);
      curve.SetLineWidth(2);
      curve.SetNpx(300);
      curve.Draw("SAME");
    }
  }

  if (channel.calibration.fit_valid &&
      std::isfinite(channel.calibration.fit_mean)) {
    TLine frozen_anchor(channel.calibration.fit_mean, 0.0,
                        channel.calibration.fit_mean, 1.12 * y_high);
    frozen_anchor.SetLineColor(kMagenta + 2);
    frozen_anchor.SetLineStyle(3);
    frozen_anchor.SetLineWidth(2);
    frozen_anchor.DrawClone();
  }

  double maximum_saturation = 0.0;
  double anchor_ratio = std::numeric_limits<double>::quiet_NaN();
  for (const std::size_t index : channel.point_indices) {
    const PointResult& point = points[index];
    maximum_saturation =
        std::max(maximum_saturation,
                 event_fraction(point.reject_saturation,
                                point.evaluated_events));
    if (point.spec.calibration && point.measured_fit.valid &&
        point.frozen_peak_mean > 0.0) {
      anchor_ratio = point.measured_fit.mean / point.frozen_peak_mean;
    }
  }
  TLatex text;
  text.SetNDC();
  text.SetTextSize(0.036);
  text.SetTextColor(kBlack);
  text.DrawLatex(0.18, 0.86,
                 Form("max ADC saturation %.1f%%",
                      100.0 * maximum_saturation));
  if (std::isfinite(anchor_ratio)) {
    text.DrawLatex(0.18, 0.80,
                   Form("1 GeV refit/frozen = %.3f", anchor_ratio));
  }

  if (sipm == 0 && !pad_histograms.empty()) {
    TLegend legend(0.58, 0.52, 0.94, 0.88);
    legend.SetBorderSize(0);
    legend.SetFillStyle(0);
    legend.SetTextSize(0.034);
    for (std::size_t index = 0U; index < pad_histograms.size(); ++index) {
      legend.AddEntry(
          pad_histograms[index],
          Form("%.1f GeV%s", pad_points[index]->spec.energy,
               pad_points[index]->included ? "" : " (excluded)"),
          "l");
    }
    legend.DrawClone();
  }
  gPad->RedrawAxis();
}

void draw_signal_distribution_pages(
    TFile& root, const Options& options, ReportWriter& report,
    const std::array<ChannelResult, kDetectorChannels>& channels,
    const std::vector<PointResult>& points) {
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    root.cd();
    TCanvas canvas(
        ("adc_distribution_overlays_crystal_" + std::to_string(crystal))
            .c_str(),
        ("ADC distributions crystal " + std::to_string(crystal)).c_str(),
        2100, 1550);
    canvas.Divide(4, 4, 0.001, 0.001);
    std::vector<std::unique_ptr<TH1D>> frames;
    std::vector<std::unique_ptr<TH1D>> histograms;
    std::vector<std::unique_ptr<TF1>> curves;
    frames.reserve(kSipms);
    histograms.reserve(5 * kSipms);
    curves.reserve(5 * kSipms);
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      canvas.cd(sipm + 1);
      const ChannelResult& channel = channels[static_cast<std::size_t>(
          kSipms * crystal + sipm)];
      draw_signal_distribution_pad(crystal, sipm, channel, points, frames,
                                   histograms, curves);
    }
    std::ostringstream filename;
    filename << "crystal_" << std::setw(2) << std::setfill('0') << crystal
             << "_adc_distribution_overlays.png";
    report.save(canvas,
                join_path({options.output, "plots", "distribution_overlays",
                           filename.str()}));
  }
}

void style_quality_graph(TGraph& graph, const int color, const int marker) {
  graph.SetMarkerColor(color);
  graph.SetLineColor(color);
  graph.SetMarkerStyle(marker);
  graph.SetMarkerSize(0.85);
  graph.SetLineWidth(2);
}

void draw_event_quality_pad(
    const int crystal, const int sipm, const ChannelResult& channel,
    const std::vector<PointResult>& points,
    std::vector<std::unique_ptr<TH1D>>& frames,
    std::vector<std::unique_ptr<TGraph>>& graphs) {
  gPad->SetLeftMargin(0.16);
  gPad->SetRightMargin(0.04);
  gPad->SetBottomMargin(0.15);
  gPad->SetTopMargin(0.12);
  gPad->SetGrid();
  const std::string stem =
      "quality_c" + std::to_string(crystal) + "_s" + std::to_string(sipm);
  frames.emplace_back(new TH1D(
      ("frame_" + stem).c_str(),
      ("C" + std::to_string(crystal) + " SiPM " + std::to_string(sipm) +
       " (HW " + std::to_string(channel.calibration.mapping.channel) +
       ");Beam energy [GeV];Event fraction")
          .c_str(),
      10, 0.94, 1.86));
  TH1D& frame = *frames.back();
  frame.SetDirectory(nullptr);
  frame.SetStats(kFALSE);
  frame.SetMinimum(0.0);
  frame.SetMaximum(1.06);
  frame.GetXaxis()->SetTitleSize(0.050);
  frame.GetYaxis()->SetTitleSize(0.050);
  frame.GetXaxis()->SetLabelSize(0.040);
  frame.GetYaxis()->SetLabelSize(0.040);
  frame.GetYaxis()->SetTitleOffset(1.32);
  frame.SetTitleSize(0.048);
  frame.Draw("AXIS");

  graphs.emplace_back(new TGraph());
  TGraph& no_tot = *graphs.back();
  graphs.emplace_back(new TGraph());
  TGraph& unsaturated = *graphs.back();
  graphs.emplace_back(new TGraph());
  TGraph& clean = *graphs.back();
  int index = 0;
  double minimum_unsaturated = 1.0;
  for (const std::size_t point_index : channel.point_indices) {
    const PointResult& point = points[point_index];
    const double no_tot_fraction =
        event_fraction(point.no_tot_events, point.evaluated_events);
    const double saturation_fraction =
        event_fraction(point.reject_saturation, point.evaluated_events);
    const double clean_fraction =
        event_fraction(point.clean_adc_events, point.evaluated_events);
    if (!std::isfinite(no_tot_fraction) ||
        !std::isfinite(saturation_fraction) ||
        !std::isfinite(clean_fraction)) {
      continue;
    }
    no_tot.SetPoint(index, point.spec.energy, no_tot_fraction);
    unsaturated.SetPoint(index, point.spec.energy, 1.0 - saturation_fraction);
    clean.SetPoint(index, point.spec.energy, clean_fraction);
    minimum_unsaturated =
        std::min(minimum_unsaturated, 1.0 - saturation_fraction);
    ++index;
  }
  style_quality_graph(no_tot, kBlue + 1, 20);
  style_quality_graph(unsaturated, kOrange + 7, 21);
  style_quality_graph(clean, kGreen + 2, 22);
  no_tot.Draw("LP SAME");
  unsaturated.Draw("LP SAME");
  clean.Draw("LP SAME");
  TLine threshold(0.94, 0.90, 1.86, 0.90);
  threshold.SetLineColor(kGray + 2);
  threshold.SetLineStyle(2);
  threshold.DrawClone();

  TLatex text;
  text.SetNDC();
  text.SetTextSize(0.038);
  text.DrawLatex(0.18, 0.20,
                 Form("minimum unsaturated = %.1f%%",
                      100.0 * minimum_unsaturated));
  if (sipm == 0) {
    TLegend legend(0.18, 0.27, 0.63, 0.49);
    legend.SetBorderSize(0);
    legend.SetFillStyle(0);
    legend.SetTextSize(0.036);
    legend.AddEntry(&no_tot, "no ToT", "lp");
    legend.AddEntry(&unsaturated, "no ADC=1023", "lp");
    legend.AddEntry(&clean, "events fitted", "lp");
    legend.DrawClone();
  }
  gPad->RedrawAxis();
}

void draw_event_quality_pages(
    TFile& root, const Options& options, ReportWriter& report,
    const std::array<ChannelResult, kDetectorChannels>& channels,
    const std::vector<PointResult>& points) {
  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    root.cd();
    TCanvas canvas(
        ("adc_event_quality_crystal_" + std::to_string(crystal)).c_str(),
        ("ADC event quality crystal " + std::to_string(crystal)).c_str(),
        2100, 1550);
    canvas.Divide(4, 4, 0.001, 0.001);
    std::vector<std::unique_ptr<TH1D>> frames;
    std::vector<std::unique_ptr<TGraph>> graphs;
    frames.reserve(kSipms);
    graphs.reserve(3 * kSipms);
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      canvas.cd(sipm + 1);
      const ChannelResult& channel = channels[static_cast<std::size_t>(
          kSipms * crystal + sipm)];
      draw_event_quality_pad(crystal, sipm, channel, points, frames, graphs);
    }
    std::ostringstream filename;
    filename << "crystal_" << std::setw(2) << std::setfill('0') << crystal
             << "_adc_event_quality.png";
    report.save(
        canvas,
        join_path(
            {options.output, "plots", "event_quality", filename.str()}));
  }
}

void draw_adc_diagnostic_maps(
    TFile& root, const Options& options, ReportWriter& report,
    const std::vector<PointResult>& points) {
  root.cd();
  std::vector<std::unique_ptr<TH2D>> maps;
  maps.reserve(6);
  for (int energy_index = 0; energy_index < 5; ++energy_index) {
    const double energy = 1.0 + 0.2 * static_cast<double>(energy_index);
    maps.emplace_back(new TH2D(
        ("adc_saturation_fraction_" + std::to_string(energy_index)).c_str(),
        Form("ADC=1023 event fraction at %.1f GeV;SiPM;Crystal", energy),
        kSipms, -0.5, kSipms - 0.5, kCrystals, -0.5, kCrystals - 0.5));
  }
  maps.emplace_back(new TH2D(
      "adc_measured_to_frozen_1gev_peak",
      "Same-run per-channel peak / frozen 1 GeV peak;SiPM;Crystal", kSipms,
      -0.5, kSipms - 0.5, kCrystals, -0.5, kCrystals - 0.5));
  for (const PointResult& point : points) {
    const int energy_index =
        static_cast<int>(std::llround((point.spec.energy - 1.0) / 0.2));
    if (energy_index >= 0 && energy_index < 5) {
      maps[static_cast<std::size_t>(energy_index)]->SetBinContent(
          point.sipm + 1, point.spec.crystal + 1,
          event_fraction(point.reject_saturation, point.evaluated_events));
    }
    if (point.spec.calibration && point.measured_fit.valid &&
        point.frozen_peak_mean > 0.0) {
      maps.back()->SetBinContent(
          point.sipm + 1, point.spec.crystal + 1,
          point.measured_fit.mean / point.frozen_peak_mean);
    }
  }
  TCanvas canvas("adc_linearity_diagnostic_maps",
                 "ADC-linearity saturation and anchor diagnostics", 2100,
                 1300);
  canvas.Divide(3, 2);
  for (std::size_t index = 0U; index < maps.size(); ++index) {
    canvas.cd(static_cast<int>(index + 1U));
    gPad->SetRightMargin(0.16);
    gPad->SetLeftMargin(0.10);
    gPad->SetBottomMargin(0.11);
    maps[index]->SetDirectory(nullptr);
    maps[index]->SetStats(kFALSE);
    maps[index]->GetXaxis()->SetNdivisions(16);
    maps[index]->GetYaxis()->SetNdivisions(25);
    if (index < 5U) {
      maps[index]->SetMinimum(0.0);
      maps[index]->SetMaximum(1.0);
    } else {
      maps[index]->SetMinimum(0.70);
      maps[index]->SetMaximum(1.30);
    }
    maps[index]->Draw("COLZ");
    maps[index]->Write();
  }
  report.save(
      canvas,
      join_path(
          {options.output, "plots", "adc_linearity_diagnostic_maps.png"}));
}

std::vector<double> selected_channel_values(
    const std::array<ChannelResult, kDetectorChannels>& channels,
    const std::function<double(const ChannelResult&)>& accessor) {
  std::vector<double> result;
  for (const ChannelResult& channel : channels) {
    if (!channel.calibration.coefficient_recommended || !channel.line.valid ||
        channel.line.points < 3U) {
      continue;
    }
    const double value = accessor(channel);
    if (std::isfinite(value)) {
      result.push_back(value);
    }
  }
  return result;
}

std::unique_ptr<TH1D> summary_histogram(const std::vector<double>& values,
                                        const std::string& name,
                                        const std::string& title,
                                        const int bins = 60,
                                        const bool include_full_range = false) {
  if (values.empty()) {
    throw std::runtime_error("cannot create empty summary histogram");
  }
  double low = include_full_range
                   ? *std::min_element(values.begin(), values.end())
                   : quantile(values, 0.005);
  double high = include_full_range
                    ? *std::max_element(values.begin(), values.end())
                    : quantile(values, 0.995);
  if (!(high > low)) {
    low -= 0.5;
    high += 0.5;
  }
  const double margin = 0.08 * (high - low);
  std::unique_ptr<TH1D> histogram(
      new TH1D(name.c_str(), title.c_str(), bins, low - margin, high + margin));
  histogram->SetDirectory(nullptr);
  histogram->SetStats(kFALSE);
  histogram->SetLineColor(kBlue + 1);
  histogram->SetFillColorAlpha(kAzure + 1, 0.30);
  histogram->SetLineWidth(2);
  for (const double value : values) {
    histogram->Fill(value);
  }
  return histogram;
}

void draw_summary_pages(
    TFile& root, const Options& options, ReportWriter& report,
    const std::array<ChannelResult, kDetectorChannels>& channels) {
  root.cd();
  TH2D slope_map("adc_linearity_slope_map",
                 "Straight-line slope;SiPM;Crystal", kSipms, -0.5,
                 kSipms - 0.5, kCrystals, -0.5, kCrystals - 0.5);
  TH2D intercept_map("adc_linearity_intercept_map",
                     "Straight-line origin [GeV];SiPM;Crystal", kSipms, -0.5,
                     kSipms - 0.5, kCrystals, -0.5, kCrystals - 0.5);
  TH2D points_map("adc_linearity_points_map",
                  "Included ADC points;SiPM;Crystal", kSipms, -0.5,
                  kSipms - 0.5, kCrystals, -0.5, kCrystals - 0.5);
  TH2D residual_map("adc_linearity_residual_map",
                    "Maximum straight-line residual [%];SiPM;Crystal", kSipms,
                    -0.5, kSipms - 0.5, kCrystals, -0.5, kCrystals - 0.5);
  for (const ChannelResult& channel : channels) {
    const int xbin = channel.calibration.mapping.sipm + 1;
    const int ybin = channel.calibration.mapping.crystal + 1;
    points_map.SetBinContent(xbin, ybin,
                             static_cast<double>(channel.line.points));
    if (channel.calibration.coefficient_recommended && channel.line.valid &&
        channel.line.points >= 3U) {
      slope_map.SetBinContent(xbin, ybin, channel.line.slope);
      intercept_map.SetBinContent(xbin, ybin, channel.line.intercept);
      residual_map.SetBinContent(xbin, ybin,
                                 100.0 * channel.max_abs_fit_residual);
    }
  }
  for (TH2D* histogram : {&slope_map, &intercept_map, &points_map,
                          &residual_map}) {
    histogram->SetStats(kFALSE);
    histogram->GetXaxis()->SetNdivisions(16);
    histogram->GetYaxis()->SetNdivisions(25);
  }
  TCanvas maps("adc_linearity_maps", "ADC-linearity summary maps", 1800, 1100);
  maps.Divide(2, 2);
  for (int pad = 1; pad <= 4; ++pad) {
    maps.cd(pad);
    gPad->SetRightMargin(0.15);
    gPad->SetLeftMargin(0.10);
    gPad->SetBottomMargin(0.11);
  }
  maps.cd(1);
  slope_map.Draw("COLZ");
  maps.cd(2);
  intercept_map.Draw("COLZ");
  maps.cd(3);
  points_map.SetMinimum(0.0);
  points_map.SetMaximum(5.0);
  points_map.Draw("COLZ TEXT");
  maps.cd(4);
  residual_map.Draw("COLZ");
  slope_map.Write();
  intercept_map.Write();
  points_map.Write();
  residual_map.Write();
  report.save(maps,
              join_path({options.output, "plots", "adc_linearity_maps.png"}));

  const std::vector<double> slopes = selected_channel_values(
      channels, [](const ChannelResult& channel) { return channel.line.slope; });
  const std::vector<double> intercepts = selected_channel_values(
      channels,
      [](const ChannelResult& channel) { return channel.line.intercept; });
  const std::vector<double> identity = selected_channel_values(
      channels, [](const ChannelResult& channel) {
        return 100.0 * channel.max_abs_identity_deviation;
      });
  const std::vector<double> residuals = selected_channel_values(
      channels, [](const ChannelResult& channel) {
        return 100.0 * channel.max_abs_fit_residual;
      });
  std::vector<std::unique_ptr<TH1D>> histograms;
  histograms.push_back(summary_histogram(
      slopes, "adc_linearity_slope_distribution",
      "Recommended channels with >=3 points;Slope;Channels"));
  histograms.push_back(summary_histogram(
      intercepts, "adc_linearity_intercept_distribution",
      "Recommended channels with >=3 points;Origin [GeV];Channels"));
  histograms.push_back(summary_histogram(
      identity, "adc_linearity_identity_deviation_distribution",
      "Maximum non-proportional response;max |E_{reco}/E_{beam}-1| [%];Channels",
      60, true));
  histograms.push_back(summary_histogram(
      residuals, "adc_linearity_fit_residual_distribution",
      "Maximum departure from straight line;max |residual|/E_{beam} [%];Channels",
      60, true));
  TCanvas distributions("adc_linearity_distributions",
                        "ADC-linearity summary distributions", 1800, 1050);
  distributions.Divide(2, 2);
  for (std::size_t index = 0U; index < histograms.size(); ++index) {
    distributions.cd(static_cast<int>(index + 1U));
    gPad->SetLeftMargin(0.13);
    gPad->SetBottomMargin(0.13);
    histograms[index]->Draw("HIST");
    histograms[index]->Write();
  }
  report.save(distributions,
              join_path({options.output, "plots",
                         "adc_linearity_distributions.png"}));
}

double finite_median(std::vector<double> values) {
  values.erase(std::remove_if(values.begin(), values.end(),
                              [](const double value) {
                                return !std::isfinite(value);
                              }),
               values.end());
  return values.empty() ? std::numeric_limits<double>::quiet_NaN()
                        : quantile(values, 0.5);
}

double finite_quantile(std::vector<double> values, const double probability) {
  values.erase(std::remove_if(values.begin(), values.end(),
                              [](const double value) {
                                return !std::isfinite(value);
                              }),
               values.end());
  return values.empty() ? std::numeric_limits<double>::quiet_NaN()
                        : quantile(values, probability);
}

double fraction_below(const std::vector<double>& values,
                      const double threshold) {
  std::size_t finite = 0U;
  std::size_t passing = 0U;
  for (const double value : values) {
    if (!std::isfinite(value)) {
      continue;
    }
    ++finite;
    passing += value < threshold;
  }
  return finite == 0U
             ? std::numeric_limits<double>::quiet_NaN()
             : static_cast<double>(passing) / static_cast<double>(finite);
}

void write_summary(
    const std::string& path, const Options& options,
    const std::vector<RunSpec>& runs, const std::vector<PointResult>& points,
    const std::array<ChannelResult, kDetectorChannels>& channels,
    const double calibration_target) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << std::setprecision(10);
  output << "Per-channel ADC linearity study\n\n"
         << "Run manifest: " << options.manifest << '\n'
         << "Input template: " << options.input_template << '\n'
         << "Frozen calibration: " << options.calibration << '\n'
         << "Integration window: [" << options.window_start << ','
         << options.window_end << "] inclusive\n"
         << "Pedestal: mean of samples 0-2, subtracted from every integrated "
            "sample\n"
         << "Frozen common 1 GeV target: " << calibration_target << '\n'
         << "ADC point requirement: no ToT in strictly more than "
         << 100.0 * options.adc_fraction_threshold
         << "% of evaluable events for that channel\n"
         << "Maximum ADC=1023 event fraction: "
         << 100.0 * options.max_saturation_fraction << "%\n"
         << "1 GeV anchor: "
         << (options.use_measured_1gev_anchor
                 ? "same-selection per-channel measured peak"
                 : "frozen common-mask calibration peak")
         << "\n"
         << "Peak-fit requirement: "
         << (options.require_recommended_point_fits
                 ? "recommended fits only"
                 : "all valid fits, including provisional")
         << "\n"
         << "Signal fit sample: per-channel good flag, no ToT, no Hamming "
            "word, and ADC<1023 in all 20 samples\n"
         << "Peak estimator: rightmost significant peak, Gaussian within 2 "
            "seed sigmas\n"
         << "Line fit: weighted E_reconstructed = origin + slope * E_beam; "
            "nominal beam-energy uncertainty is not included\n"
         << "The 1 GeV point is "
         << (options.use_measured_1gev_anchor
                 ? "the same-selection per-channel measured peak"
                 : "the frozen common-mask calibration peak")
         << " and therefore an anchor, not an independent closure "
            "measurement.\n"
         << "Cross-FPGA alignment is unnecessary because each run uses only "
            "the 16 channels of its beam-centered crystal.\n"
         << "Manifest target audit: runs 450/448/449/452 are assigned to C23; "
            "runs 458/457/456/455 are assigned to C24. Run 447 is retained "
            "but excluded because its shower is centered on C23, not the "
            "listed C19.\n\n";

  std::size_t valid_calibration = 0U;
  std::size_t recommended_calibration = 0U;
  std::array<std::size_t, 6> point_count_histogram{};
  std::size_t valid_lines = 0U;
  std::size_t recommended_lines_three_points = 0U;
  std::vector<double> slopes;
  std::vector<double> intercepts;
  std::vector<double> identity_deviations;
  std::vector<double> fit_residuals;
  std::vector<double> chi2_ndf;
  for (const ChannelResult& channel : channels) {
    valid_calibration += channel.calibration.fit_valid;
    recommended_calibration += channel.calibration.coefficient_recommended;
    if (channel.line.points <= 5U) {
      ++point_count_histogram[channel.line.points];
    }
    valid_lines += channel.line.valid;
    if (!channel.calibration.coefficient_recommended || !channel.line.valid ||
        channel.line.points < 3U) {
      continue;
    }
    ++recommended_lines_three_points;
    slopes.push_back(channel.line.slope);
    intercepts.push_back(channel.line.intercept);
    identity_deviations.push_back(channel.max_abs_identity_deviation);
    fit_residuals.push_back(channel.max_abs_fit_residual);
    if (channel.line.ndf > 0) {
      chi2_ndf.push_back(channel.line.chi2_ndf);
    }
  }
  output << "Runs processed: " << runs.size() << "\n"
         << "Run-channel points: " << points.size() << "\n"
         << "Valid 1 GeV calibrations: " << valid_calibration << "/400\n"
         << "Recommended 1 GeV calibrations: " << recommended_calibration
         << "/400\n"
         << "Valid straight-line fits: " << valid_lines << "/400\n"
         << "Recommended channels with >=3 points: "
         << recommended_lines_three_points << "\n\n"
         << "Included-point multiplicity across all channels\n";
  for (std::size_t count = 0U; count < point_count_histogram.size(); ++count) {
    output << "  " << count << " points: " << point_count_histogram[count]
           << " channels\n";
  }

  output << "\nPoint availability among calibration-valid channels\n";
  for (int energy_index = 0; energy_index < 5; ++energy_index) {
    const double energy = 1.0 + 0.2 * static_cast<double>(energy_index);
    std::size_t valid = 0U;
    std::size_t adc_pass = 0U;
    std::size_t saturation_pass = 0U;
    std::size_t included = 0U;
    for (const PointResult& point : points) {
      if (std::abs(point.spec.energy - energy) > 1.0e-9 ||
          !channels[static_cast<std::size_t>(point.detector)]
               .calibration.fit_valid) {
        continue;
      }
      ++valid;
      adc_pass += point.adc_fraction_pass;
      saturation_pass += point.saturation_fraction_pass;
      included += point.included;
    }
    output << "  " << energy << " GeV: ADC-fraction pass " << adc_pass << '/'
           << valid << ", saturation pass " << saturation_pass << '/'
           << valid << ", included " << included << '/' << valid << '\n';
  }

  output << "\nRecommended-channel linearity metrics (>=3 included points)\n"
         << "  slope median [16%,84%]: " << finite_median(slopes) << " ["
         << finite_quantile(slopes, 0.16) << ','
         << finite_quantile(slopes, 0.84) << "]\n"
         << "  origin median [16%,84%] GeV: "
         << finite_median(intercepts) << " ["
         << finite_quantile(intercepts, 0.16) << ','
         << finite_quantile(intercepts, 0.84) << "]\n"
         << "  maximum non-proportional response median/p90: "
         << 100.0 * finite_median(identity_deviations) << "% / "
         << 100.0 * finite_quantile(identity_deviations, 0.90) << "%\n"
         << "  maximum straight-line residual median/p90: "
         << 100.0 * finite_median(fit_residuals) << "% / "
         << 100.0 * finite_quantile(fit_residuals, 0.90) << "%\n"
         << "  fraction with max straight-line residual <0.5%: "
         << 100.0 * fraction_below(fit_residuals, 0.005) << "%\n"
         << "  fraction with max straight-line residual <1%: "
         << 100.0 * fraction_below(fit_residuals, 0.01) << "%\n"
         << "  fraction with max straight-line residual <2%: "
         << 100.0 * fraction_below(fit_residuals, 0.02) << "%\n"
         << "  chi2/ndf median/p90: " << finite_median(chi2_ndf) << " / "
         << finite_quantile(chi2_ndf, 0.90) << "\n"
         << "  fraction with chi2/ndf <5: "
         << 100.0 * fraction_below(chi2_ndf, 5.0) << "%\n\n";

  output << "Interpretation notes\n"
         << "- A large chi2/ndf can reflect tiny statistical peak-mean errors "
            "or unmodeled beam-energy spread; use the fractional residuals to "
            "judge the physical size of deviations.\n"
         << "- Channels with only two points have a defined slope/origin but "
            "zero fit degrees of freedom and cannot test straightness.\n"
         << "- Excluded high-energy points are retained in run_channel_results.csv "
            "with their ADC and saturation fractions and reason.\n";
}

int run_study(const Options& options) {
  create_directories(options.output);
  create_directories(join_path({options.output, "plots"}));
  create_directories(
      join_path({options.output, "plots", "distribution_overlays"}));
  create_directories(join_path({options.output, "plots", "event_quality"}));
  const std::vector<MappingRow> mapping = read_mapping(options.mapping);
  const std::vector<RunSpec> runs = load_manifest(options.manifest);
  const auto calibration_result =
      load_calibration(options.calibration, mapping, runs);
  const auto& calibration = calibration_result.first;
  const double calibration_target = calibration_result.second;

  std::vector<PointResult> points;
  points.reserve(static_cast<std::size_t>(kExpectedRuns * kSipms));
  for (const RunSpec& run : runs) {
    std::vector<PointResult> run_points =
        process_run(options, run, calibration, calibration_target);
    points.insert(points.end(), std::make_move_iterator(run_points.begin()),
                  std::make_move_iterator(run_points.end()));
  }
  if (points.size() != static_cast<std::size_t>(kExpectedRuns * kSipms)) {
    throw std::runtime_error("internal run/channel point count mismatch");
  }
  if (options.use_measured_1gev_anchor) {
    reanchor_to_measured_1gev(points);
  }
  const auto channels = fit_channels(calibration, points);

  write_point_csv(join_path({options.output, "run_channel_results.csv"}),
                  points);
  write_channel_csv(join_path({options.output, "channel_linearity.csv"}),
                    channels);
  write_linearity_classification_csv(
      join_path({options.output, "linearity_classification.csv"}), channels);
  write_summary(join_path({options.output, "summary.txt"}), options, runs,
                points, channels, calibration_target);

  const std::string root_path =
      join_path({options.output, "adc_linearity.root"});
  TFile root(root_path.c_str(), "RECREATE", "Per-channel ADC linearity", 4);
  if (root.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_trees(root, points, channels, calibration_target, options);
  ReportWriter report(
      join_path({options.output, "adc_linearity_report.pdf"}));
  draw_crystal_pages(root, options, report, channels, points);
  draw_summary_pages(root, options, report, channels);
  report.finish();
  if (options.write_diagnostics) {
    ReportWriter diagnostic_report(
        join_path({options.output, "adc_linearity_diagnostics_report.pdf"}));
    draw_signal_distribution_pages(root, options, diagnostic_report, channels,
                                   points);
    draw_event_quality_pages(root, options, diagnostic_report, channels,
                             points);
    draw_adc_diagnostic_maps(root, options, diagnostic_report, points);
    diagnostic_report.finish();
  }
  root.Write();
  root.Close();

  std::size_t recommended_three_points = 0U;
  std::vector<double> residuals;
  for (const ChannelResult& channel : channels) {
    if (channel.calibration.coefficient_recommended && channel.line.valid &&
        channel.line.points >= 3U) {
      ++recommended_three_points;
      residuals.push_back(channel.max_abs_fit_residual);
    }
  }
  std::cout << "Calibration target: " << calibration_target << '\n'
            << "Recommended channels with >=3 points: "
            << recommended_three_points << '\n'
            << "Median / p90 maximum straight-line residual: "
            << 100.0 * finite_median(residuals) << "% / "
            << 100.0 * finite_quantile(residuals, 0.90) << "%\n"
            << "Outputs written to " << options.output << '\n';
  return 0;
}

}  // namespace adc_linearity_study

int main(int argc, char** argv) {
  try {
    const auto parsed = adc_linearity_study::parse_options(argc, argv);
    if (parsed.second) {
      adc_linearity_study::print_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return adc_linearity_study::run_study(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
