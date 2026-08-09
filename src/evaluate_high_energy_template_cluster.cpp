/**
 * @file evaluate_high_energy_template_cluster.cpp
 * @brief Compare phase-template cluster variants on the high-energy data set.
 *
 * Inputs are the aligned high-energy ROOT tree, frozen reference energies,
 * neighbor policy/calibration tables, the ADC scale, and validated phase
 * templates plus their metadata.  Outputs include fit, pairing, quality, and
 * event-comparison CSV files together with ROOT/PDF reports, plots, and a text
 * summary beneath `--output`.
 *
 * Build/run from the project root with
 * `make build/evaluate_high_energy_template_cluster` and
 * `./run_high_energy_template_cluster.sh [options]`.  This executable is a
 * template-cluster validation diagnostic and does not replace the nominal
 * high-energy reconstruction.
 */
#define ADC_CALIBRATION_NO_MAIN
#include "calibrate_adc.cpp"

#include "high_energy_template_cluster.hpp"
#include "phase_scan_template.hpp"

#include <TGraphErrors.h>
#include <TLegend.h>
#include <TPaveText.h>

#include <array>
#include <cctype>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>

namespace high_energy_template_study {

namespace hetc = high_energy_template_cluster;
namespace pst = phase_scan_template;

constexpr int kRun = 336;
constexpr double kBeamEnergy = 5.0;
constexpr int kCrystals = 25;
constexpr int kSipms = 16;
constexpr int kDetectorChannels = kCrystals * kSipms;
constexpr int kSamples = 20;
constexpr int kFitStart = 4;
constexpr int kFitEnd = 18;
constexpr int kNeighborWindowId = 48;
constexpr double kExpectedReferenceMean = 5.05649197376;
constexpr double kExpectedReferenceResolution = 0.0171384058711;
constexpr int kExpectedReferenceEvents = 3161;

const std::array<int, 8> kInnerCrystals{{6, 7, 8, 11, 13, 16, 17, 18}};
const std::array<int, 4> kOuterCrystals{{2, 10, 14, 22}};

enum class Variant : int {
  reference_box_3x3 = 0,
  template_3x3 = 1,
  outer_2 = 2,
  outer_10 = 3,
  outer_14 = 4,
  outer_22 = 5,
  outer_all4 = 6,
  count = 7
};

constexpr int kVariants = static_cast<int>(Variant::count);

const std::array<const char*, kVariants> kVariantNames{{
    "reference_box_3x3", "template_3x3", "template_3x3_plus_2",
    "template_3x3_plus_10", "template_3x3_plus_14",
    "template_3x3_plus_22", "template_3x3_plus_all4"}};

struct Options {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string aligned_input = "outputs/high_energy_aligned/Run336_aligned.root";
  std::string reference_input =
      "outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root";
  std::string policy =
      "outputs/run411_neighbor_window_scan/channel_policy.csv";
  std::string neighbor_calibration =
      "outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv";
  std::string adc_scale_input =
      "outputs/run411_aligned/recommended_3x3_energy.root";
  std::string template_input =
      "outputs/phase_scan_template_validation/phase_scan_template_validation.root";
  std::string template_metadata =
      "outputs/run411_phase_scan_templates_robust/template_channel_calibration.csv";
  std::string template_summary =
      "outputs/run411_phase_scan_templates_robust/summary.txt";
  std::string output = "outputs/run336_high_energy_template_cluster";
  std::string tree = "events";
  double shift_min = -1.5;
  double shift_max = 1.5;
  double shift_step = 0.0625;
};

struct ChannelData {
  int detector = -1;
  int crystal = -1;
  int sipm = -1;
  int hardware = -1;
  bool enabled = false;
  double correction = std::numeric_limits<double>::quiet_NaN();
  double noise_sigma = 1.0;
  pst::FineTemplate templ{};
  double coefficient = std::numeric_limits<double>::quiet_NaN();
  bool template_complete = false;
};

struct ProfileWeights {
  std::array<double, kSamples> amplitude_weights{};
  double template_mean = 0.0;
  double information = 0.0;
  bool valid = false;
};

struct FrozenReference {
  Long64_t trigger_id = -1;
  UInt_t event_number = 0U;
  double central_energy = std::numeric_limits<double>::quiet_NaN();
  double reference_energy = std::numeric_limits<double>::quiet_NaN();
};

struct OuterQuality {
  bool available = false;
  bool bad_good = false;
  bool hamming = false;
  bool tot = false;
  bool saturation = false;
};

struct QualityCounters {
  long long events = 0;
  long long available = 0;
  long long bad_good = 0;
  long long hamming = 0;
  long long tot = 0;
  long long saturation = 0;
};

struct EventResult {
  Long64_t trigger_id = -1;
  UInt_t event_number = 0U;
  double shift = std::numeric_limits<double>::quiet_NaN();
  bool shift_boundary = false;
  double central_energy = std::numeric_limits<double>::quiet_NaN();
  double reference_energy = std::numeric_limits<double>::quiet_NaN();
  double inner_signal = std::numeric_limits<double>::quiet_NaN();
  std::array<bool, 4> outer_available{};
  std::array<double, 4> outer_signal{};
  std::array<double, kVariants> nominal_energy{};
  std::array<double, kVariants> direct_energy{};
};

struct PeakFit {
  bool valid = false;
  int status = -1;
  int covariance_status = 0;
  double mean = std::numeric_limits<double>::quiet_NaN();
  double mean_error = std::numeric_limits<double>::quiet_NaN();
  double sigma = std::numeric_limits<double>::quiet_NaN();
  double sigma_error = std::numeric_limits<double>::quiet_NaN();
  double resolution = std::numeric_limits<double>::quiet_NaN();
  double resolution_error = std::numeric_limits<double>::quiet_NaN();
  double fit_low = std::numeric_limits<double>::quiet_NaN();
  double fit_high = std::numeric_limits<double>::quiet_NaN();
  double chi2 = std::numeric_limits<double>::quiet_NaN();
  int ndf = 0;
};

struct Distribution {
  std::string scope;
  std::string comparison;
  std::string scale;
  std::string name;
  std::vector<double> values;
  PeakFit fit;
  double robust_resolution = std::numeric_limits<double>::quiet_NaN();
  std::unique_ptr<TH1D> histogram;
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
      << "Compare the established Run336 5-GeV hybrid 3x3 reconstruction "
         "with phase-template ADC fits in every noncentral crystal and "
         "optional outer-cardinal additions.\n\n"
      << "  --mapping FILE\n"
      << "  --aligned-input FILE\n"
      << "  --reference-input FILE\n"
      << "  --policy FILE\n"
      << "  --neighbor-calibration FILE\n"
      << "  --adc-scale-input FILE\n"
      << "  --template-input FILE\n"
      << "  --template-metadata FILE\n"
      << "  --template-summary FILE\n"
      << "  --output DIR\n"
      << "  --tree NAME\n"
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
      options.mapping = require_argument(argc, argv, index);
    } else if (argument == "--aligned-input") {
      options.aligned_input = require_argument(argc, argv, index);
    } else if (argument == "--reference-input") {
      options.reference_input = require_argument(argc, argv, index);
    } else if (argument == "--policy") {
      options.policy = require_argument(argc, argv, index);
    } else if (argument == "--neighbor-calibration") {
      options.neighbor_calibration = require_argument(argc, argv, index);
    } else if (argument == "--adc-scale-input") {
      options.adc_scale_input = require_argument(argc, argv, index);
    } else if (argument == "--template-input") {
      options.template_input = require_argument(argc, argv, index);
    } else if (argument == "--template-metadata") {
      options.template_metadata = require_argument(argc, argv, index);
    } else if (argument == "--template-summary") {
      options.template_summary = require_argument(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_argument(argc, argv, index);
    } else if (argument == "--tree") {
      options.tree = require_argument(argc, argv, index);
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  return {options, help};
}

std::map<std::string, std::size_t> csv_columns(
    const std::vector<std::string>& header) {
  std::map<std::string, std::size_t> columns;
  for (std::size_t index = 0U; index < header.size(); ++index) {
    columns.emplace(header[index], index);
  }
  return columns;
}

std::size_t required_column(const std::map<std::string, std::size_t>& columns,
                            const std::string& name,
                            const std::string& path) {
  const auto found = columns.find(name);
  if (found == columns.end()) {
    throw std::runtime_error(path + ": missing column " + name);
  }
  return found->second;
}

int parse_integer(const std::string& text, const std::string& context) {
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

double parse_number(const std::string& text, const std::string& context) {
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

bool same_or_nan(const double first, const double second) {
  return (std::isnan(first) && std::isnan(second)) || first == second;
}

bool is_relevant_crystal(const int crystal) {
  return std::find(kInnerCrystals.begin(), kInnerCrystals.end(), crystal) !=
             kInnerCrystals.end() ||
         std::find(kOuterCrystals.begin(), kOuterCrystals.end(), crystal) !=
             kOuterCrystals.end();
}

std::array<ChannelData, kDetectorChannels> load_channels(
    const Options& options, const std::vector<MappingRow>& mapping) {
  std::array<ChannelData, kDetectorChannels> channels{};
  std::array<bool, kDetectorChannels> mapped{};
  for (const MappingRow& row : mapping) {
    if (row.crystal < 0 || row.crystal >= kCrystals || row.sipm < 0 ||
        row.sipm >= kSipms) {
      throw std::runtime_error("mapping contains invalid crystal/SiPM");
    }
    const int detector = kSipms * row.crystal + row.sipm;
    ChannelData& channel = channels[static_cast<std::size_t>(detector)];
    if (mapped[static_cast<std::size_t>(detector)]) {
      throw std::runtime_error("duplicate detector channel in mapping");
    }
    mapped[static_cast<std::size_t>(detector)] = true;
    channel.detector = detector;
    channel.crystal = row.crystal;
    channel.sipm = row.sipm;
    channel.hardware = row.channel;
  }
  if (std::find(mapped.begin(), mapped.end(), false) != mapped.end()) {
    throw std::runtime_error("mapping does not cover all 400 channels");
  }

  std::ifstream policy(options.policy);
  std::string line;
  if (!policy || !std::getline(policy, line)) {
    throw std::runtime_error("cannot read channel policy: " + options.policy);
  }
  const auto header = split_csv(line);
  const auto columns = csv_columns(header);
  const std::size_t detector_col =
      required_column(columns, "detector_channel", options.policy);
  const std::size_t crystal_col =
      required_column(columns, "crystal", options.policy);
  const std::size_t sipm_col = required_column(columns, "sipm", options.policy);
  const std::size_t hardware_col =
      required_column(columns, "hardware_channel", options.policy);
  const std::size_t enabled_col =
      required_column(columns, "frozen_enabled", options.policy);
  const std::size_t correction_col =
      required_column(columns, "missing_channel_correction", options.policy);
  std::array<bool, kDetectorChannels> seen_policy{};
  int line_number = 1;
  while (std::getline(policy, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    const std::string context =
        options.policy + ":" + std::to_string(line_number);
    if (fields.size() != header.size()) {
      throw std::runtime_error(context + ": wrong field count");
    }
    const int detector = parse_integer(fields[detector_col], context);
    if (detector < 0 || detector >= kDetectorChannels ||
        seen_policy[static_cast<std::size_t>(detector)]) {
      throw std::runtime_error(context + ": duplicate/invalid detector");
    }
    seen_policy[static_cast<std::size_t>(detector)] = true;
    ChannelData& channel = channels[static_cast<std::size_t>(detector)];
    if (parse_integer(fields[crystal_col], context) != channel.crystal ||
        parse_integer(fields[sipm_col], context) != channel.sipm ||
        parse_integer(fields[hardware_col], context) != channel.hardware) {
      throw std::runtime_error(context + ": policy/mapping mismatch");
    }
    channel.enabled = parse_integer(fields[enabled_col], context) != 0;
    channel.correction = parse_number(fields[correction_col], context);
  }
  if (std::find(seen_policy.begin(), seen_policy.end(), false) !=
      seen_policy.end()) {
    throw std::runtime_error(options.policy + ": incomplete detector coverage");
  }

  std::ifstream metadata(options.template_metadata);
  if (!metadata || !std::getline(metadata, line)) {
    throw std::runtime_error("cannot read template metadata: " +
                             options.template_metadata);
  }
  const auto metadata_header = split_csv(line);
  const auto metadata_columns = csv_columns(metadata_header);
  const std::size_t metadata_detector_col = required_column(
      metadata_columns, "detector_channel", options.template_metadata);
  const std::size_t noise_col = required_column(
      metadata_columns, "noise_sigma", options.template_metadata);
  std::array<bool, kDetectorChannels> seen_noise{};
  line_number = 1;
  while (std::getline(metadata, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    const std::string context =
        options.template_metadata + ":" + std::to_string(line_number);
    if (fields.size() != metadata_header.size()) {
      throw std::runtime_error(context + ": wrong field count");
    }
    const int detector = parse_integer(fields[metadata_detector_col], context);
    if (detector < 0 || detector >= kDetectorChannels ||
        seen_noise[static_cast<std::size_t>(detector)]) {
      throw std::runtime_error(context + ": duplicate/invalid detector");
    }
    seen_noise[static_cast<std::size_t>(detector)] = true;
    const double noise = parse_number(fields[noise_col], context);
    channels[static_cast<std::size_t>(detector)].noise_sigma =
        std::isfinite(noise) && noise > 0.1 ? noise : 1.0;
  }
  if (std::find(seen_noise.begin(), seen_noise.end(), false) !=
      seen_noise.end()) {
    throw std::runtime_error(options.template_metadata +
                             ": incomplete noise coverage");
  }

  std::unique_ptr<TFile> template_file(
      TFile::Open(options.template_input.c_str(), "READ"));
  if (!template_file || template_file->IsZombie()) {
    throw std::runtime_error("cannot read template ROOT file: " +
                             options.template_input);
  }
  TTree* tree = nullptr;
  template_file->GetObject("phase_templates", tree);
  if (tree == nullptr) {
    throw std::runtime_error("missing phase_templates tree in " +
                             options.template_input);
  }
  for (const char* branch : {"crystal", "sipm", "hardware_channel",
                             "fine_index", "smoothed_template",
                             "template_coefficient"}) {
    if (tree->GetBranch(branch) == nullptr) {
      throw std::runtime_error(options.template_input + ": missing branch " +
                               branch);
    }
  }
  tree->SetBranchStatus("*", 0);
  for (const char* branch : {"crystal", "sipm", "hardware_channel",
                             "fine_index", "smoothed_template",
                             "template_coefficient"}) {
    tree->SetBranchStatus(branch, 1);
  }
  int crystal = -1;
  int sipm = -1;
  int hardware = -1;
  int fine_index = -1;
  double value = 0.0;
  double coefficient = 0.0;
  tree->SetBranchAddress("crystal", &crystal);
  tree->SetBranchAddress("sipm", &sipm);
  tree->SetBranchAddress("hardware_channel", &hardware);
  tree->SetBranchAddress("fine_index", &fine_index);
  tree->SetBranchAddress("smoothed_template", &value);
  tree->SetBranchAddress("template_coefficient", &coefficient);
  std::vector<bool> seen_template(
      static_cast<std::size_t>(kDetectorChannels) * pst::kFineSampleCount,
      false);
  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    if (tree->GetEntry(entry) <= 0 || crystal < 0 || crystal >= kCrystals ||
        sipm < 0 || sipm >= kSipms || fine_index < 0 ||
        fine_index >= static_cast<int>(pst::kFineSampleCount) ||
        !std::isfinite(value)) {
      throw std::runtime_error(options.template_input +
                               ": invalid template tree entry");
    }
    const int detector = kSipms * crystal + sipm;
    ChannelData& channel = channels[static_cast<std::size_t>(detector)];
    if (hardware != channel.hardware) {
      throw std::runtime_error(options.template_input +
                               ": template/mapping mismatch");
    }
    const std::size_t cell =
        static_cast<std::size_t>(detector) * pst::kFineSampleCount +
        static_cast<std::size_t>(fine_index);
    if (seen_template[cell]) {
      throw std::runtime_error(options.template_input +
                               ": duplicate template bin");
    }
    seen_template[cell] = true;
    channel.templ[static_cast<std::size_t>(fine_index)] = value;
    if (fine_index == 0) {
      channel.coefficient = coefficient;
    } else if (!same_or_nan(channel.coefficient, coefficient)) {
      throw std::runtime_error(options.template_input +
                               ": coefficient changes within a channel");
    }
  }
  tree->ResetBranchAddresses();
  if (std::find(seen_template.begin(), seen_template.end(), false) !=
      seen_template.end()) {
    throw std::runtime_error(options.template_input +
                             ": incomplete template coverage");
  }
  for (ChannelData& channel : channels) {
    channel.template_complete = std::isfinite(channel.coefficient) &&
                                channel.coefficient > 0.0;
  }

  for (int crystal_id = 0; crystal_id < kCrystals; ++crystal_id) {
    if (!is_relevant_crystal(crystal_id)) {
      continue;
    }
    std::size_t enabled = 0U;
    double correction = std::numeric_limits<double>::quiet_NaN();
    for (const ChannelData& channel : channels) {
      if (channel.crystal != crystal_id || !channel.enabled) {
        continue;
      }
      ++enabled;
      if (!channel.template_complete) {
        throw std::runtime_error("missing valid template calibration for detector " +
                                 std::to_string(channel.detector));
      }
      if (!std::isfinite(correction)) {
        correction = channel.correction;
      } else if (std::abs(correction - channel.correction) > 1.0e-12) {
        throw std::runtime_error("inconsistent correction within crystal " +
                                 std::to_string(crystal_id));
      }
    }
    const double expected = hetc::missing_channel_correction(enabled);
    if (std::abs(correction - expected) > 1.0e-9) {
      throw std::runtime_error("policy correction disagrees with 16/N for crystal " +
                               std::to_string(crystal_id));
    }
  }
  return channels;
}

double load_adc_scale(const std::string& path) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot read ADC scale: " + path);
  }
  TTree* summary = nullptr;
  input->GetObject("summary", summary);
  if (summary == nullptr || summary->GetEntries() != 1 ||
      summary->GetBranch("gev_per_signal") == nullptr) {
    throw std::runtime_error(path + ": invalid ADC scale summary");
  }
  double scale = 0.0;
  summary->SetBranchAddress("gev_per_signal", &scale);
  if (summary->GetEntry(0) <= 0 || !(scale > 0.0) || !std::isfinite(scale)) {
    throw std::runtime_error(path + ": invalid gev_per_signal");
  }
  summary->ResetBranchAddresses();
  return scale;
}

double load_box_target(const std::string& path) {
  std::ifstream input(path);
  std::string line;
  if (!input || !std::getline(input, line)) {
    throw std::runtime_error("cannot read neighbor calibration: " + path);
  }
  const auto header = split_csv(line);
  const auto columns = csv_columns(header);
  const std::size_t window_col = required_column(columns, "window_id", path);
  const std::size_t target_col = required_column(columns, "global_target", path);
  double target = std::numeric_limits<double>::quiet_NaN();
  int found = 0;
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
    if (parse_integer(fields[window_col], context) != kNeighborWindowId) {
      continue;
    }
    const double value = parse_number(fields[target_col], context);
    if (!std::isfinite(target)) {
      target = value;
    } else if (std::abs(target - value) > 1.0e-9) {
      throw std::runtime_error(context + ": inconsistent window target");
    }
    ++found;
  }
  if (found < 100 || !(target > 0.0) || !std::isfinite(target)) {
    throw std::runtime_error(path + ": missing window-48 global target");
  }
  return target;
}

double load_template_target(const std::string& path) {
  std::ifstream input(path);
  std::string line;
  const std::string prefix = "Template coefficient target:";
  while (std::getline(input, line)) {
    const std::size_t position = line.find(prefix);
    if (position == std::string::npos) {
      continue;
    }
    const std::string value = trim(line.substr(position + prefix.size()));
    const std::size_t end = value.find(' ');
    const double target = parse_number(value.substr(0, end), path);
    if (!(target > 0.0) || !std::isfinite(target)) {
      break;
    }
    return target;
  }
  throw std::runtime_error("cannot find exact template target in " + path);
}

std::unordered_map<Long64_t, FrozenReference> load_frozen_reference(
    const Options& options) {
  std::unique_ptr<TFile> input(
      TFile::Open(options.reference_input.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot read frozen high-energy output: " +
                             options.reference_input);
  }
  TTree* tree = nullptr;
  input->GetObject("hybrid_events", tree);
  if (tree == nullptr) {
    throw std::runtime_error(options.reference_input +
                             ": missing hybrid_events tree");
  }
  for (const char* branch :
       {"run", "trigger_id", "event_number", "training", "rejection",
        "eventwise_valid", "all_central_tot", "capped_tot_channels",
        "energy_local_energy_holdout_gev",
        "central_sipm_energy_holdout_gev"}) {
    if (tree->GetBranch(branch) == nullptr) {
      throw std::runtime_error(options.reference_input + ": missing branch " +
                               branch);
    }
  }
  tree->SetBranchStatus("*", 0);
  for (const char* branch :
       {"run", "trigger_id", "event_number", "training", "rejection",
        "eventwise_valid", "all_central_tot", "capped_tot_channels",
        "energy_local_energy_holdout_gev",
        "central_sipm_energy_holdout_gev"}) {
    tree->SetBranchStatus(branch, 1);
  }
  Int_t run = 0;
  Long64_t trigger_id = -1;
  UInt_t event_number = 0U;
  Bool_t training = kFALSE;
  Int_t rejection = 0;
  Bool_t eventwise_valid = kFALSE;
  Bool_t all_central_tot = kFALSE;
  Int_t capped_tot_channels = 0;
  Double_t reference_energy = 0.0;
  Double_t central_channels[kSipms]{};
  tree->SetBranchAddress("run", &run);
  tree->SetBranchAddress("trigger_id", &trigger_id);
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("training", &training);
  tree->SetBranchAddress("rejection", &rejection);
  tree->SetBranchAddress("eventwise_valid", &eventwise_valid);
  tree->SetBranchAddress("all_central_tot", &all_central_tot);
  tree->SetBranchAddress("capped_tot_channels", &capped_tot_channels);
  tree->SetBranchAddress("energy_local_energy_holdout_gev", &reference_energy);
  tree->SetBranchAddress("central_sipm_energy_holdout_gev", central_channels);
  std::unordered_map<Long64_t, FrozenReference> result;
  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed reading frozen hybrid event");
    }
    if (run != kRun || training || rejection != 0 || !eventwise_valid ||
        !all_central_tot || capped_tot_channels != 0) {
      continue;
    }
    FrozenReference event;
    event.trigger_id = trigger_id;
    event.event_number = event_number;
    event.central_energy =
        std::accumulate(std::begin(central_channels), std::end(central_channels),
                        0.0);
    event.reference_energy = reference_energy;
    if (!std::isfinite(event.central_energy) ||
        !std::isfinite(event.reference_energy) || event.central_energy <= 0.0 ||
        event.reference_energy <= 0.0 ||
        !result.emplace(trigger_id, event).second) {
      throw std::runtime_error("invalid/duplicate frozen Run336 reference event");
    }
  }
  tree->ResetBranchAddresses();
  if (result.size() != static_cast<std::size_t>(kExpectedReferenceEvents)) {
    throw std::runtime_error(
        "strict frozen Run336 selection changed: expected " +
        std::to_string(kExpectedReferenceEvents) + ", found " +
        std::to_string(result.size()));
  }
  return result;
}

ProfileWeights make_profile(const ChannelData& channel, const double shift) {
  ProfileWeights result;
  if (!channel.enabled || !channel.template_complete) {
    return result;
  }
  const int count = kFitEnd - kFitStart + 1;
  std::array<double, kSamples> values{};
  double sum = 0.0;
  for (int sample = kFitStart; sample <= kFitEnd; ++sample) {
    const double value =
        pst::interpolate(channel.templ, static_cast<double>(sample) - shift);
    values[static_cast<std::size_t>(sample)] = value;
    sum += value;
  }
  result.template_mean = sum / static_cast<double>(count);
  double denominator = 0.0;
  for (int sample = kFitStart; sample <= kFitEnd; ++sample) {
    const double centered =
        values[static_cast<std::size_t>(sample)] - result.template_mean;
    denominator += centered * centered;
  }
  if (!(denominator > 1.0e-15)) {
    return result;
  }
  for (int sample = kFitStart; sample <= kFitEnd; ++sample) {
    result.amplitude_weights[static_cast<std::size_t>(sample)] =
        (values[static_cast<std::size_t>(sample)] - result.template_mean) /
        denominator;
  }
  result.information =
      denominator / (channel.noise_sigma * channel.noise_sigma);
  result.valid = std::isfinite(result.information) && result.information > 0.0;
  return result;
}

double profile_amplitude(const ProfileWeights& profile,
                         const pst::Waveform& waveform) {
  double amplitude = 0.0;
  for (int sample = kFitStart; sample <= kFitEnd; ++sample) {
    amplitude += profile.amplitude_weights[static_cast<std::size_t>(sample)] *
                 waveform[static_cast<std::size_t>(sample)];
  }
  return amplitude;
}

double waveform_pedestal(const UInt_t* adc) {
  return (static_cast<double>(adc[0]) + static_cast<double>(adc[1]) +
          static_cast<double>(adc[2])) /
         3.0;
}

OuterQuality crystal_quality(
    const int crystal, const std::array<ChannelData, kDetectorChannels>& channels,
    const std::array<Bool_t, kHardwareChannels>& good,
    const std::array<UInt_t, kHardwareChannels * kSamples>& adc,
    const std::array<UInt_t, kHardwareChannels * kSamples>& tot,
    const std::array<UInt_t, kHardwareChannels * kSamples>& hamming) {
  OuterQuality result;
  result.available = true;
  for (const ChannelData& channel : channels) {
    if (channel.crystal != crystal || !channel.enabled) {
      continue;
    }
    const std::size_t hardware = static_cast<std::size_t>(channel.hardware);
    const std::size_t offset = hardware * kSamples;
    result.bad_good = result.bad_good || !good[hardware];
    for (int sample = 0; sample < kSamples; ++sample) {
      const std::size_t cell = offset + static_cast<std::size_t>(sample);
      result.hamming = result.hamming || hamming[cell] != 0U;
      result.tot = result.tot || tot[cell] != 0U;
      result.saturation = result.saturation || adc[cell] >= kAdcSaturation;
    }
  }
  result.available =
      !(result.bad_good || result.hamming || result.tot || result.saturation);
  return result;
}

double crystal_template_signal(
    const int crystal, const std::size_t shift_index,
    const std::array<ChannelData, kDetectorChannels>& channels,
    const std::vector<std::array<ProfileWeights, kDetectorChannels>>& profiles,
    const std::array<pst::Waveform, kDetectorChannels>& waveforms) {
  double signal = 0.0;
  double correction = std::numeric_limits<double>::quiet_NaN();
  int enabled = 0;
  for (const ChannelData& channel : channels) {
    if (channel.crystal != crystal || !channel.enabled) {
      continue;
    }
    const ProfileWeights& profile =
        profiles[shift_index][static_cast<std::size_t>(channel.detector)];
    if (!profile.valid || !std::isfinite(channel.coefficient)) {
      throw std::runtime_error("invalid profile for detector " +
                               std::to_string(channel.detector));
    }
    const double amplitude = profile_amplitude(
        profile, waveforms[static_cast<std::size_t>(channel.detector)]);
    signal += channel.coefficient * amplitude;
    correction = channel.correction;
    ++enabled;
  }
  if (enabled == 0 || !(correction > 0.0) || !std::isfinite(signal)) {
    throw std::runtime_error("cannot form template signal for crystal " +
                             std::to_string(crystal));
  }
  return correction * signal;
}

std::vector<EventResult> evaluate_events(
    const Options& options,
    const std::unordered_map<Long64_t, FrozenReference>& references,
    const std::array<ChannelData, kDetectorChannels>& channels,
    const std::vector<double>& shifts,
    const std::vector<std::array<ProfileWeights, kDetectorChannels>>& profiles,
    const double nominal_scale, const double direct_scale,
    std::array<QualityCounters, 4>& quality_counters) {
  std::unique_ptr<TFile> input(TFile::Open(options.aligned_input.c_str(), "READ"));
  if (!input || input->IsZombie() || input->TestBit(TFile::kRecovered)) {
    throw std::runtime_error("cannot read aligned Run336 input: " +
                             options.aligned_input);
  }
  TTree* events = nullptr;
  TTree* reassociation = nullptr;
  input->GetObject(options.tree.c_str(), events);
  input->GetObject("reassociation", reassociation);
  if (events == nullptr || reassociation == nullptr ||
      events->GetEntries() != reassociation->GetEntries()) {
    throw std::runtime_error(options.aligned_input +
                             ": invalid event/reassociation trees");
  }
  for (const char* branch : {"event_number", "num_samples", "adc", "tot",
                             "hamming", "good_channel_16i"}) {
    if (events->GetBranch(branch) == nullptr) {
      throw std::runtime_error(options.aligned_input + ": missing branch " +
                               branch);
    }
  }
  if (reassociation->GetBranch("trigger_id") == nullptr) {
    throw std::runtime_error(options.aligned_input +
                             ": missing reassociation.trigger_id");
  }
  events->SetBranchStatus("*", 0);
  for (const char* branch : {"event_number", "num_samples", "adc", "tot",
                             "hamming", "good_channel_16i"}) {
    events->SetBranchStatus(branch, 1);
  }
  reassociation->SetBranchStatus("*", 0);
  reassociation->SetBranchStatus("trigger_id", 1);
  UInt_t event_number = 0U;
  UInt_t num_samples = 0U;
  Long64_t trigger_id = -1;
  std::array<UInt_t, kHardwareChannels * kSamples> adc{};
  std::array<UInt_t, kHardwareChannels * kSamples> tot{};
  std::array<UInt_t, kHardwareChannels * kSamples> hamming{};
  std::array<Bool_t, kHardwareChannels> good{};
  events->SetBranchAddress("event_number", &event_number);
  events->SetBranchAddress("num_samples", &num_samples);
  events->SetBranchAddress("adc", adc.data());
  events->SetBranchAddress("tot", tot.data());
  events->SetBranchAddress("hamming", hamming.data());
  events->SetBranchAddress("good_channel_16i", good.data());
  reassociation->SetBranchAddress("trigger_id", &trigger_id);
  events->SetCacheSize(64LL * 1024LL * 1024LL);

  std::vector<EventResult> results;
  results.reserve(references.size());
  std::set<Long64_t> seen;
  for (Long64_t entry = 0; entry < events->GetEntries(); ++entry) {
    if (events->GetEntry(entry) <= 0 || reassociation->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed reading aligned Run336 entry");
    }
    const auto reference = references.find(trigger_id);
    if (reference == references.end()) {
      continue;
    }
    if (!seen.insert(trigger_id).second ||
        event_number != reference->second.event_number ||
        num_samples < static_cast<UInt_t>(kSamples)) {
      throw std::runtime_error("frozen/aligned Run336 event mismatch");
    }

    std::array<pst::Waveform, kDetectorChannels> waveforms{};
    for (const ChannelData& channel : channels) {
      if (!channel.enabled || !is_relevant_crystal(channel.crystal)) {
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
    for (const int crystal : kInnerCrystals) {
      if (!crystal_quality(crystal, channels, good, adc, tot, hamming)
               .available) {
        throw std::runtime_error(
            "frozen strict event fails an inner-crystal ADC requirement");
      }
    }

    std::size_t best_shift = 0U;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::size_t shift_index = 0U; shift_index < shifts.size();
         ++shift_index) {
      double score = 0.0;
      for (const ChannelData& channel : channels) {
        if (!channel.enabled ||
            std::find(kInnerCrystals.begin(), kInnerCrystals.end(),
                      channel.crystal) == kInnerCrystals.end()) {
          continue;
        }
        const ProfileWeights& profile =
            profiles[shift_index][static_cast<std::size_t>(channel.detector)];
        if (!profile.valid) {
          continue;
        }
        const double amplitude = profile_amplitude(
            profile, waveforms[static_cast<std::size_t>(channel.detector)]);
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
    if (!std::isfinite(best_score) || !(best_score > 0.0)) {
      throw std::runtime_error("cannot determine shared Run336 template time");
    }

    EventResult result;
    result.trigger_id = trigger_id;
    result.event_number = event_number;
    result.shift = shifts[best_shift];
    result.shift_boundary =
        best_shift == 0U || best_shift + 1U == shifts.size();
    result.central_energy = reference->second.central_energy;
    result.reference_energy = reference->second.reference_energy;
    result.inner_signal = 0.0;
    for (const int crystal : kInnerCrystals) {
      result.inner_signal += crystal_template_signal(
          crystal, best_shift, channels, profiles, waveforms);
    }
    for (std::size_t outer = 0U; outer < kOuterCrystals.size(); ++outer) {
      const OuterQuality quality = crystal_quality(
          kOuterCrystals[outer], channels, good, adc, tot, hamming);
      QualityCounters& counters = quality_counters[outer];
      ++counters.events;
      counters.available += quality.available;
      counters.bad_good += quality.bad_good;
      counters.hamming += quality.hamming;
      counters.tot += quality.tot;
      counters.saturation += quality.saturation;
      result.outer_available[outer] = quality.available;
      result.outer_signal[outer] = quality.available
                                       ? crystal_template_signal(
                                             kOuterCrystals[outer], best_shift,
                                             channels, profiles, waveforms)
                                       : std::numeric_limits<double>::quiet_NaN();
    }

    result.nominal_energy.fill(std::numeric_limits<double>::quiet_NaN());
    result.direct_energy.fill(std::numeric_limits<double>::quiet_NaN());
    result.nominal_energy[0] = result.reference_energy;
    result.direct_energy[0] = result.reference_energy;
    result.nominal_energy[1] =
        result.central_energy + nominal_scale * result.inner_signal;
    result.direct_energy[1] =
        result.central_energy + direct_scale * result.inner_signal;
    bool all_outer = true;
    double all_outer_signal = 0.0;
    for (std::size_t outer = 0U; outer < kOuterCrystals.size(); ++outer) {
      all_outer = all_outer && result.outer_available[outer];
      if (result.outer_available[outer]) {
        all_outer_signal += result.outer_signal[outer];
        result.nominal_energy[outer + 2U] =
            result.nominal_energy[1] + nominal_scale * result.outer_signal[outer];
        result.direct_energy[outer + 2U] =
            result.direct_energy[1] + direct_scale * result.outer_signal[outer];
      }
    }
    if (all_outer) {
      result.nominal_energy[6] =
          result.nominal_energy[1] + nominal_scale * all_outer_signal;
      result.direct_energy[6] =
          result.direct_energy[1] + direct_scale * all_outer_signal;
    }
    results.push_back(result);
  }
  events->ResetBranchAddresses();
  reassociation->ResetBranchAddresses();
  if (results.size() != references.size() || seen.size() != references.size()) {
    throw std::runtime_error("not all frozen Run336 events were found in alignment");
  }
  return results;
}

std::vector<double> smooth_bins(const TH1D& histogram) {
  std::vector<double> bins(
      static_cast<std::size_t>(histogram.GetNbinsX()), 0.0);
  for (int bin = 1; bin <= histogram.GetNbinsX(); ++bin) {
    bins[static_cast<std::size_t>(bin - 1)] = histogram.GetBinContent(bin);
  }
  return adc_calibration::smooth_gaussian_bins(bins);
}

PeakFit fit_peak(TH1D& histogram, const std::string& function_name) {
  PeakFit result;
  if (histogram.GetEntries() < 100.0) {
    return result;
  }
  const std::vector<double> smoothed = smooth_bins(histogram);
  const std::size_t peak_index =
      adc_calibration::rightmost_significant_peak(smoothed);
  const int peak_bin = static_cast<int>(peak_index + 1U);
  const double peak_seed = histogram.GetBinCenter(peak_bin);
  const double crossing_height = smoothed[peak_index] * std::exp(-0.5);
  double crossing = std::numeric_limits<double>::quiet_NaN();
  for (int bin = peak_bin + 1; bin <= histogram.GetNbinsX(); ++bin) {
    const double current = smoothed[static_cast<std::size_t>(bin - 1)];
    if (current > crossing_height) {
      continue;
    }
    const double previous = smoothed[static_cast<std::size_t>(bin - 2)];
    const double fraction = previous == current
                                ? 0.0
                                : (previous - crossing_height) /
                                      (previous - current);
    crossing = histogram.GetBinCenter(bin - 1) +
               fraction * histogram.GetBinWidth(bin);
    break;
  }
  const double span =
      histogram.GetXaxis()->GetXmax() - histogram.GetXaxis()->GetXmin();
  const double minimum_sigma = 1.5 * histogram.GetBinWidth(1);
  const double maximum_sigma =
      std::min(0.12 * span, 0.25 * std::abs(peak_seed));
  double sigma_seed =
      std::isfinite(crossing) ? crossing - peak_seed : 0.06 * span;
  sigma_seed = std::max(minimum_sigma, std::min(sigma_seed, maximum_sigma));
  result.fit_low = std::max(histogram.GetXaxis()->GetXmin(),
                            peak_seed - 2.0 * sigma_seed);
  result.fit_high = std::min(histogram.GetXaxis()->GetXmax(),
                             peak_seed + 2.0 * sigma_seed);
  TF1 fit(function_name.c_str(), "gaus", result.fit_low, result.fit_high);
  double height = 0.0;
  for (int bin = histogram.FindBin(result.fit_low);
       bin <= histogram.FindBin(result.fit_high); ++bin) {
    height = std::max(height, histogram.GetBinContent(bin));
  }
  fit.SetParameters(height, peak_seed, sigma_seed);
  fit.SetParLimits(0, 0.0, 10.0 * std::max(1.0, height));
  fit.SetParLimits(1, peak_seed - 0.5 * sigma_seed,
                   peak_seed + 0.5 * sigma_seed);
  fit.SetParLimits(2, 0.5 * sigma_seed, 1.5 * sigma_seed);
  const TFitResultPtr fit_result = histogram.Fit(&fit, "LBQ0SR");
  result.status = fit_result.Get() == nullptr ? -1 : static_cast<int>(fit_result);
  result.covariance_status =
      fit_result.Get() == nullptr ? 0 : fit_result->CovMatrixStatus();
  result.mean = fit.GetParameter(1);
  result.sigma = std::abs(fit.GetParameter(2));
  result.mean_error = fit.GetParError(1);
  result.sigma_error = fit.GetParError(2);
  result.chi2 = fit.GetChisquare();
  result.ndf = fit.GetNDF();
  result.valid = result.status == 0 && result.covariance_status >= 2 &&
                 result.mean > 0.0 && result.sigma > 0.0;
  if (result.valid) {
    result.resolution = result.sigma / result.mean;
    result.resolution_error =
        result.resolution *
        std::sqrt(std::pow(result.sigma_error / result.sigma, 2) +
                  std::pow(result.mean_error / result.mean, 2));
  }
  return result;
}

std::unique_ptr<TH1D> make_histogram(const std::vector<double>& values,
                                     const std::string& name,
                                     const std::string& title, PeakFit& fit) {
  if (values.empty()) {
    throw std::runtime_error("cannot histogram an empty distribution: " + name);
  }
  double low = hetc::interpolated_quantile(values, 0.001);
  double high = hetc::interpolated_quantile(values, 0.999);
  if (!(high > low)) {
    low -= 0.5;
    high += 0.5;
  }
  const double margin = 0.03 * (high - low);
  low -= margin;
  high += margin;
  std::unique_ptr<TH1D> histogram(
      new TH1D(name.c_str(), title.c_str(), 120, low, high));
  histogram->SetDirectory(nullptr);
  for (const double value : values) {
    if (std::isfinite(value)) {
      histogram->Fill(value);
    }
  }
  fit = fit_peak(*histogram, name + "_gaussian");
  return histogram;
}

std::string safe_name(std::string text) {
  for (char& character : text) {
    if (!std::isalnum(static_cast<unsigned char>(character))) {
      character = '_';
    }
  }
  return text;
}

Distribution make_distribution(const std::string& scope,
                               const std::string& comparison,
                               const std::string& scale,
                               const std::string& name,
                               std::vector<double> values) {
  Distribution result;
  result.scope = scope;
  result.comparison = comparison;
  result.scale = scale;
  result.name = name;
  result.values = std::move(values);
  result.robust_resolution = hetc::r68_over_median(result.values);
  const std::string histogram_name = safe_name(
      scope + "_" + comparison + "_" + scale + "_" + name);
  result.histogram = make_histogram(
      result.values, histogram_name,
      name + ";Reconstructed energy [GeV];Events", result.fit);
  if (!result.fit.valid) {
    throw std::runtime_error("invalid Gaussian fit for " + histogram_name);
  }
  return result;
}

std::vector<double> collect_variant(const std::vector<EventResult>& events,
                                    const bool nominal, const int variant,
                                    const int required_variant = -1) {
  std::vector<double> values;
  values.reserve(events.size());
  for (const EventResult& event : events) {
    const auto& energies = nominal ? event.nominal_energy : event.direct_energy;
    if (required_variant >= 0 &&
        !std::isfinite(energies[static_cast<std::size_t>(required_variant)])) {
      continue;
    }
    const double value = energies[static_cast<std::size_t>(variant)];
    if (std::isfinite(value)) {
      values.push_back(value);
    }
  }
  return values;
}

std::vector<Distribution> build_distributions(
    const std::vector<EventResult>& events) {
  std::vector<Distribution> distributions;
  distributions.reserve(60U);
  distributions.push_back(make_distribution(
      "independent", "all", "reference", kVariantNames[0],
      collect_variant(events, true, 0)));
  for (const bool nominal : {true, false}) {
    const std::string scale = nominal ? "target_matched" : "direct_unmatched";
    for (int variant = 1; variant < kVariants; ++variant) {
      distributions.push_back(make_distribution(
          "independent", "all", scale,
          kVariantNames[static_cast<std::size_t>(variant)],
          collect_variant(events, nominal, variant)));
    }
  }
  for (int candidate = 2; candidate < kVariants; ++candidate) {
    const std::string comparison = kVariantNames[static_cast<std::size_t>(candidate)];
    distributions.push_back(make_distribution(
        "matched", comparison, "reference", kVariantNames[0],
        collect_variant(events, true, 0, candidate)));
    for (const bool nominal : {true, false}) {
      const std::string scale = nominal ? "target_matched" : "direct_unmatched";
      distributions.push_back(make_distribution(
          "matched", comparison, scale, kVariantNames[1],
          collect_variant(events, nominal, 1, candidate)));
      distributions.push_back(make_distribution(
          "matched", comparison, scale,
          kVariantNames[static_cast<std::size_t>(candidate)],
          collect_variant(events, nominal, candidate, candidate)));
    }
  }
  distributions.push_back(make_distribution(
      "common_all4", "all", "reference", kVariantNames[0],
      collect_variant(events, true, 0, 6)));
  for (const bool nominal : {true, false}) {
    const std::string scale = nominal ? "target_matched" : "direct_unmatched";
    for (int variant = 1; variant < kVariants; ++variant) {
      distributions.push_back(make_distribution(
          "common_all4", "all", scale,
          kVariantNames[static_cast<std::size_t>(variant)],
          collect_variant(events, nominal, variant, 6)));
    }
  }
  return distributions;
}

const Distribution& find_distribution(
    const std::vector<Distribution>& distributions, const std::string& scope,
    const std::string& comparison, const std::string& scale,
    const std::string& name) {
  for (const Distribution& distribution : distributions) {
    if (distribution.scope == scope && distribution.comparison == comparison &&
        distribution.scale == scale && distribution.name == name) {
      return distribution;
    }
  }
  throw std::runtime_error("missing distribution " + scope + "/" + comparison +
                           "/" + scale + "/" + name);
}

void draw_fit(Distribution& distribution) {
  TH1D& histogram = *distribution.histogram;
  histogram.SetStats(kFALSE);
  histogram.SetLineColor(kBlue + 1);
  histogram.SetLineWidth(2);
  histogram.Draw("hist");
  TF1* function = histogram.GetFunction(
      (std::string(histogram.GetName()) + "_gaussian").c_str());
  if (function != nullptr) {
    function->SetBit(TF1::kNotDraw, kFALSE);
    function->SetLineColor(kRed + 1);
    function->SetLineWidth(2);
    function->Draw("same");
  }
  TLatex label;
  label.SetNDC();
  label.SetTextSize(0.042);
  label.DrawLatex(0.15, 0.84,
                  Form("N = %zu", distribution.values.size()));
  label.DrawLatex(0.15, 0.78,
                  Form("#mu = %.4f GeV", distribution.fit.mean));
  label.DrawLatex(0.15, 0.72,
                  Form("#sigma/#mu = %.3f #pm %.3f%%",
                       100.0 * distribution.fit.resolution,
                       100.0 * distribution.fit.resolution_error));
  label.DrawLatex(0.15, 0.66,
                  Form("R_{68}/median = %.3f%%",
                       100.0 * distribution.robust_resolution));
}

void write_fit_csv(const std::string& path,
                   const std::vector<Distribution>& distributions,
                   const std::size_t base_events) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "scope,comparison,scale,distribution,events,retention,fit_mean_gev,"
            "fit_mean_error_gev,fit_sigma_gev,fit_sigma_error_gev,resolution,"
            "resolution_error,robust_r68_over_median,fit_low,fit_high,"
            "fit_status,fit_covariance_status,fit_chi2,fit_ndf,chi2_ndf\n";
  output << std::setprecision(12);
  for (const Distribution& result : distributions) {
    output << result.scope << ',' << result.comparison << ',' << result.scale
           << ',' << result.name << ',' << result.values.size() << ','
           << static_cast<double>(result.values.size()) /
                  static_cast<double>(base_events)
           << ',' << result.fit.mean << ',' << result.fit.mean_error << ','
           << result.fit.sigma << ',' << result.fit.sigma_error << ','
           << result.fit.resolution << ',' << result.fit.resolution_error << ','
           << result.robust_resolution << ',' << result.fit.fit_low << ','
           << result.fit.fit_high << ',' << result.fit.status << ','
           << result.fit.covariance_status << ',' << result.fit.chi2 << ','
           << result.fit.ndf << ','
           << (result.fit.ndf > 0 ? result.fit.chi2 / result.fit.ndf
                                  : std::numeric_limits<double>::quiet_NaN())
           << '\n';
  }
}

void write_paired_csv(const std::string& path,
                      const std::vector<Distribution>& distributions,
                      const std::size_t base_events) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "candidate,scale,events,retention,reference_resolution,"
            "template3_resolution,candidate_resolution,"
            "candidate_minus_template3_resolution,reference_robust,"
            "template3_robust,candidate_robust,"
            "candidate_minus_template3_robust,candidate_mean_gev,"
            "candidate_response_bias\n";
  output << std::setprecision(12);
  for (int candidate = 2; candidate < kVariants; ++candidate) {
    const std::string name = kVariantNames[static_cast<std::size_t>(candidate)];
    const Distribution& reference = find_distribution(
        distributions, "matched", name, "reference", kVariantNames[0]);
    for (const std::string& scale : {std::string("target_matched"),
                                     std::string("direct_unmatched")}) {
      const Distribution& baseline = find_distribution(
          distributions, "matched", name, scale, kVariantNames[1]);
      const Distribution& result = find_distribution(
          distributions, "matched", name, scale, name);
      output << name << ',' << scale << ',' << result.values.size() << ','
             << static_cast<double>(result.values.size()) /
                    static_cast<double>(base_events)
             << ',' << reference.fit.resolution << ','
             << baseline.fit.resolution << ',' << result.fit.resolution << ','
             << result.fit.resolution - baseline.fit.resolution << ','
             << reference.robust_resolution << ','
             << baseline.robust_resolution << ',' << result.robust_resolution
             << ',' << result.robust_resolution - baseline.robust_resolution
             << ',' << result.fit.mean << ','
             << result.fit.mean / kBeamEnergy - 1.0 << '\n';
    }
  }
}

void write_quality_csv(const std::string& path,
                       const std::array<QualityCounters, 4>& counters) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "crystal,events,available,retention,bad_good,hamming,tot,saturation\n";
  output << std::setprecision(12);
  for (std::size_t outer = 0U; outer < counters.size(); ++outer) {
    const QualityCounters& item = counters[outer];
    output << kOuterCrystals[outer] << ',' << item.events << ','
           << item.available << ','
           << static_cast<double>(item.available) /
                  static_cast<double>(item.events)
           << ',' << item.bad_good << ',' << item.hamming << ',' << item.tot
           << ',' << item.saturation << '\n';
  }
}

void write_event_csv(const std::string& path,
                     const std::vector<EventResult>& events) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "trigger_id,event_number,shared_shift,shift_at_boundary,"
            "central_tot_energy_gev,reference_box_3x3_energy_gev,inner_signal";
  for (const int crystal : kOuterCrystals) {
    output << ",outer" << crystal << "_available,outer" << crystal
           << "_signal";
  }
  for (int variant = 1; variant < kVariants; ++variant) {
    output << ',' << kVariantNames[static_cast<std::size_t>(variant)]
           << "_target_matched_gev";
  }
  for (int variant = 1; variant < kVariants; ++variant) {
    output << ',' << kVariantNames[static_cast<std::size_t>(variant)]
           << "_direct_unmatched_gev";
  }
  output << '\n' << std::setprecision(12);
  for (const EventResult& event : events) {
    output << event.trigger_id << ',' << event.event_number << ',' << event.shift
           << ',' << event.shift_boundary << ',' << event.central_energy << ','
           << event.reference_energy << ',' << event.inner_signal;
    for (std::size_t outer = 0U; outer < kOuterCrystals.size(); ++outer) {
      output << ',' << event.outer_available[outer] << ','
             << event.outer_signal[outer];
    }
    for (int variant = 1; variant < kVariants; ++variant) {
      output << ',' << event.nominal_energy[static_cast<std::size_t>(variant)];
    }
    for (int variant = 1; variant < kVariants; ++variant) {
      output << ',' << event.direct_energy[static_cast<std::size_t>(variant)];
    }
    output << '\n';
  }
}

void write_event_tree(TFile& output, const std::vector<EventResult>& events) {
  output.cd();
  TTree tree("template_cluster_events", "Run336 template cluster comparison");
  Long64_t trigger_id = 0;
  UInt_t event_number = 0U;
  Double_t shift = 0.0;
  Bool_t boundary = kFALSE;
  Double_t central_energy = 0.0;
  Double_t reference_energy = 0.0;
  Double_t inner_signal = 0.0;
  Bool_t outer_available[4]{};
  Double_t outer_signal[4]{};
  Double_t nominal_energy[kVariants]{};
  Double_t direct_energy[kVariants]{};
  tree.Branch("trigger_id", &trigger_id, "trigger_id/L");
  tree.Branch("event_number", &event_number, "event_number/i");
  tree.Branch("shared_shift", &shift, "shared_shift/D");
  tree.Branch("shift_at_boundary", &boundary, "shift_at_boundary/O");
  tree.Branch("central_tot_energy_gev", &central_energy,
              "central_tot_energy_gev/D");
  tree.Branch("reference_box_3x3_energy_gev", &reference_energy,
              "reference_box_3x3_energy_gev/D");
  tree.Branch("inner_template_signal", &inner_signal,
              "inner_template_signal/D");
  tree.Branch("outer_available", outer_available, "outer_available[4]/O");
  tree.Branch("outer_template_signal", outer_signal,
              "outer_template_signal[4]/D");
  tree.Branch("target_matched_energy_gev", nominal_energy,
              "target_matched_energy_gev[7]/D");
  tree.Branch("direct_unmatched_energy_gev", direct_energy,
              "direct_unmatched_energy_gev[7]/D");
  for (const EventResult& event : events) {
    trigger_id = event.trigger_id;
    event_number = event.event_number;
    shift = event.shift;
    boundary = event.shift_boundary;
    central_energy = event.central_energy;
    reference_energy = event.reference_energy;
    inner_signal = event.inner_signal;
    for (std::size_t outer = 0U; outer < 4U; ++outer) {
      outer_available[outer] = event.outer_available[outer];
      outer_signal[outer] = event.outer_signal[outer];
    }
    for (int variant = 0; variant < kVariants; ++variant) {
      nominal_energy[variant] =
          event.nominal_energy[static_cast<std::size_t>(variant)];
      direct_energy[variant] =
          event.direct_energy[static_cast<std::size_t>(variant)];
    }
    tree.Fill();
  }
  tree.Write();
}

void write_histograms(TFile& output,
                      const std::vector<Distribution>& distributions) {
  output.cd();
  for (const Distribution& distribution : distributions) {
    distribution.histogram->Write();
  }
}

Distribution& find_distribution_mutable(
    std::vector<Distribution>& distributions, const std::string& scope,
    const std::string& comparison, const std::string& scale,
    const std::string& name) {
  for (Distribution& distribution : distributions) {
    if (distribution.scope == scope && distribution.comparison == comparison &&
        distribution.scale == scale && distribution.name == name) {
      return distribution;
    }
  }
  throw std::runtime_error("missing mutable distribution");
}

void draw_independent_page(TFile& root, const Options& options,
                           ReportWriter& report,
                           std::vector<Distribution>& distributions,
                           const std::string& scale,
                           const std::string& suffix) {
  root.cd();
  TCanvas canvas(("independent_" + suffix).c_str(),
                 "Independent Run336 energy fits", 2000, 1050);
  canvas.Divide(4, 2, 0.002, 0.002);
  canvas.cd(1);
  gPad->SetLeftMargin(0.13);
  gPad->SetBottomMargin(0.13);
  draw_fit(find_distribution_mutable(distributions, "independent", "all",
                                     "reference", kVariantNames[0]));
  for (int variant = 1; variant < kVariants; ++variant) {
    canvas.cd(variant + 1);
    gPad->SetLeftMargin(0.13);
    gPad->SetBottomMargin(0.13);
    draw_fit(find_distribution_mutable(
        distributions, "independent", "all", scale,
        kVariantNames[static_cast<std::size_t>(variant)]));
  }
  canvas.cd(8);
  TPaveText text(0.08, 0.12, 0.92, 0.88, "NDC");
  text.SetFillColor(0);
  text.SetTextAlign(12);
  text.AddText("Run 336, 5 GeV");
  text.AddText("Central C12: frozen regularized ToT energy");
  text.AddText("Noncentral: phase-template amplitude, samples 4-18");
  text.AddText("Shared shift from the eight inner neighbors only");
  text.AddText(scale == "target_matched"
                   ? "Scale: matched template/box calibration targets"
                   : "Scale control: direct, target ratio omitted");
  text.DrawClone();
  report.save(canvas,
              join_path({options.output, "plots", "independent_" + suffix +
                                                     "_energy_fits.png"}));
}

void draw_common_page(TFile& root, const Options& options,
                      ReportWriter& report,
                      std::vector<Distribution>& distributions) {
  root.cd();
  TCanvas canvas("common_all4_energy_fits",
                 "Common all-four-available Run336 fits", 2000, 1050);
  canvas.Divide(4, 2, 0.002, 0.002);
  canvas.cd(1);
  gPad->SetLeftMargin(0.13);
  gPad->SetBottomMargin(0.13);
  draw_fit(find_distribution_mutable(distributions, "common_all4", "all",
                                     "reference", kVariantNames[0]));
  for (int variant = 1; variant < kVariants; ++variant) {
    canvas.cd(variant + 1);
    gPad->SetLeftMargin(0.13);
    gPad->SetBottomMargin(0.13);
    draw_fit(find_distribution_mutable(
        distributions, "common_all4", "all", "target_matched",
        kVariantNames[static_cast<std::size_t>(variant)]));
  }
  canvas.cd(8);
  TPaveText text(0.08, 0.15, 0.92, 0.85, "NDC");
  text.SetFillColor(0);
  text.SetTextAlign(12);
  text.AddText("Identical event mask for every panel");
  text.AddText("All outer crystals 2, 10, 14, 22 ADC-valid");
  text.AddText("Target-matched template scale");
  text.DrawClone();
  report.save(canvas,
              join_path({options.output, "plots",
                         "common_all4_energy_fits.png"}));
}

void style_summary_histogram(TH1D& histogram, const int color,
                             const int marker) {
  histogram.SetStats(kFALSE);
  histogram.SetLineColor(color);
  histogram.SetMarkerColor(color);
  histogram.SetMarkerStyle(marker);
  histogram.SetMarkerSize(1.2);
  histogram.SetLineWidth(2);
}

void draw_matched_summary(TFile& root, const Options& options,
                          ReportWriter& report,
                          const std::vector<Distribution>& distributions,
                          const std::size_t base_events) {
  root.cd();
  TCanvas canvas("matched_outer_summary", "Matched outer-cluster summary",
                 1800, 1000);
  canvas.Divide(2, 2);
  const std::array<const char*, 5> labels{{"+C2", "+C10", "+C14", "+C22",
                                          "+all4"}};
  for (int pad = 0; pad < 3; ++pad) {
    canvas.cd(pad + 1);
    gPad->SetLeftMargin(0.13);
    gPad->SetBottomMargin(0.19);
  }
  TH1D gaussian_base("matched_gaussian_base",
                     "Target-matched Gaussian resolution;Extension;#sigma/#mu [%]",
                     5, -0.5, 4.5);
  TH1D gaussian_outer("matched_gaussian_outer", "", 5, -0.5, 4.5);
  TH1D robust_base("matched_robust_base",
                   "Target-matched robust resolution;Extension;R_{68}/median [%]",
                   5, -0.5, 4.5);
  TH1D robust_outer("matched_robust_outer", "", 5, -0.5, 4.5);
  TH1D direct_base("matched_direct_base",
                   "Direct-scale Gaussian resolution;Extension;#sigma/#mu [%]",
                   5, -0.5, 4.5);
  TH1D direct_outer("matched_direct_outer", "", 5, -0.5, 4.5);
  TH1D retention("outer_retention",
                 "Outer ADC-valid retention;Extension;Retained [%]", 5, -0.5,
                 4.5);
  for (int index = 0; index < 5; ++index) {
    const int candidate = index + 2;
    const std::string name = kVariantNames[static_cast<std::size_t>(candidate)];
    for (TH1D* histogram : {&gaussian_base, &gaussian_outer, &robust_base,
                            &robust_outer, &direct_base, &direct_outer,
                            &retention}) {
      histogram->GetXaxis()->SetBinLabel(index + 1, labels[index]);
    }
    const Distribution& nominal_baseline = find_distribution(
        distributions, "matched", name, "target_matched", kVariantNames[1]);
    const Distribution& nominal_result = find_distribution(
        distributions, "matched", name, "target_matched", name);
    const Distribution& direct_baseline = find_distribution(
        distributions, "matched", name, "direct_unmatched", kVariantNames[1]);
    const Distribution& direct_result = find_distribution(
        distributions, "matched", name, "direct_unmatched", name);
    gaussian_base.SetBinContent(index + 1,
                                100.0 * nominal_baseline.fit.resolution);
    gaussian_base.SetBinError(index + 1,
                              100.0 * nominal_baseline.fit.resolution_error);
    gaussian_outer.SetBinContent(index + 1,
                                 100.0 * nominal_result.fit.resolution);
    gaussian_outer.SetBinError(index + 1,
                               100.0 * nominal_result.fit.resolution_error);
    robust_base.SetBinContent(index + 1,
                              100.0 * nominal_baseline.robust_resolution);
    robust_outer.SetBinContent(index + 1,
                               100.0 * nominal_result.robust_resolution);
    direct_base.SetBinContent(index + 1,
                              100.0 * direct_baseline.fit.resolution);
    direct_base.SetBinError(index + 1,
                            100.0 * direct_baseline.fit.resolution_error);
    direct_outer.SetBinContent(index + 1,
                               100.0 * direct_result.fit.resolution);
    direct_outer.SetBinError(index + 1,
                             100.0 * direct_result.fit.resolution_error);
    retention.SetBinContent(
        index + 1, 100.0 * static_cast<double>(nominal_result.values.size()) /
                       static_cast<double>(base_events));
  }
  style_summary_histogram(gaussian_base, kBlue + 1, 20);
  style_summary_histogram(gaussian_outer, kRed + 1, 21);
  style_summary_histogram(robust_base, kBlue + 1, 20);
  style_summary_histogram(robust_outer, kRed + 1, 21);
  style_summary_histogram(direct_base, kBlue + 1, 20);
  style_summary_histogram(direct_outer, kRed + 1, 21);
  style_summary_histogram(retention, kBlack, 20);
  canvas.cd(1);
  gaussian_base.Draw("E1");
  gaussian_outer.Draw("E1 SAME");
  TLegend legend1(0.56, 0.75, 0.88, 0.88);
  legend1.SetBorderSize(0);
  legend1.AddEntry(&gaussian_base, "Template 3x3, matched", "lp");
  legend1.AddEntry(&gaussian_outer, "With outer addition", "lp");
  legend1.DrawClone();
  canvas.cd(2);
  robust_base.Draw("P");
  robust_outer.Draw("P SAME");
  canvas.cd(3);
  direct_base.Draw("E1");
  direct_outer.Draw("E1 SAME");
  canvas.cd(4);
  gPad->SetLeftMargin(0.13);
  gPad->SetBottomMargin(0.19);
  retention.SetMinimum(0.0);
  retention.SetMaximum(105.0);
  retention.Draw("HIST TEXT0");
  report.save(canvas,
              join_path({options.output, "plots", "matched_outer_summary.png"}));
}

std::unique_ptr<TH1D> make_control_histogram(
    const std::vector<double>& values, const std::string& name,
    const std::string& title, const int bins = 100) {
  if (values.empty()) {
    throw std::runtime_error("cannot make empty control histogram " + name);
  }
  double low = hetc::interpolated_quantile(values, 0.001);
  double high = hetc::interpolated_quantile(values, 0.999);
  if (!(high > low)) {
    low -= 0.5;
    high += 0.5;
  }
  const double margin = 0.05 * (high - low);
  std::unique_ptr<TH1D> histogram(
      new TH1D(name.c_str(), title.c_str(), bins, low - margin, high + margin));
  histogram->SetDirectory(nullptr);
  histogram->SetStats(kFALSE);
  histogram->SetLineColor(kBlue + 1);
  histogram->SetLineWidth(2);
  for (const double value : values) {
    if (std::isfinite(value)) {
      histogram->Fill(value);
    }
  }
  return histogram;
}

void draw_controls(TFile& root, const Options& options, ReportWriter& report,
                   const std::vector<EventResult>& events,
                   const std::array<QualityCounters, 4>& counters,
                   const double nominal_scale) {
  std::vector<double> shifts;
  std::vector<double> inner_energies;
  std::array<std::vector<double>, 4> outer_energies;
  shifts.reserve(events.size());
  inner_energies.reserve(events.size());
  std::size_t boundary = 0U;
  for (const EventResult& event : events) {
    shifts.push_back(event.shift);
    inner_energies.push_back(nominal_scale * event.inner_signal);
    boundary += event.shift_boundary ? 1U : 0U;
    for (std::size_t outer = 0U; outer < kOuterCrystals.size(); ++outer) {
      if (event.outer_available[outer]) {
        outer_energies[outer].push_back(nominal_scale * event.outer_signal[outer]);
      }
    }
  }

  root.cd();
  TCanvas canvas("template_timing_outer_controls",
                 "Template timing and outer-crystal controls", 1800, 1050);
  canvas.Divide(3, 2, 0.002, 0.002);
  canvas.cd(1);
  gPad->SetLeftMargin(0.13);
  gPad->SetBottomMargin(0.13);
  TH1D shift_histogram(
      "shared_template_shift",
      "Shared shift from eight inner crystals;Shift [ADC samples];Events",
      49, options.shift_min - 0.5 * options.shift_step,
      options.shift_max + 0.5 * options.shift_step);
  shift_histogram.SetDirectory(nullptr);
  shift_histogram.SetStats(kFALSE);
  shift_histogram.SetLineColor(kBlue + 1);
  shift_histogram.SetLineWidth(2);
  for (const double shift : shifts) {
    shift_histogram.Fill(shift);
  }
  shift_histogram.Draw("HIST");
  TLatex boundary_label;
  boundary_label.SetNDC();
  boundary_label.SetTextSize(0.042);
  boundary_label.DrawLatex(
      0.15, 0.84,
      Form("boundary: %zu/%zu (%.2f%%)", boundary, events.size(),
           100.0 * static_cast<double>(boundary) /
               static_cast<double>(events.size())));

  std::vector<std::unique_ptr<TH1D>> component_histograms;
  component_histograms.push_back(make_control_histogram(
      inner_energies, "inner_template_component_energy",
      "Eight inner template contribution;Energy [GeV];Events"));
  canvas.cd(2);
  gPad->SetLeftMargin(0.13);
  gPad->SetBottomMargin(0.13);
  component_histograms.back()->Draw("HIST");
  for (std::size_t outer = 0U; outer < kOuterCrystals.size(); ++outer) {
    const std::string crystal = std::to_string(kOuterCrystals[outer]);
    component_histograms.push_back(make_control_histogram(
        outer_energies[outer], "outer_" + crystal + "_template_energy",
        "Outer C" + crystal + " template contribution;Energy [GeV];Events"));
    canvas.cd(static_cast<int>(outer) + 3);
    gPad->SetLeftMargin(0.13);
    gPad->SetBottomMargin(0.13);
    component_histograms.back()->Draw("HIST");
    TLatex availability;
    availability.SetNDC();
    availability.SetTextSize(0.042);
    availability.DrawLatex(
        0.15, 0.84,
        Form("ADC-valid: %lld/%lld (%.2f%%)", counters[outer].available,
             counters[outer].events,
             100.0 * static_cast<double>(counters[outer].available) /
                 static_cast<double>(counters[outer].events)));
  }
  shift_histogram.Write();
  for (const auto& histogram : component_histograms) {
    histogram->Write();
  }
  report.save(canvas,
              join_path({options.output, "plots",
                         "template_timing_outer_controls.png"}));
}

void write_summary(const std::string& path, const Options& options,
                   const std::array<ChannelData, kDetectorChannels>& channels,
                   const std::vector<EventResult>& events,
                   const std::array<QualityCounters, 4>& counters,
                   const std::vector<Distribution>& distributions,
                   const double adc_scale, const double box_target,
                   const double template_target, const double nominal_scale,
                   const double direct_scale) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << std::setprecision(12);
  output << "Run 336 high-energy phase-template cluster comparison\n\n"
         << "Frozen reference input: " << options.reference_input << '\n'
         << "Aligned waveform input: " << options.aligned_input << '\n'
         << "Approved smooth template input: " << options.template_input << '\n'
         << "Template timing noise metadata: " << options.template_metadata
         << '\n'
         << "Channel policy: " << options.policy << "\n\n"
         << "Selection: validation/holdout, rejection=0, eventwise valid, "
            "all 16 central ToTs, no upper ToT code.\n"
         << "Central crystal C12: frozen established regularized ToT energy.\n"
         << "Noncentral template fit: samples " << kFitStart << '-' << kFitEnd
         << ", one shared shift in [" << options.shift_min << ','
         << options.shift_max << "] with step " << options.shift_step
         << ", determined from the eight inner crystals only.\n"
         << "Outer ADC validity: every enabled channel good, no Hamming word, "
            "no ToT word, and every ADC sample < 1023.\n\n"
         << "ADC absolute scale [GeV/signal]: " << adc_scale << '\n'
         << "Box [6,9] calibration target: " << box_target << '\n'
         << "Template calibration target: " << template_target << '\n'
         << "Target ratio box/template: " << box_target / template_target
         << '\n'
         << "Primary target-matched scale [GeV/template signal]: "
         << nominal_scale << '\n'
         << "Direct unmatched scale control [GeV/template signal]: "
         << direct_scale << '\n'
         << "Formula: E = E_C12(ToT) + scale * sum_c[(16/N_c) * "
            "sum_h(k_template,h * A_h)].\n\n";

  output << "Enabled channels and missing-channel corrections\n";
  for (const int crystal : {6, 7, 8, 11, 13, 16, 17, 18, 2, 10, 14, 22}) {
    int enabled = 0;
    double correction = std::numeric_limits<double>::quiet_NaN();
    for (const ChannelData& channel : channels) {
      if (channel.crystal == crystal && channel.enabled) {
        ++enabled;
        correction = channel.correction;
      }
    }
    output << "  C" << crystal << ": " << enabled
           << "/16, correction " << correction << '\n';
  }

  const std::size_t boundary = static_cast<std::size_t>(std::count_if(
      events.begin(), events.end(),
      [](const EventResult& event) { return event.shift_boundary; }));
  output << "\nSelected frozen events: " << events.size() << '\n'
         << "Shared-shift boundary events: " << boundary << " ("
         << 100.0 * static_cast<double>(boundary) /
                static_cast<double>(events.size())
         << "%)\n\nOuter-crystal availability (failure reasons overlap)\n";
  for (std::size_t outer = 0U; outer < counters.size(); ++outer) {
    const QualityCounters& item = counters[outer];
    output << "  C" << kOuterCrystals[outer] << ": " << item.available << '/'
           << item.events << " ("
           << 100.0 * static_cast<double>(item.available) /
                  static_cast<double>(item.events)
           << "%), bad-good=" << item.bad_good << ", hamming=" << item.hamming
           << ", ToT=" << item.tot << ", saturation=" << item.saturation
           << '\n';
  }

  const auto print_distribution = [&output](const Distribution& item) {
    output << "  " << std::left << std::setw(31) << item.name << std::right
           << " N=" << std::setw(4) << item.values.size()
           << " mean=" << std::setw(13) << item.fit.mean
           << " resolution=" << 100.0 * item.fit.resolution << " +/- "
           << 100.0 * item.fit.resolution_error << "%"
           << " robust=" << 100.0 * item.robust_resolution << "%\n";
  };

  output << "\nIndependent-event Gaussian fits: primary target-matched scale\n";
  print_distribution(find_distribution(distributions, "independent", "all",
                                       "reference", kVariantNames[0]));
  for (int variant = 1; variant < kVariants; ++variant) {
    print_distribution(find_distribution(
        distributions, "independent", "all", "target_matched",
        kVariantNames[static_cast<std::size_t>(variant)]));
  }
  output << "\nIndependent-event Gaussian fits: direct unmatched scale control\n";
  for (int variant = 1; variant < kVariants; ++variant) {
    print_distribution(find_distribution(
        distributions, "independent", "all", "direct_unmatched",
        kVariantNames[static_cast<std::size_t>(variant)]));
  }

  output << "\nMatched-event primary comparisons (delta is candidate minus "
            "template 3x3)\n";
  for (int candidate = 2; candidate < kVariants; ++candidate) {
    const std::string name = kVariantNames[static_cast<std::size_t>(candidate)];
    const Distribution& baseline = find_distribution(
        distributions, "matched", name, "target_matched", kVariantNames[1]);
    const Distribution& result = find_distribution(
        distributions, "matched", name, "target_matched", name);
    output << "  " << std::left << std::setw(31) << name << std::right
           << " N=" << std::setw(4) << result.values.size()
           << " base=" << 100.0 * baseline.fit.resolution << "% candidate="
           << 100.0 * result.fit.resolution << "% delta="
           << 100.0 * (result.fit.resolution - baseline.fit.resolution)
           << " percentage points; robust delta="
           << 100.0 *
                  (result.robust_resolution - baseline.robust_resolution)
           << " percentage points\n";
  }

  output << "\nCommon all-four-available event mask: primary target-matched scale\n";
  print_distribution(find_distribution(distributions, "common_all4", "all",
                                       "reference", kVariantNames[0]));
  for (int variant = 1; variant < kVariants; ++variant) {
    print_distribution(find_distribution(
        distributions, "common_all4", "all", "target_matched",
        kVariantNames[static_cast<std::size_t>(variant)]));
  }
}

int run_study(const Options& options) {
  create_directories(options.output);
  create_directories(join_path({options.output, "plots"}));

  const std::vector<MappingRow> mapping = read_mapping(options.mapping);
  const std::array<ChannelData, kDetectorChannels> channels =
      load_channels(options, mapping);
  const double adc_scale = load_adc_scale(options.adc_scale_input);
  const double box_target = load_box_target(options.neighbor_calibration);
  const double template_target = load_template_target(options.template_summary);
  const double nominal_scale =
      hetc::template_to_gev_scale(adc_scale, box_target, template_target);
  const double direct_scale = adc_scale;

  const auto references = load_frozen_reference(options);
  const std::vector<double> shifts = pst::make_shift_grid(
      options.shift_min, options.shift_max, options.shift_step);
  std::vector<std::array<ProfileWeights, kDetectorChannels>> profiles(
      shifts.size());
  for (std::size_t shift = 0U; shift < shifts.size(); ++shift) {
    for (int detector = 0; detector < kDetectorChannels; ++detector) {
      profiles[shift][static_cast<std::size_t>(detector)] = make_profile(
          channels[static_cast<std::size_t>(detector)], shifts[shift]);
    }
  }

  std::array<QualityCounters, 4> quality_counters{};
  const std::vector<EventResult> events = evaluate_events(
      options, references, channels, shifts, profiles, nominal_scale,
      direct_scale, quality_counters);
  std::vector<Distribution> distributions = build_distributions(events);
  const Distribution& reference = find_distribution(
      distributions, "independent", "all", "reference", kVariantNames[0]);
  if (reference.values.size() !=
          static_cast<std::size_t>(kExpectedReferenceEvents) ||
      std::abs(reference.fit.mean - kExpectedReferenceMean) > 5.0e-8 ||
      std::abs(reference.fit.resolution - kExpectedReferenceResolution) >
          5.0e-10) {
    throw std::runtime_error(
        "frozen reference fit changed; comparison is not provenance-identical");
  }

  write_fit_csv(join_path({options.output, "fit_results.csv"}), distributions,
                events.size());
  write_paired_csv(join_path({options.output, "paired_summary.csv"}),
                   distributions, events.size());
  write_quality_csv(join_path({options.output, "outer_quality.csv"}),
                    quality_counters);
  write_event_csv(join_path({options.output, "event_comparison.csv"}), events);
  write_summary(join_path({options.output, "summary.txt"}), options, channels,
                events, quality_counters, distributions, adc_scale, box_target,
                template_target, nominal_scale, direct_scale);

  const std::string root_path =
      join_path({options.output, "high_energy_template_cluster.root"});
  TFile root(root_path.c_str(), "RECREATE",
             "Run336 high-energy template cluster study", 4);
  if (root.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_event_tree(root, events);
  write_histograms(root, distributions);

  ReportWriter report(
      join_path({options.output, "high_energy_template_cluster_report.pdf"}));
  draw_independent_page(root, options, report, distributions, "target_matched",
                        "target_matched");
  draw_independent_page(root, options, report, distributions,
                        "direct_unmatched", "direct_unmatched");
  draw_common_page(root, options, report, distributions);
  draw_matched_summary(root, options, report, distributions, events.size());
  draw_controls(root, options, report, events, quality_counters, nominal_scale);
  report.finish();
  root.Write();
  root.Close();

  std::cout << std::fixed << std::setprecision(4)
            << "Frozen box 3x3 reference: "
            << 100.0 * reference.fit.resolution << " +/- "
            << 100.0 * reference.fit.resolution_error << "%\n";
  for (int variant = 1; variant < kVariants; ++variant) {
    const Distribution& result = find_distribution(
        distributions, "independent", "all", "target_matched",
        kVariantNames[static_cast<std::size_t>(variant)]);
    std::cout << kVariantNames[static_cast<std::size_t>(variant)] << ": "
              << 100.0 * result.fit.resolution << " +/- "
              << 100.0 * result.fit.resolution_error << "% (N="
              << result.values.size() << ")\n";
  }
  std::cout << "Outputs written to " << options.output << '\n';
  return 0;
}

}  // namespace high_energy_template_study

int main(int argc, char** argv) {
  try {
    const auto parsed = high_energy_template_study::parse_options(argc, argv);
    if (parsed.second) {
      high_energy_template_study::print_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return high_energy_template_study::run_study(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
