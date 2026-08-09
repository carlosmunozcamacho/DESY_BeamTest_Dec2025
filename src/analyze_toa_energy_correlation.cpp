/**
 * @file analyze_toa_energy_correlation.cpp
 * @brief Study correlations between channel ToA codes and reconstructed energy.
 *
 * Inputs are aligned Run 411 and Run 336 ROOT trees, their frozen reference
 * energy products, and the neighbor-channel policy and calibration CSV files.
 * Outputs beneath `--output` include event and channel CSV tables, resolution
 * summaries, a ROOT file, a multipage PDF, diagnostic plots, and summary text.
 *
 * Build/run from the project root with
 * `make build/analyze_toa_energy_correlation` and
 * `./run_toa_energy_correlation_study.sh [options]`.  The wrapper also runs the
 * bootstrap follow-up.  The fitted timing corrections are study results used
 * to assess alternatives; they are not the nominal reconstruction path.
 */
#include "adc_calibration.hpp"
#include "toa_energy_correction.hpp"

#include <TCanvas.h>
#include <TError.h>
#include <TFile.h>
#include <TF1.h>
#include <TFitResult.h>
#include <TFitResultPtr.h>
#include <TGraph.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TLine.h>
#include <TProfile.h>
#include <TROOT.h>
#include <TStyle.h>
#include <TSystem.h>
#include <TTree.h>
#include <TVirtualPad.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace toa_energy_study {

namespace tec = toa_energy_correction;

constexpr int kHardwareChannels = 576;
constexpr int kDetectorChannels = 400;
constexpr int kCrystals = 25;
constexpr int kSipms = 16;
constexpr int kSamples = 20;
constexpr int kPedestalSamples = 3;
constexpr int kNeighborWindowId = 48;
constexpr int kCrossValidationFolds = 5;
constexpr int kMinimumModelPoints = 200;
constexpr int kPhaseBinsForCoverage = 16;
constexpr int kMinimumOccupiedPhaseBins = 12;
constexpr double kMinimumBicImprovement = 2.0;
constexpr int kExpectedRun411Events = 41263;
constexpr int kExpectedRun336ValidationEvents = 3161;

const std::array<int, 9> kCluster{{6, 7, 8, 11, 12, 13, 16, 17, 18}};

struct Options {
  std::string run411_aligned =
      "outputs/run411_aligned/Run411_aligned.root";
  std::string run411_reference =
      "outputs/run411_aligned/recommended_3x3_energy.root";
  std::string run336_aligned =
      "outputs/high_energy_aligned/Run336_aligned.root";
  std::string run336_reference =
      "outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root";
  std::string policy =
      "outputs/run411_neighbor_window_scan/channel_policy.csv";
  std::string neighbor_calibration =
      "outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv";
  std::string output = "outputs/toa_energy_correlation";
  int run411_central_window_start = 5;
  int run411_central_window_end = 14;
  bool run411_only = false;
};

struct Channel {
  int detector = -1;
  int crystal = -1;
  int sipm = -1;
  int hardware = -1;
  bool enabled = false;
  double correction = std::numeric_limits<double>::quiet_NaN();
  double coefficient = std::numeric_limits<double>::quiet_NaN();
};

struct ReconstructionConfig {
  std::array<Channel, kDetectorChannels> channels{};
  std::array<double, kCrystals> crystal_correction{};
};

struct ToaMeasurement {
  bool usable = false;
  unsigned int code = 0U;
  int sample = -1;
  int total_count = 0;
  int extra_count = 0;
  int invalid_count = 0;
};

struct Event {
  int run = 0;
  Long64_t trigger_id = -1;
  UInt_t event_number = 0U;
  bool training = false;
  int fold = -1;
  double standard_energy = std::numeric_limits<double>::quiet_NaN();
  std::array<double, 9 * kSipms> channel_energy{};
  std::array<ToaMeasurement, 9 * kSipms> toa{};
  double central_correction = 0.0;
  double full_correction = 0.0;
  double central_corrected_energy = std::numeric_limits<double>::quiet_NaN();
  double full_corrected_energy = std::numeric_limits<double>::quiet_NaN();
};

struct FrozenHighEnergyEvent {
  Long64_t trigger_id = -1;
  UInt_t event_number = 0U;
  bool training = false;
  double standard_energy = std::numeric_limits<double>::quiet_NaN();
  std::array<double, kSipms> central_energy{};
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
  double chi2 = std::numeric_limits<double>::quiet_NaN();
  int ndf = 0;
  double fit_low = std::numeric_limits<double>::quiet_NaN();
  double fit_high = std::numeric_limits<double>::quiet_NaN();
};

struct FrozenDistribution {
  std::unique_ptr<TH1D> histogram;
  PeakFit fit;
};

struct ChannelModel {
  tec::CircularFourierCorrection correction;
  std::size_t points = 0U;
  int occupied_phase_bins = 0;
  bool eligible = false;
};

struct RunModels {
  std::array<ChannelModel, 9 * kSipms> channel{};
};

struct RunResult {
  int run = 0;
  double beam_energy = 0.0;
  std::string training_label;
  std::vector<Event> events;
  RunModels display_models;
  FrozenDistribution frozen;
  std::unique_ptr<TH1D> central_corrected_histogram;
  std::unique_ptr<TH1D> full_corrected_histogram;
  PeakFit central_fit;
  PeakFit full_fit;
};

void toa_error_handler(Int_t level, Bool_t abort, const char* location,
                       const char* message) {
  const std::string where = location == nullptr ? "" : location;
  if (where == "TList::Clear" || where == "THashList::Delete") {
    return;
  }
  DefaultErrorHandler(level, abort, location, message);
}

std::string trim(std::string value) {
  const std::string whitespace = " \t\r\n";
  const std::size_t first = value.find_first_not_of(whitespace);
  if (first == std::string::npos) {
    return {};
  }
  const std::size_t last = value.find_last_not_of(whitespace);
  return value.substr(first, last - first + 1U);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::size_t begin = 0U;
  while (begin <= line.size()) {
    const std::size_t comma = line.find(',', begin);
    fields.push_back(trim(line.substr(
        begin, comma == std::string::npos ? std::string::npos : comma - begin)));
    if (comma == std::string::npos) {
      break;
    }
    begin = comma + 1U;
  }
  return fields;
}

std::map<std::string, std::size_t> columns(
    const std::vector<std::string>& header) {
  std::map<std::string, std::size_t> result;
  for (std::size_t index = 0U; index < header.size(); ++index) {
    result.emplace(header[index], index);
  }
  return result;
}

std::size_t require_column(
    const std::map<std::string, std::size_t>& available,
    const std::string& name, const std::string& path) {
  const auto found = available.find(name);
  if (found == available.end()) {
    throw std::runtime_error(path + ": missing CSV column '" + name + "'");
  }
  return found->second;
}

int parse_int(const std::string& value, const std::string& context) {
  std::size_t used = 0U;
  const int result = std::stoi(value, &used);
  if (used != value.size()) {
    throw std::runtime_error(context + ": invalid integer '" + value + "'");
  }
  return result;
}

double parse_double(const std::string& value, const std::string& context) {
  std::size_t used = 0U;
  const double result = std::stod(value, &used);
  if (used != value.size()) {
    throw std::runtime_error(context + ": invalid number '" + value + "'");
  }
  return result;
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

bool in_cluster(const int crystal) {
  return std::find(kCluster.begin(), kCluster.end(), crystal) != kCluster.end();
}

bool is_neighbor(const int crystal) {
  return in_cluster(crystal) && crystal != 12;
}

int cluster_position(const int crystal) {
  const auto found = std::find(kCluster.begin(), kCluster.end(), crystal);
  return found == kCluster.end()
             ? -1
             : static_cast<int>(std::distance(kCluster.begin(), found));
}

int local_channel(const int crystal, const int sipm) {
  const int position = cluster_position(crystal);
  if (position < 0 || sipm < 0 || sipm >= kSipms) {
    throw std::runtime_error("invalid 3x3 channel index");
  }
  return position * kSipms + sipm;
}

ReconstructionConfig load_config(const Options& options) {
  ReconstructionConfig config;
  config.crystal_correction.fill(std::numeric_limits<double>::quiet_NaN());
  std::ifstream policy(options.policy);
  if (!policy) {
    throw std::runtime_error("cannot open channel policy: " + options.policy);
  }
  std::string line;
  if (!std::getline(policy, line)) {
    throw std::runtime_error("empty channel policy: " + options.policy);
  }
  const std::vector<std::string> header = split_csv(line);
  const auto available = columns(header);
  const std::size_t detector_col =
      require_column(available, "detector_channel", options.policy);
  const std::size_t crystal_col =
      require_column(available, "crystal", options.policy);
  const std::size_t sipm_col = require_column(available, "sipm", options.policy);
  const std::size_t hardware_col =
      require_column(available, "hardware_channel", options.policy);
  const std::size_t enabled_col =
      require_column(available, "frozen_enabled", options.policy);
  const std::size_t correction_col =
      require_column(available, "missing_channel_correction", options.policy);
  const std::size_t coefficient_col = require_column(
      available, "reference_s5_s14_coefficient", options.policy);
  std::array<bool, kDetectorChannels> seen{};
  int line_number = 1;
  while (std::getline(policy, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context =
        options.policy + ":" + std::to_string(line_number);
    if (fields.size() != header.size()) {
      throw std::runtime_error(context + ": wrong number of CSV fields");
    }
    const int detector = parse_int(fields[detector_col], context);
    if (detector < 0 || detector >= kDetectorChannels || seen[detector]) {
      throw std::runtime_error(context + ": duplicate/invalid detector");
    }
    seen[detector] = true;
    Channel& channel = config.channels[static_cast<std::size_t>(detector)];
    channel.detector = detector;
    channel.crystal = parse_int(fields[crystal_col], context);
    channel.sipm = parse_int(fields[sipm_col], context);
    channel.hardware = parse_int(fields[hardware_col], context);
    channel.enabled = parse_bool(fields[enabled_col], context);
    channel.correction = parse_double(fields[correction_col], context);
    channel.coefficient = parse_double(fields[coefficient_col], context);
    if (channel.crystal < 0 || channel.crystal >= kCrystals ||
        channel.sipm < 0 || channel.sipm >= kSipms || channel.hardware < 0 ||
        channel.hardware >= kHardwareChannels ||
        (channel.enabled && (!(channel.coefficient > 0.0) ||
                             !std::isfinite(channel.coefficient)))) {
      throw std::runtime_error(context + ": invalid channel configuration");
    }
    const double previous = config.crystal_correction[channel.crystal];
    if (std::isfinite(previous) &&
        std::abs(previous - channel.correction) > 1.0e-12) {
      throw std::runtime_error(context + ": inconsistent crystal correction");
    }
    config.crystal_correction[channel.crystal] = channel.correction;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error(options.policy + ": expected 400 channels");
  }

  std::ifstream neighbor(options.neighbor_calibration);
  if (!neighbor || !std::getline(neighbor, line)) {
    throw std::runtime_error("cannot read neighbor calibration: " +
                             options.neighbor_calibration);
  }
  const std::vector<std::string> neighbor_header = split_csv(line);
  const auto neighbor_columns = columns(neighbor_header);
  const std::size_t window_col = require_column(
      neighbor_columns, "window_id", options.neighbor_calibration);
  const std::size_t start_col =
      require_column(neighbor_columns, "start", options.neighbor_calibration);
  const std::size_t end_col =
      require_column(neighbor_columns, "end", options.neighbor_calibration);
  const std::size_t detector_neighbor_col = require_column(
      neighbor_columns, "detector_channel", options.neighbor_calibration);
  const std::size_t valid_col = require_column(
      neighbor_columns, "fit_valid", options.neighbor_calibration);
  const std::size_t coefficient_neighbor_col = require_column(
      neighbor_columns, "window_coefficient", options.neighbor_calibration);
  std::array<bool, kDetectorChannels> neighbor_seen{};
  line_number = 1;
  while (std::getline(neighbor, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context = options.neighbor_calibration + ":" +
                                std::to_string(line_number);
    if (fields.size() != neighbor_header.size()) {
      throw std::runtime_error(context + ": wrong number of CSV fields");
    }
    if (parse_int(fields[window_col], context) != kNeighborWindowId) {
      continue;
    }
    if (parse_int(fields[start_col], context) != 6 ||
        parse_int(fields[end_col], context) != 9) {
      throw std::runtime_error(context + ": window 48 is not [6,9]");
    }
    const int detector = parse_int(fields[detector_neighbor_col], context);
    if (detector < 0 || detector >= kDetectorChannels ||
        neighbor_seen[detector] ||
        !is_neighbor(config.channels[static_cast<std::size_t>(detector)].crystal)) {
      throw std::runtime_error(context + ": invalid neighbor channel");
    }
    neighbor_seen[detector] = true;
    Channel& channel = config.channels[static_cast<std::size_t>(detector)];
    if (channel.enabled) {
      if (!parse_bool(fields[valid_col], context)) {
        throw std::runtime_error(context + ": enabled neighbor fit is invalid");
      }
      channel.coefficient =
          parse_double(fields[coefficient_neighbor_col], context);
      if (!(channel.coefficient > 0.0) ||
          !std::isfinite(channel.coefficient)) {
        throw std::runtime_error(context + ": invalid neighbor coefficient");
      }
    }
  }
  for (const Channel& channel : config.channels) {
    if (is_neighbor(channel.crystal) && !neighbor_seen[channel.detector]) {
      throw std::runtime_error("missing [6,9] coefficient for detector " +
                               std::to_string(channel.detector));
    }
  }
  for (const Channel& channel : config.channels) {
    if (in_cluster(channel.crystal) && !channel.enabled) {
      throw std::runtime_error(
          "this frozen 3x3 study expects all 144 channels enabled");
    }
  }
  return config;
}

double load_adc_scale(const std::string& path) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot read ADC scale from " + path);
  }
  TTree* summary = nullptr;
  input->GetObject("summary", summary);
  if (summary == nullptr || summary->GetBranch("gev_per_signal") == nullptr ||
      summary->GetEntries() != 1) {
    throw std::runtime_error(path + ": invalid summary.gev_per_signal");
  }
  Double_t scale = 0.0;
  summary->SetBranchAddress("gev_per_signal", &scale);
  summary->GetEntry(0);
  summary->ResetBranchAddresses();
  if (!(scale > 0.0) || !std::isfinite(scale)) {
    throw std::runtime_error(path + ": invalid ADC absolute scale");
  }
  return scale;
}

PeakFit peak_from_function(const TH1D& histogram) {
  TF1* fit = nullptr;
  TIter next(histogram.GetListOfFunctions());
  while (TObject* object = next()) {
    fit = dynamic_cast<TF1*>(object);
    if (fit != nullptr) {
      break;
    }
  }
  if (fit == nullptr || fit->GetNpar() < 3) {
    throw std::runtime_error(std::string("missing Gaussian on ") +
                             histogram.GetName());
  }
  PeakFit result;
  result.valid = true;
  result.status = 0;
  result.covariance_status = 3;
  result.mean = fit->GetParameter(1);
  result.mean_error = fit->GetParError(1);
  result.sigma = std::abs(fit->GetParameter(2));
  result.sigma_error = fit->GetParError(2);
  result.resolution = result.sigma / result.mean;
  result.resolution_error =
      result.resolution *
      std::sqrt(std::pow(result.sigma_error / result.sigma, 2) +
                std::pow(result.mean_error / result.mean, 2));
  result.chi2 = fit->GetChisquare();
  result.ndf = fit->GetNDF();
  result.fit_low = fit->GetXmin();
  result.fit_high = fit->GetXmax();
  return result;
}

FrozenDistribution load_frozen_distribution(const std::string& path,
                                             const std::string& name) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot read frozen distribution: " + path);
  }
  TH1D* source = nullptr;
  input->GetObject(name.c_str(), source);
  if (source == nullptr) {
    throw std::runtime_error(path + ": missing histogram " + name);
  }
  FrozenDistribution result;
  result.histogram.reset(dynamic_cast<TH1D*>(source->Clone(
      ("standard_" + std::to_string(name.find("336") != std::string::npos
                                         ? 336
                                         : 411))
          .c_str())));
  if (!result.histogram) {
    throw std::runtime_error("cannot clone frozen histogram " + name);
  }
  result.histogram->SetDirectory(nullptr);
  result.fit = peak_from_function(*source);
  return result;
}

std::unordered_map<UInt_t, double> load_run411_references(
    const std::string& path) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot read Run411 reference: " + path);
  }
  TTree* tree = nullptr;
  input->GetObject("reconstructed_events", tree);
  if (tree == nullptr || tree->GetBranch("event_number") == nullptr ||
      tree->GetBranch("energy_gev") == nullptr) {
    throw std::runtime_error(path + ": invalid reconstructed_events tree");
  }
  UInt_t event_number = 0U;
  Double_t energy = 0.0;
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("energy_gev", &energy);
  std::unordered_map<UInt_t, double> result;
  result.reserve(static_cast<std::size_t>(tree->GetEntries()));
  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    tree->GetEntry(entry);
    if (!std::isfinite(energy) ||
        !result.emplace(event_number, energy).second) {
      throw std::runtime_error(path + ": invalid/duplicate Run411 event");
    }
  }
  tree->ResetBranchAddresses();
  if (result.size() != static_cast<std::size_t>(kExpectedRun411Events)) {
    throw std::runtime_error("Run411 frozen selection changed");
  }
  return result;
}

std::uint64_t splitmix64(std::uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

ToaMeasurement adc_measurement(const UInt_t* toa) {
  const tec::AdcToaObservation observation = tec::extract_adc_toa(toa);
  ToaMeasurement result;
  result.usable = observation.usable();
  result.code = observation.code;
  result.sample = observation.sample;
  result.total_count = observation.total_count;
  result.extra_count =
      observation.total_count - observation.signal_window_count;
  result.invalid_count = observation.invalid_count;
  return result;
}

ToaMeasurement tot_measurement(const UInt_t* toa, const UInt_t* tot) {
  const tec::TotMatchedToaObservation observation =
      tec::extract_tot_matched_toa(toa, tot);
  ToaMeasurement result;
  result.usable = observation.usable();
  result.code = observation.code;
  result.sample = observation.sample;
  result.total_count = observation.total_toa_count;
  result.extra_count = observation.extra_toa_count;
  result.invalid_count = observation.invalid_toa_count;
  return result;
}

std::vector<Event> load_run411_events(const Options& options,
                                      const ReconstructionConfig& config,
                                      const double adc_scale) {
  const auto references = load_run411_references(options.run411_reference);
  std::unique_ptr<TFile> input(TFile::Open(options.run411_aligned.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot read aligned Run411: " +
                             options.run411_aligned);
  }
  TTree* tree = nullptr;
  input->GetObject("events", tree);
  if (tree == nullptr) {
    throw std::runtime_error(options.run411_aligned + ": missing events tree");
  }
  for (const char* branch : {"event_number", "num_samples", "adc", "toa"}) {
    if (tree->GetBranch(branch) == nullptr) {
      throw std::runtime_error(options.run411_aligned + ": missing " + branch);
    }
  }
  tree->SetBranchStatus("*", 0);
  for (const char* branch : {"event_number", "num_samples", "adc", "toa"}) {
    tree->SetBranchStatus(branch, 1);
  }
  UInt_t event_number = 0U;
  UInt_t num_samples = 0U;
  std::array<UInt_t, kHardwareChannels * kSamples> adc{};
  std::array<UInt_t, kHardwareChannels * kSamples> toa{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("toa", toa.data());
  tree->SetCacheSize(128LL * 1024LL * 1024LL);
  std::vector<Event> result;
  result.reserve(references.size());
  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed reading Run411 entry");
    }
    const auto reference = references.find(event_number);
    if (reference == references.end()) {
      continue;
    }
    if (num_samples < static_cast<UInt_t>(kSamples)) {
      throw std::runtime_error("frozen Run411 event has fewer than 20 samples");
    }
    Event event;
    event.run = 411;
    event.event_number = event_number;
    event.fold = static_cast<int>(splitmix64(event_number) %
                                  kCrossValidationFolds);
    event.standard_energy = reference->second;
    double reconstructed = 0.0;
    for (const Channel& channel : config.channels) {
      if (!in_cluster(channel.crystal) || !channel.enabled) {
        continue;
      }
      const int local = local_channel(channel.crystal, channel.sipm);
      const int first = channel.crystal == 12
                            ? options.run411_central_window_start
                            : 6;
      const int last = channel.crystal == 12
                           ? options.run411_central_window_end
                           : 9;
      const std::size_t offset =
          static_cast<std::size_t>(channel.hardware * kSamples);
      const double integrated = adc_calibration::integrate_signal(
          adc.data() + offset, first, last, kPedestalSamples);
      const double energy = config.crystal_correction[channel.crystal] *
                            channel.coefficient * integrated * adc_scale;
      event.channel_energy[static_cast<std::size_t>(local)] = energy;
      event.toa[static_cast<std::size_t>(local)] =
          adc_measurement(toa.data() + offset);
      reconstructed += energy;
    }
    if (std::abs(reconstructed - event.standard_energy) > 1.0e-9) {
      throw std::runtime_error("Run411 per-channel reconstruction does not close");
    }
    result.push_back(event);
  }
  tree->ResetBranchAddresses();
  if (result.size() != references.size()) {
    throw std::runtime_error("not every frozen Run411 event was found");
  }
  return result;
}

std::unordered_map<Long64_t, FrozenHighEnergyEvent>
load_run336_references(const std::string& path) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot read Run336 reference: " + path);
  }
  TTree* tree = nullptr;
  input->GetObject("hybrid_events", tree);
  if (tree == nullptr) {
    throw std::runtime_error(path + ": missing hybrid_events");
  }
  for (const char* branch : {
           "run", "trigger_id", "event_number", "training", "rejection",
           "eventwise_valid", "all_central_tot", "capped_tot_channels",
           "energy_local_energy_holdout_gev",
           "central_sipm_energy_holdout_gev"}) {
    if (tree->GetBranch(branch) == nullptr) {
      throw std::runtime_error(path + ": missing branch " + branch);
    }
    tree->SetBranchStatus(branch, 1);
  }
  tree->SetBranchStatus("*", 0);
  for (const char* branch : {
           "run", "trigger_id", "event_number", "training", "rejection",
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
  Double_t standard_energy = 0.0;
  Double_t central[kSipms]{};
  tree->SetBranchAddress("run", &run);
  tree->SetBranchAddress("trigger_id", &trigger_id);
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("training", &training);
  tree->SetBranchAddress("rejection", &rejection);
  tree->SetBranchAddress("eventwise_valid", &eventwise_valid);
  tree->SetBranchAddress("all_central_tot", &all_central_tot);
  tree->SetBranchAddress("capped_tot_channels", &capped_tot_channels);
  tree->SetBranchAddress("energy_local_energy_holdout_gev", &standard_energy);
  tree->SetBranchAddress("central_sipm_energy_holdout_gev", central);
  std::unordered_map<Long64_t, FrozenHighEnergyEvent> result;
  int validation = 0;
  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    tree->GetEntry(entry);
    if (run != 336 || rejection != 0 || !eventwise_valid ||
        !all_central_tot || capped_tot_channels != 0) {
      continue;
    }
    FrozenHighEnergyEvent event;
    event.trigger_id = trigger_id;
    event.event_number = event_number;
    event.training = training;
    event.standard_energy = standard_energy;
    std::copy(std::begin(central), std::end(central),
              event.central_energy.begin());
    if (!(event.standard_energy > 0.0) ||
        !std::isfinite(event.standard_energy) ||
        !result.emplace(trigger_id, event).second) {
      throw std::runtime_error("invalid/duplicate frozen Run336 event");
    }
    validation += !event.training;
  }
  tree->ResetBranchAddresses();
  if (validation != kExpectedRun336ValidationEvents) {
    throw std::runtime_error("Run336 validation selection changed");
  }
  return result;
}

std::vector<Event> load_run336_events(const Options& options,
                                      const ReconstructionConfig& config,
                                      const double adc_scale) {
  const auto references = load_run336_references(options.run336_reference);
  std::unique_ptr<TFile> input(TFile::Open(options.run336_aligned.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot read aligned Run336: " +
                             options.run336_aligned);
  }
  TTree* tree = nullptr;
  TTree* reassociation = nullptr;
  input->GetObject("events", tree);
  input->GetObject("reassociation", reassociation);
  if (tree == nullptr || reassociation == nullptr ||
      tree->GetEntries() != reassociation->GetEntries()) {
    throw std::runtime_error(options.run336_aligned + ": invalid trees");
  }
  for (const char* branch : {"event_number", "num_samples", "adc", "toa",
                             "tot"}) {
    if (tree->GetBranch(branch) == nullptr) {
      throw std::runtime_error(options.run336_aligned + ": missing " + branch);
    }
  }
  if (reassociation->GetBranch("trigger_id") == nullptr) {
    throw std::runtime_error(options.run336_aligned +
                             ": missing reassociation.trigger_id");
  }
  tree->SetBranchStatus("*", 0);
  for (const char* branch : {"event_number", "num_samples", "adc", "toa",
                             "tot"}) {
    tree->SetBranchStatus(branch, 1);
  }
  reassociation->SetBranchStatus("*", 0);
  reassociation->SetBranchStatus("trigger_id", 1);
  UInt_t event_number = 0U;
  UInt_t num_samples = 0U;
  Long64_t trigger_id = -1;
  std::array<UInt_t, kHardwareChannels * kSamples> adc{};
  std::array<UInt_t, kHardwareChannels * kSamples> toa{};
  std::array<UInt_t, kHardwareChannels * kSamples> tot{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("toa", toa.data());
  tree->SetBranchAddress("tot", tot.data());
  reassociation->SetBranchAddress("trigger_id", &trigger_id);
  tree->SetCacheSize(128LL * 1024LL * 1024LL);
  std::vector<Event> result;
  result.reserve(references.size());
  std::set<Long64_t> seen;
  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    if (tree->GetEntry(entry) <= 0 || reassociation->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed reading Run336 entry");
    }
    const auto reference = references.find(trigger_id);
    if (reference == references.end()) {
      continue;
    }
    if (!seen.insert(trigger_id).second ||
        event_number != reference->second.event_number ||
        num_samples < static_cast<UInt_t>(kSamples)) {
      throw std::runtime_error("invalid aligned Run336 reference match");
    }
    Event event;
    event.run = 336;
    event.trigger_id = trigger_id;
    event.event_number = event_number;
    event.training = reference->second.training;
    event.standard_energy = reference->second.standard_energy;
    double reconstructed = 0.0;
    for (const Channel& channel : config.channels) {
      if (!in_cluster(channel.crystal) || !channel.enabled) {
        continue;
      }
      const int local = local_channel(channel.crystal, channel.sipm);
      const std::size_t offset =
          static_cast<std::size_t>(channel.hardware * kSamples);
      if (channel.crystal == 12) {
        event.channel_energy[static_cast<std::size_t>(local)] =
            reference->second.central_energy[static_cast<std::size_t>(
                channel.sipm)];
        event.toa[static_cast<std::size_t>(local)] =
            tot_measurement(toa.data() + offset, tot.data() + offset);
      } else {
        const double integrated = adc_calibration::integrate_signal(
            adc.data() + offset, 6, 9, kPedestalSamples);
        event.channel_energy[static_cast<std::size_t>(local)] =
            config.crystal_correction[channel.crystal] * channel.coefficient *
            integrated * adc_scale;
        event.toa[static_cast<std::size_t>(local)] =
            adc_measurement(toa.data() + offset);
      }
      reconstructed += event.channel_energy[static_cast<std::size_t>(local)];
    }
    if (std::abs(reconstructed - event.standard_energy) > 2.0e-9) {
      throw std::runtime_error("Run336 per-channel reconstruction does not close");
    }
    result.push_back(event);
  }
  tree->ResetBranchAddresses();
  reassociation->ResetBranchAddresses();
  if (result.size() != references.size()) {
    throw std::runtime_error("not every frozen Run336 event was found");
  }
  return result;
}

int occupied_phase_bins(const std::vector<tec::EnergyToaPoint>& points) {
  std::array<bool, kPhaseBinsForCoverage> occupied{};
  for (const tec::EnergyToaPoint& point : points) {
    const int bin = std::min(
        kPhaseBinsForCoverage - 1,
        static_cast<int>(point.code * kPhaseBinsForCoverage / tec::kToaPeriod));
    occupied[static_cast<std::size_t>(bin)] = true;
  }
  return static_cast<int>(std::count(occupied.begin(), occupied.end(), true));
}

ChannelModel fit_channel_model(
    const std::vector<tec::EnergyToaPoint>& points) {
  ChannelModel result;
  result.points = points.size();
  result.occupied_phase_bins = occupied_phase_bins(points);
  result.eligible = result.points >= kMinimumModelPoints &&
                    result.occupied_phase_bins >= kMinimumOccupiedPhaseBins;
  if (!result.eligible) {
    return result;
  }
  tec::FourierFitOptions options;
  options.maximum_order = 3;
  options.minimum_bic_improvement = kMinimumBicImprovement;
  options.robust_preclip = true;
  options.clipping_sigma = 6.0;
  result.correction = tec::fit_circular_fourier_correction(points, options);
  result.eligible = result.correction.valid();
  return result;
}

template <typename Predicate>
RunModels fit_models(const std::vector<Event>& events, Predicate use_event) {
  RunModels result;
  std::array<std::vector<tec::EnergyToaPoint>, 9 * kSipms> points;
  for (const Event& event : events) {
    if (!use_event(event)) {
      continue;
    }
    for (std::size_t local = 0U; local < points.size(); ++local) {
      if (event.toa[local].usable) {
        points[local].push_back(
            {event.toa[local].code, event.channel_energy[local]});
      }
    }
  }
  for (std::size_t local = 0U; local < points.size(); ++local) {
    result.channel[local] = fit_channel_model(points[local]);
  }
  return result;
}

double event_correction(const Event& event, const RunModels& models,
                        const bool central_only) {
  double correction = 0.0;
  for (std::size_t local = 0U; local < event.toa.size(); ++local) {
    const int crystal = kCluster[local / kSipms];
    if (central_only && crystal != 12) {
      continue;
    }
    const ChannelModel& model = models.channel[local];
    if (!event.toa[local].usable || !model.eligible ||
        !model.correction.valid() ||
        model.correction.diagnostics().order <= 0) {
      continue;
    }
    correction += model.correction.correction(event.toa[local].code);
  }
  return correction;
}

void apply_cross_validated_run411(std::vector<Event>& events) {
  std::array<RunModels, kCrossValidationFolds> models;
  for (int fold = 0; fold < kCrossValidationFolds; ++fold) {
    models[static_cast<std::size_t>(fold)] =
        fit_models(events, [fold](const Event& event) {
          return event.fold != fold;
        });
  }
  for (Event& event : events) {
    const RunModels& model = models[static_cast<std::size_t>(event.fold)];
    event.central_correction = event_correction(event, model, true);
    event.full_correction = event_correction(event, model, false);
    event.central_corrected_energy =
        event.standard_energy - event.central_correction;
    event.full_corrected_energy = event.standard_energy - event.full_correction;
  }
}

void apply_held_out_run336(std::vector<Event>& events) {
  const RunModels models = fit_models(events, [](const Event& event) {
    return event.training;
  });
  for (Event& event : events) {
    event.central_correction = event_correction(event, models, true);
    event.full_correction = event_correction(event, models, false);
    event.central_corrected_energy =
        event.standard_energy - event.central_correction;
    event.full_corrected_energy = event.standard_energy - event.full_correction;
  }
}

PeakFit fit_fixed_range(TH1D& histogram, const PeakFit& reference,
                        const std::string& name) {
  TF1 gaussian(name.c_str(), "gaus", reference.fit_low, reference.fit_high);
  gaussian.SetParameters(histogram.GetMaximum(), reference.mean,
                         reference.sigma);
  gaussian.SetParLimits(0, 0.0, 10.0 * std::max(1.0, histogram.GetMaximum()));
  gaussian.SetParLimits(1, reference.mean - reference.sigma,
                        reference.mean + reference.sigma);
  gaussian.SetParLimits(2, 0.20 * reference.sigma, 2.0 * reference.sigma);
  const TFitResultPtr fit_result = histogram.Fit(&gaussian, "LBQ0SR");
  PeakFit result;
  result.status = fit_result.Get() == nullptr ? -1 : static_cast<int>(fit_result);
  result.covariance_status =
      fit_result.Get() == nullptr ? 0 : fit_result->CovMatrixStatus();
  result.valid = result.status == 0 && result.covariance_status >= 2;
  result.mean = gaussian.GetParameter(1);
  result.mean_error = gaussian.GetParError(1);
  result.sigma = std::abs(gaussian.GetParameter(2));
  result.sigma_error = gaussian.GetParError(2);
  result.resolution = result.sigma / result.mean;
  result.resolution_error =
      result.resolution *
      std::sqrt(std::pow(result.sigma_error / result.sigma, 2) +
                std::pow(result.mean_error / result.mean, 2));
  result.chi2 = gaussian.GetChisquare();
  result.ndf = gaussian.GetNDF();
  result.fit_low = reference.fit_low;
  result.fit_high = reference.fit_high;
  if (!result.valid || !(result.mean > 0.0) || !(result.sigma > 0.0)) {
    throw std::runtime_error("fixed-range Gaussian fit failed for " + name);
  }
  return result;
}

void validate_standard_histogram(const std::vector<Event>& events,
                                 const FrozenDistribution& frozen,
                                 const bool validation_only) {
  std::unique_ptr<TH1D> rebuilt(dynamic_cast<TH1D*>(
      frozen.histogram->Clone("standard_rebuilt_validation")));
  rebuilt->Reset("ICES");
  rebuilt->SetDirectory(nullptr);
  for (const Event& event : events) {
    if (!validation_only || !event.training) {
      rebuilt->Fill(event.standard_energy);
    }
  }
  if (rebuilt->GetEntries() != frozen.histogram->GetEntries()) {
    throw std::runtime_error("frozen standard histogram event count changed");
  }
  for (int bin = 0; bin <= rebuilt->GetNbinsX() + 1; ++bin) {
    if (rebuilt->GetBinContent(bin) != frozen.histogram->GetBinContent(bin)) {
      throw std::runtime_error("frozen standard histogram binning changed");
    }
  }
}

void build_corrected_distributions(RunResult& result,
                                   const bool validation_only) {
  result.central_corrected_histogram.reset(dynamic_cast<TH1D*>(
      result.frozen.histogram->Clone(
          ("energy_toa_central_run" + std::to_string(result.run)).c_str())));
  result.full_corrected_histogram.reset(dynamic_cast<TH1D*>(
      result.frozen.histogram->Clone(
          ("energy_toa_full3x3_run" + std::to_string(result.run)).c_str())));
  result.central_corrected_histogram->Reset("ICES");
  result.full_corrected_histogram->Reset("ICES");
  result.central_corrected_histogram->SetDirectory(nullptr);
  result.full_corrected_histogram->SetDirectory(nullptr);
  result.central_corrected_histogram->SetTitle(
      ("Run " + std::to_string(result.run) +
       ", central-channel ToA correction;Energy [GeV];Events")
          .c_str());
  result.full_corrected_histogram->SetTitle(
      ("Run " + std::to_string(result.run) +
       ", full-3x3 channel ToA correction;Energy [GeV];Events")
          .c_str());
  for (const Event& event : result.events) {
    if (validation_only && event.training) {
      continue;
    }
    result.central_corrected_histogram->Fill(event.central_corrected_energy);
    result.full_corrected_histogram->Fill(event.full_corrected_energy);
  }
  result.central_fit = fit_fixed_range(
      *result.central_corrected_histogram, result.frozen.fit,
      "gaussian_toa_central_run" + std::to_string(result.run));
  result.full_fit = fit_fixed_range(
      *result.full_corrected_histogram, result.frozen.fit,
      "gaussian_toa_full3x3_run" + std::to_string(result.run));
}

std::vector<double> channel_values(const std::vector<Event>& events,
                                   const std::size_t local) {
  std::vector<double> result;
  for (const Event& event : events) {
    if (event.toa[local].usable) {
      result.push_back(event.channel_energy[local]);
    }
  }
  return result;
}

double quantile(std::vector<double> values, const double probability) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  std::sort(values.begin(), values.end());
  const double position =
      probability * static_cast<double>(values.size() - 1U);
  const std::size_t low = static_cast<std::size_t>(std::floor(position));
  const std::size_t high = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(low);
  return values[low] * (1.0 - fraction) + values[high] * fraction;
}

std::pair<double, double> channel_range(const std::vector<Event>& events,
                                        const std::size_t local) {
  std::vector<double> values = channel_values(events, local);
  if (values.size() < 2U) {
    return {-0.01, 0.01};
  }
  double low = quantile(values, 0.002);
  double high = quantile(values, 0.998);
  if (!(high > low)) {
    const double span = std::max(1.0e-4, 0.1 * std::abs(low));
    return {low - span, high + span};
  }
  const double span = high - low;
  return {low - 0.08 * span, high + 0.08 * span};
}

std::vector<tec::EnergyToaPoint> model_points(
    const std::vector<Event>& events, const std::size_t local,
    const int run) {
  std::vector<tec::EnergyToaPoint> result;
  for (const Event& event : events) {
    const bool training = run == 411 ? event.fold != 0 : event.training;
    if (training && event.toa[local].usable) {
      result.push_back({event.toa[local].code, event.channel_energy[local]});
    }
  }
  return result;
}

void draw_channel_pages(RunResult& result, TFile& root_output,
                        const std::string& pdf,
                        const std::string& output_directory,
                        const bool central_crystal_only = false) {
  for (int position = 0; position < static_cast<int>(kCluster.size());
       ++position) {
    const int crystal = kCluster[static_cast<std::size_t>(position)];
    if (central_crystal_only && crystal != 12) {
      continue;
    }
    TCanvas canvas(("toa_channels_run" + std::to_string(result.run) + "_c" +
                    std::to_string(crystal))
                       .c_str(),
                   "Channel energy versus ToA", 2400, 1800);
    canvas.Divide(4, 4, 0.001, 0.001);
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const std::size_t local =
          static_cast<std::size_t>(position * kSipms + sipm);
      canvas.cd(sipm + 1);
      gPad->SetRightMargin(0.13);
      gPad->SetLeftMargin(0.12);
      gPad->SetBottomMargin(0.12);
      gPad->SetTopMargin(0.10);
      gPad->SetLogz();
      gPad->SetGrid();
      const auto range = channel_range(result.events, local);
      const std::string base = "run" + std::to_string(result.run) + "_c" +
                               std::to_string(crystal) + "_s" +
                               std::to_string(sipm);
      TH2D* density = new TH2D(
          ("toa_density_" + base).c_str(),
          ("C" + std::to_string(crystal) + " SiPM " +
           std::to_string(sipm) + ";ToA code (10-bit circular);" +
           "Calibrated channel energy [GeV]")
              .c_str(),
          64, 0.0, 1024.0, 80, range.first, range.second);
      density->SetDirectory(nullptr);
      density->SetBit(kCanDelete);
      density->SetStats(false);
      density->SetMinimum(1.0);
      TProfile* profile = new TProfile(
          ("toa_profile_" + base).c_str(), "", 32, 0.0, 1024.0,
          range.first, range.second);
      profile->SetDirectory(nullptr);
      profile->SetBit(kCanDelete);
      int usable = 0;
      int multi = 0;
      int extra = 0;
      for (const Event& event : result.events) {
        const ToaMeasurement& measurement = event.toa[local];
        multi += measurement.total_count > 1;
        extra += measurement.extra_count > 0;
        if (!measurement.usable) {
          continue;
        }
        ++usable;
        density->Fill(measurement.code, event.channel_energy[local]);
        const bool training =
            result.run == 411 ? event.fold != 0 : event.training;
        if (training) {
          profile->Fill(measurement.code, event.channel_energy[local]);
        }
      }
      density->Draw("COLZ");
      profile->SetMarkerStyle(20);
      profile->SetMarkerSize(0.45);
      profile->SetMarkerColor(kBlack);
      profile->SetLineColor(kBlack);
      profile->Draw("E1 SAME");
      const ChannelModel& model = result.display_models.channel[local];
      TGraph* curve = new TGraph();
      curve->SetBit(kCanDelete);
      if (model.eligible && model.correction.valid()) {
        for (int index = 0; index <= 256; ++index) {
          unsigned int code = static_cast<unsigned int>(
              std::max(1, std::min(1023, index * 4)));
          curve->SetPoint(index, code, model.correction.fitted_energy(code));
        }
        curve->SetLineColor(kRed + 1);
        curve->SetLineWidth(3);
        curve->Draw("L SAME");
      }
      TLatex* label = new TLatex();
      label->SetBit(kCanDelete);
      label->SetNDC();
      label->SetTextSize(0.034);
      label->SetTextColor(kBlack);
      label->DrawLatex(0.14, 0.86,
                       ("N_{ToA}=" + std::to_string(usable) + "/" +
                        std::to_string(result.events.size()) + " (" +
                        std::to_string(static_cast<int>(std::lround(
                            100.0 * usable / result.events.size()))) +
                        "%)")
                           .c_str());
      label->DrawLatex(0.14, 0.81,
                       ("multi=" + std::to_string(multi) +
                        ", extra=" + std::to_string(extra))
                           .c_str());
      if (model.eligible && model.correction.valid()) {
        const auto& diagnostic = model.correction.diagnostics();
        std::ostringstream model_text;
        model_text << "order=" << diagnostic.order << ", #DeltaBIC="
                   << std::fixed << std::setprecision(1)
                   << diagnostic.bic_improvement << ", R^{2}="
                   << std::setprecision(3) << diagnostic.r2;
        label->SetTextColor(kRed + 1);
        label->DrawLatex(0.14, 0.76, model_text.str().c_str());
      } else {
        label->SetTextColor(kRed + 1);
        label->DrawLatex(0.14, 0.76, "no eligible phase model");
      }
      root_output.cd();
      density->Write();
      profile->Write();
      if (curve->GetN() > 0) {
        curve->SetName(("toa_model_" + base).c_str());
        curve->Write();
      }
    }
    canvas.Print(pdf.c_str());
    const std::string png = output_directory + "/plots/run" +
                            std::to_string(result.run) +
                            "/toa_energy_correlation_crystal_" +
                            std::to_string(crystal) + ".png";
    canvas.SaveAs(png.c_str());
    root_output.cd();
    canvas.Write();
  }
}

void style_histogram(TH1D& histogram, const Color_t color,
                     const int style = 1) {
  histogram.SetStats(false);
  histogram.SetLineColor(color);
  histogram.SetLineWidth(3);
  histogram.SetLineStyle(style);
  histogram.SetMarkerColor(color);
}

std::unique_ptr<TCanvas> draw_energy_comparison(RunResult& run411,
                                                RunResult& run336) {
  std::unique_ptr<TCanvas> canvas(
      new TCanvas("toa_energy_resolution_comparison",
                  "Standard and ToA-corrected energy", 1800, 800));
  canvas->Divide(2, 1);
  std::array<RunResult*, 2> results{{&run411, &run336}};
  for (std::size_t index = 0U; index < results.size(); ++index) {
    RunResult& result = *results[index];
    canvas->cd(static_cast<int>(index + 1U));
    gPad->SetGrid();
    gPad->SetLeftMargin(0.12);
    gPad->SetBottomMargin(0.12);
    style_histogram(*result.frozen.histogram, kBlack);
    style_histogram(*result.central_corrected_histogram, kAzure + 2);
    style_histogram(*result.full_corrected_histogram, kRed + 1);
    double maximum = std::max(
        result.frozen.histogram->GetMaximum(),
        std::max(result.central_corrected_histogram->GetMaximum(),
                 result.full_corrected_histogram->GetMaximum()));
    result.frozen.histogram->SetMaximum(1.20 * maximum);
    result.frozen.histogram->SetTitle(
        ("Run " + std::to_string(result.run) + ", " +
         std::to_string(static_cast<int>(result.beam_energy)) +
         " GeV;Reconstructed energy [GeV];Events")
            .c_str());
    result.frozen.histogram->Draw("HIST");
    result.central_corrected_histogram->Draw("HIST SAME");
    result.full_corrected_histogram->Draw("HIST SAME");
    TLegend* legend = new TLegend(0.15, 0.68, 0.64, 0.88);
    legend->SetBit(kCanDelete);
    legend->SetBorderSize(0);
    legend->SetFillStyle(0);
    std::ostringstream standard;
    standard << "Standard: " << std::fixed << std::setprecision(3)
             << 100.0 * result.frozen.fit.resolution << " #pm "
             << 100.0 * result.frozen.fit.resolution_error << "%";
    std::ostringstream central;
    central << "Central ToA, held out: " << std::fixed
            << std::setprecision(3) << 100.0 * result.central_fit.resolution
            << " #pm " << 100.0 * result.central_fit.resolution_error << "%";
    std::ostringstream full;
    full << "Full 3x3 ToA, held out: " << std::fixed << std::setprecision(3)
         << 100.0 * result.full_fit.resolution << " #pm "
         << 100.0 * result.full_fit.resolution_error << "%";
    legend->AddEntry(result.frozen.histogram.get(), standard.str().c_str(), "l");
    legend->AddEntry(result.central_corrected_histogram.get(),
                     central.str().c_str(), "l");
    legend->AddEntry(result.full_corrected_histogram.get(), full.str().c_str(),
                     "l");
    legend->Draw();
  }
  return canvas;
}

std::unique_ptr<TCanvas> draw_run411_central_energy_comparison(
    RunResult& result) {
  std::unique_ptr<TCanvas> canvas(new TCanvas(
      "toa_energy_resolution_comparison_run411",
      "Run411 standard and central-ToA-corrected energy", 1000, 800));
  gPad->SetGrid();
  gPad->SetLeftMargin(0.12);
  gPad->SetBottomMargin(0.12);
  style_histogram(*result.frozen.histogram, kBlack);
  style_histogram(*result.central_corrected_histogram, kAzure + 2);
  const double maximum =
      std::max(result.frozen.histogram->GetMaximum(),
               result.central_corrected_histogram->GetMaximum());
  result.frozen.histogram->SetMaximum(1.20 * maximum);
  result.frozen.histogram->SetTitle(
      "Run 411, common [6,9] ADC window;Reconstructed energy [GeV];Events");
  result.frozen.histogram->Draw("HIST");
  result.central_corrected_histogram->Draw("HIST SAME");
  TLegend* legend = new TLegend(0.15, 0.73, 0.70, 0.88);
  legend->SetBit(kCanDelete);
  legend->SetBorderSize(0);
  legend->SetFillStyle(0);
  std::ostringstream standard;
  standard << "No ToA correction: " << std::fixed << std::setprecision(3)
           << 100.0 * result.frozen.fit.resolution << " #pm "
           << 100.0 * result.frozen.fit.resolution_error << "%";
  std::ostringstream corrected;
  corrected << "Central-crystal ToA, 5-fold OOF: " << std::fixed
            << std::setprecision(3)
            << 100.0 * result.central_fit.resolution << " #pm "
            << 100.0 * result.central_fit.resolution_error << "%";
  legend->AddEntry(result.frozen.histogram.get(), standard.str().c_str(), "l");
  legend->AddEntry(result.central_corrected_histogram.get(),
                   corrected.str().c_str(), "l");
  legend->Draw();
  return canvas;
}

std::unique_ptr<TCanvas> draw_coverage_summary(const RunResult& run411,
                                              const RunResult& run336) {
  std::unique_ptr<TCanvas> canvas(new TCanvas(
      "toa_coverage_summary", "Per-channel ToA coverage", 1800, 800));
  canvas->Divide(2, 1);
  const std::array<const RunResult*, 2> results{{&run411, &run336}};
  for (std::size_t panel = 0U; panel < results.size(); ++panel) {
    const RunResult& result = *results[panel];
    canvas->cd(static_cast<int>(panel + 1U));
    gPad->SetRightMargin(0.15);
    gPad->SetLeftMargin(0.12);
    gPad->SetBottomMargin(0.12);
    TH2D* coverage = new TH2D(
        ("toa_coverage_run" + std::to_string(result.run)).c_str(),
        ("Run " + std::to_string(result.run) + ";SiPM;3x3 crystal")
            .c_str(),
        16, -0.5, 15.5, 9, -0.5, 8.5);
    coverage->SetDirectory(nullptr);
    coverage->SetBit(kCanDelete);
    coverage->SetStats(false);
    for (int position = 0; position < 9; ++position) {
      coverage->GetYaxis()->SetBinLabel(
          position + 1, std::to_string(kCluster[position]).c_str());
      for (int sipm = 0; sipm < 16; ++sipm) {
        const std::size_t local =
            static_cast<std::size_t>(position * 16 + sipm);
        int usable = 0;
        for (const Event& event : result.events) {
          usable += event.toa[local].usable;
        }
        coverage->SetBinContent(sipm + 1, position + 1,
                                100.0 * usable / result.events.size());
      }
    }
    gStyle->SetPaintTextFormat("4.1f");
    coverage->SetMarkerSize(0.65);
    coverage->SetMinimum(0.0);
    coverage->SetMaximum(100.0);
    coverage->Draw("COLZ TEXT");
  }
  return canvas;
}

void write_channel_csv(const std::string& path, const RunResult& result) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot write " + path);
  }
  output << "run,crystal,sipm,events,usable_toa,occupancy,multiword,"
            "extra_word,training_points,occupied_phase_bins,model_eligible,"
            "fourier_order,bic_improvement,r2,peak_to_peak_gev,"
            "peak_to_peak_fraction\n";
  output << std::setprecision(12);
  for (int position = 0; position < 9; ++position) {
    for (int sipm = 0; sipm < 16; ++sipm) {
      const std::size_t local =
          static_cast<std::size_t>(position * 16 + sipm);
      int usable = 0;
      int multi = 0;
      int extra = 0;
      double mean = 0.0;
      for (const Event& event : result.events) {
        usable += event.toa[local].usable;
        multi += event.toa[local].total_count > 1;
        extra += event.toa[local].extra_count > 0;
        mean += event.channel_energy[local];
      }
      mean /= result.events.size();
      const ChannelModel& model = result.display_models.channel[local];
      const bool valid = model.eligible && model.correction.valid();
      const auto& diagnostic = model.correction.diagnostics();
      output << result.run << ',' << kCluster[position] << ',' << sipm << ','
             << result.events.size() << ',' << usable << ','
             << static_cast<double>(usable) / result.events.size() << ','
             << multi << ',' << extra << ',' << model.points << ','
             << model.occupied_phase_bins << ',' << valid << ','
             << (valid ? diagnostic.order : -1) << ','
             << (valid ? diagnostic.bic_improvement
                       : std::numeric_limits<double>::quiet_NaN())
             << ','
             << (valid ? diagnostic.r2
                       : std::numeric_limits<double>::quiet_NaN())
             << ','
             << (valid ? diagnostic.peak_to_peak
                       : std::numeric_limits<double>::quiet_NaN())
             << ','
             << (valid && mean != 0.0
                     ? diagnostic.peak_to_peak / std::abs(mean)
                     : std::numeric_limits<double>::quiet_NaN())
             << '\n';
    }
  }
}

void write_event_csv(const std::string& path, const RunResult& result) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot write " + path);
  }
  output << "run,trigger_id,event_number,training,fold,standard_energy_gev,"
            "central_toa_correction_gev,full3x3_toa_correction_gev,"
            "central_corrected_energy_gev,full3x3_corrected_energy_gev,"
            "usable_central_toa,usable_3x3_toa\n";
  output << std::setprecision(12);
  for (const Event& event : result.events) {
    int central = 0;
    int full = 0;
    for (std::size_t local = 0U; local < event.toa.size(); ++local) {
      full += event.toa[local].usable;
      central += event.toa[local].usable &&
                 kCluster[local / kSipms] == 12;
    }
    output << result.run << ',' << event.trigger_id << ','
           << event.event_number << ',' << event.training << ',' << event.fold
           << ',' << event.standard_energy << ',' << event.central_correction
           << ',' << event.full_correction << ','
           << event.central_corrected_energy << ','
           << event.full_corrected_energy << ',' << central << ',' << full
           << '\n';
  }
}

void write_resolution_csv(const std::string& path, const RunResult& run411,
                          const RunResult& run336) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot write " + path);
  }
  output << "run,beam_energy_gev,variant,evaluation,events,fit_mean_gev,"
            "fit_sigma_gev,resolution,resolution_error,fit_low_gev,"
            "fit_high_gev,chi2_ndf,delta_resolution_percentage_points\n";
  output << std::setprecision(12);
  for (const RunResult* result : {&run411, &run336}) {
    const std::size_t events =
        static_cast<std::size_t>(std::count_if(
            result->events.begin(), result->events.end(),
            [result](const Event& event) {
              return result->run == 411 || !event.training;
            }));
    const std::array<std::pair<const char*, const PeakFit*>, 3> fits{{
        {"standard", &result->frozen.fit},
        {"toa_central", &result->central_fit},
        {"toa_full3x3", &result->full_fit}}};
    for (const auto& item : fits) {
      const PeakFit& fit = *item.second;
      output << result->run << ',' << result->beam_energy << ',' << item.first
             << ',' << (result->run == 411 ? "fivefold_oof" : "hashed_holdout")
             << ',' << events << ',' << fit.mean << ',' << fit.sigma << ','
             << fit.resolution << ',' << fit.resolution_error << ','
             << fit.fit_low << ',' << fit.fit_high << ','
             << (fit.ndf > 0 ? fit.chi2 / fit.ndf
                             : std::numeric_limits<double>::quiet_NaN())
             << ','
             << 100.0 * (fit.resolution - result->frozen.fit.resolution)
             << '\n';
    }
  }
}

void write_run411_resolution_csv(const std::string& path,
                                 const RunResult& result) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot write " + path);
  }
  output << "run,beam_energy_gev,variant,evaluation,events,fit_mean_gev,"
            "fit_sigma_gev,resolution,resolution_error,fit_low_gev,"
            "fit_high_gev,chi2_ndf,delta_resolution_percentage_points\n";
  output << std::setprecision(12);
  const std::array<std::pair<const char*, const PeakFit*>, 2> fits{{
      {"standard_all_s6_s9", &result.frozen.fit},
      {"toa_central_all_s6_s9", &result.central_fit}}};
  for (const auto& item : fits) {
    const PeakFit& fit = *item.second;
    output << result.run << ',' << result.beam_energy << ',' << item.first
           << ",fivefold_oof," << result.events.size() << ',' << fit.mean
           << ',' << fit.sigma << ',' << fit.resolution << ','
           << fit.resolution_error << ',' << fit.fit_low << ','
           << fit.fit_high << ','
           << (fit.ndf > 0 ? fit.chi2 / fit.ndf
                           : std::numeric_limits<double>::quiet_NaN())
           << ','
           << 100.0 * (fit.resolution - result.frozen.fit.resolution)
           << '\n';
  }
}

void write_run411_summary(const std::string& path, const RunResult& result,
                          const Options& options) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot write " + path);
  }
  int eligible_central_models = 0;
  int nonconstant_central_models = 0;
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    const ChannelModel& model =
        result.display_models.channel[static_cast<std::size_t>(
            local_channel(12, sipm))];
    const bool eligible = model.eligible && model.correction.valid();
    eligible_central_models += eligible;
    nonconstant_central_models +=
        eligible && model.correction.diagnostics().order > 0;
  }
  double usable_central_sum = 0.0;
  int all_central_usable = 0;
  for (const Event& event : result.events) {
    int usable = 0;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      usable += event.toa[static_cast<std::size_t>(
                            local_channel(12, sipm))]
                    .usable;
    }
    usable_central_sum += usable;
    all_central_usable += usable == kSipms;
  }
  output << std::setprecision(10);
  output << "Run 411 common-[6,9] central-crystal ToA study\n\n";
  output << "ADC windows: crystal 12 ["
         << options.run411_central_window_start << ','
         << options.run411_central_window_end
         << "], eight neighbors [6,9].\n";
  output << "Calibration policy: " << options.policy << "\n";
  output << "Reference reconstruction: " << options.run411_reference
         << "\n";
  output << "Evaluation: fivefold out of fold; correction applied only to "
            "the 16 channels of crystal 12.\n";
  output << "Selected events: " << result.events.size()
         << "; mean usable central ToAs/event: "
         << usable_central_sum / result.events.size()
         << "; all 16 usable: "
         << 100.0 * all_central_usable / result.events.size() << "%\n";
  output << "Displayed training model: " << eligible_central_models
         << " eligible central channels, " << nonconstant_central_models
         << " nonconstant models.\n\n";
  output << "All [6,9], no ToA: "
         << 100.0 * result.frozen.fit.resolution << " +/- "
         << 100.0 * result.frozen.fit.resolution_error << "%\n";
  output << "All [6,9], central ToA: "
         << 100.0 * result.central_fit.resolution << " +/- "
         << 100.0 * result.central_fit.resolution_error << "%\n";
  output << "Delta corrected minus uncorrected: "
         << 100.0 *
                (result.central_fit.resolution - result.frozen.fit.resolution)
         << " percentage points\n";
}

void write_summary(const std::string& path, const RunResult& run411,
                   const RunResult& run336, const Options& options) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot write " + path);
  }
  output << std::setprecision(8);
  output << "ToA energy-correlation study\n\n";
  output << "ToA definition: circular 10-bit code (period 1024); zero is "
            "absent. ADC channels require exactly one nonzero word in the "
            "full waveform and samples 5--9. ToT channels use the ToA word "
            "at the unique ToT sample; extra ToA words are flagged.\n";
  output << "Model: robustly preclipped circular Fourier regression (orders "
            "0--3), BIC-selected with minimum improvement "
         << kMinimumBicImprovement << ", at least " << kMinimumModelPoints
         << " training points and " << kMinimumOccupiedPhaseBins << "/"
         << kPhaseBinsForCoverage << " occupied phase bins.\n";
  output << "Run411 evaluation is fivefold out-of-fold. Run336 models use "
            "the frozen hashed training half and are evaluated only on the "
            "frozen validation half. All fits use the frozen standard "
            "Gaussian interval.\n\n";
  output << "Run411 ADC integration windows: central crystal ["
         << options.run411_central_window_start << ','
         << options.run411_central_window_end
         << "], eight neighboring crystals [6,9].\n\n";
  for (const RunResult* result : {&run411, &run336}) {
    int eligible_models = 0;
    int nonconstant_models = 0;
    for (const ChannelModel& model : result->display_models.channel) {
      eligible_models += model.eligible && model.correction.valid();
      nonconstant_models += model.eligible && model.correction.valid() &&
                            model.correction.diagnostics().order > 0;
    }
    int evaluated_events = 0;
    int events_with_all_central_toa = 0;
    double central_toa_sum = 0.0;
    for (const Event& event : result->events) {
      if (result->run == 336 && event.training) {
        continue;
      }
      ++evaluated_events;
      int central_toa = 0;
      for (std::size_t local = 0U; local < event.toa.size(); ++local) {
        central_toa += event.toa[local].usable &&
                       kCluster[local / kSipms] == 12;
      }
      central_toa_sum += central_toa;
      events_with_all_central_toa += central_toa == 16;
    }
    output << "Run " << result->run << " (" << result->beam_energy
           << " GeV)\n";
    output << "  evaluated events: " << evaluated_events
           << "; mean usable central ToAs/event: "
           << central_toa_sum / evaluated_events
           << "; all 16 usable: "
           << 100.0 * events_with_all_central_toa / evaluated_events
           << "%\n";
    output << "  display-training models: " << eligible_models
           << " eligible, " << nonconstant_models
           << " selected a nonconstant periodic dependence\n";
    output << "  standard: " << 100.0 * result->frozen.fit.resolution
           << " +/- " << 100.0 * result->frozen.fit.resolution_error << "%\n";
    output << "  central-channel ToA: "
           << 100.0 * result->central_fit.resolution << " +/- "
           << 100.0 * result->central_fit.resolution_error << "% (delta "
           << 100.0 *
                  (result->central_fit.resolution -
                   result->frozen.fit.resolution)
           << " percentage points)\n";
    output << "  full-3x3 channel ToA: "
           << 100.0 * result->full_fit.resolution << " +/- "
           << 100.0 * result->full_fit.resolution_error << "% (delta "
           << 100.0 *
                  (result->full_fit.resolution - result->frozen.fit.resolution)
           << " percentage points)\n\n";
  }
  output << "Conclusion: Run411 contains a small reproducible ToA dependence "
            "dominated by the 16 central ADC channels. The full-3x3 and "
            "central-only results are practically equivalent. Run336 has "
            "no training-supported nonconstant channel model and therefore "
            "no ToA-based resolution change.\n";
}

std::string require_argument(const int argc, char** argv, int& index) {
  if (index + 1 >= argc) {
    throw std::runtime_error(std::string("missing value after ") + argv[index]);
  }
  return argv[++index];
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "Study per-channel energy correlations with circular ToA and compare "
         "cross-validated corrections with the frozen Run411 and Run336 "
         "3x3 benchmarks.\n\n"
      << "  --run411-aligned FILE\n"
      << "  --run411-reference FILE\n"
      << "  --run336-aligned FILE\n"
      << "  --run336-reference FILE\n"
      << "  --policy FILE\n"
      << "  --neighbor-calibration FILE\n"
      << "  --run411-central-window-start SAMPLE  (default: 5)\n"
      << "  --run411-central-window-end SAMPLE    (default: 14)\n"
      << "  --run411-only                         skip the Run336 study\n"
      << "  --output DIR\n"
      << "  --help\n";
}

std::pair<Options, bool> parse_options(const int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--run411-aligned") {
      options.run411_aligned = require_argument(argc, argv, index);
    } else if (argument == "--run411-reference") {
      options.run411_reference = require_argument(argc, argv, index);
    } else if (argument == "--run336-aligned") {
      options.run336_aligned = require_argument(argc, argv, index);
    } else if (argument == "--run336-reference") {
      options.run336_reference = require_argument(argc, argv, index);
    } else if (argument == "--policy") {
      options.policy = require_argument(argc, argv, index);
    } else if (argument == "--neighbor-calibration") {
      options.neighbor_calibration = require_argument(argc, argv, index);
    } else if (argument == "--run411-central-window-start") {
      options.run411_central_window_start =
          parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--run411-central-window-end") {
      options.run411_central_window_end =
          parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--run411-only") {
      options.run411_only = true;
    } else if (argument == "--output") {
      options.output = require_argument(argc, argv, index);
    } else {
      throw std::runtime_error("unknown option: " + argument);
    }
  }
  return {options, help};
}

int run(const Options& options) {
  if (options.run411_central_window_start < kPedestalSamples ||
      options.run411_central_window_end < options.run411_central_window_start ||
      options.run411_central_window_end >= kSamples) {
    throw std::runtime_error(
        "Run411 central integration window must be inside samples [3,19]");
  }
  SetErrorHandler(toa_error_handler);
  gROOT->SetBatch(kTRUE);
  gStyle->SetOptStat(0);
  gStyle->SetPalette(kBird);
  gStyle->SetNumberContours(64);
  TH1::AddDirectory(kFALSE);
  gSystem->mkdir(options.output.c_str(), true);
  gSystem->mkdir((options.output + "/plots").c_str(), true);
  gSystem->mkdir((options.output + "/plots/run411").c_str(), true);
  gSystem->mkdir((options.output + "/plots/run336").c_str(), true);
  const Options& local = options;

  const ReconstructionConfig config = load_config(local);
  const double adc_scale = load_adc_scale(local.run411_reference);
  RunResult run411;
  run411.run = 411;
  run411.beam_energy = 1.0;
  run411.training_label = "folds 1--4 (fold 0 excluded from displayed model)";
  run411.events = load_run411_events(local, config, adc_scale);
  run411.frozen = load_frozen_distribution(local.run411_reference, "energy");
  validate_standard_histogram(run411.events, run411.frozen, false);
  apply_cross_validated_run411(run411.events);
  run411.display_models = fit_models(run411.events, [](const Event& event) {
    return event.fold != 0;
  });
  build_corrected_distributions(run411, false);

  if (local.run411_only) {
    std::unique_ptr<TFile> root_output(TFile::Open(
        (local.output + "/toa_energy_correlation.root").c_str(), "RECREATE"));
    if (!root_output || root_output->IsZombie()) {
      throw std::runtime_error("cannot create ROOT output");
    }
    const std::string pdf =
        local.output + "/toa_energy_correlation_report.pdf";
    TCanvas opener("toa_report_opener", "", 2400, 1800);
    opener.Print((pdf + "[").c_str());
    draw_channel_pages(run411, *root_output, pdf, local.output, true);
    std::unique_ptr<TCanvas> comparison =
        draw_run411_central_energy_comparison(run411);
    comparison->Print(pdf.c_str());
    comparison->SaveAs(
        (local.output + "/plots/energy_resolution_comparison.png").c_str());
    root_output->cd();
    comparison->Write();
    opener.Print((pdf + "]").c_str());
    root_output->cd();
    run411.frozen.histogram->Write("energy_standard_run411");
    run411.central_corrected_histogram->Write();
    root_output->Write();
    root_output->Close();
    write_channel_csv(local.output + "/channel_toa_correlation_run411.csv",
                      run411);
    write_event_csv(local.output + "/event_energy_run411.csv", run411);
    write_run411_resolution_csv(local.output + "/resolution_summary.csv",
                                run411);
    write_run411_summary(local.output + "/summary.txt", run411, local);
    std::cout << "Run411 all-[6,9] standard / central-ToA resolution: "
              << 100.0 * run411.frozen.fit.resolution << "% / "
              << 100.0 * run411.central_fit.resolution << "%\n";
    std::cout << "Outputs: " << local.output << '\n';
    return 0;
  }

  RunResult run336;
  run336.run = 336;
  run336.beam_energy = 5.0;
  run336.training_label = "frozen hashed training half";
  run336.events = load_run336_events(local, config, adc_scale);
  run336.frozen = load_frozen_distribution(
      local.run336_reference, "energy_local_loeo_all16_no_cap_run336");
  validate_standard_histogram(run336.events, run336.frozen, true);
  apply_held_out_run336(run336.events);
  run336.display_models = fit_models(run336.events, [](const Event& event) {
    return event.training;
  });
  build_corrected_distributions(run336, true);

  gSystem->mkdir((local.output + "/plots/run411").c_str(), true);
  gSystem->mkdir((local.output + "/plots/run336").c_str(), true);
  std::unique_ptr<TFile> root_output(TFile::Open(
      (local.output + "/toa_energy_correlation.root").c_str(), "RECREATE"));
  if (!root_output || root_output->IsZombie()) {
    throw std::runtime_error("cannot create ROOT output");
  }
  const std::string pdf = local.output + "/toa_energy_correlation_report.pdf";
  TCanvas opener("toa_report_opener", "", 2400, 1800);
  opener.Print((pdf + "[").c_str());
  draw_channel_pages(run411, *root_output, pdf, local.output);
  draw_channel_pages(run336, *root_output, pdf, local.output);
  std::unique_ptr<TCanvas> coverage = draw_coverage_summary(run411, run336);
  coverage->Print(pdf.c_str());
  coverage->SaveAs((local.output + "/plots/toa_coverage_summary.png").c_str());
  root_output->cd();
  coverage->Write();
  std::unique_ptr<TCanvas> comparison =
      draw_energy_comparison(run411, run336);
  comparison->Print(pdf.c_str());
  comparison->SaveAs(
      (local.output + "/plots/energy_resolution_comparison.png").c_str());
  root_output->cd();
  comparison->Write();
  opener.Print((pdf + "]").c_str());

  root_output->cd();
  run411.frozen.histogram->Write("energy_standard_run411");
  run411.central_corrected_histogram->Write();
  run411.full_corrected_histogram->Write();
  run336.frozen.histogram->Write("energy_standard_run336");
  run336.central_corrected_histogram->Write();
  run336.full_corrected_histogram->Write();
  root_output->Write();
  root_output->Close();

  write_channel_csv(local.output + "/channel_toa_correlation_run411.csv",
                    run411);
  write_channel_csv(local.output + "/channel_toa_correlation_run336.csv",
                    run336);
  write_event_csv(local.output + "/event_energy_run411.csv", run411);
  write_event_csv(local.output + "/event_energy_run336.csv", run336);
  write_resolution_csv(local.output + "/resolution_summary.csv", run411,
                       run336);
  write_summary(local.output + "/summary.txt", run411, run336, local);

  std::cout << "Run411 standard / central-ToA / full-ToA resolution: "
            << 100.0 * run411.frozen.fit.resolution << "% / "
            << 100.0 * run411.central_fit.resolution << "% / "
            << 100.0 * run411.full_fit.resolution << "%\n";
  std::cout << "Run336 standard / central-ToA / full-ToA resolution: "
            << 100.0 * run336.frozen.fit.resolution << "% / "
            << 100.0 * run336.central_fit.resolution << "% / "
            << 100.0 * run336.full_fit.resolution << "%\n";
  std::cout << "Outputs: " << local.output << '\n';
  return 0;
}

}  // namespace toa_energy_study

int main(int argc, char** argv) {
  try {
    const auto parsed = toa_energy_study::parse_options(argc, argv);
    if (parsed.second) {
      toa_energy_study::print_help(argv[0]);
      return 0;
    }
    return toa_energy_study::run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
