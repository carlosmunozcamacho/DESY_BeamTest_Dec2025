// Reconstruct the recommended crystal-12 3x3 energy from an aligned raw tree.
//
// From the repository root, run for example:
//   root -l -b -q \
//     'macros/reconstruct_aligned_energy.C("outputs/Run411_aligned.root")'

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
#include <stdexcept>
#include <string>
#include <vector>

#include <TCanvas.h>
#include <TError.h>
#include <TFile.h>
#include <TF1.h>
#include <TFitResult.h>
#include <TFitResultPtr.h>
#include <TH1D.h>
#include <TLatex.h>
#include <TTree.h>

namespace {

constexpr int kHardwareChannels = 576;
constexpr int kDetectorChannels = 400;
constexpr int kCrystals = 25;
constexpr int kSamples = 20;
constexpr int kPedestalSamples = 3;
constexpr unsigned int kAdcSaturation = 1023U;
constexpr int kNeighborWindowId = 48;

const std::array<int, 9> kCluster{{6, 7, 8, 11, 12, 13, 16, 17, 18}};

struct Channel {
  int crystal = -1;
  int sipm = -1;
  int hardware = -1;
  bool enabled = false;
  int enabled_in_crystal = 0;
  double missing_channel_correction = 0.0;
  double coefficient = std::numeric_limits<double>::quiet_NaN();
};

struct ReconstructionConfig {
  std::array<Channel, kDetectorChannels> channels{};
  std::array<double, kCrystals> crystal_correction{};
};

struct PeakFit {
  double histogram_low = 0.0;
  double histogram_high = 0.0;
  double fit_low = 0.0;
  double fit_high = 0.0;
  double peak_seed = 0.0;
  double sigma_seed = 0.0;
  double mean = 0.0;
  double sigma = 0.0;
  double mean_error = 0.0;
  double sigma_error = 0.0;
  double chi2 = 0.0;
  int ndf = 0;
  int status = -1;
  int covariance_status = 0;
};

void aligned_energy_error_handler(Int_t level, Bool_t abort,
                                  const char* location,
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

std::map<std::string, std::size_t> make_columns(
    const std::vector<std::string>& header) {
  std::map<std::string, std::size_t> columns;
  for (std::size_t index = 0U; index < header.size(); ++index) {
    columns.emplace(header[index], index);
  }
  return columns;
}

std::size_t column(const std::map<std::string, std::size_t>& columns,
                   const std::string& name,
                   const std::string& path) {
  const auto found = columns.find(name);
  if (found == columns.end()) {
    throw std::runtime_error(path + ": missing CSV column '" + name + "'");
  }
  return found->second;
}

int integer(const std::string& value, const std::string& context) {
  std::size_t used = 0U;
  const int result = std::stoi(value, &used);
  if (used != value.size()) {
    throw std::runtime_error(context + ": invalid integer '" + value + "'");
  }
  return result;
}

double number(const std::string& value, const std::string& context) {
  std::size_t used = 0U;
  const double result = std::stod(value, &used);
  if (used != value.size()) {
    throw std::runtime_error(context + ": invalid number '" + value + "'");
  }
  return result;
}

bool boolean(const std::string& value, const std::string& context) {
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

ReconstructionConfig load_config(const std::string& policy_path,
                                 const std::string& neighbor_path) {
  ReconstructionConfig config;
  config.crystal_correction.fill(
      std::numeric_limits<double>::quiet_NaN());

  std::ifstream policy(policy_path);
  if (!policy) {
    throw std::runtime_error("cannot open channel policy: " + policy_path);
  }
  std::string line;
  if (!std::getline(policy, line)) {
    throw std::runtime_error("empty channel policy: " + policy_path);
  }
  const std::vector<std::string> header = split_csv(line);
  const auto columns = make_columns(header);
  const std::size_t detector_col = column(columns, "detector_channel", policy_path);
  const std::size_t crystal_col = column(columns, "crystal", policy_path);
  const std::size_t sipm_col = column(columns, "sipm", policy_path);
  const std::size_t hardware_col = column(columns, "hardware_channel", policy_path);
  const std::size_t enabled_col = column(columns, "frozen_enabled", policy_path);
  const std::size_t count_col = column(columns, "enabled_in_crystal", policy_path);
  const std::size_t correction_col =
      column(columns, "missing_channel_correction", policy_path);
  const std::size_t coefficient_col =
      column(columns, "reference_s5_s14_coefficient", policy_path);

  std::array<bool, kDetectorChannels> seen{};
  int line_number = 1;
  while (std::getline(policy, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context = policy_path + ":" + std::to_string(line_number);
    if (fields.size() != header.size()) {
      throw std::runtime_error(context + ": wrong number of CSV fields");
    }
    const int detector = integer(fields[detector_col], context);
    if (detector < 0 || detector >= kDetectorChannels || seen[detector]) {
      throw std::runtime_error(context + ": duplicate/invalid detector channel");
    }
    seen[detector] = true;
    Channel& channel_config = config.channels[detector];
    channel_config.crystal = integer(fields[crystal_col], context);
    channel_config.sipm = integer(fields[sipm_col], context);
    channel_config.hardware = integer(fields[hardware_col], context);
    channel_config.enabled = boolean(fields[enabled_col], context);
    channel_config.enabled_in_crystal = integer(fields[count_col], context);
    channel_config.missing_channel_correction =
        number(fields[correction_col], context);
    channel_config.coefficient = number(fields[coefficient_col], context);
    if (channel_config.crystal < 0 || channel_config.crystal >= kCrystals ||
        channel_config.sipm < 0 || channel_config.sipm >= 16 ||
        channel_config.hardware < 0 ||
        channel_config.hardware >= kHardwareChannels) {
      throw std::runtime_error(context + ": mapping value outside its range");
    }
    if (channel_config.enabled &&
        (!(channel_config.coefficient > 0.0) ||
         !std::isfinite(channel_config.coefficient))) {
      throw std::runtime_error(context + ": enabled channel has no coefficient");
    }
    const int crystal = channel_config.crystal;
    const double previous = config.crystal_correction[crystal];
    if (std::isfinite(previous) &&
        std::abs(previous - channel_config.missing_channel_correction) > 1.0e-12) {
      throw std::runtime_error(context + ": inconsistent crystal correction");
    }
    config.crystal_correction[crystal] =
        channel_config.missing_channel_correction;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error(policy_path + ": expected detector channels 0-399");
  }

  std::ifstream neighbor(neighbor_path);
  if (!neighbor) {
    throw std::runtime_error("cannot open neighbor calibration: " + neighbor_path);
  }
  if (!std::getline(neighbor, line)) {
    throw std::runtime_error("empty neighbor calibration: " + neighbor_path);
  }
  const std::vector<std::string> neighbor_header = split_csv(line);
  const auto neighbor_columns = make_columns(neighbor_header);
  const std::size_t window_col =
      column(neighbor_columns, "window_id", neighbor_path);
  const std::size_t start_col = column(neighbor_columns, "start", neighbor_path);
  const std::size_t end_col = column(neighbor_columns, "end", neighbor_path);
  const std::size_t neighbor_detector_col =
      column(neighbor_columns, "detector_channel", neighbor_path);
  const std::size_t valid_col =
      column(neighbor_columns, "fit_valid", neighbor_path);
  const std::size_t neighbor_coefficient_col =
      column(neighbor_columns, "window_coefficient", neighbor_path);

  std::array<bool, kDetectorChannels> neighbor_seen{};
  line_number = 1;
  while (std::getline(neighbor, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context = neighbor_path + ":" + std::to_string(line_number);
    if (fields.size() != neighbor_header.size()) {
      throw std::runtime_error(context + ": wrong number of CSV fields");
    }
    if (integer(fields[window_col], context) != kNeighborWindowId) {
      continue;
    }
    if (integer(fields[start_col], context) != 6 ||
        integer(fields[end_col], context) != 9) {
      throw std::runtime_error(context + ": window 48 is not [6,9]");
    }
    const int detector = integer(fields[neighbor_detector_col], context);
    if (detector < 0 || detector >= kDetectorChannels ||
        neighbor_seen[detector] || !is_neighbor(config.channels[detector].crystal)) {
      throw std::runtime_error(context + ": invalid/duplicate neighbor channel");
    }
    neighbor_seen[detector] = true;
    if (config.channels[detector].enabled) {
      if (!boolean(fields[valid_col], context)) {
        throw std::runtime_error(context + ": enabled neighbor fit is invalid");
      }
      const double coefficient = number(fields[neighbor_coefficient_col], context);
      if (!(coefficient > 0.0) || !std::isfinite(coefficient)) {
        throw std::runtime_error(context + ": invalid neighbor coefficient");
      }
      config.channels[detector].coefficient = coefficient;
    }
  }
  for (int detector = 0; detector < kDetectorChannels; ++detector) {
    const Channel& channel_config = config.channels[detector];
    if (is_neighbor(channel_config.crystal) && !neighbor_seen[detector]) {
      throw std::runtime_error("missing window-48 coefficient for detector " +
                               std::to_string(detector));
    }
  }
  return config;
}

double quantile(std::vector<double> values, const double probability) {
  if (values.empty() || probability < 0.0 || probability > 1.0) {
    throw std::runtime_error("invalid quantile request");
  }
  std::sort(values.begin(), values.end());
  const double position = probability * static_cast<double>(values.size() - 1U);
  const std::size_t lower = static_cast<std::size_t>(std::floor(position));
  const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(lower);
  return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

std::vector<double> smooth_bins(const TH1D& histogram) {
  constexpr double sigma_bins = 2.4;
  const int radius = static_cast<int>(std::ceil(3.0 * sigma_bins));
  std::vector<double> result(static_cast<std::size_t>(histogram.GetNbinsX()));
  for (int bin = 1; bin <= histogram.GetNbinsX(); ++bin) {
    double weighted_sum = 0.0;
    double weight_sum = 0.0;
    for (int offset = -radius; offset <= radius; ++offset) {
      const int source = bin + offset;
      if (source < 1 || source > histogram.GetNbinsX()) {
        continue;
      }
      const double scaled = static_cast<double>(offset) / sigma_bins;
      const double weight = std::exp(-0.5 * scaled * scaled);
      weighted_sum += weight * histogram.GetBinContent(source);
      weight_sum += weight;
    }
    result[static_cast<std::size_t>(bin - 1)] = weighted_sum / weight_sum;
  }
  return result;
}

int rightmost_peak(const std::vector<double>& smoothed) {
  const double maximum = *std::max_element(smoothed.begin(), smoothed.end());
  const double threshold = std::max(5.0, 0.30 * maximum);
  for (int index = static_cast<int>(smoothed.size()) - 2; index > 0; --index) {
    if (smoothed[static_cast<std::size_t>(index)] >= threshold &&
        smoothed[static_cast<std::size_t>(index)] >=
            smoothed[static_cast<std::size_t>(index - 1)] &&
        smoothed[static_cast<std::size_t>(index)] >
            smoothed[static_cast<std::size_t>(index + 1)]) {
      return index + 1;
    }
  }
  return static_cast<int>(
             std::distance(smoothed.begin(),
                           std::max_element(smoothed.begin(), smoothed.end()))) +
         1;
}

PeakFit fit_right_peak(TH1D& histogram, const std::string& function_name) {
  PeakFit result;
  result.histogram_low = histogram.GetXaxis()->GetXmin();
  result.histogram_high = histogram.GetXaxis()->GetXmax();
  const double bin_width = histogram.GetBinWidth(1);
  const std::vector<double> smoothed = smooth_bins(histogram);
  const int peak_bin = rightmost_peak(smoothed);
  result.peak_seed = histogram.GetBinCenter(peak_bin);
  const double crossing_height =
      smoothed[static_cast<std::size_t>(peak_bin - 1)] * std::exp(-0.5);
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
    crossing = histogram.GetBinCenter(bin - 1) + fraction * bin_width;
    break;
  }
  const double span = result.histogram_high - result.histogram_low;
  const double minimum_sigma = 1.5 * bin_width;
  const double maximum_sigma =
      std::min(0.12 * span, 0.25 * std::abs(result.peak_seed));
  result.sigma_seed = std::isfinite(crossing)
                          ? crossing - result.peak_seed
                          : 0.06 * span;
  result.sigma_seed =
      std::max(minimum_sigma, std::min(result.sigma_seed, maximum_sigma));
  result.fit_low =
      std::max(result.histogram_low, result.peak_seed - 2.0 * result.sigma_seed);
  result.fit_high =
      std::min(result.histogram_high, result.peak_seed + 2.0 * result.sigma_seed);

  TF1 fit(function_name.c_str(), "gaus", result.fit_low, result.fit_high);
  double height = 0.0;
  for (int bin = histogram.FindBin(result.fit_low + 0.01 * bin_width);
       bin <= histogram.FindBin(result.fit_high - 0.01 * bin_width); ++bin) {
    height = std::max(height, histogram.GetBinContent(bin));
  }
  fit.SetParameters(height, result.peak_seed, result.sigma_seed);
  fit.SetParLimits(0, 0.0, 10.0 * std::max(1.0, height));
  fit.SetParLimits(1, result.peak_seed - 0.5 * result.sigma_seed,
                  result.peak_seed + 0.5 * result.sigma_seed);
  fit.SetParLimits(2, 0.5 * result.sigma_seed, 1.5 * result.sigma_seed);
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
  if (result.status != 0 || result.covariance_status < 2 ||
      !(result.mean > 0.0) || !(result.sigma > 0.0)) {
    throw std::runtime_error("right-peak Gaussian fit failed");
  }
  return result;
}

std::string pdf_path(std::string output_path) {
  const std::size_t extension = output_path.rfind(".root");
  if (extension != std::string::npos && extension + 5U == output_path.size()) {
    output_path.replace(extension, 5U, ".pdf");
    return output_path;
  }
  return output_path + ".pdf";
}

}  // namespace

void reconstruct_aligned_energy(
    const char* input_file,
    const char* output_file = "aligned_energy.root",
    double beam_energy_gev = 1.0,
    const char* policy_file =
        "outputs/run411_neighbor_window_scan/channel_policy.csv",
    const char* neighbor_calibration_file =
        "outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv",
    const char* tree_name = "events",
    int central_window_start = 5,
    int central_window_end = 14) {
  SetErrorHandler(aligned_energy_error_handler);
  if (input_file == nullptr || std::string(input_file).empty()) {
    throw std::runtime_error("input ROOT file is required");
  }
  if (output_file == nullptr || std::string(output_file).empty()) {
    throw std::runtime_error("output ROOT file is required");
  }
  if (!(beam_energy_gev > 0.0) || !std::isfinite(beam_energy_gev)) {
    throw std::runtime_error("beam energy must be finite and positive");
  }
  if (central_window_start < kPedestalSamples ||
      central_window_end < central_window_start ||
      central_window_end >= kSamples) {
    throw std::runtime_error("invalid central-crystal integration window");
  }

  const ReconstructionConfig config =
      load_config(policy_file, neighbor_calibration_file);
  std::unique_ptr<TFile> input(TFile::Open(input_file, "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error(std::string("cannot open ROOT file: ") + input_file);
  }
  TTree* tree = nullptr;
  input->GetObject(tree_name, tree);
  if (tree == nullptr) {
    throw std::runtime_error(std::string("cannot find tree '") + tree_name + "'");
  }
  for (const char* branch : {"event_number", "num_samples", "adc", "tot",
                             "hamming"}) {
    if (tree->GetBranch(branch) == nullptr) {
      throw std::runtime_error(std::string("missing branch '") + branch + "'");
    }
  }
  std::string good_branch = "good_channel_16i";
  if (tree->GetBranch(good_branch.c_str()) == nullptr) {
    good_branch = "good";
  }
  if (tree->GetBranch(good_branch.c_str()) == nullptr) {
    throw std::runtime_error("missing good-channel branch");
  }

  tree->SetBranchStatus("*", 0);
  for (const std::string& branch : {std::string("event_number"),
                                    std::string("num_samples"),
                                    std::string("adc"), std::string("tot"),
                                    std::string("hamming"), good_branch}) {
    tree->SetBranchStatus(branch.c_str(), 1);
  }
  UInt_t event_number = 0U;
  UInt_t num_samples = 0U;
  std::array<UInt_t, kHardwareChannels * kSamples> adc{};
  std::array<UInt_t, kHardwareChannels * kSamples> tot{};
  std::array<UInt_t, kHardwareChannels * kSamples> hamming{};
  std::array<Bool_t, kHardwareChannels> good{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetBranchAddress("tot", tot.data());
  tree->SetBranchAddress("hamming", hamming.data());
  tree->SetBranchAddress(good_branch.c_str(), good.data());
  tree->SetCacheSize(64LL * 1024LL * 1024LL);

  Long64_t total_entries = tree->GetEntries();
  Long64_t reject_num_samples = 0;
  Long64_t reject_bad_channel = 0;
  Long64_t reject_tot = 0;
  Long64_t reject_hamming = 0;
  Long64_t reject_saturation = 0;
  std::vector<UInt_t> selected_event_number;
  std::vector<double> cluster_signals;
  selected_event_number.reserve(static_cast<std::size_t>(total_entries / 2));
  cluster_signals.reserve(static_cast<std::size_t>(total_entries / 2));

  for (Long64_t entry = 0; entry < total_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read entry " + std::to_string(entry));
    }
    bool bad_num_samples = num_samples < static_cast<UInt_t>(kSamples);
    bool bad_channel = false;
    bool has_tot = false;
    bool has_hamming = false;
    bool saturated = false;
    for (const Channel& channel_config : config.channels) {
      if (!channel_config.enabled) {
        continue;
      }
      const int hardware = channel_config.hardware;
      bad_channel = bad_channel || !good[static_cast<std::size_t>(hardware)];
      const std::size_t offset =
          static_cast<std::size_t>(hardware * kSamples);
      for (int sample = 0; sample < kSamples; ++sample) {
        const std::size_t cell = offset + static_cast<std::size_t>(sample);
        has_tot = has_tot || tot[cell] != 0U;
        has_hamming = has_hamming || hamming[cell] != 0U;
        saturated = saturated || adc[cell] >= kAdcSaturation;
      }
    }
    reject_num_samples += bad_num_samples;
    reject_bad_channel += bad_channel;
    reject_tot += has_tot;
    reject_hamming += has_hamming;
    reject_saturation += saturated;
    if (bad_num_samples || bad_channel || has_tot || has_hamming || saturated) {
      continue;
    }

    std::array<double, kCrystals> crystal_signals{};
    for (const Channel& channel_config : config.channels) {
      if (!channel_config.enabled || !in_cluster(channel_config.crystal)) {
        continue;
      }
      const int first_sample =
          channel_config.crystal == 12 ? central_window_start : 6;
      const int last_sample =
          channel_config.crystal == 12 ? central_window_end : 9;
      const std::size_t offset =
          static_cast<std::size_t>(channel_config.hardware * kSamples);
      double pedestal = 0.0;
      for (int sample = 0; sample < kPedestalSamples; ++sample) {
        pedestal += static_cast<double>(adc[offset + sample]);
      }
      pedestal /= static_cast<double>(kPedestalSamples);
      double integrated = 0.0;
      for (int sample = first_sample; sample <= last_sample; ++sample) {
        integrated += static_cast<double>(adc[offset + sample]) - pedestal;
      }
      crystal_signals[static_cast<std::size_t>(channel_config.crystal)] +=
          channel_config.coefficient * integrated;
    }
    double cluster_signal = 0.0;
    for (const int crystal : kCluster) {
      const double correction = config.crystal_correction[crystal];
      if (!std::isfinite(correction) || !(correction > 0.0)) {
        throw std::runtime_error("invalid missing-channel correction for crystal " +
                                 std::to_string(crystal));
      }
      cluster_signal += correction * crystal_signals[crystal];
    }
    selected_event_number.push_back(event_number);
    cluster_signals.push_back(cluster_signal);
  }
  const int input_error_level = gErrorIgnoreLevel;
  gErrorIgnoreLevel = kFatal;
  tree->ResetBranchAddresses();
  input->Close();
  input.reset();
  gErrorIgnoreLevel = input_error_level;

  if (cluster_signals.size() < 500U) {
    throw std::runtime_error("fewer than 500 quality-selected events");
  }
  double histogram_low = quantile(cluster_signals, 0.001);
  double histogram_high = quantile(cluster_signals, 0.999);
  const double histogram_span = histogram_high - histogram_low;
  histogram_low -= 0.02 * histogram_span;
  histogram_high += 0.02 * histogram_span;
  TH1::AddDirectory(kFALSE);
  TH1D signal_histogram("cluster_signal", "Recommended aligned 3x3 signal",
                        120, histogram_low, histogram_high);
  for (const double signal : cluster_signals) {
    signal_histogram.Fill(signal);
  }
  PeakFit signal_fit =
      fit_right_peak(signal_histogram, "signal_peak_gaussian");
  double gev_per_signal = beam_energy_gev / signal_fit.mean;

  TH1D energy_histogram(
      "energy", "Reconstructed beam energy;Energy [GeV];Events", 120,
      histogram_low * gev_per_signal, histogram_high * gev_per_signal);
  for (const double signal : cluster_signals) {
    energy_histogram.Fill(signal * gev_per_signal);
  }
  PeakFit energy_fit = fit_right_peak(energy_histogram, "energy_peak_gaussian");
  double resolution = energy_fit.sigma / energy_fit.mean;
  double resolution_error =
      resolution *
      std::sqrt(std::pow(energy_fit.sigma_error / energy_fit.sigma, 2) +
                std::pow(energy_fit.mean_error / energy_fit.mean, 2));

  std::unique_ptr<TFile> output(TFile::Open(output_file, "RECREATE"));
  if (!output || output->IsZombie()) {
    throw std::runtime_error(std::string("cannot create ROOT file: ") + output_file);
  }
  output->cd();
  signal_histogram.GetXaxis()->SetTitle("Calibrated 3x3 signal [a.u.]");
  signal_histogram.GetYaxis()->SetTitle("Events");

  TTree reconstructed_events("reconstructed_events",
                             "Quality-selected aligned 3x3 events");
  UInt_t output_event_number = 0U;
  double output_signal = 0.0;
  double output_energy = 0.0;
  reconstructed_events.Branch("event_number", &output_event_number,
                              "event_number/i");
  reconstructed_events.Branch("cluster_signal", &output_signal,
                              "cluster_signal/D");
  reconstructed_events.Branch("energy_gev", &output_energy, "energy_gev/D");
  for (std::size_t index = 0U; index < cluster_signals.size(); ++index) {
    output_event_number = selected_event_number[index];
    output_signal = cluster_signals[index];
    output_energy = output_signal * gev_per_signal;
    reconstructed_events.Fill();
  }
  reconstructed_events.Write();

  TTree summary("summary", "Recommended aligned energy reconstruction");
  Long64_t selected_entries = static_cast<Long64_t>(cluster_signals.size());
  Int_t output_central_window_start = central_window_start;
  Int_t output_central_window_end = central_window_end;
  Int_t output_neighbor_window_start = 6;
  Int_t output_neighbor_window_end = 9;
  double fitted_signal_mean = signal_fit.mean;
  double fitted_signal_sigma = signal_fit.sigma;
  double fitted_energy_mean = energy_fit.mean;
  double fitted_energy_sigma = energy_fit.sigma;
  double signal_fit_low = signal_fit.fit_low;
  double signal_fit_high = signal_fit.fit_high;
  double signal_fit_chi2 = signal_fit.chi2;
  Int_t signal_fit_ndf = signal_fit.ndf;
  Int_t signal_fit_status = signal_fit.status;
  Int_t signal_fit_covariance_status = signal_fit.covariance_status;
  double energy_fit_low = energy_fit.fit_low;
  double energy_fit_high = energy_fit.fit_high;
  double energy_fit_chi2 = energy_fit.chi2;
  Int_t energy_fit_ndf = energy_fit.ndf;
  Int_t energy_fit_status = energy_fit.status;
  Int_t energy_fit_covariance_status = energy_fit.covariance_status;
  summary.Branch("total_entries", &total_entries, "total_entries/L");
  summary.Branch("selected_entries", &selected_entries, "selected_entries/L");
  summary.Branch("central_window_start", &output_central_window_start,
                 "central_window_start/I");
  summary.Branch("central_window_end", &output_central_window_end,
                 "central_window_end/I");
  summary.Branch("neighbor_window_start", &output_neighbor_window_start,
                 "neighbor_window_start/I");
  summary.Branch("neighbor_window_end", &output_neighbor_window_end,
                 "neighbor_window_end/I");
  summary.Branch("reject_num_samples", &reject_num_samples,
                 "reject_num_samples/L");
  summary.Branch("reject_bad_channel", &reject_bad_channel,
                 "reject_bad_channel/L");
  summary.Branch("reject_tot", &reject_tot, "reject_tot/L");
  summary.Branch("reject_hamming", &reject_hamming, "reject_hamming/L");
  summary.Branch("reject_saturation", &reject_saturation,
                 "reject_saturation/L");
  summary.Branch("fitted_signal_mean", &fitted_signal_mean,
                 "fitted_signal_mean/D");
  summary.Branch("fitted_signal_sigma", &fitted_signal_sigma,
                 "fitted_signal_sigma/D");
  summary.Branch("signal_fit_low", &signal_fit_low, "signal_fit_low/D");
  summary.Branch("signal_fit_high", &signal_fit_high, "signal_fit_high/D");
  summary.Branch("signal_fit_chi2", &signal_fit_chi2,
                 "signal_fit_chi2/D");
  summary.Branch("signal_fit_ndf", &signal_fit_ndf, "signal_fit_ndf/I");
  summary.Branch("signal_fit_status", &signal_fit_status,
                 "signal_fit_status/I");
  summary.Branch("signal_fit_covariance_status",
                 &signal_fit_covariance_status,
                 "signal_fit_covariance_status/I");
  summary.Branch("gev_per_signal", &gev_per_signal, "gev_per_signal/D");
  summary.Branch("fitted_energy_mean", &fitted_energy_mean,
                 "fitted_energy_mean/D");
  summary.Branch("fitted_energy_sigma", &fitted_energy_sigma,
                 "fitted_energy_sigma/D");
  summary.Branch("energy_fit_low", &energy_fit_low, "energy_fit_low/D");
  summary.Branch("energy_fit_high", &energy_fit_high, "energy_fit_high/D");
  summary.Branch("energy_fit_chi2", &energy_fit_chi2,
                 "energy_fit_chi2/D");
  summary.Branch("energy_fit_ndf", &energy_fit_ndf, "energy_fit_ndf/I");
  summary.Branch("energy_fit_status", &energy_fit_status,
                 "energy_fit_status/I");
  summary.Branch("energy_fit_covariance_status",
                 &energy_fit_covariance_status,
                 "energy_fit_covariance_status/I");
  summary.Branch("resolution", &resolution, "resolution/D");
  summary.Branch("resolution_error", &resolution_error,
                 "resolution_error/D");
  summary.Fill();
  summary.Write();

  TCanvas canvas("energy_canvas", "Recommended aligned reconstruction", 1200,
                 520);
  canvas.Divide(2, 1);
  canvas.cd(1);
  signal_histogram.SetStats(kFALSE);
  signal_histogram.Draw();
  TF1* signal_function =
      signal_histogram.GetFunction("signal_peak_gaussian");
  if (signal_function != nullptr) {
    signal_function->SetBit(TF1::kNotDraw, kFALSE);
    signal_function->SetLineColor(kRed + 1);
    signal_function->SetLineWidth(2);
    signal_function->Draw("same");
  }
  canvas.cd(2);
  energy_histogram.SetStats(kFALSE);
  energy_histogram.Draw();
  TF1* energy_function = energy_histogram.GetFunction("energy_peak_gaussian");
  if (energy_function != nullptr) {
    energy_function->SetBit(TF1::kNotDraw, kFALSE);
    energy_function->SetLineColor(kRed + 1);
    energy_function->SetLineWidth(2);
    energy_function->Draw("same");
  }
  TLatex label;
  label.SetNDC();
  label.SetTextSize(0.040);
  label.DrawLatex(0.55, 0.84,
                  Form("#mu = %.4f GeV", energy_fit.mean));
  label.DrawLatex(0.55, 0.78,
                  Form("#sigma/#mu = %.3f %%", 100.0 * resolution));
  label.SetTextSize(0.032);
  label.DrawLatex(0.55, 0.72,
                  Form("core fit: %.3f < E < %.3f GeV",
                       energy_fit.fit_low, energy_fit.fit_high));
  label.DrawLatex(0.55, 0.67,
                  Form("#chi^{2}/ndf = %.2f", energy_fit.chi2 /
                                                   energy_fit.ndf));
  signal_histogram.Write();
  energy_histogram.Write();
  canvas.Write();
  canvas.SaveAs(pdf_path(output_file).c_str());
  const int output_error_level = gErrorIgnoreLevel;
  gErrorIgnoreLevel = kFatal;
  output->Close();
  output.reset();
  gErrorIgnoreLevel = output_error_level;

  std::cout << std::fixed << std::setprecision(6)
            << "Aligned entries: " << total_entries << '\n'
            << "Quality-selected entries: " << cluster_signals.size() << '\n'
            << "Central/neighbor windows: [" << central_window_start << ','
            << central_window_end << "] / [6,9]\n"
            << "Signal peak mean/sigma: " << signal_fit.mean << " / "
            << signal_fit.sigma << '\n'
            << "Absolute scale: " << gev_per_signal << " GeV per signal unit\n"
            << "Energy peak mean/sigma: " << energy_fit.mean << " / "
            << energy_fit.sigma << " GeV\n"
            << "Gaussian fit status/covariance, chi2/ndf: "
            << energy_fit.status << " / " << energy_fit.covariance_status
            << ", " << energy_fit.chi2 << " / " << energy_fit.ndf << '\n'
            << "Resolution sigma/mean: " << 100.0 * resolution << " +/- "
            << 100.0 * resolution_error << " %\n"
            << "Wrote " << output_file << " and " << pdf_path(output_file)
            << std::endl;
}
