/**
 * @file fit_common_mode_variants.cpp
 * @brief Fit Run 411 energy after applying frozen common-mode variants.
 *
 * The Python training stage writes event-by-event candidate corrections.
 * This program combines them with the unmodified baseline signal, derives the
 * absolute scale from the established Run 411 reference ROOT file, performs
 * the same Gaussian-core fits for every variant, and writes ROOT/PDF/CSV
 * comparisons plus a paired block bootstrap.  It is an isolated electronics
 * study and never overwrites the nominal reconstruction.
 *
 * Build and inspect usage from the repository root:
 *   make build/fit_run411_common_mode
 *   ./build/fit_run411_common_mode --help
 * The normal end-to-end entry point is studies/run411_common_mode/run.sh.
 */
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <TCanvas.h>
#include <TError.h>
#include <TFile.h>
#include <TF1.h>
#include <TFitResult.h>
#include <TFitResultPtr.h>
#include <TGraphErrors.h>
#include <TH1D.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TLine.h>
#include <TStyle.h>
#include <TTree.h>

namespace {

struct Options {
  std::string signals;
  std::string reference;
  std::string output;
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

struct VariantResult {
  std::string name;
  std::vector<double> signal;
  PeakFit signal_fit;
  PeakFit energy_fit;
  PeakFit fixed_fit;
  double gev_per_signal = 0.0;
  double resolution = 0.0;
  double resolution_error = 0.0;
  double fixed_resolution = 0.0;
  double fixed_resolution_error = 0.0;
  double peak_on_baseline_scale = 0.0;
  std::unique_ptr<TH1D> signal_histogram;
  std::unique_ptr<TH1D> energy_histogram;
  std::unique_ptr<TH1D> common_histogram;
};

void filtered_root_error_handler(Int_t level, Bool_t abort,
                                 const char* location, const char* message) {
  const std::string where = location == nullptr ? "" : location;
  if (where == "TList::Clear" || where == "THashList::Delete") {
    return;
  }
  DefaultErrorHandler(level, abort, location, message);
}

std::string trim(const std::string& value) {
  const std::size_t first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const std::size_t last = value.find_last_not_of(" \t\r\n");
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

std::string require_value(const int argc, char** argv, int& index) {
  if (index + 1 >= argc) {
    throw std::runtime_error(std::string("missing value after ") + argv[index]);
  }
  return argv[++index];
}

std::pair<Options, bool> parse_options(const int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--signals") {
      options.signals = require_value(argc, argv, index);
    } else if (argument == "--reference") {
      options.reference = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (!help &&
      (options.signals.empty() || options.reference.empty() ||
       options.output.empty())) {
    throw std::runtime_error("--signals, --reference and --output are required");
  }
  return {options, help};
}

void print_help(const char* program) {
  std::cout << "Usage: " << program
            << " --signals run411_signals.csv"
               " --reference recommended_3x3_energy.root"
               " --output DIR\n";
}

double number(const std::string& value, const std::string& context) {
  std::size_t used = 0U;
  const double result = std::stod(value, &used);
  if (used != value.size() || !std::isfinite(result)) {
    throw std::runtime_error(context + ": invalid number '" + value + "'");
  }
  return result;
}

std::uint32_t unsigned_integer(const std::string& value,
                               const std::string& context) {
  std::size_t used = 0U;
  const unsigned long result = std::stoul(value, &used);
  if (used != value.size() ||
      result > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error(context + ": invalid event number '" + value + "'");
  }
  return static_cast<std::uint32_t>(result);
}

std::string safe_name(std::string value) {
  for (char& character : value) {
    if (!std::isalnum(static_cast<unsigned char>(character))) {
      character = '_';
    }
  }
  return value;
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
    throw std::runtime_error(function_name + ": right-peak Gaussian fit failed");
  }
  return result;
}

PeakFit fit_fixed(TH1D& histogram, const std::string& function_name,
                  const double low, const double high) {
  PeakFit result;
  result.histogram_low = histogram.GetXaxis()->GetXmin();
  result.histogram_high = histogram.GetXaxis()->GetXmax();
  result.fit_low = low;
  result.fit_high = high;
  const int maximum_bin = histogram.GetMaximumBin();
  result.peak_seed = histogram.GetBinCenter(maximum_bin);
  result.sigma_seed = 0.04;
  TF1 fit(function_name.c_str(), "gaus", low, high);
  fit.SetParameters(histogram.GetBinContent(maximum_bin), result.peak_seed,
                    result.sigma_seed);
  fit.SetParLimits(0, 0.0, 10.0 * histogram.GetMaximum());
  fit.SetParLimits(1, 0.88, 1.12);
  fit.SetParLimits(2, 0.015, 0.10);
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
    throw std::runtime_error(function_name + ": fixed Gaussian fit failed");
  }
  return result;
}

bool fit_bootstrap(TH1D& histogram, const PeakFit& nominal,
                   const std::string& function_name, PeakFit& result) {
  result.histogram_low = histogram.GetXaxis()->GetXmin();
  result.histogram_high = histogram.GetXaxis()->GetXmax();
  result.fit_low = nominal.fit_low;
  result.fit_high = nominal.fit_high;
  result.peak_seed = nominal.mean;
  result.sigma_seed = nominal.sigma;
  TF1 fit(function_name.c_str(), "gaus", nominal.fit_low, nominal.fit_high);
  fit.SetParameters(histogram.GetMaximum(), nominal.mean, nominal.sigma);
  fit.SetParLimits(0, 0.0, 10.0 * std::max(1.0, histogram.GetMaximum()));
  fit.SetParLimits(1, nominal.mean - 0.5 * nominal.sigma,
                  nominal.mean + 0.5 * nominal.sigma);
  fit.SetParLimits(2, 0.5 * nominal.sigma, 1.5 * nominal.sigma);
  const TFitResultPtr fit_result = histogram.Fit(&fit, "LBQ0SNR");
  result.status = fit_result.Get() == nullptr ? -1 : static_cast<int>(fit_result);
  result.covariance_status =
      fit_result.Get() == nullptr ? 0 : fit_result->CovMatrixStatus();
  result.mean = fit.GetParameter(1);
  result.sigma = std::abs(fit.GetParameter(2));
  result.mean_error = fit.GetParError(1);
  result.sigma_error = fit.GetParError(2);
  result.chi2 = fit.GetChisquare();
  result.ndf = fit.GetNDF();
  return result.status == 0 && result.covariance_status >= 2 &&
         result.mean > 0.0 && result.sigma > 0.0;
}

std::pair<double, double> resolution(const PeakFit& fit) {
  const double value = fit.sigma / fit.mean;
  const double error =
      value * std::sqrt(std::pow(fit.sigma_error / fit.sigma, 2) +
                        std::pow(fit.mean_error / fit.mean, 2));
  return {value, error};
}

void read_signals(const std::string& path,
                  std::vector<std::uint32_t>& events,
                  std::vector<VariantResult>& variants) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open signal CSV: " + path);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty signal CSV: " + path);
  }
  const std::vector<std::string> header = split_csv(line);
  if (header.size() < 2U || header.front() != "event_number") {
    throw std::runtime_error(path + ": unexpected header");
  }
  for (std::size_t column = 1U; column < header.size(); ++column) {
    VariantResult result;
    result.name = header[column];
    variants.push_back(std::move(result));
  }
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context = path + ":" + std::to_string(line_number);
    if (fields.size() != header.size()) {
      throw std::runtime_error(context + ": wrong number of fields");
    }
    events.push_back(unsigned_integer(fields[0], context));
    for (std::size_t column = 1U; column < fields.size(); ++column) {
      variants[column - 1U].signal.push_back(
          number(fields[column], context));
    }
  }
  if (events.empty()) {
    throw std::runtime_error(path + ": no events");
  }
}

double reference_closure(const std::string& path,
                         const std::vector<std::uint32_t>& events,
                         const std::vector<double>& baseline) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open reference ROOT file: " + path);
  }
  TTree* tree = nullptr;
  input->GetObject("reconstructed_events", tree);
  if (tree == nullptr) {
    throw std::runtime_error(path + ": missing reconstructed_events tree");
  }
  UInt_t event_number = 0U;
  double cluster_signal = 0.0;
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("cluster_signal", &cluster_signal);
  if (static_cast<std::size_t>(tree->GetEntries()) != events.size()) {
    throw std::runtime_error("reference event count differs from signal CSV");
  }
  double maximum = 0.0;
  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    tree->GetEntry(entry);
    if (event_number != events[static_cast<std::size_t>(entry)]) {
      throw std::runtime_error("reference event ordering differs at entry " +
                               std::to_string(entry));
    }
    maximum =
        std::max(maximum, std::abs(cluster_signal -
                                  baseline[static_cast<std::size_t>(entry)]));
  }
  tree->ResetBranchAddresses();
  return maximum;
}

std::string label(const std::string& name) {
  static const std::map<std::string, std::string> labels{
      {"baseline", "No correction"},
      {"strict_block_mean", "Strict block premean"},
      {"strict_half_time", "Strict half-ASIC basis"},
      {"strict_block_time", "Strict block Wiener"},
      {"strict_block_direct_alternate", "Strict direct+alternate"},
      {"strict_channel_presamples", "Strict channel presamples"},
      {"experimental_unused_integrals", "Unused-input integrals"},
      {"experimental_unused_waveform", "Unused-input waveform"},
      {"experimental_unused_mean_waveform", "Unused-input mean waveform"},
      {"experimental_outer_same_time", "Outer mapped same-time"},
      {"experimental_strict_plus_unused", "Strict + unused"},
      {"shuffled_primary_control", "Shuffled correction"},
      {"one_event_shift_primary_control", "One-event-shift correction"}};
  const auto found = labels.find(name);
  return found == labels.end() ? name : found->second;
}

int run(const Options& options) {
  gStyle->SetOptStat(0);
  TH1::AddDirectory(kFALSE);
  std::vector<std::uint32_t> events;
  std::vector<VariantResult> variants;
  read_signals(options.signals, events, variants);
  if (variants.empty() || variants.front().name != "baseline") {
    throw std::runtime_error("the first signal variant must be baseline");
  }
  const double closure =
      reference_closure(options.reference, events, variants.front().signal);
  if (closure > 1.0e-6) {
    throw std::runtime_error("baseline does not close against reference ROOT: " +
                             std::to_string(closure));
  }

  const std::vector<double>& baseline_signal = variants.front().signal;
  double baseline_low = quantile(baseline_signal, 0.001);
  double baseline_high = quantile(baseline_signal, 0.999);
  const double baseline_span = baseline_high - baseline_low;
  baseline_low -= 0.02 * baseline_span;
  baseline_high += 0.02 * baseline_span;

  for (VariantResult& variant : variants) {
    double low = quantile(variant.signal, 0.001);
    double high = quantile(variant.signal, 0.999);
    const double span = high - low;
    low -= 0.02 * span;
    high += 0.02 * span;
    const std::string safe = safe_name(variant.name);
    variant.signal_histogram = std::make_unique<TH1D>(
        ("signal_" + safe).c_str(), label(variant.name).c_str(), 120, low, high);
    for (const double value : variant.signal) {
      variant.signal_histogram->Fill(value);
    }
    variant.signal_fit =
        fit_right_peak(*variant.signal_histogram, "fit_signal_" + safe);
    variant.gev_per_signal = 1.0 / variant.signal_fit.mean;

    variant.energy_histogram = std::make_unique<TH1D>(
        ("energy_" + safe).c_str(),
        (label(variant.name) + ";Energy [GeV];Events").c_str(), 120,
        low * variant.gev_per_signal, high * variant.gev_per_signal);
    for (const double value : variant.signal) {
      variant.energy_histogram->Fill(value * variant.gev_per_signal);
    }
    variant.energy_fit =
        fit_right_peak(*variant.energy_histogram, "fit_energy_" + safe);
    const auto independent = resolution(variant.energy_fit);
    variant.resolution = independent.first;
    variant.resolution_error = independent.second;
  }

  const double baseline_scale = variants.front().gev_per_signal;
  const double fixed_low = variants.front().energy_fit.fit_low;
  const double fixed_high = variants.front().energy_fit.fit_high;
  for (VariantResult& variant : variants) {
    variant.common_histogram = std::make_unique<TH1D>(
        ("common_" + safe_name(variant.name)).c_str(),
        (label(variant.name) + ";Energy on baseline scale [GeV];Events").c_str(),
        120, baseline_low * baseline_scale, baseline_high * baseline_scale);
    for (const double value : variant.signal) {
      variant.common_histogram->Fill(value * baseline_scale);
    }
    variant.fixed_fit =
        fit_fixed(*variant.common_histogram,
                  "fit_fixed_" + safe_name(variant.name), fixed_low, fixed_high);
    const auto fixed = resolution(variant.fixed_fit);
    variant.fixed_resolution = fixed.first;
    variant.fixed_resolution_error = fixed.second;
    variant.peak_on_baseline_scale = variant.fixed_fit.mean;
  }

  const std::string csv_path = options.output + "/run411_fit_results.csv";
  std::ofstream csv(csv_path);
  csv << "variant,label,entries,gev_per_signal,independent_fit_mean,"
         "independent_fit_sigma,independent_resolution_percent,"
         "independent_resolution_error_percent,independent_fit_low,"
         "independent_fit_high,independent_chi2,independent_ndf,"
         "independent_status,independent_covariance_status,"
         "fixed_fit_mean_on_baseline_scale,fixed_fit_sigma,"
         "fixed_resolution_percent,fixed_resolution_error_percent,"
         "fixed_fit_low,fixed_fit_high,fixed_chi2,fixed_ndf,fixed_status,"
         "fixed_covariance_status\n";
  csv << std::setprecision(12);
  for (const VariantResult& variant : variants) {
    csv << variant.name << ',' << label(variant.name) << ','
        << variant.signal.size() << ',' << variant.gev_per_signal << ','
        << variant.energy_fit.mean << ',' << variant.energy_fit.sigma << ','
        << 100.0 * variant.resolution << ','
        << 100.0 * variant.resolution_error << ','
        << variant.energy_fit.fit_low << ',' << variant.energy_fit.fit_high
        << ',' << variant.energy_fit.chi2 << ',' << variant.energy_fit.ndf << ','
        << variant.energy_fit.status << ','
        << variant.energy_fit.covariance_status << ','
        << variant.fixed_fit.mean << ',' << variant.fixed_fit.sigma << ','
        << 100.0 * variant.fixed_resolution << ','
        << 100.0 * variant.fixed_resolution_error << ','
        << variant.fixed_fit.fit_low << ',' << variant.fixed_fit.fit_high << ','
        << variant.fixed_fit.chi2 << ',' << variant.fixed_fit.ndf << ','
        << variant.fixed_fit.status << ','
        << variant.fixed_fit.covariance_status << '\n';
  }

  std::unique_ptr<TFile> output(
      TFile::Open((options.output + "/run411_common_mode.root").c_str(),
                  "RECREATE"));
  if (!output || output->IsZombie()) {
    throw std::runtime_error("cannot create ROOT output");
  }
  for (VariantResult& variant : variants) {
    variant.signal_histogram->Write();
    variant.energy_histogram->Write();
    variant.common_histogram->Write();
  }

  const auto primary_found =
      std::find_if(variants.begin(), variants.end(),
                   [](const VariantResult& variant) {
                     return variant.name == "strict_block_time";
                   });
  if (primary_found == variants.end()) {
    throw std::runtime_error("missing strict_block_time signal");
  }
  const VariantResult& baseline = variants.front();
  const VariantResult& primary = *primary_found;

  constexpr int kBootstrapReplicas = 500;
  std::mt19937 generator(411430U);
  std::uniform_int_distribution<std::size_t> draw(
      0U, baseline.signal.size() - 1U);
  std::vector<double> bootstrap_baseline;
  std::vector<double> bootstrap_primary;
  std::vector<double> bootstrap_delta;
  bootstrap_baseline.reserve(kBootstrapReplicas);
  bootstrap_primary.reserve(kBootstrapReplicas);
  bootstrap_delta.reserve(kBootstrapReplicas);
  for (int replica = 0; replica < kBootstrapReplicas; ++replica) {
    TH1D baseline_bootstrap(
        ("bootstrap_baseline_" + std::to_string(replica)).c_str(), "", 120,
        baseline.energy_histogram->GetXaxis()->GetXmin(),
        baseline.energy_histogram->GetXaxis()->GetXmax());
    TH1D primary_bootstrap(
        ("bootstrap_primary_" + std::to_string(replica)).c_str(), "", 120,
        primary.energy_histogram->GetXaxis()->GetXmin(),
        primary.energy_histogram->GetXaxis()->GetXmax());
    for (std::size_t event = 0U; event < baseline.signal.size(); ++event) {
      const std::size_t sampled = draw(generator);
      baseline_bootstrap.Fill(baseline.signal[sampled] *
                              baseline.gev_per_signal);
      primary_bootstrap.Fill(primary.signal[sampled] * primary.gev_per_signal);
    }
    PeakFit baseline_fit;
    PeakFit primary_fit;
    if (!fit_bootstrap(
            baseline_bootstrap, baseline.energy_fit,
            "bootstrap_fit_baseline_" + std::to_string(replica),
            baseline_fit) ||
        !fit_bootstrap(primary_bootstrap, primary.energy_fit,
                       "bootstrap_fit_primary_" + std::to_string(replica),
                       primary_fit)) {
      continue;
    }
    const double baseline_resolution = baseline_fit.sigma / baseline_fit.mean;
    const double primary_resolution = primary_fit.sigma / primary_fit.mean;
    bootstrap_baseline.push_back(100.0 * baseline_resolution);
    bootstrap_primary.push_back(100.0 * primary_resolution);
    bootstrap_delta.push_back(
        100.0 * (primary_resolution - baseline_resolution));
  }
  if (bootstrap_delta.size() < 0.95 * kBootstrapReplicas) {
    throw std::runtime_error("too many paired bootstrap fits failed");
  }
  const double observed_delta =
      100.0 * (primary.resolution - baseline.resolution);
  const double bootstrap_mean =
      std::accumulate(bootstrap_delta.begin(), bootstrap_delta.end(), 0.0) /
      static_cast<double>(bootstrap_delta.size());
  double bootstrap_variance = 0.0;
  for (const double value : bootstrap_delta) {
    bootstrap_variance += std::pow(value - bootstrap_mean, 2);
  }
  const double bootstrap_error =
      std::sqrt(bootstrap_variance /
                static_cast<double>(bootstrap_delta.size() - 1U));
  const double bootstrap_low = quantile(bootstrap_delta, 0.16);
  const double bootstrap_high = quantile(bootstrap_delta, 0.84);

  std::ofstream bootstrap_csv(options.output +
                              "/paired_gaussian_bootstrap.csv");
  bootstrap_csv << "replica,baseline_resolution_percent,"
                   "primary_resolution_percent,delta_percentage_points\n";
  bootstrap_csv << std::setprecision(12);
  for (std::size_t replica = 0U; replica < bootstrap_delta.size(); ++replica) {
    bootstrap_csv << replica << ',' << bootstrap_baseline[replica] << ','
                  << bootstrap_primary[replica] << ','
                  << bootstrap_delta[replica] << '\n';
  }
  std::ofstream bootstrap_summary(
      options.output + "/paired_gaussian_bootstrap_summary.csv");
  bootstrap_summary
      << "replicas,observed_delta_percentage_points,bootstrap_mean_delta,"
         "bootstrap_standard_error,bootstrap_q16,bootstrap_q84\n"
      << bootstrap_delta.size() << ',' << std::setprecision(12)
      << observed_delta << ',' << bootstrap_mean << ',' << bootstrap_error
      << ',' << bootstrap_low << ',' << bootstrap_high << '\n';

  const double bootstrap_plot_low = quantile(bootstrap_delta, 0.001);
  const double bootstrap_plot_high = quantile(bootstrap_delta, 0.999);
  TH1D bootstrap_histogram(
      "paired_bootstrap_delta",
      "Paired Run 411 bootstrap;Corrected - baseline resolution "
      "[percentage points];Replicas",
      70, bootstrap_plot_low, bootstrap_plot_high);
  for (const double value : bootstrap_delta) {
    bootstrap_histogram.Fill(value);
  }
  TCanvas bootstrap_canvas("bootstrap_canvas", "Paired bootstrap", 850, 620);
  bootstrap_histogram.SetLineColor(kBlue + 1);
  bootstrap_histogram.SetLineWidth(2);
  bootstrap_histogram.Draw("hist");
  TLine observed_line(observed_delta, 0.0, observed_delta,
                      1.05 * bootstrap_histogram.GetMaximum());
  observed_line.SetLineColor(kRed + 1);
  observed_line.SetLineWidth(2);
  observed_line.Draw();
  TLatex bootstrap_text;
  bootstrap_text.SetNDC();
  bootstrap_text.SetTextSize(0.038);
  bootstrap_text.DrawLatex(
      0.54, 0.84,
      Form("#DeltaR = %.4f #pm %.4f pp", observed_delta, bootstrap_error));
  bootstrap_text.DrawLatex(
      0.54, 0.78,
      Form("bootstrap 16--84%%: [%.4f, %.4f]", bootstrap_low,
           bootstrap_high));
  bootstrap_canvas.SaveAs(
      (options.output + "/plots/run411_paired_gaussian_bootstrap.png").c_str());
  bootstrap_canvas.SaveAs(
      (options.output + "/plots/run411_paired_gaussian_bootstrap.pdf").c_str());

  TCanvas comparison("comparison", "Run 411 common mode", 1250, 560);
  comparison.Divide(2, 1);
  const std::array<const VariantResult*, 2> selected{{&baseline, &primary}};
  for (int pad = 0; pad < 2; ++pad) {
    comparison.cd(pad + 1);
    const VariantResult& variant = *selected[static_cast<std::size_t>(pad)];
    variant.energy_histogram->SetLineColor(pad == 0 ? kBlack : kBlue + 1);
    variant.energy_histogram->SetLineWidth(2);
    variant.energy_histogram->Draw("hist");
    TF1* fit = variant.energy_histogram->GetFunction(
        ("fit_energy_" + safe_name(variant.name)).c_str());
    if (fit != nullptr) {
      fit->SetBit(TF1::kNotDraw, kFALSE);
      fit->SetLineColor(kRed + 1);
      fit->SetLineWidth(2);
      fit->Draw("same");
    }
    TLatex text;
    text.SetNDC();
    text.SetTextSize(0.042);
    text.DrawLatex(0.55, 0.84, label(variant.name).c_str());
    text.DrawLatex(
        0.55, 0.77,
        Form("#sigma/#mu = %.4f #pm %.4f%%",
             100.0 * variant.resolution, 100.0 * variant.resolution_error));
    text.SetTextSize(0.032);
    text.DrawLatex(
        0.55, 0.71,
        Form("#chi^{2}/ndf = %.1f/%d", variant.energy_fit.chi2,
             variant.energy_fit.ndf));
  }
  comparison.SaveAs(
      (options.output + "/plots/run411_energy_baseline_vs_common_mode.png")
          .c_str());
  comparison.SaveAs(
      (options.output + "/plots/run411_energy_baseline_vs_common_mode.pdf")
          .c_str());
  comparison.Write();

  const std::vector<std::string> plot_names{
      "baseline",
      "strict_block_mean",
      "strict_half_time",
      "strict_block_time",
      "strict_block_direct_alternate",
      "strict_channel_presamples",
      "experimental_unused_integrals",
      "experimental_unused_waveform",
      "experimental_unused_mean_waveform",
      "experimental_outer_same_time",
      "experimental_strict_plus_unused",
      "shuffled_primary_control",
      "one_event_shift_primary_control"};
  std::vector<const VariantResult*> plotted;
  for (const std::string& name : plot_names) {
    const auto found =
        std::find_if(variants.begin(), variants.end(),
                     [&name](const VariantResult& variant) {
                       return variant.name == name;
                     });
    if (found != variants.end()) {
      plotted.push_back(&*found);
    }
  }

  TCanvas report("report", "Run 411 common-mode report", 1300, 850);
  const std::string report_path =
      options.output + "/run411_common_mode_report.pdf";
  report.Print((report_path + "[").c_str());
  for (std::size_t page = 0U; page * 6U < plotted.size(); ++page) {
    report.Clear();
    report.Divide(3, 2);
    for (std::size_t slot = 0U; slot < 6U; ++slot) {
      const std::size_t index = page * 6U + slot;
      if (index >= plotted.size()) {
        break;
      }
      report.cd(static_cast<int>(slot + 1U));
      const VariantResult& variant = *plotted[index];
      variant.energy_histogram->Draw("hist");
      TF1* fit = variant.energy_histogram->GetFunction(
          ("fit_energy_" + safe_name(variant.name)).c_str());
      if (fit != nullptr) {
        fit->SetBit(TF1::kNotDraw, kFALSE);
        fit->SetLineColor(kRed + 1);
        fit->SetLineWidth(2);
        fit->Draw("same");
      }
      TLatex text;
      text.SetNDC();
      text.SetTextSize(0.037);
      text.DrawLatex(
          0.48, 0.84,
          Form("R = %.4f #pm %.4f%%", 100.0 * variant.resolution,
               100.0 * variant.resolution_error));
      text.SetTextSize(0.030);
      text.DrawLatex(
          0.48, 0.77,
          Form("#chi^{2}/ndf = %.1f/%d", variant.energy_fit.chi2,
               variant.energy_fit.ndf));
    }
    report.Print(report_path.c_str());
  }

  report.Clear();
  const int points = static_cast<int>(plotted.size());
  TGraphErrors graph(points);
  graph.SetTitle(
      "Run 411 exact right-peak Gaussian fits;;#sigma/#mu [%]");
  graph.SetMarkerStyle(20);
  graph.SetMarkerSize(1.1);
  graph.SetMarkerColor(kBlue + 1);
  for (int index = 0; index < points; ++index) {
    graph.SetPoint(index, index, 100.0 * plotted[index]->resolution);
    graph.SetPointError(index, 0.0, 100.0 * plotted[index]->resolution_error);
  }
  graph.Draw("AP");
  graph.GetXaxis()->SetLimits(-0.8, points - 0.2);
  double minimum_resolution = std::numeric_limits<double>::infinity();
  double maximum_resolution = 0.0;
  for (const VariantResult* variant : plotted) {
    minimum_resolution = std::min(minimum_resolution, variant->resolution);
    maximum_resolution = std::max(maximum_resolution, variant->resolution);
  }
  graph.GetYaxis()->SetRangeUser(
      0.995 * minimum_resolution * 100.0,
      1.005 * maximum_resolution * 100.0);
  TLatex axis_label;
  axis_label.SetTextAlign(32);
  axis_label.SetTextSize(0.025);
  for (int index = 0; index < points; ++index) {
    axis_label.DrawLatex(index + 0.15, graph.GetYaxis()->GetXmin(),
                         label(plotted[index]->name).c_str());
  }
  report.Print(report_path.c_str());
  report.Print((report_path + "]").c_str());

  TCanvas resolution_canvas("resolution_canvas", "Resolution comparison", 1450,
                            850);
  resolution_canvas.SetBottomMargin(0.42);
  graph.Draw("AP");
  graph.GetXaxis()->SetLabelSize(0.0);
  graph.GetYaxis()->SetTitleOffset(1.1);
  const double label_y = graph.GetYaxis()->GetXmin() -
                         0.015 * (graph.GetYaxis()->GetXmax() -
                                  graph.GetYaxis()->GetXmin());
  TLatex labels;
  labels.SetTextAngle(42.0);
  labels.SetTextAlign(32);
  labels.SetTextSize(0.022);
  for (int index = 0; index < points; ++index) {
    labels.DrawLatex(index, label_y, label(plotted[index]->name).c_str());
  }
  resolution_canvas.SaveAs(
      (options.output + "/plots/run411_resolution_comparison.png").c_str());
  resolution_canvas.SaveAs(
      (options.output + "/plots/run411_resolution_comparison.pdf").c_str());
  resolution_canvas.Write();

  output->Write();
  output->Close();
  std::cout << std::fixed << std::setprecision(6)
            << "Reference closure max |delta signal|: " << closure << '\n'
            << "Baseline resolution: " << 100.0 * baseline.resolution << " +/- "
            << 100.0 * baseline.resolution_error << "%\n"
            << "Strict block correction: " << 100.0 * primary.resolution
            << " +/- " << 100.0 * primary.resolution_error << "%\n"
            << "Paired delta: " << observed_delta << " +/- "
            << bootstrap_error << " percentage points\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto parsed = parse_options(argc, argv);
    if (parsed.second) {
      print_help(argv[0]);
      return 0;
    }
    SetErrorHandler(filtered_root_error_handler);
    return run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
