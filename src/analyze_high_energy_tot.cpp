/*
 * December 2025 dense ADC/ToT calibration and hybrid reconstruction.
 *
 * This is the recovered source that produced the frozen July 2026 December
 * products.  It reads timestamp-aligned runs, learns the central-crystal ToT
 * response from runs marked calibrate_tot=true, and writes the hybrid event
 * tree consumed by the frozen cluster-response correction.  The program
 * recomputes the calibration; it does not load the exported reference CSVs.
 *
 * Nominal reconstruction:
 *   - pedestal = mean of ADC samples 0--2;
 *   - central crystal 12 ADC window = [5,14];
 *   - eight 3x3 neighbours use their independently calibrated [6,9] window;
 *   - exactly one non-zero ToT word supersedes ADC for that channel;
 *   - multiple ToT words, a neighbour ToT, Hamming errors, or saturated ADC
 *     without ToT invalidate the corresponding event reconstruction;
 *   - ToT code 4088 is retained and flagged here; the final strict selection
 *     vetoes it and requires all 16 central channels to have ToT.
 *
 * A deterministic SplitMix64 hash of aligned trigger_id provides disjoint
 * training and validation halves.  Only the training half of runs marked for
 * calibration builds the dense curves; downstream plots quote held-out
 * validation events.  Alternative linear, phase-aware, eventwise, covariance,
 * and leave-one-energy-out branches are diagnostics, not separate baselines.
 *
 * Build and usage (from the repository root):
 *   make build/analyze_high_energy_tot
 *   ./build/analyze_high_energy_tot --help
 *   ./run_high_energy_tot_analysis.sh --help
 *
 * Inputs are the run manifest, aligned ROOT files, channel policy, matched
 * neighbour calibration, and Run 411 absolute ADC scale.  The output directory
 * receives high_energy_tot_analysis.root, dense calibration/closure CSVs,
 * audit and resolution tables, PNG controls, summary.txt, and a multipage PDF.
 */

#include "adc_calibration.hpp"
#include "high_energy_tot.hpp"

#include <limits>

#include <TBranch.h>
#include <TCanvas.h>
#include <TError.h>
#include <TF1.h>
#include <TFile.h>
#include <TFitResult.h>
#include <TFitResultPtr.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TLine.h>
#include <TMatrixDSym.h>
#include <TMatrixDSymEigen.h>
#include <TMultiGraph.h>
#include <TNamed.h>
#include <TProfile.h>
#include <TVectorD.h>
#include <TROOT.h>
#include <TStyle.h>
#include <TSystem.h>
#include <TTree.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
#include <tuple>
#include <utility>
#include <vector>

namespace high_energy_tot_app {

constexpr int kHardwareChannels = 576;
constexpr int kDetectorChannels = 400;
constexpr int kCrystals = 25;
constexpr int kSipms = 16;
constexpr int kSamples = 20;
constexpr int kPedestalSamples = 3;
constexpr int kCentralCrystal = 12;
constexpr int kNeighborWindowId = 48;
constexpr unsigned int kSafeAdcMaximum = 900U;

const std::array<int, 9> kCluster{{6, 7, 8, 11, 12, 13, 16, 17, 18}};

struct Options {
  std::string runs = "config/high_energy_runs.csv";
  std::string input_template =
      "outputs/high_energy_aligned/Run%03d_aligned.root";
  std::string output = "outputs/high_energy_tot";
  std::string policy =
      "outputs/run411_neighbor_window_scan/channel_policy.csv";
  std::string neighbor_calibration =
      "outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv";
  std::string adc_calibration;
  std::string adc_scale_root =
      "outputs/run411_aligned/recommended_3x3_energy.root";
  std::string tree = "events";
  std::vector<int> cluster_crystals{kCluster.begin(), kCluster.end()};
  int neighbor_window_start = 6;
  int neighbor_window_end = 9;
  long long max_events = -1;
};

struct RunConfig {
  int run = 0;
  double energy = 0.0;
  bool calibrate_tot = true;
  std::string input;
};

struct ChannelConfig {
  int detector = -1;
  int crystal = -1;
  int sipm = -1;
  int hardware = -1;
  bool enabled = false;
  double coefficient = std::numeric_limits<double>::quiet_NaN();
  double correction = std::numeric_limits<double>::quiet_NaN();
};

struct DetectorConfig {
  std::array<ChannelConfig, kDetectorChannels> channels{};
  std::array<double, kCrystals> correction{};
  std::vector<int> cluster_channels;
  std::vector<int> central_channels;
  std::vector<int> ring_channels;
  std::vector<int> crystals;
  int neighbor_window_start = 6;
  int neighbor_window_end = 9;
};

struct Measurement {
  high_energy_tot::TotObservation tot;
  bool good = false;
  bool hamming = false;
  bool saturated = false;
  unsigned int adc_maximum = 0U;
  double adc_energy = 0.0;
};

struct ChannelAudit {
  long long events = 0;
  long long no_tot = 0;
  long long single_tot = 0;
  long long multiple_tot = 0;
  long long capped_tot = 0;
  long long non_nominal_sample = 0;
  long long adc_saturated_no_tot = 0;
  long long adc_saturated_with_tot = 0;
  std::array<long long, kSamples> sample_counts{};
  std::vector<double> single_values;
};

struct RunAudit {
  long long raw_entries = 0;
  long long input_entries = 0;
  long long timestamp_drops = 0;
  long long analyzed_entries = 0;
  long long any_central_tot = 0;
  long long all_central_tot = 0;
  long long any_ring_tot = 0;
  long long any_ring_pulse_like_tot = 0;
  long long any_multiple_tot = 0;
  long long base_quality_fail = 0;
  std::array<ChannelAudit, kDetectorChannels> channels{};
  std::array<long long, kSamples> central_sample_counts{};
  std::array<long long, kSamples> ring_sample_counts{};
};

struct CalibrationAccumulator {
  std::vector<double> tot;
  std::vector<double> target;
  std::vector<int> sample;
};

struct CalibrationNode {
  int run = 0;
  double beam_energy = 0.0;
  long long entries = 0;
  double tot = 0.0;
  double tot_spread = 0.0;
  double target = 0.0;
  double target_spread = 0.0;
  double capped_fraction = 0.0;
  double raw_target = 0.0;
};

struct ChannelCalibration {
  int detector = -1;
  int sipm = -1;
  std::vector<CalibrationNode> nodes;
  high_energy_tot::MonotoneCubic pchip;
  high_energy_tot::PiecewiseLinear linear;
  double loeo_pchip_abs_fraction = std::numeric_limits<double>::quiet_NaN();
  double loeo_linear_abs_fraction = std::numeric_limits<double>::quiet_NaN();
};

struct QuadraticCalibration {
  // E = c0 + c1*z + c2*z^2 + phase(sample), z=(ToT-x0)/xscale.
  double x0 = 0.0;
  double xscale = 1.0;
  double minimum_tot = 0.0;
  double maximum_tot = 0.0;
  std::array<double, 5> coefficient{};
  bool phase_aware = false;
  bool quadratic = true;
  bool valid = false;
  long long entries = 0;
  double robust_residual = std::numeric_limits<double>::quiet_NaN();
  double mean_absolute_fractional_residual =
      std::numeric_limits<double>::quiet_NaN();
  double loeo_mean_absolute_fractional_error =
      std::numeric_limits<double>::quiet_NaN();

  double evaluate(const double raw_tot, const int sample) const {
    if (!valid) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    // Do not quantile-clamp ordinary uncensored observations: that creates
    // artificial endpoint piles and can narrow an energy distribution.  The
    // upper code is censored, so evaluate it at the largest fitted ToT as a
    // conservative lower-bound estimate; dedicated no-4088 results are kept.
    const double tot =
        raw_tot >= static_cast<double>(high_energy_tot::kTotUpperCode)
            ? maximum_tot
            : raw_tot;
    const double z = (tot - x0) / xscale;
    double value = coefficient[0] + coefficient[1] * z +
                   coefficient[2] * z * z;
    if (phase_aware) {
      value += sample == 5 ? coefficient[3]
                           : (sample >= 7 ? coefficient[4] : 0.0);
    }
    return value;
  }
};

struct LocalMonotoneCalibration {
  high_energy_tot::PiecewiseLinear linear;
  high_energy_tot::MonotoneCubic pchip;
  std::vector<long long> node_entries;
  bool phase_aware = false;
  bool valid = false;
  bool has_response_correction = false;
  int requested_nodes = 0;
  long long entries = 0;
  double sample5_offset = 0.0;
  double sample7plus_offset = 0.0;
  double response_center = 0.0;
  double response_scale = 1.0;
  double response_minimum = 0.0;
  double response_maximum = 0.0;
  std::array<double, 3> response_coefficient{{0.0, 1.0, 0.0}};
  double response_curvature_penalty = 0.0;
  bool response_affine_fallback = false;
  double robust_residual = std::numeric_limits<double>::quiet_NaN();
  double mean_absolute_fractional_residual =
      std::numeric_limits<double>::quiet_NaN();

  double evaluate_base(const double raw_tot, const int sample,
                       const bool cubic = true) const {
    if (!valid) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double tot =
        raw_tot >= static_cast<double>(high_energy_tot::kTotUpperCode)
            ? pchip.x().back()
            : raw_tot;
    double value = cubic ? pchip.evaluate(tot) : linear.evaluate(tot);
    if (phase_aware) {
      value += sample == 5 ? sample5_offset
                           : (sample >= 7 ? sample7plus_offset : 0.0);
    }
    return value;
  }

  double evaluate(const double raw_tot, const int sample,
                  const bool cubic = true) const {
    const double value = evaluate_base(raw_tot, sample, cubic);
    if (!has_response_correction || !std::isfinite(value)) {
      return value;
    }
    const double z = (value - response_center) / response_scale;
    return response_coefficient[0] + response_coefficient[1] * z +
           response_coefficient[2] * z * z;
  }

  double response_derivative(const double value) const {
    const double z = (value - response_center) / response_scale;
    return (response_coefficient[1] + 2.0 * response_coefficient[2] * z) /
           response_scale;
  }
};

struct LocalModelSelection {
  int requested_nodes = 0;
  bool phase_aware = false;
  double median_absolute_fractional_bias =
      std::numeric_limits<double>::quiet_NaN();
  double p90_absolute_fractional_bias =
      std::numeric_limits<double>::quiet_NaN();
  double score = std::numeric_limits<double>::quiet_NaN();
};

struct PeakFit {
  bool valid = false;
  int status = -1;
  int covariance_status = 0;
  int ndf = 0;
  double mean = std::numeric_limits<double>::quiet_NaN();
  double sigma = std::numeric_limits<double>::quiet_NaN();
  double mean_error = std::numeric_limits<double>::quiet_NaN();
  double sigma_error = std::numeric_limits<double>::quiet_NaN();
  double chi2 = std::numeric_limits<double>::quiet_NaN();
  double fit_low = std::numeric_limits<double>::quiet_NaN();
  double fit_high = std::numeric_limits<double>::quiet_NaN();
  double resolution = std::numeric_limits<double>::quiet_NaN();
  double resolution_error = std::numeric_limits<double>::quiet_NaN();
};

enum class Rejection {
  kSelected = 0,
  kNumSamples = 1,
  kBadChannel = 2,
  kHamming = 3,
  kMultipleTot = 4,
  kSaturatedAdcWithoutTot = 5,
  kInvalidTotCalibration = 6,
  kNonFiniteEnergy = 7,
};

struct EventRecord {
  int run = 0;
  double beam_energy = 0.0;
  long long trigger_id = 0;
  unsigned int output_event = 0U;
  bool training = false;
  Rejection rejection = Rejection::kSelected;
  int central_tot_channels = 0;
  int ring_tot_channels = 0;
  int non_nominal_tot_channels = 0;
  int capped_tot_channels = 0;
  double central_energy = std::numeric_limits<double>::quiet_NaN();
  double ring_energy = std::numeric_limits<double>::quiet_NaN();
  double energy_pchip = std::numeric_limits<double>::quiet_NaN();
  double energy_linear = std::numeric_limits<double>::quiet_NaN();
  bool eventwise_valid = false;
  bool all_central_tot = false;
  double energy_eventwise = std::numeric_limits<double>::quiet_NaN();
  double energy_phase_aware = std::numeric_limits<double>::quiet_NaN();
  double phase_central_energy = std::numeric_limits<double>::quiet_NaN();
  double phase_neighbor_energy = std::numeric_limits<double>::quiet_NaN();
  double energy_local = std::numeric_limits<double>::quiet_NaN();
  double energy_local_phase = std::numeric_limits<double>::quiet_NaN();
  double energy_local_loeo = std::numeric_limits<double>::quiet_NaN();
  double energy_local_phase_loeo = std::numeric_limits<double>::quiet_NaN();
  bool cog_valid = false;
  double cog_x = std::numeric_limits<double>::quiet_NaN();
  double cog_y = std::numeric_limits<double>::quiet_NaN();
  std::array<double, kSipms> local_loeo_channel_energy{};
  std::array<double, kSipms> phase_channel_energy{};
};

struct RunResult {
  RunConfig config;
  std::array<long long, 8> rejection_counts{};
  std::vector<double> pchip_training;
  std::vector<double> pchip_validation;
  std::vector<double> linear_validation;
  std::vector<double> ring_veto_validation;
  std::vector<double> cap_veto_validation;
  PeakFit pchip_fit;
  PeakFit linear_fit;
  PeakFit ring_veto_fit;
  PeakFit cap_veto_fit;
  std::vector<double> eventwise_validation;
  std::vector<double> phase_validation;
  std::vector<double> phase_all16_validation;
  std::vector<double> phase_all16_no_cap_validation;
  PeakFit eventwise_fit;
  PeakFit phase_fit;
  PeakFit phase_all16_fit;
  PeakFit phase_all16_no_cap_fit;
  std::vector<double> local_validation;
  std::vector<double> local_phase_validation;
  std::vector<double> local_loeo_validation;
  std::vector<double> local_phase_loeo_validation;
  std::vector<double> local_loeo_all16_validation;
  std::vector<double> local_loeo_all16_no_cap_validation;
  PeakFit local_fit;
  PeakFit local_phase_fit;
  PeakFit local_loeo_fit;
  PeakFit local_phase_loeo_fit;
  PeakFit local_loeo_all16_fit;
  PeakFit local_loeo_all16_no_cap_fit;
};

struct CovarianceResult {
  int run = 0;
  double energy = 0.0;
  long long events = 0;
  std::array<double, kSipms> mean{};
  std::array<double, kSipms * kSipms> covariance{};
  std::array<double, kSipms * kSipms> correlation{};
  std::array<double, kSipms> eigenvalue{};
  double trace = 0.0;
  double covariance_sum = 0.0;
  double off_diagonal_fraction = 0.0;
  double leading_eigen_fraction = 0.0;
  double effective_modes = 0.0;
  double predicted_central_resolution = 0.0;
  double mean_central = 0.0;
  double mean_neighbor = 0.0;
  double variance_central = 0.0;
  double variance_neighbor = 0.0;
  double central_neighbor_covariance = 0.0;
  double central_neighbor_correlation = 0.0;
  double variance_total = 0.0;
};

bool is_calibration_training(const long long trigger_id) {
  // SplitMix64 gives a deterministic, approximately random half-split without
  // inheriting the strong even/odd hamming-pattern imbalance in these runs.
  std::uint64_t value = static_cast<std::uint64_t>(trigger_id) +
                        UINT64_C(0x9e3779b97f4a7c15);
  value = (value ^ (value >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27U)) * UINT64_C(0x94d049bb133111eb);
  value ^= value >> 31U;
  return (value & UINT64_C(1)) == 0U;
}

void filtered_error_handler(Int_t level, Bool_t abort, const char* location,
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
  return value.substr(first, value.find_last_not_of(whitespace) - first + 1U);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> result;
  std::size_t begin = 0U;
  while (begin <= line.size()) {
    const std::size_t comma = line.find(',', begin);
    result.push_back(trim(line.substr(
        begin, comma == std::string::npos ? std::string::npos : comma - begin)));
    if (comma == std::string::npos) {
      break;
    }
    begin = comma + 1U;
  }
  return result;
}

std::map<std::string, std::size_t> columns(
    const std::vector<std::string>& header) {
  std::map<std::string, std::size_t> result;
  for (std::size_t index = 0U; index < header.size(); ++index) {
    result.emplace(header[index], index);
  }
  return result;
}

std::size_t column(const std::map<std::string, std::size_t>& available,
                   const std::string& name, const std::string& path) {
  const auto found = available.find(name);
  if (found == available.end()) {
    throw std::runtime_error(path + ": missing column '" + name + "'");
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

long long long_integer(const std::string& value, const std::string& context) {
  std::size_t used = 0U;
  const long long result = std::stoll(value, &used);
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

std::string format_run_path(const std::string& pattern, const int run) {
  std::array<char, 4096> buffer{};
  const int written =
      std::snprintf(buffer.data(), buffer.size(), pattern.c_str(), run);
  if (written < 0 || written >= static_cast<int>(buffer.size())) {
    throw std::runtime_error("cannot format input path: " + pattern);
  }
  return std::string(buffer.data());
}

bool in_cluster(const int crystal, const std::vector<int>& crystals) {
  return std::find(crystals.begin(), crystals.end(), crystal) != crystals.end();
}

bool is_ring(const int crystal, const std::vector<int>& crystals) {
  return in_cluster(crystal, crystals) && crystal != kCentralCrystal;
}

void ensure_directory(const std::string& path) {
  if (gSystem->mkdir(path.c_str(), kTRUE) != 0 &&
      gSystem->AccessPathName(path.c_str())) {
    throw std::runtime_error("cannot create output directory: " + path);
  }
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --runs FILE                 run,energy_gev CSV\n"
      << "  --input-template PATTERN    aligned ROOT path with printf run token\n"
      << "  --output DIR                output directory\n"
      << "  --policy FILE               Run411 fixed channel policy\n"
      << "  --neighbor-calibration FILE matched [6,9] neighbor coefficients\n"
      << "  --adc-calibration FILE      matched calibration for custom ADC window\n"
      << "  --cluster MODE              3x3 or 5x5 (default: 3x3)\n"
      << "  --cluster-crystals LIST     explicit comma-separated crystal list\n"
      << "  --neighbor-window-start N   noncentral ADC first sample\n"
      << "  --neighbor-window-end N     noncentral ADC last sample\n"
      << "  --adc-scale-root FILE       Run411 absolute ADC scale ROOT file\n"
      << "  --tree NAME                 event tree (default: events)\n"
      << "  --max-events N              diagnostic event limit per run\n"
      << "  --help                      show this message\n";
}

std::string required_value(const int argc, char** argv, int& index) {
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
    } else if (argument == "--runs") {
      options.runs = required_value(argc, argv, index);
    } else if (argument == "--input-template") {
      options.input_template = required_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = required_value(argc, argv, index);
    } else if (argument == "--policy") {
      options.policy = required_value(argc, argv, index);
    } else if (argument == "--neighbor-calibration") {
      options.neighbor_calibration = required_value(argc, argv, index);
    } else if (argument == "--adc-calibration") {
      options.adc_calibration = required_value(argc, argv, index);
    } else if (argument == "--cluster") {
      const std::string mode = required_value(argc, argv, index);
      if (mode == "3x3") {
        options.cluster_crystals.assign(kCluster.begin(), kCluster.end());
      } else if (mode == "5x5") {
        options.cluster_crystals.clear();
        for (int crystal = 0; crystal < kCrystals; ++crystal) {
          options.cluster_crystals.push_back(crystal);
        }
      } else {
        throw std::runtime_error("--cluster must be 3x3 or 5x5");
      }
    } else if (argument == "--cluster-crystals") {
      options.cluster_crystals.clear();
      const std::vector<std::string> fields =
          split_csv(required_value(argc, argv, index));
      std::set<int> seen_crystals;
      for (const std::string& field : fields) {
        const int crystal = integer(field, argument);
        if (crystal < 0 || crystal >= kCrystals ||
            !seen_crystals.insert(crystal).second) {
          throw std::runtime_error(argument +
                                   ": invalid or duplicate crystal");
        }
        options.cluster_crystals.push_back(crystal);
      }
    } else if (argument == "--neighbor-window-start") {
      options.neighbor_window_start =
          integer(required_value(argc, argv, index), argument);
    } else if (argument == "--neighbor-window-end") {
      options.neighbor_window_end =
          integer(required_value(argc, argv, index), argument);
    } else if (argument == "--adc-scale-root") {
      options.adc_scale_root = required_value(argc, argv, index);
    } else if (argument == "--tree") {
      options.tree = required_value(argc, argv, index);
    } else if (argument == "--max-events") {
      options.max_events =
          long_integer(required_value(argc, argv, index), "--max-events");
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (options.max_events == 0 || options.max_events < -1) {
    throw std::runtime_error("--max-events must be -1 or positive");
  }
  adc_calibration::validate_window(options.neighbor_window_start,
                                   options.neighbor_window_end);
  if (std::find(options.cluster_crystals.begin(),
                options.cluster_crystals.end(), kCentralCrystal) ==
          options.cluster_crystals.end() ||
      options.cluster_crystals.size() < 2U) {
    throw std::runtime_error(
        "the cluster must contain central crystal 12 and a neighbor");
  }
  if ((options.neighbor_window_start != 6 ||
       options.neighbor_window_end != 9) &&
      options.adc_calibration.empty()) {
    throw std::runtime_error(
        "custom noncentral ADC windows require --adc-calibration");
  }
  return {options, help};
}

std::vector<RunConfig> load_runs(const Options& options) {
  std::ifstream input(options.runs);
  if (!input) {
    throw std::runtime_error("cannot open run configuration: " + options.runs);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty run configuration: " + options.runs);
  }
  const std::vector<std::string> header = split_csv(line);
  const auto available = columns(header);
  const std::size_t run_column = column(available, "run", options.runs);
  const std::size_t energy_column =
      column(available, "energy_gev", options.runs);
  const auto calibrate_found = available.find("calibrate_tot");
  std::vector<RunConfig> result;
  std::set<int> seen;
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context =
        options.runs + ":" + std::to_string(line_number);
    if (fields.size() != header.size()) {
      throw std::runtime_error(context + ": wrong number of fields");
    }
    RunConfig run;
    run.run = integer(fields[run_column], context);
    run.energy = number(fields[energy_column], context);
    if (calibrate_found != available.end()) {
      run.calibrate_tot = boolean(fields[calibrate_found->second], context);
    }
    run.input = format_run_path(options.input_template, run.run);
    if (run.run <= 0 || !(run.energy > 0.0) || !seen.insert(run.run).second) {
      throw std::runtime_error(context + ": invalid or duplicate run");
    }
    if (gSystem->AccessPathName(run.input.c_str())) {
      throw std::runtime_error("aligned input does not exist: " + run.input);
    }
    result.push_back(run);
  }
  if (result.size() < 3U) {
    throw std::runtime_error("at least three energy runs are required");
  }
  std::sort(result.begin(), result.end(),
            [](const RunConfig& first, const RunConfig& second) {
              return first.energy < second.energy;
            });
  return result;
}

DetectorConfig load_detector_config(const Options& options) {
  DetectorConfig result;
  result.crystals = options.cluster_crystals;
  result.neighbor_window_start = options.neighbor_window_start;
  result.neighbor_window_end = options.neighbor_window_end;
  result.correction.fill(std::numeric_limits<double>::quiet_NaN());
  std::ifstream input(options.policy);
  if (!input) {
    throw std::runtime_error("cannot open channel policy: " + options.policy);
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty channel policy: " + options.policy);
  }
  const std::vector<std::string> header = split_csv(line);
  const auto available = columns(header);
  const std::size_t detector_column =
      column(available, "detector_channel", options.policy);
  const std::size_t crystal_column = column(available, "crystal", options.policy);
  const std::size_t sipm_column = column(available, "sipm", options.policy);
  const std::size_t hardware_column =
      column(available, "hardware_channel", options.policy);
  const std::size_t enabled_column =
      column(available, "frozen_enabled", options.policy);
  const std::size_t correction_column =
      column(available, "missing_channel_correction", options.policy);
  const std::size_t coefficient_column =
      column(available, "reference_s5_s14_coefficient", options.policy);
  std::array<bool, kDetectorChannels> seen{};
  int line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context =
        options.policy + ":" + std::to_string(line_number);
    if (fields.size() != header.size()) {
      throw std::runtime_error(context + ": wrong number of fields");
    }
    const int detector = integer(fields[detector_column], context);
    if (detector < 0 || detector >= kDetectorChannels || seen[detector]) {
      throw std::runtime_error(context + ": invalid detector channel");
    }
    seen[detector] = true;
    ChannelConfig& channel_config = result.channels[detector];
    channel_config.detector = detector;
    channel_config.crystal = integer(fields[crystal_column], context);
    channel_config.sipm = integer(fields[sipm_column], context);
    channel_config.hardware = integer(fields[hardware_column], context);
    channel_config.enabled = boolean(fields[enabled_column], context);
    channel_config.correction = number(fields[correction_column], context);
    channel_config.coefficient = number(fields[coefficient_column], context);
    if (channel_config.crystal < 0 || channel_config.crystal >= kCrystals ||
        channel_config.sipm < 0 || channel_config.sipm >= kSipms ||
        channel_config.hardware < 0 ||
        channel_config.hardware >= kHardwareChannels) {
      throw std::runtime_error(context + ": mapping outside detector range");
    }
    if (channel_config.enabled &&
        (!(channel_config.coefficient > 0.0) ||
         !std::isfinite(channel_config.coefficient))) {
      throw std::runtime_error(context + ": enabled channel has no coefficient");
    }
    if (std::isfinite(result.correction[channel_config.crystal]) &&
        std::abs(result.correction[channel_config.crystal] -
                 channel_config.correction) > 1.0e-12) {
      throw std::runtime_error(context + ": inconsistent crystal correction");
    }
    result.correction[channel_config.crystal] = channel_config.correction;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::runtime_error(options.policy +
                             ": expected detector channels 0--399");
  }

  if (!options.adc_calibration.empty()) {
    std::ifstream calibration_input(options.adc_calibration);
    if (!calibration_input || !std::getline(calibration_input, line)) {
      throw std::runtime_error("cannot read ADC calibration: " +
                               options.adc_calibration);
    }
    const std::vector<std::string> calibration_header = split_csv(line);
    const auto calibration_available = columns(calibration_header);
    const std::size_t calibration_detector_column = column(
        calibration_available, "detector_channel", options.adc_calibration);
    const std::size_t calibration_coefficient_column = column(
        calibration_available, "calibration_coefficient",
        options.adc_calibration);
    const std::size_t calibration_valid_column = column(
        calibration_available, "fit_valid", options.adc_calibration);
    std::array<bool, kDetectorChannels> calibration_seen{};
    line_number = 1;
    while (std::getline(calibration_input, line)) {
      ++line_number;
      if (trim(line).empty()) {
        continue;
      }
      const std::vector<std::string> fields = split_csv(line);
      const std::string context =
          options.adc_calibration + ":" + std::to_string(line_number);
      if (fields.size() != calibration_header.size()) {
        throw std::runtime_error(context + ": wrong number of fields");
      }
      const int detector =
          integer(fields[calibration_detector_column], context);
      if (detector < 0 || detector >= kDetectorChannels ||
          calibration_seen[detector]) {
        throw std::runtime_error(context + ": invalid detector channel");
      }
      calibration_seen[detector] = true;
      if (result.channels[detector].enabled &&
          result.channels[detector].crystal != kCentralCrystal) {
        if (!boolean(fields[calibration_valid_column], context)) {
          throw std::runtime_error(context + ": enabled fit is invalid");
        }
        result.channels[detector].coefficient =
            number(fields[calibration_coefficient_column], context);
      }
    }
    if (std::find(calibration_seen.begin(), calibration_seen.end(), false) !=
        calibration_seen.end()) {
      throw std::runtime_error(options.adc_calibration +
                               ": expected detector channels 0--399");
    }
  }

  std::ifstream neighbor(options.neighbor_calibration);
  if (!neighbor) {
    throw std::runtime_error("cannot open neighbor calibration: " +
                             options.neighbor_calibration);
  }
  if (!std::getline(neighbor, line)) {
    throw std::runtime_error("empty neighbor calibration: " +
                             options.neighbor_calibration);
  }
  const std::vector<std::string> neighbor_header = split_csv(line);
  const auto neighbor_available = columns(neighbor_header);
  const std::size_t window_column =
      column(neighbor_available, "window_id", options.neighbor_calibration);
  const std::size_t start_column =
      column(neighbor_available, "start", options.neighbor_calibration);
  const std::size_t end_column =
      column(neighbor_available, "end", options.neighbor_calibration);
  const std::size_t neighbor_detector_column = column(
      neighbor_available, "detector_channel", options.neighbor_calibration);
  const std::size_t valid_column =
      column(neighbor_available, "fit_valid", options.neighbor_calibration);
  const std::size_t neighbor_coefficient_column = column(
      neighbor_available, "window_coefficient", options.neighbor_calibration);
  std::array<bool, kDetectorChannels> neighbor_seen{};
  line_number = 1;
  while (options.adc_calibration.empty() && std::getline(neighbor, line)) {
    ++line_number;
    if (trim(line).empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    const std::string context =
        options.neighbor_calibration + ":" + std::to_string(line_number);
    if (fields.size() != neighbor_header.size()) {
      throw std::runtime_error(context + ": wrong number of fields");
    }
    if (integer(fields[window_column], context) != kNeighborWindowId) {
      continue;
    }
    if (integer(fields[start_column], context) != 6 ||
        integer(fields[end_column], context) != 9) {
      throw std::runtime_error(context + ": window 48 is not [6,9]");
    }
    const int detector = integer(fields[neighbor_detector_column], context);
    if (detector < 0 || detector >= kDetectorChannels ||
        !is_ring(result.channels[detector].crystal, result.crystals) ||
        neighbor_seen[detector]) {
      throw std::runtime_error(context + ": invalid neighbor channel");
    }
    neighbor_seen[detector] = true;
    if (result.channels[detector].enabled) {
      if (!boolean(fields[valid_column], context)) {
        throw std::runtime_error(context + ": enabled neighbor fit is invalid");
      }
      result.channels[detector].coefficient =
          number(fields[neighbor_coefficient_column], context);
    }
  }

  for (int detector = 0; detector < kDetectorChannels; ++detector) {
    const ChannelConfig& channel_config = result.channels[detector];
    if (!channel_config.enabled ||
        !in_cluster(channel_config.crystal, result.crystals)) {
      continue;
    }
    if (options.adc_calibration.empty() &&
        is_ring(channel_config.crystal, result.crystals) &&
        !neighbor_seen[detector]) {
      throw std::runtime_error("missing [6,9] coefficient for detector " +
                               std::to_string(detector));
    }
    result.cluster_channels.push_back(detector);
    if (channel_config.crystal == kCentralCrystal) {
      result.central_channels.push_back(detector);
    } else {
      result.ring_channels.push_back(detector);
    }
  }
  if (result.central_channels.size() != kSipms ||
      result.ring_channels.empty()) {
    throw std::runtime_error(
        "the selected cluster needs all 16 central channels and at least one "
        "enabled noncentral channel");
  }
  std::sort(result.central_channels.begin(), result.central_channels.end(),
            [&result](const int first, const int second) {
              return result.channels[first].sipm < result.channels[second].sipm;
            });
  return result;
}

double load_adc_scale(const std::string& path) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open ADC scale ROOT file: " + path);
  }
  TTree* summary = nullptr;
  input->GetObject("summary", summary);
  if (summary == nullptr || summary->GetEntries() != 1 ||
      summary->GetBranch("gev_per_signal") == nullptr) {
    throw std::runtime_error(path + ": missing one-row summary.gev_per_signal");
  }
  double scale = 0.0;
  summary->SetBranchAddress("gev_per_signal", &scale);
  if (summary->GetEntry(0) <= 0 || !(scale > 0.0) || !std::isfinite(scale)) {
    throw std::runtime_error(path + ": invalid ADC absolute scale");
  }
  summary->ResetBranchAddresses();
  return scale;
}

class EventReader {
 public:
  EventReader(const RunConfig& run, const std::string& tree_name,
              const long long max_events)
      : file_(TFile::Open(run.input.c_str(), "READ")) {
    if (!file_ || file_->IsZombie() || file_->TestBit(TFile::kRecovered)) {
      throw std::runtime_error("cannot open clean aligned input: " + run.input);
    }
    file_->GetObject(tree_name.c_str(), events_);
    file_->GetObject("reassociation", reassociation_);
    file_->GetObject("metadata", metadata_);
    // The generic public aligner uses a more descriptive tree name while the
    // campaign-specific compiled realigner keeps the historical name.
    if (metadata_ == nullptr) {
      file_->GetObject("alignment_metadata", metadata_);
    }
    if (events_ == nullptr || reassociation_ == nullptr || metadata_ == nullptr) {
      throw std::runtime_error(run.input + ": missing alignment trees");
    }
    for (const char* branch : {"event_number", "num_samples", "adc", "tot",
                               "hamming", "good_channel_16i"}) {
      if (events_->GetBranch(branch) == nullptr) {
        throw std::runtime_error(run.input + ": missing branch " + branch);
      }
    }
    if (reassociation_->GetBranch("trigger_id") == nullptr ||
        events_->GetEntries() != reassociation_->GetEntries()) {
      throw std::runtime_error(run.input + ": event/provenance mismatch");
    }
    Long64_t metadata_input = -1;
    Long64_t metadata_output = -1;
    Long64_t metadata_dropped_timestamp = -1;
    std::array<ULong64_t, 4> ambiguous{};
    metadata_->SetBranchAddress("input_entries", &metadata_input);
    metadata_->SetBranchAddress("output_entries", &metadata_output);
    metadata_->SetBranchAddress("dropped_timestamp",
                                &metadata_dropped_timestamp);
    metadata_->SetBranchAddress("ambiguous_ids", ambiguous.data());
    if (metadata_->GetEntry(0) <= 0 || metadata_output != events_->GetEntries() ||
        std::accumulate(ambiguous.begin(), ambiguous.end(), 0ULL) != 0ULL) {
      throw std::runtime_error(run.input + ": alignment metadata failed");
    }
    metadata_->ResetBranchAddresses();
    raw_entries_ = metadata_input;
    timestamp_drops_ = metadata_dropped_timestamp;

    entries_ = events_->GetEntries();
    if (max_events > 0) {
      entries_ = std::min(entries_, static_cast<Long64_t>(max_events));
    }
    events_->SetBranchStatus("*", 0);
    for (const char* branch : {"event_number", "num_samples", "adc", "tot",
                               "hamming", "good_channel_16i"}) {
      events_->SetBranchStatus(branch, 1);
    }
    events_->SetBranchAddress("event_number", &event_number_);
    events_->SetBranchAddress("num_samples", &num_samples_);
    events_->SetBranchAddress("adc", adc_.data());
    events_->SetBranchAddress("tot", tot_.data());
    events_->SetBranchAddress("hamming", hamming_.data());
    events_->SetBranchAddress("good_channel_16i", good_.data());
    reassociation_->SetBranchStatus("*", 0);
    reassociation_->SetBranchStatus("trigger_id", 1);
    reassociation_->SetBranchAddress("trigger_id", &trigger_id_);
    events_->SetCacheSize(64LL * 1024LL * 1024LL);
  }

  ~EventReader() {
    if (events_ != nullptr) {
      events_->ResetBranchAddresses();
    }
    if (reassociation_ != nullptr) {
      reassociation_->ResetBranchAddresses();
    }
    if (file_) {
      const int previous = gErrorIgnoreLevel;
      gErrorIgnoreLevel = kFatal;
      file_->Close();
      file_.reset();
      gErrorIgnoreLevel = previous;
    }
  }

  bool read(const Long64_t entry) {
    return entry >= 0 && entry < entries_ && events_->GetEntry(entry) > 0 &&
           reassociation_->GetEntry(entry) > 0;
  }

  Long64_t entries() const { return entries_; }
  Long64_t full_entries() const { return events_->GetEntries(); }
  Long64_t raw_entries() const { return raw_entries_; }
  Long64_t timestamp_drops() const { return timestamp_drops_; }
  UInt_t event_number() const { return event_number_; }
  UInt_t num_samples() const { return num_samples_; }
  Long64_t trigger_id() const { return trigger_id_; }
  const UInt_t* adc(const int hardware) const {
    return adc_.data() + static_cast<std::size_t>(hardware * kSamples);
  }
  const UInt_t* tot(const int hardware) const {
    return tot_.data() + static_cast<std::size_t>(hardware * kSamples);
  }
  const UInt_t* hamming(const int hardware) const {
    return hamming_.data() + static_cast<std::size_t>(hardware * kSamples);
  }
  bool good(const int hardware) const {
    return good_[static_cast<std::size_t>(hardware)];
  }

 private:
  std::unique_ptr<TFile> file_;
  TTree* events_ = nullptr;
  TTree* reassociation_ = nullptr;
  TTree* metadata_ = nullptr;
  Long64_t entries_ = 0;
  Long64_t raw_entries_ = 0;
  Long64_t timestamp_drops_ = 0;
  UInt_t event_number_ = 0U;
  UInt_t num_samples_ = 0U;
  Long64_t trigger_id_ = 0;
  std::array<UInt_t, kHardwareChannels * kSamples> adc_{};
  std::array<UInt_t, kHardwareChannels * kSamples> tot_{};
  std::array<UInt_t, kHardwareChannels * kSamples> hamming_{};
  std::array<Bool_t, kHardwareChannels> good_{};
};

Measurement measure_channel(const EventReader& reader,
                            const ChannelConfig& channel,
                            const double adc_scale,
                            const int neighbor_window_start,
                            const int neighbor_window_end) {
  Measurement result;
  const UInt_t* adc = reader.adc(channel.hardware);
  const UInt_t* tot = reader.tot(channel.hardware);
  const UInt_t* hamming = reader.hamming(channel.hardware);
  result.good = reader.good(channel.hardware);
  result.tot = high_energy_tot::extract_tot(tot);
  result.saturated = high_energy_tot::adc_saturated(adc);
  for (int sample = 0; sample < kSamples; ++sample) {
    result.adc_maximum = std::max(result.adc_maximum, adc[sample]);
    result.hamming = result.hamming || hamming[sample] != 0U;
  }
  const int first_sample = channel.crystal == kCentralCrystal
                               ? 5
                               : neighbor_window_start;
  const int last_sample = channel.crystal == kCentralCrystal
                              ? 14
                              : neighbor_window_end;
  result.adc_energy =
      adc_scale * channel.coefficient * adc_calibration::integrate_signal(
                                            adc, first_sample, last_sample,
                                            kPedestalSamples);
  return result;
}

std::vector<double> isotonic_non_decreasing(const std::vector<double>& values,
                                             const std::vector<double>& weights) {
  if (values.size() != weights.size() || values.empty()) {
    throw std::invalid_argument("invalid isotonic-regression input");
  }
  struct Block {
    std::size_t begin = 0U;
    std::size_t end = 0U;
    double weight = 0.0;
    double weighted_value = 0.0;
  };
  std::vector<Block> blocks;
  for (std::size_t index = 0U; index < values.size(); ++index) {
    if (!std::isfinite(values[index]) || !(weights[index] > 0.0)) {
      throw std::invalid_argument("non-finite isotonic-regression input");
    }
    blocks.push_back({index, index, weights[index],
                      weights[index] * values[index]});
    while (blocks.size() >= 2U) {
      const Block& previous = blocks[blocks.size() - 2U];
      const Block& current = blocks.back();
      const double previous_mean = previous.weighted_value / previous.weight;
      const double current_mean = current.weighted_value / current.weight;
      if (previous_mean <= current_mean) {
        break;
      }
      Block merged;
      merged.begin = previous.begin;
      merged.end = current.end;
      merged.weight = previous.weight + current.weight;
      merged.weighted_value =
          previous.weighted_value + current.weighted_value;
      blocks.pop_back();
      blocks.back() = merged;
    }
  }
  std::vector<double> result(values.size(), 0.0);
  for (const Block& block : blocks) {
    const double mean = block.weighted_value / block.weight;
    for (std::size_t index = block.begin; index <= block.end; ++index) {
      result[index] = mean;
    }
  }
  return result;
}

double robust_sigma(const std::vector<double>& values);
double median(std::vector<double> values);
double mean(const std::vector<double>& values);
std::vector<double> solve_normal_equations(
    std::vector<std::vector<double>> matrix, std::vector<double> rhs);

struct EventwisePoint {
  double tot = 0.0;
  double target = 0.0;
  int sample = 6;
  int run_index = -1;
};

using LocalModels =
    std::array<std::array<LocalMonotoneCalibration, 2>, kSipms>;

struct LocalCalibrationSet {
  LocalModels full;
  std::vector<LocalModels> leave_one_energy_out;
  std::vector<LocalModelSelection> scan;
  int no_phase_nodes = 0;
  int phase_nodes = 0;
};

double huber_location(const std::vector<double>& values) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double center = median(values);
  const double sigma = robust_sigma(values);
  if (!(sigma > 0.0) || !std::isfinite(sigma)) {
    return center;
  }
  const double threshold = 1.5 * sigma;
  double weighted_sum = 0.0;
  double total_weight = 0.0;
  for (const double value : values) {
    const double distance = std::abs(value - center);
    const double weight = distance <= threshold ? 1.0 : threshold / distance;
    weighted_sum += weight * value;
    total_weight += weight;
  }
  return total_weight > 0.0 ? weighted_sum / total_weight : center;
}

LocalMonotoneCalibration fit_local_monotone_model(
    const std::vector<EventwisePoint>& all_points, const int requested_nodes,
    const bool phase_aware, const int excluded_run = -1,
    const int excluded_fold = -1) {
  std::vector<EventwisePoint> points;
  points.reserve(all_points.size());
  for (const EventwisePoint& point : all_points) {
    if (point.run_index == excluded_run ||
        (excluded_fold >= 0 && point.run_index % 4 == excluded_fold) ||
        point.tot >= static_cast<double>(high_energy_tot::kTotUpperCode) ||
        !(point.target > 0.0) || !std::isfinite(point.target)) {
      continue;
    }
    points.push_back(point);
  }
  if (points.size() < 500U || requested_nodes < 4) {
    throw std::runtime_error("too few points for local monotone calibration");
  }
  std::sort(points.begin(), points.end(),
            [](const EventwisePoint& first, const EventwisePoint& second) {
              return first.tot < second.tot;
            });

  LocalMonotoneCalibration model;
  model.phase_aware = phase_aware;
  model.requested_nodes = requested_nodes;
  model.entries = static_cast<long long>(points.size());

  const auto offset_for = [](const EventwisePoint& point,
                             const double sample5,
                             const double sample7plus) {
    return point.sample == 5 ? sample5
                             : (point.sample >= 7 ? sample7plus : 0.0);
  };
  const auto build_curve = [&](const double sample5,
                               const double sample7plus) {
    std::vector<double> x;
    std::vector<double> raw_y;
    std::vector<double> weights;
    std::vector<long long> entries;
    const std::size_t nominal_bin = std::max<std::size_t>(
        50U, (points.size() + static_cast<std::size_t>(requested_nodes) - 1U) /
                 static_cast<std::size_t>(requested_nodes));
    std::size_t begin = 0U;
    while (begin < points.size()) {
      std::size_t end = std::min(points.size(), begin + nominal_bin);
      while (end < points.size() && points[end].tot == points[end - 1U].tot) {
        ++end;
      }
      std::vector<double> tot;
      std::vector<double> target;
      tot.reserve(end - begin);
      target.reserve(end - begin);
      for (std::size_t index = begin; index < end; ++index) {
        tot.push_back(points[index].tot);
        target.push_back(points[index].target -
                         offset_for(points[index], sample5, sample7plus));
      }
      const double node_x = median(std::move(tot));
      const double node_y = huber_location(target);
      if (x.empty() || node_x > x.back()) {
        x.push_back(node_x);
        raw_y.push_back(node_y);
        weights.push_back(static_cast<double>(end - begin));
        entries.push_back(static_cast<long long>(end - begin));
      } else {
        const double old_weight = weights.back();
        const double new_weight = static_cast<double>(end - begin);
        raw_y.back() =
            (old_weight * raw_y.back() + new_weight * node_y) /
            (old_weight + new_weight);
        weights.back() += new_weight;
        entries.back() += static_cast<long long>(end - begin);
      }
      begin = end;
    }
    if (x.size() < 4U) {
      throw std::runtime_error("fewer than four local monotone nodes");
    }
    const std::vector<double> y = isotonic_non_decreasing(raw_y, weights);
    model.linear = high_energy_tot::PiecewiseLinear(x, y);
    model.pchip = high_energy_tot::MonotoneCubic(x, y);
    model.node_entries = std::move(entries);
    model.valid = true;
  };

  double sample5_offset = 0.0;
  double sample7plus_offset = 0.0;
  for (int iteration = 0; iteration < (phase_aware ? 2 : 1); ++iteration) {
    build_curve(sample5_offset, sample7plus_offset);
    if (!phase_aware) {
      break;
    }
    std::vector<double> sample5_residual;
    std::vector<double> sample6_residual;
    std::vector<double> sample7_residual;
    for (const EventwisePoint& point : points) {
      const double residual = point.target - model.pchip.evaluate(point.tot);
      if (point.sample == 5) {
        sample5_residual.push_back(residual);
      } else if (point.sample >= 7) {
        sample7_residual.push_back(residual);
      } else {
        sample6_residual.push_back(residual);
      }
    }
    const double reference = sample6_residual.empty()
                                 ? 0.0
                                 : median(std::move(sample6_residual));
    sample5_offset = sample5_residual.size() >= 50U
                         ? median(std::move(sample5_residual)) - reference
                         : 0.0;
    sample7plus_offset = sample7_residual.size() >= 50U
                             ? median(std::move(sample7_residual)) - reference
                             : 0.0;
  }
  if (phase_aware) {
    build_curve(sample5_offset, sample7plus_offset);
  }
  model.sample5_offset = sample5_offset;
  model.sample7plus_offset = sample7plus_offset;

  // Close the residual channel response using independent beam-energy groups.
  // The local curve above still uses every event-level point; this monotonic
  // composition removes the small conditional-median bias without using the
  // held-out event sample.  When a run/fold is excluded, its response anchor
  // is excluded here as well.
  std::map<int, std::vector<double>> predicted_by_run;
  std::map<int, std::vector<double>> target_by_run;
  for (const EventwisePoint& point : points) {
    predicted_by_run[point.run_index].push_back(
        model.evaluate_base(point.tot, point.sample));
    target_by_run[point.run_index].push_back(point.target);
  }
  struct ResponseNode {
    double prediction = 0.0;
    double target = 0.0;
    double weight = 0.0;
  };
  std::vector<ResponseNode> response_nodes;
  for (const auto& item : predicted_by_run) {
    const std::vector<double>& prediction = item.second;
    const std::vector<double>& target = target_by_run[item.first];
    if (prediction.size() < 20U || prediction.size() != target.size()) {
      continue;
    }
    response_nodes.push_back(
        {median(prediction), median(target),
         static_cast<double>(prediction.size())});
  }
  std::sort(response_nodes.begin(), response_nodes.end(),
            [](const ResponseNode& first, const ResponseNode& second) {
              return first.prediction < second.prediction;
            });
  std::vector<double> response_x;
  std::vector<double> response_y;
  std::vector<double> response_weight;
  for (const ResponseNode& node : response_nodes) {
    if (response_x.empty() || node.prediction > response_x.back()) {
      response_x.push_back(node.prediction);
      response_y.push_back(node.target);
      response_weight.push_back(node.weight);
      continue;
    }
    const double total = response_weight.back() + node.weight;
    response_y.back() = (response_weight.back() * response_y.back() +
                         node.weight * node.target) /
                        total;
    response_weight.back() = total;
  }
  if (response_x.size() >= 4U) {
    // The earlier isotonic-PCHIP closure was monotone but could introduce
    // visible short plateaus.  Use a smooth quadratic correction instead,
    // regularized toward the identity response and strongly against
    // curvature.  Increase the curvature penalty until the derivative is
    // safely positive across the calibration support; if necessary, fall
    // back to a positive-slope affine correction.
    model.response_center = 0.5 * (response_x.front() + response_x.back());
    model.response_scale = 0.5 * (response_x.back() - response_x.front());
    model.response_minimum = response_x.front();
    model.response_maximum = response_x.back();
    const double total_weight =
        std::accumulate(response_weight.begin(), response_weight.end(), 0.0);
    const auto fit_response = [&](const int terms,
                                  const double curvature_penalty) {
      std::vector<std::vector<double>> normal(
          static_cast<std::size_t>(terms),
          std::vector<double>(static_cast<std::size_t>(terms), 0.0));
      std::vector<double> rhs(static_cast<std::size_t>(terms), 0.0);
      for (std::size_t node = 0U; node < response_x.size(); ++node) {
        const double z = (response_x[node] - model.response_center) /
                         model.response_scale;
        const std::array<double, 3> basis{{1.0, z, z * z}};
        const double weight = response_weight[node] / total_weight;
        for (int row = 0; row < terms; ++row) {
          rhs[static_cast<std::size_t>(row)] +=
              weight * basis[static_cast<std::size_t>(row)] * response_y[node];
          for (int column_index = 0; column_index < terms; ++column_index) {
            normal[static_cast<std::size_t>(row)]
                  [static_cast<std::size_t>(column_index)] +=
                weight * basis[static_cast<std::size_t>(row)] *
                basis[static_cast<std::size_t>(column_index)];
          }
        }
      }
      const std::array<double, 3> identity{{
          model.response_center, model.response_scale, 0.0}};
      const std::array<double, 3> penalty{{
          0.002, 0.002, curvature_penalty}};
      for (int index = 0; index < terms; ++index) {
        normal[static_cast<std::size_t>(index)]
              [static_cast<std::size_t>(index)] +=
            penalty[static_cast<std::size_t>(index)];
        rhs[static_cast<std::size_t>(index)] +=
            penalty[static_cast<std::size_t>(index)] *
            identity[static_cast<std::size_t>(index)];
      }
      return solve_normal_equations(std::move(normal), std::move(rhs));
    };

    bool accepted = false;
    for (const double penalty : {0.05, 0.5, 5.0, 50.0}) {
      const std::vector<double> coefficient = fit_response(3, penalty);
      model.response_coefficient =
          {{coefficient[0], coefficient[1], coefficient[2]}};
      const double low_derivative =
          model.response_derivative(response_x.front());
      const double high_derivative =
          model.response_derivative(response_x.back());
      if (std::min(low_derivative, high_derivative) > 0.10) {
        model.response_curvature_penalty = penalty;
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      const std::vector<double> coefficient = fit_response(2, 0.0);
      model.response_coefficient = {{
          coefficient[0], std::max(0.10 * model.response_scale,
                                   coefficient[1]), 0.0}};
      model.response_affine_fallback = true;
    }
    model.has_response_correction = true;
  }

  std::vector<double> residual;
  std::vector<double> fractional;
  residual.reserve(points.size());
  fractional.reserve(points.size());
  for (const EventwisePoint& point : points) {
    const double prediction = model.evaluate(point.tot, point.sample);
    residual.push_back(point.target - prediction);
    fractional.push_back(std::abs(point.target - prediction) / point.target);
  }
  model.robust_residual = robust_sigma(residual);
  model.mean_absolute_fractional_residual = mean(fractional);
  return model;
}

std::vector<std::vector<EventwisePoint>> collect_eventwise_points(
    const std::vector<RunConfig>& runs,
    const std::vector<std::array<CalibrationAccumulator, kSipms>>&
        accumulators) {
  std::vector<std::vector<EventwisePoint>> result(kSipms);
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    for (std::size_t run_index = 0U; run_index < runs.size(); ++run_index) {
      const CalibrationAccumulator& source =
          accumulators[run_index][static_cast<std::size_t>(sipm)];
      for (std::size_t index = 0U; index < source.tot.size(); ++index) {
        result[sipm].push_back({source.tot[index], source.target[index],
                                source.sample[index],
                                static_cast<int>(run_index)});
      }
    }
  }
  return result;
}

LocalCalibrationSet build_local_calibrations(
    const std::vector<RunConfig>& runs,
    const std::vector<std::array<CalibrationAccumulator, kSipms>>&
        accumulators) {
  const auto points = collect_eventwise_points(runs, accumulators);
  LocalCalibrationSet result;
  const std::array<int, 5> candidates{{8, 12, 16, 24, 32}};
  for (const bool phase_aware : {false, true}) {
    for (const int requested_nodes : candidates) {
      std::vector<double> absolute_bias;
      for (int fold = 0; fold < 4; ++fold) {
        for (int sipm = 0; sipm < kSipms; ++sipm) {
          const LocalMonotoneCalibration model = fit_local_monotone_model(
              points[sipm], requested_nodes, phase_aware, -1, fold);
          for (std::size_t run_index = 0U; run_index < runs.size();
               ++run_index) {
            if (static_cast<int>(run_index % 4U) != fold) {
              continue;
            }
            std::vector<double> prediction;
            std::vector<double> target;
            for (const EventwisePoint& point : points[sipm]) {
              if (point.run_index != static_cast<int>(run_index) ||
                  point.tot >=
                      static_cast<double>(high_energy_tot::kTotUpperCode)) {
                continue;
              }
              prediction.push_back(model.evaluate(point.tot, point.sample));
              target.push_back(point.target);
            }
            if (prediction.size() < 20U) {
              continue;
            }
            const double target_median = median(target);
            absolute_bias.push_back(
                std::abs(median(prediction) - target_median) / target_median);
          }
        }
      }
      if (absolute_bias.empty()) {
        throw std::runtime_error("local calibration model scan has no scores");
      }
      LocalModelSelection selection;
      selection.requested_nodes = requested_nodes;
      selection.phase_aware = phase_aware;
      selection.median_absolute_fractional_bias = median(absolute_bias);
      selection.p90_absolute_fractional_bias =
          high_energy_tot::quantile(absolute_bias, 0.90);
      selection.score = selection.median_absolute_fractional_bias +
                        0.35 * selection.p90_absolute_fractional_bias;
      result.scan.push_back(selection);
    }
  }
  const auto choose_nodes = [&result](const bool phase_aware) {
    const LocalModelSelection* best = nullptr;
    for (const LocalModelSelection& candidate : result.scan) {
      if (candidate.phase_aware != phase_aware ||
          (best != nullptr && candidate.score >= best->score - 1.0e-12)) {
        continue;
      }
      best = &candidate;
    }
    if (best == nullptr) {
      throw std::runtime_error("failed to choose local calibration model");
    }
    return best->requested_nodes;
  };
  result.no_phase_nodes = choose_nodes(false);
  result.phase_nodes = choose_nodes(true);
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    result.full[sipm][0] = fit_local_monotone_model(
        points[sipm], result.no_phase_nodes, false);
    result.full[sipm][1] = fit_local_monotone_model(
        points[sipm], result.phase_nodes, true);
  }
  result.leave_one_energy_out.resize(runs.size());
  for (std::size_t omitted = 0U; omitted < runs.size(); ++omitted) {
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      result.leave_one_energy_out[omitted][sipm][0] =
          fit_local_monotone_model(points[sipm], result.no_phase_nodes, false,
                                   static_cast<int>(omitted));
      result.leave_one_energy_out[omitted][sipm][1] =
          fit_local_monotone_model(points[sipm], result.phase_nodes, true,
                                   static_cast<int>(omitted));
    }
  }
  return result;
}

std::vector<double> solve_normal_equations(
    std::vector<std::vector<double>> matrix, std::vector<double> rhs) {
  const std::size_t size = rhs.size();
  if (matrix.size() != size) {
    throw std::invalid_argument("normal-equation matrix size mismatch");
  }
  for (std::size_t column_index = 0U; column_index < size; ++column_index) {
    std::size_t pivot = column_index;
    for (std::size_t row = column_index + 1U; row < size; ++row) {
      if (std::abs(matrix[row][column_index]) >
          std::abs(matrix[pivot][column_index])) {
        pivot = row;
      }
    }
    if (std::abs(matrix[pivot][column_index]) < 1.0e-14) {
      throw std::runtime_error("singular robust-regression normal matrix");
    }
    std::swap(matrix[pivot], matrix[column_index]);
    std::swap(rhs[pivot], rhs[column_index]);
    const double diagonal = matrix[column_index][column_index];
    for (std::size_t column = column_index; column < size; ++column) {
      matrix[column_index][column] /= diagonal;
    }
    rhs[column_index] /= diagonal;
    for (std::size_t row = 0U; row < size; ++row) {
      if (row == column_index) {
        continue;
      }
      const double factor = matrix[row][column_index];
      for (std::size_t column = column_index; column < size; ++column) {
        matrix[row][column] -= factor * matrix[column_index][column];
      }
      rhs[row] -= factor * rhs[column_index];
    }
  }
  return rhs;
}

QuadraticCalibration fit_eventwise_model(
    const std::vector<EventwisePoint>& all_points, const bool phase_aware,
    const int excluded_run = -1) {
  std::vector<EventwisePoint> points;
  points.reserve(all_points.size());
  std::vector<double> tot_values;
  for (const EventwisePoint& point : all_points) {
    if (point.run_index == excluded_run ||
        point.tot >= static_cast<double>(high_energy_tot::kTotUpperCode) ||
        !(point.target > 0.0) || !std::isfinite(point.target)) {
      continue;
    }
    points.push_back(point);
    tot_values.push_back(point.tot);
  }
  if (points.size() < 500U) {
    throw std::runtime_error("too few uncensored event-level ToT points");
  }
  QuadraticCalibration model;
  model.phase_aware = phase_aware;
  model.entries = static_cast<long long>(points.size());
  model.minimum_tot = high_energy_tot::quantile(tot_values, 0.002);
  model.maximum_tot = high_energy_tot::quantile(tot_values, 0.998);
  model.x0 = high_energy_tot::quantile(tot_values, 0.5);
  model.xscale = 0.5 * (model.maximum_tot - model.minimum_tot);
  if (!(model.xscale > 0.0)) {
    throw std::runtime_error("degenerate event-level ToT range");
  }

  const auto feature = [&model, phase_aware](const EventwisePoint& point,
                                             const bool quadratic) {
    const double z = (point.tot - model.x0) / model.xscale;
    std::array<double, 5> result{{1.0, z, quadratic ? z * z : 0.0, 0.0, 0.0}};
    if (phase_aware) {
      result[3] = point.sample == 5 ? 1.0 : 0.0;
      result[4] = point.sample >= 7 ? 1.0 : 0.0;
    }
    return result;
  };

  const auto regress = [&](const bool quadratic) {
    const std::size_t parameter_count = phase_aware ? 5U : 3U;
    std::vector<double> weights(points.size(), 1.0);
    std::vector<double> parameters(parameter_count, 0.0);
    for (int iteration = 0; iteration < 12; ++iteration) {
      std::vector<std::vector<double>> normal(
          parameter_count, std::vector<double>(parameter_count, 0.0));
      std::vector<double> rhs(parameter_count, 0.0);
      for (std::size_t row = 0U; row < points.size(); ++row) {
        const auto values = feature(points[row], quadratic);
        for (std::size_t first = 0U; first < parameter_count; ++first) {
          rhs[first] += weights[row] * values[first] * points[row].target;
          for (std::size_t second = 0U; second < parameter_count; ++second) {
            normal[first][second] +=
                weights[row] * values[first] * values[second];
          }
        }
      }
      const double ridge = 1.0e-9 * normal[0][0];
      for (std::size_t parameter = 1U; parameter < parameter_count;
           ++parameter) {
        normal[parameter][parameter] += ridge;
      }
      parameters = solve_normal_equations(std::move(normal), std::move(rhs));
      std::vector<double> residuals;
      residuals.reserve(points.size());
      for (const EventwisePoint& point : points) {
        const auto values = feature(point, quadratic);
        double prediction = 0.0;
        for (std::size_t parameter = 0U; parameter < parameter_count;
             ++parameter) {
          prediction += parameters[parameter] * values[parameter];
        }
        residuals.push_back(point.target - prediction);
      }
      const double center = median(residuals);
      std::vector<double> absolute;
      absolute.reserve(residuals.size());
      for (const double residual : residuals) {
        absolute.push_back(std::abs(residual - center));
      }
      const double sigma = 1.4826 * median(std::move(absolute));
      if (!(sigma > 0.0)) {
        break;
      }
      const double threshold = 1.5 * sigma;
      for (std::size_t row = 0U; row < residuals.size(); ++row) {
        const double magnitude = std::abs(residuals[row] - center);
        weights[row] = magnitude <= threshold ? 1.0 : threshold / magnitude;
      }
    }
    return parameters;
  };

  std::vector<double> parameters = regress(true);
  const double z_low = (model.minimum_tot - model.x0) / model.xscale;
  const double z_high = (model.maximum_tot - model.x0) / model.xscale;
  if (parameters[1] + 2.0 * parameters[2] * z_low <= 0.0 ||
      parameters[1] + 2.0 * parameters[2] * z_high <= 0.0) {
    parameters = regress(false);
    model.quadratic = false;
  }
  for (std::size_t index = 0U; index < parameters.size(); ++index) {
    model.coefficient[index] = parameters[index];
  }
  model.valid = true;

  std::vector<double> residuals;
  std::vector<double> fractional;
  for (const EventwisePoint& point : points) {
    const double prediction = model.evaluate(point.tot, point.sample);
    residuals.push_back(point.target - prediction);
    fractional.push_back(std::abs(point.target - prediction) / point.target);
  }
  model.robust_residual = robust_sigma(residuals);
  model.mean_absolute_fractional_residual = mean(fractional);
  return model;
}

std::array<std::array<QuadraticCalibration, 2>, kSipms>
build_eventwise_calibrations(
    const std::vector<RunConfig>& runs,
    const std::vector<std::array<CalibrationAccumulator, kSipms>>& accumulators) {
  std::array<std::array<QuadraticCalibration, 2>, kSipms> result{};
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    std::vector<EventwisePoint> points;
    for (std::size_t run_index = 0U; run_index < runs.size(); ++run_index) {
      const CalibrationAccumulator& source =
          accumulators[run_index][static_cast<std::size_t>(sipm)];
      for (std::size_t index = 0U; index < source.tot.size(); ++index) {
        points.push_back({source.tot[index], source.target[index],
                          source.sample[index],
                          static_cast<int>(run_index)});
      }
    }
    for (int phase = 0; phase < 2; ++phase) {
      QuadraticCalibration model = fit_eventwise_model(points, phase == 1);
      std::vector<double> loeo_errors;
      // The quadratic is retained only as a historical comparison in a dense
      // scan.  Its O(N_runs) leave-one-run refits are unnecessary there; the
      // selected local model below performs grouped energy cross-validation.
      const std::size_t loeo_runs = runs.size() <= 8U ? runs.size() : 0U;
      for (std::size_t omitted = 0U; omitted < loeo_runs; ++omitted) {
        std::size_t omitted_entries = 0U;
        for (const EventwisePoint& point : points) {
          omitted_entries += point.run_index == static_cast<int>(omitted);
        }
        if (omitted_entries < 20U) {
          continue;
        }
        const QuadraticCalibration reduced = fit_eventwise_model(
            points, phase == 1, static_cast<int>(omitted));
        std::vector<double> predicted;
        std::vector<double> target;
        for (const EventwisePoint& point : points) {
          if (point.run_index != static_cast<int>(omitted)) {
            continue;
          }
          predicted.push_back(reduced.evaluate(point.tot, point.sample));
          target.push_back(point.target);
        }
        if (!predicted.empty()) {
          const double target_median = median(target);
          loeo_errors.push_back(std::abs(median(predicted) - target_median) /
                                target_median);
        }
      }
      model.loeo_mean_absolute_fractional_error =
          loeo_errors.empty() ? std::numeric_limits<double>::quiet_NaN()
                              : mean(loeo_errors);
      result[static_cast<std::size_t>(sipm)][static_cast<std::size_t>(phase)] =
          model;
    }
  }
  return result;
}

double robust_sigma(const std::vector<double>& values) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return 0.5 * (high_energy_tot::quantile(values, 0.84) -
                high_energy_tot::quantile(values, 0.16));
}

double median(std::vector<double> values) {
  return high_energy_tot::quantile(std::move(values), 0.5);
}

double mean(const std::vector<double>& values) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::accumulate(values.begin(), values.end(), 0.0) /
         static_cast<double>(values.size());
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

std::unique_ptr<TH1D> make_and_fit_histogram(const std::vector<double>& values,
                                             const std::string& name,
                                             const std::string& title,
                                             PeakFit& fit) {
  double low = values.empty() ? 0.0 : high_energy_tot::quantile(values, 0.001);
  double high =
      values.empty() ? 1.0 : high_energy_tot::quantile(values, 0.999);
  if (!(high > low)) {
    const double center = low;
    low = center - 0.5;
    high = center + 0.5;
  }
  const double margin = 0.03 * (high - low);
  low -= margin;
  high += margin;
  std::unique_ptr<TH1D> histogram(
      new TH1D(name.c_str(), title.c_str(), 120, low, high));
  histogram->SetDirectory(nullptr);
  for (const double value : values) {
    histogram->Fill(value);
  }
  if (values.size() >= 100U) {
    fit = fit_peak(*histogram, name + "_gaussian");
  }
  return histogram;
}

PeakFit fit_fixed_range(TH1D& histogram, const std::string& function_name,
                        const PeakFit& anchor) {
  PeakFit result;
  result.fit_low = anchor.fit_low;
  result.fit_high = anchor.fit_high;
  TF1 fit(function_name.c_str(), "gaus", result.fit_low, result.fit_high);
  double height = 0.0;
  for (int bin = histogram.FindBin(result.fit_low);
       bin <= histogram.FindBin(result.fit_high); ++bin) {
    height = std::max(height, histogram.GetBinContent(bin));
  }
  fit.SetParameters(height, anchor.mean, anchor.sigma);
  fit.SetParLimits(0, 0.0, 10.0 * std::max(1.0, height));
  fit.SetParLimits(1, anchor.mean - 0.5 * anchor.sigma,
                   anchor.mean + 0.5 * anchor.sigma);
  fit.SetParLimits(2, 0.5 * anchor.sigma, 1.5 * anchor.sigma);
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

std::pair<double, double> leave_one_energy_out(
    const std::vector<double>& x, const std::vector<double>& y) {
  if (x.size() != y.size() || x.size() < 4U) {
    return {std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::quiet_NaN()};
  }
  std::vector<double> pchip_errors;
  std::vector<double> linear_errors;
  for (std::size_t omitted = 0U; omitted < x.size(); ++omitted) {
    std::vector<double> reduced_x;
    std::vector<double> reduced_y;
    for (std::size_t index = 0U; index < x.size(); ++index) {
      if (index != omitted) {
        reduced_x.push_back(x[index]);
        reduced_y.push_back(y[index]);
      }
    }
    const high_energy_tot::MonotoneCubic pchip(reduced_x, reduced_y);
    const high_energy_tot::PiecewiseLinear linear(reduced_x, reduced_y);
    pchip_errors.push_back(std::abs(pchip.evaluate(x[omitted]) - y[omitted]) /
                            y[omitted]);
    linear_errors.push_back(std::abs(linear.evaluate(x[omitted]) - y[omitted]) /
                             y[omitted]);
  }
  return {mean(pchip_errors), mean(linear_errors)};
}

void first_pass(
    const Options& options, const std::vector<RunConfig>& runs,
    const DetectorConfig& detector, const double adc_scale,
    std::vector<RunAudit>& audits,
    std::vector<std::array<CalibrationAccumulator, kSipms>>& accumulators) {
  audits.resize(runs.size());
  accumulators.resize(runs.size());
  for (std::size_t run_index = 0U; run_index < runs.size(); ++run_index) {
    const RunConfig& run = runs[run_index];
    EventReader reader(run, options.tree, options.max_events);
    RunAudit& audit = audits[run_index];
    audit.raw_entries = reader.raw_entries();
    audit.input_entries = reader.full_entries();
    audit.timestamp_drops = reader.timestamp_drops();
    audit.analyzed_entries = reader.entries();
    std::array<Measurement, kDetectorChannels> measurements{};
    for (Long64_t entry = 0; entry < reader.entries(); ++entry) {
      if (!reader.read(entry)) {
        throw std::runtime_error("failed to read " + run.input + " entry " +
                                 std::to_string(entry));
      }
      bool bad_channel = false;
      bool hamming = false;
      bool multiple_tot = false;
      int central_tot_count = 0;
      bool any_ring_tot = false;
      bool any_ring_pulse_like = false;
      for (const int detector_channel : detector.cluster_channels) {
        const ChannelConfig& channel = detector.channels[detector_channel];
        Measurement& measurement = measurements[detector_channel];
        measurement = measure_channel(
            reader, channel, adc_scale, detector.neighbor_window_start,
            detector.neighbor_window_end);
        bad_channel = bad_channel || !measurement.good;
        hamming = hamming || measurement.hamming;
        multiple_tot = multiple_tot || measurement.tot.multiple();
        ChannelAudit& channel_audit = audit.channels[detector_channel];
        ++channel_audit.events;
        if (!measurement.tot.present()) {
          ++channel_audit.no_tot;
          channel_audit.adc_saturated_no_tot += measurement.saturated;
        } else if (measurement.tot.single()) {
          ++channel_audit.single_tot;
          channel_audit.single_values.push_back(
              static_cast<double>(measurement.tot.value));
          ++channel_audit.sample_counts[measurement.tot.sample];
          channel_audit.capped_tot += measurement.tot.capped();
          channel_audit.non_nominal_sample +=
              !measurement.tot.in_nominal_samples();
          channel_audit.adc_saturated_with_tot += measurement.saturated;
          if (channel.crystal == kCentralCrystal) {
            ++central_tot_count;
            ++audit.central_sample_counts[measurement.tot.sample];
          } else {
            any_ring_tot = true;
            ++audit.ring_sample_counts[measurement.tot.sample];
            if (measurement.tot.in_nominal_samples() &&
                measurement.tot.value > 256U) {
              any_ring_pulse_like = true;
            }
          }
        } else {
          ++channel_audit.multiple_tot;
        }
      }
      audit.any_central_tot += central_tot_count > 0;
      audit.all_central_tot += central_tot_count == kSipms;
      audit.any_ring_tot += any_ring_tot;
      audit.any_ring_pulse_like_tot += any_ring_pulse_like;
      audit.any_multiple_tot += multiple_tot;
      const bool base_quality =
          reader.num_samples() >= static_cast<UInt_t>(kSamples) &&
          !bad_channel && !hamming;
      audit.base_quality_fail += !base_quality;
      if (!base_quality || multiple_tot ||
          !is_calibration_training(reader.trigger_id()) ||
          !run.calibrate_tot) {
        continue;
      }

      bool ring_is_adc = true;
      std::array<double, kCrystals> ring_crystal_energy{};
      for (const int detector_channel : detector.ring_channels) {
        const ChannelConfig& channel = detector.channels[detector_channel];
        const Measurement& measurement = measurements[detector_channel];
        if (measurement.tot.single()) {
          // The ADC waveform is circuit-disrupted whenever ToT is present.
          // Such events cannot define an ADC/ToT overlap or the neighbor target.
          ring_is_adc = false;
        } else if (measurement.saturated) {
          ring_is_adc = false;
        } else {
          ring_crystal_energy[channel.crystal] += measurement.adc_energy;
        }
      }

      double ring_adc_energy = 0.0;
      if (ring_is_adc) {
        for (const int crystal : detector.crystals) {
          if (crystal == kCentralCrystal) {
            continue;
          }
          ring_adc_energy += detector.correction[crystal] *
                             ring_crystal_energy[crystal];
        }
      }
      const double target_per_channel =
          (run.energy - ring_adc_energy) / static_cast<double>(kSipms);
      for (std::size_t sipm = 0U; sipm < detector.central_channels.size();
           ++sipm) {
        const int detector_channel = detector.central_channels[sipm];
        const Measurement& measurement = measurements[detector_channel];
        if (!ring_is_adc || !measurement.tot.single() ||
            !(target_per_channel > 0.0) ||
            (detector.crystals.size() == kCluster.size() &&
             target_per_channel > 1.2 * run.energy / kSipms)) {
          continue;
        }
        CalibrationAccumulator& accumulator =
            accumulators[run_index][sipm];
        accumulator.tot.push_back(static_cast<double>(measurement.tot.value));
        accumulator.target.push_back(target_per_channel);
        accumulator.sample.push_back(measurement.tot.sample);
      }
    }
    std::cout << "First pass Run " << run.run << ": " << reader.entries()
              << " aligned events, central ToT in " << audit.any_central_tot
              << ", neighbor ToT in " << audit.any_ring_tot
              << ", calibration points for SiPM 0 "
              << accumulators[run_index][0].tot.size() << '\n';
  }
}

std::array<ChannelCalibration, kSipms> build_central_calibration(
    const std::vector<RunConfig>& runs,
    const DetectorConfig& detector,
    const std::vector<std::array<CalibrationAccumulator, kSipms>>& accumulators) {
  std::array<ChannelCalibration, kSipms> result{};
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    ChannelCalibration& calibration = result[static_cast<std::size_t>(sipm)];
    calibration.detector =
        detector.central_channels[static_cast<std::size_t>(sipm)];
    calibration.sipm = sipm;
    for (std::size_t run_index = 0U; run_index < runs.size(); ++run_index) {
      const CalibrationAccumulator& accumulator =
          accumulators[run_index][static_cast<std::size_t>(sipm)];
      if (accumulator.tot.size() != accumulator.target.size()) {
        throw std::runtime_error("central ToT calibration size mismatch");
      }
      if (accumulator.tot.size() < 100U) {
        continue;
      }
      CalibrationNode node;
      node.run = runs[run_index].run;
      node.beam_energy = runs[run_index].energy;
      node.entries = static_cast<long long>(accumulator.tot.size());
      node.tot = median(accumulator.tot);
      node.tot_spread = robust_sigma(accumulator.tot);
      node.target = median(accumulator.target);
      node.raw_target = node.target;
      node.target_spread = robust_sigma(accumulator.target);
      node.capped_fraction =
          static_cast<double>(std::count(accumulator.tot.begin(),
                                         accumulator.tot.end(),
                                         static_cast<double>(
                                             high_energy_tot::kTotUpperCode))) /
          static_cast<double>(accumulator.tot.size());
      calibration.nodes.push_back(node);
    }
    std::sort(calibration.nodes.begin(), calibration.nodes.end(),
              [](const CalibrationNode& first, const CalibrationNode& second) {
                return first.tot < second.tot;
              });
    std::vector<CalibrationNode> unique_nodes;
    for (const CalibrationNode& node : calibration.nodes) {
      if (unique_nodes.empty() || node.tot > unique_nodes.back().tot) {
        unique_nodes.push_back(node);
        continue;
      }
      CalibrationNode& merged = unique_nodes.back();
      const double total = static_cast<double>(merged.entries + node.entries);
      merged.target = (merged.entries * merged.target +
                       node.entries * node.target) /
                      total;
      merged.raw_target = merged.target;
      merged.entries += node.entries;
    }
    calibration.nodes = std::move(unique_nodes);
    if (calibration.nodes.size() < 4U) {
      throw std::runtime_error("fewer than four legacy ToT anchors for SiPM " +
                               std::to_string(sipm));
    }
    std::vector<double> x;
    std::vector<double> raw_y;
    std::vector<double> weights;
    for (const CalibrationNode& node : calibration.nodes) {
      x.push_back(node.tot);
      raw_y.push_back(node.target);
      weights.push_back(static_cast<double>(node.entries));
    }
    const std::vector<double> adjusted_y =
        isotonic_non_decreasing(raw_y, weights);
    for (std::size_t index = 0U; index < adjusted_y.size(); ++index) {
      calibration.nodes[index].target = adjusted_y[index];
    }
    calibration.pchip = high_energy_tot::MonotoneCubic(x, adjusted_y);
    calibration.linear = high_energy_tot::PiecewiseLinear(x, adjusted_y);
    const auto loeo = leave_one_energy_out(x, adjusted_y);
    calibration.loeo_pchip_abs_fraction = loeo.first;
    calibration.loeo_linear_abs_fraction = loeo.second;

  }
  return result;
}

std::vector<EventRecord> second_pass(
    const Options& options, const std::vector<RunConfig>& runs,
    const DetectorConfig& detector, const double adc_scale,
    const std::array<ChannelCalibration, kSipms>& central_calibration,
    const std::array<std::array<QuadraticCalibration, 2>, kSipms>&
        eventwise_calibration,
    const LocalCalibrationSet& local_calibration,
    std::vector<RunResult>& results) {
  results.resize(runs.size());
  std::vector<EventRecord> records;
  for (std::size_t run_index = 0U; run_index < runs.size(); ++run_index) {
    const RunConfig& run = runs[run_index];
    RunResult& run_result = results[run_index];
    run_result.config = run;
    EventReader reader(run, options.tree, options.max_events);
    records.reserve(records.size() + static_cast<std::size_t>(reader.entries()));
    std::array<Measurement, kDetectorChannels> measurements{};
    for (Long64_t entry = 0; entry < reader.entries(); ++entry) {
      if (!reader.read(entry)) {
        throw std::runtime_error("failed second-pass read of " + run.input);
      }
      EventRecord record;
      record.run = run.run;
      record.beam_energy = run.energy;
      record.trigger_id = reader.trigger_id();
      record.output_event = reader.event_number();
      record.training = is_calibration_training(reader.trigger_id());
      bool bad_channel = false;
      bool hamming = false;
      bool multiple_tot = false;
      for (const int detector_channel : detector.cluster_channels) {
        const ChannelConfig& channel = detector.channels[detector_channel];
        Measurement& measurement = measurements[detector_channel];
        measurement = measure_channel(
            reader, channel, adc_scale, detector.neighbor_window_start,
            detector.neighbor_window_end);
        bad_channel = bad_channel || !measurement.good;
        hamming = hamming || measurement.hamming;
        multiple_tot = multiple_tot || measurement.tot.multiple();
      }
      if (reader.num_samples() < static_cast<UInt_t>(kSamples)) {
        record.rejection = Rejection::kNumSamples;
      } else if (bad_channel) {
        record.rejection = Rejection::kBadChannel;
      } else if (hamming) {
        record.rejection = Rejection::kHamming;
      } else if (multiple_tot) {
        record.rejection = Rejection::kMultipleTot;
      }

      std::array<double, kCrystals> pchip_crystal{};
      std::array<double, kCrystals> linear_crystal{};
      std::array<double, kCrystals> eventwise_crystal{};
      std::array<double, kCrystals> phase_crystal{};
      std::array<double, kCrystals> local_crystal{};
      std::array<double, kCrystals> local_phase_crystal{};
      std::array<double, kCrystals> local_loeo_crystal{};
      std::array<double, kCrystals> local_phase_loeo_crystal{};
      bool eventwise_valid = record.rejection == Rejection::kSelected;
      if (record.rejection == Rejection::kSelected) {
        for (std::size_t sipm = 0U;
             sipm < detector.central_channels.size(); ++sipm) {
          const int detector_channel = detector.central_channels[sipm];
          const Measurement& measurement = measurements[detector_channel];
          const high_energy_tot::HybridMode mode =
              high_energy_tot::choose_hybrid_mode(measurement.tot,
                                                  measurement.saturated);
          if (mode == high_energy_tot::HybridMode::kInvalidSaturatedAdc) {
            record.rejection = Rejection::kSaturatedAdcWithoutTot;
            break;
          }
          if (mode == high_energy_tot::HybridMode::kInvalidMultipleTot) {
            record.rejection = Rejection::kMultipleTot;
            break;
          }
          double pchip_energy = measurement.adc_energy;
          double linear_energy = measurement.adc_energy;
          double eventwise_energy = measurement.adc_energy;
          double phase_energy = measurement.adc_energy;
          double local_energy = measurement.adc_energy;
          double local_phase_energy = measurement.adc_energy;
          double local_loeo_energy = measurement.adc_energy;
          double local_phase_loeo_energy = measurement.adc_energy;
          if (mode == high_energy_tot::HybridMode::kTot) {
            ++record.central_tot_channels;
            record.non_nominal_tot_channels +=
                !measurement.tot.in_nominal_samples();
            record.capped_tot_channels += measurement.tot.capped();
            pchip_energy = central_calibration[sipm].pchip.evaluate(
                static_cast<double>(measurement.tot.value));
            linear_energy = central_calibration[sipm].linear.evaluate(
                static_cast<double>(measurement.tot.value));
            eventwise_energy = eventwise_calibration[sipm][0].evaluate(
                static_cast<double>(measurement.tot.value),
                measurement.tot.sample);
            phase_energy = eventwise_calibration[sipm][1].evaluate(
                static_cast<double>(measurement.tot.value),
                measurement.tot.sample);
            local_energy = local_calibration.full[sipm][0].evaluate(
                static_cast<double>(measurement.tot.value),
                measurement.tot.sample);
            local_phase_energy = local_calibration.full[sipm][1].evaluate(
                static_cast<double>(measurement.tot.value),
                measurement.tot.sample);
            local_loeo_energy =
                local_calibration.leave_one_energy_out[run_index][sipm][0]
                    .evaluate(static_cast<double>(measurement.tot.value),
                              measurement.tot.sample);
            local_phase_loeo_energy =
                local_calibration.leave_one_energy_out[run_index][sipm][1]
                    .evaluate(static_cast<double>(measurement.tot.value),
                              measurement.tot.sample);
            if (!(pchip_energy > 0.0) || !(linear_energy > 0.0) ||
                !std::isfinite(pchip_energy) || !std::isfinite(linear_energy) ||
                !(eventwise_energy > 0.0) || !(phase_energy > 0.0) ||
                !(local_energy > 0.0) || !(local_phase_energy > 0.0) ||
                !(local_loeo_energy > 0.0) ||
                !(local_phase_loeo_energy > 0.0) ||
                !std::isfinite(eventwise_energy) ||
                !std::isfinite(phase_energy) ||
                !std::isfinite(local_energy) ||
                !std::isfinite(local_phase_energy) ||
                !std::isfinite(local_loeo_energy) ||
                !std::isfinite(local_phase_loeo_energy)) {
              record.rejection = Rejection::kInvalidTotCalibration;
              break;
            }
          }
          pchip_crystal[kCentralCrystal] += pchip_energy;
          linear_crystal[kCentralCrystal] += linear_energy;
          eventwise_crystal[kCentralCrystal] += eventwise_energy;
          phase_crystal[kCentralCrystal] += phase_energy;
          local_crystal[kCentralCrystal] += local_energy;
          local_phase_crystal[kCentralCrystal] += local_phase_energy;
          local_loeo_crystal[kCentralCrystal] += local_loeo_energy;
          local_phase_loeo_crystal[kCentralCrystal] +=
              local_phase_loeo_energy;
          record.local_loeo_channel_energy[sipm] =
              detector.correction[kCentralCrystal] * local_loeo_energy;
          record.phase_channel_energy[sipm] = phase_energy;
        }
      }

      if (record.rejection == Rejection::kSelected) {
        for (const int detector_channel : detector.ring_channels) {
          const ChannelConfig& channel = detector.channels[detector_channel];
          const Measurement& measurement = measurements[detector_channel];
          const high_energy_tot::HybridMode mode =
              high_energy_tot::choose_hybrid_mode(measurement.tot,
                                                  measurement.saturated);
          if (mode == high_energy_tot::HybridMode::kInvalidSaturatedAdc) {
            record.rejection = Rejection::kSaturatedAdcWithoutTot;
            break;
          }
          if (mode == high_energy_tot::HybridMode::kInvalidMultipleTot) {
            record.rejection = Rejection::kMultipleTot;
            break;
          }
          double pchip_energy = measurement.adc_energy;
          double linear_energy = measurement.adc_energy;
          if (mode == high_energy_tot::HybridMode::kTot) {
            ++record.ring_tot_channels;
            record.non_nominal_tot_channels +=
                !measurement.tot.in_nominal_samples();
            record.capped_tot_channels += measurement.tot.capped();
            // No independently calibrated neighbor-ToT response is available,
            // and its same-event ADC is invalid. Reject instead of combining
            // the incompatible measurements.
            record.rejection = Rejection::kInvalidTotCalibration;
            eventwise_valid = false;
            break;
          }
          pchip_crystal[channel.crystal] += pchip_energy;
          linear_crystal[channel.crystal] += linear_energy;
          if (mode == high_energy_tot::HybridMode::kAdc) {
            eventwise_crystal[channel.crystal] += measurement.adc_energy;
            phase_crystal[channel.crystal] += measurement.adc_energy;
            local_crystal[channel.crystal] += measurement.adc_energy;
            local_phase_crystal[channel.crystal] += measurement.adc_energy;
            local_loeo_crystal[channel.crystal] += measurement.adc_energy;
            local_phase_loeo_crystal[channel.crystal] +=
                measurement.adc_energy;
          }
        }
      }

      if (record.rejection == Rejection::kSelected) {
        double pchip_total = 0.0;
        double linear_total = 0.0;
        double eventwise_total = 0.0;
        double phase_total = 0.0;
        double local_total = 0.0;
        double local_phase_total = 0.0;
        double local_loeo_total = 0.0;
        double local_phase_loeo_total = 0.0;
        for (const int crystal : detector.crystals) {
          const double correction = detector.correction[crystal];
          if (!(correction > 0.0) || !std::isfinite(correction)) {
            throw std::runtime_error("invalid correction for crystal " +
                                     std::to_string(crystal));
          }
          pchip_total += correction * pchip_crystal[crystal];
          linear_total += correction * linear_crystal[crystal];
          eventwise_total += correction * eventwise_crystal[crystal];
          phase_total += correction * phase_crystal[crystal];
          local_total += correction * local_crystal[crystal];
          local_phase_total += correction * local_phase_crystal[crystal];
          local_loeo_total += correction * local_loeo_crystal[crystal];
          local_phase_loeo_total +=
              correction * local_phase_loeo_crystal[crystal];
        }
        record.central_energy =
            detector.correction[kCentralCrystal] *
            pchip_crystal[kCentralCrystal];
        record.ring_energy = pchip_total - record.central_energy;
        record.energy_pchip = pchip_total;
        record.energy_linear = linear_total;
        record.eventwise_valid = eventwise_valid && eventwise_total > 0.0 &&
                                 phase_total > 0.0 &&
                                 local_total > 0.0 &&
                                 local_phase_total > 0.0 &&
                                 local_loeo_total > 0.0 &&
                                 local_phase_loeo_total > 0.0 &&
                                 std::isfinite(eventwise_total) &&
                                 std::isfinite(phase_total) &&
                                 std::isfinite(local_total) &&
                                 std::isfinite(local_phase_total) &&
                                 std::isfinite(local_loeo_total) &&
                                 std::isfinite(local_phase_loeo_total);
        record.all_central_tot = record.central_tot_channels == kSipms;
        record.energy_eventwise = eventwise_total;
        record.energy_phase_aware = phase_total;
        record.energy_local = local_total;
        record.energy_local_phase = local_phase_total;
        record.energy_local_loeo = local_loeo_total;
        record.energy_local_phase_loeo = local_phase_loeo_total;
        double cog_signal = 0.0;
        for (const int crystal : detector.crystals) {
          cog_signal += std::max(
              0.0, detector.correction[crystal] *
                       local_loeo_crystal[crystal]);
        }
        double cog_weight = 0.0;
        double cog_x_sum = 0.0;
        double cog_y_sum = 0.0;
        if (cog_signal > 0.0) {
          for (const int crystal : detector.crystals) {
            const double signal = std::max(
                0.0, detector.correction[crystal] *
                         local_loeo_crystal[crystal]);
            if (!(signal > 0.0)) {
              continue;
            }
            const double weight =
                std::max(0.0, 4.0 + std::log(signal / cog_signal));
            cog_weight += weight;
            cog_x_sum += static_cast<double>(crystal % 5) * weight;
            cog_y_sum += static_cast<double>(crystal / 5) * weight;
          }
        }
        if (cog_weight > 0.0) {
          record.cog_valid = true;
          record.cog_x = cog_x_sum / cog_weight;
          record.cog_y = cog_y_sum / cog_weight;
        }
        record.phase_central_energy =
            detector.correction[kCentralCrystal] *
            phase_crystal[kCentralCrystal];
        record.phase_neighbor_energy =
            phase_total - record.phase_central_energy;
        if (!(pchip_total > 0.0) || !(linear_total > 0.0) ||
            !std::isfinite(pchip_total) || !std::isfinite(linear_total)) {
          record.rejection = Rejection::kNonFiniteEnergy;
        }
      }

      ++run_result.rejection_counts[static_cast<std::size_t>(record.rejection)];
      if (record.rejection == Rejection::kSelected) {
        if (record.training) {
          run_result.pchip_training.push_back(record.energy_pchip);
        } else {
          run_result.pchip_validation.push_back(record.energy_pchip);
          run_result.linear_validation.push_back(record.energy_linear);
          if (record.ring_tot_channels == 0) {
            run_result.ring_veto_validation.push_back(record.energy_linear);
          }
          if (record.capped_tot_channels == 0) {
            run_result.cap_veto_validation.push_back(record.energy_linear);
          }
          if (record.eventwise_valid) {
            run_result.eventwise_validation.push_back(record.energy_eventwise);
            run_result.phase_validation.push_back(record.energy_phase_aware);
            run_result.local_validation.push_back(record.energy_local);
            run_result.local_phase_validation.push_back(
                record.energy_local_phase);
            run_result.local_loeo_validation.push_back(
                record.energy_local_loeo);
            run_result.local_phase_loeo_validation.push_back(
                record.energy_local_phase_loeo);
            if (record.all_central_tot) {
              run_result.phase_all16_validation.push_back(
                  record.energy_phase_aware);
              run_result.local_loeo_all16_validation.push_back(
                  record.energy_local_loeo);
              if (record.capped_tot_channels == 0) {
                run_result.phase_all16_no_cap_validation.push_back(
                    record.energy_phase_aware);
                run_result.local_loeo_all16_no_cap_validation.push_back(
                    record.energy_local_loeo);
              }
            }
          }
        }
      }
      records.push_back(record);
    }
    std::cout << "Second pass Run " << run.run << ": "
              << run_result.pchip_validation.size()
              << " held-out hybrid events\n";
  }
  return records;
}

std::vector<CovarianceResult> calculate_covariance(
    const std::vector<RunConfig>& runs,
    const std::vector<EventRecord>& records,
    const std::vector<RunResult>& run_results) {
  std::vector<CovarianceResult> results;
  for (std::size_t run_index = 0U; run_index < runs.size(); ++run_index) {
    const RunConfig& run = runs[run_index];
    const PeakFit& core_fit = run_results[run_index].phase_all16_no_cap_fit;
    std::vector<const EventRecord*> selected;
    for (const EventRecord& record : records) {
      if (record.run == run.run && !record.training && record.eventwise_valid &&
          record.all_central_tot && record.capped_tot_channels == 0 &&
          record.energy_phase_aware >= core_fit.fit_low &&
          record.energy_phase_aware <= core_fit.fit_high) {
        selected.push_back(&record);
      }
    }
    CovarianceResult result;
    result.run = run.run;
    result.energy = run.energy;
    result.events = static_cast<long long>(selected.size());
    if (selected.size() < 100U) {
      result.predicted_central_resolution =
          std::numeric_limits<double>::quiet_NaN();
      result.central_neighbor_correlation =
          std::numeric_limits<double>::quiet_NaN();
      results.push_back(result);
      continue;
    }
    for (const EventRecord* event : selected) {
      for (int channel = 0; channel < kSipms; ++channel) {
        result.mean[channel] += event->phase_channel_energy[channel];
      }
      result.mean_central += event->phase_central_energy;
      result.mean_neighbor += event->phase_neighbor_energy;
    }
    for (double& value : result.mean) {
      value /= static_cast<double>(selected.size());
    }
    result.mean_central /= static_cast<double>(selected.size());
    result.mean_neighbor /= static_cast<double>(selected.size());
    for (const EventRecord* event : selected) {
      for (int first = 0; first < kSipms; ++first) {
        const double first_residual =
            event->phase_channel_energy[first] - result.mean[first];
        for (int second = 0; second < kSipms; ++second) {
          result.covariance[first * kSipms + second] +=
              first_residual *
              (event->phase_channel_energy[second] - result.mean[second]);
        }
      }
      const double central_residual =
          event->phase_central_energy - result.mean_central;
      const double neighbor_residual =
          event->phase_neighbor_energy - result.mean_neighbor;
      result.variance_central += central_residual * central_residual;
      result.variance_neighbor += neighbor_residual * neighbor_residual;
      result.central_neighbor_covariance +=
          central_residual * neighbor_residual;
    }
    const double denominator = static_cast<double>(selected.size() - 1U);
    for (double& value : result.covariance) {
      value /= denominator;
    }
    result.variance_central /= denominator;
    result.variance_neighbor /= denominator;
    result.central_neighbor_covariance /= denominator;
    result.variance_total = result.variance_central +
                            result.variance_neighbor +
                            2.0 * result.central_neighbor_covariance;
    const double component_product =
        result.variance_central * result.variance_neighbor;
    result.central_neighbor_correlation =
        component_product > 0.0
            ? result.central_neighbor_covariance /
                  std::sqrt(component_product)
            : std::numeric_limits<double>::quiet_NaN();
    for (int first = 0; first < kSipms; ++first) {
      for (int second = 0; second < kSipms; ++second) {
        const double product =
            result.covariance[first * kSipms + first] *
            result.covariance[second * kSipms + second];
        result.correlation[first * kSipms + second] =
            product > 0.0
                ? result.covariance[first * kSipms + second] /
                      std::sqrt(product)
                : std::numeric_limits<double>::quiet_NaN();
      }
    }

    TMatrixDSym matrix(kSipms);
    for (int first = 0; first < kSipms; ++first) {
      for (int second = 0; second < kSipms; ++second) {
        matrix(first, second) = result.covariance[first * kSipms + second];
      }
      result.trace += result.covariance[first * kSipms + first];
    }
    result.covariance_sum =
        std::accumulate(result.covariance.begin(), result.covariance.end(),
                        0.0);
    result.off_diagonal_fraction =
        result.covariance_sum != 0.0
            ? (result.covariance_sum - result.trace) / result.covariance_sum
            : std::numeric_limits<double>::quiet_NaN();
    const TMatrixDSymEigen decomposition(matrix);
    const TVectorD eigenvalues = decomposition.GetEigenValues();
    double eigen_square_sum = 0.0;
    double largest = 0.0;
    for (int index = 0; index < kSipms; ++index) {
      result.eigenvalue[index] = eigenvalues[index];
      largest = std::max(largest, eigenvalues[index]);
      eigen_square_sum += eigenvalues[index] * eigenvalues[index];
    }
    result.leading_eigen_fraction = result.trace > 0.0 ? largest / result.trace
                                                       : 0.0;
    result.effective_modes = eigen_square_sum > 0.0
                                 ? result.trace * result.trace / eigen_square_sum
                                 : 0.0;
    const double total_mean =
        std::accumulate(result.mean.begin(), result.mean.end(), 0.0);
    result.predicted_central_resolution =
        total_mean > 0.0 && result.covariance_sum > 0.0
            ? std::sqrt(result.covariance_sum) / total_mean
            : std::numeric_limits<double>::quiet_NaN();
    results.push_back(result);
  }
  return results;
}

struct RunHistograms {
  std::unique_ptr<TH1D> pchip;
  std::unique_ptr<TH1D> linear;
  std::unique_ptr<TH1D> ring_veto;
  std::unique_ptr<TH1D> cap_veto;
  std::unique_ptr<TH1D> eventwise;
  std::unique_ptr<TH1D> phase;
  std::unique_ptr<TH1D> phase_all16;
  std::unique_ptr<TH1D> phase_all16_no_cap;
  std::unique_ptr<TH1D> local;
  std::unique_ptr<TH1D> local_phase;
  std::unique_ptr<TH1D> local_loeo;
  std::unique_ptr<TH1D> local_phase_loeo;
  std::unique_ptr<TH1D> local_loeo_all16;
  std::unique_ptr<TH1D> local_loeo_all16_no_cap;
};

std::vector<RunHistograms> fit_run_results(std::vector<RunResult>& results) {
  std::vector<RunHistograms> histograms(results.size());
  for (std::size_t index = 0U; index < results.size(); ++index) {
    RunResult& result = results[index];
    const std::string suffix = std::to_string(result.config.run);
    histograms[index].pchip = make_and_fit_histogram(
        result.pchip_validation, "energy_pchip_run" + suffix,
        "Run " + suffix + ", held-out hybrid PCHIP;Energy [GeV];Events",
        result.pchip_fit);
    histograms[index].linear = make_and_fit_histogram(
        result.linear_validation, "energy_linear_run" + suffix,
        "Run " + suffix + ", held-out hybrid linear;Energy [GeV];Events",
        result.linear_fit);
    histograms[index].ring_veto = make_and_fit_histogram(
        result.ring_veto_validation, "energy_ring_veto_run" + suffix,
        "Run " + suffix + ", no neighbor ToT;Energy [GeV];Events",
        result.ring_veto_fit);
    result.ring_veto_fit = fit_fixed_range(
        *histograms[index].ring_veto,
        std::string(histograms[index].ring_veto->GetName()) + "_gaussian",
        result.linear_fit);
    histograms[index].cap_veto = make_and_fit_histogram(
        result.cap_veto_validation, "energy_cap_veto_run" + suffix,
        "Run " + suffix + ", ToT upper-code veto;Energy [GeV];Events",
        result.cap_veto_fit);
    result.cap_veto_fit = fit_fixed_range(
        *histograms[index].cap_veto,
        std::string(histograms[index].cap_veto->GetName()) + "_gaussian",
        result.linear_fit);
    histograms[index].eventwise = make_and_fit_histogram(
        result.eventwise_validation, "energy_eventwise_run" + suffix,
        "Run " + suffix + ", event-level quadratic;Energy [GeV];Events",
        result.eventwise_fit);
    histograms[index].phase = make_and_fit_histogram(
        result.phase_validation, "energy_phase_run" + suffix,
        "Run " + suffix + ", phase-aware event-level;Energy [GeV];Events",
        result.phase_fit);
    histograms[index].phase_all16 = make_and_fit_histogram(
        result.phase_all16_validation, "energy_phase_all16_run" + suffix,
        "Run " + suffix + ", phase-aware, 16 ToTs;Energy [GeV];Events",
        result.phase_all16_fit);
    histograms[index].phase_all16_no_cap = make_and_fit_histogram(
        result.phase_all16_no_cap_validation,
        "energy_phase_all16_no_cap_run" + suffix,
        "Run " + suffix + ", phase-aware, 16 ToTs, no 4088;Energy [GeV];Events",
        result.phase_all16_no_cap_fit);
    histograms[index].local = make_and_fit_histogram(
        result.local_validation, "energy_local_run" + suffix,
        "Run " + suffix + ", dense local monotone;Energy [GeV];Events",
        result.local_fit);
    histograms[index].local_phase = make_and_fit_histogram(
        result.local_phase_validation, "energy_local_phase_run" + suffix,
        "Run " + suffix + ", dense local + sample;Energy [GeV];Events",
        result.local_phase_fit);
    histograms[index].local_loeo = make_and_fit_histogram(
        result.local_loeo_validation, "energy_local_loeo_run" + suffix,
        "Run " + suffix + ", dense local energy-holdout;Energy [GeV];Events",
        result.local_loeo_fit);
    histograms[index].local_phase_loeo = make_and_fit_histogram(
        result.local_phase_loeo_validation,
        "energy_local_phase_loeo_run" + suffix,
        "Run " + suffix +
            ", dense local + sample, energy-holdout;Energy [GeV];Events",
        result.local_phase_loeo_fit);
    histograms[index].local_loeo_all16 = make_and_fit_histogram(
        result.local_loeo_all16_validation,
        "energy_local_loeo_all16_run" + suffix,
        "Run " + suffix +
            ", dense local energy-holdout, 16 ToTs;Energy [GeV];Events",
        result.local_loeo_all16_fit);
    histograms[index].local_loeo_all16_no_cap = make_and_fit_histogram(
        result.local_loeo_all16_no_cap_validation,
        "energy_local_loeo_all16_no_cap_run" + suffix,
        "Run " + suffix +
            ", dense local holdout, 16 ToTs, no 4088;Energy [GeV];Events",
        result.local_loeo_all16_no_cap_fit);
    if (!result.linear_fit.valid) {
      throw std::runtime_error("nominal energy fit failed for Run " + suffix);
    }
  }
  return histograms;
}

void write_alignment_csv(const std::string& path,
                         const std::vector<RunConfig>& runs,
                         const std::vector<RunAudit>& audits) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "run,energy_gev,raw_entries,aligned_entries,timestamp_drops,"
            "analyzed_entries\n";
  output << std::setprecision(12);
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    output << runs[index].run << ',' << runs[index].energy << ','
           << audits[index].raw_entries << ',' << audits[index].input_entries
           << ',' << audits[index].timestamp_drops << ','
           << audits[index].analyzed_entries << '\n';
  }
}

void write_audit_csv(const std::string& path,
                     const std::vector<RunConfig>& runs,
                     const DetectorConfig& detector,
                     const std::vector<RunAudit>& audits) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "run,energy_gev,detector_channel,crystal,sipm,hardware_channel,"
            "events,no_tot,single_tot,multiple_tot,tot_fraction,capped_tot,"
            "non_nominal_sample,adc_saturated_no_tot,adc_saturated_with_tot,"
            "tot_median,tot_q16,tot_q84";
  for (int sample = 0; sample < kSamples; ++sample) {
    output << ",sample" << sample;
  }
  output << '\n' << std::setprecision(12);
  for (std::size_t run_index = 0U; run_index < runs.size(); ++run_index) {
    for (const int detector_channel : detector.cluster_channels) {
      const ChannelConfig& channel = detector.channels[detector_channel];
      const ChannelAudit& audit = audits[run_index].channels[detector_channel];
      const double fraction = audit.events > 0
                                  ? static_cast<double>(audit.single_tot) /
                                        static_cast<double>(audit.events)
                                  : 0.0;
      const double med = audit.single_values.empty()
                             ? std::numeric_limits<double>::quiet_NaN()
                             : median(audit.single_values);
      const double q16 = audit.single_values.empty()
                             ? std::numeric_limits<double>::quiet_NaN()
                             : high_energy_tot::quantile(audit.single_values,
                                                         0.16);
      const double q84 = audit.single_values.empty()
                             ? std::numeric_limits<double>::quiet_NaN()
                             : high_energy_tot::quantile(audit.single_values,
                                                         0.84);
      output << runs[run_index].run << ',' << runs[run_index].energy << ','
             << detector_channel << ',' << channel.crystal << ','
             << channel.sipm << ',' << channel.hardware << ',' << audit.events
             << ',' << audit.no_tot << ',' << audit.single_tot << ','
             << audit.multiple_tot << ',' << fraction << ','
             << audit.capped_tot << ',' << audit.non_nominal_sample << ','
             << audit.adc_saturated_no_tot << ','
             << audit.adc_saturated_with_tot << ',' << med << ',' << q16
             << ',' << q84;
      for (const long long count : audit.sample_counts) {
        output << ',' << count;
      }
      output << '\n';
    }
  }
}

void write_calibration_csvs(
    const std::string& output_directory,
    const DetectorConfig& detector,
    const std::array<ChannelCalibration, kSipms>& calibration) {
  const std::string points_path =
      output_directory + "/tot_calibration_points.csv";
  std::ofstream points(points_path);
  if (!points) {
    throw std::runtime_error("cannot create " + points_path);
  }
  points << "detector_channel,crystal,sipm,run,beam_energy_gev,entries,"
            "tot_node,tot_robust_sigma,target_energy_per_sipm_gev,"
            "raw_target_energy_per_sipm_gev,target_robust_sigma_gev,"
            "pchip_derivative_gev_per_tot,capped_fraction\n";
  points << std::setprecision(12);
  for (const ChannelCalibration& channel : calibration) {
    for (std::size_t node = 0U; node < channel.nodes.size(); ++node) {
      const CalibrationNode& point = channel.nodes[node];
      points << channel.detector << ',' << kCentralCrystal << ','
             << channel.sipm << ',' << point.run << ',' << point.beam_energy
             << ',' << point.entries << ',' << point.tot << ','
             << point.tot_spread << ',' << point.target << ','
             << point.raw_target << ',' << point.target_spread << ','
             << channel.pchip.derivative()[node] << ','
             << point.capped_fraction << '\n';
    }
  }

  const std::string channels_path =
      output_directory + "/tot_channel_calibration.csv";
  std::ofstream channels(channels_path);
  if (!channels) {
    throw std::runtime_error("cannot create " + channels_path);
  }
  channels << "detector_channel,crystal,sipm,hardware_channel,model,"
              "adc_tot_overlap_used,loeo_pchip_mean_abs_fraction,"
              "loeo_linear_mean_abs_fraction\n";
  channels << std::setprecision(12);
  for (const ChannelCalibration& calibration_channel : calibration) {
    const ChannelConfig& channel =
        detector.channels[calibration_channel.detector];
    channels << channel.detector << ',' << channel.crystal << ','
             << channel.sipm << ',' << channel.hardware
             << ",piecewise_linear_nominal_with_pchip_systematic,"
             << "false,"
             << calibration_channel.loeo_pchip_abs_fraction << ','
             << calibration_channel.loeo_linear_abs_fraction << '\n';
  }

  const std::string ring_path =
      output_directory + "/neighbor_tot_transfer.csv";
  std::ofstream ring(ring_path);
  if (!ring) {
    throw std::runtime_error("cannot create " + ring_path);
  }
  ring << "detector_channel,crystal,sipm,hardware_channel,status\n";
  ring << std::setprecision(12);
  for (const int detector_channel : detector.ring_channels) {
    const ChannelConfig& channel = detector.channels[detector_channel];
    ring << detector_channel << ',' << channel.crystal << ',' << channel.sipm
         << ',' << channel.hardware
         << ",tot_present_event_rejected_adc_invalid\n";
  }
}

void write_eventwise_calibration_csv(
    const std::string& path, const DetectorConfig& detector,
    const std::array<std::array<QuadraticCalibration, 2>, kSipms>& models) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "detector_channel,crystal,sipm,hardware_channel,model,entries,"
            "x0,xscale,minimum_tot,maximum_tot,c0,c1,c2,sample5_offset,"
            "sample7plus_offset,quadratic,robust_residual_gev,"
            "mean_absolute_fractional_residual,"
            "loeo_mean_absolute_fractional_error\n";
  output << std::setprecision(12);
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    const int detector_channel = 16 * kCentralCrystal + sipm;
    const ChannelConfig& channel = detector.channels[detector_channel];
    for (int phase = 0; phase < 2; ++phase) {
      const QuadraticCalibration& model = models[sipm][phase];
      output << detector_channel << ',' << channel.crystal << ',' << sipm
             << ',' << channel.hardware << ','
             << (phase == 0 ? "eventwise_quadratic"
                            : "eventwise_quadratic_phase_aware")
             << ',' << model.entries << ',' << model.x0 << ',' << model.xscale
             << ',' << model.minimum_tot << ',' << model.maximum_tot;
      for (const double coefficient : model.coefficient) {
        output << ',' << coefficient;
      }
      output << ',' << model.quadratic << ',' << model.robust_residual << ','
             << model.mean_absolute_fractional_residual << ','
             << model.loeo_mean_absolute_fractional_error << '\n';
    }
  }
}

void write_local_calibration_csvs(
    const std::string& output_directory, const DetectorConfig& detector,
    const LocalCalibrationSet& calibration) {
  const std::string nodes_path =
      output_directory + "/dense_tot_calibration_nodes.csv";
  std::ofstream nodes(nodes_path);
  if (!nodes) {
    throw std::runtime_error("cannot create " + nodes_path);
  }
  nodes << "detector_channel,crystal,sipm,hardware_channel,phase_aware,"
           "requested_nodes,node_index,node_entries,tot_node,"
           "energy_per_sipm_gev,derivative_gev_per_tot,sample5_offset_gev,"
           "sample7plus_offset_gev\n"
        << std::setprecision(12);
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    const int detector_channel = detector.central_channels[sipm];
    const ChannelConfig& channel = detector.channels[detector_channel];
    for (int phase = 0; phase < 2; ++phase) {
      const LocalMonotoneCalibration& model = calibration.full[sipm][phase];
      for (std::size_t node = 0U; node < model.pchip.x().size(); ++node) {
        nodes << detector_channel << ',' << channel.crystal << ',' << sipm
              << ',' << channel.hardware << ',' << model.phase_aware << ','
              << model.requested_nodes << ',' << node << ','
              << model.node_entries[node] << ',' << model.pchip.x()[node]
              << ',' << model.pchip.y()[node] << ','
              << model.pchip.derivative()[node] << ','
              << model.sample5_offset << ',' << model.sample7plus_offset
              << '\n';
      }
    }
  }

  const std::string models_path =
      output_directory + "/dense_tot_channel_calibration.csv";
  std::ofstream models(models_path);
  if (!models) {
    throw std::runtime_error("cannot create " + models_path);
  }
  models << "detector_channel,crystal,sipm,hardware_channel,phase_aware,"
            "requested_nodes,actual_nodes,entries,minimum_tot,maximum_tot,"
            "sample5_offset_gev,sample7plus_offset_gev,robust_residual_gev,"
            "mean_absolute_fractional_residual,response_model,"
            "response_center,response_scale,response_minimum,response_maximum,"
            "response_c0,response_c1,response_c2,curvature_penalty,"
            "affine_fallback\n"
         << std::setprecision(12);
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    const int detector_channel = detector.central_channels[sipm];
    const ChannelConfig& channel = detector.channels[detector_channel];
    for (int phase = 0; phase < 2; ++phase) {
      const LocalMonotoneCalibration& model = calibration.full[sipm][phase];
      models << detector_channel << ',' << channel.crystal << ',' << sipm
             << ',' << channel.hardware << ',' << model.phase_aware << ','
             << model.requested_nodes << ',' << model.pchip.x().size() << ','
             << model.entries << ',' << model.pchip.x().front() << ','
             << model.pchip.x().back() << ',' << model.sample5_offset << ','
             << model.sample7plus_offset << ',' << model.robust_residual << ','
             << model.mean_absolute_fractional_residual
             << ",ridge_regularized_monotone_quadratic,"
             << model.response_center << ',' << model.response_scale << ','
             << model.response_minimum << ',' << model.response_maximum << ','
             << model.response_coefficient[0] << ','
             << model.response_coefficient[1] << ','
             << model.response_coefficient[2] << ','
             << model.response_curvature_penalty << ','
             << model.response_affine_fallback << '\n';
    }
  }

  const std::string selection_path =
      output_directory + "/calibration_model_selection.csv";
  std::ofstream selection(selection_path);
  if (!selection) {
    throw std::runtime_error("cannot create " + selection_path);
  }
  selection << "requested_nodes,phase_aware,median_absolute_fractional_bias,"
               "p90_absolute_fractional_bias,score,selected\n"
            << std::setprecision(12);
  for (const LocalModelSelection& candidate : calibration.scan) {
    const bool selected =
        candidate.requested_nodes ==
        (candidate.phase_aware ? calibration.phase_nodes
                               : calibration.no_phase_nodes);
    selection << candidate.requested_nodes << ',' << candidate.phase_aware
              << ',' << candidate.median_absolute_fractional_bias << ','
              << candidate.p90_absolute_fractional_bias << ','
              << candidate.score << ',' << selected << '\n';
  }

  const std::string response_path =
      output_directory + "/dense_tot_response_closure_nodes.csv";
  std::ofstream response(response_path);
  if (!response) {
    throw std::runtime_error("cannot create " + response_path);
  }
  response << "detector_channel,crystal,sipm,hardware_channel,phase_aware,"
              "node_index,uncorrected_energy_per_sipm_gev,"
              "corrected_energy_per_sipm_gev,derivative\n"
           << std::setprecision(12);
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    const int detector_channel = detector.central_channels[sipm];
    const ChannelConfig& channel = detector.channels[detector_channel];
    for (int phase = 0; phase < 2; ++phase) {
      const LocalMonotoneCalibration& model = calibration.full[sipm][phase];
      if (!model.has_response_correction) {
        continue;
      }
      constexpr int response_samples = 101;
      for (int node = 0; node < response_samples; ++node) {
        const double input =
            model.response_minimum +
            (model.response_maximum - model.response_minimum) *
                static_cast<double>(node) /
                static_cast<double>(response_samples - 1);
        const double z = (input - model.response_center) / model.response_scale;
        const double corrected =
            model.response_coefficient[0] + model.response_coefficient[1] * z +
            model.response_coefficient[2] * z * z;
        response << detector_channel << ',' << channel.crystal << ',' << sipm
                 << ',' << channel.hardware << ',' << model.phase_aware << ','
                 << node << ',' << input << ',' << corrected << ','
                 << model.response_derivative(input) << '\n';
      }
    }
  }
}

void write_dense_closure_csv(const std::string& path,
                             const std::vector<RunResult>& results) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "run,beam_energy_gev,model,validation_events,fit_mean_gev,"
            "fractional_response_bias,resolution,resolution_error\n"
         << std::setprecision(12);
  for (const RunResult& result : results) {
    const std::array<std::tuple<std::string, const PeakFit*, std::size_t>, 4>
        fits{{
            {"local_full", &result.local_fit,
             result.local_validation.size()},
            {"local_phase_full", &result.local_phase_fit,
             result.local_phase_validation.size()},
            {"local_energy_holdout", &result.local_loeo_fit,
             result.local_loeo_validation.size()},
            {"local_phase_energy_holdout", &result.local_phase_loeo_fit,
             result.local_phase_loeo_validation.size()},
        }};
    for (const auto& item : fits) {
      const PeakFit& fit = *std::get<1>(item);
      output << result.config.run << ',' << result.config.energy << ','
             << std::get<0>(item) << ',' << std::get<2>(item) << ','
             << fit.mean << ','
             << (fit.mean / result.config.energy - 1.0) << ','
             << fit.resolution << ',' << fit.resolution_error << '\n';
    }
  }
}

void write_covariance_csvs(const std::string& output_directory,
                           const std::vector<CovarianceResult>& results) {
  const std::string matrix_path =
      output_directory + "/central_channel_covariance.csv";
  std::ofstream matrix(matrix_path);
  if (!matrix) {
    throw std::runtime_error("cannot create " + matrix_path);
  }
  matrix << "run,beam_energy_gev,events,sipm_i,sipm_j,mean_i_gev,"
            "mean_j_gev,covariance_gev2,correlation\n";
  matrix << std::setprecision(12);
  for (const CovarianceResult& result : results) {
    for (int first = 0; first < kSipms; ++first) {
      for (int second = 0; second < kSipms; ++second) {
        matrix << result.run << ',' << result.energy << ',' << result.events
               << ',' << first << ',' << second << ',' << result.mean[first]
               << ',' << result.mean[second] << ','
               << result.covariance[first * kSipms + second] << ','
               << result.correlation[first * kSipms + second] << '\n';
      }
    }
  }

  const std::string summary_path =
      output_directory + "/central_covariance_summary.csv";
  std::ofstream summary(summary_path);
  if (!summary) {
    throw std::runtime_error("cannot create " + summary_path);
  }
  summary << "run,beam_energy_gev,events,trace_gev2,covariance_sum_gev2,"
             "off_diagonal_variance_fraction,leading_eigenvalue_fraction,"
             "effective_modes,predicted_central_resolution,mean_central_gev,"
             "mean_neighbor_gev,variance_central_gev2,"
             "variance_neighbor_gev2,central_neighbor_covariance_gev2,"
             "central_neighbor_correlation,total_variance_gev2";
  for (int eigenvalue = 0; eigenvalue < kSipms; ++eigenvalue) {
    summary << ",eigenvalue" << eigenvalue;
  }
  summary << '\n' << std::setprecision(12);
  for (const CovarianceResult& result : results) {
    summary << result.run << ',' << result.energy << ',' << result.events << ','
            << result.trace << ',' << result.covariance_sum << ','
            << result.off_diagonal_fraction << ','
            << result.leading_eigen_fraction << ',' << result.effective_modes
            << ',' << result.predicted_central_resolution << ','
            << result.mean_central << ',' << result.mean_neighbor << ','
            << result.variance_central << ',' << result.variance_neighbor
            << ',' << result.central_neighbor_covariance << ','
            << result.central_neighbor_correlation << ','
            << result.variance_total;
    for (const double eigenvalue : result.eigenvalue) {
      summary << ',' << eigenvalue;
    }
    summary << '\n';
  }
}

void write_resolution_csv(const std::string& path,
                          const std::vector<RunResult>& results) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "run,beam_energy_gev,model,training_selected,validation_selected,"
            "fit_mean_gev,fit_sigma_gev,resolution,resolution_error,fit_low,"
            "fit_high,fit_status,fit_covariance_status,fit_chi2,fit_ndf,"
            "chi2_ndf,interpolation_model_spread\n";
  output << std::setprecision(12);
  for (const RunResult& result : results) {
    const std::array<std::pair<std::string, const PeakFit*>, 13> fits{{
        {"piecewise_linear_nominal", &result.linear_fit},
        {"pchip_systematic", &result.pchip_fit},
        {"piecewise_linear_tot_upper_code_veto", &result.cap_veto_fit},
        {"eventwise_quadratic", &result.eventwise_fit},
        {"eventwise_quadratic_phase_aware", &result.phase_fit},
        {"eventwise_phase_all16_tot", &result.phase_all16_fit},
        {"eventwise_phase_all16_tot_no_upper_code",
         &result.phase_all16_no_cap_fit},
        {"dense_local_monotone", &result.local_fit},
        {"dense_local_monotone_phase_aware", &result.local_phase_fit},
        {"dense_local_monotone_energy_holdout", &result.local_loeo_fit},
        {"dense_local_monotone_phase_energy_holdout",
         &result.local_phase_loeo_fit},
        {"dense_local_monotone_energy_holdout_all16_tot",
         &result.local_loeo_all16_fit},
        {"dense_local_monotone_energy_holdout_all16_tot_no_upper_code",
         &result.local_loeo_all16_no_cap_fit},
    }};
    for (const auto& item : fits) {
      const PeakFit& fit = *item.second;
      std::size_t selected = result.pchip_validation.size();
      if (item.first == "piecewise_linear_tot_upper_code_veto") {
        selected = result.cap_veto_validation.size();
      } else if (item.first == "eventwise_quadratic") {
        selected = result.eventwise_validation.size();
      } else if (item.first == "eventwise_quadratic_phase_aware") {
        selected = result.phase_validation.size();
      } else if (item.first == "eventwise_phase_all16_tot") {
        selected = result.phase_all16_validation.size();
      } else if (item.first ==
                 "eventwise_phase_all16_tot_no_upper_code") {
        selected = result.phase_all16_no_cap_validation.size();
      } else if (item.first == "dense_local_monotone") {
        selected = result.local_validation.size();
      } else if (item.first == "dense_local_monotone_phase_aware") {
        selected = result.local_phase_validation.size();
      } else if (item.first == "dense_local_monotone_energy_holdout") {
        selected = result.local_loeo_validation.size();
      } else if (item.first ==
                 "dense_local_monotone_phase_energy_holdout") {
        selected = result.local_phase_loeo_validation.size();
      } else if (item.first ==
                 "dense_local_monotone_energy_holdout_all16_tot") {
        selected = result.local_loeo_all16_validation.size();
      } else if (item.first ==
                 "dense_local_monotone_energy_holdout_all16_tot_no_upper_code") {
        selected = result.local_loeo_all16_no_cap_validation.size();
      }
      output << result.config.run << ',' << result.config.energy << ','
             << item.first << ',' << result.pchip_training.size() << ','
             << selected << ',' << fit.mean << ',' << fit.sigma << ','
             << fit.resolution << ',' << fit.resolution_error << ','
             << fit.fit_low << ',' << fit.fit_high << ',' << fit.status << ','
             << fit.covariance_status << ',' << fit.chi2 << ',' << fit.ndf
             << ',' << (fit.ndf > 0 ? fit.chi2 / fit.ndf
                                    : std::numeric_limits<double>::quiet_NaN())
             << ',' << std::abs(result.pchip_fit.resolution -
                                result.linear_fit.resolution)
             << '\n';
    }
  }
}

void write_event_csv(const std::string& path,
                     const std::vector<EventRecord>& records) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "run,beam_energy_gev,trigger_id,event_number,training,rejection,"
            "central_tot_channels,neighbor_tot_channels,"
            "non_nominal_tot_channels,capped_tot_channels,"
            "central_energy_gev,neighbor_energy_gev,energy_pchip_gev,"
            "energy_linear_gev,eventwise_valid,all_central_tot,"
            "energy_eventwise_gev,energy_phase_aware_gev,"
            "phase_central_energy_gev,phase_neighbor_energy_gev,"
            "energy_local_gev,energy_local_phase_gev,"
            "energy_local_energy_holdout_gev,"
            "energy_local_phase_energy_holdout_gev,cog_valid,cog_x,cog_y";
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    output << ",central_sipm" << sipm << "_energy_holdout_gev";
  }
  output << '\n';
  output << std::setprecision(12);
  for (const EventRecord& record : records) {
    output << record.run << ',' << record.beam_energy << ','
           << record.trigger_id << ',' << record.output_event << ','
           << record.training << ',' << static_cast<int>(record.rejection)
           << ',' << record.central_tot_channels << ','
           << record.ring_tot_channels << ','
           << record.non_nominal_tot_channels << ','
           << record.capped_tot_channels << ',' << record.central_energy << ','
           << record.ring_energy << ',' << record.energy_pchip << ','
           << record.energy_linear << ',' << record.eventwise_valid << ','
           << record.all_central_tot << ',' << record.energy_eventwise << ','
           << record.energy_phase_aware << ','
           << record.phase_central_energy << ','
           << record.phase_neighbor_energy << ',' << record.energy_local << ','
           << record.energy_local_phase << ',' << record.energy_local_loeo
           << ',' << record.energy_local_phase_loeo << ','
           << record.cog_valid << ',' << record.cog_x << ',' << record.cog_y;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      output << ',' << record.local_loeo_channel_energy[sipm];
    }
    output << '\n';
  }
}

void write_transition_csv(const std::string& path,
                          const std::vector<RunConfig>& runs,
                          const std::vector<RunResult>& results,
                          const std::vector<EventRecord>& records) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << "run,beam_energy_gev,central_tot_channels,all_entries,"
            "all_mean_response,all_mean_error,core_entries,core_mean_response,"
            "core_mean_error\n";
  output << std::setprecision(12);
  const auto mean_error = [](const std::vector<double>& values) {
    if (values.size() < 2U) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double average = mean(values);
    double sum = 0.0;
    for (const double value : values) {
      sum += (value - average) * (value - average);
    }
    return std::sqrt(sum / static_cast<double>(values.size() - 1U) /
                     static_cast<double>(values.size()));
  };
  for (std::size_t run_index = 0U; run_index < runs.size(); ++run_index) {
    std::array<std::vector<double>, kSipms + 1> all;
    std::array<std::vector<double>, kSipms + 1> core;
    for (const EventRecord& record : records) {
      if (record.run != runs[run_index].run || record.training ||
          record.rejection != Rejection::kSelected) {
        continue;
      }
      const double response = record.energy_local_loeo / record.beam_energy;
      all[record.central_tot_channels].push_back(response);
      if (record.energy_local_loeo >=
              results[run_index].local_loeo_fit.fit_low &&
          record.energy_local_loeo <=
              results[run_index].local_loeo_fit.fit_high) {
        core[record.central_tot_channels].push_back(response);
      }
    }
    for (int count = 0; count <= kSipms; ++count) {
      if (all[count].empty()) {
        continue;
      }
      output << runs[run_index].run << ',' << runs[run_index].energy << ','
             << count << ',' << all[count].size() << ',' << mean(all[count])
             << ',' << mean_error(all[count]) << ',' << core[count].size()
             << ','
             << (core[count].empty()
                     ? std::numeric_limits<double>::quiet_NaN()
                     : mean(core[count]))
             << ',' << mean_error(core[count]) << '\n';
    }
  }
}

void style_fit(TH1D& histogram, const PeakFit& fit) {
  histogram.SetStats(kFALSE);
  histogram.SetLineColor(kBlue + 1);
  histogram.SetLineWidth(2);
  TF1* function = histogram.GetFunction(
      (std::string(histogram.GetName()) + "_gaussian").c_str());
  if (function != nullptr) {
    function->SetBit(TF1::kNotDraw, kFALSE);
    function->SetLineColor(kRed + 1);
    function->SetLineWidth(2);
  }
  histogram.Draw("hist");
  if (function != nullptr) {
    function->Draw("same");
  }
  const double x_minimum = histogram.GetXaxis()->GetXmin();
  const double x_maximum = histogram.GetXaxis()->GetXmax();
  const double peak_fraction =
      (fit.mean - x_minimum) / (x_maximum - x_minimum);
  const double label_x = peak_fraction > 0.55 ? 0.15 : 0.64;
  TLatex label;
  label.SetNDC();
  label.SetTextSize(0.035);
  label.DrawLatex(label_x, 0.84, Form("#mu = %.4f GeV", fit.mean));
  label.DrawLatex(label_x, 0.78,
                  Form("#sigma/#mu = %.3f %%", 100.0 * fit.resolution));
  label.SetTextSize(0.027);
  label.DrawLatex(label_x, 0.72,
                  Form("fit %.3f--%.3f GeV", fit.fit_low, fit.fit_high));
  if (fit.ndf > 0) {
    label.DrawLatex(label_x, 0.67,
                    Form("#chi^{2}/ndf = %.2f", fit.chi2 / fit.ndf));
  }
}

void write_root_trees(
    TFile& output, const std::vector<EventRecord>& records,
    const std::array<ChannelCalibration, kSipms>& calibration,
    const std::vector<RunResult>& results, const double adc_scale) {
  output.cd();
  TTree event_tree("hybrid_events", "High-energy hybrid reconstruction");
  Int_t run = 0;
  Double_t beam_energy = 0.0;
  Long64_t trigger_id = 0;
  UInt_t event_number = 0U;
  Bool_t training = kFALSE;
  Int_t rejection = 0;
  Int_t central_tot_channels = 0;
  Int_t ring_tot_channels = 0;
  Int_t non_nominal_tot_channels = 0;
  Int_t capped_tot_channels = 0;
  Double_t central_energy = 0.0;
  Double_t ring_energy = 0.0;
  Double_t energy_pchip = 0.0;
  Double_t energy_linear = 0.0;
  Bool_t eventwise_valid = kFALSE;
  Bool_t all_central_tot = kFALSE;
  Double_t energy_eventwise = 0.0;
  Double_t energy_phase_aware = 0.0;
  Double_t phase_central_energy = 0.0;
  Double_t phase_neighbor_energy = 0.0;
  Double_t energy_local = 0.0;
  Double_t energy_local_phase = 0.0;
  Double_t energy_local_loeo = 0.0;
  Double_t energy_local_phase_loeo = 0.0;
  Bool_t cog_valid = kFALSE;
  Double_t cog_x = 0.0;
  Double_t cog_y = 0.0;
  Double_t local_loeo_channel_energy[kSipms]{};
  event_tree.Branch("run", &run, "run/I");
  event_tree.Branch("beam_energy_gev", &beam_energy, "beam_energy_gev/D");
  event_tree.Branch("trigger_id", &trigger_id, "trigger_id/L");
  event_tree.Branch("event_number", &event_number, "event_number/i");
  event_tree.Branch("training", &training, "training/O");
  event_tree.Branch("rejection", &rejection, "rejection/I");
  event_tree.Branch("central_tot_channels", &central_tot_channels,
                    "central_tot_channels/I");
  event_tree.Branch("neighbor_tot_channels", &ring_tot_channels,
                    "neighbor_tot_channels/I");
  event_tree.Branch("non_nominal_tot_channels", &non_nominal_tot_channels,
                    "non_nominal_tot_channels/I");
  event_tree.Branch("capped_tot_channels", &capped_tot_channels,
                    "capped_tot_channels/I");
  event_tree.Branch("central_energy_gev", &central_energy,
                    "central_energy_gev/D");
  event_tree.Branch("neighbor_energy_gev", &ring_energy,
                    "neighbor_energy_gev/D");
  event_tree.Branch("energy_pchip_gev", &energy_pchip,
                    "energy_pchip_gev/D");
  event_tree.Branch("energy_linear_gev", &energy_linear,
                    "energy_linear_gev/D");
  event_tree.Branch("eventwise_valid", &eventwise_valid,
                    "eventwise_valid/O");
  event_tree.Branch("all_central_tot", &all_central_tot,
                    "all_central_tot/O");
  event_tree.Branch("energy_eventwise_gev", &energy_eventwise,
                    "energy_eventwise_gev/D");
  event_tree.Branch("energy_phase_aware_gev", &energy_phase_aware,
                    "energy_phase_aware_gev/D");
  event_tree.Branch("phase_central_energy_gev", &phase_central_energy,
                    "phase_central_energy_gev/D");
  event_tree.Branch("phase_neighbor_energy_gev", &phase_neighbor_energy,
                    "phase_neighbor_energy_gev/D");
  event_tree.Branch("energy_local_gev", &energy_local,
                    "energy_local_gev/D");
  event_tree.Branch("energy_local_phase_gev", &energy_local_phase,
                    "energy_local_phase_gev/D");
  event_tree.Branch("energy_local_energy_holdout_gev", &energy_local_loeo,
                    "energy_local_energy_holdout_gev/D");
  event_tree.Branch("energy_local_phase_energy_holdout_gev",
                    &energy_local_phase_loeo,
                    "energy_local_phase_energy_holdout_gev/D");
  event_tree.Branch("cog_valid", &cog_valid, "cog_valid/O");
  event_tree.Branch("cog_x", &cog_x, "cog_x/D");
  event_tree.Branch("cog_y", &cog_y, "cog_y/D");
  event_tree.Branch("central_sipm_energy_holdout_gev",
                    local_loeo_channel_energy,
                    "central_sipm_energy_holdout_gev[16]/D");
  for (const EventRecord& record : records) {
    run = record.run;
    beam_energy = record.beam_energy;
    trigger_id = record.trigger_id;
    event_number = record.output_event;
    training = record.training;
    rejection = static_cast<int>(record.rejection);
    central_tot_channels = record.central_tot_channels;
    ring_tot_channels = record.ring_tot_channels;
    non_nominal_tot_channels = record.non_nominal_tot_channels;
    capped_tot_channels = record.capped_tot_channels;
    central_energy = record.central_energy;
    ring_energy = record.ring_energy;
    energy_pchip = record.energy_pchip;
    energy_linear = record.energy_linear;
    eventwise_valid = record.eventwise_valid;
    all_central_tot = record.all_central_tot;
    energy_eventwise = record.energy_eventwise;
    energy_phase_aware = record.energy_phase_aware;
    phase_central_energy = record.phase_central_energy;
    phase_neighbor_energy = record.phase_neighbor_energy;
    energy_local = record.energy_local;
    energy_local_phase = record.energy_local_phase;
    energy_local_loeo = record.energy_local_loeo;
    energy_local_phase_loeo = record.energy_local_phase_loeo;
    cog_valid = record.cog_valid;
    cog_x = record.cog_x;
    cog_y = record.cog_y;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      local_loeo_channel_energy[sipm] =
          record.local_loeo_channel_energy[sipm];
    }
    event_tree.Fill();
  }
  event_tree.Write();

  TTree calibration_tree("tot_calibration",
                         "Per-channel monotone ToT calibration nodes");
  Int_t detector_channel = 0;
  Int_t sipm = 0;
  Int_t calibration_run = 0;
  Double_t calibration_energy = 0.0;
  Long64_t entries = 0;
  Double_t tot_node = 0.0;
  Double_t target_node = 0.0;
  Double_t derivative = 0.0;
  calibration_tree.Branch("detector_channel", &detector_channel,
                          "detector_channel/I");
  calibration_tree.Branch("sipm", &sipm, "sipm/I");
  calibration_tree.Branch("run", &calibration_run, "run/I");
  calibration_tree.Branch("beam_energy_gev", &calibration_energy,
                          "beam_energy_gev/D");
  calibration_tree.Branch("entries", &entries, "entries/L");
  calibration_tree.Branch("tot_node", &tot_node, "tot_node/D");
  calibration_tree.Branch("target_energy_per_sipm_gev", &target_node,
                          "target_energy_per_sipm_gev/D");
  calibration_tree.Branch("pchip_derivative", &derivative,
                          "pchip_derivative/D");
  for (const ChannelCalibration& channel : calibration) {
    detector_channel = channel.detector;
    sipm = channel.sipm;
    for (std::size_t node = 0U; node < channel.nodes.size(); ++node) {
      calibration_run = channel.nodes[node].run;
      calibration_energy = channel.nodes[node].beam_energy;
      entries = channel.nodes[node].entries;
      tot_node = channel.nodes[node].tot;
      target_node = channel.nodes[node].target;
      derivative = channel.pchip.derivative()[node];
      calibration_tree.Fill();
    }
  }
  calibration_tree.Write();

  TTree summary("summary", "Held-out nominal high-energy resolution summary");
  Long64_t training_selected = 0;
  Long64_t validation_selected = 0;
  Double_t fit_mean = 0.0;
  Double_t fit_sigma = 0.0;
  Double_t resolution = 0.0;
  Double_t resolution_error = 0.0;
  Double_t pchip_resolution = 0.0;
  Double_t interpolation_model_spread = 0.0;
  Double_t neighbor_tot_veto_resolution = 0.0;
  Double_t tot_upper_code_veto_resolution = 0.0;
  Double_t dense_energy_holdout_mean = 0.0;
  Double_t dense_energy_holdout_resolution = 0.0;
  Double_t dense_phase_energy_holdout_resolution = 0.0;
  Double_t dense_strict_energy_holdout_resolution = 0.0;
  Double_t fit_low = 0.0;
  Double_t fit_high = 0.0;
  Double_t fit_chi2 = 0.0;
  Int_t fit_ndf = 0;
  Int_t fit_status = 0;
  Int_t covariance_status = 0;
  Double_t stored_adc_scale = adc_scale;
  summary.Branch("run", &run, "run/I");
  summary.Branch("beam_energy_gev", &beam_energy, "beam_energy_gev/D");
  summary.Branch("training_selected", &training_selected,
                 "training_selected/L");
  summary.Branch("validation_selected", &validation_selected,
                 "validation_selected/L");
  summary.Branch("fit_mean_gev", &fit_mean, "fit_mean_gev/D");
  summary.Branch("fit_sigma_gev", &fit_sigma, "fit_sigma_gev/D");
  summary.Branch("resolution", &resolution, "resolution/D");
  summary.Branch("resolution_error", &resolution_error,
                 "resolution_error/D");
  summary.Branch("pchip_resolution", &pchip_resolution,
                 "pchip_resolution/D");
  summary.Branch("interpolation_model_spread",
                 &interpolation_model_spread,
                 "interpolation_model_spread/D");
  summary.Branch("neighbor_tot_veto_resolution",
                 &neighbor_tot_veto_resolution,
                 "neighbor_tot_veto_resolution/D");
  summary.Branch("tot_upper_code_veto_resolution",
                 &tot_upper_code_veto_resolution,
                 "tot_upper_code_veto_resolution/D");
  summary.Branch("dense_energy_holdout_mean_gev",
                 &dense_energy_holdout_mean,
                 "dense_energy_holdout_mean_gev/D");
  summary.Branch("dense_energy_holdout_resolution",
                 &dense_energy_holdout_resolution,
                 "dense_energy_holdout_resolution/D");
  summary.Branch("dense_phase_energy_holdout_resolution",
                 &dense_phase_energy_holdout_resolution,
                 "dense_phase_energy_holdout_resolution/D");
  summary.Branch("dense_strict_energy_holdout_resolution",
                 &dense_strict_energy_holdout_resolution,
                 "dense_strict_energy_holdout_resolution/D");
  summary.Branch("fit_low", &fit_low, "fit_low/D");
  summary.Branch("fit_high", &fit_high, "fit_high/D");
  summary.Branch("fit_chi2", &fit_chi2, "fit_chi2/D");
  summary.Branch("fit_ndf", &fit_ndf, "fit_ndf/I");
  summary.Branch("fit_status", &fit_status, "fit_status/I");
  summary.Branch("fit_covariance_status", &covariance_status,
                 "fit_covariance_status/I");
  summary.Branch("adc_gev_per_signal", &stored_adc_scale,
                 "adc_gev_per_signal/D");
  for (const RunResult& result : results) {
    run = result.config.run;
    beam_energy = result.config.energy;
    training_selected = static_cast<Long64_t>(result.pchip_training.size());
    validation_selected =
        static_cast<Long64_t>(result.pchip_validation.size());
    fit_mean = result.linear_fit.mean;
    fit_sigma = result.linear_fit.sigma;
    resolution = result.linear_fit.resolution;
    resolution_error = result.linear_fit.resolution_error;
    pchip_resolution = result.pchip_fit.resolution;
    interpolation_model_spread =
        std::abs(result.pchip_fit.resolution - result.linear_fit.resolution);
    neighbor_tot_veto_resolution = result.ring_veto_fit.resolution;
    tot_upper_code_veto_resolution = result.cap_veto_fit.resolution;
    dense_energy_holdout_mean = result.local_loeo_fit.mean;
    dense_energy_holdout_resolution = result.local_loeo_fit.resolution;
    dense_phase_energy_holdout_resolution =
        result.local_phase_loeo_fit.resolution;
    dense_strict_energy_holdout_resolution =
        result.local_loeo_all16_no_cap_fit.resolution;
    fit_low = result.linear_fit.fit_low;
    fit_high = result.linear_fit.fit_high;
    fit_chi2 = result.linear_fit.chi2;
    fit_ndf = result.linear_fit.ndf;
    fit_status = result.linear_fit.status;
    covariance_status = result.linear_fit.covariance_status;
    summary.Fill();
  }
  summary.Write();
}

void write_summary_text(
    const std::string& path, const Options& options,
    const std::vector<RunConfig>& runs, const std::vector<RunAudit>& audits,
    const std::vector<RunResult>& results, const double adc_scale,
    const std::array<ChannelCalibration, kSipms>& calibration,
    const std::array<std::array<QuadraticCalibration, 2>, kSipms>&
        eventwise_calibration,
    const LocalCalibrationSet& local_calibration,
    const std::vector<CovarianceResult>& covariance) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot create " + path);
  }
  output << std::setprecision(8)
         << "High-energy hybrid ADC/ToT reconstruction\n"
         << "=========================================\n"
         << "Run configuration: " << options.runs << '\n'
         << "Aligned input template: " << options.input_template << '\n'
         << "ADC absolute scale: " << adc_scale << " GeV/signal\n"
         << "Central ADC window: [5,14]; noncentral ADC window: ["
         << options.neighbor_window_start << ',' << options.neighbor_window_end
         << "]\n"
         << "Cluster crystals:";
  for (const int crystal : options.cluster_crystals) {
    output << ' ' << crystal;
  }
  output << '\n'
         << "Pedestal: mean(samples 0--2)\n"
         << "Hybrid rule: one ToT word always supersedes ADC; zero ToT uses "
            "ADC only when unsaturated; multiple ToT words reject the event.\n"
         << "ADC is never read from a channel containing ToT. Neighbor-ToT "
            "events are rejected because no independent neighbor-ToT "
            "calibration is available.\n"
         << "Calibration/validation split: deterministic SplitMix64 hash of "
            "the normalized trigger ID (approximately 50/50).\n"
         << "Central ToT target: (beam energy - eight-neighbor ADC energy)/16.\n"
         << "Legacy event-level comparison: robust quadratic fit to every "
            "uncensored event-level (ToT,target) pair for each central SiPM.\n"
         << "Optional ToT-sample diagnostic: additive offsets for sample 5 "
            "and samples >=7 relative to sample 6.\n"
         << "Recommended production calibration: adaptive equal-statistics "
            "nodes, robust "
            "Huber locations, weighted isotonic regression and monotone "
            "PCHIP interpolation. Complexity is selected using fourfold "
            "held-out-energy response closure.\n"
         << "A second ridge-regularized smooth monotone quadratic, constrained "
            "toward the identity response, corrects residual response bias "
            "without isotonic plateaus. The complete evaluated energy is "
            "omitted from both stages for the energy-holdout rows.\n"
         << "Selected local node targets: no-phase "
         << local_calibration.no_phase_nodes << ", phase-aware "
         << local_calibration.phase_nodes << ".\n"
         << "The no-phase dense model is nominal because the ToT-sample term "
            "does not provide a consistent resolution improvement.\n"
         << "Legacy four-anchor interpolation comparisons: piecewise linear "
            "and shape-preserving monotone cubic (PCHIP).\n\n";
  double pchip_loeo = 0.0;
  double linear_loeo = 0.0;
  for (const ChannelCalibration& channel : calibration) {
    pchip_loeo += channel.loeo_pchip_abs_fraction;
    linear_loeo += channel.loeo_linear_abs_fraction;
  }
  output << "Mean leave-one-energy-out absolute anchor error: piecewise linear "
         << 100.0 * linear_loeo / kSipms << "%, PCHIP "
         << 100.0 * pchip_loeo / kSipms
         << "%. The lower-error piecewise-linear model is nominal; resolution "
            "was not used for model selection.\n\n";
  double eventwise_loeo = 0.0;
  double phase_loeo = 0.0;
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    eventwise_loeo +=
        eventwise_calibration[sipm][0].loeo_mean_absolute_fractional_error;
    phase_loeo +=
        eventwise_calibration[sipm][1].loeo_mean_absolute_fractional_error;
  }
  if (std::isfinite(eventwise_loeo) && std::isfinite(phase_loeo)) {
    output << "Mean event-level leave-one-energy-out response error: quadratic "
           << 100.0 * eventwise_loeo / kSipms << "%, phase-aware quadratic "
           << 100.0 * phase_loeo / kSipms << "%.\n\n";
  } else {
    output << "Legacy quadratic leave-one-energy-out score: not evaluated for "
              "the dense scan.\n\n";
  }
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    const RunResult& result = results[index];
    output << "Run " << runs[index].run << " (" << runs[index].energy
           << " GeV)\n"
           << "  alignment: " << audits[index].raw_entries << " raw -> "
           << audits[index].input_entries << " aligned ("
           << audits[index].timestamp_drops << " timestamp drops)\n"
           << "  any central ToT: " << audits[index].any_central_tot << "/"
           << audits[index].analyzed_entries << "; all 16 central ToT: "
           << audits[index].all_central_tot << '\n'
           << "  any neighbor ToT: " << audits[index].any_ring_tot
           << "; pulse-like neighbor ToT: "
           << audits[index].any_ring_pulse_like_tot << '\n'
           << "  multiple-ToT events: " << audits[index].any_multiple_tot
           << '\n'
           << "  held-out selected: " << result.pchip_validation.size()
           << '\n'
           << "  legacy four-anchor peak: " << result.linear_fit.mean << " +/- "
           << result.linear_fit.sigma << " GeV\n"
           << "  legacy piecewise-linear resolution: "
           << 100.0 * result.linear_fit.resolution << " +/- "
           << 100.0 * result.linear_fit.resolution_error << "%\n"
           << "  PCHIP interpolation systematic: "
           << 100.0 * result.pchip_fit.resolution << "%\n"
           << "  interpolation-model spread: "
           << 100.0 * std::abs(result.pchip_fit.resolution -
                               result.linear_fit.resolution)
           << " percentage points\n"
           << "  ToT-upper-code-veto resolution: "
           << 100.0 * result.cap_veto_fit.resolution << "% ("
           << result.cap_veto_validation.size() << " events)\n"
           << "  event-level quadratic resolution: "
           << 100.0 * result.eventwise_fit.resolution << "% ("
           << result.eventwise_validation.size() << " events)\n"
           << "  phase-aware event-level resolution: "
           << 100.0 * result.phase_fit.resolution << "% ("
           << result.phase_validation.size() << " events)\n"
           << "  phase-aware, all 16 ToT, no upper code: "
           << 100.0 * result.phase_all16_no_cap_fit.resolution << "% ("
           << result.phase_all16_no_cap_validation.size() << " events)\n"
           << "  dense local energy-holdout resolution: "
           << 100.0 * result.local_loeo_fit.resolution << "% (mean "
           << result.local_loeo_fit.mean << " GeV; "
           << result.local_loeo_validation.size() << " events)\n"
           << "  dense local + sample energy-holdout resolution: "
           << 100.0 * result.local_phase_loeo_fit.resolution << "% (mean "
           << result.local_phase_loeo_fit.mean << " GeV)\n"
           << "  dense local energy-holdout, all 16 ToT, no upper code: "
           << 100.0 * result.local_loeo_all16_no_cap_fit.resolution << "% ("
           << result.local_loeo_all16_no_cap_validation.size()
           << " events)\n"
           << "  central/neighbor correlation (same diagnostic selection): "
           << covariance[index].central_neighbor_correlation << '\n'
           << "  variance terms [central + neighbor + 2cov] GeV^2: "
           << covariance[index].variance_central << " + "
           << covariance[index].variance_neighbor << " + "
           << 2.0 * covariance[index].central_neighbor_covariance << '\n'
           << "  legacy fit chi2/ndf: "
           << (result.linear_fit.ndf > 0
                   ? result.linear_fit.chi2 / result.linear_fit.ndf
                   : std::numeric_limits<double>::quiet_NaN())
           << "\n\n";
  }
  output << "Caveat: raw ToT 4088 is treated as possible upper-code censoring; "
            "the all-16/no-upper-code row is a diagnostic cut and its event "
            "efficiency must be quoted with its resolution. Gaussian fits "
            "describe the core peak rather than the full distribution.\n";
}

void print_page(TCanvas& canvas, TFile& output, const std::string& pdf,
                const std::string& png = {}) {
  canvas.Modified();
  canvas.Update();
  output.cd();
  canvas.Write();
  canvas.Print(pdf.c_str());
  if (!png.empty()) {
    canvas.SaveAs(png.c_str());
  }
}

void write_report(
    TFile& output, const std::string& output_directory,
    const std::vector<RunConfig>& runs, const DetectorConfig& detector,
    const std::vector<RunAudit>& audits,
    const std::vector<std::array<CalibrationAccumulator, kSipms>>&
        accumulators,
    const std::array<ChannelCalibration, kSipms>& calibration,
    const std::array<std::array<QuadraticCalibration, 2>, kSipms>&
        eventwise_calibration,
    const LocalCalibrationSet& local_calibration,
    const std::vector<EventRecord>& records,
    const std::vector<RunResult>& results,
    const std::vector<RunHistograms>& histograms,
    const std::vector<CovarianceResult>& covariance) {
  const std::string pdf = output_directory + "/high_energy_tot_report.pdf";
  const std::string plots = output_directory + "/plots";
  ensure_directory(plots);
  gStyle->SetPaperSize(29.7, 21.0);
  TCanvas opener("report_opener", "report opener", 1500, 1000);
  opener.Print((pdf + "[").c_str());
  std::vector<std::size_t> detail_indices;
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    if (runs[index].run == 321 || runs[index].run == 326 ||
        runs[index].run == 331 || runs[index].run == 336) {
      detail_indices.push_back(index);
    }
  }
  if (detail_indices.empty()) {
    for (std::size_t index = 0U; index < std::min<std::size_t>(4U, runs.size());
         ++index) {
      detail_indices.push_back(index);
    }
  }

  TCanvas overview("tot_audit_overview", "ToT audit overview", 1500, 1000);
  overview.Divide(2, 2);
  overview.cd(1);
  TMultiGraph occupancy;
  occupancy.SetTitle("Central-crystal single-ToT occupancy;SiPM;Fraction");
  std::vector<std::unique_ptr<TGraph>> occupancy_graphs;
  TLegend occupancy_legend(0.15, 0.68, 0.42, 0.88);
  const std::array<int, 4> colors{{kBlue + 1, kGreen + 2, kOrange + 7,
                                  kRed + 1}};
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t run_index = detail_indices[position];
    std::unique_ptr<TGraph> graph(new TGraph(kSipms));
    graph->SetName(Form("central_tot_occupancy_run%d", runs[run_index].run));
    graph->SetLineColor(colors[position % colors.size()]);
    graph->SetMarkerColor(colors[position % colors.size()]);
    graph->SetMarkerStyle(20 + static_cast<int>(position));
    graph->SetLineWidth(2);
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const int detector_channel = detector.central_channels[sipm];
      const ChannelAudit& audit =
          audits[run_index].channels[detector_channel];
      graph->SetPoint(sipm, sipm,
                      static_cast<double>(audit.single_tot) / audit.events);
    }
    occupancy_legend.AddEntry(graph.get(),
                              Form("%.0f GeV", runs[run_index].energy), "lp");
    occupancy.Add(graph.get(), "LP");
    occupancy_graphs.push_back(std::move(graph));
  }
  occupancy.Draw("A");
  occupancy.GetYaxis()->SetRangeUser(0.0, 1.05);
  occupancy_legend.Draw();

  overview.cd(2);
  TGraph ring_any(static_cast<int>(runs.size()));
  TGraph ring_pulse(static_cast<int>(runs.size()));
  ring_any.SetName("neighbor_tot_event_fraction");
  ring_pulse.SetName("neighbor_pulse_like_tot_event_fraction");
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    ring_any.SetPoint(index, runs[index].energy,
                      static_cast<double>(audits[index].any_ring_tot) /
                          audits[index].analyzed_entries);
    ring_pulse.SetPoint(
        index, runs[index].energy,
        static_cast<double>(audits[index].any_ring_pulse_like_tot) /
            audits[index].analyzed_entries);
  }
  ring_any.SetTitle("Events with neighbor ToT;Beam energy [GeV];Fraction");
  ring_any.SetMarkerStyle(20);
  ring_any.SetLineWidth(2);
  ring_any.SetLineColor(kRed + 1);
  ring_any.SetMarkerColor(kRed + 1);
  ring_pulse.SetMarkerStyle(21);
  ring_pulse.SetLineWidth(2);
  ring_pulse.SetLineColor(kBlue + 1);
  ring_pulse.SetMarkerColor(kBlue + 1);
  ring_any.Draw("ALP");
  ring_any.GetYaxis()->SetRangeUser(0.0,
                                    1.35 * ring_any.GetHistogram()->GetMaximum());
  ring_pulse.Draw("LP same");
  TLegend ring_legend(0.15, 0.72, 0.58, 0.88);
  ring_legend.AddEntry(&ring_any, "Any nonzero word", "lp");
  ring_legend.AddEntry(&ring_pulse, "Sample 5--8 and ToT > 256", "lp");
  ring_legend.Draw();

  overview.cd(3);
  std::vector<std::unique_ptr<TH1D>> sample_histograms;
  TLegend sample_legend(0.15, 0.68, 0.42, 0.88);
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t run_index = detail_indices[position];
    std::unique_ptr<TH1D> histogram(new TH1D(
        Form("central_tot_sample_run%d", runs[run_index].run),
        "Central ToT sample index;Sample;Normalized entries", 20, -0.5, 19.5));
    histogram->SetDirectory(nullptr);
    for (int sample = 0; sample < kSamples; ++sample) {
      histogram->SetBinContent(sample + 1,
                               audits[run_index].central_sample_counts[sample]);
    }
    if (histogram->Integral() > 0.0) {
      histogram->Scale(1.0 / histogram->Integral());
    }
    histogram->SetLineColor(colors[position % colors.size()]);
    histogram->SetLineWidth(2);
    histogram->SetStats(kFALSE);
    histogram->Draw(position == 0U ? "hist" : "hist same");
    sample_legend.AddEntry(histogram.get(),
                           Form("%.0f GeV", runs[run_index].energy), "l");
    sample_histograms.push_back(std::move(histogram));
  }
  gPad->SetLogy();
  sample_legend.Draw();

  overview.cd(4);
  TGraph alignment(static_cast<int>(runs.size()));
  alignment.SetName("alignment_retained_fraction");
  alignment.SetTitle("Four-FPGA realignment;Beam energy [GeV];Retained fraction");
  alignment.SetMarkerStyle(20);
  alignment.SetMarkerSize(1.2);
  alignment.SetLineWidth(2);
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    alignment.SetPoint(index, runs[index].energy,
                       static_cast<double>(audits[index].input_entries) /
                           audits[index].raw_entries);
  }
  alignment.Draw("ALP");
  alignment.GetYaxis()->SetRangeUser(0.995, 1.0002);
  TLatex alignment_label;
  alignment_label.SetNDC();
  alignment_label.SetTextSize(0.034);
  alignment_label.DrawLatex(0.15, 0.22,
                            "All runs: cadence 20, zero ambiguous IDs");
  print_page(overview, output, pdf, plots + "/tot_audit_overview.png");

  for (const std::size_t run_index : detail_indices) {
    TCanvas distributions(Form("tot_distributions_run%d", runs[run_index].run),
                          "Central ToT distributions", 1600, 1200);
    distributions.Divide(4, 4, 0.001, 0.001);
    std::vector<std::unique_ptr<TH1D>> channel_histograms;
    std::vector<std::unique_ptr<TLine>> cap_lines;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      distributions.cd(sipm + 1);
      const int detector_channel = detector.central_channels[sipm];
      std::unique_ptr<TH1D> histogram(new TH1D(
          Form("tot_run%d_sipm%d", runs[run_index].run, sipm),
          Form("Run %d, c12 SiPM %d;ToT;Events", runs[run_index].run, sipm),
          128, 0.0, 4096.0));
      histogram->SetDirectory(nullptr);
      for (const double value :
           audits[run_index].channels[detector_channel].single_values) {
        histogram->Fill(value);
      }
      histogram->SetStats(kFALSE);
      histogram->SetLineColor(kBlue + 1);
      histogram->Draw("hist");
      std::unique_ptr<TLine> cap(new TLine(
          4088.0, 0.0, 4088.0, 1.05 * histogram->GetMaximum()));
      cap->SetLineColor(kRed + 1);
      cap->SetLineStyle(2);
      cap->Draw();
      cap_lines.push_back(std::move(cap));
      channel_histograms.push_back(std::move(histogram));
    }
    print_page(distributions, output, pdf);
  }

  TCanvas curves("tot_calibration_curves", "ToT calibration curves", 1600,
                 1200);
  curves.Divide(4, 4, 0.001, 0.001);
  std::vector<std::unique_ptr<TGraph>> curve_graphs;
  std::vector<std::unique_ptr<TGraph>> linear_curve_graphs;
  std::vector<std::unique_ptr<TGraphErrors>> node_graphs;
  std::vector<std::unique_ptr<TLegend>> curve_legends;
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    curves.cd(sipm + 1);
    const ChannelCalibration& channel = calibration[sipm];
    const double x_low = std::max(0.0, 0.8 * channel.pchip.x().front());
    const double x_high = std::min(4300.0, 1.08 * channel.pchip.x().back());
    std::unique_ptr<TGraph> curve(new TGraph(240));
    curve->SetName(Form("pchip_curve_sipm%d", sipm));
    for (int point = 0; point < 240; ++point) {
      const double x = x_low + (x_high - x_low) * point / 239.0;
      curve->SetPoint(point, x, channel.pchip.evaluate(x));
    }
    curve->SetTitle(Form("c12 SiPM %d;ToT;Energy / SiPM [GeV]", sipm));
    curve->SetLineColor(kGray + 2);
    curve->SetLineStyle(2);
    curve->SetLineWidth(2);
    curve->Draw("AL");
    curve->GetYaxis()->SetRangeUser(0.0,
                                    1.25 * channel.pchip.y().back());
    std::unique_ptr<TGraph> nominal(new TGraph(240));
    nominal->SetName(Form("linear_curve_sipm%d", sipm));
    for (int point = 0; point < 240; ++point) {
      const double x = x_low + (x_high - x_low) * point / 239.0;
      nominal->SetPoint(point, x, channel.linear.evaluate(x));
    }
    nominal->SetLineColor(kBlue + 1);
    nominal->SetLineWidth(2);
    nominal->Draw("L same");
    std::unique_ptr<TGraphErrors> nodes(
        new TGraphErrors(static_cast<int>(channel.nodes.size())));
    nodes->SetName(Form("tot_nodes_sipm%d", sipm));
    for (std::size_t node = 0U; node < channel.nodes.size(); ++node) {
      const CalibrationNode& value = channel.nodes[node];
      nodes->SetPoint(node, value.tot, value.target);
      nodes->SetPointError(node,
                           value.tot_spread /
                               std::sqrt(static_cast<double>(value.entries)),
                           value.target_spread /
                               std::sqrt(static_cast<double>(value.entries)));
    }
    nodes->SetMarkerStyle(20);
    nodes->SetMarkerColor(kRed + 1);
    nodes->Draw("P same");
    if (sipm == 0) {
      std::unique_ptr<TLegend> legend(new TLegend(0.13, 0.67, 0.58, 0.88));
      legend->AddEntry(nominal.get(), "Piecewise linear nominal", "l");
      legend->AddEntry(curve.get(), "PCHIP systematic", "l");
      legend->AddEntry(nodes.get(), "Calibration anchors", "p");
      legend->Draw();
      curve_legends.push_back(std::move(legend));
    }
    curve_graphs.push_back(std::move(curve));
    linear_curve_graphs.push_back(std::move(nominal));
    node_graphs.push_back(std::move(nodes));
  }
  print_page(curves, output, pdf, plots + "/tot_calibration_curves.png");

  TCanvas eventwise_curves("eventwise_tot_calibration_curves",
                           "Event-wise ToT calibration curves", 1600, 1200);
  eventwise_curves.Divide(4, 4, 0.001, 0.001);
  std::vector<std::unique_ptr<TH2D>> eventwise_point_histograms;
  std::vector<std::unique_ptr<TGraph>> eventwise_curves_no_phase;
  std::vector<std::unique_ptr<TGraph>> eventwise_curves_sample6;
  std::vector<std::unique_ptr<TGraph>> dense_local_curves;
  std::unique_ptr<TLegend> eventwise_curve_legend;
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    eventwise_curves.cd(sipm + 1);
    const QuadraticCalibration& no_phase = eventwise_calibration[sipm][0];
    const QuadraticCalibration& phase = eventwise_calibration[sipm][1];
    const LocalMonotoneCalibration& dense = local_calibration.full[sipm][0];
    std::vector<double> targets;
    for (const auto& run_accumulators : accumulators) {
      const CalibrationAccumulator& source = run_accumulators[sipm];
      for (std::size_t event = 0U; event < source.target.size(); ++event) {
        if (source.tot[event] < high_energy_tot::kTotUpperCode) {
          targets.push_back(source.target[event]);
        }
      }
    }
    const double y_high =
        1.10 * high_energy_tot::quantile(targets, 0.995);
    std::unique_ptr<TH2D> points(new TH2D(
        Form("eventwise_points_sipm%d", sipm),
        Form("c12 SiPM %d;ToT;Target energy / SiPM [GeV]", sipm),
        80, no_phase.minimum_tot, no_phase.maximum_tot, 70, 0.0, y_high));
    points->SetDirectory(nullptr);
    points->SetStats(kFALSE);
    for (const auto& run_accumulators : accumulators) {
      const CalibrationAccumulator& source = run_accumulators[sipm];
      for (std::size_t event = 0U; event < source.target.size(); ++event) {
        if (source.tot[event] < high_energy_tot::kTotUpperCode) {
          points->Fill(source.tot[event], source.target[event]);
        }
      }
    }
    points->Draw("colz");
    std::unique_ptr<TGraph> base_curve(new TGraph(200));
    std::unique_ptr<TGraph> sample6_curve(new TGraph(200));
    std::unique_ptr<TGraph> dense_curve(new TGraph(200));
    for (int point = 0; point < 200; ++point) {
      const double tot = no_phase.minimum_tot +
                         (no_phase.maximum_tot - no_phase.minimum_tot) *
                             point / 199.0;
      base_curve->SetPoint(point, tot, no_phase.evaluate(tot, 6));
      sample6_curve->SetPoint(point, tot, phase.evaluate(tot, 6));
      dense_curve->SetPoint(point, tot, dense.evaluate(tot, 6));
    }
    base_curve->SetLineColor(kBlack);
    base_curve->SetLineWidth(3);
    base_curve->Draw("L same");
    sample6_curve->SetLineColor(kRed + 1);
    sample6_curve->SetLineStyle(2);
    sample6_curve->SetLineWidth(2);
    sample6_curve->Draw("L same");
    dense_curve->SetLineColor(kGreen + 2);
    dense_curve->SetLineWidth(3);
    dense_curve->Draw("L same");
    if (sipm == 0) {
      eventwise_curve_legend.reset(new TLegend(0.13, 0.70, 0.63, 0.88));
      eventwise_curve_legend->AddEntry(points.get(), "All training events",
                                       "f");
      eventwise_curve_legend->AddEntry(base_curve.get(),
                                       "Robust quadratic", "l");
      eventwise_curve_legend->AddEntry(sample6_curve.get(),
                                       "Phase model, sample 6", "l");
      eventwise_curve_legend->AddEntry(dense_curve.get(),
                                       "Dense local monotone", "l");
      eventwise_curve_legend->Draw();
    }
    eventwise_point_histograms.push_back(std::move(points));
    eventwise_curves_no_phase.push_back(std::move(base_curve));
    eventwise_curves_sample6.push_back(std::move(sample6_curve));
    dense_local_curves.push_back(std::move(dense_curve));
  }
  print_page(eventwise_curves, output, pdf,
             plots + "/eventwise_tot_calibration_curves.png");

  TCanvas validation("tot_calibration_validation",
                     "ToT calibration validation", 1500, 1000);
  validation.Divide(2, 2);
  validation.cd(1);
  TGraph eventwise_residual(kSipms);
  TGraph phase_residual(kSipms);
  eventwise_residual.SetName("eventwise_robust_residual");
  phase_residual.SetName("phase_aware_robust_residual");
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    eventwise_residual.SetPoint(
        sipm, sipm, eventwise_calibration[sipm][0].robust_residual);
    phase_residual.SetPoint(
        sipm, sipm, eventwise_calibration[sipm][1].robust_residual);
  }
  eventwise_residual.SetTitle(
      "All-event calibration residual;Central SiPM;Robust #sigma [GeV]");
  eventwise_residual.SetMarkerStyle(20);
  eventwise_residual.SetMarkerColor(kBlue + 1);
  eventwise_residual.Draw("AP");
  phase_residual.SetMarkerStyle(24);
  phase_residual.SetMarkerColor(kRed + 1);
  phase_residual.Draw("P same");
  TLegend residual_legend(0.55, 0.72, 0.88, 0.88);
  residual_legend.AddEntry(&eventwise_residual, "ToT only", "p");
  residual_legend.AddEntry(&phase_residual, "+ ToT sample", "p");
  residual_legend.Draw();
  validation.cd(2);
  TGraph eventwise_loeo(kSipms);
  TGraph phase_loeo(kSipms);
  eventwise_loeo.SetName("eventwise_loeo_error");
  phase_loeo.SetName("phase_aware_loeo_error");
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    eventwise_loeo.SetPoint(
        sipm, sipm,
        eventwise_calibration[sipm][0].loeo_mean_absolute_fractional_error);
    phase_loeo.SetPoint(
        sipm, sipm,
        eventwise_calibration[sipm][1].loeo_mean_absolute_fractional_error);
  }
  eventwise_loeo.SetTitle(
      "Event-level leave-one-energy-out response;Central SiPM;Mean absolute fractional error");
  eventwise_loeo.SetMarkerStyle(20);
  eventwise_loeo.SetMarkerColor(kBlue + 1);
  eventwise_loeo.Draw("AP");
  phase_loeo.SetMarkerStyle(24);
  phase_loeo.SetMarkerColor(kRed + 1);
  phase_loeo.Draw("P same");
  TLegend eventwise_loeo_legend(0.55, 0.72, 0.88, 0.88);
  eventwise_loeo_legend.AddEntry(&eventwise_loeo, "ToT only", "p");
  eventwise_loeo_legend.AddEntry(&phase_loeo, "+ ToT sample", "p");
  eventwise_loeo_legend.Draw();
  validation.cd(3);
  TGraph loeo_pchip(kSipms);
  TGraph loeo_linear(kSipms);
  loeo_pchip.SetName("loeo_pchip_error");
  loeo_linear.SetName("loeo_linear_error");
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    loeo_pchip.SetPoint(sipm, sipm,
                        calibration[sipm].loeo_pchip_abs_fraction);
    loeo_linear.SetPoint(sipm, sipm,
                         calibration[sipm].loeo_linear_abs_fraction);
  }
  loeo_pchip.SetTitle("Leave-one-energy-out anchor prediction;Central SiPM;"
                      "Mean absolute fractional error");
  loeo_pchip.SetMarkerStyle(20);
  loeo_pchip.SetMarkerColor(kBlue + 1);
  loeo_pchip.Draw("AP");
  loeo_linear.SetMarkerStyle(24);
  loeo_linear.SetMarkerColor(kRed + 1);
  loeo_linear.Draw("P same");
  TLegend loeo_legend(0.65, 0.75, 0.88, 0.88);
  loeo_legend.AddEntry(&loeo_pchip, "PCHIP", "p");
  loeo_legend.AddEntry(&loeo_linear, "Linear", "p");
  loeo_legend.Draw();
  validation.cd(4);
  TH1D phase_offsets("phase_offsets", "Fitted ToT-sample offsets;Central SiPM;Energy offset [GeV]",
                     kSipms, -0.5, 15.5);
  phase_offsets.SetStats(kFALSE);
  phase_offsets.SetLineColor(kBlue + 1);
  phase_offsets.SetLineWidth(2);
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    phase_offsets.SetBinContent(sipm + 1,
                               eventwise_calibration[sipm][1].coefficient[3]);
    phase_offsets.SetBinError(sipm + 1, 0.0);
  }
  phase_offsets.Draw("hist");
  TGraph sample7_offsets(kSipms);
  sample7_offsets.SetName("sample7plus_offsets");
  for (int sipm = 0; sipm < kSipms; ++sipm) {
    sample7_offsets.SetPoint(
        sipm, sipm, eventwise_calibration[sipm][1].coefficient[4]);
  }
  sample7_offsets.SetMarkerStyle(20);
  sample7_offsets.SetMarkerColor(kRed + 1);
  sample7_offsets.Draw("P same");
  TLegend phase_legend(0.55, 0.72, 0.88, 0.88);
  phase_legend.AddEntry(&phase_offsets, "Sample 5 - sample 6", "l");
  phase_legend.AddEntry(&sample7_offsets, "Sample >=7 - sample 6", "p");
  phase_legend.Draw();
  print_page(validation, output, pdf,
             plots + "/tot_calibration_validation.png");

  TCanvas model_selection("dense_model_selection",
                          "Dense calibration model selection", 1200, 800);
  TGraph no_phase_score;
  TGraph phase_score;
  for (const LocalModelSelection& candidate : local_calibration.scan) {
    TGraph& graph = candidate.phase_aware ? phase_score : no_phase_score;
    graph.SetPoint(graph.GetN(), candidate.requested_nodes,
                   100.0 * candidate.score);
  }
  no_phase_score.SetTitle(
      "Fourfold held-out-energy calibration score;Requested adaptive nodes;"
      "median bias + 0.35 #times p90 bias [%]");
  no_phase_score.SetMarkerStyle(20);
  no_phase_score.SetLineColor(kBlue + 1);
  no_phase_score.SetMarkerColor(kBlue + 1);
  no_phase_score.Draw("ALP");
  phase_score.SetMarkerStyle(24);
  phase_score.SetLineColor(kRed + 1);
  phase_score.SetMarkerColor(kRed + 1);
  phase_score.Draw("LP same");
  TLegend selection_legend(0.58, 0.72, 0.88, 0.88);
  selection_legend.AddEntry(
      &no_phase_score,
      Form("ToT only; selected %d", local_calibration.no_phase_nodes), "lp");
  selection_legend.AddEntry(
      &phase_score,
      Form("+ ToT sample; selected %d", local_calibration.phase_nodes), "lp");
  selection_legend.Draw();
  print_page(model_selection, output, pdf,
             plots + "/calibration_model_selection.png");

  TCanvas energy("heldout_energy_distributions",
                 "Held-out nominal energy distributions", 1500, 1000);
  energy.Divide(2, 2);
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t index = detail_indices[position];
    energy.cd(static_cast<int>(position + 1U));
    style_fit(*histograms[index].linear, results[index].linear_fit);
  }
  print_page(energy, output, pdf, plots + "/energy_distributions.png");

  TCanvas comparisons("interpolation_and_censoring_checks",
                      "Interpolation and censoring checks", 1500, 1000);
  comparisons.Divide(2, 2);
  std::vector<std::unique_ptr<TH1D>> comparison_histograms;
  std::vector<std::unique_ptr<TLegend>> comparison_legends;
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t index = detail_indices[position];
    comparisons.cd(static_cast<int>(position + 1U));
    std::unique_ptr<TH1D> primary(static_cast<TH1D*>(
        histograms[index].pchip->Clone(Form("comparison_pchip_%zu", index))));
    std::unique_ptr<TH1D> linear(static_cast<TH1D*>(
        histograms[index].linear->Clone(Form("comparison_linear_%zu", index))));
    std::unique_ptr<TH1D> cap_veto(static_cast<TH1D*>(
        histograms[index].cap_veto->Clone(Form("comparison_cap_%zu", index))));
    for (TH1D* histogram : {primary.get(), linear.get(), cap_veto.get()}) {
      for (TObject* object : *histogram->GetListOfFunctions()) {
        if (object != nullptr) {
          object->SetBit(TF1::kNotDraw, kTRUE);
        }
      }
    }
    primary->SetTitle(Form("Run %d, %.0f GeV;Energy [GeV];Normalized events",
                           runs[index].run, runs[index].energy));
    primary->Scale(1.0 / primary->Integral());
    linear->Scale(1.0 / linear->Integral());
    cap_veto->Scale(1.0 / cap_veto->Integral());
    primary->SetLineColor(kBlue + 1);
    linear->SetLineColor(kRed + 1);
    cap_veto->SetLineColor(kMagenta + 1);
    primary->Draw("hist");
    linear->Draw("hist same");
    cap_veto->Draw("hist same");
    std::unique_ptr<TLegend> legend(new TLegend(0.14, 0.64, 0.58, 0.88));
    legend->AddEntry(linear.get(), "Piecewise linear nominal", "l");
    legend->AddEntry(primary.get(), "PCHIP systematic", "l");
    legend->AddEntry(cap_veto.get(), "Nominal, ToT=4088 veto", "l");
    legend->Draw();
    comparison_histograms.push_back(std::move(primary));
    comparison_histograms.push_back(std::move(linear));
    comparison_histograms.push_back(std::move(cap_veto));
    comparison_legends.push_back(std::move(legend));
  }
  print_page(comparisons, output, pdf,
             plots + "/interpolation_censoring_comparison.png");

  TCanvas transition("adc_tot_transition_closure",
                     "ADC-ToT transition closure", 1500, 1000);
  transition.Divide(2, 2);
  std::vector<std::unique_ptr<TGraphErrors>> transition_graphs;
  std::vector<std::unique_ptr<TGraphErrors>> transition_core_graphs;
  std::vector<std::unique_ptr<TLine>> transition_unity_lines;
  std::vector<std::unique_ptr<TLegend>> transition_legends;
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t run_index = detail_indices[position];
    transition.cd(static_cast<int>(position + 1U));
    std::array<std::vector<double>, kSipms + 1> bins;
    std::array<std::vector<double>, kSipms + 1> core_bins;
    for (const EventRecord& record : records) {
      if (record.run == runs[run_index].run && !record.training &&
          record.rejection == Rejection::kSelected &&
          record.central_tot_channels >= 0 &&
          record.central_tot_channels <= kSipms) {
        const double response = record.energy_local_loeo / record.beam_energy;
        bins[record.central_tot_channels].push_back(response);
        if (record.energy_local_loeo >=
                results[run_index].local_loeo_fit.fit_low &&
            record.energy_local_loeo <=
                results[run_index].local_loeo_fit.fit_high) {
          core_bins[record.central_tot_channels].push_back(response);
        }
      }
    }
    int point_count = 0;
    for (const auto& values : bins) {
      point_count += values.size() >= 10U;
    }
    std::unique_ptr<TGraphErrors> graph(new TGraphErrors(point_count));
    graph->SetName(Form("transition_closure_run%d", runs[run_index].run));
    graph->SetTitle(Form("Run %d, %.0f GeV;Central channels using ToT;"
                         "Mean E_{reco}/E_{beam}",
                         runs[run_index].run, runs[run_index].energy));
    int point = 0;
    for (int count = 0; count <= kSipms; ++count) {
      if (bins[count].size() < 10U) {
        continue;
      }
      const double average = mean(bins[count]);
      double variance = 0.0;
      for (const double value : bins[count]) {
        variance += (value - average) * (value - average);
      }
      variance /= static_cast<double>(bins[count].size() - 1U);
      graph->SetPoint(point, count, average);
      graph->SetPointError(point, 0.0,
                           std::sqrt(variance / bins[count].size()));
      ++point;
    }
    graph->SetMarkerStyle(20);
    graph->SetMarkerColor(kGray + 2);
    graph->Draw("AP");
    graph->GetXaxis()->SetLimits(-0.5, 16.5);
    int core_points = 0;
    for (const auto& values : core_bins) {
      core_points += values.size() >= 10U;
    }
    std::unique_ptr<TGraphErrors> core(new TGraphErrors(core_points));
    core->SetName(Form("transition_core_closure_run%d", runs[run_index].run));
    point = 0;
    for (int count = 0; count <= kSipms; ++count) {
      if (core_bins[count].size() < 10U) {
        continue;
      }
      const double average = mean(core_bins[count]);
      double variance = 0.0;
      for (const double value : core_bins[count]) {
        variance += (value - average) * (value - average);
      }
      variance /= static_cast<double>(core_bins[count].size() - 1U);
      core->SetPoint(point, count, average);
      core->SetPointError(point, 0.0,
                          std::sqrt(variance / core_bins[count].size()));
      ++point;
    }
    core->SetMarkerStyle(24);
    core->SetMarkerColor(kRed + 1);
    core->Draw("P same");
    std::unique_ptr<TLine> unity(new TLine(-0.5, 1.0, 16.5, 1.0));
    unity->SetLineStyle(2);
    unity->Draw();
    std::unique_ptr<TLegend> legend(new TLegend(0.14, 0.73, 0.50, 0.88));
    legend->AddEntry(graph.get(), "All selected", "p");
    legend->AddEntry(core.get(), "Inside frozen core-fit range", "p");
    legend->Draw();
    transition_graphs.push_back(std::move(graph));
    transition_core_graphs.push_back(std::move(core));
    transition_unity_lines.push_back(std::move(unity));
    transition_legends.push_back(std::move(legend));
  }
  print_page(transition, output, pdf, plots + "/transition_closure.png");

  TCanvas summary("energy_response_and_resolution",
                  "Energy response and resolution", 1500, 1000);
  summary.Divide(2, 2);
  summary.cd(1);
  TGraphErrors response(static_cast<int>(runs.size()));
  response.SetName("heldout_energy_response");
  response.SetTitle("Held-out energy response;Beam energy [GeV];"
                    "Gaussian #mu / E_{beam}");
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    response.SetPoint(index, runs[index].energy,
                      results[index].linear_fit.mean / runs[index].energy);
    response.SetPointError(index, 0.0,
                           results[index].linear_fit.mean_error /
                               runs[index].energy);
  }
  response.SetMarkerStyle(20);
  response.Draw("AP");
  TLine response_unity(runs.front().energy - 0.2, 1.0,
                       runs.back().energy + 0.2, 1.0);
  response_unity.SetLineStyle(2);
  response_unity.Draw();

  summary.cd(2);
  TGraphErrors resolution_graph(static_cast<int>(runs.size()));
  TGraphErrors linear_resolution(static_cast<int>(runs.size()));
  TGraphErrors cap_veto_resolution(static_cast<int>(runs.size()));
  resolution_graph.SetName("heldout_resolution_piecewise_linear_nominal");
  linear_resolution.SetName("heldout_resolution_pchip_systematic");
  cap_veto_resolution.SetName("heldout_resolution_tot_upper_code_veto");
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    resolution_graph.SetPoint(index, runs[index].energy,
                              100.0 * results[index].linear_fit.resolution);
    resolution_graph.SetPointError(
        index, 0.0, 100.0 * results[index].linear_fit.resolution_error);
    linear_resolution.SetPoint(index, runs[index].energy,
                               100.0 * results[index].pchip_fit.resolution);
    cap_veto_resolution.SetPoint(index, runs[index].energy,
                                 100.0 * results[index].cap_veto_fit.resolution);
  }
  resolution_graph.SetTitle("Held-out Gaussian-core resolution;"
                            "Beam energy [GeV];#sigma/#mu [%]");
  resolution_graph.SetMarkerStyle(20);
  resolution_graph.SetMarkerColor(kBlue + 1);
  resolution_graph.SetLineColor(kBlue + 1);
  resolution_graph.Draw("AP");
  resolution_graph.GetXaxis()->SetLimits(0.7, runs.back().energy + 0.3);
  linear_resolution.SetMarkerStyle(24);
  linear_resolution.SetMarkerColor(kRed + 1);
  linear_resolution.SetLineColor(kRed + 1);
  linear_resolution.Draw("P same");
  cap_veto_resolution.SetMarkerStyle(26);
  cap_veto_resolution.SetMarkerColor(kMagenta + 1);
  cap_veto_resolution.SetLineColor(kMagenta + 1);
  cap_veto_resolution.Draw("P same");
  TGraph one_gev(1);
  one_gev.SetPoint(0, 1.0, 4.0256);
  one_gev.SetMarkerStyle(29);
  one_gev.SetMarkerSize(1.5);
  one_gev.SetMarkerColor(kBlack);
  one_gev.Draw("P same");
  TLegend resolution_legend(0.50, 0.60, 0.88, 0.88);
  resolution_legend.AddEntry(&resolution_graph, "Piecewise linear nominal", "p");
  resolution_legend.AddEntry(&linear_resolution, "PCHIP systematic", "p");
  resolution_legend.AddEntry(&cap_veto_resolution, "ToT=4088 veto", "p");
  resolution_legend.AddEntry(&one_gev, "Run 411 ADC reference", "p");
  resolution_legend.Draw();

  summary.cd(3);
  TGraph selected_fraction(static_cast<int>(runs.size()));
  selected_fraction.SetName("heldout_selection_fraction");
  selected_fraction.SetTitle(
      "Held-out event retention;Beam energy [GeV];Selected fraction");
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    const double expected_validation = 0.5 * audits[index].analyzed_entries;
    selected_fraction.SetPoint(index, runs[index].energy,
                               results[index].pchip_validation.size() /
                                   expected_validation);
  }
  selected_fraction.SetMarkerStyle(20);
  selected_fraction.Draw("ALP");
  selected_fraction.GetYaxis()->SetRangeUser(0.0, 1.05);

  summary.cd(4);
  TGraph cap_fraction(static_cast<int>(runs.size()));
  TGraph multiple_fraction(static_cast<int>(runs.size()));
  cap_fraction.SetName("central_capped_tot_fraction");
  multiple_fraction.SetName("multiple_tot_event_fraction");
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    long long capped = 0;
    long long single = 0;
    for (const int channel : detector.central_channels) {
      capped += audits[index].channels[channel].capped_tot;
      single += audits[index].channels[channel].single_tot;
    }
    cap_fraction.SetPoint(index, runs[index].energy,
                          single > 0 ? static_cast<double>(capped) / single
                                     : 0.0);
    multiple_fraction.SetPoint(
        index, runs[index].energy,
        static_cast<double>(audits[index].any_multiple_tot) /
            audits[index].analyzed_entries);
  }
  cap_fraction.SetTitle("Flagged ToT conditions;Beam energy [GeV];Fraction");
  cap_fraction.SetMarkerStyle(20);
  cap_fraction.SetLineColor(kRed + 1);
  cap_fraction.SetMarkerColor(kRed + 1);
  cap_fraction.Draw("ALP");
  multiple_fraction.SetMarkerStyle(21);
  multiple_fraction.SetLineColor(kBlue + 1);
  multiple_fraction.SetMarkerColor(kBlue + 1);
  multiple_fraction.Draw("LP same");
  TLegend flag_legend(0.50, 0.72, 0.88, 0.88);
  flag_legend.AddEntry(&cap_fraction, "ToT = 4088 channel fraction", "lp");
  flag_legend.AddEntry(&multiple_fraction, "Multi-ToT event fraction", "lp");
  flag_legend.Draw();
  print_page(summary, output, pdf, plots + "/resolution_summary.png");

  TCanvas improved("eventwise_calibration_results",
                   "Event-wise ToT calibration results", 1500, 1000);
  improved.Divide(2, 2);
  std::vector<std::unique_ptr<TH1D>> improved_histograms;
  std::vector<std::unique_ptr<TLegend>> improved_legends;
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t index = detail_indices[position];
    improved.cd(static_cast<int>(position + 1U));
    std::unique_ptr<TH1D> baseline(static_cast<TH1D*>(
        histograms[index].linear->Clone(Form("improved_linear_%zu", index))));
    std::unique_ptr<TH1D> eventwise(static_cast<TH1D*>(
        histograms[index].eventwise->Clone(Form("improved_eventwise_%zu", index))));
    std::unique_ptr<TH1D> phase(static_cast<TH1D*>(
        histograms[index].phase->Clone(Form("improved_phase_%zu", index))));
    std::unique_ptr<TH1D> all16(static_cast<TH1D*>(
        histograms[index].phase_all16->Clone(Form("improved_all16_%zu", index))));
    for (TH1D* histogram :
         {baseline.get(), eventwise.get(), phase.get(), all16.get()}) {
      for (TObject* object : *histogram->GetListOfFunctions()) {
        if (object != nullptr) {
          object->SetBit(TF1::kNotDraw, kTRUE);
        }
      }
      if (histogram->Integral() > 0.0) {
        histogram->Scale(1.0 / histogram->Integral());
      }
    }
    baseline->SetTitle(Form("Run %d, %.0f GeV;Energy [GeV];Normalized events",
                            runs[index].run, runs[index].energy));
    baseline->SetLineColor(kGray + 2);
    eventwise->SetLineColor(kBlue + 1);
    phase->SetLineColor(kRed + 1);
    all16->SetLineColor(kGreen + 2);
    baseline->Draw("hist");
    eventwise->Draw("hist same");
    phase->Draw("hist same");
    all16->Draw("hist same");
    std::unique_ptr<TLegend> legend(new TLegend(0.14, 0.59, 0.65, 0.88));
    legend->AddEntry(
        baseline.get(),
        Form("Four-anchor baseline: %.2f%%",
             100.0 * results[index].linear_fit.resolution),
        "l");
    legend->AddEntry(
        eventwise.get(),
        Form("Event-wise quadratic: %.2f%%",
             100.0 * results[index].eventwise_fit.resolution),
        "l");
    legend->AddEntry(
        phase.get(),
        Form("+ ToT sample: %.2f%%",
             100.0 * results[index].phase_fit.resolution),
        "l");
    legend->AddEntry(
        all16.get(),
        Form("+ sample, all 16 ToT: %.2f%%",
             100.0 * results[index].phase_all16_fit.resolution),
        "l");
    legend->Draw();
    improved_histograms.push_back(std::move(baseline));
    improved_histograms.push_back(std::move(eventwise));
    improved_histograms.push_back(std::move(phase));
    improved_histograms.push_back(std::move(all16));
    improved_legends.push_back(std::move(legend));
  }
  print_page(improved, output, pdf,
             plots + "/eventwise_calibration_comparison.png");

  TCanvas phase_fits("phase_aware_energy_fits",
                     "Phase-aware held-out energy fits", 1500, 1000);
  phase_fits.Divide(2, 2);
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t index = detail_indices[position];
    phase_fits.cd(static_cast<int>(position + 1U));
    style_fit(*histograms[index].phase, results[index].phase_fit);
  }
  print_page(phase_fits, output, pdf,
             plots + "/phase_aware_energy_fits.png");

  TCanvas strict_fits("all16_no_upper_code_energy_fits",
                      "All-16-ToT no-upper-code energy fits", 1500, 1000);
  strict_fits.Divide(2, 2);
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t index = detail_indices[position];
    strict_fits.cd(static_cast<int>(position + 1U));
    style_fit(*histograms[index].phase_all16_no_cap,
              results[index].phase_all16_no_cap_fit);
  }
  print_page(strict_fits, output, pdf,
             plots + "/all16_no_upper_code_energy_fits.png");

  TCanvas dense_holdout_fits("dense_energy_holdout_fits",
                             "Dense local energy-holdout fits", 1500, 1000);
  dense_holdout_fits.Divide(2, 2);
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t index = detail_indices[position];
    dense_holdout_fits.cd(static_cast<int>(position + 1U));
    style_fit(*histograms[index].local_loeo, results[index].local_loeo_fit);
  }
  print_page(dense_holdout_fits, output, pdf,
             plots + "/dense_energy_holdout_fits.png");

  TCanvas dense_strict_fits("dense_energy_holdout_strict_fits",
                            "Dense local strict energy-holdout fits", 1500,
                            1000);
  dense_strict_fits.Divide(2, 2);
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t index = detail_indices[position];
    dense_strict_fits.cd(static_cast<int>(position + 1U));
    style_fit(*histograms[index].local_loeo_all16_no_cap,
              results[index].local_loeo_all16_no_cap_fit);
  }
  print_page(dense_strict_fits, output, pdf,
             plots + "/dense_energy_holdout_strict_fits.png");

  TCanvas covariance_canvas("central_channel_correlations",
                            "Central-channel correlations", 1500, 1000);
  covariance_canvas.Divide(2, 2);
  std::vector<std::unique_ptr<TH2D>> correlation_histograms;
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t index = detail_indices[position];
    covariance_canvas.cd(static_cast<int>(position + 1U));
    std::unique_ptr<TH2D> histogram(new TH2D(
        Form("central_correlation_run%d", covariance[index].run),
        Form("Run %d, %.0f GeV, Gaussian core, 16 ToT, no 4088;SiPM i;SiPM j",
             covariance[index].run, covariance[index].energy),
        kSipms, -0.5, 15.5, kSipms, -0.5, 15.5));
    histogram->SetDirectory(nullptr);
    for (int first = 0; first < kSipms; ++first) {
      for (int second = 0; second < kSipms; ++second) {
        histogram->SetBinContent(
            first + 1, second + 1,
            covariance[index].correlation[first * kSipms + second]);
      }
    }
    histogram->SetMinimum(-1.0);
    histogram->SetMaximum(1.0);
    histogram->SetStats(kFALSE);
    histogram->Draw("colz");
    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.032);
    label.DrawLatex(
        0.13, 0.92,
        Form("off-diagonal share %.1f%%, leading mode %.1f%%",
             100.0 * covariance[index].off_diagonal_fraction,
             100.0 * covariance[index].leading_eigen_fraction));
    correlation_histograms.push_back(std::move(histogram));
  }
  print_page(covariance_canvas, output, pdf,
             plots + "/central_channel_correlations.png");

  TCanvas component_covariance("central_neighbor_covariance",
                               "Central-neighbor covariance", 1500, 1000);
  component_covariance.Divide(2, 2);
  std::vector<std::unique_ptr<TH2D>> component_histograms;
  for (std::size_t position = 0U; position < detail_indices.size(); ++position) {
    const std::size_t index = detail_indices[position];
    std::vector<double> central_values;
    std::vector<double> neighbor_values;
    for (const EventRecord& record : records) {
      if (record.run == runs[index].run && !record.training &&
          record.eventwise_valid && record.all_central_tot &&
          record.capped_tot_channels == 0 &&
          record.energy_phase_aware >=
              results[index].phase_all16_no_cap_fit.fit_low &&
          record.energy_phase_aware <=
              results[index].phase_all16_no_cap_fit.fit_high) {
        central_values.push_back(record.phase_central_energy);
        neighbor_values.push_back(record.phase_neighbor_energy);
      }
    }
    const double central_low = high_energy_tot::quantile(central_values, 0.01);
    const double central_high = high_energy_tot::quantile(central_values, 0.99);
    const double neighbor_low =
        high_energy_tot::quantile(neighbor_values, 0.01);
    const double neighbor_high =
        high_energy_tot::quantile(neighbor_values, 0.99);
    component_covariance.cd(static_cast<int>(position + 1U));
    std::unique_ptr<TH2D> histogram(new TH2D(
        Form("central_neighbor_run%d", runs[index].run),
        Form("Run %d, %.0f GeV;Central crystal [GeV];Eight neighbors [GeV]",
             runs[index].run, runs[index].energy),
        80, central_low, central_high, 80, neighbor_low, neighbor_high));
    histogram->SetDirectory(nullptr);
    histogram->SetStats(kFALSE);
    for (std::size_t event = 0U; event < central_values.size(); ++event) {
      histogram->Fill(central_values[event], neighbor_values[event]);
    }
    histogram->Draw("colz");
    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.034);
    label.DrawLatex(
        0.13, 0.92,
        Form("#rho = %.3f, 2 cov = %.4g GeV^{2}",
             covariance[index].central_neighbor_correlation,
             2.0 * covariance[index].central_neighbor_covariance));
    component_histograms.push_back(std::move(histogram));
  }
  print_page(component_covariance, output, pdf,
             plots + "/central_neighbor_covariance.png");

  TCanvas dense_summary("dense_response_transition_summary",
                        "Dense response and transition summary", 1500, 1000);
  dense_summary.Divide(2, 2);
  dense_summary.cd(1);
  TGraphErrors dense_full_response;
  TGraphErrors dense_holdout_response;
  TGraphErrors dense_phase_response;
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    const int point = static_cast<int>(index);
    dense_full_response.SetPoint(
        point, runs[index].energy,
        results[index].local_fit.mean / runs[index].energy);
    dense_holdout_response.SetPoint(
        point, runs[index].energy,
        results[index].local_loeo_fit.mean / runs[index].energy);
    dense_holdout_response.SetPointError(
        point, 0.0, results[index].local_loeo_fit.mean_error /
                        runs[index].energy);
    dense_phase_response.SetPoint(
        point, runs[index].energy,
        results[index].local_phase_loeo_fit.mean / runs[index].energy);
  }
  dense_holdout_response.SetTitle(
      "Dense calibration response;Beam energy [GeV];Gaussian #mu/E_{beam}");
  dense_holdout_response.SetMarkerStyle(20);
  dense_holdout_response.SetLineColor(kRed + 1);
  dense_holdout_response.SetMarkerColor(kRed + 1);
  dense_holdout_response.Draw("ALP");
  dense_full_response.SetMarkerStyle(25);
  dense_full_response.SetLineColor(kBlue + 1);
  dense_full_response.SetMarkerColor(kBlue + 1);
  dense_full_response.Draw("LP same");
  dense_phase_response.SetMarkerStyle(24);
  dense_phase_response.SetLineColor(kOrange + 7);
  dense_phase_response.SetMarkerColor(kOrange + 7);
  dense_phase_response.Draw("LP same");
  TLine dense_unity(runs.front().energy, 1.0, runs.back().energy, 1.0);
  dense_unity.SetLineStyle(2);
  dense_unity.Draw();
  TLegend dense_response_legend(0.52, 0.68, 0.88, 0.88);
  dense_response_legend.AddEntry(&dense_full_response,
                                 "Same-energy calibration", "lp");
  dense_response_legend.AddEntry(&dense_holdout_response,
                                 "Energy held out", "lp");
  dense_response_legend.AddEntry(&dense_phase_response,
                                 "+ ToT sample, energy held out", "lp");
  dense_response_legend.Draw();

  dense_summary.cd(2);
  TGraphErrors dense_resolution;
  TGraphErrors dense_phase_resolution;
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    const int point = static_cast<int>(index);
    dense_resolution.SetPoint(
        point, runs[index].energy,
        100.0 * results[index].local_loeo_fit.resolution);
    dense_resolution.SetPointError(
        point, 0.0, 100.0 * results[index].local_loeo_fit.resolution_error);
    dense_phase_resolution.SetPoint(
        point, runs[index].energy,
        100.0 * results[index].local_phase_loeo_fit.resolution);
  }
  dense_resolution.SetTitle(
      "Energy-held-out resolution;Beam energy [GeV];#sigma/#mu [%]");
  dense_resolution.SetMarkerStyle(20);
  dense_resolution.SetLineColor(kRed + 1);
  dense_resolution.SetMarkerColor(kRed + 1);
  dense_resolution.Draw("ALP");
  dense_phase_resolution.SetMarkerStyle(24);
  dense_phase_resolution.SetLineColor(kOrange + 7);
  dense_phase_resolution.SetMarkerColor(kOrange + 7);
  dense_phase_resolution.Draw("LP same");
  TLegend dense_resolution_legend(0.55, 0.74, 0.88, 0.88);
  dense_resolution_legend.AddEntry(&dense_resolution, "ToT only", "lp");
  dense_resolution_legend.AddEntry(&dense_phase_resolution, "+ ToT sample",
                                   "lp");
  dense_resolution_legend.Draw();

  dense_summary.cd(3);
  TGraph all16_fraction;
  TGraph strict_fraction;
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    const double denominator =
        static_cast<double>(results[index].local_loeo_validation.size());
    all16_fraction.SetPoint(
        index, runs[index].energy,
        denominator > 0.0
            ? results[index].local_loeo_all16_validation.size() / denominator
            : 0.0);
    strict_fraction.SetPoint(
        index, runs[index].energy,
        denominator > 0.0
            ? results[index].local_loeo_all16_no_cap_validation.size() /
                  denominator
            : 0.0);
  }
  all16_fraction.SetTitle(
      "Central-ToT selection efficiency;Beam energy [GeV];Fraction of valid events");
  all16_fraction.SetMarkerStyle(20);
  all16_fraction.SetLineColor(kBlue + 1);
  all16_fraction.SetMarkerColor(kBlue + 1);
  all16_fraction.Draw("ALP");
  all16_fraction.GetYaxis()->SetRangeUser(0.0, 1.05);
  strict_fraction.SetMarkerStyle(24);
  strict_fraction.SetLineColor(kGreen + 2);
  strict_fraction.SetMarkerColor(kGreen + 2);
  strict_fraction.Draw("LP same");
  TLegend efficiency_legend(0.53, 0.72, 0.88, 0.88);
  efficiency_legend.AddEntry(&all16_fraction, "All 16 central ToTs", "lp");
  efficiency_legend.AddEntry(&strict_fraction, "All 16, no 4088", "lp");
  efficiency_legend.Draw();

  dense_summary.cd(4);
  TGraph capped_fraction_dense;
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    long long capped = 0;
    long long single = 0;
    for (const int channel : detector.central_channels) {
      capped += audits[index].channels[channel].capped_tot;
      single += audits[index].channels[channel].single_tot;
    }
    capped_fraction_dense.SetPoint(
        index, runs[index].energy,
        single > 0 ? static_cast<double>(capped) / single : 0.0);
  }
  capped_fraction_dense.SetTitle(
      "Upper-code occupancy;Beam energy [GeV];Fraction of central ToTs at 4088");
  capped_fraction_dense.SetMarkerStyle(20);
  capped_fraction_dense.SetLineColor(kMagenta + 1);
  capped_fraction_dense.SetMarkerColor(kMagenta + 1);
  capped_fraction_dense.Draw("ALP");
  print_page(dense_summary, output, pdf,
             plots + "/dense_response_transition_summary.png");

  TCanvas combined("dense_resolution_1_to_5p4_gev",
                   "Dense resolution from 1 to 5.4 GeV", 1200, 800);
  TGraphErrors quadratic_resolution;
  TGraphErrors local_full_resolution;
  TGraphErrors local_holdout_resolution;
  TGraphErrors local_phase_holdout_resolution;
  TGraphErrors local_strict_resolution;
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    const int point = static_cast<int>(index);
    quadratic_resolution.SetPoint(
        point, runs[index].energy, 100.0 * results[index].phase_fit.resolution);
    local_full_resolution.SetPoint(
        point, runs[index].energy, 100.0 * results[index].local_fit.resolution);
    local_holdout_resolution.SetPoint(
        point, runs[index].energy,
        100.0 * results[index].local_loeo_fit.resolution);
    local_holdout_resolution.SetPointError(
        point, 0.0, 100.0 * results[index].local_loeo_fit.resolution_error);
    local_phase_holdout_resolution.SetPoint(
        point, runs[index].energy,
        100.0 * results[index].local_phase_loeo_fit.resolution);
    if (results[index].local_loeo_all16_no_cap_fit.valid) {
      const int strict_point = local_strict_resolution.GetN();
      local_strict_resolution.SetPoint(
          strict_point, runs[index].energy,
          100.0 * results[index].local_loeo_all16_no_cap_fit.resolution);
      local_strict_resolution.SetPointError(
          strict_point, 0.0,
          100.0 *
              results[index].local_loeo_all16_no_cap_fit.resolution_error);
    }
  }
  local_holdout_resolution.SetTitle(
      "Dense-scan energy resolution;Beam energy [GeV];"
      "Gaussian-core #sigma/#mu [%]");
  local_holdout_resolution.SetMarkerStyle(20);
  local_holdout_resolution.SetMarkerColor(kRed + 1);
  local_holdout_resolution.SetLineColor(kRed + 1);
  local_holdout_resolution.Draw("ALP");
  local_holdout_resolution.GetXaxis()->SetLimits(0.7, 5.65);
  quadratic_resolution.SetMarkerStyle(24);
  quadratic_resolution.SetMarkerColor(kGray + 2);
  quadratic_resolution.SetLineColor(kGray + 2);
  quadratic_resolution.Draw("LP same");
  local_full_resolution.SetMarkerStyle(25);
  local_full_resolution.SetMarkerColor(kBlue + 1);
  local_full_resolution.SetLineColor(kBlue + 1);
  local_full_resolution.Draw("LP same");
  local_phase_holdout_resolution.SetMarkerStyle(27);
  local_phase_holdout_resolution.SetMarkerColor(kOrange + 7);
  local_phase_holdout_resolution.SetLineColor(kOrange + 7);
  local_phase_holdout_resolution.Draw("LP same");
  local_strict_resolution.SetMarkerStyle(26);
  local_strict_resolution.SetMarkerColor(kGreen + 2);
  local_strict_resolution.SetLineColor(kGreen + 2);
  local_strict_resolution.Draw("LP same");
  TGraphErrors one_gev_resolution(1);
  one_gev_resolution.SetPoint(0, 1.0, 4.0256);
  one_gev_resolution.SetPointError(0, 0.0, 0.0206);
  one_gev_resolution.SetMarkerStyle(29);
  one_gev_resolution.SetMarkerSize(1.6);
  one_gev_resolution.Draw("P same");
  TLegend combined_legend(0.47, 0.57, 0.88, 0.88);
  combined_legend.AddEntry(&one_gev_resolution, "1 GeV ADC reference", "p");
  combined_legend.AddEntry(&quadratic_resolution,
                           "Previous global quadratic + sample", "lp");
  combined_legend.AddEntry(&local_full_resolution,
                           "Dense local, same-energy calibration", "lp");
  combined_legend.AddEntry(&local_holdout_resolution,
                           "Dense local, energy held out", "lp");
  combined_legend.AddEntry(&local_phase_holdout_resolution,
                           "Dense local + sample, energy held out", "lp");
  combined_legend.AddEntry(&local_strict_resolution,
                           "Energy held out, 16 ToT, no 4088", "lp");
  combined_legend.Draw();
  print_page(combined, output, pdf,
             plots + "/resolution_1_to_5p4_gev.png");

  opener.Print((pdf + "]").c_str());
}

int run_analysis(const Options& options) {
  TH1::AddDirectory(kFALSE);
  const std::vector<RunConfig> runs = load_runs(options);
  const DetectorConfig detector = load_detector_config(options);
  const double adc_scale = load_adc_scale(options.adc_scale_root);
  ensure_directory(options.output);

  std::vector<RunAudit> audits;
  std::vector<std::array<CalibrationAccumulator, kSipms>> accumulators;
  first_pass(options, runs, detector, adc_scale, audits, accumulators);
  const std::array<ChannelCalibration, kSipms> central_calibration =
      build_central_calibration(runs, detector, accumulators);
  const std::array<std::array<QuadraticCalibration, 2>, kSipms>
      eventwise_calibration =
          build_eventwise_calibrations(runs, accumulators);
  const LocalCalibrationSet local_calibration =
      build_local_calibrations(runs, accumulators);
  std::vector<RunResult> results;
  const std::vector<EventRecord> records = second_pass(
      options, runs, detector, adc_scale, central_calibration,
      eventwise_calibration, local_calibration, results);
  std::vector<RunHistograms> histograms = fit_run_results(results);
  const std::vector<CovarianceResult> covariance =
      calculate_covariance(runs, records, results);

  write_alignment_csv(options.output + "/alignment_summary.csv", runs, audits);
  write_audit_csv(options.output + "/tot_audit.csv", runs, detector, audits);
  write_calibration_csvs(options.output, detector, central_calibration);
  write_eventwise_calibration_csv(
      options.output + "/eventwise_tot_calibration.csv", detector,
      eventwise_calibration);
  write_local_calibration_csvs(options.output, detector, local_calibration);
  write_covariance_csvs(options.output, covariance);
  write_resolution_csv(options.output + "/energy_resolution.csv", results);
  write_dense_closure_csv(options.output + "/leave_one_energy_out_closure.csv",
                          results);
  write_event_csv(options.output + "/event_reconstruction.csv", records);
  write_transition_csv(options.output + "/transition_closure.csv", runs,
                       results, records);
  write_summary_text(options.output + "/summary.txt", options, runs, audits,
                     results, adc_scale, central_calibration,
                     eventwise_calibration, local_calibration, covariance);

  const std::string root_path =
      options.output + "/high_energy_tot_analysis.root";
  std::unique_ptr<TFile> output(TFile::Open(root_path.c_str(), "RECREATE"));
  if (!output || output->IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_trees(*output, records, central_calibration, results, adc_scale);
  output->cd();
  TNamed nominal_model(
      "nominal_tot_interpolation",
      "Per-channel dense local monotone event-level calibration with monotone "
      "response closure; energy-held-out rows are the interpolation validation");
  nominal_model.Write();
  for (RunHistograms& run_histograms : histograms) {
    run_histograms.pchip->Write();
    run_histograms.linear->Write();
    run_histograms.ring_veto->Write();
    run_histograms.cap_veto->Write();
    run_histograms.eventwise->Write();
    run_histograms.phase->Write();
    run_histograms.phase_all16->Write();
    run_histograms.phase_all16_no_cap->Write();
    run_histograms.local->Write();
    run_histograms.local_phase->Write();
    run_histograms.local_loeo->Write();
    run_histograms.local_phase_loeo->Write();
    run_histograms.local_loeo_all16->Write();
    run_histograms.local_loeo_all16_no_cap->Write();
  }
  write_report(*output, options.output, runs, detector, audits, accumulators,
               central_calibration, eventwise_calibration, local_calibration,
               records, results, histograms, covariance);
  const int previous_error_level = gErrorIgnoreLevel;
  gErrorIgnoreLevel = kFatal;
  output->Close();
  output.reset();
  gErrorIgnoreLevel = previous_error_level;

  std::cout << std::fixed << std::setprecision(4)
            << "High-energy hybrid analysis complete\n";
  for (const RunResult& result : results) {
    std::cout << "  Run " << result.config.run << " (" << result.config.energy
              << " GeV): dense energy-holdout "
              << 100.0 * result.local_loeo_fit.resolution << " +/- "
              << 100.0 * result.local_loeo_fit.resolution_error
              << "% held-out Gaussian-core resolution, mean "
              << result.local_loeo_fit.mean << " GeV; all16/no-cap "
              << 100.0 * result.local_loeo_all16_no_cap_fit.resolution
              << "%\n";
  }
  std::cout << "  output: " << options.output << '\n';
  return 0;
}

}  // namespace high_energy_tot_app

int main(int argc, char** argv) {
  try {
    auto parsed = high_energy_tot_app::parse_options(argc, argv);
    if (parsed.second) {
      high_energy_tot_app::print_help(argv[0]);
      return 0;
    }
    if (parsed.first.max_events > 0 &&
        parsed.first.output == "outputs/high_energy_tot") {
      parsed.first.output = "outputs/high_energy_tot_diagnostic";
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(high_energy_tot_app::filtered_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetOptFit(0);
    return high_energy_tot_app::run_analysis(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
