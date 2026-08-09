/*
 * Recovered frozen December 2025 cluster-response builder.
 *
 * This is the recovered production implementation.  The code below this file
 * header is the frozen algorithm and must remain unchanged unless every
 * downstream calibration and plot is deliberately regenerated and validated.
 *
 * Pipeline role and baseline/validation boundary
 * ----------------------------------------------
 * This is the second calibration stage, applied after the dense per-SiPM ToT
 * reconstruction in analyze_high_energy_tot.cpp.  It fits a single monotone
 * cluster mapping F(E_local) from strict *training* events.  The resulting
 * cluster_response_calibration.csv is the frozen interface consumed by the
 * December final-plot macros.  Held-out validation events are intentionally
 * not used here; they test this mapping downstream.  The low-energy anchors
 * below about 1.8 GeV are pathological, so downstream production selections
 * retain channelwise energy there and apply F only in its supported range.
 *
 * Event selection
 * ---------------
 * From hybrid_events, accept only a run marked calibrate_tot=true in
 * config/high_energy_dense_regularized_evaluation.csv and require training,
 * rejection==0, eventwise_valid, all_central_tot, capped_tot_channels==0,
 * and finite energy_local_gev.  Thus every one of the 16 central channels uses
 * an uncensored ToT and neighbor-ToT/quality failures have already been vetoed.
 * Peak anchors use iterative binned log-Gaussian fits with a robust-moment
 * fallback; unusable runs are recorded and skipped, and at least four anchors
 * are required.  Closure iterations update a weighted-isotonic, strictly
 * increasing PCHIP mapping.
 *
 * Inputs and outputs (relative to project_directory)
 * --------------------------------------------------
 * Inputs:
 *   outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root
 *     (hybrid_events)
 *   config/high_energy_dense_regularized_evaluation.csv
 * Outputs under outputs/high_energy_tot_dense_regularized_eval/
 * cluster_response_v2/:
 *   cluster_response_calibration.csv, cluster_response_run_status.csv,
 *   cluster_response_calibration.root, .png, and .pdf.
 *
 * Exact invocation and dependencies
 * ---------------------------------
 * From the release root, with ROOT 6.22 available:
 *   root -l -b -q \
 *     'macros/build_strict_cluster_response_calibration_v2.C(".",2.0,4,240,40)'
 * The five positional parameters are project directory, Gaussian half-window
 * in sigma, closure iterations, fit bins, and minimum events.  ROOT macros do
 * not provide --help; this signature and header are the command reference,
 * and invalid/missing inputs raise a descriptive exception.  Dependencies are
 * ROOT's Core, Hist, Graf, Gpad, Tree, and RIO libraries plus the C++ standard
 * library; no other release macro is included.
 */

#include <TCanvas.h>
#include <TFile.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TH1D.h>
#include <TLegend.h>
#include <TLine.h>
#include <TLatex.h>
#include <TStyle.h>
#include <TSystem.h>
#include <TTree.h>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cluster_response_builder_v2 {

struct RunSpec {
  int run;
  double energy;
  bool calibrate;
  RunSpec(int r, double e, bool c) : run(r), energy(e), calibrate(c) {}
};

struct FitResult {
  bool valid;
  bool used_fallback;
  long long entries;
  double mean;
  double mean_error;
  double sigma;
  double sigma_error;
  double resolution;
  double low;
  double high;
  double amplitude;
  FitResult()
      : valid(false), used_fallback(false), entries(0), mean(0.0),
        mean_error(0.0), sigma(0.0), sigma_error(0.0), resolution(0.0),
        low(0.0), high(0.0), amplitude(0.0) {}
};

std::string join_path(const std::string& base, const std::string& child) {
  if (child.empty()) return base;
  if (!child.empty() && child[0] == '/') return child;
  if (base.empty() || base == ".") return child;
  if (base[base.size() - 1] == '/') return base + child;
  return base + "/" + child;
}

bool file_exists(const std::string& path) {
  return gSystem->AccessPathName(path.c_str()) == kFALSE;
}

std::string trim(const std::string& text) {
  std::size_t first = 0;
  while (first < text.size() &&
         std::isspace(static_cast<unsigned char>(text[first]))) ++first;
  std::size_t last = text.size();
  while (last > first &&
         std::isspace(static_cast<unsigned char>(text[last - 1]))) --last;
  return text.substr(first, last - first);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream input(line);
  std::string field;
  while (std::getline(input, field, ',')) {
    if (!field.empty() && field[field.size() - 1] == '\r') field.pop_back();
    fields.push_back(trim(field));
  }
  if (!line.empty() && line[line.size() - 1] == ',') fields.push_back("");
  return fields;
}

bool parse_bool(const std::string& text) {
  const std::string value = trim(text);
  if (value == "true" || value == "TRUE" || value == "1") return true;
  if (value == "false" || value == "FALSE" || value == "0") return false;
  throw std::runtime_error("invalid boolean value: " + text);
}

std::vector<RunSpec> load_calibration_runs(const std::string& path) {
  std::ifstream input(path.c_str());
  if (!input) throw std::runtime_error("cannot open run configuration: " + path);
  std::string line;
  if (!std::getline(input, line))
    throw std::runtime_error("empty run configuration: " + path);
  const std::vector<std::string> header = split_csv(line);
  std::map<std::string, std::size_t> columns;
  for (std::size_t i = 0; i < header.size(); ++i) columns[header[i]] = i;
  if (columns.count("run") == 0 || columns.count("energy_gev") == 0)
    throw std::runtime_error(path + ": missing run or energy_gev column");

  std::vector<RunSpec> runs;
  while (std::getline(input, line)) {
    if (trim(line).empty()) continue;
    const std::vector<std::string> fields = split_csv(line);
    if (fields.size() != header.size())
      throw std::runtime_error(path + ": malformed row: " + line);
    const int run = std::stoi(fields[columns["run"]]);
    const double energy = std::stod(fields[columns["energy_gev"]]);
    bool calibrate = true;
    if (columns.count("calibrate_tot") != 0)
      calibrate = parse_bool(fields[columns["calibrate_tot"]]);
    if (calibrate) runs.push_back(RunSpec(run, energy, true));
  }
  std::sort(runs.begin(), runs.end(), [](const RunSpec& a, const RunSpec& b) {
    if (a.energy != b.energy) return a.energy < b.energy;
    return a.run < b.run;
  });
  return runs;
}

double quantile_sorted(const std::vector<double>& sorted, double probability) {
  if (sorted.empty()) return std::numeric_limits<double>::quiet_NaN();
  if (probability <= 0.0) return sorted.front();
  if (probability >= 1.0) return sorted.back();
  const double position = probability * static_cast<double>(sorted.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(position));
  const std::size_t hi = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(lo);
  return sorted[lo] * (1.0 - fraction) + sorted[hi] * fraction;
}

bool solve_3x3(double a[3][3], double b[3], double x[3]) {
  for (int col = 0; col < 3; ++col) {
    int pivot = col;
    for (int row = col + 1; row < 3; ++row) {
      if (std::fabs(a[row][col]) > std::fabs(a[pivot][col])) pivot = row;
    }
    if (std::fabs(a[pivot][col]) < 1.0e-18) return false;
    if (pivot != col) {
      for (int k = col; k < 3; ++k) std::swap(a[pivot][k], a[col][k]);
      std::swap(b[pivot], b[col]);
    }
    const double divisor = a[col][col];
    for (int k = col; k < 3; ++k) a[col][k] /= divisor;
    b[col] /= divisor;
    for (int row = 0; row < 3; ++row) {
      if (row == col) continue;
      const double factor = a[row][col];
      for (int k = col; k < 3; ++k) a[row][k] -= factor * a[col][k];
      b[row] -= factor * b[col];
    }
  }
  for (int i = 0; i < 3; ++i) x[i] = b[i];
  return true;
}

FitResult robust_peak_fit(const std::vector<double>& input_values,
                          double nominal_energy,
                          double fit_sigma_window,
                          int requested_bins,
                          int minimum_events,
                          const std::string& name) {
  FitResult result;
  std::vector<double> values;
  values.reserve(input_values.size());
  for (std::size_t i = 0; i < input_values.size(); ++i) {
    if (std::isfinite(input_values[i]) && input_values[i] > 0.0)
      values.push_back(input_values[i]);
  }
  result.entries = static_cast<long long>(values.size());
  if (static_cast<int>(values.size()) < minimum_events) return result;
  std::sort(values.begin(), values.end());

  const double q001 = quantile_sorted(values, 0.001);
  const double q01 = quantile_sorted(values, 0.01);
  const double q16 = quantile_sorted(values, 0.16);
  const double median = quantile_sorted(values, 0.50);
  const double q84 = quantile_sorted(values, 0.84);
  const double q99 = quantile_sorted(values, 0.99);
  const double q999 = quantile_sorted(values, 0.999);
  double robust_sigma = 0.5 * (q84 - q16);
  if (!(robust_sigma > 0.0)) robust_sigma = std::max(0.01, 0.03 * nominal_energy);

  double axis_low = std::min(q001, median - 5.0 * robust_sigma);
  double axis_high = std::max(q999, median + 5.0 * robust_sigma);
  axis_low = std::max(0.0, axis_low);
  if (!(axis_high > axis_low)) {
    axis_low = std::max(0.0, nominal_energy - 0.30 * nominal_energy);
    axis_high = nominal_energy + 0.30 * nominal_energy;
  }

  int bins = requested_bins;
  if (bins < 60) bins = 60;
  if (bins > 400) bins = 400;
  if (values.size() < 500) bins = std::min(bins, 100);
  if (values.size() < 200) bins = std::min(bins, 70);

  TH1D histogram(name.c_str(), "", bins, axis_low, axis_high);
  histogram.SetDirectory(0);
  for (std::size_t i = 0; i < values.size(); ++i) histogram.Fill(values[i]);
  if (histogram.GetMaximum() <= 0.0) return result;

  double mean = histogram.GetXaxis()->GetBinCenter(histogram.GetMaximumBin());
  double sigma = robust_sigma;
  double amplitude = histogram.GetMaximum();
  bool log_fit_ok = false;

  for (int iteration = 0; iteration < 5; ++iteration) {
    const double low = std::max(axis_low, mean - fit_sigma_window * sigma);
    const double high = std::min(axis_high, mean + fit_sigma_window * sigma);
    double matrix[3][3] = {{0.0, 0.0, 0.0},
                           {0.0, 0.0, 0.0},
                           {0.0, 0.0, 0.0}};
    double rhs[3] = {0.0, 0.0, 0.0};
    int used_bins = 0;
    for (int bin = 1; bin <= histogram.GetNbinsX(); ++bin) {
      const double x = histogram.GetXaxis()->GetBinCenter(bin);
      const double count = histogram.GetBinContent(bin);
      if (x < low || x > high || count < 2.0) continue;
      const double y = std::log(count);
      const double w = count;
      const double basis[3] = {1.0, x, x * x};
      for (int row = 0; row < 3; ++row) {
        rhs[row] += w * basis[row] * y;
        for (int col = 0; col < 3; ++col)
          matrix[row][col] += w * basis[row] * basis[col];
      }
      ++used_bins;
    }
    double coefficient[3] = {0.0, 0.0, 0.0};
    if (used_bins < 5 || !solve_3x3(matrix, rhs, coefficient) ||
        !(coefficient[2] < 0.0)) {
      break;
    }
    const double next_mean = -coefficient[1] / (2.0 * coefficient[2]);
    const double next_sigma = std::sqrt(-1.0 / (2.0 * coefficient[2]));
    const double log_amplitude = coefficient[0] + coefficient[1] * next_mean +
                                 coefficient[2] * next_mean * next_mean;
    if (!std::isfinite(next_mean) || !std::isfinite(next_sigma) ||
        !(next_sigma > 0.0) || next_mean < axis_low || next_mean > axis_high ||
        next_sigma > 0.5 * (axis_high - axis_low)) {
      break;
    }
    mean = next_mean;
    sigma = next_sigma;
    amplitude = std::exp(log_amplitude);
    log_fit_ok = true;
  }

  if (!log_fit_ok) {
    // Robust iterative moments fallback. This is intentionally independent of
    // ROOT fitting and remains stable for sparse low-energy strict samples.
    result.used_fallback = true;
    mean = median;
    sigma = robust_sigma;
    for (int iteration = 0; iteration < 6; ++iteration) {
      const double low = mean - fit_sigma_window * sigma;
      const double high = mean + fit_sigma_window * sigma;
      double sum = 0.0;
      double sum2 = 0.0;
      long long count = 0;
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i] < low || values[i] > high) continue;
        sum += values[i];
        sum2 += values[i] * values[i];
        ++count;
      }
      if (count < std::max(10, minimum_events / 2)) break;
      const double next_mean = sum / static_cast<double>(count);
      const double variance = std::max(0.0, sum2 / static_cast<double>(count) -
                                           next_mean * next_mean);
      const double next_sigma = std::sqrt(variance);
      if (!(next_sigma > 0.0)) break;
      mean = next_mean;
      sigma = next_sigma;
    }
    amplitude = histogram.GetMaximum();
  }

  if (!(mean > 0.0) || !(sigma > 0.0) || !std::isfinite(mean) ||
      !std::isfinite(sigma)) return result;

  long long effective_entries = 0;
  const double final_low = mean - fit_sigma_window * sigma;
  const double final_high = mean + fit_sigma_window * sigma;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (values[i] >= final_low && values[i] <= final_high) ++effective_entries;
  }
  if (effective_entries < std::max(10, minimum_events / 2)) return result;

  result.valid = true;
  result.mean = mean;
  result.sigma = sigma;
  result.mean_error = sigma / std::sqrt(static_cast<double>(effective_entries));
  result.sigma_error = sigma /
      std::sqrt(std::max(2.0, 2.0 * static_cast<double>(effective_entries - 1)));
  result.resolution = sigma / mean;
  result.low = final_low;
  result.high = final_high;
  result.amplitude = amplitude;
  return result;
}

std::vector<double> weighted_isotonic(const std::vector<double>& input,
                                      const std::vector<double>& weights) {
  struct Block {
    int begin;
    int end;
    double weight;
    double weighted_sum;
  };
  std::vector<Block> blocks;
  for (std::size_t i = 0; i < input.size(); ++i) {
    Block block;
    block.begin = static_cast<int>(i);
    block.end = static_cast<int>(i);
    block.weight = std::max(1.0e-12, weights[i]);
    block.weighted_sum = block.weight * input[i];
    blocks.push_back(block);
    while (blocks.size() >= 2) {
      const Block& a = blocks[blocks.size() - 2];
      const Block& b = blocks[blocks.size() - 1];
      const double mean_a = a.weighted_sum / a.weight;
      const double mean_b = b.weighted_sum / b.weight;
      if (mean_a <= mean_b) break;
      Block merged;
      merged.begin = a.begin;
      merged.end = b.end;
      merged.weight = a.weight + b.weight;
      merged.weighted_sum = a.weighted_sum + b.weighted_sum;
      blocks.pop_back();
      blocks.pop_back();
      blocks.push_back(merged);
    }
  }
  std::vector<double> output(input.size(), 0.0);
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const double value = blocks[b].weighted_sum / blocks[b].weight;
    for (int i = blocks[b].begin; i <= blocks[b].end; ++i) output[i] = value;
  }
  return output;
}

void make_strictly_increasing(std::vector<double>& values, double epsilon) {
  for (std::size_t i = 1; i < values.size(); ++i) {
    if (!(values[i] > values[i - 1])) values[i] = values[i - 1] + epsilon;
  }
}

class MonotoneCubic {
 public:
  MonotoneCubic() {}
  MonotoneCubic(const std::vector<double>& x, const std::vector<double>& y)
      : x_(x), y_(y) { initialize(); }

  double evaluate(double x) const {
    if (x_.size() < 2) throw std::runtime_error("PCHIP not initialized");
    if (x <= x_.front()) return y_.front() + derivative_.front() * (x - x_.front());
    if (x >= x_.back()) return y_.back() + derivative_.back() * (x - x_.back());
    const std::size_t interval = static_cast<std::size_t>(
        std::upper_bound(x_.begin(), x_.end(), x) - x_.begin() - 1);
    const double width = x_[interval + 1] - x_[interval];
    const double t = (x - x_[interval]) / width;
    const double t2 = t * t;
    const double t3 = t2 * t;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * y_[interval] +
           (t3 - 2.0 * t2 + t) * width * derivative_[interval] +
           (-2.0 * t3 + 3.0 * t2) * y_[interval + 1] +
           (t3 - t2) * width * derivative_[interval + 1];
  }
  const std::vector<double>& derivative() const { return derivative_; }

 private:
  static double endpoint(double h0, double h1, double d0, double d1) {
    double value = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if (value * d0 <= 0.0) return 0.0;
    if (d0 * d1 < 0.0 && std::fabs(value) > std::fabs(3.0 * d0)) return 3.0 * d0;
    return value;
  }
  void initialize() {
    if (x_.size() != y_.size() || x_.size() < 2)
      throw std::runtime_error("PCHIP requires at least two nodes");
    for (std::size_t i = 0; i < x_.size(); ++i) {
      if (!std::isfinite(x_[i]) || !std::isfinite(y_[i]))
        throw std::runtime_error("non-finite PCHIP node");
      if (i > 0 && (!(x_[i] > x_[i - 1]) || !(y_[i] > y_[i - 1])))
        throw std::runtime_error("PCHIP nodes must increase strictly");
    }
    const std::size_t n = x_.size() - 1;
    std::vector<double> h(n), d(n);
    for (std::size_t i = 0; i < n; ++i) {
      h[i] = x_[i + 1] - x_[i];
      d[i] = (y_[i + 1] - y_[i]) / h[i];
    }
    derivative_.assign(x_.size(), 0.0);
    if (x_.size() == 2) {
      derivative_[0] = derivative_[1] = d[0];
      return;
    }
    derivative_.front() = endpoint(h[0], h[1], d[0], d[1]);
    derivative_.back() = endpoint(h[n - 1], h[n - 2], d[n - 1], d[n - 2]);
    for (std::size_t i = 1; i < n; ++i) {
      if (d[i - 1] == 0.0 || d[i] == 0.0 || d[i - 1] * d[i] <= 0.0) {
        derivative_[i] = 0.0;
      } else {
        const double w1 = 2.0 * h[i] + h[i - 1];
        const double w2 = h[i] + 2.0 * h[i - 1];
        derivative_[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
      }
    }
  }
  std::vector<double> x_;
  std::vector<double> y_;
  std::vector<double> derivative_;
};

std::vector<double> transform(const std::vector<double>& values,
                              const MonotoneCubic& calibration) {
  std::vector<double> result;
  result.reserve(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    if (std::isfinite(values[i])) result.push_back(calibration.evaluate(values[i]));
  return result;
}

}  // namespace cluster_response_builder_v2

void build_strict_cluster_response_calibration_v2(
    const char* project_directory = ".",
    const double fit_sigma_window = 2.0,
    const int closure_iterations = 4,
    const int fit_bins = 240,
    const int minimum_events = 40) {

  using namespace cluster_response_builder_v2;
  const std::string project = project_directory ? project_directory : ".";
  const std::string input_root = join_path(
      project, "outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root");
  const std::string runs_csv = join_path(
      project, "config/high_energy_dense_regularized_evaluation.csv");
  const std::string output_dir = join_path(
      project, "outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2");
  const std::string output_csv = join_path(output_dir, "cluster_response_calibration.csv");
  const std::string status_csv = join_path(output_dir, "cluster_response_run_status.csv");
  const std::string output_root = join_path(output_dir, "cluster_response_calibration.root");
  const std::string output_png = join_path(output_dir, "cluster_response_calibration.png");
  const std::string output_pdf = join_path(output_dir, "cluster_response_calibration.pdf");

  if (!file_exists(input_root)) throw std::runtime_error("cannot find " + input_root);
  if (!file_exists(runs_csv)) throw std::runtime_error("cannot find " + runs_csv);
  gSystem->mkdir(output_dir.c_str(), kTRUE);

  const std::vector<RunSpec> all_runs = load_calibration_runs(runs_csv);
  std::map<int, std::size_t> all_index;
  for (std::size_t i = 0; i < all_runs.size(); ++i) all_index[all_runs[i].run] = i;
  std::vector<std::vector<double> > all_training(all_runs.size());

  std::unique_ptr<TFile> input(TFile::Open(input_root.c_str(), "READ"));
  if (!input || input->IsZombie()) throw std::runtime_error("cannot open " + input_root);
  TTree* events = 0;
  input->GetObject("hybrid_events", events);
  if (events == 0) throw std::runtime_error(input_root + ": missing hybrid_events");

  Int_t run = 0;
  Bool_t training = kFALSE;
  Int_t rejection = -1;
  Bool_t eventwise_valid = kFALSE;
  Bool_t all_central_tot = kFALSE;
  Int_t capped_tot_channels = 0;
  Double_t energy_local = 0.0;
  events->SetBranchAddress("run", &run);
  events->SetBranchAddress("training", &training);
  events->SetBranchAddress("rejection", &rejection);
  events->SetBranchAddress("eventwise_valid", &eventwise_valid);
  events->SetBranchAddress("all_central_tot", &all_central_tot);
  events->SetBranchAddress("capped_tot_channels", &capped_tot_channels);
  events->SetBranchAddress("energy_local_gev", &energy_local);

  for (Long64_t entry = 0; entry < events->GetEntries(); ++entry) {
    events->GetEntry(entry);
    const std::map<int, std::size_t>::const_iterator found = all_index.find(run);
    if (found == all_index.end()) continue;
    if (!training || rejection != 0 || !eventwise_valid || !all_central_tot ||
        capped_tot_channels != 0 || !std::isfinite(energy_local)) continue;
    all_training[found->second].push_back(energy_local);
  }
  events->ResetBranchAddresses();
  input->Close();

  std::ofstream status(status_csv.c_str());
  status << "run,beam_energy_gev,strict_training_events,accepted_as_node,fit_method,"
            "raw_fit_mean_gev,raw_fit_sigma_gev,reason\n";
  status << std::setprecision(12);

  std::vector<RunSpec> runs;
  std::vector<std::vector<double> > training_energy;
  std::vector<FitResult> raw_fits;
  for (std::size_t i = 0; i < all_runs.size(); ++i) {
    const FitResult fit = robust_peak_fit(all_training[i], all_runs[i].energy,
                                          fit_sigma_window, fit_bins,
                                          minimum_events,
                                          Form("raw_cluster_run%d", all_runs[i].run));
    if (!fit.valid) {
      status << all_runs[i].run << ',' << all_runs[i].energy << ','
             << all_training[i].size() << ",0,none,nan,nan,"
             << "insufficient events or unstable peak fit\n";
      std::cout << "Skipping Run " << all_runs[i].run << " ("
                << all_runs[i].energy << " GeV): " << all_training[i].size()
                << " strict training events or unstable fit\n";
      continue;
    }
    runs.push_back(all_runs[i]);
    training_energy.push_back(all_training[i]);
    raw_fits.push_back(fit);
    status << all_runs[i].run << ',' << all_runs[i].energy << ','
           << all_training[i].size() << ",1,"
           << (fit.used_fallback ? "robust_moments" : "log_gaussian") << ','
           << fit.mean << ',' << fit.sigma << ",accepted\n";
  }
  status.close();

  if (runs.size() < 4)
    throw std::runtime_error("fewer than four usable strict calibration runs; see " + status_csv);

  std::vector<double> weights(runs.size(), 1.0);
  std::vector<double> node_x_raw(runs.size(), 0.0);
  std::vector<double> node_y(runs.size(), 0.0);
  for (std::size_t i = 0; i < runs.size(); ++i) {
    node_x_raw[i] = raw_fits[i].mean;
    node_y[i] = runs[i].energy;
    weights[i] = 1.0 / std::max(1.0e-12, raw_fits[i].mean_error * raw_fits[i].mean_error);
  }
  std::vector<double> node_x = weighted_isotonic(node_x_raw, weights);
  make_strictly_increasing(node_x, 1.0e-6);

  std::vector<FitResult> corrected_fits(runs.size());
  for (int iteration = 0; iteration < std::max(0, closure_iterations); ++iteration) {
    const MonotoneCubic calibration(node_x, node_y);
    std::vector<double> proposed_y = node_y;
    std::cout << "\nClosure iteration " << iteration + 1 << "\n";
    for (std::size_t i = 0; i < runs.size(); ++i) {
      const std::vector<double> corrected = transform(training_energy[i], calibration);
      corrected_fits[i] = robust_peak_fit(corrected, runs[i].energy,
                                          fit_sigma_window, fit_bins,
                                          minimum_events,
                                          Form("iter%d_run%d", iteration, runs[i].run));
      if (!corrected_fits[i].valid) {
        std::cout << "  Run " << runs[i].run << ": corrected fit unavailable; node unchanged\n";
        continue;
      }
      const double residual = runs[i].energy - corrected_fits[i].mean;
      proposed_y[i] += residual;
      std::cout << "  Run " << runs[i].run << " E=" << runs[i].energy
                << " mean=" << corrected_fits[i].mean
                << " residual=" << residual << " GeV\n";
    }
    node_y = weighted_isotonic(proposed_y, weights);
    make_strictly_increasing(node_y, 1.0e-6);
  }

  const MonotoneCubic final_calibration(node_x, node_y);
  for (std::size_t i = 0; i < runs.size(); ++i) {
    corrected_fits[i] = robust_peak_fit(transform(training_energy[i], final_calibration),
                                        runs[i].energy, fit_sigma_window,
                                        fit_bins, minimum_events,
                                        Form("final_run%d", runs[i].run));
  }

  std::ofstream csv(output_csv.c_str());
  if (!csv) throw std::runtime_error("cannot create " + output_csv);
  csv << "node_index,run,beam_energy_gev,training_events,raw_fit_method,"
         "raw_fit_mean_gev,raw_fit_mean_error_gev,raw_fit_sigma_gev,raw_resolution,"
         "calibration_input_gev,calibration_output_gev,pchip_derivative,"
         "corrected_fit_mean_gev,corrected_fit_mean_error_gev,corrected_bias,"
         "corrected_fit_sigma_gev,corrected_resolution,fit_sigma_window\n";
  csv << std::setprecision(12);
  for (std::size_t i = 0; i < runs.size(); ++i) {
    csv << i << ',' << runs[i].run << ',' << runs[i].energy << ','
        << training_energy[i].size() << ','
        << (raw_fits[i].used_fallback ? "robust_moments" : "log_gaussian") << ','
        << raw_fits[i].mean << ',' << raw_fits[i].mean_error << ','
        << raw_fits[i].sigma << ',' << raw_fits[i].resolution << ','
        << node_x[i] << ',' << node_y[i] << ','
        << final_calibration.derivative()[i] << ',';
    if (corrected_fits[i].valid) {
      csv << corrected_fits[i].mean << ',' << corrected_fits[i].mean_error << ','
          << corrected_fits[i].mean / runs[i].energy - 1.0 << ','
          << corrected_fits[i].sigma << ',' << corrected_fits[i].resolution;
    } else {
      csv << "nan,nan,nan,nan,nan";
    }
    csv << ',' << fit_sigma_window << '\n';
  }
  csv.close();

  TGraph nodes(static_cast<int>(runs.size()));
  nodes.SetName("cluster_response_nodes");
  TGraphErrors bias(static_cast<int>(runs.size()));
  bias.SetName("corrected_cluster_bias");
  TGraph curve;
  curve.SetName("cluster_response_curve");
  for (std::size_t i = 0; i < runs.size(); ++i) {
    nodes.SetPoint(static_cast<int>(i), node_x[i], node_y[i]);
    const double value = corrected_fits[i].valid
                             ? 100.0 * (corrected_fits[i].mean / runs[i].energy - 1.0)
                             : 0.0;
    const double error = corrected_fits[i].valid
                             ? 100.0 * corrected_fits[i].mean_error / runs[i].energy
                             : 0.0;
    bias.SetPoint(static_cast<int>(i), runs[i].energy, value);
    bias.SetPointError(static_cast<int>(i), 0.0, error);
  }
  const double curve_low = std::max(0.0, node_x.front() - 0.15);
  const double curve_high = node_x.back() + 0.20;
  for (int i = 0; i < 800; ++i) {
    const double x = curve_low + (curve_high - curve_low) * i / 799.0;
    curve.SetPoint(i, x, final_calibration.evaluate(x));
  }

  gStyle->SetOptStat(0);
  TCanvas canvas("cluster_response_calibration_v2_canvas",
                 "Strict cluster response calibration", 1500, 1200);
  canvas.Divide(1, 2, 0.0, 0.02);
  canvas.cd(1);
  gPad->SetGridx(); gPad->SetGridy(); gPad->SetLeftMargin(0.10); gPad->SetRightMargin(0.04);
  curve.SetTitle("Cluster-response calibration;Input cluster energy [GeV];Corrected cluster energy [GeV]");
  curve.SetLineColor(kBlue + 1); curve.SetLineWidth(3); curve.Draw("AL");
  curve.SetMinimum(curve_low); curve.SetMaximum(curve_high);
  nodes.SetMarkerStyle(20); nodes.SetMarkerColor(kRed + 1); nodes.Draw("P SAME");
  TLine identity(curve_low, curve_low, curve_high, curve_high);
  identity.SetLineStyle(2); identity.SetLineColor(kGray + 2); identity.Draw("SAME");
  TLegend legend(0.13, 0.68, 0.54, 0.88);
  legend.SetBorderSize(0); legend.SetFillStyle(0);
  legend.AddEntry(&curve, "Final monotone cluster correction", "l");
  legend.AddEntry(&nodes, "Accepted strict-training anchors", "p");
  legend.AddEntry(&identity, "Identity", "l"); legend.Draw();
  TLatex note; note.SetNDC(kTRUE); note.SetTextSize(0.032);
  note.DrawLatex(0.58, 0.84, Form("Accepted runs: %lu / %lu",
                                  static_cast<unsigned long>(runs.size()),
                                  static_cast<unsigned long>(all_runs.size())));
  note.DrawLatex(0.58, 0.78, Form("Closure iterations: %d", std::max(0, closure_iterations)));

  canvas.cd(2);
  gPad->SetGridx(); gPad->SetGridy(); gPad->SetLeftMargin(0.10); gPad->SetRightMargin(0.04);
  bias.SetTitle("Final strict-training closure;Beam energy [GeV];Corrected peak bias [%]");
  bias.SetMarkerStyle(20); bias.SetMarkerColor(kBlue + 1); bias.SetLineColor(kBlue + 1);
  bias.Draw("AP");
  double max_bias = 0.10;
  for (std::size_t i = 0; i < runs.size(); ++i)
    if (corrected_fits[i].valid)
      max_bias = std::max(max_bias,
          std::fabs(100.0 * (corrected_fits[i].mean / runs[i].energy - 1.0)));
  bias.SetMinimum(-1.4 * max_bias); bias.SetMaximum(1.4 * max_bias);
  TLine zero(runs.front().energy, 0.0, runs.back().energy, 0.0);
  zero.SetLineStyle(2); zero.SetLineColor(kGray + 2); zero.Draw("SAME");

  canvas.SaveAs(output_png.c_str());
  canvas.SaveAs(output_pdf.c_str());
  TFile root_output(output_root.c_str(), "RECREATE");
  nodes.Write(); bias.Write(); curve.Write(); canvas.Write(); root_output.Close();

  std::cout << "\nCreated:\n  " << output_csv << "\n  " << status_csv
            << "\n  " << output_root << "\n  " << output_png << "\n  "
            << output_pdf << "\n\nFinal closure:\n";
  for (std::size_t i = 0; i < runs.size(); ++i) {
    std::cout << "  Run " << runs[i].run << " E=" << runs[i].energy;
    if (corrected_fits[i].valid) {
      std::cout << " mean=" << corrected_fits[i].mean
                << " bias=" << 100.0 * (corrected_fits[i].mean / runs[i].energy - 1.0)
                << "% sigma/E=" << 100.0 * corrected_fits[i].resolution << "%";
    } else {
      std::cout << " final fit unavailable";
    }
    std::cout << '\n';
  }
}
