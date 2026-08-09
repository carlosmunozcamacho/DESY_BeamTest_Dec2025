/*
 * Two-pad December cluster-corrected energy summary and shared plot helpers.
 *
 * Pipeline role
 * -------------
 * This is the compact post-calibration view after
 * build_strict_cluster_response_calibration_v2.C.  Its upper pad shows
 * large-collimator Runs 321, 326, 331, and 336; its lower pad shows the
 * independent small-collimator ToT Runs 558--562 together with the Run 411
 * ADC reference.  The helper types and fit/load functions in this file are
 * also included by the seven-plot, final-fixed-run, and updated-collimator
 * macros, so this file must accompany them in macros/.
 *
 * Inputs, event selection, and baseline versus validation
 * -------------------------------------------------------
 * Inputs are
 *   outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root
 *     (hybrid_events.energy_local_gev and selection branches),
 *   .../cluster_response_v2/cluster_response_calibration.csv, and
 *   outputs/run411_aligned/recommended_3x3_energy.root.
 * ToT events require rejection==0, eventwise_valid, all_central_tot, no code
 * 4088 (capped_tot_channels==0), and finite energy_local_gev; the frozen PCHIP
 * is then applied.  The default large sample is the SplitMix64-held-out
 * validation half, independent of the training events that built the mapping.
 * Runs 558--562 were excluded from calibration and default to all external
 * events.  Run 411 is a separately reconstructed all-event ADC baseline, read
 * from reconstructed_events.energy_gev or the supported selected 3x3 fallback
 * tree.  The sample strings may be validation, training, or all; training is a
 * closure/control view, not independent validation.
 *
 * Exact invocation, outputs, and dependencies
 * -------------------------------------------
 * From the release root:
 *   root -l -b -q \
 *     'macros/make_cluster_corrected_energy_summary_two_pads_v4.C(".",2.0,true,520,0.7,5.8,"validation","all")'
 * Outputs are written under .../cluster_response_v2/plots/ with stem
 * cluster_corrected_energy_summary_large_validation_small_all_two_pads and
 * extensions .png, .pdf, .csv, and .root.  ROOT macros have no --help flag;
 * the function signature below is the positional-argument reference and bad
 * sample modes or missing inputs raise exceptions.  Requires ROOT with Tree,
 * RIO, Hist, Graf, Gpad, and fitting support plus the C++ standard library.
 */

#include <TCanvas.h>
#include <TColor.h>
#include <TFile.h>
#include <TF1.h>
#include <TFitResult.h>
#include <TFitResultPtr.h>
#include <TGraph.h>
#include <TH1D.h>
#include <TLegend.h>
#include <TLine.h>
#include <TLatex.h>
#include <TPad.h>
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

namespace cluster_corrected_summary_two_pads {

struct RunSpec {
  int run;
  double energy;
  int color;
  std::string label;
  bool adc_region;

  RunSpec(int r, double e, int c, const std::string& l, bool adc)
      : run(r), energy(e), color(c), label(l), adc_region(adc) {}
};

struct FitResult {
  bool valid;
  int status;
  int covariance_status;
  double mean;
  double sigma;
  double mean_error;
  double sigma_error;
  double resolution;
  double resolution_error;
  double bias;
  double amplitude;
  double low;
  double high;

  FitResult()
      : valid(false), status(-1), covariance_status(0), mean(0.0),
        sigma(0.0), mean_error(0.0), sigma_error(0.0), resolution(0.0),
        resolution_error(0.0), bias(0.0), amplitude(0.0), low(0.0),
        high(0.0) {}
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
         std::isspace(static_cast<unsigned char>(text[first]))) {
    ++first;
  }
  std::size_t last = text.size();
  while (last > first &&
         std::isspace(static_cast<unsigned char>(text[last - 1]))) {
    --last;
  }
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

class MonotoneCubic {
 public:
  MonotoneCubic() {}

  MonotoneCubic(const std::vector<double>& x, const std::vector<double>& y)
      : x_(x), y_(y) {
    initialize();
  }

  double evaluate(const double x) const {
    if (x_.size() < 2U) throw std::runtime_error("PCHIP not initialized");
    if (x <= x_.front()) return y_.front() + derivative_.front() * (x - x_.front());
    if (x >= x_.back()) return y_.back() + derivative_.back() * (x - x_.back());

    const std::size_t interval = static_cast<std::size_t>(
        std::upper_bound(x_.begin(), x_.end(), x) - x_.begin() - 1);
    const double width = x_[interval + 1U] - x_[interval];
    const double t = (x - x_[interval]) / width;
    const double t2 = t * t;
    const double t3 = t2 * t;

    return (2.0 * t3 - 3.0 * t2 + 1.0) * y_[interval] +
           (t3 - 2.0 * t2 + t) * width * derivative_[interval] +
           (-2.0 * t3 + 3.0 * t2) * y_[interval + 1U] +
           (t3 - t2) * width * derivative_[interval + 1U];
  }

 private:
  static double endpoint_derivative(const double h0, const double h1,
                                    const double d0, const double d1) {
    double value = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if (value * d0 <= 0.0) return 0.0;
    if (d0 * d1 < 0.0 && std::fabs(value) > std::fabs(3.0 * d0)) {
      return 3.0 * d0;
    }
    return value;
  }

  void initialize() {
    if (x_.size() != y_.size() || x_.size() < 2U) {
      throw std::runtime_error("invalid PCHIP nodes");
    }
    for (std::size_t index = 1U; index < x_.size(); ++index) {
      if (!(x_[index] > x_[index - 1U]) ||
          !(y_[index] > y_[index - 1U])) {
        throw std::runtime_error("PCHIP nodes must increase strictly");
      }
    }

    const std::size_t intervals = x_.size() - 1U;
    std::vector<double> width(intervals, 0.0);
    std::vector<double> slope(intervals, 0.0);
    for (std::size_t index = 0U; index < intervals; ++index) {
      width[index] = x_[index + 1U] - x_[index];
      slope[index] = (y_[index + 1U] - y_[index]) / width[index];
    }

    derivative_.assign(x_.size(), 0.0);
    if (x_.size() == 2U) {
      derivative_[0] = slope[0];
      derivative_[1] = slope[0];
      return;
    }

    derivative_.front() = endpoint_derivative(
        width[0], width[1], slope[0], slope[1]);
    derivative_.back() = endpoint_derivative(
        width[intervals - 1U], width[intervals - 2U],
        slope[intervals - 1U], slope[intervals - 2U]);

    for (std::size_t index = 1U; index < intervals; ++index) {
      if (slope[index - 1U] == 0.0 || slope[index] == 0.0 ||
          slope[index - 1U] * slope[index] <= 0.0) {
        derivative_[index] = 0.0;
        continue;
      }
      const double first_weight = 2.0 * width[index] + width[index - 1U];
      const double second_weight = width[index] + 2.0 * width[index - 1U];
      derivative_[index] =
          (first_weight + second_weight) /
          (first_weight / slope[index - 1U] + second_weight / slope[index]);
    }
  }

  std::vector<double> x_;
  std::vector<double> y_;
  std::vector<double> derivative_;
};

MonotoneCubic load_calibration(const std::string& path) {
  std::ifstream input(path.c_str());
  if (!input) throw std::runtime_error("cannot open " + path);

  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty calibration CSV: " + path);
  }

  const std::vector<std::string> header = split_csv(line);
  std::map<std::string, std::size_t> column;
  for (std::size_t index = 0U; index < header.size(); ++index) {
    column[header[index]] = index;
  }

  if (column.count("calibration_input_gev") == 0U ||
      column.count("calibration_output_gev") == 0U) {
    throw std::runtime_error("missing calibration node columns in " + path);
  }

  std::vector<double> x;
  std::vector<double> y;
  while (std::getline(input, line)) {
    if (trim(line).empty()) continue;
    const std::vector<std::string> fields = split_csv(line);
    x.push_back(std::stod(fields[column["calibration_input_gev"]]));
    y.push_back(std::stod(fields[column["calibration_output_gev"]]));
  }

  return MonotoneCubic(x, y);
}

bool sample_selected(const Bool_t training, const std::string& mode) {
  if (mode == "validation") return !training;
  if (mode == "training") return training;
  if (mode == "all") return true;
  throw std::runtime_error(
      "sample mode must be validation, training, or all");
}

std::vector<double> smooth_bins(const TH1D& histogram,
                                const double sigma_bins = 2.4) {
  std::vector<double> input(
      static_cast<std::size_t>(histogram.GetNbinsX()), 0.0);
  for (int bin = 1; bin <= histogram.GetNbinsX(); ++bin) {
    input[static_cast<std::size_t>(bin - 1)] = histogram.GetBinContent(bin);
  }

  const int radius = static_cast<int>(std::ceil(3.0 * sigma_bins));
  std::vector<double> output(input.size(), 0.0);
  for (std::size_t bin = 0U; bin < input.size(); ++bin) {
    double sum = 0.0;
    double weight_sum = 0.0;
    for (int offset = -radius; offset <= radius; ++offset) {
      const long candidate = static_cast<long>(bin) + offset;
      if (candidate < 0 || candidate >= static_cast<long>(input.size())) {
        continue;
      }
      const double scaled = static_cast<double>(offset) / sigma_bins;
      const double weight = std::exp(-0.5 * scaled * scaled);
      sum += weight * input[static_cast<std::size_t>(candidate)];
      weight_sum += weight;
    }
    output[bin] = weight_sum > 0.0 ? sum / weight_sum : 0.0;
  }
  return output;
}

std::size_t rightmost_significant_peak(const std::vector<double>& bins) {
  if (bins.size() < 3U) return 0U;
  const double maximum = *std::max_element(bins.begin(), bins.end());
  const double threshold = std::max(5.0, 0.30 * maximum);
  for (std::size_t bin = bins.size() - 2U; bin > 0U; --bin) {
    if (bins[bin] >= threshold && bins[bin] >= bins[bin - 1U] &&
        bins[bin] > bins[bin + 1U]) {
      return bin;
    }
  }
  return static_cast<std::size_t>(
      std::distance(bins.begin(),
                    std::max_element(bins.begin(), bins.end())));
}

FitResult fit_histogram(TH1D& histogram, const RunSpec& run,
                        const double fit_sigma_window,
                        const std::string& function_name) {
  FitResult result;
  if (histogram.GetEntries() < 100.0 || histogram.GetMaximum() <= 0.0) {
    return result;
  }

  const std::vector<double> smoothed = smooth_bins(histogram);
  const std::size_t peak_index = rightmost_significant_peak(smoothed);
  const int peak_bin = static_cast<int>(peak_index + 1U);
  const double peak_seed = histogram.GetBinCenter(peak_bin);
  const double crossing_height = smoothed[peak_index] * std::exp(-0.5);

  double crossing = std::numeric_limits<double>::quiet_NaN();
  for (int bin = peak_bin + 1; bin <= histogram.GetNbinsX(); ++bin) {
    const double current = smoothed[static_cast<std::size_t>(bin - 1)];
    if (current > crossing_height) continue;
    const double previous = smoothed[static_cast<std::size_t>(bin - 2)];
    const double fraction = previous == current
                                ? 0.0
                                : (previous - crossing_height) /
                                      (previous - current);
    crossing = histogram.GetBinCenter(bin - 1) +
               fraction * histogram.GetBinWidth(bin);
    break;
  }

  const double span = histogram.GetXaxis()->GetXmax() -
                      histogram.GetXaxis()->GetXmin();
  const double minimum_sigma = 1.5 * histogram.GetBinWidth(1);
  const double maximum_sigma =
      std::min(0.12 * span, 0.25 * std::fabs(peak_seed));
  double sigma_seed = std::isfinite(crossing)
                          ? crossing - peak_seed
                          : 0.06 * span;
  sigma_seed =
      std::max(minimum_sigma, std::min(sigma_seed, maximum_sigma));

  result.low = std::max(histogram.GetXaxis()->GetXmin(),
                        peak_seed - fit_sigma_window * sigma_seed);
  result.high = std::min(histogram.GetXaxis()->GetXmax(),
                         peak_seed + fit_sigma_window * sigma_seed);

  TF1 fit(function_name.c_str(), "gaus", result.low, result.high);
  double height = 0.0;
  for (int bin = histogram.FindBin(result.low);
       bin <= histogram.FindBin(result.high); ++bin) {
    height = std::max(height, histogram.GetBinContent(bin));
  }

  fit.SetParameters(height, peak_seed, sigma_seed);
  fit.SetParLimits(0, 0.0, 10.0 * std::max(1.0, height));
  fit.SetParLimits(1, peak_seed - 0.5 * sigma_seed,
                   peak_seed + 0.5 * sigma_seed);
  fit.SetParLimits(2, 0.5 * sigma_seed, 1.5 * sigma_seed);

  // N prevents the temporary TF1 from being attached to the histogram.
  const TFitResultPtr fit_result = histogram.Fit(&fit, "LBQ0SNR");
  result.status = fit_result.Get() == 0 ? -1 : static_cast<int>(fit_result);
  result.covariance_status =
      fit_result.Get() == 0 ? 0 : fit_result->CovMatrixStatus();
  result.mean = fit.GetParameter(1);
  result.sigma = std::fabs(fit.GetParameter(2));
  result.mean_error = fit.GetParError(1);
  result.sigma_error = fit.GetParError(2);
  result.amplitude = fit.GetParameter(0);

  result.valid = result.status == 0 && result.covariance_status >= 2 &&
                 result.mean > 0.0 && result.sigma > 0.0 &&
                 std::isfinite(result.mean) &&
                 std::isfinite(result.sigma);

  if (result.valid) {
    result.resolution = result.sigma / result.mean;
    result.resolution_error = result.resolution * std::sqrt(
        std::pow(result.sigma_error / result.sigma, 2) +
        std::pow(result.mean_error / result.mean, 2));
    result.bias = result.mean / run.energy - 1.0;
  }

  return result;
}

int lighter_color(const int base_color, const double mix_with_white = 0.45) {
  TColor* color = gROOT->GetColor(base_color);
  if (color == 0) return base_color;
  Float_t red = 0.0F, green = 0.0F, blue = 0.0F;
  color->GetRGB(red, green, blue);
  red = red + (1.0F - red) * static_cast<Float_t>(mix_with_white);
  green = green + (1.0F - green) * static_cast<Float_t>(mix_with_white);
  blue = blue + (1.0F - blue) * static_cast<Float_t>(mix_with_white);
  return TColor::GetColor(red, green, blue);
}

std::unique_ptr<TGraph> gaussian_graph(const FitResult& fit,
                                       const int color,
                                       const double display_scale) {
  std::unique_ptr<TGraph> graph(new TGraph());
  if (!fit.valid) return graph;

  for (int point = 0; point < 180; ++point) {
    const double x =
        fit.low + (fit.high - fit.low) * static_cast<double>(point) / 179.0;
    const double z = (x - fit.mean) / fit.sigma;
    graph->SetPoint(point, x,
                    display_scale * fit.amplitude *
                        std::exp(-0.5 * z * z));
  }

  graph->SetLineColor(kBlack);
  graph->SetLineStyle(1);
  graph->SetLineWidth(1);
  return graph;
}

void style_histogram(TH1D& histogram, const int color) {
  histogram.SetDirectory(0);
  histogram.SetStats(false);
  histogram.SetLineColor(color);
  histogram.SetMarkerColor(color);
  histogram.SetLineWidth(3);
}

void fill_adc_histogram(const std::string& path, TH1D& histogram) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input.get() || input->IsZombie()) {
    throw std::runtime_error("cannot open " + path);
  }

  TTree* tree = 0;
  input->GetObject("reconstructed_events", tree);
  if (tree != 0) {
    if (tree->GetBranch("energy_gev") == 0) {
      throw std::runtime_error(
          path + ": reconstructed_events is missing energy_gev");
    }
    Double_t energy = 0.0;
    tree->SetBranchAddress("energy_gev", &energy);
    for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
      tree->GetEntry(entry);
      if (std::isfinite(energy)) histogram.Fill(energy);
    }
    tree->ResetBranchAddresses();
    return;
  }

  input->GetObject("events", tree);
  if (tree != 0 && tree->GetBranch("selected_cluster3x3") != 0 &&
      tree->GetBranch("energy_reference_scale_cluster3x3_gev") != 0) {
    Bool_t selected = kFALSE;
    Double_t energy = 0.0;
    tree->SetBranchAddress("selected_cluster3x3", &selected);
    tree->SetBranchAddress("energy_reference_scale_cluster3x3_gev", &energy);
    for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
      tree->GetEntry(entry);
      if (selected && std::isfinite(energy)) histogram.Fill(energy);
    }
    tree->ResetBranchAddresses();
    return;
  }

  throw std::runtime_error(
      path + ": cannot find a supported ADC reconstructed-energy tree");
}

void configure_pad(TPad* pad) {
  pad->SetLeftMargin(0.075);
  pad->SetRightMargin(0.205);
  pad->SetBottomMargin(0.145);
  pad->SetTopMargin(0.105);
  pad->SetTicks(0, 1);
  pad->SetGridx();
  pad->SetGridy();
}

void draw_group(TPad* pad,
                const std::vector<RunSpec>& runs,
                std::vector<std::unique_ptr<TH1D> >& histograms,
                const std::vector<FitResult>& fits,
                std::vector<std::unique_ptr<TGraph> >& fit_graphs,
                const std::vector<double>& display_scales,
                const std::string& title,
                const std::string& sample_description,
                const bool normalize,
                const double xmin,
                const double xmax) {
  pad->cd();
  configure_pad(pad);

  double maximum = 0.0;
  for (std::size_t index = 0U; index < histograms.size(); ++index) {
    maximum = std::max(maximum, histograms[index]->GetMaximum());
    if (fits[index].valid) {
      maximum = std::max(maximum,
                         display_scales[index] * fits[index].amplitude);
    }
  }
  if (!(maximum > 0.0)) maximum = 1.0;
  maximum *= 1.32;

  if (histograms.empty()) return;
  TH1D* axis_histogram = histograms[0].get();
  axis_histogram->SetMinimum(0.0);
  axis_histogram->SetMaximum(maximum);
  axis_histogram->SetTitle(Form("%s;Calibrated reconstructed energy [GeV];%s",
                                title.c_str(),
                                normalize ? "Normalized events / bin" : "Events"));
  axis_histogram->GetXaxis()->SetTitleSize(0.052);
  axis_histogram->GetYaxis()->SetTitleSize(0.052);
  axis_histogram->GetXaxis()->SetLabelSize(0.040);
  axis_histogram->GetYaxis()->SetLabelSize(0.040);
  axis_histogram->GetXaxis()->SetTitleOffset(1.02);
  axis_histogram->GetYaxis()->SetTitleOffset(0.70);
  axis_histogram->GetXaxis()->SetRangeUser(xmin, xmax);
  axis_histogram->Draw("AXIS");

  // Draw nominal beam-energy lines behind the data and fits, stopping a bit
  // above the corresponding peak rather than extending to the top of the pad.
  // DrawClone keeps independent pad-owned copies alive after this helper
  // function returns.
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    double line_top = 0.70 * maximum;
    if (fits[index].valid) {
      const double peak_height = display_scales[index] * fits[index].amplitude;
      const double hist_height = histograms[index]->GetMaximum();
      line_top = std::max(1.02 * hist_height, 1.04 * peak_height);
      line_top = std::min(line_top, 0.82 * maximum);
    }
    TLine nominal(runs[index].energy, 0.0, runs[index].energy, line_top);
    nominal.SetLineColor(runs[index].color);
    nominal.SetLineStyle(7);
    nominal.SetLineWidth(2);
    nominal.DrawClone("SAME");
  }

  for (std::size_t index = 0U; index < histograms.size(); ++index) {
    histograms[index]->Draw("HIST SAME");
  }
  for (std::size_t index = 0U; index < fit_graphs.size(); ++index) {
    if (fits[index].valid) fit_graphs[index]->Draw("L SAME");
  }
  axis_histogram->Draw("AXIS SAME");

  TLegend legend(0.805, 0.49, 0.995, 0.92);
  legend.SetBorderSize(0);
  legend.SetFillStyle(0);
  legend.SetTextSize(0.028);
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    legend.AddEntry(histograms[index].get(), runs[index].label.c_str(), "l");
  }
  legend.DrawClone();

  TLatex note;
  note.SetNDC(kTRUE);
  note.SetTextFont(42);
  note.SetTextSize(0.029);
  note.SetTextColor(kBlack);
  note.DrawLatex(0.10, 0.925, sample_description.c_str());

  // Place resolution labels above the peaks. Nearby peaks are vertically
  // staggered to reduce overlap.
  std::vector<int> order;
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    if (fits[index].valid) order.push_back(static_cast<int>(index));
  }
  std::sort(order.begin(), order.end(),
            [&fits](const int first, const int second) {
              return fits[static_cast<std::size_t>(first)].mean <
                     fits[static_cast<std::size_t>(second)].mean;
            });

  std::vector<int> close_stack(runs.size(), 0);
  std::vector<int> alternate_offset(runs.size(), 0);
  double previous_x = -1.0e9;
  int current_stack = 0;
  for (std::size_t position = 0U; position < order.size(); ++position) {
    const int index = order[position];
    const double x = fits[static_cast<std::size_t>(index)].mean;
    if (std::fabs(x - previous_x) < 0.32) {
      ++current_stack;
    } else {
      current_stack = 0;
    }
    close_stack[static_cast<std::size_t>(index)] = current_stack;
    alternate_offset[static_cast<std::size_t>(index)] =
        static_cast<int>(position % 2U);
    previous_x = x;
  }

  TLatex resolution_text;
  resolution_text.SetTextAlign(21);
  resolution_text.SetTextSize(0.030);
  for (std::size_t index = 0U; index < runs.size(); ++index) {
    if (!fits[index].valid) continue;
    resolution_text.SetTextColor(runs[index].color);
    const double y = maximum * (0.950 -
                                0.070 * alternate_offset[index] -
                                0.080 * close_stack[index]);
    resolution_text.DrawLatex(
        fits[index].mean, y,
        Form("#sigma/E = %.2f #pm %.2f%%",
             100.0 * fits[index].resolution,
             100.0 * fits[index].resolution_error));
  }

  pad->Modified();
  pad->Update();
}

}  // namespace cluster_corrected_summary_two_pads

void make_cluster_corrected_energy_summary_two_pads_v4(
    const char* project_directory = ".",
    const double fit_sigma_window = 2.0,
    const bool normalize = true,
    const int nbins = 520,
    const double xmin = 0.7,
    const double xmax = 5.8,
    const char* large_sample_mode = "validation",
    const char* small_sample_mode = "all") {

  using namespace cluster_corrected_summary_two_pads;

  const std::string project = project_directory ? project_directory : ".";
  const std::string large_mode =
      large_sample_mode ? large_sample_mode : "validation";
  const std::string small_mode = small_sample_mode ? small_sample_mode : "all";

  const std::string high_energy_root = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root");
  const std::string calibration_csv = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/cluster_response_calibration.csv");
  const std::string adc_root = join_path(
      project,
      "outputs/run411_aligned/recommended_3x3_energy.root");
  const std::string output_dir = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/plots");

  if (!file_exists(high_energy_root)) {
    throw std::runtime_error("cannot find " + high_energy_root);
  }
  if (!file_exists(calibration_csv)) {
    throw std::runtime_error("cannot find " + calibration_csv);
  }
  if (!file_exists(adc_root)) {
    throw std::runtime_error("cannot find " + adc_root);
  }
  gSystem->mkdir(output_dir.c_str(), kTRUE);

  const MonotoneCubic calibration = load_calibration(calibration_csv);

  // Matching colors are deliberately used for matching beam energies in the
  // large- and small-collimator panels.
  const int color_1p0 = kCyan + 2;
  const int color_2p0 = kOrange + 7;
  const int color_3p0 = kGreen + 2;
  const int color_4p0 = kAzure + 2;
  const int color_4p4 = kViolet + 1;
  const int color_5p0 = kMagenta + 2;
  const int color_5p4 = kRed + 1;

  std::vector<RunSpec> large_runs;
  large_runs.push_back(RunSpec(321, 2.0, color_2p0, "2.0 GeV (Run 321)", false));
  large_runs.push_back(RunSpec(326, 3.0, color_3p0, "3.0 GeV (Run 326)", false));
  large_runs.push_back(RunSpec(331, 4.0, color_4p0, "4.0 GeV (Run 331)", false));
  large_runs.push_back(RunSpec(336, 5.0, color_5p0, "5.0 GeV (Run 336)", false));

  std::vector<RunSpec> small_runs;
  small_runs.push_back(RunSpec(411, 1.0, color_1p0, "1.0 GeV ADC (Run 411)", true));
  small_runs.push_back(RunSpec(558, 2.0, color_2p0, "2.0 GeV (Run 558)", false));
  small_runs.push_back(RunSpec(559, 3.0, color_3p0, "3.0 GeV (Run 559)", false));
  small_runs.push_back(RunSpec(560, 4.0, color_4p0, "4.0 GeV (Run 560)", false));
  small_runs.push_back(RunSpec(561, 4.4, color_4p4, "4.4 GeV (Run 561)", false));
  small_runs.push_back(RunSpec(562, 5.4, color_5p4, "5.4 GeV (Run 562)", false));

  std::vector<std::unique_ptr<TH1D> > large_histograms;
  std::vector<std::unique_ptr<TH1D> > small_histograms;

  for (std::size_t index = 0U; index < large_runs.size(); ++index) {
    large_histograms.push_back(std::unique_ptr<TH1D>(new TH1D(
        Form("large_corrected_run%d", large_runs[index].run), "",
        nbins, xmin, xmax)));
    style_histogram(*large_histograms.back(), large_runs[index].color);
  }
  for (std::size_t index = 0U; index < small_runs.size(); ++index) {
    small_histograms.push_back(std::unique_ptr<TH1D>(new TH1D(
        Form("small_corrected_run%d", small_runs[index].run), "",
        nbins, xmin, xmax)));
    style_histogram(*small_histograms.back(), small_runs[index].color);
  }

  std::map<int, std::size_t> large_index;
  std::map<int, std::size_t> small_index;
  for (std::size_t index = 0U; index < large_runs.size(); ++index) {
    large_index[large_runs[index].run] = index;
  }
  for (std::size_t index = 0U; index < small_runs.size(); ++index) {
    if (!small_runs[index].adc_region) {
      small_index[small_runs[index].run] = index;
    }
  }

  std::unique_ptr<TFile> high_energy_input(
      TFile::Open(high_energy_root.c_str(), "READ"));
  if (!high_energy_input.get() || high_energy_input->IsZombie()) {
    throw std::runtime_error("cannot open " + high_energy_root);
  }

  TTree* tree = 0;
  high_energy_input->GetObject("hybrid_events", tree);
  if (tree == 0) throw std::runtime_error("missing hybrid_events");
  if (tree->GetBranch("energy_local_gev") == 0) {
    throw std::runtime_error("hybrid_events is missing energy_local_gev");
  }

  Int_t run = 0;
  Int_t rejection = -1;
  Int_t capped = 0;
  Bool_t training = kFALSE;
  Bool_t eventwise_valid = kFALSE;
  Bool_t all_central_tot = kFALSE;
  Double_t energy_local = 0.0;

  tree->SetBranchAddress("run", &run);
  tree->SetBranchAddress("training", &training);
  tree->SetBranchAddress("rejection", &rejection);
  tree->SetBranchAddress("eventwise_valid", &eventwise_valid);
  tree->SetBranchAddress("all_central_tot", &all_central_tot);
  tree->SetBranchAddress("capped_tot_channels", &capped);
  tree->SetBranchAddress("energy_local_gev", &energy_local);

  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    tree->GetEntry(entry);
    if (rejection != 0 || !eventwise_valid || !all_central_tot || capped != 0 ||
        !std::isfinite(energy_local)) {
      continue;
    }

    const std::map<int, std::size_t>::const_iterator large_found =
        large_index.find(run);
    if (large_found != large_index.end() &&
        sample_selected(training, large_mode)) {
      large_histograms[large_found->second]->Fill(
          calibration.evaluate(energy_local));
      continue;
    }

    const std::map<int, std::size_t>::const_iterator small_found =
        small_index.find(run);
    if (small_found != small_index.end() &&
        sample_selected(training, small_mode)) {
      small_histograms[small_found->second]->Fill(
          calibration.evaluate(energy_local));
    }
  }

  tree->ResetBranchAddresses();
  high_energy_input->Close();

  fill_adc_histogram(adc_root, *small_histograms[0]);

  std::vector<FitResult> large_fits(large_runs.size());
  std::vector<FitResult> small_fits(small_runs.size());
  std::vector<double> large_display_scales(large_runs.size(), 1.0);
  std::vector<double> small_display_scales(small_runs.size(), 1.0);

  for (std::size_t index = 0U; index < large_runs.size(); ++index) {
    large_fits[index] = fit_histogram(
        *large_histograms[index], large_runs[index], fit_sigma_window,
        Form("summary_fit_large_run%d", large_runs[index].run));
    if (normalize && large_histograms[index]->Integral() > 0.0) {
      large_display_scales[index] =
          1.0 / large_histograms[index]->Integral();
      large_histograms[index]->Scale(large_display_scales[index]);
    }
  }

  for (std::size_t index = 0U; index < small_runs.size(); ++index) {
    small_fits[index] = fit_histogram(
        *small_histograms[index], small_runs[index], fit_sigma_window,
        Form("summary_fit_small_run%d", small_runs[index].run));
    if (normalize && small_histograms[index]->Integral() > 0.0) {
      small_display_scales[index] =
          1.0 / small_histograms[index]->Integral();
      small_histograms[index]->Scale(small_display_scales[index]);
    }
  }

  std::vector<std::unique_ptr<TGraph> > large_fit_graphs;
  std::vector<std::unique_ptr<TGraph> > small_fit_graphs;
  for (std::size_t index = 0U; index < large_runs.size(); ++index) {
    large_fit_graphs.push_back(gaussian_graph(
        large_fits[index], large_runs[index].color,
        large_display_scales[index]));
  }
  for (std::size_t index = 0U; index < small_runs.size(); ++index) {
    small_fit_graphs.push_back(gaussian_graph(
        small_fits[index], small_runs[index].color,
        small_display_scales[index]));
  }

  gStyle->SetOptStat(0);
  gStyle->SetTitleFontSize(0.042);

  TCanvas canvas("cluster_corrected_energy_summary_two_pads",
                 "Latest calibrated energy distributions", 2400, 1500);

  TPad top_pad("top_pad", "Large collimator", 0.0, 0.50, 1.0, 1.0);
  TPad bottom_pad("bottom_pad", "Small collimator", 0.0, 0.0, 1.0, 0.50);
  top_pad.Draw();
  bottom_pad.Draw();

  draw_group(
      &top_pad, large_runs, large_histograms, large_fits, large_fit_graphs,
      large_display_scales,
      "Large-collimator runs",
      Form("Latest cluster calibration; strict all-16-ToT/no-4088; %s sample; Gaussian range #mu #pm %.1f#sigma",
           large_mode.c_str(), fit_sigma_window),
      normalize, xmin, xmax);

  draw_group(
      &bottom_pad, small_runs, small_histograms, small_fits, small_fit_graphs,
      small_display_scales,
      "Small-collimator runs",
      Form("Latest cluster calibration; ToT runs use strict all-16-ToT/no-4088 %s sample; Run 411 is ADC; Gaussian range #mu #pm %.1f#sigma",
           small_mode.c_str(), fit_sigma_window),
      normalize, xmin, xmax);

  canvas.cd();
  canvas.Modified();
  canvas.Update();

  const std::string stem = join_path(
      output_dir,
      "cluster_corrected_energy_summary_large_" + large_mode +
          "_small_" + small_mode + "_two_pads");
  canvas.SaveAs((stem + ".png").c_str());
  canvas.SaveAs((stem + ".pdf").c_str());

  std::ofstream csv((stem + ".csv").c_str());
  if (!csv) throw std::runtime_error("cannot create " + stem + ".csv");
  csv << "collimator,run,beam_energy_gev,sample,adc_region,entries,fit_valid,"
         "fit_mean_gev,fit_mean_error_gev,fit_sigma_gev,fit_sigma_error_gev,"
         "response_bias,resolution,resolution_error,fit_low_gev,fit_high_gev\n";
  csv << std::setprecision(12);

  for (std::size_t index = 0U; index < large_runs.size(); ++index) {
    csv << "large," << large_runs[index].run << ',' << large_runs[index].energy
        << ',' << large_mode << ",0," << large_histograms[index]->GetEntries()
        << ',' << large_fits[index].valid << ',' << large_fits[index].mean
        << ',' << large_fits[index].mean_error << ',' << large_fits[index].sigma
        << ',' << large_fits[index].sigma_error << ',' << large_fits[index].bias
        << ',' << large_fits[index].resolution << ','
        << large_fits[index].resolution_error << ',' << large_fits[index].low
        << ',' << large_fits[index].high << '\n';
  }
  for (std::size_t index = 0U; index < small_runs.size(); ++index) {
    csv << "small," << small_runs[index].run << ',' << small_runs[index].energy
        << ',' << (small_runs[index].adc_region ? "all" : small_mode) << ','
        << small_runs[index].adc_region << ','
        << small_histograms[index]->GetEntries() << ',' << small_fits[index].valid
        << ',' << small_fits[index].mean << ',' << small_fits[index].mean_error
        << ',' << small_fits[index].sigma << ',' << small_fits[index].sigma_error
        << ',' << small_fits[index].bias << ',' << small_fits[index].resolution
        << ',' << small_fits[index].resolution_error << ',' << small_fits[index].low
        << ',' << small_fits[index].high << '\n';
  }
  csv.close();

  TFile output((stem + ".root").c_str(), "RECREATE");
  if (output.IsZombie()) {
    throw std::runtime_error("cannot create " + stem + ".root");
  }
  canvas.Write();
  for (std::size_t index = 0U; index < large_histograms.size(); ++index) {
    large_histograms[index]->Write();
  }
  for (std::size_t index = 0U; index < small_histograms.size(); ++index) {
    small_histograms[index]->Write();
  }
  output.Close();

  std::cout << "\nLatest cluster-corrected summary fit results:\n";
  for (std::size_t index = 0U; index < large_runs.size(); ++index) {
    std::cout << "Large Run " << large_runs[index].run;
    if (!large_fits[index].valid) {
      std::cout << ": fit failed\n";
    } else {
      std::cout << ": mean=" << large_fits[index].mean
                << " GeV, sigma/E="
                << 100.0 * large_fits[index].resolution << " +/- "
                << 100.0 * large_fits[index].resolution_error << "%\n";
    }
  }
  for (std::size_t index = 0U; index < small_runs.size(); ++index) {
    std::cout << "Small Run " << small_runs[index].run;
    if (!small_fits[index].valid) {
      std::cout << ": fit failed\n";
    } else {
      std::cout << ": mean=" << small_fits[index].mean
                << " GeV, sigma/E="
                << 100.0 * small_fits[index].resolution << " +/- "
                << 100.0 * small_fits[index].resolution_error << "%\n";
    }
  }

  std::cout << "Created:\n"
            << "  " << stem << ".png\n"
            << "  " << stem << ".pdf\n"
            << "  " << stem << ".csv\n"
            << "  " << stem << ".root\n";
}
