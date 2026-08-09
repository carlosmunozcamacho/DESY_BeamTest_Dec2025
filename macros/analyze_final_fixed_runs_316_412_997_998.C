/*
 * Final fixed-calibration evaluation of December Runs 316, 412, 997, and 998.
 *
 * Pipeline role
 * -------------
 * This macro is the plotting/validation stage driven by
 * run_final_fixed_runs_316_412_997_998.sh.  The wrapper aligns the four new
 * runs (Run 997 uses the scanned-anchor realigner), reruns the event-level
 * reconstruction while checking that its dense ToT tables match the frozen
 * copies, and then invokes this macro for same-energy comparisons, transition
 * diagnostics, and resolution summaries.
 *
 * Inputs and dependencies
 * -----------------------
 * - outputs/final_fixed_runs_316_412_997_998/hybrid_analysis/
 *   high_energy_tot_analysis.root supplies hybrid_events for the new runs and
 *   reference Runs 318, 323, and 336.
 * - outputs/run411_aligned/recommended_3x3_energy.root supplies the 1 GeV ADC
 *   reference.
 * - outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/
 *   cluster_response_calibration.csv supplies the frozen event-level PCHIP.
 * Requires ROOT with Tree/RIO/Hist/Graf/Gpad/fitting support and includes
 * make_cluster_corrected_energy_summary_two_pads_v4.C for loaders and fits.
 *
 * Event selection and supported calibration
 * -----------------------------------------
 * All hybrid samples require rejection==0, eventwise_valid, no 4088 code, and
 * finite energy_local_gev.  Run 316 is ADC-only (zero central ToTs); Run 997
 * uses the inclusive channelwise ADC/ToT reconstruction; Runs 998 and 412
 * require all 16 central ToTs.  The cluster_response_v2 PCHIP is applied only
 * to Runs 998/412 and the >=2 GeV reference samples.  It is deliberately not
 * extrapolated to Runs 316/997 because anchors below about 1.8 GeV are not a
 * supported calibration.  Additional ADC-only, mixed 1--15, and all-16
 * categories expose transition populations but do not redefine the baseline.
 *
 * Baseline versus validation
 * --------------------------
 * Runs 316/997/998/412 are calibrate_tot=false and therefore use all events as
 * fully external evaluations.  References 318/323/336 use only their held-out
 * validation halves; Run 411 is an independent all-event ADC reference.  The
 * Gaussian numbers describe a 1.5-sigma peak core by default, while robust
 * widths and full-range plots document non-Gaussian tails.
 *
 * Exact commands, help, and outputs
 * ---------------------------------
 * Full alignment/reconstruction/plot pipeline from the release root:
 *   ./run_final_fixed_runs_316_412_997_998.sh
 * Redraw from an existing hybrid ROOT file:
 *   ./run_final_fixed_runs_316_412_997_998.sh --plots-only
 * Wrapper help:
 *   ./run_final_fixed_runs_316_412_997_998.sh --help
 * Direct macro invocation:
 *   root -l -b -q \
 *     'macros/analyze_final_fixed_runs_316_412_997_998.C(".",1.5,520,0.0,6.0)'
 * Outputs go to outputs/final_fixed_runs_316_412_997_998/final_plots/ and
 * include PNG/PDF comparisons, final_fixed_run_analysis.{root,pdf},
 * resolution_comparison.csv, selection_summary.csv,
 * central_tot_multiplicity.csv, and summary.md.
 */

#include "make_cluster_corrected_energy_summary_two_pads_v4.C"

#include <TCanvas.h>
#include <TError.h>
#include <TFile.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TLine.h>
#include <TStyle.h>
#include <TSystem.h>
#include <TTree.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace final_fixed_new_runs {

using cluster_corrected_summary_two_pads::FitResult;
using cluster_corrected_summary_two_pads::MonotoneCubic;
using cluster_corrected_summary_two_pads::RunSpec;
using cluster_corrected_summary_two_pads::file_exists;
using cluster_corrected_summary_two_pads::fill_adc_histogram;
using cluster_corrected_summary_two_pads::fit_histogram;
using cluster_corrected_summary_two_pads::gaussian_graph;
using cluster_corrected_summary_two_pads::join_path;
using cluster_corrected_summary_two_pads::load_calibration;

enum class Mode {
  kInclusive,
  kAdcOnly,
  kMixed,
  kAll16,
};

struct HybridEvent {
  bool training = false;
  int rejection = -1;
  int central_tot = 0;
  int neighbor_tot = 0;
  int capped_tot = 0;
  bool eventwise_valid = false;
  bool all_central_tot = false;
  double local_energy = 0.0;
};

struct RunData {
  int run = 0;
  double energy = 0.0;
  long long total = 0;
  std::array<long long, 8> rejection{};
  std::array<long long, 17> selected_multiplicity{};
  std::vector<HybridEvent> events;
};

struct Sample {
  std::string key;
  std::string label;
  int run = 0;
  double energy = 0.0;
  int color = kBlack;
  int marker = 20;
  Mode mode = Mode::kInclusive;
  bool validation_only = false;
  bool apply_cluster_response = false;
  bool adc_reference = false;
  std::unique_ptr<TH1D> histogram;
  FitResult fit;
  double quantile16 = 0.0;
  double median = 0.0;
  double quantile84 = 0.0;
  double robust_resolution = 0.0;
  double fit_window_fraction = 0.0;
  long long source_entries = 0;
  long long selected_entries = 0;
};

const char* mode_name(const Mode mode) {
  if (mode == Mode::kAdcOnly) return "adc_only";
  if (mode == Mode::kMixed) return "mixed_1_to_15_tot";
  if (mode == Mode::kAll16) return "all_16_tot";
  return "inclusive_hybrid";
}

void summarize_distribution(Sample& sample) {
  if (!sample.histogram || sample.histogram->Integral() <= 0.0) return;
  const double probabilities[3] = {0.16, 0.50, 0.84};
  double quantiles[3] = {0.0, 0.0, 0.0};
  sample.histogram->GetQuantiles(3, quantiles, probabilities);
  sample.quantile16 = quantiles[0];
  sample.median = quantiles[1];
  sample.quantile84 = quantiles[2];
  if (sample.median > 0.0) {
    sample.robust_resolution =
        (sample.quantile84 - sample.quantile16) / (2.0 * sample.median);
  }
  if (sample.fit.valid) {
    const int first = sample.histogram->FindFixBin(sample.fit.low);
    const int last = sample.histogram->FindFixBin(sample.fit.high);
    sample.fit_window_fraction =
        sample.histogram->Integral(first, last) / sample.histogram->Integral();
  }
}

bool base_selected(const HybridEvent& event) {
  return event.rejection == 0 && event.eventwise_valid &&
         event.capped_tot == 0 && std::isfinite(event.local_energy);
}

bool mode_selected(const HybridEvent& event, const Mode mode) {
  if (!base_selected(event)) return false;
  if (mode == Mode::kAdcOnly) return event.central_tot == 0;
  if (mode == Mode::kMixed) {
    return event.central_tot > 0 && event.central_tot < 16;
  }
  if (mode == Mode::kAll16) {
    return event.central_tot == 16 && event.all_central_tot;
  }
  return true;
}

std::map<int, RunData> load_hybrid_runs(
    const std::string& path,
    const std::map<int, double>& requested_runs) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open " + path);
  }
  TTree* tree = nullptr;
  input->GetObject("hybrid_events", tree);
  if (tree == nullptr) {
    throw std::runtime_error(path + ": missing hybrid_events");
  }

  const char* required[] = {
      "run", "training", "rejection", "central_tot_channels",
      "neighbor_tot_channels", "capped_tot_channels", "eventwise_valid",
      "all_central_tot", "energy_local_gev"};
  for (const char* branch : required) {
    if (tree->GetBranch(branch) == nullptr) {
      throw std::runtime_error(path + ": missing branch " + branch);
    }
  }

  Int_t run = 0;
  Bool_t training = kFALSE;
  Int_t rejection = -1;
  Int_t central_tot = 0;
  Int_t neighbor_tot = 0;
  Int_t capped_tot = 0;
  Bool_t eventwise_valid = kFALSE;
  Bool_t all_central_tot = kFALSE;
  Double_t local_energy = 0.0;
  tree->SetBranchAddress("run", &run);
  tree->SetBranchAddress("training", &training);
  tree->SetBranchAddress("rejection", &rejection);
  tree->SetBranchAddress("central_tot_channels", &central_tot);
  tree->SetBranchAddress("neighbor_tot_channels", &neighbor_tot);
  tree->SetBranchAddress("capped_tot_channels", &capped_tot);
  tree->SetBranchAddress("eventwise_valid", &eventwise_valid);
  tree->SetBranchAddress("all_central_tot", &all_central_tot);
  tree->SetBranchAddress("energy_local_gev", &local_energy);

  std::map<int, RunData> result;
  for (const auto& item : requested_runs) {
    result[item.first].run = item.first;
    result[item.first].energy = item.second;
  }

  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    tree->GetEntry(entry);
    const auto found = result.find(run);
    if (found == result.end()) continue;
    RunData& data = found->second;
    ++data.total;
    if (rejection >= 0 && rejection < 8) {
      ++data.rejection[static_cast<std::size_t>(rejection)];
    }
    HybridEvent event;
    event.training = training;
    event.rejection = rejection;
    event.central_tot = central_tot;
    event.neighbor_tot = neighbor_tot;
    event.capped_tot = capped_tot;
    event.eventwise_valid = eventwise_valid;
    event.all_central_tot = all_central_tot;
    event.local_energy = local_energy;
    if (base_selected(event) && central_tot >= 0 && central_tot <= 16) {
      ++data.selected_multiplicity[static_cast<std::size_t>(central_tot)];
    }
    data.events.push_back(event);
  }
  tree->ResetBranchAddresses();
  return result;
}

Sample make_hybrid_sample(const std::string& key,
                          const std::string& label,
                          const RunData& data,
                          const int color,
                          const int marker,
                          const Mode mode,
                          const bool validation_only,
                          const bool apply_cluster_response,
                          const MonotoneCubic& cluster_response,
                          const double fit_sigma_window,
                          const int nbins,
                          const double xmin,
                          const double xmax) {
  Sample sample;
  sample.key = key;
  sample.label = label;
  sample.run = data.run;
  sample.energy = data.energy;
  sample.color = color;
  sample.marker = marker;
  sample.mode = mode;
  sample.validation_only = validation_only;
  sample.apply_cluster_response = apply_cluster_response;
  sample.source_entries = data.total;
  sample.histogram.reset(new TH1D(
      ("energy_" + key).c_str(), "", nbins, xmin, xmax));
  sample.histogram->SetDirectory(nullptr);
  sample.histogram->SetStats(false);
  sample.histogram->SetLineColor(color);
  sample.histogram->SetMarkerColor(color);
  sample.histogram->SetLineWidth(3);

  for (const HybridEvent& event : data.events) {
    if (validation_only && event.training) continue;
    if (!mode_selected(event, mode)) continue;
    double energy = event.local_energy;
    if (apply_cluster_response) energy = cluster_response.evaluate(energy);
    if (!std::isfinite(energy)) continue;
    sample.histogram->Fill(energy);
    ++sample.selected_entries;
  }
  const RunSpec run_spec(sample.run, sample.energy, sample.color,
                         sample.label, false);
  sample.fit = fit_histogram(*sample.histogram, run_spec,
                             fit_sigma_window, "fit_" + key);
  summarize_distribution(sample);
  return sample;
}

Sample make_adc_reference_sample(const std::string& key,
                                 const std::string& label,
                                 const std::string& adc_root,
                                 const int color,
                                 const int marker,
                                 const double fit_sigma_window,
                                 const int nbins,
                                 const double xmin,
                                 const double xmax) {
  Sample sample;
  sample.key = key;
  sample.label = label;
  sample.run = 411;
  sample.energy = 1.0;
  sample.color = color;
  sample.marker = marker;
  sample.mode = Mode::kAdcOnly;
  sample.adc_reference = true;
  sample.histogram.reset(new TH1D(
      ("energy_" + key).c_str(), "", nbins, xmin, xmax));
  sample.histogram->SetDirectory(nullptr);
  sample.histogram->SetStats(false);
  sample.histogram->SetLineColor(color);
  sample.histogram->SetMarkerColor(color);
  sample.histogram->SetLineWidth(3);
  fill_adc_histogram(adc_root, *sample.histogram);
  sample.source_entries =
      static_cast<long long>(sample.histogram->GetEntries());
  sample.selected_entries = sample.source_entries;
  const RunSpec run_spec(411, 1.0, color, label, true);
  sample.fit = fit_histogram(*sample.histogram, run_spec,
                             fit_sigma_window, "fit_" + key);
  summarize_distribution(sample);
  return sample;
}

std::unique_ptr<TGraph> display_fit(const Sample& sample,
                                    const double scale) {
  std::unique_ptr<TGraph> graph =
      gaussian_graph(sample.fit, sample.color, scale);
  graph->SetLineColor(sample.color);
  graph->SetLineWidth(2);
  return graph;
}

void configure_pad(TVirtualPad* pad) {
  pad->SetLeftMargin(0.11);
  pad->SetRightMargin(0.05);
  pad->SetBottomMargin(0.12);
  pad->SetTopMargin(0.09);
  pad->SetTicks(1, 1);
  pad->SetGridx();
  pad->SetGridy();
}

void draw_pair(TVirtualPad* pad,
               const Sample& new_sample,
               const Sample& reference,
               const double view_low,
               const double view_high,
               const std::string& title) {
  pad->cd();
  configure_pad(pad);
  std::unique_ptr<TH1D> first(
      static_cast<TH1D*>(new_sample.histogram->Clone(
          (new_sample.key + "_display").c_str())));
  std::unique_ptr<TH1D> second(
      static_cast<TH1D*>(reference.histogram->Clone(
          (reference.key + "_display").c_str())));
  first->SetDirectory(nullptr);
  second->SetDirectory(nullptr);
  const double first_scale = first->Integral() > 0.0
                                 ? 1.0 / first->Integral()
                                 : 1.0;
  const double second_scale = second->Integral() > 0.0
                                  ? 1.0 / second->Integral()
                                  : 1.0;
  first->Scale(first_scale);
  second->Scale(second_scale);
  std::unique_ptr<TGraph> first_fit = display_fit(new_sample, first_scale);
  std::unique_ptr<TGraph> second_fit = display_fit(reference, second_scale);

  const double maximum = 1.30 * std::max(
      std::max(first->GetMaximum(), second->GetMaximum()),
      std::max(first_scale * new_sample.fit.amplitude,
               second_scale * reference.fit.amplitude));
  first->SetMinimum(0.0);
  first->SetMaximum(maximum > 0.0 ? maximum : 1.0);
  first->SetTitle((title +
      ";Reconstructed energy [GeV];Normalized events / bin").c_str());
  first->GetXaxis()->SetRangeUser(view_low, view_high);
  // The display objects are local to this helper, whereas the multi-pad canvas
  // is saved after all four calls return.  Draw pad-owned copies so the pads do
  // not retain dangling pointers to the local clones.
  TH1* first_drawn = first->DrawCopy("HIST");
  TH1* second_drawn = second->DrawCopy("HIST SAME");
  if (new_sample.fit.valid) first_fit->DrawClone("L SAME");
  if (reference.fit.valid) second_fit->DrawClone("L SAME");
  TLine nominal(new_sample.energy, 0.0, new_sample.energy,
                0.82 * first->GetMaximum());
  nominal.SetLineColor(kGray + 2);
  nominal.SetLineStyle(7);
  nominal.SetLineWidth(2);
  nominal.DrawClone("SAME");

  TLegend legend(0.55, 0.68, 0.94, 0.89);
  legend.SetBorderSize(0);
  legend.SetFillStyle(0);
  legend.SetTextSize(0.030);
  legend.AddEntry(first_drawn, new_sample.label.c_str(), "l");
  legend.AddEntry(second_drawn, reference.label.c_str(), "l");
  legend.DrawClone();

  TLatex text;
  text.SetNDC(kTRUE);
  text.SetTextSize(0.031);
  text.SetTextColor(new_sample.color);
  if (new_sample.fit.valid) {
    text.DrawLatex(0.14, 0.84,
        Form("new: #mu=%.4f GeV, #sigma/#mu=%.3f #pm %.3f%%",
             new_sample.fit.mean, 100.0 * new_sample.fit.resolution,
             100.0 * new_sample.fit.resolution_error));
  }
  text.SetTextColor(reference.color);
  if (reference.fit.valid) {
    text.DrawLatex(0.14, 0.79,
        Form("reference: #mu=%.4f GeV, #sigma/#mu=%.3f #pm %.3f%%",
             reference.fit.mean, 100.0 * reference.fit.resolution,
             100.0 * reference.fit.resolution_error));
  }
}

void draw_pair_full_range(TVirtualPad* pad,
                          const Sample& new_sample,
                          const Sample& reference,
                          const double view_low,
                          const double view_high,
                          const std::string& title) {
  pad->cd();
  configure_pad(pad);
  pad->SetLogy();
  std::unique_ptr<TH1D> first(static_cast<TH1D*>(
      new_sample.histogram->Clone((new_sample.key + "_tail_display").c_str())));
  std::unique_ptr<TH1D> second(static_cast<TH1D*>(reference.histogram->Clone(
      (reference.key + "_tail_display").c_str())));
  first->SetDirectory(nullptr);
  second->SetDirectory(nullptr);
  if (first->Integral() > 0.0) first->Scale(1.0 / first->Integral());
  if (second->Integral() > 0.0) second->Scale(1.0 / second->Integral());
  const double maximum = 1.8 * std::max(first->GetMaximum(),
                                         second->GetMaximum());
  const double minimum = 0.35 / std::max<long long>(
      1LL, std::max(new_sample.selected_entries, reference.selected_entries));
  first->SetMinimum(minimum);
  first->SetMaximum(maximum > minimum ? maximum : 1.0);
  first->SetTitle((title +
      ";Reconstructed energy [GeV];Normalized events / bin").c_str());
  first->GetXaxis()->SetRangeUser(view_low, view_high);
  TH1* first_drawn = first->DrawCopy("HIST");
  TH1* second_drawn = second->DrawCopy("HIST SAME");
  TLine nominal(new_sample.energy, minimum, new_sample.energy,
                0.65 * first->GetMaximum());
  nominal.SetLineColor(kGray + 2);
  nominal.SetLineStyle(7);
  nominal.SetLineWidth(2);
  nominal.DrawClone("SAME");

  TLegend legend(0.55, 0.70, 0.94, 0.89);
  legend.SetBorderSize(0);
  legend.SetFillStyle(0);
  legend.SetTextSize(0.029);
  legend.AddEntry(first_drawn, new_sample.label.c_str(), "l");
  legend.AddEntry(second_drawn, reference.label.c_str(), "l");
  legend.DrawClone();

  TLatex text;
  text.SetNDC(kTRUE);
  text.SetTextSize(0.030);
  text.SetTextColor(new_sample.color);
  text.DrawLatex(0.14, 0.85,
      Form("new robust r_{68}/median = %.2f%%",
           100.0 * new_sample.robust_resolution));
  text.SetTextColor(reference.color);
  text.DrawLatex(0.14, 0.80,
      Form("reference robust r_{68}/median = %.2f%%",
           100.0 * reference.robust_resolution));
}

void write_resolution_row(std::ofstream& output, const Sample& sample,
                          const std::string& role) {
  output << role << ',' << sample.key << ',' << sample.run << ','
         << sample.energy << ',' << mode_name(sample.mode) << ','
         << (sample.validation_only ? "validation" : "all") << ','
         << sample.apply_cluster_response << ',' << sample.source_entries
         << ',' << sample.selected_entries << ','
         << (sample.source_entries > 0
                 ? static_cast<double>(sample.selected_entries) /
                       static_cast<double>(sample.source_entries)
                 : 0.0)
         << ',' << sample.fit.valid << ',' << sample.fit.mean << ','
         << sample.fit.mean_error << ',' << sample.fit.sigma << ','
         << sample.fit.sigma_error << ',' << sample.fit.bias << ','
         << sample.fit.resolution << ',' << sample.fit.resolution_error << ','
         << sample.fit.low << ',' << sample.fit.high << ','
         << sample.fit_window_fraction << ',' << sample.quantile16 << ','
         << sample.median << ',' << sample.quantile84 << ','
         << sample.robust_resolution << '\n';
}

}  // namespace final_fixed_new_runs

void analyze_final_fixed_runs_316_412_997_998(
    const char* project_directory = ".",
    const double fit_sigma_window = 1.5,
    const int nbins = 520,
    const double xmin = 0.0,
    const double xmax = 6.0) {
  using namespace final_fixed_new_runs;

  const std::string project = project_directory ? project_directory : ".";
  const std::string output_base = join_path(
      project, "outputs/final_fixed_runs_316_412_997_998");
  const std::string hybrid_root = join_path(
      output_base, "hybrid_analysis/high_energy_tot_analysis.root");
  const std::string adc_root = join_path(
      project, "outputs/run411_aligned/recommended_3x3_energy.root");
  const std::string cluster_csv = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/"
      "cluster_response_calibration.csv");
  const std::string plot_directory = join_path(output_base, "final_plots");
  if (!file_exists(hybrid_root) || !file_exists(adc_root) ||
      !file_exists(cluster_csv)) {
    throw std::runtime_error("missing hybrid, ADC-reference, or cluster calibration input");
  }
  gSystem->mkdir(plot_directory.c_str(), kTRUE);
  gStyle->SetOptStat(0);
  gStyle->SetPalette(kBird);
  TH1::AddDirectory(kFALSE);
  TF1::DefaultAddToGlobalList(kFALSE);
  // ROOT 6.36 emits spurious TList::Clear ownership errors when Cling tears
  // down pad-owned DrawCopy/DrawClone objects.  The output objects are checked
  // by the driver; suppress this known interpreter-cleanup noise.
  gErrorIgnoreLevel = kFatal;

  const std::map<int, double> requested{{316, 1.0}, {318, 1.4},
                                        {323, 2.4}, {336, 5.0},
                                        {412, 5.0}, {997, 1.4},
                                        {998, 2.4}};
  const std::map<int, RunData> data = load_hybrid_runs(hybrid_root, requested);
  const MonotoneCubic cluster_response = load_calibration(cluster_csv);

  Sample ref411 = make_adc_reference_sample(
      "ref411", "Run 411, 1 GeV reference", adc_root,
      kAzure + 2, 24, fit_sigma_window, nbins, xmin, xmax);
  Sample new316 = make_hybrid_sample(
      "new316_adc", "Run 316, large collimator", data.at(316),
      kRed + 1, 20, Mode::kAdcOnly, false, false, cluster_response,
      fit_sigma_window, nbins, xmin, xmax);
  Sample ref318 = make_hybrid_sample(
      "ref318_inclusive", "Run 318, large-collimator validation",
      data.at(318), kAzure + 2, 24, Mode::kInclusive, true, false,
      cluster_response, fit_sigma_window, nbins, xmin, xmax);
  Sample new997 = make_hybrid_sample(
      "new997_inclusive", "Run 997, small collimator", data.at(997),
      kRed + 1, 20, Mode::kInclusive, false, false, cluster_response,
      fit_sigma_window, nbins, xmin, xmax);
  Sample ref323 = make_hybrid_sample(
      "ref323_strict", "Run 323, large-collimator validation", data.at(323),
      kAzure + 2, 24, Mode::kAll16, true, true, cluster_response,
      fit_sigma_window, nbins, xmin, xmax);
  Sample new998 = make_hybrid_sample(
      "new998_strict", "Run 998, small collimator", data.at(998),
      kRed + 1, 20, Mode::kAll16, false, true, cluster_response,
      fit_sigma_window, nbins, xmin, xmax);
  Sample ref336 = make_hybrid_sample(
      "ref336_strict", "Run 336, large-collimator validation", data.at(336),
      kAzure + 2, 24, Mode::kAll16, true, true, cluster_response,
      fit_sigma_window, nbins, xmin, xmax);
  Sample new412 = make_hybrid_sample(
      "new412_strict", "Run 412, small collimator", data.at(412),
      kRed + 1, 20, Mode::kAll16, false, true, cluster_response,
      fit_sigma_window, nbins, xmin, xmax);

  std::vector<Sample> diagnostics;
  diagnostics.push_back(make_hybrid_sample(
      "new316_inclusive", "Run 316 inclusive hybrid", data.at(316),
      kBlack, 20, Mode::kInclusive, false, false, cluster_response,
      fit_sigma_window, nbins, xmin, xmax));
  diagnostics.push_back(make_hybrid_sample(
      "new997_adc", "Run 997 ADC only", data.at(997),
      kAzure + 2, 21, Mode::kAdcOnly, false, false, cluster_response,
      fit_sigma_window, nbins, xmin, xmax));
  diagnostics.push_back(make_hybrid_sample(
      "new997_mixed", "Run 997 mixed 1--15 ToTs", data.at(997),
      kOrange + 7, 22, Mode::kMixed, false, false, cluster_response,
      fit_sigma_window, nbins, xmin, xmax));
  diagnostics.push_back(make_hybrid_sample(
      "new997_all16", "Run 997 all 16 ToTs", data.at(997),
      kMagenta + 1, 23, Mode::kAll16, false, false, cluster_response,
      fit_sigma_window, nbins, xmin, xmax));
  diagnostics.push_back(make_hybrid_sample(
      "ref318_adc", "Run 318 ADC only", data.at(318),
      kAzure + 2, 21, Mode::kAdcOnly, true, false, cluster_response,
      fit_sigma_window, nbins, xmin, xmax));
  diagnostics.push_back(make_hybrid_sample(
      "ref318_mixed", "Run 318 mixed 1--15 ToTs", data.at(318),
      kOrange + 7, 22, Mode::kMixed, true, false, cluster_response,
      fit_sigma_window, nbins, xmin, xmax));
  diagnostics.push_back(make_hybrid_sample(
      "ref318_all16", "Run 318 all 16 ToTs", data.at(318),
      kMagenta + 1, 23, Mode::kAll16, true, false, cluster_response,
      fit_sigma_window, nbins, xmin, xmax));
  diagnostics.push_back(make_hybrid_sample(
      "new998_inclusive", "Run 998 inclusive hybrid", data.at(998),
      kOrange + 7, 22, Mode::kInclusive, false, true, cluster_response,
      fit_sigma_window, nbins, xmin, xmax));
  diagnostics.push_back(make_hybrid_sample(
      "new412_inclusive", "Run 412 inclusive hybrid", data.at(412),
      kOrange + 7, 22, Mode::kInclusive, false, true, cluster_response,
      fit_sigma_window, nbins, xmin, xmax));

  TCanvas comparisons("final_fixed_comparisons",
                      "Final fixed calibration comparisons", 1800, 1300);
  comparisons.Divide(2, 2);
  draw_pair(comparisons.cd(1), new316, ref411, 0.65, 1.30,
            "1.0 GeV: ADC-only reconstruction");
  draw_pair(comparisons.cd(2), new997, ref318, 1.05, 1.75,
            "1.4 GeV: inclusive mixed ADC/ToT");
  draw_pair(comparisons.cd(3), new998, ref323, 1.85, 2.90,
            "2.4 GeV: strict all-16-ToT + cluster response");
  draw_pair(comparisons.cd(4), new412, ref336, 4.25, 5.75,
            "5.0 GeV: strict all-16-ToT + cluster response");
  comparisons.SaveAs(join_path(plot_directory,
      "energy_resolution_same_energy_comparison.png").c_str());
  comparisons.SaveAs(join_path(plot_directory,
      "energy_resolution_same_energy_comparison.pdf").c_str());

  TCanvas tails("final_fixed_full_range_tails",
                "Full reconstructed-energy distributions", 1800, 1300);
  tails.Divide(2, 2);
  draw_pair_full_range(tails.cd(1), new316, ref411, 0.0, 1.6,
                       "1.0 GeV: full ADC-only distribution");
  draw_pair_full_range(tails.cd(2), new997, ref318, 0.0, 3.4,
                       "1.4 GeV: full inclusive ADC/ToT distribution");
  draw_pair_full_range(tails.cd(3), new998, ref323, 0.0, 5.5,
                       "2.4 GeV: full strict all-16-ToT distribution");
  draw_pair_full_range(tails.cd(4), new412, ref336, 0.0, 6.0,
                       "5.0 GeV: full strict all-16-ToT distribution");
  tails.SaveAs(join_path(plot_directory,
      "energy_full_range_tail_comparison.png").c_str());
  tails.SaveAs(join_path(plot_directory,
      "energy_full_range_tail_comparison.pdf").c_str());

  const std::array<int, 4> new_runs{{316, 997, 998, 412}};
  TCanvas multiplicity("central_tot_multiplicity",
                       "Central ToT multiplicity", 1800, 1300);
  multiplicity.Divide(2, 2);
  std::vector<std::unique_ptr<TH1D>> multiplicity_histograms;
  std::vector<std::unique_ptr<TH2D>> energy_vs_multiplicity;
  TCanvas energy_by_mode("energy_vs_central_tot_multiplicity",
                         "Energy versus central ToT multiplicity", 1800, 1300);
  energy_by_mode.Divide(2, 2);
  for (std::size_t index = 0; index < new_runs.size(); ++index) {
    const RunData& run = data.at(new_runs[index]);
    multiplicity_histograms.emplace_back(new TH1D(
        Form("tot_multiplicity_run%d", run.run),
        Form("Run %d (%.1f GeV);Central channels using ToT;Fraction of valid no-4088 events",
             run.run, run.energy), 17, -0.5, 16.5));
    TH1D& histogram = *multiplicity_histograms.back();
    histogram.SetDirectory(nullptr);
    long long selected = 0;
    for (long long count : run.selected_multiplicity) selected += count;
    for (int count = 0; count <= 16; ++count) {
      histogram.SetBinContent(count + 1,
          selected > 0 ? static_cast<double>(run.selected_multiplicity[count]) /
                             static_cast<double>(selected)
                       : 0.0);
    }
    histogram.SetFillColor(kAzure + 1);
    histogram.SetLineColor(kBlue + 2);
    multiplicity.cd(static_cast<int>(index + 1));
    configure_pad(gPad);
    gPad->SetLogy();
    histogram.SetMinimum(selected > 0 ? 0.5 / selected : 1.0e-6);
    histogram.SetMaximum(1.25);
    histogram.Draw("HIST");

    energy_vs_multiplicity.emplace_back(new TH2D(
        Form("energy_vs_tot_multiplicity_run%d", run.run),
        Form("Run %d (%.1f GeV);Central channels using ToT;Local 3#times3 energy [GeV]",
             run.run, run.energy), 17, -0.5, 16.5, 240, 0.0, 6.0));
    TH2D& density = *energy_vs_multiplicity.back();
    density.SetDirectory(nullptr);
    for (const HybridEvent& event : run.events) {
      if (base_selected(event)) {
        density.Fill(event.central_tot, event.local_energy);
      }
    }
    energy_by_mode.cd(static_cast<int>(index + 1));
    configure_pad(gPad);
    gPad->SetRightMargin(0.13);
    gPad->SetLogz();
    density.Draw("COLZ");
  }
  multiplicity.SaveAs(join_path(plot_directory,
      "central_tot_multiplicity.png").c_str());
  multiplicity.SaveAs(join_path(plot_directory,
      "central_tot_multiplicity.pdf").c_str());
  energy_by_mode.SaveAs(join_path(plot_directory,
      "energy_vs_central_tot_multiplicity.png").c_str());
  energy_by_mode.SaveAs(join_path(plot_directory,
      "energy_vs_central_tot_multiplicity.pdf").c_str());

  TCanvas transition("transition_category_energy",
                     "ADC-ToT transition category energy", 1800, 850);
  transition.Divide(2, 1);
  const std::array<std::array<std::size_t, 4>, 2> transition_indices{{
      {{1, 2, 3, 999}}, {{4, 5, 6, 999}}}};
  const std::array<const Sample*, 2> inclusive{{&new997, &ref318}};
  for (int panel = 0; panel < 2; ++panel) {
    transition.cd(panel + 1);
    configure_pad(gPad);
    std::vector<const Sample*> samples;
    samples.push_back(inclusive[panel]);
    for (int item = 0; item < 3; ++item) {
      samples.push_back(&diagnostics[transition_indices[panel][item]]);
    }
    std::vector<std::unique_ptr<TH1D>> display;
    std::vector<std::unique_ptr<TGraph>> fits;
    double maximum = 0.0;
    for (const Sample* sample : samples) {
      display.emplace_back(static_cast<TH1D*>(sample->histogram->Clone(
          (sample->key + "_transition_display").c_str())));
      display.back()->SetDirectory(nullptr);
      const double scale = display.back()->Integral() > 0.0
                               ? 1.0 / display.back()->Integral()
                               : 1.0;
      display.back()->Scale(scale);
      maximum = std::max(maximum, display.back()->GetMaximum());
      fits.push_back(display_fit(*sample, scale));
    }
    display[0]->SetTitle(Form(
        "%s;Local calibrated 3#times3 energy [GeV];Normalized events / bin",
        panel == 0 ? "Run 997, all events" : "Run 318, validation"));
    display[0]->GetXaxis()->SetRangeUser(0.8, 3.4);
    display[0]->SetMaximum(1.35 * maximum);
    std::vector<TH1*> drawn;
    drawn.push_back(display[0]->DrawCopy("HIST"));
    for (std::size_t item = 1; item < display.size(); ++item) {
      drawn.push_back(display[item]->DrawCopy("HIST SAME"));
    }
    for (std::size_t item = 0; item < fits.size(); ++item) {
      if (samples[item]->fit.valid) fits[item]->DrawClone("L SAME");
    }
    TLegend legend(0.54, 0.61, 0.94, 0.89);
    legend.SetBorderSize(0);
    legend.SetFillStyle(0);
    legend.SetTextSize(0.030);
    for (std::size_t item = 0; item < samples.size(); ++item) {
      const char* category = item == 0 ? "Inclusive" :
          (item == 1 ? "ADC only" :
           (item == 2 ? "Mixed 1--15 ToTs" : "All 16 ToTs"));
      legend.AddEntry(drawn[item],
          Form("%s: %.2f%% (%lld)", category,
               samples[item]->fit.valid
                   ? 100.0 * samples[item]->fit.resolution
                   : -1.0,
               samples[item]->selected_entries), "l");
    }
    legend.DrawClone();
  }
  transition.SaveAs(join_path(plot_directory,
      "run997_transition_energy_categories.png").c_str());
  transition.SaveAs(join_path(plot_directory,
      "run997_transition_energy_categories.pdf").c_str());

  const std::array<Sample*, 4> new_primary{{&new316, &new997, &new998, &new412}};
  const std::array<Sample*, 4> references{{&ref411, &ref318, &ref323, &ref336}};
  TGraphErrors new_graph(4);
  TGraphErrors reference_graph(4);
  for (int point = 0; point < 4; ++point) {
    new_graph.SetPoint(point, new_primary[point]->energy,
                       100.0 * new_primary[point]->fit.resolution);
    new_graph.SetPointError(point, 0.0,
                       100.0 * new_primary[point]->fit.resolution_error);
    reference_graph.SetPoint(point, references[point]->energy,
                       100.0 * references[point]->fit.resolution);
    reference_graph.SetPointError(point, 0.0,
                       100.0 * references[point]->fit.resolution_error);
  }
  new_graph.SetName("new_run_resolution");
  new_graph.SetMarkerStyle(20);
  new_graph.SetMarkerColor(kRed + 1);
  new_graph.SetLineColor(kRed + 1);
  new_graph.SetMarkerSize(1.4);
  reference_graph.SetName("reference_resolution");
  reference_graph.SetMarkerStyle(24);
  reference_graph.SetMarkerColor(kAzure + 2);
  reference_graph.SetLineColor(kAzure + 2);
  reference_graph.SetMarkerSize(1.4);
  TCanvas resolution("resolution_comparison_summary",
                     "Resolution comparison", 1200, 850);
  configure_pad(&resolution);
  TH1D resolution_axis("resolution_axis",
      "Same-energy resolution comparison;Beam energy [GeV];Gaussian core #sigma/#mu [%]",
      100, 0.8, 5.25);
  resolution_axis.SetMinimum(0.0);
  resolution_axis.SetMaximum(6.0);
  resolution_axis.SetStats(false);
  resolution_axis.Draw("AXIS");
  reference_graph.Draw("P SAME");
  new_graph.Draw("P SAME");
  TLegend resolution_legend(0.56, 0.71, 0.91, 0.88);
  resolution_legend.SetBorderSize(0);
  resolution_legend.SetFillStyle(0);
  resolution_legend.AddEntry(&new_graph, "New small/large-collimator runs", "p");
  resolution_legend.AddEntry(&reference_graph, "Previous same-energy runs", "p");
  resolution_legend.Draw();
  resolution.SaveAs(join_path(plot_directory,
      "resolution_comparison_summary.png").c_str());
  resolution.SaveAs(join_path(plot_directory,
      "resolution_comparison_summary.pdf").c_str());

  std::ofstream csv(join_path(plot_directory, "resolution_comparison.csv"));
  csv << "role,key,run,beam_energy_gev,mode,sample,cluster_response_v2,"
         "source_entries,selected_entries,selection_efficiency,fit_valid,"
         "fit_mean_gev,fit_mean_error_gev,fit_sigma_gev,fit_sigma_error_gev,"
         "response_bias,resolution,resolution_error,fit_low_gev,fit_high_gev,"
         "fit_window_fraction,q16_gev,median_gev,q84_gev,"
         "robust_r68_over_median\n";
  csv << std::setprecision(12);
  for (int point = 0; point < 4; ++point) {
    write_resolution_row(csv, *new_primary[point], "new");
    write_resolution_row(csv, *references[point], "reference");
  }
  for (const Sample& sample : diagnostics) {
    write_resolution_row(csv, sample, "diagnostic");
  }

  std::ofstream selection_csv(join_path(plot_directory,
                                        "selection_summary.csv"));
  selection_csv << "run,beam_energy_gev,total_entries,rejection_selected,"
                   "reject_num_samples,reject_bad_channel,reject_hamming,"
                   "reject_multiple_tot,reject_saturated_adc_without_tot,"
                   "reject_invalid_tot_calibration,reject_nonfinite_energy,"
                   "valid_no4088,adc_only,mixed_1_to_15,all16\n";
  for (const auto& item : data) {
    const RunData& run = item.second;
    long long valid = 0;
    for (long long count : run.selected_multiplicity) valid += count;
    long long mixed = 0;
    for (int count = 1; count < 16; ++count) {
      mixed += run.selected_multiplicity[count];
    }
    selection_csv << run.run << ',' << run.energy << ',' << run.total;
    for (long long count : run.rejection) selection_csv << ',' << count;
    selection_csv << ',' << valid << ',' << run.selected_multiplicity[0]
                  << ',' << mixed << ',' << run.selected_multiplicity[16]
                  << '\n';
  }

  std::ofstream multiplicity_csv(join_path(plot_directory,
                                           "central_tot_multiplicity.csv"));
  multiplicity_csv << "run,beam_energy_gev,central_tot_channels,events\n";
  for (const auto& item : data) {
    for (int count = 0; count <= 16; ++count) {
      multiplicity_csv << item.first << ',' << item.second.energy << ','
                       << count << ','
                       << item.second.selected_multiplicity[count] << '\n';
    }
  }

  std::ofstream summary(join_path(plot_directory, "summary.md"));
  summary << "# Runs 316, 412, 997, and 998: frozen final calibration\n\n"
          << "All runs are FPGA-realigned. ADC reconstruction uses pedestal "
             "samples 0--2, central box [5,14], neighbor box [6,9], the "
             "valid-channel corrections, and the fixed 3x3. Exactly one ToT "
             "word supersedes ADC channel-by-channel. The dense regularized "
             "ToT calibration is frozen. The event-level cluster_response_v2 "
             "PCHIP is applied only at 2.4 and 5 GeV; its calibration is not "
             "valid below about 1.8 GeV. Fits use 520 bins over 0--6 GeV and "
             "a 1.5-sigma Gaussian core range.\n\n"
          << "| Beam [GeV] | New run | Selection | Mean [GeV] | Gaussian "
             "core resolution [%] | Robust r68/median [%] | Selected | "
             "Reference run | Reference core [%] |\n"
          << "|---:|---:|:---|---:|---:|---:|---:|---:|---:|\n";
  summary << std::fixed << std::setprecision(4);
  for (int point = 0; point < 4; ++point) {
    const Sample& newer = *new_primary[point];
    const Sample& older = *references[point];
    summary << "| " << newer.energy << " | " << newer.run << " | "
            << mode_name(newer.mode) << " | " << newer.fit.mean << " | "
            << 100.0 * newer.fit.resolution << " +/- "
            << 100.0 * newer.fit.resolution_error << " | "
            << 100.0 * newer.robust_resolution << " | "
            << newer.selected_entries << " | " << older.run << " | "
            << 100.0 * older.fit.resolution << " +/- "
            << 100.0 * older.fit.resolution_error << " |\n";
  }
  summary << "\nThe Gaussian numbers describe the peak core, not the complete "
             "distribution. The logarithmic full-range figure and the robust "
             "width expose non-Gaussian populations, especially the low-energy "
             "tails in Runs 997 and 412.\n\n"
          << "## Run 997 transition categories\n\n"
          << "| Category | Events | Mean [GeV] | Gaussian core [%] | Robust "
             "r68/median [%] | Fraction inside fit window [%] |\n"
          << "|:---|---:|---:|---:|---:|---:|\n";
  const char* transition_names[4] = {
      "inclusive", "ADC only", "mixed 1--15 ToTs", "all 16 ToTs"};
  const Sample* transition_samples[4] = {
      &new997, &diagnostics[1], &diagnostics[2], &diagnostics[3]};
  for (int item = 0; item < 4; ++item) {
    const Sample& sample = *transition_samples[item];
    summary << "| " << transition_names[item] << " | "
            << sample.selected_entries << " | " << sample.fit.mean << " | "
            << 100.0 * sample.fit.resolution << " | "
            << 100.0 * sample.robust_resolution << " | "
            << 100.0 * sample.fit_window_fraction << " |\n";
  }
  summary << "\nThe 1.4 GeV all-16-ToT category is only a small population and "
             "lies outside the supported low-energy ToT/cluster-response "
             "regime; it must not be interpreted as a calibrated 1.4 GeV "
             "measurement. The mixed category carries the well-reconstructed "
             "Run 997 peak.\n";

  const std::string report = join_path(plot_directory,
                                      "final_fixed_run_analysis_report.pdf");
  comparisons.Print((report + "[").c_str());
  comparisons.Print(report.c_str());
  tails.Print(report.c_str());
  multiplicity.Print(report.c_str());
  energy_by_mode.Print(report.c_str());
  transition.Print(report.c_str());
  resolution.Print(report.c_str());
  resolution.Print((report + "]").c_str());

  TFile root_output(join_path(plot_directory,
      "final_fixed_run_analysis.root").c_str(), "RECREATE");
  comparisons.Write();
  multiplicity.Write();
  energy_by_mode.Write();
  transition.Write();
  resolution.Write();
  new_graph.Write();
  reference_graph.Write();
  for (Sample* sample : new_primary) sample->histogram->Write();
  for (Sample* sample : references) sample->histogram->Write();
  for (Sample& sample : diagnostics) sample.histogram->Write();
  for (auto& histogram : multiplicity_histograms) histogram->Write();
  for (auto& histogram : energy_vs_multiplicity) histogram->Write();
  root_output.Close();

  std::cout << "\nFinal fixed-calibration comparisons:\n";
  for (int point = 0; point < 4; ++point) {
    const Sample& newer = *new_primary[point];
    const Sample& older = *references[point];
    std::cout << "  " << newer.energy << " GeV: Run " << newer.run
              << " " << 100.0 * newer.fit.resolution << " +/- "
              << 100.0 * newer.fit.resolution_error << "% vs Run "
              << older.run << " " << 100.0 * older.fit.resolution
              << " +/- " << 100.0 * older.fit.resolution_error << "%\n";
  }
  std::cout << "Outputs: " << plot_directory << '\n';
}
