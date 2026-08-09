/*
 * Canonical December cluster-corrected distribution and resolution suite.
 *
 * Pipeline role and products
 * --------------------------
 * This is the final figure-producing stage for the original 1--5.4 GeV data.
 * It creates four energy-distribution groups and three resolution summaries:
 * (1) Run 411 plus large-collimator Runs 321/326/331/336; (2) external
 * small-collimator Runs 558--562; (3) calibration-grid Runs 322--335; (4) the
 * combined Run 411/grid/endpoints; then (5) all three sets, (6) calibration
 * versus small collimator, and (7) HGCROC versus the hard-coded discrete-
 * electronics reference points.  Each distribution group is exported as
 * PNG/PDF/CSV/ROOT and each resolution plot as PNG/PDF/ROOT under
 * outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/plots/.
 *
 * Inputs and event selection
 * --------------------------
 * The macro reads hybrid_events from
 * outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root,
 * the frozen cluster_response_v2/cluster_response_calibration.csv, and the
 * Run 411 recommended_3x3_energy.root ADC reference.  Every ToT entry must
 * have rejection==0, eventwise_valid, all_central_tot, no 4088 code, and
 * finite energy_local_gev before the frozen cluster PCHIP is applied.  Run 411
 * uses its selected reconstructed ADC energy and is never PCHIP-corrected.
 *
 * Baseline versus validation
 * --------------------------
 * The large/grid default is the deterministic held-out validation half of the
 * runs whose training halves derived both calibration stages.  Runs 558--562
 * are calibrate_tot=false external data and use all events by default.  A
 * requested "training" sample is only a closure diagnostic.  Plot 7's
 * discrete values are fixed comparison inputs, not fitted by this macro.
 * Gaussian core fits use the requested mu +/- N*sigma window.
 *
 * Frozen December invocation and help
 * -----------------------------------
 * From the release root, the frozen final convention is 1.5 sigma, 520 bins,
 * 0--6 GeV, validation large runs, and all external small runs:
 *   root -l -b -q \
 *     'macros/make_cluster_corrected_energy_summary_seven_plots_v2.C(".",1.5,true,520,0.0,6.0,"validation","all",false,2.0,false)'
 * ROOT macros have no --help flag.  The function signature below documents
 * the eleven positional parameters; invalid sample modes and missing objects
 * raise descriptive exceptions.
 *
 * Dependencies
 * ------------
 * Requires ROOT with Tree/RIO/Hist/Graf/Gpad/fitting support and includes
 * make_cluster_corrected_energy_summary_two_pads_v4.C for the frozen PCHIP
 * loader, event-sample selector, ADC loader, and Gaussian-fit helpers.
 */

#include "make_cluster_corrected_energy_summary_two_pads_v4.C"

#include <TCanvas.h>
#include <TColor.h>
#include <TFile.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TH1D.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TLine.h>
#include <TStyle.h>
#include <TSystem.h>
#include <TTree.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cluster_corrected_summary_seven_plots {

using cluster_corrected_summary_two_pads::FitResult;
using cluster_corrected_summary_two_pads::MonotoneCubic;
using cluster_corrected_summary_two_pads::RunSpec;
using cluster_corrected_summary_two_pads::file_exists;
using cluster_corrected_summary_two_pads::fill_adc_histogram;
using cluster_corrected_summary_two_pads::fit_histogram;
using cluster_corrected_summary_two_pads::join_path;
using cluster_corrected_summary_two_pads::load_calibration;
using cluster_corrected_summary_two_pads::sample_selected;
using cluster_corrected_summary_two_pads::style_histogram;

struct PlotGroup {
  std::vector<RunSpec> runs;
  std::vector<std::unique_ptr<TH1D> > histograms;
  std::vector<FitResult> fits;
  std::vector<double> display_scales;
  std::vector<std::unique_ptr<TGraph> > fit_graphs;
  std::vector<std::unique_ptr<TLine> > nominal_lines;
};

std::unique_ptr<TGraph> make_gaussian_graph(const FitResult& fit,
                                            const int color,
                                            const double display_scale,
                                            const double line_width) {
  std::unique_ptr<TGraph> graph(new TGraph());
  if (!fit.valid) return graph;

  for (int point = 0; point < 180; ++point) {
    const double x =
        fit.low + (fit.high - fit.low) * static_cast<double>(point) / 179.0;
    const double z = (x - fit.mean) / fit.sigma;
    graph->SetPoint(point, x,
                    display_scale * fit.amplitude * std::exp(-0.5 * z * z));
  }

  graph->SetLineColor(kBlack);
  graph->SetLineStyle(1);
  graph->SetLineWidth(line_width);
  return graph;
}

void initialize_histograms(PlotGroup& group,
                           const std::string& name_prefix,
                           const int nbins,
                           const double xmin,
                           const double xmax) {
  group.histograms.clear();

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    group.histograms.push_back(
        std::unique_ptr<TH1D>(
            new TH1D(
                Form("%s_run%d", name_prefix.c_str(), group.runs[index].run),
                "",
                nbins,
                xmin,
                xmax)));

    style_histogram(*group.histograms.back(), group.runs[index].color);
  }
}

void fit_and_normalize(PlotGroup& group,
                       const std::string& fit_prefix,
                       const double fit_sigma_window,
                       const bool normalize,
                       const double gaussian_line_width) {
  group.fits.assign(group.runs.size(), FitResult());
  group.display_scales.assign(group.runs.size(), 1.0);
  group.fit_graphs.clear();

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    group.fits[index] = fit_histogram(
        *group.histograms[index],
        group.runs[index],
        fit_sigma_window,
        Form("%s_run%d", fit_prefix.c_str(), group.runs[index].run));

    if (normalize && group.histograms[index]->Integral() > 0.0) {
      group.display_scales[index] = 1.0 / group.histograms[index]->Integral();
      group.histograms[index]->Scale(group.display_scales[index]);
    }
  }

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    group.fit_graphs.push_back(
        make_gaussian_graph(group.fits[index],
                            group.runs[index].color,
                            group.display_scales[index],
                            gaussian_line_width));
  }
}

void configure_canvas(TCanvas& canvas, const bool dense_group) {
  canvas.cd();
  canvas.SetLeftMargin(0.075);
  canvas.SetRightMargin(dense_group ? 0.30 : 0.205);
  canvas.SetBottomMargin(0.145);
  canvas.SetTopMargin(0.105);
  canvas.SetTicks(0, 1);
  canvas.SetGridx();
  canvas.SetGridy();
}

double group_maximum(const PlotGroup& group) {
  double maximum = 0.0;

  for (std::size_t index = 0U; index < group.histograms.size(); ++index) {
    maximum = std::max(maximum, group.histograms[index]->GetMaximum());

    if (group.fits[index].valid) {
      maximum = std::max(maximum,
                         group.display_scales[index] *
                             group.fits[index].amplitude);
    }
  }

  if (!(maximum > 0.0)) maximum = 1.0;
  return 1.38 * maximum;
}

void draw_nominal_lines(PlotGroup& group, const double maximum) {
  group.nominal_lines.clear();
  group.nominal_lines.reserve(group.runs.size());

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    double line_top = 0.72 * maximum;

    if (group.fits[index].valid) {
      const double fitted_peak_height =
          group.display_scales[index] * group.fits[index].amplitude;
      const double histogram_height = group.histograms[index]->GetMaximum();

      line_top = std::max(1.03 * histogram_height, 1.05 * fitted_peak_height);
      line_top = std::min(line_top, 0.84 * maximum);
    }

    group.nominal_lines.push_back(
        std::unique_ptr<TLine>(
            new TLine(group.runs[index].energy, 0.0,
                      group.runs[index].energy, line_top)));

    TLine& line = *group.nominal_lines.back();
    line.SetLineColor(group.runs[index].color);
    line.SetLineStyle(7);
    line.SetLineWidth(2);
    line.Draw("SAME");
  }
}

void draw_standard_resolution_labels(const PlotGroup& group,
                                     const double maximum,
                                     const double top_fraction = 0.985) {
  std::vector<int> order;

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    if (group.fits[index].valid) {
      order.push_back(static_cast<int>(index));
    }
  }

  std::sort(order.begin(), order.end(),
            [&group](const int first, const int second) {
              return group.fits[static_cast<std::size_t>(first)].mean <
                     group.fits[static_cast<std::size_t>(second)].mean;
            });

  std::vector<int> close_stack(group.runs.size(), 0);
  std::vector<int> alternate_offset(group.runs.size(), 0);

  double previous_x = -1.0e9;
  int current_stack = 0;

  for (std::size_t position = 0U; position < order.size(); ++position) {
    const int index = order[position];
    const double x = group.fits[static_cast<std::size_t>(index)].mean;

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

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    if (!group.fits[index].valid) continue;

    resolution_text.SetTextColor(group.runs[index].color);

    const double y =
        maximum * (top_fraction -
                   0.065 * alternate_offset[index] -
                   0.075 * close_stack[index]);

    resolution_text.DrawLatex(
        group.fits[index].mean,
        y,
        Form("#sigma/E = %.2f #pm %.2f%%",
             100.0 * group.fits[index].resolution,
             100.0 * group.fits[index].resolution_error));
  }
}

void draw_dense_resolution_labels(const PlotGroup& group,
                                  const double maximum) {
  TLatex resolution_text;
  resolution_text.SetTextAlign(12);
  resolution_text.SetTextAngle(90.0);
  resolution_text.SetTextSize(0.0215);

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    if (!group.fits[index].valid) continue;

    resolution_text.SetTextColor(group.runs[index].color);

    const double y =
        maximum * (0.70 + 0.070 * static_cast<double>(index % 2U));

    resolution_text.DrawLatex(
        group.fits[index].mean,
        y,
        Form("#sigma/E=%.2f#pm%.2f%%",
             100.0 * group.fits[index].resolution,
             100.0 * group.fits[index].resolution_error));
  }

  resolution_text.SetTextAngle(0.0);
}

void draw_group(TCanvas& canvas,
                PlotGroup& group,
                const std::string& title,
                const std::string& sample_description,
                const bool normalize,
                const double xmin,
                const double xmax,
                const bool dense_group,
                const bool show_top_description_text,
                const double standard_label_top_fraction = 0.985) {
  if (group.histograms.empty()) {
    throw std::runtime_error("cannot draw an empty plot group");
  }

  configure_canvas(canvas, dense_group);

  const double maximum = group_maximum(group);

  TH1D* axis_histogram = group.histograms.front().get();
  axis_histogram->SetMinimum(0.0);
  axis_histogram->SetMaximum(maximum);

  axis_histogram->SetTitle(
      Form("%s;Calibrated reconstructed energy [GeV];%s",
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

  draw_nominal_lines(group, maximum);

  for (std::size_t index = 0U; index < group.histograms.size(); ++index) {
    group.histograms[index]->Draw("HIST SAME");
  }

  for (std::size_t index = 0U; index < group.fit_graphs.size(); ++index) {
    if (group.fits[index].valid) {
      group.fit_graphs[index]->Draw("L SAME");
    }
  }

  axis_histogram->Draw("AXIS SAME");

  TLegend legend(dense_group ? 0.705 : 0.805,
                 dense_group ? 0.46  : 0.49,
                 0.995,
                 0.92);

  legend.SetBorderSize(0);
  legend.SetFillStyle(0);

  if (dense_group) {
    legend.SetNColumns(2);
    legend.SetTextSize(0.022);
    legend.SetColumnSeparation(0.05);
  } else {
    legend.SetNColumns(1);
    legend.SetTextSize(0.028);
  }

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    legend.AddEntry(group.histograms[index].get(),
                    group.runs[index].label.c_str(),
                    "l");
  }

  legend.DrawClone();

  if (show_top_description_text) {
    TLatex note;
    note.SetNDC(kTRUE);
    note.SetTextFont(42);
    note.SetTextSize(dense_group ? 0.026 : 0.029);
    note.SetTextColor(kBlack);

    note.DrawLatex(0.10, 0.925, sample_description.c_str());
  }

  if (dense_group) {
    draw_dense_resolution_labels(group, maximum);
  } else {
    draw_standard_resolution_labels(group, maximum,
                                    standard_label_top_fraction);
  }

  canvas.Modified();
  canvas.Update();
}

void write_group_csv(const std::string& path,
                     const std::string& group_name,
                     const std::string& tot_sample_mode,
                     const PlotGroup& group) {
  std::ofstream csv(path.c_str());

  if (!csv) throw std::runtime_error("cannot create " + path);

  csv << "group,run,beam_energy_gev,sample,adc_region,entries,"
         "fit_valid,fit_mean_gev,fit_mean_error_gev,"
         "fit_sigma_gev,fit_sigma_error_gev,response_bias,"
         "resolution,resolution_error,fit_low_gev,fit_high_gev\n";

  csv << std::setprecision(12);

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    const std::string sample =
        group.runs[index].adc_region ? "all" : tot_sample_mode;

    csv << group_name << ','
        << group.runs[index].run << ','
        << group.runs[index].energy << ','
        << sample << ','
        << group.runs[index].adc_region << ','
        << group.histograms[index]->GetEntries() << ','
        << group.fits[index].valid << ','
        << group.fits[index].mean << ','
        << group.fits[index].mean_error << ','
        << group.fits[index].sigma << ','
        << group.fits[index].sigma_error << ','
        << group.fits[index].bias << ','
        << group.fits[index].resolution << ','
        << group.fits[index].resolution_error << ','
        << group.fits[index].low << ','
        << group.fits[index].high << '\n';
  }
}

void write_group_root(const std::string& path,
                      TCanvas& canvas,
                      PlotGroup& group) {
  TFile output(path.c_str(), "RECREATE");

  if (output.IsZombie()) {
    throw std::runtime_error("cannot create " + path);
  }

  canvas.Write();

  for (std::size_t index = 0U; index < group.histograms.size(); ++index) {
    group.histograms[index]->Write();
  }

  for (std::size_t index = 0U; index < group.fit_graphs.size(); ++index) {
    group.fit_graphs[index]->Write(
        Form("gaussian_fit_run%d", group.runs[index].run));
  }

  output.Close();
}

void print_results(const std::string& title, const PlotGroup& group) {
  std::cout << "\n" << title << '\n';

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    std::cout << "Run " << group.runs[index].run
              << " (" << group.runs[index].energy << " GeV)";

    if (!group.fits[index].valid) {
      std::cout << ": fit failed\n";
      continue;
    }

    std::cout << ": mean=" << group.fits[index].mean
              << " GeV, sigma/E=" << 100.0 * group.fits[index].resolution
              << " +/- "
              << 100.0 * group.fits[index].resolution_error
              << "%\n";
  }
}

// --------------------------------------------------------------------------
// Resolution-band and TGraphErrors helpers
// --------------------------------------------------------------------------

void build_requirement_band(const double xmin,
                            const double xmax,
                            const double ymax,
                            TGraph& band,
                            TGraph& lower_edge,
                            TGraph& upper_edge) {
  const int n_band = 1000;
  const double epsilon = 1.0e-4;

  std::vector<double> band_x(2 * n_band, 0.0);
  std::vector<double> band_y(2 * n_band, 0.0);

  for (int index = 0; index < n_band; ++index) {
    const double fraction =
        static_cast<double>(index) / static_cast<double>(n_band - 1);

    const double energy = epsilon + fraction * (xmax - epsilon);
    const double lower = std::sqrt(4.0 / energy + 1.0);
    const double upper = std::sqrt(9.0 / energy + 4.0);

    band_x[index] = energy;
    band_y[index] = std::min(ymax, lower);

    const int reverse = 2 * n_band - 1 - index;
    band_x[reverse] = energy;
    band_y[reverse] = std::min(ymax, upper);

    lower_edge.SetPoint(index, energy, std::min(ymax, lower));
    upper_edge.SetPoint(index, energy, std::min(ymax, upper));
  }

  band = TGraph(2 * n_band, band_x.data(), band_y.data());
  band.SetFillColorAlpha(kCyan - 9, 0.38);
  band.SetLineColor(kCyan + 1);
  band.SetLineWidth(1);

  lower_edge.SetLineColor(kCyan + 1);
  lower_edge.SetLineWidth(1);
  upper_edge.SetLineColor(kCyan + 1);
  upper_edge.SetLineWidth(1);
}

TGraphErrors build_resolution_graph_from_group(const PlotGroup& group,
                                               const int color,
                                               const int marker_style,
                                               const double marker_size) {
  std::vector<double> x;
  std::vector<double> y;
  std::vector<double> ex;
  std::vector<double> ey;

  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    if (!group.fits[index].valid) continue;

    x.push_back(group.runs[index].energy);
    y.push_back(100.0 * group.fits[index].resolution);
    ex.push_back(0.0);
    ey.push_back(100.0 * group.fits[index].resolution_error);
  }

  TGraphErrors graph(static_cast<int>(x.size()),
                     x.empty() ? 0 : &x[0],
                     y.empty() ? 0 : &y[0],
                     ex.empty() ? 0 : &ex[0],
                     ey.empty() ? 0 : &ey[0]);

  graph.SetLineColor(color);
  graph.SetMarkerColor(color);
  graph.SetLineWidth(2);
  graph.SetMarkerStyle(marker_style);
  graph.SetMarkerSize(marker_size);

  return graph;
}

TGraphErrors build_discrete_graph() {
  const int n = 5;

  double x[n]  = {1.0, 2.0, 3.0, 4.0, 5.0};
  double y[n]  = {100.0 * 0.0504164,
                  100.0 * 0.0304726,
                  100.0 * 0.0226759,
                  100.0 * 0.0177265,
                  100.0 * 0.0153133};
  double ex[n] = {0.0, 0.0, 0.0, 0.0, 0.0};
  double ey[n] = {100.0 * 0.00156839,
                  100.0 * 0.000853231,
                  100.0 * 0.000502732,
                  100.0 * 0.000434440,
                  100.0 * 0.000386697};

  TGraphErrors graph(n, x, y, ex, ey);
  graph.SetLineColor(kRed + 1);
  graph.SetMarkerColor(kRed + 1);
  graph.SetLineWidth(2);
  graph.SetMarkerStyle(22);
  graph.SetMarkerSize(1.25);
  return graph;
}

void draw_resolution_graph(const std::string& output_stem,
                           const std::string& title,
                           std::vector<std::pair<TGraphErrors*, std::string> > series,
                           const bool show_top_description_text) {
  const double x_min = 0.0;
  const double x_max = 6.0;
  const double y_min = 0.0;
  const double y_max = 6.0;

  TCanvas canvas(("canvas_" + output_stem).c_str(), title.c_str(), 1500, 1000);
  canvas.SetLeftMargin(0.105);
  canvas.SetRightMargin(0.035);
  canvas.SetBottomMargin(0.115);
  canvas.SetTopMargin(0.075);
  canvas.SetTicks(1, 1);
  canvas.SetGridx();
  canvas.SetGridy();

  TH1D frame(("frame_" + output_stem).c_str(),
             Form("%s;Beam energy E [GeV];Energy resolution #sigma/E [%%]",
                  title.c_str()),
             60, x_min, x_max);

  frame.SetMinimum(y_min);
  frame.SetMaximum(y_max);
  frame.SetStats(false);
  frame.GetXaxis()->SetNdivisions(606);
  frame.GetYaxis()->SetNdivisions(606);
  frame.GetXaxis()->SetTitleSize(0.050);
  frame.GetYaxis()->SetTitleSize(0.050);
  frame.GetXaxis()->SetLabelSize(0.040);
  frame.GetYaxis()->SetLabelSize(0.040);
  frame.GetXaxis()->SetTitleOffset(1.00);
  frame.GetYaxis()->SetTitleOffset(1.00);

  frame.Draw("AXIS");

  TGraph band;
  TGraph lower_edge;
  TGraph upper_edge;
  build_requirement_band(x_min, x_max, y_max, band, lower_edge, upper_edge);

  band.Draw("F SAME");
  lower_edge.Draw("L SAME");
  upper_edge.Draw("L SAME");

  for (std::size_t index = 0U; index < series.size(); ++index) {
    if (series[index].first != 0) {
      series[index].first->Draw("P E1 SAME");
    }
  }

  frame.Draw("AXIS SAME");

  TLegend legend(0.67, 0.69, 0.965, 0.93);
  legend.SetBorderSize(1);
  legend.SetFillColor(kWhite);
  legend.SetFillStyle(1001);
  legend.SetTextSize(0.030);

  for (std::size_t index = 0U; index < series.size(); ++index) {
    if (series[index].first != 0) {
      legend.AddEntry(series[index].first,
                      series[index].second.c_str(),
                      "pe");
    }
  }

  legend.AddEntry(&band, "(2-3%)/#sqrt{E} #oplus (1-2%)", "f");
  legend.Draw();

  if (show_top_description_text) {
    TLatex top_text;
    top_text.SetNDC(kTRUE);
    top_text.SetTextFont(42);
    top_text.SetTextSize(0.031);
    top_text.DrawLatex(0.13, 0.945, title.c_str());
  }

  canvas.Modified();
  canvas.Update();

  canvas.SaveAs((output_stem + ".png").c_str());
  canvas.SaveAs((output_stem + ".pdf").c_str());

  TFile output((output_stem + ".root").c_str(), "RECREATE");
  frame.Write();
  band.Write("band");
  lower_edge.Write("band_lower_edge");
  upper_edge.Write("band_upper_edge");
  for (std::size_t index = 0U; index < series.size(); ++index) {
    if (series[index].first != 0) {
      series[index].first->Write(Form("series_%zu", index));
    }
  }
  canvas.Write();
  output.Close();
}

}  // namespace cluster_corrected_summary_seven_plots

void make_cluster_corrected_energy_summary_seven_plots_v2(
    const char* project_directory = ".",
    const double fit_sigma_window = 2.0,
    const bool normalize = true,
    const int nbins = 520,
    const double xmin = 0.7,
    const double xmax = 5.8,
    const char* large_sample_mode = "validation",
    const char* small_sample_mode = "all",
    const bool show_top_description_text = true,
    const double gaussian_line_width = 1.0,
    const bool normalize_first_two_plots = true) {

  using namespace cluster_corrected_summary_seven_plots;

  const std::string project = project_directory ? project_directory : ".";
  const std::string large_mode =
      large_sample_mode ? large_sample_mode : "validation";
  const std::string small_mode =
      small_sample_mode ? small_sample_mode : "all";

  const std::string high_energy_root = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root");

  const std::string calibration_csv = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/cluster_response_calibration.csv");

  const std::string adc_root = join_path(
      project,
      "outputs/run411_aligned/recommended_3x3_energy.root");

  const std::string output_directory = join_path(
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

  gSystem->mkdir(output_directory.c_str(), kTRUE);

  const MonotoneCubic cluster_calibration = load_calibration(calibration_csv);

  const int color_1p0 = kCyan + 2;
  const int color_2p0 = kOrange + 7;
  const int color_3p0 = kGreen + 2;
  const int color_4p0 = kAzure + 2;
  const int color_4p4 = kViolet + 1;
  const int color_5p0 = kMagenta + 2;
  const int color_5p4 = kRed + 1;

  PlotGroup plot1;
  plot1.runs.push_back(RunSpec(411, 1.0, color_1p0, "1.0 GeV ADC (Run 411)", true));
  plot1.runs.push_back(RunSpec(321, 2.0, color_2p0, "2.0 GeV (Run 321)", false));
  plot1.runs.push_back(RunSpec(326, 3.0, color_3p0, "3.0 GeV (Run 326)", false));
  plot1.runs.push_back(RunSpec(331, 4.0, color_4p0, "4.0 GeV (Run 331)", false));
  plot1.runs.push_back(RunSpec(336, 5.0, color_5p0, "5.0 GeV (Run 336)", false));

  PlotGroup plot2;
  plot2.runs.push_back(RunSpec(558, 2.0, color_2p0, "2.0 GeV (Run 558)", false));
  plot2.runs.push_back(RunSpec(559, 3.0, color_3p0, "3.0 GeV (Run 559)", false));
  plot2.runs.push_back(RunSpec(560, 4.0, color_4p0, "4.0 GeV (Run 560)", false));
  plot2.runs.push_back(RunSpec(561, 4.4, color_4p4, "4.4 GeV (Run 561)", false));
  plot2.runs.push_back(RunSpec(562, 5.4, color_5p4, "5.4 GeV (Run 562)", false));

  PlotGroup plot3;
  plot3.runs.push_back(RunSpec(322, 2.2, kOrange + 7, "2.2 GeV (322)", false));
  plot3.runs.push_back(RunSpec(323, 2.4, kOrange + 1, "2.4 GeV (323)", false));
  plot3.runs.push_back(RunSpec(324, 2.6, kYellow + 2, "2.6 GeV (324)", false));
  plot3.runs.push_back(RunSpec(325, 2.8, kSpring + 5, "2.8 GeV (325)", false));
  plot3.runs.push_back(RunSpec(326, 3.0, kGreen + 2, "3.0 GeV (326)", false));
  plot3.runs.push_back(RunSpec(327, 3.2, kTeal + 3, "3.2 GeV (327)", false));
  plot3.runs.push_back(RunSpec(328, 3.4, kCyan + 2, "3.4 GeV (328)", false));
  plot3.runs.push_back(RunSpec(329, 3.6, kAzure - 4, "3.6 GeV (329)", false));
  plot3.runs.push_back(RunSpec(330, 3.8, kAzure + 7, "3.8 GeV (330)", false));
  plot3.runs.push_back(RunSpec(331, 4.0, kAzure + 2, "4.0 GeV (331)", false));
  plot3.runs.push_back(RunSpec(332, 4.2, kBlue + 2, "4.2 GeV (332)", false));
  plot3.runs.push_back(RunSpec(333, 4.4, kViolet + 1, "4.4 GeV (333)", false));
  plot3.runs.push_back(RunSpec(334, 4.6, kMagenta + 1, "4.6 GeV (334)", false));
  plot3.runs.push_back(RunSpec(335, 4.8, kPink + 7, "4.8 GeV (335)", false));

  PlotGroup plot4;
  plot4.runs.push_back(RunSpec(411, 1.0, color_1p0, "1.0 GeV ADC (Run 411)", true));
  plot4.runs.push_back(RunSpec(321, 2.0, color_2p0, "2.0 GeV (Run 321)", false));
  plot4.runs.push_back(RunSpec(322, 2.2, kOrange + 7, "2.2 GeV (322)", false));
  plot4.runs.push_back(RunSpec(323, 2.4, kOrange + 1, "2.4 GeV (323)", false));
  plot4.runs.push_back(RunSpec(324, 2.6, kYellow + 2, "2.6 GeV (324)", false));
  plot4.runs.push_back(RunSpec(325, 2.8, kSpring + 5, "2.8 GeV (325)", false));
  plot4.runs.push_back(RunSpec(326, 3.0, kGreen + 2, "3.0 GeV (326)", false));
  plot4.runs.push_back(RunSpec(327, 3.2, kTeal + 3, "3.2 GeV (327)", false));
  plot4.runs.push_back(RunSpec(328, 3.4, kCyan + 2, "3.4 GeV (328)", false));
  plot4.runs.push_back(RunSpec(329, 3.6, kAzure - 4, "3.6 GeV (329)", false));
  plot4.runs.push_back(RunSpec(330, 3.8, kAzure + 7, "3.8 GeV (330)", false));
  plot4.runs.push_back(RunSpec(331, 4.0, kAzure + 2, "4.0 GeV (331)", false));
  plot4.runs.push_back(RunSpec(332, 4.2, kBlue + 2, "4.2 GeV (332)", false));
  plot4.runs.push_back(RunSpec(333, 4.4, kViolet + 1, "4.4 GeV (333)", false));
  plot4.runs.push_back(RunSpec(334, 4.6, kMagenta + 1, "4.6 GeV (334)", false));
  plot4.runs.push_back(RunSpec(335, 4.8, kPink + 7, "4.8 GeV (335)", false));
  plot4.runs.push_back(RunSpec(336, 5.0, color_5p0, "5.0 GeV (Run 336)", false));

  initialize_histograms(plot1, "seven_plots_group1", nbins, xmin, xmax);
  initialize_histograms(plot2, "seven_plots_group2", nbins, xmin, xmax);
  initialize_histograms(plot3, "seven_plots_group3", nbins, xmin, xmax);
  initialize_histograms(plot4, "seven_plots_group4", nbins, xmin, xmax);

  std::map<int, std::size_t> plot1_index;
  std::map<int, std::size_t> plot2_index;
  std::map<int, std::size_t> plot3_index;
  std::map<int, std::size_t> plot4_index;

  for (std::size_t index = 0U; index < plot1.runs.size(); ++index) {
    if (!plot1.runs[index].adc_region) {
      plot1_index[plot1.runs[index].run] = index;
    }
  }

  for (std::size_t index = 0U; index < plot2.runs.size(); ++index) {
    plot2_index[plot2.runs[index].run] = index;
  }

  for (std::size_t index = 0U; index < plot3.runs.size(); ++index) {
    plot3_index[plot3.runs[index].run] = index;
  }

  for (std::size_t index = 0U; index < plot4.runs.size(); ++index) {
    if (!plot4.runs[index].adc_region) {
      plot4_index[plot4.runs[index].run] = index;
    }
  }

  std::unique_ptr<TFile> input(TFile::Open(high_energy_root.c_str(), "READ"));
  if (!input.get() || input->IsZombie()) {
    throw std::runtime_error("cannot open " + high_energy_root);
  }

  TTree* tree = 0;
  input->GetObject("hybrid_events", tree);
  if (tree == 0) {
    throw std::runtime_error("missing hybrid_events");
  }

  const char* required_branches[] = {
      "run", "training", "rejection", "eventwise_valid",
      "all_central_tot", "capped_tot_channels", "energy_local_gev"
  };

  for (std::size_t index = 0U;
       index < sizeof(required_branches) / sizeof(required_branches[0]);
       ++index) {
    if (tree->GetBranch(required_branches[index]) == 0) {
      throw std::runtime_error(
          std::string("hybrid_events is missing ") + required_branches[index]);
    }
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

    if (rejection != 0 || !eventwise_valid || !all_central_tot ||
        capped != 0 || !std::isfinite(energy_local)) {
      continue;
    }

    const double corrected_energy = cluster_calibration.evaluate(energy_local);

    const std::map<int, std::size_t>::const_iterator found1 = plot1_index.find(run);
    if (found1 != plot1_index.end() && sample_selected(training, large_mode)) {
      plot1.histograms[found1->second]->Fill(corrected_energy);
    }

    const std::map<int, std::size_t>::const_iterator found2 = plot2_index.find(run);
    if (found2 != plot2_index.end() && sample_selected(training, small_mode)) {
      plot2.histograms[found2->second]->Fill(corrected_energy);
    }

    const std::map<int, std::size_t>::const_iterator found3 = plot3_index.find(run);
    if (found3 != plot3_index.end() && sample_selected(training, large_mode)) {
      plot3.histograms[found3->second]->Fill(corrected_energy);
    }

    const std::map<int, std::size_t>::const_iterator found4 = plot4_index.find(run);
    if (found4 != plot4_index.end() && sample_selected(training, large_mode)) {
      plot4.histograms[found4->second]->Fill(corrected_energy);
    }
  }

  tree->ResetBranchAddresses();
  input->Close();

  fill_adc_histogram(adc_root, *plot1.histograms.front());
  fill_adc_histogram(adc_root, *plot4.histograms.front());

  fit_and_normalize(plot1, "seven_plots_fit_group1",
                    fit_sigma_window, normalize_first_two_plots,
                    gaussian_line_width);
  fit_and_normalize(plot2, "seven_plots_fit_group2",
                    fit_sigma_window, normalize_first_two_plots,
                    gaussian_line_width);
  fit_and_normalize(plot3, "seven_plots_fit_group3",
                    fit_sigma_window, normalize, gaussian_line_width);
  fit_and_normalize(plot4, "seven_plots_fit_group4",
                    fit_sigma_window, normalize, gaussian_line_width);

  gStyle->SetOptStat(0);
  gStyle->SetTitleFontSize(0.042);

  TCanvas canvas1("cluster_summary_plot1_canvas",
                  "Large collimator plus 1 GeV ADC", 2400, 750);
  TCanvas canvas2("cluster_summary_plot2_canvas",
                  "Small collimator without 1 GeV ADC", 2400, 750);
  TCanvas canvas3("cluster_summary_plot3_canvas",
                  "Intermediate calibration-grid runs", 2400, 750);
  TCanvas canvas4("cluster_summary_plot4_canvas",
                  "Combined calibration distributions", 2400, 750);

  draw_group(
      canvas1,
      plot1,
      "Large-collimator runs + 1.0 GeV ADC",
      Form("Latest cluster calibration; ToT runs use strict all-16-ToT/no-4088 %s sample; Run 411 is ADC; Gaussian range #mu #pm %.1f#sigma",
           large_mode.c_str(), fit_sigma_window),
      normalize_first_two_plots,
      xmin,
      xmax,
      false,
      show_top_description_text);

  draw_group(
      canvas2,
      plot2,
      "Small-collimator runs",
      Form("Latest cluster calibration; strict all-16-ToT/no-4088 %s sample; Gaussian range #mu #pm %.1f#sigma",
           small_mode.c_str(), fit_sigma_window),
      normalize_first_two_plots,
      xmin,
      xmax,
      false,
      show_top_description_text);

  draw_group(
      canvas3,
      plot3,
      "Intermediate fixed-ToT-calibration runs",
      Form("Fixed ToT calibration + latest cluster correction; strict all-16-ToT/no-4088; %s sample; Gaussian range #mu #pm %.1f#sigma",
           large_mode.c_str(), fit_sigma_window),
      normalize,
      xmin,
      xmax,
      true,
      show_top_description_text);

  draw_group(
      canvas4,
      plot4,
      "Calibration runs combined",
      Form("Run 411 ADC + fixed-ToT calibration grid + endpoint runs; strict all-16-ToT/no-4088; %s sample; Gaussian range #mu #pm %.1f#sigma",
           large_mode.c_str(), fit_sigma_window),
      normalize,
      xmin,
      xmax,
      true,
      show_top_description_text);

  const std::string first_two_normalization_suffix =
      normalize_first_two_plots ? "" : "_unnormalized";

  const std::string stem1 = join_path(
      output_directory,
      "cluster_corrected_energy_summary_large_plus_adc1_" + large_mode +
          "_v3" + first_two_normalization_suffix);

  const std::string stem2 = join_path(
      output_directory,
      "cluster_corrected_energy_summary_small_without_adc1_" + small_mode +
          "_v3" + first_two_normalization_suffix);

  const std::string stem3 = join_path(
      output_directory,
      "cluster_corrected_energy_summary_intermediate_2p2_to_4p8_" + large_mode + "_v2");

  const std::string stem4 = join_path(
      output_directory,
      "cluster_corrected_energy_summary_calibration_runs_combined_" + large_mode);

  canvas1.SaveAs((stem1 + ".png").c_str());
  canvas1.SaveAs((stem1 + ".pdf").c_str());
  canvas2.SaveAs((stem2 + ".png").c_str());
  canvas2.SaveAs((stem2 + ".pdf").c_str());
  canvas3.SaveAs((stem3 + ".png").c_str());
  canvas3.SaveAs((stem3 + ".pdf").c_str());
  canvas4.SaveAs((stem4 + ".png").c_str());
  canvas4.SaveAs((stem4 + ".pdf").c_str());

  write_group_csv(stem1 + ".csv", "large_plus_adc1", large_mode, plot1);
  write_group_csv(stem2 + ".csv", "small_without_adc1", small_mode, plot2);
  write_group_csv(stem3 + ".csv", "intermediate_2p2_to_4p8", large_mode, plot3);
  write_group_csv(stem4 + ".csv", "calibration_runs_combined", large_mode, plot4);

  write_group_root(stem1 + ".root", canvas1, plot1);
  write_group_root(stem2 + ".root", canvas2, plot2);
  write_group_root(stem3 + ".root", canvas3, plot3);
  write_group_root(stem4 + ".root", canvas4, plot4);

  // ------------------------------------------------------------------------
  // Resolution summary plots
  // ------------------------------------------------------------------------

  TGraphErrors graph_plot1 =
      build_resolution_graph_from_group(plot1, kBlue + 1, 20, 1.20);

  TGraphErrors graph_plot2 =
      build_resolution_graph_from_group(plot2, kOrange + 7, 21, 1.15);

  TGraphErrors graph_plot3 =
      build_resolution_graph_from_group(plot3, kGreen + 2, 22, 1.20);

  TGraphErrors graph_plot6_calibration =
      build_resolution_graph_from_group(plot1, kBlue + 1, 20, 1.20);

  TGraphErrors graph_plot6_small =
      build_resolution_graph_from_group(plot2, kOrange + 7, 21, 1.15);

  TGraphErrors graph_plot7_hgcroc =
      build_resolution_graph_from_group(plot1, kBlue + 1, 20, 1.20);

  TGraphErrors graph_discrete = build_discrete_graph();

  const std::string stem5 = join_path(
      output_directory,
      "cluster_corrected_resolution_summary_three_sets");

  const std::string stem6 = join_path(
      output_directory,
      "cluster_corrected_resolution_summary_calibration_vs_small");

  const std::string stem7 = join_path(
      output_directory,
      "cluster_corrected_resolution_summary_hgcroc_vs_discrete");

  std::vector<std::pair<TGraphErrors*, std::string> > series5;
  series5.push_back(std::make_pair(&graph_plot1, "Plot 1 set"));
  series5.push_back(std::make_pair(&graph_plot2, "Plot 2 set"));
  series5.push_back(std::make_pair(&graph_plot3, "Plot 3 set"));

  std::vector<std::pair<TGraphErrors*, std::string> > series6;
  series6.push_back(std::make_pair(&graph_plot6_calibration, "Calibration runs"));
  series6.push_back(std::make_pair(&graph_plot6_small, "Smaller collimator"));

  std::vector<std::pair<TGraphErrors*, std::string> > series7;
  series7.push_back(std::make_pair(&graph_plot7_hgcroc, "HGCROC"));
  series7.push_back(std::make_pair(&graph_discrete, "Discrete"));

  draw_resolution_graph(
      stem5,
      "Resolution summary: three sets",
      series5,
      show_top_description_text);

  draw_resolution_graph(
      stem6,
      "Resolution summary: calibration runs vs smaller collimator",
      series6,
      show_top_description_text);

  draw_resolution_graph(
      stem7,
      "Resolution summary: HGCROC vs discrete",
      series7,
      show_top_description_text);

  print_results("Plot 1: large collimator plus Run 411", plot1);
  print_results("Plot 2: small collimator without Run 411", plot2);
  print_results("Plot 3: intermediate calibration-grid runs", plot3);
  print_results("Plot 4: combined calibration runs", plot4);

  std::cout
      << "\nCreated:\n"
      << "  " << stem1 << ".png/.pdf/.csv/.root\n"
      << "  " << stem2 << ".png/.pdf/.csv/.root\n"
      << "  " << stem3 << ".png/.pdf/.csv/.root\n"
      << "  " << stem4 << ".png/.pdf/.csv/.root\n"
      << "  " << stem5 << ".png/.pdf/.root\n"
      << "  " << stem6 << ".png/.pdf/.root\n"
      << "  " << stem7 << ".png/.pdf/.root\n";
}
