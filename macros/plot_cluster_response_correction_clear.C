/*
 * Read-only visualization of the frozen December cluster-response correction.
 *
 * Pipeline role and baseline/validation meaning
 * ---------------------------------------------
 * This control plot follows the frozen cluster-response builder.  It never
 * reads events, refits anchors, or modifies the calibration.  The upper panel
 * displays 100*[F(E_local)/E_local-1] for the existing mapping; the lower
 * panel displays the builder's strict-training closure bias.  That lower panel
 * is a baseline closure diagnostic, not held-out validation; independent
 * validation is provided by the energy-summary macros.  The beam-energy cut
 * is display-only and normally set to 1.8 GeV to omit the pathological low-
 * energy anchors from the supported view.
 *
 * Input and displayed selection
 * -----------------------------
 * Input:
 *   outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/
 *     cluster_response_calibration.root
 * Required objects are cluster_response_curve, cluster_response_nodes, and
 * corrected_cluster_bias.  Finite node/bias pairs with beam energy at or
 * above minimum_beam_energy_gev are retained, and the curve is clipped to the
 * corresponding node-input range.  No event-level selection occurs here.
 *
 * Exact invocation, outputs, and dependencies
 * -------------------------------------------
 * From the release root:
 *   root -l -b -q \
 *     'macros/plot_cluster_response_correction_clear.C(".",1.8,0.5)'
 * It writes cluster_response_correction_clear.{png,pdf,root} under
 * cluster_response_v2/clear_response_figure/.  ROOT macros have no --help;
 * the signature below defines project directory, minimum displayed beam
 * energy, and minimum closure-bias half-range.  Requires ROOT Core, RIO, Graf,
 * Gpad, and Hist support plus the C++ standard library.
 */

#include <TCanvas.h>
#include <TFile.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TLegend.h>
#include <TLine.h>
#include <TLatex.h>
#include <TPad.h>
#include <TStyle.h>
#include <TSystem.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace clear_cluster_response {

std::string join_path(const std::string& base,
                      const std::string& child) {
  if (child.empty()) {
    return base;
  }
  if (child[0] == '/') {
    return child;
  }
  if (base.empty() || base == ".") {
    return child;
  }
  if (base[base.size() - 1] == '/') {
    return base + child;
  }
  return base + "/" + child;
}

bool file_exists(const std::string& path) {
  return gSystem->AccessPathName(path.c_str()) == kFALSE;
}

void configure_pad(TPad& pad,
                   const double top_margin,
                   const double bottom_margin) {
  pad.SetLeftMargin(0.12);
  pad.SetRightMargin(0.035);
  pad.SetTopMargin(top_margin);
  pad.SetBottomMargin(bottom_margin);
  pad.SetTicks(1, 1);
  pad.SetGridx();
  pad.SetGridy();
}

struct SelectedPoint {
  double beam_energy;
  double node_input;
  double node_output;
  double closure_bias;
  double closure_bias_error;
};

}  // namespace clear_cluster_response

void plot_cluster_response_correction_clear(
    const char* project_directory = ".",
    const double minimum_beam_energy_gev = 2.0,
    const double minimum_bias_half_range_percent = 0.5) {

  using namespace clear_cluster_response;

  if (project_directory == nullptr) {
    throw std::invalid_argument("project_directory is null");
  }

  if (!(minimum_beam_energy_gev > 0.0) ||
      !std::isfinite(minimum_beam_energy_gev)) {
    throw std::invalid_argument(
        "minimum_beam_energy_gev must be finite and positive");
  }

  if (!(minimum_bias_half_range_percent > 0.0) ||
      !std::isfinite(minimum_bias_half_range_percent)) {
    throw std::invalid_argument(
        "minimum_bias_half_range_percent must be finite and positive");
  }

  const std::string project = project_directory;

  const std::string input_path = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/"
      "cluster_response_v2/cluster_response_calibration.root");

  const std::string output_directory = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/"
      "cluster_response_v2/clear_response_figure");

  const std::string output_png = join_path(
      output_directory,
      "cluster_response_correction_clear.png");

  const std::string output_pdf = join_path(
      output_directory,
      "cluster_response_correction_clear.pdf");

  const std::string output_root = join_path(
      output_directory,
      "cluster_response_correction_clear.root");

  if (!file_exists(input_path)) {
    throw std::runtime_error(
        "cannot find cluster-response calibration:\n  " +
        input_path);
  }

  gSystem->mkdir(output_directory.c_str(), kTRUE);

  std::unique_ptr<TFile> input(TFile::Open(input_path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open " + input_path);
  }

  TGraph* source_curve = nullptr;
  TGraph* source_nodes = nullptr;
  TGraphErrors* source_bias = nullptr;

  input->GetObject("cluster_response_curve", source_curve);
  input->GetObject("cluster_response_nodes", source_nodes);
  input->GetObject("corrected_cluster_bias", source_bias);

  if (source_curve == nullptr) {
    throw std::runtime_error(
        "missing TGraph cluster_response_curve");
  }
  if (source_nodes == nullptr) {
    throw std::runtime_error(
        "missing TGraph cluster_response_nodes");
  }
  if (source_bias == nullptr) {
    throw std::runtime_error(
        "missing TGraphErrors corrected_cluster_bias");
  }

  if (source_nodes->GetN() != source_bias->GetN()) {
    throw std::runtime_error(
        "cluster nodes and closure-bias graph have different sizes");
  }

  std::vector<SelectedPoint> selected;

  for (int point = 0; point < source_bias->GetN(); ++point) {
    double beam_energy = 0.0;
    double closure_bias = 0.0;
    source_bias->GetPoint(point, beam_energy, closure_bias);

    double node_input = 0.0;
    double node_output = 0.0;
    source_nodes->GetPoint(point, node_input, node_output);

    if (!std::isfinite(beam_energy) ||
        !std::isfinite(closure_bias) ||
        !std::isfinite(node_input) ||
        !std::isfinite(node_output)) {
      continue;
    }

    if (beam_energy + 1.0e-12 < minimum_beam_energy_gev) {
      continue;
    }

    SelectedPoint retained;
    retained.beam_energy = beam_energy;
    retained.node_input = node_input;
    retained.node_output = node_output;
    retained.closure_bias = closure_bias;
    retained.closure_bias_error = source_bias->GetErrorY(point);

    selected.push_back(retained);
  }

  if (selected.size() < 2U) {
    throw std::runtime_error(
        "fewer than two valid points remain above the energy threshold");
  }

  std::sort(
      selected.begin(),
      selected.end(),
      [](const SelectedPoint& first,
         const SelectedPoint& second) {
        return first.beam_energy < second.beam_energy;
      });

  double input_min =
      std::numeric_limits<double>::infinity();
  double input_max =
      -std::numeric_limits<double>::infinity();

  double beam_min =
      std::numeric_limits<double>::infinity();
  double beam_max =
      -std::numeric_limits<double>::infinity();

  for (std::size_t point = 0; point < selected.size(); ++point) {
    input_min = std::min(input_min, selected[point].node_input);
    input_max = std::max(input_max, selected[point].node_input);
    beam_min = std::min(beam_min, selected[point].beam_energy);
    beam_max = std::max(beam_max, selected[point].beam_energy);
  }

  // ------------------------------------------------------------------
  // Upper panel: relative size of the applied cluster correction
  // ------------------------------------------------------------------

  TGraph relative_curve;
  relative_curve.SetName("relative_cluster_response_correction");
  relative_curve.SetTitle(
      ";Input cluster energy E_{local} [GeV];"
      "Applied correction 100[F(E_{local})/E_{local}-1] [%]");

  double maximum_relative_correction = 0.0;
  int retained_curve_points = 0;

  for (int point = 0; point < source_curve->GetN(); ++point) {
    double input_energy = 0.0;
    double corrected_energy = 0.0;

    source_curve->GetPoint(
        point, input_energy, corrected_energy);

    if (!std::isfinite(input_energy) ||
        !std::isfinite(corrected_energy) ||
        !(input_energy > 0.0)) {
      continue;
    }

    if (input_energy < input_min ||
        input_energy > input_max) {
      continue;
    }

    const double relative_correction =
        100.0 *
        (corrected_energy / input_energy - 1.0);

    relative_curve.SetPoint(
        retained_curve_points,
        input_energy,
        relative_correction);

    ++retained_curve_points;

    maximum_relative_correction =
        std::max(maximum_relative_correction,
                 std::fabs(relative_correction));
  }

  if (retained_curve_points < 2) {
    throw std::runtime_error(
        "no correction-curve points remain in the displayed range");
  }

  TGraph anchor_corrections(
      static_cast<int>(selected.size()));

  anchor_corrections.SetName(
      "displayed_cluster_response_anchor_corrections");

  for (std::size_t point = 0; point < selected.size(); ++point) {
    const double relative_correction =
        100.0 *
        (selected[point].node_output /
             selected[point].node_input -
         1.0);

    anchor_corrections.SetPoint(
        static_cast<int>(point),
        selected[point].node_input,
        relative_correction);

    maximum_relative_correction =
        std::max(maximum_relative_correction,
                 std::fabs(relative_correction));
  }

  const double upper_half_range =
      std::max(0.10,
               1.20 * maximum_relative_correction);

  // ------------------------------------------------------------------
  // Lower panel: final closure bias
  // ------------------------------------------------------------------

  TGraphErrors closure_bias(
      static_cast<int>(selected.size()));

  closure_bias.SetName("displayed_final_training_closure");
  closure_bias.SetTitle(
      ";Beam energy [GeV];"
      "Final training peak bias "
      "100[#mu_{corr}/E_{beam}-1] [%]");

  double maximum_closure_extent = 0.0;

  for (std::size_t point = 0; point < selected.size(); ++point) {
    closure_bias.SetPoint(
        static_cast<int>(point),
        selected[point].beam_energy,
        selected[point].closure_bias);

    closure_bias.SetPointError(
        static_cast<int>(point),
        0.0,
        selected[point].closure_bias_error);

    maximum_closure_extent = std::max(
        maximum_closure_extent,
        std::fabs(selected[point].closure_bias) +
            selected[point].closure_bias_error);
  }

  // The range remains narrow but automatically expands to avoid clipping.
  const double lower_half_range =
      std::max(minimum_bias_half_range_percent,
               1.25 * maximum_closure_extent);

  // ------------------------------------------------------------------
  // Draw
  // ------------------------------------------------------------------

  gStyle->SetOptStat(0);
  gStyle->SetOptFit(0);
  gStyle->SetTitleFontSize(0.045);

  TCanvas canvas(
      "cluster_response_correction_clear_canvas",
      "Clear cluster-response correction",
      1500,
      1200);

  TPad upper_pad(
      "cluster_response_upper_pad",
      "",
      0.0,
      0.46,
      1.0,
      1.0);

  TPad lower_pad(
      "cluster_response_lower_pad",
      "",
      0.0,
      0.0,
      1.0,
      0.46);

  configure_pad(upper_pad, 0.10, 0.14);
  configure_pad(lower_pad, 0.08, 0.18);

  upper_pad.Draw();
  lower_pad.Draw();

  // Upper panel
  upper_pad.cd();

  relative_curve.SetLineColor(kBlue + 1);
  relative_curve.SetLineWidth(3);
  relative_curve.SetMinimum(-upper_half_range);
  relative_curve.SetMaximum(+upper_half_range);
  relative_curve.Draw("AL");

  relative_curve.GetXaxis()->SetLimits(input_min, input_max);
  relative_curve.GetXaxis()->SetTitleSize(0.050);
  relative_curve.GetXaxis()->SetLabelSize(0.042);
  relative_curve.GetYaxis()->SetTitleSize(0.050);
  relative_curve.GetYaxis()->SetLabelSize(0.042);
  relative_curve.GetYaxis()->SetTitleOffset(1.05);

  TLine upper_zero(input_min, 0.0, input_max, 0.0);
  upper_zero.SetLineStyle(2);
  upper_zero.SetLineColor(kGray + 2);
  upper_zero.SetLineWidth(2);
  upper_zero.Draw("SAME");

  anchor_corrections.SetMarkerStyle(20);
  anchor_corrections.SetMarkerSize(1.0);
  anchor_corrections.SetMarkerColor(kRed + 1);
  anchor_corrections.SetLineColor(kRed + 1);
  anchor_corrections.Draw("P SAME");

  TLegend upper_legend(0.15, 0.71, 0.56, 0.88);
  upper_legend.SetBorderSize(0);
  upper_legend.SetFillStyle(0);
  upper_legend.AddEntry(
      &relative_curve,
      "Frozen cluster correction",
      "l");
  upper_legend.AddEntry(
      &anchor_corrections,
      "Displayed calibration anchors",
      "p");
  upper_legend.AddEntry(
      &upper_zero,
      "No correction",
      "l");
  upper_legend.Draw();

  TLatex upper_note;
  upper_note.SetNDC(kTRUE);
  upper_note.SetTextAlign(31);
  upper_note.SetTextSize(0.033);
  upper_note.DrawLatex(
      0.96,
      0.86,
      Form("Displayed region: E_{beam} #geq %.1f GeV",
           minimum_beam_energy_gev));
  upper_note.DrawLatex(
      0.96,
      0.81,
      "Existing frozen mapping; no refit");

  // Lower panel
  lower_pad.cd();

  closure_bias.SetMarkerStyle(20);
  closure_bias.SetMarkerSize(1.1);
  closure_bias.SetMarkerColor(kBlue + 1);
  closure_bias.SetLineColor(kBlue + 1);
  closure_bias.SetLineWidth(2);
  closure_bias.SetMinimum(-lower_half_range);
  closure_bias.SetMaximum(+lower_half_range);
  closure_bias.Draw("AP");

  const double beam_padding =
      std::max(0.05, 0.025 * (beam_max - beam_min));

  closure_bias.GetXaxis()->SetLimits(
      beam_min - beam_padding,
      beam_max + beam_padding);

  closure_bias.GetXaxis()->SetTitleSize(0.058);
  closure_bias.GetXaxis()->SetLabelSize(0.048);
  closure_bias.GetYaxis()->SetTitleSize(0.058);
  closure_bias.GetYaxis()->SetLabelSize(0.048);
  closure_bias.GetYaxis()->SetTitleOffset(0.92);

  TLine lower_zero(
      beam_min - beam_padding,
      0.0,
      beam_max + beam_padding,
      0.0);

  lower_zero.SetLineStyle(2);
  lower_zero.SetLineColor(kGray + 2);
  lower_zero.SetLineWidth(2);
  lower_zero.Draw("SAME");

  TLatex lower_note;
  lower_note.SetNDC(kTRUE);
  lower_note.SetTextAlign(13);
  lower_note.SetTextSize(0.036);
  lower_note.DrawLatex(
      0.15,
      0.88,
      Form("Strict-training closure; %lu runs shown",
           static_cast<unsigned long>(selected.size())));

  lower_note.SetTextSize(0.030);
  lower_note.DrawLatex(
      0.15,
      0.82,
      Form("Runs below %.1f GeV omitted from this display",
           minimum_beam_energy_gev));

  canvas.cd();

  canvas.SaveAs(output_png.c_str());
  canvas.SaveAs(output_pdf.c_str());

  TFile root_output(output_root.c_str(), "RECREATE");
  if (root_output.IsZombie()) {
    throw std::runtime_error(
        "cannot create output ROOT file " + output_root);
  }

  relative_curve.Write();
  anchor_corrections.Write();
  closure_bias.Write();
  canvas.Write();
  root_output.Close();

  std::cout
      << "\nCreated clearer cluster-response figure:\n"
      << "  " << output_png << '\n'
      << "  " << output_pdf << '\n'
      << "  " << output_root << "\n\n"
      << "The frozen cluster calibration was read but not modified.\n"
      << "Displayed threshold: "
      << minimum_beam_energy_gev << " GeV\n"
      << "Upper-panel range: +/-"
      << upper_half_range << "%\n"
      << "Lower-panel range: +/-"
      << lower_half_range << "%\n";
}
