/**
 * @file export_regularized_tot_curves.C
 * @brief Export the final smooth ToT curves with or without calibration data.
 *
 * The dense high-energy analyzer stores a 4x4 canvas in
 * high_energy_tot_analysis.root.  This control-only macro clones its per-SiPM
 * density histograms and the green final calibration graphs into a readable
 * 4x4 PNG/PDF.  Passing draw_curve=false exports the data density alone.  No
 * calibration object is changed and the macro is not an additional fit.
 *
 * From the repository root:
 *   root -l -b -q 'macros/export_regularized_tot_curves.C()'
 * or provide explicit input/output-prefix/draw-curve arguments.
 */
#include <TCanvas.h>
#include <TFile.h>
#include <TGraph.h>
#include <TH2.h>
#include <TLegend.h>
#include <TList.h>
#include <TPad.h>
#include <TSystem.h>

#include <stdexcept>
#include <string>

void export_regularized_tot_curves(
    const char* input =
        "outputs/high_energy_tot_dense_regularized_eval/"
        "high_energy_tot_analysis.root",
    const char* output_prefix =
        "outputs/high_energy_tot_dense_regularized_eval/plots/"
        "regularized_tot_calibration_with_data",
    const bool draw_curve = true) {
  TFile file(input, "READ");
  if (file.IsZombie()) {
    throw std::runtime_error(std::string("cannot open ") + input);
  }
  TCanvas* source = nullptr;
  file.GetObject("eventwise_tot_calibration_curves", source);
  if (source == nullptr) {
    throw std::runtime_error("missing eventwise_tot_calibration_curves canvas");
  }

  TCanvas output(
      draw_curve ? "regularized_tot_calibration_with_data"
                 : "regularized_tot_calibration_data_only",
      draw_curve ? "Regularized dense ToT calibration with data"
                 : "Dense ToT calibration data", 1600, 1200);
  output.Divide(4, 4, 0.001, 0.001);
  for (int sipm = 0; sipm < 16; ++sipm) {
    TPad* source_pad = dynamic_cast<TPad*>(source->GetPad(sipm + 1));
    if (source_pad == nullptr) {
      throw std::runtime_error("missing source pad");
    }
    TH2* density = nullptr;
    TGraph* curve = nullptr;
    TIter next(source_pad->GetListOfPrimitives());
    while (TObject* object = next()) {
      if (density == nullptr && object->InheritsFrom(TH2::Class())) {
        density = dynamic_cast<TH2*>(object);
      }
      if (object->InheritsFrom(TGraph::Class())) {
        TGraph* candidate = dynamic_cast<TGraph*>(object);
        if (candidate != nullptr && candidate->GetLineColor() == kGreen + 2) {
          curve = candidate;
        }
      }
    }
    if (density == nullptr || (draw_curve && curve == nullptr)) {
      throw std::runtime_error("missing density or requested final curve");
    }
    output.cd(sipm + 1);
    TH2* density_copy = dynamic_cast<TH2*>(density->Clone());
    density_copy->SetDirectory(nullptr);
    density_copy->SetTitle(Form("Crystal 12, SiPM %d;ToT code;Target energy / SiPM [GeV]",
                                sipm));
    density_copy->SetStats(false);
    density_copy->Draw("colz");
    TGraph* curve_copy = nullptr;
    if (draw_curve) {
      curve_copy = dynamic_cast<TGraph*>(curve->Clone());
      curve_copy->SetLineColor(kGreen + 2);
      curve_copy->SetLineWidth(3);
      curve_copy->Draw("L same");
    }
    if (sipm == 0 && draw_curve) {
      TLegend* legend = new TLegend(0.13, 0.76, 0.63, 0.88);
      legend->AddEntry(density_copy, "Dense calibration events", "f");
      legend->AddEntry(curve_copy, "Final smooth calibration", "l");
      legend->Draw();
    }
  }
  output.SaveAs((std::string(output_prefix) + ".png").c_str());
  output.SaveAs((std::string(output_prefix) + ".pdf").c_str());
}
