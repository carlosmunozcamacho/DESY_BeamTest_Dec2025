// Compare two Run-411 aligned-energy reconstructions event by event.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <TCanvas.h>
#include <TError.h>
#include <TFile.h>
#include <TF1.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TLine.h>
#include <TStyle.h>
#include <TSystem.h>
#include <TTree.h>

namespace run411_window_comparison {

void comparison_error_handler(Int_t level, Bool_t abort,
                              const char* location, const char* message) {
  const std::string where = location == nullptr ? "" : location;
  if (where == "TList::Clear" || where == "THashList::Delete") return;
  DefaultErrorHandler(level, abort, location, message);
}

struct Summary {
  Long64_t total_entries = 0;
  Long64_t selected_entries = 0;
  int central_start = -1;
  int central_end = -1;
  int neighbor_start = -1;
  int neighbor_end = -1;
  double mean = std::numeric_limits<double>::quiet_NaN();
  double mean_error = std::numeric_limits<double>::quiet_NaN();
  double sigma = std::numeric_limits<double>::quiet_NaN();
  double sigma_error = std::numeric_limits<double>::quiet_NaN();
  double resolution = std::numeric_limits<double>::quiet_NaN();
  double resolution_error = std::numeric_limits<double>::quiet_NaN();
  double fit_low = std::numeric_limits<double>::quiet_NaN();
  double fit_high = std::numeric_limits<double>::quiet_NaN();
  double chi2 = std::numeric_limits<double>::quiet_NaN();
  int ndf = 0;
  int status = -1;
  int covariance = 0;
};

struct Reconstruction {
  std::unique_ptr<TFile> file;
  std::unique_ptr<TH1D> energy;
  Summary summary;
  std::vector<UInt_t> event_number;
  std::vector<double> event_energy;
};

void require_branch(TTree& tree, const char* name,
                    const std::string& path) {
  if (tree.GetBranch(name) == nullptr) {
    throw std::runtime_error(path + ": missing branch " + name);
  }
}

Reconstruction read_reconstruction(const std::string& path,
                                   const std::string& histogram_name) {
  Reconstruction result;
  result.file.reset(TFile::Open(path.c_str(), "READ"));
  if (!result.file || result.file->IsZombie()) {
    throw std::runtime_error("cannot open " + path);
  }

  TH1D* source_histogram = nullptr;
  result.file->GetObject("energy", source_histogram);
  if (source_histogram == nullptr) {
    throw std::runtime_error(path + ": missing energy histogram");
  }
  result.energy.reset(dynamic_cast<TH1D*>(source_histogram->Clone(
      histogram_name.c_str())));
  if (!result.energy) {
    throw std::runtime_error(path + ": cannot clone energy histogram");
  }
  result.energy->SetDirectory(nullptr);
  if (result.energy->GetListOfFunctions() != nullptr) {
    // ROOT 6.22 can share streamed fit-function pointers between a cloned
    // histogram and its input file.  The comparison draws an explicit
    // Gaussian from the summary, so detach these functions without deleting
    // the file-owned objects.
    result.energy->GetListOfFunctions()->Clear("nodelete");
  }

  TTree* summary = nullptr;
  result.file->GetObject("summary", summary);
  if (summary == nullptr || summary->GetEntries() != 1) {
    throw std::runtime_error(path + ": invalid summary tree");
  }
  for (const char* branch : {
           "total_entries", "selected_entries", "central_window_start",
           "central_window_end", "neighbor_window_start",
           "neighbor_window_end", "fitted_energy_mean",
           "fitted_energy_sigma", "energy_fit_low", "energy_fit_high",
           "energy_fit_chi2", "energy_fit_ndf", "energy_fit_status",
           "energy_fit_covariance_status", "resolution",
           "resolution_error"}) {
    require_branch(*summary, branch, path);
  }
  summary->SetBranchAddress("total_entries", &result.summary.total_entries);
  summary->SetBranchAddress("selected_entries",
                            &result.summary.selected_entries);
  summary->SetBranchAddress("central_window_start",
                            &result.summary.central_start);
  summary->SetBranchAddress("central_window_end", &result.summary.central_end);
  summary->SetBranchAddress("neighbor_window_start",
                            &result.summary.neighbor_start);
  summary->SetBranchAddress("neighbor_window_end",
                            &result.summary.neighbor_end);
  summary->SetBranchAddress("fitted_energy_mean", &result.summary.mean);
  summary->SetBranchAddress("fitted_energy_sigma", &result.summary.sigma);
  summary->SetBranchAddress("energy_fit_low", &result.summary.fit_low);
  summary->SetBranchAddress("energy_fit_high", &result.summary.fit_high);
  summary->SetBranchAddress("energy_fit_chi2", &result.summary.chi2);
  summary->SetBranchAddress("energy_fit_ndf", &result.summary.ndf);
  summary->SetBranchAddress("energy_fit_status", &result.summary.status);
  summary->SetBranchAddress("energy_fit_covariance_status",
                            &result.summary.covariance);
  summary->SetBranchAddress("resolution", &result.summary.resolution);
  summary->SetBranchAddress("resolution_error",
                            &result.summary.resolution_error);
  if (summary->GetBranch("fitted_energy_mean_error") != nullptr) {
    summary->SetBranchAddress("fitted_energy_mean_error",
                              &result.summary.mean_error);
  }
  if (summary->GetBranch("fitted_energy_sigma_error") != nullptr) {
    summary->SetBranchAddress("fitted_energy_sigma_error",
                              &result.summary.sigma_error);
  }
  summary->GetEntry(0);
  summary->ResetBranchAddresses();

  TTree* events = nullptr;
  result.file->GetObject("reconstructed_events", events);
  if (events == nullptr) {
    throw std::runtime_error(path + ": missing reconstructed_events tree");
  }
  require_branch(*events, "event_number", path);
  require_branch(*events, "energy_gev", path);
  UInt_t event_number = 0U;
  Double_t energy = 0.0;
  events->SetBranchAddress("event_number", &event_number);
  events->SetBranchAddress("energy_gev", &energy);
  result.event_number.reserve(static_cast<std::size_t>(events->GetEntries()));
  result.event_energy.reserve(static_cast<std::size_t>(events->GetEntries()));
  for (Long64_t entry = 0; entry < events->GetEntries(); ++entry) {
    events->GetEntry(entry);
    result.event_number.push_back(event_number);
    result.event_energy.push_back(energy);
  }
  events->ResetBranchAddresses();
  return result;
}

double quantile(std::vector<double> values, const double probability) {
  if (values.empty() || probability < 0.0 || probability > 1.0) {
    throw std::runtime_error("invalid quantile request");
  }
  std::sort(values.begin(), values.end());
  const double position = probability * (values.size() - 1U);
  const std::size_t low = static_cast<std::size_t>(std::floor(position));
  const std::size_t high = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - low;
  return values[low] * (1.0 - fraction) + values[high] * fraction;
}

void style_histogram(TH1D& histogram, const int color) {
  histogram.SetStats(false);
  histogram.SetLineColor(color);
  histogram.SetLineWidth(2);
}

void draw_fit_pad(TH1D& histogram, const Summary& summary,
                  const std::string& title, const int color) {
  style_histogram(histogram, color);
  histogram.SetTitle((title + ";Reconstructed energy [GeV];Events").c_str());
  histogram.Draw("HIST");
  TF1 gaussian((title + "_gaussian").c_str(), "gaus", summary.fit_low,
               summary.fit_high);
  gaussian.SetParameters(histogram.GetMaximum(), summary.mean, summary.sigma);
  gaussian.SetLineColor(kRed + 1);
  gaussian.SetLineWidth(2);
  gaussian.DrawCopy("SAME");
  TLatex label;
  label.SetNDC();
  label.SetTextSize(0.040);
  label.DrawLatex(0.15, 0.86,
                  Form("central [%d,%d], neighbors [%d,%d]",
                       summary.central_start, summary.central_end,
                       summary.neighbor_start, summary.neighbor_end));
  label.DrawLatex(0.15, 0.80,
                  Form("#mu = %.5f GeV, #sigma = %.5f GeV",
                       summary.mean, summary.sigma));
  label.DrawLatex(0.15, 0.74,
                  Form("#sigma/#mu = %.4f #pm %.4f%%",
                       100.0 * summary.resolution,
                       100.0 * summary.resolution_error));
  label.DrawLatex(0.15, 0.68,
                  Form("#chi^{2}/ndf = %.2f/%d", summary.chi2, summary.ndf));
}

void write_summary_csv(const std::string& path,
                       const Reconstruction& baseline,
                       const Reconstruction& short_window) {
  std::ofstream output(path.c_str());
  if (!output) throw std::runtime_error("cannot write " + path);
  output << "variant,central_window,neighbor_window,total_entries,"
            "selected_entries,fit_mean_gev,fit_sigma_gev,resolution,"
            "resolution_error,fit_low_gev,fit_high_gev,chi2,ndf,status,"
            "covariance_status,delta_resolution_percentage_points,"
            "relative_resolution_change\n";
  output << std::setprecision(12);
  const double delta = short_window.summary.resolution -
                       baseline.summary.resolution;
  const double relative = delta / baseline.summary.resolution;
  for (const auto& item :
       std::vector<std::pair<std::string, const Reconstruction*> >{
           {"baseline_dual_box", &baseline},
           {"all_s6_s9", &short_window}}) {
    const Summary& value = item.second->summary;
    output << item.first << ",\"[" << value.central_start << ','
           << value.central_end << "]\",\"[" << value.neighbor_start << ','
           << value.neighbor_end << "]\"," << value.total_entries << ','
           << value.selected_entries << ',' << value.mean << ',' << value.sigma
           << ',' << value.resolution << ',' << value.resolution_error << ','
           << value.fit_low << ',' << value.fit_high << ',' << value.chi2 << ','
           << value.ndf << ',' << value.status << ',' << value.covariance << ','
           << (item.first == "all_s6_s9" ? 100.0 * delta : 0.0) << ','
           << (item.first == "all_s6_s9" ? relative : 0.0) << '\n';
  }
}

}  // namespace run411_window_comparison

void compare_run411_window_reconstructions(
    const char* baseline_file,
    const char* short_window_file,
    const char* output_directory =
        "outputs/run411_all_s6_s9_comparison") {
  using namespace run411_window_comparison;
  if (baseline_file == nullptr || short_window_file == nullptr ||
      output_directory == nullptr) {
    throw std::runtime_error("input and output paths are required");
  }
  const std::string output = output_directory;
  SetErrorHandler(comparison_error_handler);
  gSystem->mkdir(output.c_str(), kTRUE);
  gStyle->SetOptStat(0);

  Reconstruction baseline =
      read_reconstruction(baseline_file, "baseline_energy");
  Reconstruction short_window =
      read_reconstruction(short_window_file, "all_s6_s9_energy");
  if (baseline.event_number != short_window.event_number) {
    throw std::runtime_error("the two reconstructions do not select identical events");
  }
  if (baseline.summary.central_start != 5 ||
      baseline.summary.central_end != 14 ||
      short_window.summary.central_start != 6 ||
      short_window.summary.central_end != 9 ||
      baseline.summary.neighbor_start != 6 ||
      baseline.summary.neighbor_end != 9 ||
      short_window.summary.neighbor_start != 6 ||
      short_window.summary.neighbor_end != 9) {
    throw std::runtime_error("unexpected integration-window metadata");
  }

  const std::size_t event_count = baseline.event_energy.size();
  std::vector<double> combined = baseline.event_energy;
  combined.insert(combined.end(), short_window.event_energy.begin(),
                  short_window.event_energy.end());
  const double energy_low = std::max(0.0, quantile(combined, 0.001) - 0.03);
  const double energy_high = quantile(combined, 0.999) + 0.03;
  std::vector<double> differences;
  differences.reserve(event_count);
  for (std::size_t index = 0U; index < event_count; ++index) {
    differences.push_back(short_window.event_energy[index] -
                          baseline.event_energy[index]);
  }
  double difference_low = quantile(differences, 0.001);
  double difference_high = quantile(differences, 0.999);
  const double difference_margin = 0.08 * (difference_high - difference_low);
  difference_low -= difference_margin;
  difference_high += difference_margin;

  TH2D correlation("paired_energy_correlation",
                   "Paired Run 411 energies;Baseline dual-box energy [GeV];"
                   "All-[6,9] energy [GeV]",
                   160, energy_low, energy_high, 160, energy_low, energy_high);
  TH1D difference("paired_energy_difference",
                  "Paired energy difference;E_{all [6,9]}-E_{baseline} [GeV];Events",
                  160, difference_low, difference_high);
  for (std::size_t index = 0U; index < event_count; ++index) {
    correlation.Fill(baseline.event_energy[index],
                     short_window.event_energy[index]);
    difference.Fill(differences[index]);
  }

  const std::string pdf = output + "/run411_window_comparison_report.pdf";
  TCanvas fit_canvas("fit_canvas", "Run 411 energy fits", 1800, 760);
  fit_canvas.Divide(2, 1);
  fit_canvas.cd(1);
  draw_fit_pad(*baseline.energy, baseline.summary, "Baseline dual-box", kBlack);
  fit_canvas.cd(2);
  draw_fit_pad(*short_window.energy, short_window.summary,
               "All 3x3 crystals [6,9]", kBlue + 1);
  fit_canvas.SaveAs((output + "/energy_fits.png").c_str());
  fit_canvas.Print((pdf + "(").c_str());

  std::unique_ptr<TH1D> baseline_normalized(dynamic_cast<TH1D*>(
      baseline.energy->Clone("baseline_energy_normalized")));
  std::unique_ptr<TH1D> short_normalized(dynamic_cast<TH1D*>(
      short_window.energy->Clone("all_s6_s9_energy_normalized")));
  baseline_normalized->SetDirectory(nullptr);
  short_normalized->SetDirectory(nullptr);
  baseline_normalized->Scale(1.0 / baseline_normalized->Integral());
  short_normalized->Scale(1.0 / short_normalized->Integral());
  style_histogram(*baseline_normalized, kBlack);
  style_histogram(*short_normalized, kBlue + 1);
  baseline_normalized->SetTitle(
      "Run 411 integration-window comparison;Reconstructed energy [GeV];"
      "Normalized events / bin");
  baseline_normalized->SetMaximum(
      1.18 * std::max(baseline_normalized->GetMaximum(),
                      short_normalized->GetMaximum()));
  TCanvas overlay_canvas("overlay_canvas", "Energy overlay", 1200, 760);
  baseline_normalized->Draw("HIST");
  short_normalized->Draw("HIST SAME");
  TLegend legend(0.13, 0.72, 0.58, 0.88);
  legend.SetBorderSize(0);
  legend.AddEntry(baseline_normalized.get(),
                  Form("baseline [5,14]/[6,9]: %.4f #pm %.4f%%",
                       100.0 * baseline.summary.resolution,
                       100.0 * baseline.summary.resolution_error),
                  "l");
  legend.AddEntry(short_normalized.get(),
                  Form("all [6,9]: %.4f #pm %.4f%%",
                       100.0 * short_window.summary.resolution,
                       100.0 * short_window.summary.resolution_error),
                  "l");
  legend.Draw();
  TLatex comparison_label;
  comparison_label.SetNDC();
  comparison_label.SetTextSize(0.035);
  comparison_label.DrawLatex(
      0.60, 0.84,
      Form("#Delta(#sigma/#mu) = %+.4f pp",
           100.0 * (short_window.summary.resolution -
                     baseline.summary.resolution)));
  comparison_label.DrawLatex(
      0.60, 0.78,
      Form("relative change = %+.2f%%",
           100.0 * (short_window.summary.resolution -
                     baseline.summary.resolution) /
               baseline.summary.resolution));
  overlay_canvas.SaveAs((output + "/energy_overlay.png").c_str());
  overlay_canvas.Print(pdf.c_str());

  TCanvas paired_canvas("paired_canvas", "Paired event comparison", 1800, 760);
  paired_canvas.Divide(2, 1);
  paired_canvas.cd(1);
  gPad->SetLogz();
  correlation.SetStats(false);
  correlation.Draw("COLZ");
  TLine diagonal(energy_low, energy_low, energy_high, energy_high);
  diagonal.SetLineColor(kRed + 1);
  diagonal.SetLineStyle(2);
  diagonal.SetLineWidth(2);
  diagonal.Draw("SAME");
  paired_canvas.cd(2);
  difference.SetStats(false);
  difference.Draw("HIST");
  TLine zero(0.0, 0.0, 0.0, 1.05 * difference.GetMaximum());
  zero.SetLineStyle(2);
  zero.SetLineWidth(2);
  zero.Draw("SAME");
  paired_canvas.SaveAs((output + "/paired_energy_comparison.png").c_str());
  paired_canvas.Print((pdf + ")").c_str());

  write_summary_csv(output + "/resolution_comparison.csv", baseline,
                    short_window);
  std::ofstream events(output + "/paired_event_energies.csv");
  if (!events) throw std::runtime_error("cannot write paired event CSV");
  events << "event_number,baseline_energy_gev,all_s6_s9_energy_gev,difference_gev\n";
  events << std::setprecision(12);
  for (std::size_t index = 0U; index < event_count; ++index) {
    events << baseline.event_number[index] << ',' << baseline.event_energy[index]
           << ',' << short_window.event_energy[index] << ','
           << differences[index] << '\n';
  }

  TFile root_output((output + "/run411_window_comparison.root").c_str(),
                    "RECREATE");
  baseline.energy->Write("baseline_energy");
  short_window.energy->Write("all_s6_s9_energy");
  baseline_normalized->Write();
  short_normalized->Write();
  correlation.Write();
  difference.Write();
  fit_canvas.Write();
  overlay_canvas.Write();
  paired_canvas.Write();
  root_output.Close();

  std::ofstream summary(output + "/summary.txt");
  summary << std::setprecision(10)
          << "Run 411 integration-window comparison\n"
          << "paired quality-selected events: " << event_count << "\n"
          << "baseline: central [5,14], neighbors [6,9], resolution = "
          << 100.0 * baseline.summary.resolution << " +/- "
          << 100.0 * baseline.summary.resolution_error << "%\n"
          << "all-short: central [6,9], neighbors [6,9], resolution = "
          << 100.0 * short_window.summary.resolution << " +/- "
          << 100.0 * short_window.summary.resolution_error << "%\n"
          << "delta all-short minus baseline = "
          << 100.0 * (short_window.summary.resolution -
                       baseline.summary.resolution)
          << " percentage points\n"
          << "relative resolution change = "
          << 100.0 * (short_window.summary.resolution -
                       baseline.summary.resolution) /
                 baseline.summary.resolution
          << "%\n";

  std::cout << std::setprecision(6)
            << "Baseline resolution: "
            << 100.0 * baseline.summary.resolution << " +/- "
            << 100.0 * baseline.summary.resolution_error << "%\n"
            << "All-[6,9] resolution: "
            << 100.0 * short_window.summary.resolution << " +/- "
            << 100.0 * short_window.summary.resolution_error << "%\n"
            << "Delta: "
            << 100.0 * (short_window.summary.resolution -
                         baseline.summary.resolution)
            << " percentage points\n"
            << "Outputs: " << output << std::endl;
}
