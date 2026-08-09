/*
 * Non-destructive extension of the December collimator summary figures.
 *
 * Pipeline role and baseline/validation boundary
 * ----------------------------------------------
 * Run this after the original seven-plot suite and the final fixed-run
 * workflow.  It adds Runs 316, 997, 998, and 412 to collimator comparisons
 * without writing to the canonical cluster_response_v2/plots baseline.  The
 * wrapper hashes selected baseline PNGs before and after generation; all new
 * products go to cluster_response_v2/plots_with_new_collimator_runs/.
 * Original large-collimator Runs 317--338 use their held-out validation half;
 * original small-collimator Runs 558--562 and all four new runs are external
 * all-event samples.  Run 411 remains the independent all-event ADC baseline.
 *
 * Inputs and event selection
 * --------------------------
 * Inputs are the original dense-evaluation high_energy_tot_analysis.root, the
 * final-fixed-run hybrid_analysis/high_energy_tot_analysis.root, the Run 411
 * recommended_3x3_energy.root ADC reference, and the frozen
 * cluster_response_calibration.csv.  Every hybrid event requires rejection==0,
 * eventwise_valid, no code 4088, and finite energy_local_gev.  Runs 316/411
 * are ADC-only; Runs 317--319 and 997 keep inclusive channelwise energy without
 * the cluster PCHIP; Runs 320--338, 558--562, 998, and 412 additionally require
 * all 16 central ToTs and receive the frozen PCHIP.  This enforces the roughly
 * 1.8 GeV lower support boundary rather than extrapolating the bad anchors.
 *
 * Exact command, help, outputs, and dependencies
 * ----------------------------------------------
 * From the release root:
 *   ./run_updated_collimator_summary_plots.sh
 * which invokes:
 *   root -l -b -q \
 *     'macros/make_updated_collimator_summary_plots.C(".",1.5,520,0.0,6.0)'
 * The wrapper accepts no options and has no --help flag; the macro signature
 * below is the positional-argument reference.  Four stems are produced as
 * PNG/PDF/ROOT/CSV: the small-collimator energy overlay, large-vs-small
 * resolution summary, all-large-vs-small summary, and HGCROC-vs-discrete
 * summary.  Requires ROOT and includes
 * make_cluster_corrected_energy_summary_seven_plots_v2.C, which transitively
 * includes make_cluster_corrected_energy_summary_two_pads_v4.C.
 */

#include "make_cluster_corrected_energy_summary_seven_plots_v2.C"

#include <TError.h>

#include <map>
#include <set>

namespace updated_collimator_figures {

using cluster_corrected_summary_seven_plots::PlotGroup;
using cluster_corrected_summary_seven_plots::build_discrete_graph;
using cluster_corrected_summary_seven_plots::build_resolution_graph_from_group;
using cluster_corrected_summary_seven_plots::draw_group;
using cluster_corrected_summary_seven_plots::draw_resolution_graph;
using cluster_corrected_summary_seven_plots::fit_and_normalize;
using cluster_corrected_summary_seven_plots::initialize_histograms;
using cluster_corrected_summary_seven_plots::write_group_root;
using cluster_corrected_summary_two_pads::MonotoneCubic;
using cluster_corrected_summary_two_pads::RunSpec;
using cluster_corrected_summary_two_pads::file_exists;
using cluster_corrected_summary_two_pads::fill_adc_histogram;
using cluster_corrected_summary_two_pads::join_path;
using cluster_corrected_summary_two_pads::load_calibration;

std::map<int, std::size_t> index_by_run(const PlotGroup& group) {
  std::map<int, std::size_t> result;
  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    result[group.runs[index].run] = index;
  }
  return result;
}

void fill_if_present(PlotGroup& group,
                     const std::map<int, std::size_t>& index,
                     const int run,
                     const double energy) {
  const std::map<int, std::size_t>::const_iterator found = index.find(run);
  if (found != index.end()) group.histograms[found->second]->Fill(energy);
}

void require_hybrid_branches(TTree& tree, const bool need_multiplicity) {
  const char* common[] = {
      "run", "training", "rejection", "eventwise_valid",
      "all_central_tot", "capped_tot_channels", "energy_local_gev"};
  for (std::size_t index = 0U;
       index < sizeof(common) / sizeof(common[0]); ++index) {
    if (tree.GetBranch(common[index]) == nullptr) {
      throw std::runtime_error(std::string("hybrid_events is missing ") +
                               common[index]);
    }
  }
  if (need_multiplicity && tree.GetBranch("central_tot_channels") == nullptr) {
    throw std::runtime_error(
        "hybrid_events is missing central_tot_channels");
  }
}

void fill_original_runs(const std::string& path,
                        const MonotoneCubic& cluster_response,
                        PlotGroup& small_overlay,
                        PlotGroup& large_summary,
                        PlotGroup& large_all_summary,
                        PlotGroup& small_summary) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open " + path);
  }
  TTree* tree = nullptr;
  input->GetObject("hybrid_events", tree);
  if (tree == nullptr) throw std::runtime_error(path + ": missing hybrid_events");
  require_hybrid_branches(*tree, true);

  const std::map<int, std::size_t> overlay_index = index_by_run(small_overlay);
  const std::map<int, std::size_t> large_index = index_by_run(large_summary);
  const std::map<int, std::size_t> large_all_index =
      index_by_run(large_all_summary);
  const std::map<int, std::size_t> small_index = index_by_run(small_summary);

  Int_t run = 0;
  Int_t rejection = -1;
  Int_t capped = 0;
  Int_t central_tot = 0;
  Bool_t training = kFALSE;
  Bool_t eventwise_valid = kFALSE;
  Bool_t all_central_tot = kFALSE;
  Double_t local_energy = 0.0;
  tree->SetBranchAddress("run", &run);
  tree->SetBranchAddress("training", &training);
  tree->SetBranchAddress("rejection", &rejection);
  tree->SetBranchAddress("eventwise_valid", &eventwise_valid);
  tree->SetBranchAddress("all_central_tot", &all_central_tot);
  tree->SetBranchAddress("capped_tot_channels", &capped);
  tree->SetBranchAddress("central_tot_channels", &central_tot);
  tree->SetBranchAddress("energy_local_gev", &local_energy);

  const std::set<int> large_runs{321, 326, 331, 336};
  const std::set<int> small_runs{558, 559, 560, 561, 562};
  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    tree->GetEntry(entry);
    if (rejection != 0 || !eventwise_valid || capped != 0 ||
        !std::isfinite(local_energy)) {
      continue;
    }

    // Below 1.8 GeV the event-level cluster PCHIP has pathological anchors.
    // Retain the channelwise hybrid energy and the complete ToT multiplicity.
    if (run >= 317 && run <= 319 && !training) {
      fill_if_present(large_all_summary, large_all_index, run, local_energy);
    }

    if (run >= 320 && run <= 338 && !training && all_central_tot) {
      const double energy = cluster_response.evaluate(local_energy);
      fill_if_present(large_all_summary, large_all_index, run, energy);
      if (large_runs.count(run) != 0U) {
        fill_if_present(large_summary, large_index, run, energy);
      }
    }

    if (small_runs.count(run) != 0U && all_central_tot) {
      const double energy = cluster_response.evaluate(local_energy);
      fill_if_present(small_overlay, overlay_index, run, energy);
      fill_if_present(small_summary, small_index, run, energy);
    }
  }
  tree->ResetBranchAddresses();
}

void fill_new_runs(const std::string& path,
                   const MonotoneCubic& cluster_response,
                   PlotGroup& small_overlay,
                   PlotGroup& large_summary,
                   PlotGroup& large_all_summary,
                   PlotGroup& small_summary) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open " + path);
  }
  TTree* tree = nullptr;
  input->GetObject("hybrid_events", tree);
  if (tree == nullptr) throw std::runtime_error(path + ": missing hybrid_events");
  require_hybrid_branches(*tree, true);

  const std::map<int, std::size_t> overlay_index = index_by_run(small_overlay);
  const std::map<int, std::size_t> large_index = index_by_run(large_summary);
  const std::map<int, std::size_t> large_all_index =
      index_by_run(large_all_summary);
  const std::map<int, std::size_t> small_index = index_by_run(small_summary);

  Int_t run = 0;
  Int_t rejection = -1;
  Int_t capped = 0;
  Int_t central_tot = 0;
  Bool_t training = kFALSE;
  Bool_t eventwise_valid = kFALSE;
  Bool_t all_central_tot = kFALSE;
  Double_t local_energy = 0.0;
  tree->SetBranchAddress("run", &run);
  tree->SetBranchAddress("training", &training);
  tree->SetBranchAddress("rejection", &rejection);
  tree->SetBranchAddress("eventwise_valid", &eventwise_valid);
  tree->SetBranchAddress("all_central_tot", &all_central_tot);
  tree->SetBranchAddress("capped_tot_channels", &capped);
  tree->SetBranchAddress("central_tot_channels", &central_tot);
  tree->SetBranchAddress("energy_local_gev", &local_energy);

  for (Long64_t entry = 0; entry < tree->GetEntries(); ++entry) {
    tree->GetEntry(entry);
    if (rejection != 0 || !eventwise_valid || capped != 0 ||
        !std::isfinite(local_energy)) {
      continue;
    }

    if (run == 316 && central_tot == 0) {
      fill_if_present(large_summary, large_index, run, local_energy);
      fill_if_present(large_all_summary, large_all_index, run, local_energy);
      continue;
    }
    if (run == 997) {
      // This is an inclusive channelwise ADC/ToT reconstruction.  The frozen
      // event-level PCHIP is deliberately not extrapolated below 1.8 GeV.
      fill_if_present(small_overlay, overlay_index, run, local_energy);
      fill_if_present(small_summary, small_index, run, local_energy);
      continue;
    }
    if ((run == 998 || run == 412) && all_central_tot) {
      const double energy = cluster_response.evaluate(local_energy);
      fill_if_present(small_overlay, overlay_index, run, energy);
      fill_if_present(small_summary, small_index, run, energy);
    }
  }
  tree->ResetBranchAddresses();
}

std::string selection_for_run(const int run) {
  if (run == 316 || run == 411) return "adc_only_all";
  if (run == 997) return "inclusive_hybrid_all_no4088";
  if (run >= 317 && run <= 319) {
    return "inclusive_hybrid_no4088_validation";
  }
  if (run == 998 || run == 412 || run >= 558) {
    return "all16_tot_no4088_all";
  }
  return "all16_tot_no4088_validation";
}

bool cluster_response_for_run(const int run) {
  return run != 316 && run != 411 && run != 997 &&
         !(run >= 317 && run <= 319);
}

void write_fit_rows(std::ofstream& output,
                    const std::string& series,
                    const PlotGroup& group) {
  for (std::size_t index = 0U; index < group.runs.size(); ++index) {
    const RunSpec& run = group.runs[index];
    const cluster_corrected_summary_two_pads::FitResult& fit =
        group.fits[index];
    output << series << ',' << run.run << ',' << run.energy << ','
           << selection_for_run(run.run) << ','
           << cluster_response_for_run(run.run) << ','
           << group.histograms[index]->GetEntries() << ',' << fit.valid << ','
           << fit.mean << ',' << fit.mean_error << ',' << fit.sigma << ','
           << fit.sigma_error << ',' << fit.bias << ',' << fit.resolution
           << ',' << fit.resolution_error << ',' << fit.low << ','
           << fit.high << '\n';
  }
}

void write_fit_csv(const std::string& path,
                   const std::vector<std::pair<std::string,
                                               const PlotGroup*> >& groups) {
  std::ofstream output(path.c_str());
  if (!output) throw std::runtime_error("cannot create " + path);
  output << "series,run,beam_energy_gev,selection,cluster_response_v2,entries,"
            "fit_valid,fit_mean_gev,fit_mean_error_gev,fit_sigma_gev,"
            "fit_sigma_error_gev,response_bias,resolution,resolution_error,"
            "fit_low_gev,fit_high_gev\n";
  output << std::setprecision(12);
  for (const auto& group : groups) {
    write_fit_rows(output, group.first, *group.second);
  }
}

void write_hgcroc_discrete_csv(const std::string& path,
                               const PlotGroup& hgcroc) {
  std::ofstream output(path.c_str());
  if (!output) throw std::runtime_error("cannot create " + path);
  output << "series,run,beam_energy_gev,resolution,resolution_error,selection\n";
  output << std::setprecision(12);
  for (std::size_t index = 0U; index < hgcroc.runs.size(); ++index) {
    output << "HGCROC," << hgcroc.runs[index].run << ','
           << hgcroc.runs[index].energy << ','
           << hgcroc.fits[index].resolution << ','
           << hgcroc.fits[index].resolution_error << ','
           << selection_for_run(hgcroc.runs[index].run) << '\n';
  }
  const double discrete_resolution[5] = {
      0.0504164, 0.0304726, 0.0226759, 0.0177265, 0.0153133};
  const double discrete_error[5] = {
      0.00156839, 0.000853231, 0.000502732, 0.000434440, 0.000386697};
  for (int point = 0; point < 5; ++point) {
    output << "discrete,-1," << point + 1 << ','
           << discrete_resolution[point] << ',' << discrete_error[point]
           << ",external_discrete_reference\n";
  }
}

}  // namespace updated_collimator_figures

void make_updated_collimator_summary_plots(
    const char* project_directory = ".",
    const double fit_sigma_window = 1.5,
    const int nbins = 520,
    const double xmin = 0.0,
    const double xmax = 6.0) {
  using namespace updated_collimator_figures;
  using namespace cluster_corrected_summary_seven_plots;

  const std::string project = project_directory ? project_directory : ".";
  const std::string original_root = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root");
  const std::string new_root = join_path(
      project,
      "outputs/final_fixed_runs_316_412_997_998/hybrid_analysis/"
      "high_energy_tot_analysis.root");
  const std::string adc_root = join_path(
      project, "outputs/run411_aligned/recommended_3x3_energy.root");
  const std::string calibration_csv = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/"
      "cluster_response_calibration.csv");
  const std::string output_directory = join_path(
      project,
      "outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/"
      "plots_with_new_collimator_runs");

  for (const std::string& path :
       std::vector<std::string>{original_root, new_root, adc_root,
                                calibration_csv}) {
    if (!file_exists(path)) throw std::runtime_error("cannot find " + path);
  }
  gSystem->mkdir(output_directory.c_str(), kTRUE);
  gStyle->SetOptStat(0);
  gStyle->SetTitleFontSize(0.042);
  TH1::AddDirectory(kFALSE);
  TF1::DefaultAddToGlobalList(kFALSE);
  gErrorIgnoreLevel = kFatal;

  const MonotoneCubic cluster_response = load_calibration(calibration_csv);

  const int color_1p0 = kCyan + 2;
  const int color_1p4 = kBlue + 2;
  const int color_2p0 = kOrange + 7;
  const int color_2p4 = kOrange + 1;
  const int color_3p0 = kGreen + 2;
  const int color_4p0 = kAzure + 2;
  const int color_4p4 = kViolet + 1;
  const int color_5p0 = kMagenta + 2;
  const int color_5p4 = kRed + 1;

  PlotGroup small_overlay;
  small_overlay.runs.push_back(
      RunSpec(997, 1.4, color_1p4, "1.4 GeV (Run 997, new)", false));
  small_overlay.runs.push_back(
      RunSpec(558, 2.0, color_2p0, "2.0 GeV (Run 558)", false));
  small_overlay.runs.push_back(
      RunSpec(998, 2.4, color_2p4, "2.4 GeV (Run 998, new)", false));
  small_overlay.runs.push_back(
      RunSpec(559, 3.0, color_3p0, "3.0 GeV (Run 559)", false));
  small_overlay.runs.push_back(
      RunSpec(560, 4.0, color_4p0, "4.0 GeV (Run 560)", false));
  small_overlay.runs.push_back(
      RunSpec(561, 4.4, color_4p4, "4.4 GeV (Run 561)", false));
  small_overlay.runs.push_back(
      RunSpec(412, 5.0, color_5p0, "5.0 GeV (Run 412, new)", false));
  small_overlay.runs.push_back(
      RunSpec(562, 5.4, color_5p4, "5.4 GeV (Run 562)", false));

  PlotGroup large_summary;
  large_summary.runs.push_back(
      RunSpec(316, 1.0, color_1p0, "1.0 GeV (Run 316)", true));
  large_summary.runs.push_back(
      RunSpec(321, 2.0, color_2p0, "2.0 GeV (Run 321)", false));
  large_summary.runs.push_back(
      RunSpec(326, 3.0, color_3p0, "3.0 GeV (Run 326)", false));
  large_summary.runs.push_back(
      RunSpec(331, 4.0, color_4p0, "4.0 GeV (Run 331)", false));
  large_summary.runs.push_back(
      RunSpec(336, 5.0, color_5p0, "5.0 GeV (Run 336)", false));

  PlotGroup large_all_summary;
  large_all_summary.runs.push_back(
      RunSpec(316, 1.0, color_1p0, "1.0 GeV (Run 316)", true));
  for (int run = 317; run <= 338; ++run) {
    const double energy = 1.0 + 0.2 * static_cast<double>(run - 316);
    large_all_summary.runs.push_back(
        RunSpec(run, energy, kBlue + 1,
                Form("%.1f GeV (Run %d)", energy, run), false));
  }

  PlotGroup small_summary;
  small_summary.runs.push_back(
      RunSpec(411, 1.0, color_1p0, "1.0 GeV (Run 411)", true));
  for (const RunSpec& run : small_overlay.runs) {
    small_summary.runs.push_back(run);
  }

  initialize_histograms(small_overlay, "updated_small_overlay", nbins,
                        xmin, xmax);
  initialize_histograms(large_summary, "updated_large_summary", nbins,
                        xmin, xmax);
  initialize_histograms(large_all_summary, "updated_large_all_summary", nbins,
                        xmin, xmax);
  initialize_histograms(small_summary, "updated_small_summary", nbins,
                        xmin, xmax);

  fill_original_runs(original_root, cluster_response, small_overlay,
                     large_summary, large_all_summary, small_summary);
  fill_new_runs(new_root, cluster_response, small_overlay,
                large_summary, large_all_summary, small_summary);
  fill_adc_histogram(adc_root, *small_summary.histograms.front());

  fit_and_normalize(small_overlay, "updated_small_overlay_fit",
                    fit_sigma_window, true, 2.0);
  fit_and_normalize(large_summary, "updated_large_summary_fit",
                    fit_sigma_window, true, 2.0);
  fit_and_normalize(large_all_summary, "updated_large_all_summary_fit",
                    fit_sigma_window, true, 2.0);
  fit_and_normalize(small_summary, "updated_small_summary_fit",
                    fit_sigma_window, true, 2.0);

  const std::string energy_stem = join_path(
      output_directory,
      "cluster_corrected_energy_summary_small_without_adc1_all_v3");
  TCanvas energy_canvas("updated_small_collimator_energy_canvas",
                        "Small collimator with new runs", 2400, 750);
  draw_group(energy_canvas, small_overlay, "Small-collimator runs",
             "Channelwise hybrid reconstruction; frozen cluster response "
             "only in its supported range",
             true, xmin, xmax, false, false, 0.90);
  energy_canvas.SaveAs((energy_stem + ".png").c_str());
  energy_canvas.SaveAs((energy_stem + ".pdf").c_str());
  write_group_root(energy_stem + ".root", energy_canvas, small_overlay);
  write_fit_csv(energy_stem + ".csv",
                {{"small_collimator", &small_overlay}});

  TGraphErrors large_graph = build_resolution_graph_from_group(
      large_summary, kBlue + 1, 20, 1.20);
  TGraphErrors small_graph = build_resolution_graph_from_group(
      small_summary, kOrange + 7, 21, 1.15);
  const std::string collimator_stem = join_path(
      output_directory,
      "cluster_corrected_resolution_summary_calibration_vs_small");
  std::vector<std::pair<TGraphErrors*, std::string> > collimator_series;
  collimator_series.push_back(std::make_pair(&large_graph,
                                             "Large collimator"));
  collimator_series.push_back(std::make_pair(&small_graph,
                                             "Small collimator"));
  draw_resolution_graph(collimator_stem,
      "Resolution summary: large vs small collimator",
      collimator_series, false);
  write_fit_csv(collimator_stem + ".csv",
                {{"large_collimator", &large_summary},
                 {"small_collimator", &small_summary}});

  TGraphErrors large_all_graph = build_resolution_graph_from_group(
      large_all_summary, kBlue + 1, 20, 1.20);
  const std::string all_runs_stem = join_path(
      output_directory,
      "cluster_corrected_resolution_summary_all_runs_large_vs_small");
  std::vector<std::pair<TGraphErrors*, std::string> > all_runs_series;
  all_runs_series.push_back(std::make_pair(&large_all_graph,
                                           "Large collimator"));
  all_runs_series.push_back(std::make_pair(&small_graph,
                                           "Small collimator"));
  draw_resolution_graph(all_runs_stem,
      "Resolution summary: all analyzed runs",
      all_runs_series, false);
  write_fit_csv(all_runs_stem + ".csv",
                {{"large_collimator", &large_all_summary},
                 {"small_collimator", &small_summary}});

  TGraphErrors discrete_graph = build_discrete_graph();
  const std::string electronics_stem = join_path(
      output_directory,
      "cluster_corrected_resolution_summary_hgcroc_vs_discrete");
  std::vector<std::pair<TGraphErrors*, std::string> > electronics_series;
  electronics_series.push_back(std::make_pair(
      &large_graph, "HGCROC (large collimator)"));
  electronics_series.push_back(std::make_pair(&discrete_graph, "Discrete"));
  draw_resolution_graph(electronics_stem,
      "Resolution summary: HGCROC vs discrete",
      electronics_series, false);
  write_hgcroc_discrete_csv(electronics_stem + ".csv", large_summary);

  std::cout << "\nUpdated collimator figures:\n";
  for (std::size_t index = 0U; index < large_all_summary.runs.size(); ++index) {
    std::cout << "  large Run " << large_all_summary.runs[index].run << ": "
              << 100.0 * large_all_summary.fits[index].resolution << " +/- "
              << 100.0 * large_all_summary.fits[index].resolution_error
              << "%\n";
  }
  for (std::size_t index = 0U; index < small_summary.runs.size(); ++index) {
    std::cout << "  small Run " << small_summary.runs[index].run << ": "
              << 100.0 * small_summary.fits[index].resolution << " +/- "
              << 100.0 * small_summary.fits[index].resolution_error << "%\n";
  }
  std::cout << "Outputs: " << output_directory << '\n';
}
