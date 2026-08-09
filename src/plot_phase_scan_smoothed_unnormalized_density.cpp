/**
 * @file plot_phase_scan_smoothed_unnormalized_density.cpp
 * @brief Plot phase-scan event densities in smoothed unnormalized units.
 *
 * Inputs are raw phase-scan ROOT runs, mapping/manifest and neighbor-policy
 * CSV files, plus a frozen validated-template directory.  Outputs beneath
 * `--output` are per-crystal density plots, a ROOT histogram file, and a PDF
 * report.
 *
 * Build/run from the project root with
 * `./run_phase_scan_smoothed_unnormalized_density_plots.sh [options]`; the
 * wrapper compiles this source through the public Makefile.
 * These visualizations are diagnostic views of frozen templates, not nominal
 * reconstruction products.
 */
#define main evaluate_phase_scan_templates_existing_main
#include "evaluate_phase_scan_templates.cpp"
#undef main

namespace phase_template_study {

double smoothed_unnormalized_template_value(
    const double stored_value,
    const TemplateChannel& channel) {
  const double normalization =
      channel.valid_template ? channel.normalization : 1.0;
  return stored_value * normalization;
}

std::pair<double, double> smoothed_unnormalized_density_range(
    const std::array<std::vector<StoredPhaseEvent>, kPhases>& events,
    const std::array<double, kPhases>& phase_scales,
    const int sipm,
    const TemplateChannel& channel) {
  double low = std::numeric_limits<double>::infinity();
  double high = -std::numeric_limits<double>::infinity();
  for (int phase = 0; phase < kPhases; ++phase) {
    const double scale = phase_scales[static_cast<std::size_t>(phase)];
    for (const StoredPhaseEvent& event :
         events[static_cast<std::size_t>(phase)]) {
      for (const double sample :
           event.waveforms[static_cast<std::size_t>(sipm)]) {
        const double value = scale * sample;
        low = std::min(low, value);
        high = std::max(high, value);
      }
    }
  }
  for (std::size_t index = 0U; index < channel.smooth.size(); ++index) {
    const double raw =
        smoothed_unnormalized_template_value(channel.raw[index], channel);
    const double smooth =
        smoothed_unnormalized_template_value(channel.smooth[index], channel);
    low = std::min(low, std::min(raw, smooth));
    high = std::max(high, std::max(raw, smooth));
  }
  if (!std::isfinite(low) || !std::isfinite(high) || !(high > low)) {
    return {-10.0, 30.0};
  }
  const double span = std::max(1.0e-6, high - low);
  return {low - 0.05 * span, high + 0.12 * span};
}

void draw_smoothed_unnormalized_density_pages(
    TFile& root,
    const StudyOptions& options,
    ReportWriter& report,
    const ReconstructionConfig& config,
    const std::vector<MappingRow>& mapping,
    const std::array<int, kCrystals>& phase_starts,
    const std::array<PhaseRunSummary, kCrystals * kPhases>& phase_runs,
    const std::array<TemplateChannel, kDetectorChannels>& templates,
    const pst::PhaseOrdering ordering,
    const int rotation) {
  root.cd();
  const std::string plot_directory =
      join_path({options.output, "plots", "all_event_density_colz"});
  create_directories(plot_directory);
  gStyle->SetPalette(kBird);
  gStyle->SetNumberContours(255);
  gStyle->SetGridStyle(3);

  for (int crystal = 0; crystal < kCrystals; ++crystal) {
    const auto mapped = crystal_mapping(mapping, crystal);
    std::array<std::vector<StoredPhaseEvent>, kPhases> events;
    std::array<double, kPhases> phase_scales{};
    long long event_count = 0;
    for (int phase = 0; phase < kPhases; ++phase) {
      PhaseRunSummary scratch;
      scratch.crystal = crystal;
      scratch.phase = phase;
      scratch.run = phase_starts[static_cast<std::size_t>(crystal)] + phase;
      events[static_cast<std::size_t>(phase)] =
          read_phase_events(options, config, mapped, scratch);
      const PhaseRunSummary& trained = phase_runs[static_cast<std::size_t>(
          crystal * kPhases + phase)];
      if (scratch.run != trained.run || scratch.clean != trained.clean) {
        throw std::runtime_error(
            "frozen density input changed for phase run " +
            std::to_string(scratch.run));
      }
      phase_scales[static_cast<std::size_t>(phase)] = trained.scale;
      event_count += scratch.clean;
    }

    TCanvas canvas(
        ("phase_density_colz_smoothed_unnormalized_crystal_" +
         std::to_string(crystal))
            .c_str(),
        "All clean phase-scan event density, unnormalized", 2050, 1100);
    canvas.Divide(4, 4, 0.002, 0.002);
    std::vector<std::unique_ptr<TH2D>> densities;
    densities.reserve(kSipms);
    double page_maximum = 1.0;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const TemplateChannel& channel = templates[static_cast<std::size_t>(
          16 * crystal + sipm)];
      const auto range = smoothed_unnormalized_density_range(
          events, phase_scales, sipm, channel);
      const std::string name =
          "phase_density_smoothed_unnormalized_c" +
          std::to_string(crystal) + "_s" + std::to_string(sipm);
      densities.emplace_back(new TH2D(
          name.c_str(),
          Form("C%d SiPM %d (HW %d);Fine sample index (1.5625 ns/bin);Unnormalized ADC amplitude",
               crystal, sipm, channel.mapping.channel),
          static_cast<int>(pst::kFineSampleCount), 0.0,
          static_cast<double>(pst::kFineSampleCount), 512, range.first,
          range.second));
      TH2D& density = *densities.back();
      for (int phase = 0; phase < kPhases; ++phase) {
        const double scale = phase_scales[static_cast<std::size_t>(phase)];
        for (const StoredPhaseEvent& event :
             events[static_cast<std::size_t>(phase)]) {
          for (int sample = 0; sample < kSamples; ++sample) {
            const std::size_t fine_index = pst::fine_index(
                static_cast<std::size_t>(sample),
                static_cast<std::size_t>(phase), ordering,
                static_cast<std::size_t>(rotation));
            const double value =
                scale * event.waveforms[static_cast<std::size_t>(sipm)]
                                       [static_cast<std::size_t>(sample)];
            density.Fill(static_cast<double>(fine_index) + 0.5, value);
          }
        }
      }
      page_maximum = std::max(page_maximum, density.GetMaximum());
    }
    const double common_z_maximum = std::max(
        10.0, std::pow(10.0, std::ceil(std::log10(page_maximum))));

    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const TemplateChannel& channel = templates[static_cast<std::size_t>(
          16 * crystal + sipm)];
      TH2D& density = *densities[static_cast<std::size_t>(sipm)];
      canvas.cd(sipm + 1);
      gPad->SetRightMargin(0.13);
      gPad->SetLeftMargin(0.13);
      gPad->SetBottomMargin(0.15);
      gPad->SetTopMargin(0.11);
      gPad->SetLogz();
      gPad->SetGridx();
      gPad->SetGridy();
      gPad->SetTickx();
      gPad->SetTicky();
      density.SetStats(kFALSE);
      density.SetMinimum(1.0);
      density.SetMaximum(common_z_maximum);
      density.SetContour(255);
      density.GetXaxis()->SetTitleSize(0.045);
      density.GetYaxis()->SetTitleSize(0.045);
      density.GetXaxis()->SetLabelSize(0.038);
      density.GetYaxis()->SetLabelSize(0.038);
      density.GetZaxis()->SetLabelSize(0.035);
      density.Draw("COLZ");

      TGraph template_graph(static_cast<int>(channel.smooth.size()));
      for (std::size_t index = 0U; index < channel.smooth.size(); ++index) {
        template_graph.SetPoint(
            static_cast<int>(index), static_cast<double>(index) + 0.5,
            smoothed_unnormalized_template_value(channel.smooth[index],
                                                 channel));
      }
      template_graph.SetLineColor(kRed + 1);
      template_graph.SetLineWidth(3);
      template_graph.DrawClone("L SAME");
      root.cd();
      density.Write();
    }
    report.save_rasterized(
        canvas,
        join_path({plot_directory, "phase_density_colz_crystal_" +
                                       std::to_string(crystal) + ".png"}));
    std::cout << "Drew smoothed unnormalized COLZ/log-Z density for crystal "
              << crystal << " (" << event_count
              << " clean events/channel)\n";
  }
}

int run_smoothed_unnormalized_density(const StudyOptions& options) {
  TH1::AddDirectory(kFALSE);
  gROOT->SetBatch(kTRUE);
  gStyle->SetOptStat(0);
  create_directories(options.output);
  const auto mapping = read_mapping(options.mapping);
  const ReconstructionConfig config =
      load_reconstruction_config(options, mapping);
  const auto phase_starts = load_phase_manifest(options.phase_manifest);
  auto template_storage = std::unique_ptr<
      std::array<TemplateChannel, kDetectorChannels>>(
      new std::array<TemplateChannel, kDetectorChannels>{});
  auto phase_run_storage =
      std::unique_ptr<std::array<PhaseRunSummary, kCrystals * kPhases>>(
          new std::array<PhaseRunSummary, kCrystals * kPhases>{});
  auto& templates = *template_storage;
  auto& phase_runs = *phase_run_storage;
  pst::PhaseOrdering ordering = pst::PhaseOrdering::forward;
  int rotation = 0;
  load_frozen_template_validation(options, mapping, templates, phase_runs,
                                  ordering, rotation);

  const std::string root_path = join_path(
      {options.output,
       "phase_scan_event_density_smoothed_unnormalized.root"});
  std::unique_ptr<TFile> root(TFile::Open(root_path.c_str(), "RECREATE"));
  if (!root || root->IsZombie()) {
    throw std::runtime_error("cannot create density ROOT output: " +
                             root_path);
  }
  ReportWriter report(join_path(
      {options.output,
       "phase_scan_template_density_smoothed_unnormalized_report.pdf"}));
  draw_smoothed_unnormalized_density_pages(
      *root, options, report, config, mapping, phase_starts, phase_runs,
      templates, ordering, rotation);
  report.finish();
  root->Write();
  root->Close();
  std::cout << "Smoothed unnormalized densities used frozen templates from "
            << options.template_input << "\nOutputs: " << options.output
            << '\n';
  return 0;
}

}  // namespace phase_template_study

int main(int argc, char** argv) {
  try {
    SetErrorHandler(filtered_root_error_handler);
    const auto parsed = phase_template_study::parse_options(argc, argv);
    if (parsed.second) {
      phase_template_study::print_help(argv[0]);
      std::cout
          << "\nThis executable retains the original phase equalization and "
             "robust template smoothing, but omits the final per-channel "
             "amplitude normalization.\n";
      return 0;
    }
    if (!parsed.first.density_plots_only) {
      throw std::runtime_error(
          "the smoothed unnormalized density executable requires "
          "--density-plots-only");
    }
    return phase_template_study::run_smoothed_unnormalized_density(
        parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
