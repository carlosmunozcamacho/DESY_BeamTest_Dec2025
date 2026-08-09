/**
 * @file plot_phase_scan_template_density_unnormalized.cpp
 * @brief Plot phase-scan densities in raw pedestal-subtracted ADC units.
 *
 * Inputs are raw phase-scan ROOT runs, mapping/manifest and neighbor-policy
 * CSV files, plus a frozen validated-template directory.  Outputs beneath
 * `--output` are per-crystal density plots, a ROOT histogram file, and a PDF
 * report.
 *
 * Build/run from the project root with
 * `./run_phase_scan_raw_adc_density_plots.sh [options]`; the wrapper compiles
 * this source through the public Makefile.  These raw-density
 * plots are validation diagnostics and are not nominal reconstruction outputs.
 */
#define main evaluate_phase_scan_templates_existing_main
#include "evaluate_phase_scan_templates.cpp"
#undef main

namespace phase_template_study {

std::size_t density_original_phase(
    const std::size_t fine_index,
    const pst::PhaseOrdering ordering,
    const int rotation) {
  if (fine_index >= pst::kFineSampleCount || rotation < 0 ||
      rotation >= kPhases) {
    throw std::out_of_range("invalid fine index or phase rotation");
  }
  const std::size_t ordered = fine_index % pst::kPhaseCount;
  const std::size_t base =
      (ordered + pst::kPhaseCount - static_cast<std::size_t>(rotation)) %
      pst::kPhaseCount;
  return ordering == pst::PhaseOrdering::forward
             ? base
             : pst::kPhaseCount - 1U - base;
}

double density_raw_template_value(
    const double stored_value,
    const TemplateChannel& channel,
    const std::size_t fine_index,
    const std::array<double, kPhases>& phase_scales,
    const pst::PhaseOrdering ordering,
    const int rotation) {
  const std::size_t phase =
      density_original_phase(fine_index, ordering, rotation);
  const double channel_normalization =
      channel.valid_template ? channel.normalization : 1.0;
  return stored_value * channel_normalization / phase_scales[phase];
}

std::pair<double, double> density_raw_range(
    const std::array<std::vector<StoredPhaseEvent>, kPhases>& events,
    const std::array<double, kPhases>& phase_scales,
    const int sipm,
    const TemplateChannel& channel,
    const pst::PhaseOrdering ordering,
    const int rotation) {
  double low = std::numeric_limits<double>::infinity();
  double high = -std::numeric_limits<double>::infinity();
  for (const auto& phase_events : events) {
    for (const StoredPhaseEvent& event : phase_events) {
      for (const double sample :
           event.waveforms[static_cast<std::size_t>(sipm)]) {
        low = std::min(low, sample);
        high = std::max(high, sample);
      }
    }
  }
  for (std::size_t index = 0U; index < channel.smooth.size(); ++index) {
    const double raw = density_raw_template_value(
        channel.raw[index], channel, index, phase_scales, ordering, rotation);
    const double smooth = density_raw_template_value(
        channel.smooth[index], channel, index, phase_scales, ordering,
        rotation);
    low = std::min(low, std::min(raw, smooth));
    high = std::max(high, std::max(raw, smooth));
  }
  if (!std::isfinite(low) || !std::isfinite(high) || !(high > low)) {
    return {-10.0, 30.0};
  }
  const double span = std::max(1.0e-6, high - low);
  return {low - 0.05 * span, high + 0.12 * span};
}

void draw_unnormalized_density_pages(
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
        ("phase_density_colz_unnormalized_crystal_" +
         std::to_string(crystal))
            .c_str(),
        "All clean phase-scan event density in raw ADC units", 2050, 1100);
    canvas.Divide(4, 4, 0.002, 0.002);
    std::vector<std::unique_ptr<TH2D>> densities;
    densities.reserve(kSipms);
    double page_maximum = 1.0;
    for (int sipm = 0; sipm < kSipms; ++sipm) {
      const TemplateChannel& channel = templates[static_cast<std::size_t>(
          16 * crystal + sipm)];
      const auto range = density_raw_range(
          events, phase_scales, sipm, channel, ordering, rotation);
      const std::string name =
          "phase_density_unnormalized_c" + std::to_string(crystal) + "_s" +
          std::to_string(sipm);
      densities.emplace_back(new TH2D(
          name.c_str(),
          Form("C%d SiPM %d (HW %d);Fine sample index (1.5625 ns/bin);Pedestal-subtracted ADC amplitude",
               crystal, sipm, channel.mapping.channel),
          static_cast<int>(pst::kFineSampleCount), 0.0,
          static_cast<double>(pst::kFineSampleCount), 512, range.first,
          range.second));
      TH2D& density = *densities.back();
      for (int phase = 0; phase < kPhases; ++phase) {
        for (const StoredPhaseEvent& event :
             events[static_cast<std::size_t>(phase)]) {
          for (int sample = 0; sample < kSamples; ++sample) {
            const std::size_t fine_index = pst::fine_index(
                static_cast<std::size_t>(sample),
                static_cast<std::size_t>(phase), ordering,
                static_cast<std::size_t>(rotation));
            const double value =
                event.waveforms[static_cast<std::size_t>(sipm)]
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
            density_raw_template_value(channel.smooth[index], channel, index,
                                       phase_scales, ordering, rotation));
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
    std::cout << "Drew unnormalized COLZ/log-Z phase density for crystal "
              << crystal << " (" << event_count
              << " clean events/channel)\n";
  }
}

int run_unnormalized_density(const StudyOptions& options) {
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
      {options.output, "phase_scan_event_density_unnormalized.root"});
  std::unique_ptr<TFile> root(TFile::Open(root_path.c_str(), "RECREATE"));
  if (!root || root->IsZombie()) {
    throw std::runtime_error("cannot create density ROOT output: " +
                             root_path);
  }
  ReportWriter report(join_path(
      {options.output,
       "phase_scan_template_density_unnormalized_report.pdf"}));
  draw_unnormalized_density_pages(*root, options, report, config, mapping,
                                  phase_starts, phase_runs, templates,
                                  ordering, rotation);
  report.finish();
  root->Write();
  root->Close();
  std::cout << "Unnormalized density plots used frozen templates from "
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
      std::cout << "\nThis executable always produces unnormalized density "
                   "plots in raw pedestal-subtracted ADC units.\n";
      return 0;
    }
    if (!parsed.first.density_plots_only) {
      throw std::runtime_error(
          "the unnormalized density executable requires "
          "--density-plots-only");
    }
    return phase_template_study::run_unnormalized_density(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
