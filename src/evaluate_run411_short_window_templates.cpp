/**
 * @file evaluate_run411_short_window_templates.cpp
 * @brief Test independent channel-template fits in Run 411 samples 6--9.
 *
 * Inputs are the aligned Run 411 tree, the frozen all-[6,9] reference product,
 * validated phase templates, channel policy and calibration CSV files, and the
 * raw phase-scan inputs needed to reproduce the templates.  Outputs include
 * channel calibration, event energy, and fit-summary CSV files plus a ROOT
 * file, PDF report, plots, and text summary.
 *
 * Build/run from the project root with
 * `make build/evaluate_run411_short_window_templates` and
 * `./run_run411_all_s6_s9_template_study.sh`.  This is a controlled short-window
 * template comparison, not the nominal Run 411 reconstruction.
 */
#define main evaluate_phase_scan_templates_existing_main
#include "evaluate_phase_scan_templates.cpp"
#undef main

#include "channel_template_fit.hpp"

#include <TGraphErrors.h>

#include <unordered_set>

namespace run411_short_template_study {

namespace ctf = channel_template_fit;
namespace pst = phase_scan_template;
namespace pts = phase_template_study;

constexpr int kCentralCrystal = 12;
constexpr int kFitStart = 6;
constexpr int kFitEnd = 9;
constexpr int kExpectedEvents = 41263;

struct Options {
  std::string aligned_input =
      "outputs/run411_aligned/Run411_aligned.root";
  std::string reference =
      "outputs/run411_all_s6_s9_comparison/all_s6_s9.root";
  std::string template_input =
      "outputs/phase_scan_template_validation";
  std::string policy =
      "outputs/run411_all_s6_s9_comparison/channel_policy_all_s6_s9.csv";
  std::string neighbor_calibration =
      "outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv";
  std::string matched_calibration =
      "outputs/run411_all_s6_s9_comparison/"
      "central_s6_s9_matched_calibration.csv";
  std::string output =
      "outputs/run411_all_s6_s9_channel_templates";
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string phase_manifest = "config/phase_scan_runs.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string tree = "events";
  double shift_min = -1.5;
  double shift_max = 1.5;
  double shift_step = 0.0625;
};

struct ReferenceEvent {
  double signal = std::numeric_limits<double>::quiet_NaN();
  double energy = std::numeric_limits<double>::quiet_NaN();
};

struct ReferenceData {
  std::unordered_map<std::uint32_t, ReferenceEvent> events;
  std::vector<double> energies;
  double gev_per_signal = std::numeric_limits<double>::quiet_NaN();
  GaussianFitResult fit;
};

struct ChannelCalibration {
  std::vector<double> amplitudes;
  std::vector<double> shifts;
  GaussianFitResult fit;
  double coefficient = std::numeric_limits<double>::quiet_NaN();
  std::uint64_t boundary_count = 0U;
};

struct EventResult {
  std::uint32_t event_number = 0U;
  double all_s6_s9_signal = std::numeric_limits<double>::quiet_NaN();
  double all_s6_s9_energy = std::numeric_limits<double>::quiet_NaN();
  double template_signal = std::numeric_limits<double>::quiet_NaN();
  double template_energy = std::numeric_limits<double>::quiet_NaN();
  double central_box_signal = std::numeric_limits<double>::quiet_NaN();
  double central_template_signal = std::numeric_limits<double>::quiet_NaN();
  double mean_shift = std::numeric_limits<double>::quiet_NaN();
  int boundary_channels = 0;
  std::array<double, pts::kSipms> amplitude{};
  std::array<double, pts::kSipms> shift{};
  std::array<double, pts::kSipms> reduced_chi2{};
};

struct Example {
  bool valid = false;
  pst::Waveform waveform{};
  ctf::Fit fit;
};

std::string require_argument(const int argc, char** argv, int& index) {
  if (index + 1 >= argc) {
    throw std::runtime_error(std::string("missing value after ") + argv[index]);
  }
  return argv[++index];
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "Evaluate independent crystal-12 channel template fits in samples "
         "6--9 on the frozen Run411 all-[6,9] event set.\n\n"
      << "  --aligned-input FILE\n"
      << "  --reference FILE\n"
      << "  --template-input DIR\n"
      << "  --policy FILE\n"
      << "  --neighbor-calibration FILE\n"
      << "  --matched-calibration FILE\n"
      << "  --output DIR\n"
      << "  --help\n";
}

std::pair<Options, bool> parse_options(const int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--aligned-input") {
      options.aligned_input = require_argument(argc, argv, index);
    } else if (argument == "--reference") {
      options.reference = require_argument(argc, argv, index);
    } else if (argument == "--template-input") {
      options.template_input = require_argument(argc, argv, index);
    } else if (argument == "--policy") {
      options.policy = require_argument(argc, argv, index);
    } else if (argument == "--neighbor-calibration") {
      options.neighbor_calibration = require_argument(argc, argv, index);
    } else if (argument == "--matched-calibration") {
      options.matched_calibration = require_argument(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_argument(argc, argv, index);
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  return {options, help};
}

GaussianFitResult fit_from_histogram(const TH1D& histogram) {
  TF1* gaussian = nullptr;
  TIter next(histogram.GetListOfFunctions());
  while (TObject* object = next()) {
    gaussian = dynamic_cast<TF1*>(object);
    if (gaussian != nullptr) {
      break;
    }
  }
  if (gaussian == nullptr || gaussian->GetNpar() < 3) {
    throw std::runtime_error("reference energy histogram has no Gaussian fit");
  }
  GaussianFitResult result;
  result.valid = true;
  result.status = 0;
  result.covariance_status = 3;
  result.entries =
      static_cast<std::uint64_t>(std::llround(histogram.GetEntries()));
  result.amplitude = gaussian->GetParameter(0);
  result.mean = gaussian->GetParameter(1);
  result.mean_error = gaussian->GetParError(1);
  result.sigma = std::abs(gaussian->GetParameter(2));
  result.sigma_error = gaussian->GetParError(2);
  result.range_low = gaussian->GetXmin();
  result.range_high = gaussian->GetXmax();
  result.chi2_ndf =
      gaussian->GetNDF() > 0
          ? gaussian->GetChisquare() / gaussian->GetNDF()
          : std::numeric_limits<double>::quiet_NaN();
  result.sigma_seed = result.sigma;
  result.peak_seed = result.mean;
  return result;
}

ReferenceData load_reference(const std::string& path) {
  std::unique_ptr<TFile> input(TFile::Open(path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open reference " + path);
  }
  TTree* summary = nullptr;
  input->GetObject("summary", summary);
  if (summary == nullptr || summary->GetEntries() != 1 ||
      summary->GetBranch("gev_per_signal") == nullptr) {
    throw std::runtime_error(path + ": invalid summary tree");
  }
  ReferenceData result;
  summary->SetBranchAddress("gev_per_signal", &result.gev_per_signal);
  summary->GetEntry(0);
  summary->ResetBranchAddresses();
  if (!(result.gev_per_signal > 0.0) ||
      !std::isfinite(result.gev_per_signal)) {
    throw std::runtime_error(path + ": invalid GeV-per-signal scale");
  }

  TH1D* energy_histogram = nullptr;
  input->GetObject("energy", energy_histogram);
  if (energy_histogram == nullptr) {
    throw std::runtime_error(path + ": missing energy histogram");
  }
  result.fit = fit_from_histogram(*energy_histogram);

  TTree* events = nullptr;
  input->GetObject("reconstructed_events", events);
  if (events == nullptr) {
    throw std::runtime_error(path + ": missing reconstructed_events");
  }
  for (const char* branch :
       {"event_number", "cluster_signal", "energy_gev"}) {
    if (events->GetBranch(branch) == nullptr) {
      throw std::runtime_error(path + ": missing event branch " + branch);
    }
  }
  std::uint32_t event_number = 0U;
  double signal = 0.0;
  double energy = 0.0;
  events->SetBranchAddress("event_number", &event_number);
  events->SetBranchAddress("cluster_signal", &signal);
  events->SetBranchAddress("energy_gev", &energy);
  result.events.reserve(static_cast<std::size_t>(events->GetEntries()));
  result.energies.reserve(static_cast<std::size_t>(events->GetEntries()));
  for (long long entry = 0; entry < events->GetEntries(); ++entry) {
    events->GetEntry(entry);
    if (!std::isfinite(signal) || !std::isfinite(energy) ||
        !result.events.emplace(
             event_number, ReferenceEvent{signal, energy}).second) {
      throw std::runtime_error(path + ": invalid or duplicate event");
    }
    result.energies.push_back(energy);
  }
  events->ResetBranchAddresses();
  if (result.events.size() != static_cast<std::size_t>(kExpectedEvents)) {
    throw std::runtime_error("frozen Run411 event count changed");
  }
  return result;
}

double load_matched_target(const std::string& path) {
  std::ifstream input(path);
  std::string line;
  if (!input || !std::getline(input, line)) {
    throw std::runtime_error("cannot read matched calibration " + path);
  }
  const auto header = split_csv(line);
  const auto columns = pts::csv_columns(header);
  const std::size_t crystal_col =
      pts::required_column(columns, "crystal", path);
  const std::size_t target_col =
      pts::required_column(columns, "matched_target", path);
  double target = std::numeric_limits<double>::quiet_NaN();
  int count = 0;
  while (std::getline(input, line)) {
    if (trim(line).empty()) {
      continue;
    }
    const auto fields = split_csv(line);
    if (fields.size() != header.size()) {
      throw std::runtime_error(path + ": malformed calibration row");
    }
    if (parse_int(fields[crystal_col], path) != kCentralCrystal) {
      continue;
    }
    const double value = parse_double(fields[target_col], path);
    if (std::isfinite(target) && std::abs(value - target) > 1.0e-9) {
      throw std::runtime_error(path + ": inconsistent matched target");
    }
    target = value;
    ++count;
  }
  if (count != pts::kSipms || !(target > 0.0) || !std::isfinite(target)) {
    throw std::runtime_error(path + ": incomplete central matched target");
  }
  return target;
}

std::array<ChannelCalibration, pts::kSipms> calibrate_central_templates(
    const pts::StudyOptions& options,
    const pts::ReconstructionConfig& config,
    const std::vector<MappingRow>& mapping,
    const std::array<int, pts::kCrystals>& phase_starts,
    const std::array<pts::PhaseRunSummary,
                     pts::kCrystals * pts::kPhases>& phase_runs,
    const std::array<pts::TemplateChannel,
                     pts::kDetectorChannels>& templates,
    const std::vector<double>& shifts,
    const double target) {
  std::array<ChannelCalibration, pts::kSipms> result;
  const auto mapped = pts::crystal_mapping(mapping, kCentralCrystal);
  for (int phase = 0; phase < pts::kPhases; ++phase) {
    pts::PhaseRunSummary scratch;
    scratch.crystal = kCentralCrystal;
    scratch.phase = phase;
    scratch.run =
        phase_starts[static_cast<std::size_t>(kCentralCrystal)] + phase;
    const std::vector<pts::StoredPhaseEvent> events =
        pts::read_phase_events(options, config, mapped, scratch);
    const pts::PhaseRunSummary& trained =
        phase_runs[static_cast<std::size_t>(
            kCentralCrystal * pts::kPhases + phase)];
    if (scratch.run != trained.run || scratch.clean != trained.clean) {
      throw std::runtime_error(
          "frozen phase-scan event population changed for run " +
          std::to_string(scratch.run));
    }
    for (const pts::StoredPhaseEvent& event : events) {
      for (int sipm = 0; sipm < pts::kSipms; ++sipm) {
        pst::Waveform waveform =
            event.waveforms[static_cast<std::size_t>(sipm)];
        for (double& value : waveform) {
          value *= trained.scale;
        }
        const pts::TemplateChannel& channel =
            templates[static_cast<std::size_t>(
                pts::kSipms * kCentralCrystal + sipm)];
        const ctf::Fit fit = ctf::scan_amplitude_time(
            waveform, channel.smooth, kFitStart, kFitEnd, shifts);
        if (!fit.valid) {
          continue;
        }
        ChannelCalibration& calibration =
            result[static_cast<std::size_t>(sipm)];
        calibration.amplitudes.push_back(fit.amplitude);
        calibration.shifts.push_back(fit.shift);
        calibration.boundary_count += fit.shift_at_boundary;
      }
    }
  }
  for (int sipm = 0; sipm < pts::kSipms; ++sipm) {
    ChannelCalibration& calibration =
        result[static_cast<std::size_t>(sipm)];
    calibration.fit = fit_high_energy_peak(
        calibration.amplitudes, pts::kFitWindowSigma,
        "short_template_calibration_c12_s" + std::to_string(sipm));
    if (!calibration.fit.valid || !(calibration.fit.mean > 0.0)) {
      throw std::runtime_error(
          "invalid short-window template calibration for C12 SiPM " +
          std::to_string(sipm));
    }
    calibration.coefficient = target / calibration.fit.mean;
  }
  return result;
}

std::vector<EventResult> evaluate_run411(
    const Options& options,
    const pts::ReconstructionConfig& config,
    const std::array<pts::TemplateChannel,
                     pts::kDetectorChannels>& templates,
    const std::array<ChannelCalibration, pts::kSipms>& calibrations,
    const std::vector<double>& shifts,
    const ReferenceData& reference,
    std::array<std::vector<double>, pts::kSipms>& run_shifts,
    std::array<std::vector<double>, pts::kSipms>& run_amplitudes,
    std::array<std::vector<double>, pts::kSipms>& run_chi2,
    std::array<Example, pts::kSipms>& examples,
    double& maximum_closure_residual) {
  std::unique_ptr<TFile> input(
      TFile::Open(options.aligned_input.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open aligned Run411 " +
                             options.aligned_input);
  }
  TTree* tree = nullptr;
  input->GetObject(options.tree.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error(options.aligned_input + ": missing events");
  }
  for (const char* branch : {"event_number", "num_samples", "adc"}) {
    if (tree->GetBranch(branch) == nullptr) {
      throw std::runtime_error(
          options.aligned_input + ": missing branch " + branch);
    }
  }
  tree->SetBranchStatus("*", 0);
  for (const char* branch : {"event_number", "num_samples", "adc"}) {
    tree->SetBranchStatus(branch, 1);
  }
  std::uint32_t event_number = 0U;
  std::uint32_t num_samples = 0U;
  std::array<std::uint32_t,
             kHardwareChannels * pts::kSamples> adc{};
  tree->SetBranchAddress("event_number", &event_number);
  tree->SetBranchAddress("num_samples", &num_samples);
  tree->SetBranchAddress("adc", adc.data());
  tree->SetCacheSize(128LL * 1024LL * 1024LL);

  std::vector<EventResult> result;
  result.reserve(reference.events.size());
  std::unordered_set<std::uint32_t> seen;
  seen.reserve(reference.events.size());
  maximum_closure_residual = 0.0;
  for (long long entry = 0; entry < tree->GetEntries(); ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed reading aligned Run411 entry");
    }
    const auto frozen = reference.events.find(event_number);
    if (frozen == reference.events.end()) {
      continue;
    }
    if (!seen.insert(event_number).second ||
        num_samples < static_cast<std::uint32_t>(pts::kSamples)) {
      throw std::runtime_error("invalid selected aligned Run411 event");
    }
    std::array<pst::Waveform, pts::kDetectorChannels> waveforms{};
    double box_signal = 0.0;
    double central_box_signal = 0.0;
    for (const pts::PolicyChannel& channel : config.channels) {
      if (!channel.enabled || !pts::in_cluster(channel.crystal)) {
        continue;
      }
      const std::size_t offset =
          static_cast<std::size_t>(channel.hardware * pts::kSamples);
      const double pedestal = pts::waveform_pedestal(adc.data() + offset);
      pst::Waveform& waveform =
          waveforms[static_cast<std::size_t>(channel.detector)];
      for (int sample = 0; sample < pts::kSamples; ++sample) {
        waveform[static_cast<std::size_t>(sample)] =
            static_cast<double>(
                adc[offset + static_cast<std::size_t>(sample)]) -
            pedestal;
      }
      const double contribution =
          config.crystal_correction[static_cast<std::size_t>(channel.crystal)] *
          channel.box_coefficient *
          pts::integrate_box(waveform, kFitStart, kFitEnd);
      box_signal += contribution;
      if (channel.crystal == kCentralCrystal) {
        central_box_signal += contribution;
      }
    }
    const double closure =
        std::abs(box_signal - frozen->second.signal);
    maximum_closure_residual =
        std::max(maximum_closure_residual, closure);

    EventResult event;
    event.event_number = event_number;
    event.all_s6_s9_signal = frozen->second.signal;
    event.all_s6_s9_energy = frozen->second.energy;
    event.central_box_signal = central_box_signal;
    event.central_template_signal = 0.0;
    event.mean_shift = 0.0;
    for (int sipm = 0; sipm < pts::kSipms; ++sipm) {
      const int detector = pts::kSipms * kCentralCrystal + sipm;
      const pts::TemplateChannel& channel =
          templates[static_cast<std::size_t>(detector)];
      const pst::Waveform& waveform =
          waveforms[static_cast<std::size_t>(detector)];
      const ctf::Fit fit = ctf::scan_amplitude_time(
          waveform, channel.smooth, kFitStart, kFitEnd, shifts, 1.0,
          false);
      if (!fit.valid) {
        throw std::runtime_error(
            "invalid Run411 channel template fit for event " +
            std::to_string(event_number) + ", SiPM " +
            std::to_string(sipm));
      }
      const double correction =
          config.crystal_correction[static_cast<std::size_t>(
              kCentralCrystal)];
      event.central_template_signal +=
          correction *
          calibrations[static_cast<std::size_t>(sipm)].coefficient *
          fit.amplitude;
      event.amplitude[static_cast<std::size_t>(sipm)] = fit.amplitude;
      event.shift[static_cast<std::size_t>(sipm)] = fit.shift;
      event.reduced_chi2[static_cast<std::size_t>(sipm)] =
          fit.reduced_chi2();
      event.mean_shift += fit.shift / static_cast<double>(pts::kSipms);
      event.boundary_channels += fit.shift_at_boundary;
      run_shifts[static_cast<std::size_t>(sipm)].push_back(fit.shift);
      run_amplitudes[static_cast<std::size_t>(sipm)].push_back(
          fit.amplitude);
      run_chi2[static_cast<std::size_t>(sipm)].push_back(
          fit.reduced_chi2());
      if (!examples[static_cast<std::size_t>(sipm)].valid &&
          std::abs(frozen->second.energy - 1.0) < 0.001) {
        examples[static_cast<std::size_t>(sipm)].valid = true;
        examples[static_cast<std::size_t>(sipm)].waveform = waveform;
        examples[static_cast<std::size_t>(sipm)].fit = fit;
      }
    }
    event.template_signal =
        box_signal - central_box_signal + event.central_template_signal;
    event.template_energy =
        event.template_signal * reference.gev_per_signal;
    result.push_back(event);
  }
  tree->ResetBranchAddresses();
  if (result.size() != reference.events.size()) {
    throw std::runtime_error("not every frozen Run411 event was evaluated");
  }
  if (maximum_closure_residual > 1.0e-7) {
    throw std::runtime_error(
        "all-[6,9] box reconstruction does not close to its reference");
  }
  return result;
}

double mean(const std::vector<double>& values) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::accumulate(values.begin(), values.end(), 0.0) /
         static_cast<double>(values.size());
}

double rms(const std::vector<double>& values) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double center = mean(values);
  double square = 0.0;
  for (const double value : values) {
    square += (value - center) * (value - center);
  }
  return std::sqrt(square / static_cast<double>(values.size()));
}

void write_csv(
    const Options& options,
    const std::array<ChannelCalibration, pts::kSipms>& calibrations,
    const std::array<std::vector<double>, pts::kSipms>& run_shifts,
    const std::array<std::vector<double>, pts::kSipms>& run_amplitudes,
    const std::array<std::vector<double>, pts::kSipms>& run_chi2,
    const std::vector<EventResult>& events,
    const double target,
    const GaussianFitResult& fit,
    const double maximum_closure_residual) {
  std::ofstream calibration(
      join_path({options.output, "central_template_calibration.csv"}));
  calibration
      << "crystal,sipm,fit_start,fit_end,time_fit,amplitude_fit,"
         "pedestal_definition,phase_events,boundary_fraction,fit_valid,"
         "fit_performance,fit_mean,fit_mean_error,fit_sigma,"
         "fit_sigma_over_mean,fit_chi2_ndf,matched_target,"
         "template_coefficient,run_events,run_shift_mean,"
         "run_shift_rms,run_boundary_fraction,run_amplitude_mean,"
         "run_reduced_chi2_mean\n";
  calibration << std::setprecision(12);
  for (int sipm = 0; sipm < pts::kSipms; ++sipm) {
    const ChannelCalibration& channel =
        calibrations[static_cast<std::size_t>(sipm)];
    std::uint64_t run_boundary = 0U;
    for (const double shift : run_shifts[static_cast<std::size_t>(sipm)]) {
      run_boundary +=
          shift == options.shift_min || shift == options.shift_max;
    }
    calibration
        << kCentralCrystal << ',' << sipm << ',' << kFitStart << ','
        << kFitEnd << ",independent_channel,profiled_linear,"
        << "samples_0_to_2_fixed," << channel.amplitudes.size() << ','
        << static_cast<double>(channel.boundary_count) /
               channel.amplitudes.size()
        << ',' << channel.fit.valid << ','
        << fit_performance_label(channel.fit) << ',' << channel.fit.mean
        << ',' << channel.fit.mean_error << ',' << channel.fit.sigma << ','
        << channel.fit.sigma / channel.fit.mean << ','
        << channel.fit.chi2_ndf << ',' << target << ','
        << channel.coefficient << ','
        << run_shifts[static_cast<std::size_t>(sipm)].size() << ','
        << mean(run_shifts[static_cast<std::size_t>(sipm)]) << ','
        << rms(run_shifts[static_cast<std::size_t>(sipm)]) << ','
        << static_cast<double>(run_boundary) /
               run_shifts[static_cast<std::size_t>(sipm)].size()
        << ',' << mean(run_amplitudes[static_cast<std::size_t>(sipm)])
        << ',' << mean(run_chi2[static_cast<std::size_t>(sipm)]) << '\n';
  }

  std::ofstream event_output(
      join_path({options.output, "event_template_energy.csv"}));
  event_output
      << "event_number,all_s6_s9_signal,all_s6_s9_energy_gev,"
         "central_box_signal,central_template_signal,template_cluster_signal,"
         "template_energy_gev,mean_channel_shift,boundary_channels\n";
  event_output << std::setprecision(12);
  for (const EventResult& event : events) {
    event_output << event.event_number << ',' << event.all_s6_s9_signal
                 << ',' << event.all_s6_s9_energy << ','
                 << event.central_box_signal << ','
                 << event.central_template_signal << ','
                 << event.template_signal << ',' << event.template_energy
                 << ',' << event.mean_shift << ','
                 << event.boundary_channels << '\n';
  }

  std::ofstream fit_output(
      join_path({options.output, "template_energy_summary.csv"}));
  const double resolution = fit.sigma / fit.mean;
  const double resolution_error =
      resolution *
      std::sqrt(std::pow(fit.sigma_error / fit.sigma, 2) +
                std::pow(fit.mean_error / fit.mean, 2));
  fit_output
      << "variant,events,central_window,neighbor_window,time_fit,"
         "amplitude_fit,fit_mean_gev,fit_mean_error_gev,fit_sigma_gev,"
         "fit_sigma_error_gev,resolution,resolution_error,fit_low_gev,"
         "fit_high_gev,chi2_ndf,fit_performance,"
         "maximum_box_closure_residual\n";
  fit_output << std::setprecision(12)
             << "all_s6_s9_central_channel_template," << events.size()
             << ",\"[6,9]\",\"[6,9]\",independent_channel,"
             << "profiled_linear," << fit.mean << ',' << fit.mean_error
             << ',' << fit.sigma << ',' << fit.sigma_error << ','
             << resolution << ',' << resolution_error << ','
             << fit.range_low << ',' << fit.range_high << ','
             << fit.chi2_ndf << ',' << fit_performance_label(fit) << ','
             << maximum_closure_residual << '\n';
}

void draw_outputs(
    const Options& options,
    const std::array<pts::TemplateChannel,
                     pts::kDetectorChannels>& templates,
    const std::array<ChannelCalibration, pts::kSipms>& calibrations,
    const std::array<std::vector<double>, pts::kSipms>& run_shifts,
    const std::array<Example, pts::kSipms>& examples,
    const ReferenceData& reference,
    const std::vector<EventResult>& events,
    const GaussianFitResult& template_fit) {
  const std::string root_path =
      join_path({options.output, "short_window_template_study.root"});
  std::unique_ptr<TFile> root(TFile::Open(root_path.c_str(), "RECREATE"));
  if (!root || root->IsZombie()) {
    throw std::runtime_error("cannot create " + root_path);
  }
  const std::string pdf =
      join_path({options.output, "short_window_template_report.pdf"});
  TCanvas opener("short_template_report_opener", "", 1800, 1250);
  opener.Print((pdf + "[").c_str());

  TCanvas calibration_canvas(
      "short_template_calibration",
      "Crystal-12 short-window template calibration", 1800, 1250);
  calibration_canvas.Divide(4, 4, 0.001, 0.001);
  for (int sipm = 0; sipm < pts::kSipms; ++sipm) {
    calibration_canvas.cd(sipm + 1);
    gPad->SetLeftMargin(0.14);
    const ChannelCalibration& calibration =
        calibrations[static_cast<std::size_t>(sipm)];
    auto histogram = pts::make_histogram(
        calibration.amplitudes,
        "short_template_calibration_c12_s" + std::to_string(sipm),
        Form("C12 SiPM %d;Fitted template amplitude;Events", sipm));
    histogram->DrawCopy();
    pts::draw_gaussian(
        calibration.fit,
        "short_template_calibration_gaussian_s" + std::to_string(sipm));
    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.040);
    label.DrawLatex(
        0.48, 0.82,
        Form("#sigma/#mu = %.2f%%",
             100.0 * calibration.fit.sigma / calibration.fit.mean));
    label.DrawLatex(0.48, 0.76,
                    Form("C = %.4f", calibration.coefficient));
    root->cd();
    histogram->Write();
  }
  calibration_canvas.Print(pdf.c_str());
  calibration_canvas.SaveAs(
      join_path(
          {options.output, "plots", "central_template_calibration.png"})
          .c_str());
  root->cd();
  calibration_canvas.Write();

  TCanvas shift_canvas(
      "run411_independent_channel_times",
      "Run411 independent crystal-12 template times", 1800, 1250);
  shift_canvas.Divide(4, 4, 0.001, 0.001);
  for (int sipm = 0; sipm < pts::kSipms; ++sipm) {
    shift_canvas.cd(sipm + 1);
    const auto& values = run_shifts[static_cast<std::size_t>(sipm)];
    TH1D histogram(
        ("run411_short_template_shift_s" + std::to_string(sipm)).c_str(),
        Form("C12 SiPM %d;Fitted shift [ADC samples];Events", sipm),
        49, options.shift_min - 0.5 * options.shift_step,
        options.shift_max + 0.5 * options.shift_step);
    int boundary = 0;
    for (const double value : values) {
      histogram.Fill(value);
      boundary += value == options.shift_min || value == options.shift_max;
    }
    histogram.SetStats(kFALSE);
    histogram.DrawCopy();
    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.040);
    label.DrawLatex(
        0.53, 0.82,
        Form("boundary = %.2f%%",
             100.0 * boundary / static_cast<double>(values.size())));
    root->cd();
    histogram.Write();
  }
  shift_canvas.Print(pdf.c_str());
  shift_canvas.SaveAs(
      join_path({options.output, "plots", "channel_time_shifts.png"})
          .c_str());
  root->cd();
  shift_canvas.Write();

  TCanvas example_canvas(
      "run411_short_template_examples",
      "Run411 crystal-12 short-window template fits", 1800, 1250);
  example_canvas.Divide(4, 4, 0.001, 0.001);
  for (int sipm = 0; sipm < pts::kSipms; ++sipm) {
    example_canvas.cd(sipm + 1);
    gPad->SetLeftMargin(0.13);
    gPad->SetBottomMargin(0.13);
    const Example& example = examples[static_cast<std::size_t>(sipm)];
    if (!example.valid) {
      continue;
    }
    TGraph waveform(pts::kSamples);
    for (int sample = 0; sample < pts::kSamples; ++sample) {
      waveform.SetPoint(
          sample, sample,
          example.waveform[static_cast<std::size_t>(sample)]);
    }
    waveform.SetTitle(
        Form("C12 SiPM %d;ADC sample;Pedestal-subtracted ADC", sipm));
    waveform.SetMarkerStyle(20);
    waveform.SetMarkerSize(0.65);
    waveform.DrawClone("AP");
    const pts::TemplateChannel& channel =
        templates[static_cast<std::size_t>(
            pts::kSipms * kCentralCrystal + sipm)];
    constexpr int kPredictionPoints = 241;
    TGraph prediction(kPredictionPoints);
    for (int point = 0; point < kPredictionPoints; ++point) {
      const double x = 3.0 + 15.0 * point / (kPredictionPoints - 1);
      prediction.SetPoint(
          point, x,
          example.fit.amplitude *
              pst::interpolate(channel.smooth, x - example.fit.shift));
    }
    prediction.SetLineColor(kRed + 1);
    prediction.SetLineWidth(2);
    prediction.DrawClone("L SAME");
    const double y_min = gPad->GetUymin();
    const double y_max = gPad->GetUymax();
    TLine first(5.5, y_min, 5.5, y_max);
    TLine last(9.5, y_min, 9.5, y_max);
    first.SetLineStyle(3);
    last.SetLineStyle(3);
    first.SetLineColor(kBlue + 1);
    last.SetLineColor(kBlue + 1);
    first.DrawClone();
    last.DrawClone();
    TLatex label;
    label.SetNDC();
    label.SetTextSize(0.040);
    label.DrawLatex(0.51, 0.84,
                    Form("A=%.1f, #Deltat=%.3f",
                         example.fit.amplitude, example.fit.shift));
  }
  example_canvas.Print(pdf.c_str());
  example_canvas.SaveAs(
      join_path({options.output, "plots", "channel_fit_examples.png"})
          .c_str());
  root->cd();
  example_canvas.Write();

  std::vector<double> template_energies;
  template_energies.reserve(events.size());
  for (const EventResult& event : events) {
    template_energies.push_back(event.template_energy);
  }
  auto standard_histogram = pts::make_histogram(
      reference.energies, "all_s6_s9_energy_reference",
      "Run411 all [6,9];Reconstructed energy [GeV];Events");
  auto template_histogram = pts::make_histogram(
      template_energies, "central_short_template_energy",
      "Run411 central channel templates;Reconstructed energy [GeV];Events");
  TCanvas energy_canvas(
      "run411_short_template_energy",
      "Run411 short-window template energy", 1200, 850);
  standard_histogram->SetLineColor(kOrange + 7);
  standard_histogram->SetLineWidth(3);
  template_histogram->SetLineColor(kAzure + 2);
  template_histogram->SetLineWidth(3);
  const double maximum =
      std::max(standard_histogram->GetMaximum(),
               template_histogram->GetMaximum());
  standard_histogram->SetMaximum(1.20 * maximum);
  standard_histogram->Draw("HIST");
  template_histogram->Draw("HIST SAME");
  pts::draw_gaussian(
      reference.fit, "all_s6_s9_reference_gaussian", kOrange + 7);
  pts::draw_gaussian(
      template_fit, "short_template_energy_gaussian", kAzure + 2);
  TLegend legend(0.15, 0.72, 0.72, 0.88);
  legend.SetBorderSize(0);
  legend.SetFillStyle(0);
  legend.AddEntry(
      standard_histogram.get(),
      Form("All [6,9], no ToA: %.3f #pm %.3f%%",
           100.0 * reference.fit.sigma / reference.fit.mean,
           100.0 *
               (reference.fit.sigma / reference.fit.mean) *
               std::sqrt(
                   std::pow(reference.fit.sigma_error /
                                reference.fit.sigma,
                            2) +
                   std::pow(reference.fit.mean_error /
                                reference.fit.mean,
                            2))),
      "l");
  const double resolution = template_fit.sigma / template_fit.mean;
  const double resolution_error =
      resolution *
      std::sqrt(std::pow(template_fit.sigma_error / template_fit.sigma, 2) +
                std::pow(template_fit.mean_error / template_fit.mean, 2));
  legend.AddEntry(
      template_histogram.get(),
      Form("Central channel templates: %.3f #pm %.3f%%",
           100.0 * resolution, 100.0 * resolution_error),
      "l");
  legend.Draw();
  energy_canvas.Print(pdf.c_str());
  energy_canvas.SaveAs(
      join_path({options.output, "plots", "template_energy.png"})
          .c_str());
  root->cd();
  standard_histogram->Write();
  template_histogram->Write();
  energy_canvas.Write();

  TTree event_tree(
      "template_events",
      "Run411 common-[6,9] central channel-template reconstruction");
  EventResult event;
  event_tree.Branch("event_number", &event.event_number, "event_number/i");
  event_tree.Branch("all_s6_s9_energy", &event.all_s6_s9_energy,
                    "all_s6_s9_energy/D");
  event_tree.Branch("template_energy", &event.template_energy,
                    "template_energy/D");
  event_tree.Branch("central_box_signal", &event.central_box_signal,
                    "central_box_signal/D");
  event_tree.Branch("central_template_signal",
                    &event.central_template_signal,
                    "central_template_signal/D");
  event_tree.Branch("mean_shift", &event.mean_shift, "mean_shift/D");
  event_tree.Branch("boundary_channels", &event.boundary_channels,
                    "boundary_channels/I");
  event_tree.Branch("amplitude", event.amplitude.data(), "amplitude[16]/D");
  event_tree.Branch("shift", event.shift.data(), "shift[16]/D");
  event_tree.Branch("reduced_chi2", event.reduced_chi2.data(),
                    "reduced_chi2[16]/D");
  for (const EventResult& source : events) {
    event = source;
    event_tree.Fill();
  }
  root->cd();
  event_tree.Write();
  opener.Print((pdf + "]").c_str());
  root->Write();
  root->Close();
}

void write_summary(
    const Options& options,
    const std::array<ChannelCalibration, pts::kSipms>& calibrations,
    const std::array<std::vector<double>, pts::kSipms>& run_shifts,
    const std::vector<EventResult>& events,
    const double target,
    const GaussianFitResult& reference_fit,
    const GaussianFitResult& template_fit,
    const double maximum_closure_residual) {
  int calibration_warnings = 0;
  double run_boundary_fraction = 0.0;
  for (int sipm = 0; sipm < pts::kSipms; ++sipm) {
    calibration_warnings +=
        fit_quality_warning(
            calibrations[static_cast<std::size_t>(sipm)].fit);
    int boundary = 0;
    for (const double shift : run_shifts[static_cast<std::size_t>(sipm)]) {
      boundary +=
          shift == options.shift_min || shift == options.shift_max;
    }
    run_boundary_fraction +=
        static_cast<double>(boundary) /
        (pts::kSipms *
         run_shifts[static_cast<std::size_t>(sipm)].size());
  }
  const double reference_resolution =
      reference_fit.sigma / reference_fit.mean;
  const double template_resolution =
      template_fit.sigma / template_fit.mean;
  const double template_error =
      template_resolution *
      std::sqrt(
          std::pow(template_fit.sigma_error / template_fit.sigma, 2) +
          std::pow(template_fit.mean_error / template_fit.mean, 2));
  std::ofstream output(
      join_path({options.output, "summary.txt"}));
  output << std::setprecision(12);
  output
      << "Run 411 common-[6,9] independent central-channel template study\n\n"
      << "Frozen template source: " << options.template_input << "\n"
      << "Template shapes: approved channelwise phase-scan templates; no "
         "template bins were retrained.\n"
      << "Fit model: pedestal fixed from samples 0--2; independent amplitude "
         "and time per crystal-12 SiPM; only samples 6--9 enter chi2.\n"
      << "Shift scan: [" << options.shift_min << ',' << options.shift_max
      << "] ADC samples in steps of " << options.shift_step << ".\n"
      << "Calibration: the same estimator is applied to the 16 crystal-12 "
         "phase runs and matched to target "
      << target << ".\n"
      << "Calibration warnings: " << calibration_warnings << "/16.\n\n"
      << "Selected aligned events: " << events.size() << "\n"
      << "Maximum all-[6,9] box closure residual: "
      << maximum_closure_residual << "\n"
      << "Run411 channel fits at shift-grid boundaries: "
      << 100.0 * run_boundary_fraction << "%\n\n"
      << "All [6,9], no ToA resolution: "
      << 100.0 * reference_resolution << "%\n"
      << "All [6,9], central channel-template resolution: "
      << 100.0 * template_resolution << " +/- "
      << 100.0 * template_error << "%\n"
      << "Template fitted mean: " << template_fit.mean << " GeV\n"
      << "Template fit range: [" << template_fit.range_low << ','
      << template_fit.range_high << "] GeV (frozen from all-[6,9]).\n"
      << "Template fit chi2/ndf: " << template_fit.chi2_ndf << "\n";
}

int run(const Options& options) {
  SetErrorHandler(filtered_root_error_handler);
  gROOT->SetBatch(kTRUE);
  gStyle->SetOptStat(0);
  TH1::AddDirectory(kFALSE);
  create_directories(options.output);
  create_directories(
      join_path({options.output, "plots"}));

  pts::StudyOptions phase_options;
  phase_options.mapping = options.mapping;
  phase_options.phase_manifest = options.phase_manifest;
  phase_options.input_template = options.input_template;
  phase_options.aligned_input = options.aligned_input;
  phase_options.policy = options.policy;
  phase_options.neighbor_calibration = options.neighbor_calibration;
  phase_options.template_input = options.template_input;
  phase_options.tree = options.tree;
  phase_options.fit_start = kFitStart;
  phase_options.fit_end = kFitEnd;
  phase_options.shift_min = options.shift_min;
  phase_options.shift_max = options.shift_max;
  phase_options.shift_step = options.shift_step;

  const auto mapping = read_mapping(phase_options.mapping);
  const pts::ReconstructionConfig config =
      pts::load_reconstruction_config(phase_options, mapping);
  const auto phase_starts =
      pts::load_phase_manifest(phase_options.phase_manifest);
  auto templates = std::unique_ptr<
      std::array<pts::TemplateChannel, pts::kDetectorChannels>>(
      new std::array<pts::TemplateChannel, pts::kDetectorChannels>{});
  auto phase_runs = std::unique_ptr<
      std::array<pts::PhaseRunSummary,
                 pts::kCrystals * pts::kPhases>>(
      new std::array<pts::PhaseRunSummary,
                     pts::kCrystals * pts::kPhases>{});
  pst::PhaseOrdering ordering = pst::PhaseOrdering::forward;
  int rotation = 0;
  pts::load_frozen_template_validation(
      phase_options, mapping, *templates, *phase_runs, ordering, rotation);

  const std::vector<double> shifts = pst::make_shift_grid(
      options.shift_min, options.shift_max, options.shift_step);
  const double target =
      load_matched_target(options.matched_calibration);
  const auto calibrations = calibrate_central_templates(
      phase_options, config, mapping, phase_starts, *phase_runs,
      *templates, shifts, target);
  const ReferenceData reference = load_reference(options.reference);

  std::array<std::vector<double>, pts::kSipms> run_shifts;
  std::array<std::vector<double>, pts::kSipms> run_amplitudes;
  std::array<std::vector<double>, pts::kSipms> run_chi2;
  std::array<Example, pts::kSipms> examples;
  double maximum_closure_residual = 0.0;
  const std::vector<EventResult> events = evaluate_run411(
      options, config, *templates, calibrations, shifts, reference,
      run_shifts, run_amplitudes, run_chi2, examples,
      maximum_closure_residual);
  std::vector<double> template_energies;
  template_energies.reserve(events.size());
  for (const EventResult& event : events) {
    template_energies.push_back(event.template_energy);
  }
  const GaussianFitResult template_fit = fit_high_energy_peak(
      template_energies, pts::kFitWindowSigma,
      "run411_short_window_channel_templates", &reference.fit);
  if (!template_fit.valid) {
    throw std::runtime_error(
        "fixed-range Run411 template-energy fit failed");
  }

  write_csv(options, calibrations, run_shifts, run_amplitudes, run_chi2,
            events, target, template_fit, maximum_closure_residual);
  write_summary(options, calibrations, run_shifts, events, target,
                reference.fit, template_fit, maximum_closure_residual);
  draw_outputs(options, *templates, calibrations, run_shifts, examples,
               reference, events, template_fit);

  std::cout << std::setprecision(8)
            << "Run411 all-[6,9] no-ToA / central channel-template "
               "resolution: "
            << 100.0 * reference.fit.sigma / reference.fit.mean << "% / "
            << 100.0 * template_fit.sigma / template_fit.mean << "%\n"
            << "Outputs: " << options.output << '\n';
  return 0;
}

}  // namespace run411_short_template_study

int main(int argc, char** argv) {
  try {
    const auto parsed =
        run411_short_template_study::parse_options(argc, argv);
    if (parsed.second) {
      run411_short_template_study::print_help(argv[0]);
      return 0;
    }
    return run411_short_template_study::run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
