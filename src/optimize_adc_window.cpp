/*
 * Exploratory single-crystal ADC integration-window optimization.
 * For every requested start/width pair it integrates the same clean events,
 * fits all 16 SiPM peaks, and ranks warning-free candidates by mean fractional
 * resolution (then worst channel, width, and start); raw and equalized crystal
 * sums and per-SiPM optima are retained as cross-checks.
 * Inputs: mapping/run-map CSVs and the selected crystal's raw ROOT run.
 * Outputs: per-fit and window-summary CSVs, selected-window tables,
 * window_optimization.root, and PDF/PNG reports under --output.
 * Build/run: `make build/optimize_adc_window`;
 * `./build/optimize_adc_window --help`.
 */
#define ADC_CALIBRATION_NO_MAIN
#include "calibrate_adc.cpp"

#include "adc_window_optimization.hpp"

#include <TBox.h>
#include <TDirectory.h>
#include <TGraph.h>
#include <TMarker.h>

namespace window_optimizer {

using adc_window_optimization::CandidateScore;
using adc_window_optimization::Window;

struct ScanOptions {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string run_map = "config/calibration_runs.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output = "outputs/crystal12_window_scan";
  std::string tree = "events";
  int crystal = 12;
  int scan_start_min = 3;
  int scan_start_max = 7;
  int maximum_width = 15;
  int pedestal_samples = 3;
  double fit_window_sigma = 2.0;
  long long max_events = -1;
  bool output_explicit = false;
  bool make_atlas = true;
};

enum class FitCellStatus : int { invalid = 0, provisional = 1, pass = 2 };

struct ChannelWindowResult {
  MappingRow mapping;
  Moments arithmetic;
  std::vector<double> signals;
  GaussianFitResult fit;
  double relative_resolution = std::numeric_limits<double>::quiet_NaN();
  double charge_fraction = std::numeric_limits<double>::quiet_NaN();

  FitCellStatus status() const {
    if (!fit.valid) {
      return FitCellStatus::invalid;
    }
    return fit_quality_warning(fit) ? FitCellStatus::provisional
                                    : FitCellStatus::pass;
  }
};

struct WindowResult {
  Window window;
  std::vector<ChannelWindowResult> channels;
  std::vector<double> raw_sum_signals;
  std::vector<double> equalized_sum_signals;
  GaussianFitResult raw_sum_fit;
  GaussianFitResult equalized_sum_fit;
  int valid_channels = 0;
  int recommended_channels = 0;
  double mean_resolution = std::numeric_limits<double>::quiet_NaN();
  double median_resolution = std::numeric_limits<double>::quiet_NaN();
  double trimmed_mean_resolution = std::numeric_limits<double>::quiet_NaN();
  double p90_resolution = std::numeric_limits<double>::quiet_NaN();
  double worst_resolution = std::numeric_limits<double>::quiet_NaN();
  double mean_charge_fraction = std::numeric_limits<double>::quiet_NaN();
  double raw_sum_resolution = std::numeric_limits<double>::quiet_NaN();
  double equalized_sum_resolution = std::numeric_limits<double>::quiet_NaN();
  bool eligible = false;
  bool equalized_sum_eligible = false;
  bool selected_common = false;
  bool selected_equalized_sum = false;
  bool current_window = false;
  bool near_optimal = false;
  int primary_rank = -1;
};

struct ScanOutcome {
  std::vector<WindowResult> windows;
  std::vector<GaussianFitResult> full_recorded_fits;
  std::vector<int> sipm_best_window_ids;
  int common_best_window_id = -1;
  int equalized_sum_best_window_id = -1;
  int median_best_window_id = -1;
  int current_window_id = -1;
};

void print_scan_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --mapping FILE          Detector mapping CSV\n"
      << "  --run-map FILE          CSV with run,crystal columns\n"
      << "  --input-template PATH   printf-style ROOT input path\n"
      << "  --output DIR            Dedicated scan output directory\n"
      << "  --tree NAME             Input TTree name (default: events)\n"
      << "  --crystal N             Crystal to optimize (default: 12)\n"
      << "  --scan-start-min N      Lowest first sample (default: 3)\n"
      << "  --scan-start-max N      Highest first sample (default: 7)\n"
      << "  --max-width N           Maximum inclusive width (default: 15)\n"
      << "  --pedestal-samples N    Average ADC samples [0,N-1] (default: 3)\n"
      << "  --fit-window-sigma X    Gaussian half-range (default: 2.0)\n"
      << "  --max-events N          Diagnostic event limit; -1 means all\n"
      << "  --atlas MODE            all or none (default: all)\n"
      << "  --help                  Show this help\n\n"
      << "The primary optimum minimizes the mean Gaussian sigma/mean over all "
         "16 SiPMs and requires all 16 fits to be warning-free.\n";
}

std::pair<ScanOptions, bool> parse_scan_options(const int argc, char** argv) {
  ScanOptions options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--mapping") {
      options.mapping = require_value(argc, argv, index);
    } else if (argument == "--run-map") {
      options.run_map = require_value(argc, argv, index);
    } else if (argument == "--input-template") {
      options.input_template = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
      options.output_explicit = true;
    } else if (argument == "--tree") {
      options.tree = require_value(argc, argv, index);
    } else if (argument == "--crystal") {
      options.crystal = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--scan-start-min") {
      options.scan_start_min =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--scan-start-max") {
      options.scan_start_max =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--max-width") {
      options.maximum_width =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--pedestal-samples") {
      options.pedestal_samples =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--fit-window-sigma") {
      options.fit_window_sigma =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.max_events = std::stoll(require_value(argc, argv, index));
    } else if (argument == "--atlas") {
      const std::string mode = require_value(argc, argv, index);
      if (mode == "all") {
        options.make_atlas = true;
      } else if (mode == "none") {
        options.make_atlas = false;
      } else {
        throw std::runtime_error("--atlas must be all or none");
      }
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (options.crystal < 0 || options.crystal >= 25) {
    throw std::runtime_error("--crystal must be between 0 and 24");
  }
  adc_calibration::validate_pedestal_samples(options.pedestal_samples,
                                              options.scan_start_min);
  (void)adc_window_optimization::enumerate_windows(
      options.scan_start_min, options.scan_start_max, options.maximum_width);
  if (options.fit_window_sigma < 1.0 || options.fit_window_sigma > 4.0) {
    throw std::runtime_error("--fit-window-sigma must be between 1 and 4");
  }
  if (options.max_events == 0 || options.max_events < -1) {
    throw std::runtime_error("--max-events must be positive or -1");
  }
  if (options.max_events >= 0 && !options.output_explicit) {
    throw std::runtime_error(
        "a diagnostic --max-events scan requires an explicit --output");
  }
  return {options, help};
}

RunSpec find_crystal_run(const std::vector<RunSpec>& runs, const int crystal) {
  for (const auto& run : runs) {
    if (run.crystal == crystal) {
      return run;
    }
  }
  throw std::runtime_error("run map has no entry for crystal " +
                           std::to_string(crystal));
}

std::vector<ChannelData> make_crystal_channels(
    const std::vector<MappingRow>& mapping, const int crystal) {
  std::vector<ChannelData> channels;
  channels.reserve(kSipmsPerCrystal);
  for (const auto& row : mapping) {
    if (row.crystal == crystal) {
      ChannelData channel;
      channel.map = row;
      channels.push_back(std::move(channel));
    }
  }
  if (channels.size() != kSipmsPerCrystal) {
    throw std::runtime_error("selected crystal does not have 16 mapped SiPMs");
  }
  return channels;
}

double mean_of(const std::vector<double>& values) {
  return values.empty()
             ? std::numeric_limits<double>::quiet_NaN()
             : std::accumulate(values.begin(), values.end(), 0.0) /
                   static_cast<double>(values.size());
}

double trimmed_mean(std::vector<double> values) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  std::sort(values.begin(), values.end());
  const std::size_t trim = values.size() >= 10U ? 1U : 0U;
  return std::accumulate(values.begin() + static_cast<long>(trim),
                         values.end() - static_cast<long>(trim), 0.0) /
         static_cast<double>(values.size() - 2U * trim);
}

double relative_resolution(const GaussianFitResult& fit) {
  return fit.valid && fit.mean > 0.0
             ? fit.sigma / fit.mean
             : std::numeric_limits<double>::quiet_NaN();
}

std::string fit_label(const GaussianFitResult& fit) {
  if (!fit.valid) {
    return "INVALID";
  }
  return fit_quality_warning(fit) ? "PROVISIONAL" : "PASS";
}

ScanOutcome scan_windows(const ScanOptions& options,
                         const RunResult& run,
                         const std::vector<ChannelData>& source_channels) {
  ScanOutcome outcome;
  const std::vector<Window> configurations =
      adc_window_optimization::enumerate_windows(
          options.scan_start_min, options.scan_start_max,
          options.maximum_width);
  outcome.windows.reserve(configurations.size());
  for (const auto& configuration : configurations) {
    WindowResult result;
    result.window = configuration;
    result.channels.reserve(kSipmsPerCrystal);
    for (const std::size_t source_index : run.channels) {
      ChannelWindowResult channel;
      channel.mapping = source_channels[source_index].map;
      channel.signals.reserve(static_cast<std::size_t>(run.selected_events));
      result.channels.push_back(std::move(channel));
    }
    result.raw_sum_signals.reserve(static_cast<std::size_t>(run.selected_events));
    result.equalized_sum_signals.reserve(
        static_cast<std::size_t>(run.selected_events));
    outcome.windows.push_back(std::move(result));
  }

  std::vector<std::vector<double>> full_recorded_signals(kSipmsPerCrystal);
  for (auto& signals : full_recorded_signals) {
    signals.reserve(static_cast<std::size_t>(run.selected_events));
  }
  for (std::size_t sipm_index = 0; sipm_index < run.channels.size();
       ++sipm_index) {
    const auto& source = source_channels[run.channels[sipm_index]];
    if (source.map.sipm != static_cast<int>(sipm_index) ||
        source.event_waveforms.size() !=
            static_cast<std::size_t>(run.selected_events)) {
      throw std::runtime_error("waveform/SiPM alignment failure in window scan");
    }
    for (const auto& waveform : source.event_waveforms) {
      full_recorded_signals[sipm_index].push_back(
          adc_calibration::integrate_signal(
              waveform.data(), options.scan_start_min,
              adc_calibration::kNumSamples - 1, options.pedestal_samples));
      for (auto& result : outcome.windows) {
        const double signal = adc_calibration::integrate_signal(
            waveform.data(), result.window.start, result.window.end,
            options.pedestal_samples);
        result.channels[sipm_index].signals.push_back(signal);
        result.channels[sipm_index].arithmetic.add(signal);
      }
    }
  }

  outcome.full_recorded_fits.resize(kSipmsPerCrystal);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    outcome.full_recorded_fits[static_cast<std::size_t>(sipm)] =
        fit_high_energy_peak(
            full_recorded_signals[static_cast<std::size_t>(sipm)],
            options.fit_window_sigma,
            "window_scan_full_recorded_sipm" + std::to_string(sipm));
  }

  for (auto& result : outcome.windows) {
    std::vector<double> resolutions;
    std::vector<double> charge_fractions;
    resolutions.reserve(kSipmsPerCrystal);
    charge_fractions.reserve(kSipmsPerCrystal);
    for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
      auto& channel = result.channels[static_cast<std::size_t>(sipm)];
      const std::string fit_name =
          "window_scan_w" + std::to_string(result.window.id) + "_s" +
          std::to_string(result.window.start) + "_n" +
          std::to_string(result.window.width) + "_sipm" +
          std::to_string(sipm);
      channel.fit = fit_high_energy_peak(
          channel.signals, options.fit_window_sigma, fit_name);
      channel.relative_resolution = relative_resolution(channel.fit);
      if (channel.fit.valid) {
        ++result.valid_channels;
        resolutions.push_back(channel.relative_resolution);
        if (!fit_quality_warning(channel.fit)) {
          ++result.recommended_channels;
        }
      }
      const auto& reference =
          outcome.full_recorded_fits[static_cast<std::size_t>(sipm)];
      if (channel.fit.valid && reference.valid && reference.mean > 0.0) {
        channel.charge_fraction = channel.fit.mean / reference.mean;
        charge_fractions.push_back(channel.charge_fraction);
      }
    }

    if (!resolutions.empty()) {
      result.mean_resolution = mean_of(resolutions);
      result.median_resolution = quantile(resolutions, 0.5);
      result.trimmed_mean_resolution = trimmed_mean(resolutions);
      result.p90_resolution = quantile(resolutions, 0.9);
      result.worst_resolution =
          *std::max_element(resolutions.begin(), resolutions.end());
    }
    result.mean_charge_fraction = mean_of(charge_fractions);
    result.eligible = result.recommended_channels == kSipmsPerCrystal;

    const std::size_t events = result.channels.front().signals.size();
    bool can_equalize = result.valid_channels == kSipmsPerCrystal;
    std::vector<double> fitted_means;
    fitted_means.reserve(kSipmsPerCrystal);
    for (const auto& channel : result.channels) {
      fitted_means.push_back(channel.fit.mean);
    }
    for (std::size_t event = 0; event < events; ++event) {
      std::vector<double> channel_signals;
      channel_signals.reserve(kSipmsPerCrystal);
      double raw_sum = 0.0;
      for (const auto& channel : result.channels) {
        if (channel.signals.size() != events) {
          throw std::runtime_error("candidate signal/event alignment failure");
        }
        raw_sum += channel.signals[event];
        channel_signals.push_back(channel.signals[event]);
      }
      result.raw_sum_signals.push_back(raw_sum);
      if (can_equalize) {
        result.equalized_sum_signals.push_back(
            adc_window_optimization::equalized_sum(channel_signals,
                                                    fitted_means));
      }
    }
    const std::string sum_prefix =
        "window_scan_sum_w" + std::to_string(result.window.id);
    result.raw_sum_fit = fit_high_energy_peak(
        result.raw_sum_signals, options.fit_window_sigma, sum_prefix + "_raw");
    result.raw_sum_resolution = relative_resolution(result.raw_sum_fit);
    if (can_equalize) {
      result.equalized_sum_fit = fit_high_energy_peak(
          result.equalized_sum_signals, options.fit_window_sigma,
          sum_prefix + "_equalized");
      result.equalized_sum_resolution =
          relative_resolution(result.equalized_sum_fit);
    }
    result.equalized_sum_eligible =
        result.eligible && result.equalized_sum_fit.valid &&
        !fit_quality_warning(result.equalized_sum_fit);
    result.current_window = result.window.start == 3 && result.window.end == 10;
    if (result.current_window) {
      outcome.current_window_id = result.window.id;
    }
    std::cout << "Window " << std::setw(2) << result.window.id << ": ["
              << result.window.start << ',' << result.window.end << "] width "
              << result.window.width << ", pass "
              << result.recommended_channels << "/16, mean sigma/mu "
              << result.mean_resolution << std::endl;
  }

  std::vector<CandidateScore> common_scores;
  std::vector<CandidateScore> median_scores;
  std::vector<CandidateScore> sum_scores;
  common_scores.reserve(outcome.windows.size());
  median_scores.reserve(outcome.windows.size());
  sum_scores.reserve(outcome.windows.size());
  for (const auto& result : outcome.windows) {
    common_scores.push_back({result.window.id, result.window.start,
                             result.window.width, result.eligible,
                             result.mean_resolution, result.worst_resolution});
    median_scores.push_back({result.window.id, result.window.start,
                             result.window.width, result.eligible,
                             result.median_resolution, result.worst_resolution});
    sum_scores.push_back({result.window.id, result.window.start,
                          result.window.width, result.equalized_sum_eligible,
                          result.equalized_sum_resolution,
                          result.equalized_sum_resolution});
  }
  outcome.common_best_window_id =
      adc_window_optimization::select_best_candidate(common_scores);
  outcome.median_best_window_id =
      adc_window_optimization::select_best_candidate(median_scores);
  outcome.equalized_sum_best_window_id =
      adc_window_optimization::select_best_candidate(sum_scores);
  if (outcome.common_best_window_id < 0) {
    throw std::runtime_error(
        "no integration window has 16 warning-free channel fits");
  }

  auto& common_best =
      outcome.windows[static_cast<std::size_t>(outcome.common_best_window_id)];
  common_best.selected_common = true;
  if (outcome.equalized_sum_best_window_id >= 0) {
    outcome.windows[static_cast<std::size_t>(
        outcome.equalized_sum_best_window_id)]
        .selected_equalized_sum = true;
  }
  for (auto& result : outcome.windows) {
    result.near_optimal =
        result.eligible && result.mean_resolution <=
                               1.005 * common_best.mean_resolution;
  }

  std::vector<std::pair<double, int>> ranked;
  for (const auto& result : outcome.windows) {
    if (result.eligible) {
      ranked.push_back({result.mean_resolution, result.window.id});
    }
  }
  std::sort(ranked.begin(), ranked.end());
  for (std::size_t rank = 0; rank < ranked.size(); ++rank) {
    outcome.windows[static_cast<std::size_t>(ranked[rank].second)].primary_rank =
        static_cast<int>(rank + 1U);
  }

  outcome.sipm_best_window_ids.assign(kSipmsPerCrystal, -1);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    std::vector<CandidateScore> sipm_scores;
    sipm_scores.reserve(outcome.windows.size());
    for (const auto& result : outcome.windows) {
      const auto& channel = result.channels[static_cast<std::size_t>(sipm)];
      sipm_scores.push_back(
          {result.window.id, result.window.start, result.window.width,
           channel.status() == FitCellStatus::pass,
           channel.relative_resolution, channel.relative_resolution});
    }
    outcome.sipm_best_window_ids[static_cast<std::size_t>(sipm)] =
        adc_window_optimization::select_best_candidate(sipm_scores);
  }
  return outcome;
}

void append_fit_csv(std::ostream& output, const GaussianFitResult& fit) {
  output << static_cast<int>(fit.valid) << ','
         << static_cast<int>(fit_quality_warning(fit)) << ',' << fit.status << ','
         << fit.covariance_status << ',' << static_cast<int>(fit.mean_at_limit)
         << ',' << static_cast<int>(fit.sigma_at_limit) << ',' << fit.entries
         << ',' << fit.entries_in_range << ',' << fit.peak_seed << ','
         << fit.sigma_seed << ',' << fit.mean << ',' << fit.mean_error << ','
         << fit.sigma << ',' << fit.sigma_error << ','
         << relative_resolution(fit) << ',' << fit.chi2_ndf << ','
         << fit.range_low << ',' << fit.range_high;
}

void write_csv_outputs(const ScanOptions& options,
                       const RunResult& run,
                       const ScanOutcome& outcome) {
  std::ofstream fits(join_path({options.output, "window_fits.csv"}));
  fits << "run,crystal,window_id,start,width,end,sipm,channel,FPGA,ASIC,"
          "Connector,status,arithmetic_mean,arithmetic_rms,charge_fraction_full,"
          "fit_valid,fit_quality_warning,fit_status,fit_covariance_status,"
          "fit_mean_at_limit,fit_sigma_at_limit,fit_entries,"
          "fit_entries_in_range,fit_peak_seed,fit_sigma_seed,fit_mean,"
          "fit_mean_error,fit_sigma,fit_sigma_error,sigma_over_mean,"
          "fit_chi2_ndf,fit_range_low,fit_range_high,selected_sipm_best,"
          "selected_common_best,current_window\n";
  fits << std::setprecision(12);
  for (const auto& result : outcome.windows) {
    for (std::size_t sipm = 0; sipm < result.channels.size(); ++sipm) {
      const auto& channel = result.channels[sipm];
      fits << run.spec.run << ',' << run.spec.crystal << ',' << result.window.id
           << ',' << result.window.start << ',' << result.window.width << ','
           << result.window.end << ',' << channel.mapping.sipm << ','
           << channel.mapping.channel << ',' << channel.mapping.fpga << ','
           << channel.mapping.asic << ',' << channel.mapping.connector << ','
           << fit_label(channel.fit) << ',' << channel.arithmetic.mean() << ','
           << channel.arithmetic.rms() << ',' << channel.charge_fraction << ',';
      append_fit_csv(fits, channel.fit);
      fits << ','
           << static_cast<int>(outcome.sipm_best_window_ids[sipm] ==
                               result.window.id)
           << ',' << static_cast<int>(result.selected_common) << ','
           << static_cast<int>(result.current_window) << '\n';
    }
  }

  std::ofstream summary_csv(
      join_path({options.output, "window_summary.csv"}));
  summary_csv
      << "run,crystal,window_id,start,width,end,valid_channels,"
         "recommended_channels,eligible,primary_rank,selected_common_best,"
         "near_optimal,current_window,mean_sigma_over_mean,"
         "median_sigma_over_mean,trimmed_mean_sigma_over_mean,"
         "p90_sigma_over_mean,worst_sigma_over_mean,mean_charge_fraction_full,"
         "raw_sum_fit_valid,raw_sum_fit_warning,raw_sum_fit_mean,"
         "raw_sum_fit_sigma,raw_sum_sigma_over_mean,"
         "equalized_sum_fit_valid,equalized_sum_fit_warning,"
         "equalized_sum_fit_mean,equalized_sum_fit_sigma,"
         "equalized_sum_sigma_over_mean,equalized_sum_eligible,"
         "selected_equalized_sum_best\n";
  summary_csv << std::setprecision(12);
  for (const auto& result : outcome.windows) {
    summary_csv
        << run.spec.run << ',' << run.spec.crystal << ',' << result.window.id
        << ',' << result.window.start << ',' << result.window.width << ','
        << result.window.end << ',' << result.valid_channels << ','
        << result.recommended_channels << ',' << static_cast<int>(result.eligible)
        << ',' << result.primary_rank << ','
        << static_cast<int>(result.selected_common) << ','
        << static_cast<int>(result.near_optimal) << ','
        << static_cast<int>(result.current_window) << ','
        << result.mean_resolution << ',' << result.median_resolution << ','
        << result.trimmed_mean_resolution << ',' << result.p90_resolution << ','
        << result.worst_resolution << ',' << result.mean_charge_fraction << ','
        << static_cast<int>(result.raw_sum_fit.valid) << ','
        << static_cast<int>(fit_quality_warning(result.raw_sum_fit)) << ','
        << result.raw_sum_fit.mean << ',' << result.raw_sum_fit.sigma << ','
        << result.raw_sum_resolution << ','
        << static_cast<int>(result.equalized_sum_fit.valid) << ','
        << static_cast<int>(fit_quality_warning(result.equalized_sum_fit)) << ','
        << result.equalized_sum_fit.mean << ','
        << result.equalized_sum_fit.sigma << ','
        << result.equalized_sum_resolution << ','
        << static_cast<int>(result.equalized_sum_eligible) << ','
        << static_cast<int>(result.selected_equalized_sum) << '\n';
  }

  std::ofstream best_csv(join_path({options.output, "sipm_best_windows.csv"}));
  best_csv << "run,crystal,sipm,channel,window_id,start,width,end,fit_mean,"
              "fit_sigma,sigma_over_mean,charge_fraction_full\n";
  best_csv << std::setprecision(12);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    const int window_id =
        outcome.sipm_best_window_ids[static_cast<std::size_t>(sipm)];
    if (window_id < 0) {
      continue;
    }
    const auto& result = outcome.windows[static_cast<std::size_t>(window_id)];
    const auto& channel = result.channels[static_cast<std::size_t>(sipm)];
    best_csv << run.spec.run << ',' << run.spec.crystal << ',' << sipm << ','
             << channel.mapping.channel << ',' << window_id << ','
             << result.window.start << ',' << result.window.width << ','
             << result.window.end << ',' << channel.fit.mean << ','
             << channel.fit.sigma << ',' << channel.relative_resolution << ','
             << channel.charge_fraction << '\n';
  }
}

void write_text_summary(const ScanOptions& options,
                        const RunResult& run,
                        const ScanOutcome& outcome) {
  const auto& best = outcome.windows[static_cast<std::size_t>(
      outcome.common_best_window_id)];
  std::ofstream output(join_path({options.output, "summary.txt"}));
  output << std::setprecision(8)
         << "ADC integration-window optimization\n"
         << "run: " << run.spec.run << '\n'
         << "crystal: " << run.spec.crystal << '\n'
         << "input: " << run.input_file << '\n'
         << "tree: " << options.tree << '\n'
         << "pedestal: mean ADC samples 0-" << options.pedestal_samples - 1
         << '\n'
         << "scan: start " << options.scan_start_min << " to "
         << options.scan_start_max << ", width 1 to "
         << options.maximum_width << " when end <= 19\n"
         << "configurations: " << outcome.windows.size() << '\n'
         << "selected events: " << run.selected_events << '/'
         << run.processed_entries << '\n'
         << "reject num_samples: " << run.reject_num_samples << '\n'
         << "reject bad channel: " << run.reject_bad_channel << '\n'
         << "reject ToT: " << run.reject_tot << '\n'
         << "reject hamming: " << run.reject_hamming << '\n'
         << "reject ADC saturation: " << run.reject_saturation << '\n'
         << "primary criterion: minimum arithmetic mean of the 16 fitted "
            "Gaussian sigma/mean values\n"
         << "eligibility: all 16 channel fits valid and warning-free\n"
         << "full-charge reference: [" << options.scan_start_min
         << ",19]\n"
         << "best common window: id " << best.window.id << " start "
         << best.window.start << " width " << best.window.width << " end "
         << best.window.end << '\n'
         << "best mean sigma/mean: " << best.mean_resolution << '\n'
         << "best median sigma/mean: " << best.median_resolution << '\n'
         << "best p90 sigma/mean: " << best.p90_resolution << '\n'
         << "best worst-channel sigma/mean: " << best.worst_resolution << '\n'
         << "best mean fitted-charge fraction: " << best.mean_charge_fraction
         << '\n';
  if (outcome.current_window_id >= 0) {
    const auto& current = outcome.windows[static_cast<std::size_t>(
        outcome.current_window_id)];
    output << "current [3,10] mean sigma/mean: "
           << current.mean_resolution << '\n'
           << "current [3,10] median sigma/mean: "
           << current.median_resolution << '\n'
           << "relative mean-resolution improvement: "
           << 1.0 - best.mean_resolution / current.mean_resolution << '\n';
  }
  if (outcome.median_best_window_id >= 0) {
    const auto& median = outcome.windows[static_cast<std::size_t>(
        outcome.median_best_window_id)];
    output << "median-score best: id " << median.window.id << " ["
           << median.window.start << ',' << median.window.end << "] width "
           << median.window.width << " median sigma/mean "
           << median.median_resolution << '\n';
  }
  if (outcome.equalized_sum_best_window_id >= 0) {
    const auto& sum = outcome.windows[static_cast<std::size_t>(
        outcome.equalized_sum_best_window_id)];
    output << "equalized-sum best: id " << sum.window.id << " ["
           << sum.window.start << ',' << sum.window.end << "] width "
           << sum.window.width << " sigma/mean "
           << sum.equalized_sum_resolution << '\n';
  }
  output << "near-optimal windows (within 0.5% of best mean score):\n";
  for (const auto& result : outcome.windows) {
    if (result.near_optimal) {
      output << "  id " << result.window.id << " [" << result.window.start
             << ',' << result.window.end << "] width " << result.window.width
             << " mean " << result.mean_resolution << " median "
             << result.median_resolution << " charge fraction "
             << result.mean_charge_fraction << '\n';
    }
  }
  output << "per-SiPM warning-free minima:\n";
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    const int id = outcome.sipm_best_window_ids[static_cast<std::size_t>(sipm)];
    if (id < 0) {
      output << "  SiPM " << sipm << ": none\n";
      continue;
    }
    const auto& result = outcome.windows[static_cast<std::size_t>(id)];
    const auto& channel = result.channels[static_cast<std::size_t>(sipm)];
    output << "  SiPM " << sipm << ": id " << id << " ["
           << result.window.start << ',' << result.window.end << "] width "
           << result.window.width << " sigma/mean "
           << channel.relative_resolution << '\n';
  }
}

void write_root_trees(TFile& output,
                      const RunResult& run_result,
                      const ScanOutcome& outcome) {
  output.cd();
  TTree fits("window_fits", "Per-SiPM Gaussian fits for integration windows");
  Int_t run = run_result.spec.run, crystal = run_result.spec.crystal;
  Int_t window_id = 0, start = 0, width = 0, end = 0;
  Int_t sipm = 0, channel = 0, fit_status = 0, covariance_status = 0;
  Bool_t fit_valid = false, fit_warning = false;
  Bool_t mean_at_limit = false, sigma_at_limit = false;
  Bool_t selected_sipm_best = false, selected_common = false;
  Bool_t current_window = false;
  ULong64_t entries = 0, entries_in_range = 0;
  Double_t arithmetic_mean = 0.0, arithmetic_rms = 0.0;
  Double_t charge_fraction = 0.0, peak_seed = 0.0, sigma_seed = 0.0;
  Double_t fit_mean = 0.0, fit_mean_error = 0.0, fit_sigma = 0.0;
  Double_t fit_sigma_error = 0.0, sigma_over_mean = 0.0, chi2_ndf = 0.0;
  Double_t range_low = 0.0, range_high = 0.0;
#define SCAN_BRANCH(name, address, leaf) fits.Branch(name, address, leaf)
  SCAN_BRANCH("run", &run, "run/I");
  SCAN_BRANCH("crystal", &crystal, "crystal/I");
  SCAN_BRANCH("window_id", &window_id, "window_id/I");
  SCAN_BRANCH("start", &start, "start/I");
  SCAN_BRANCH("width", &width, "width/I");
  SCAN_BRANCH("end", &end, "end/I");
  SCAN_BRANCH("sipm", &sipm, "sipm/I");
  SCAN_BRANCH("channel", &channel, "channel/I");
  SCAN_BRANCH("fit_valid", &fit_valid, "fit_valid/O");
  SCAN_BRANCH("fit_quality_warning", &fit_warning,
              "fit_quality_warning/O");
  SCAN_BRANCH("fit_status", &fit_status, "fit_status/I");
  SCAN_BRANCH("fit_covariance_status", &covariance_status,
              "fit_covariance_status/I");
  SCAN_BRANCH("fit_mean_at_limit", &mean_at_limit, "fit_mean_at_limit/O");
  SCAN_BRANCH("fit_sigma_at_limit", &sigma_at_limit,
              "fit_sigma_at_limit/O");
  SCAN_BRANCH("entries", &entries, "entries/l");
  SCAN_BRANCH("entries_in_range", &entries_in_range, "entries_in_range/l");
  SCAN_BRANCH("arithmetic_mean", &arithmetic_mean, "arithmetic_mean/D");
  SCAN_BRANCH("arithmetic_rms", &arithmetic_rms, "arithmetic_rms/D");
  SCAN_BRANCH("charge_fraction_full", &charge_fraction,
              "charge_fraction_full/D");
  SCAN_BRANCH("fit_peak_seed", &peak_seed, "fit_peak_seed/D");
  SCAN_BRANCH("fit_sigma_seed", &sigma_seed, "fit_sigma_seed/D");
  SCAN_BRANCH("fit_mean", &fit_mean, "fit_mean/D");
  SCAN_BRANCH("fit_mean_error", &fit_mean_error, "fit_mean_error/D");
  SCAN_BRANCH("fit_sigma", &fit_sigma, "fit_sigma/D");
  SCAN_BRANCH("fit_sigma_error", &fit_sigma_error, "fit_sigma_error/D");
  SCAN_BRANCH("sigma_over_mean", &sigma_over_mean, "sigma_over_mean/D");
  SCAN_BRANCH("fit_chi2_ndf", &chi2_ndf, "fit_chi2_ndf/D");
  SCAN_BRANCH("fit_range_low", &range_low, "fit_range_low/D");
  SCAN_BRANCH("fit_range_high", &range_high, "fit_range_high/D");
  SCAN_BRANCH("selected_sipm_best", &selected_sipm_best,
              "selected_sipm_best/O");
  SCAN_BRANCH("selected_common_best", &selected_common,
              "selected_common_best/O");
  SCAN_BRANCH("current_window", &current_window, "current_window/O");
#undef SCAN_BRANCH
  for (const auto& result : outcome.windows) {
    window_id = result.window.id;
    start = result.window.start;
    width = result.window.width;
    end = result.window.end;
    selected_common = result.selected_common;
    current_window = result.current_window;
    for (std::size_t index = 0; index < result.channels.size(); ++index) {
      const auto& data = result.channels[index];
      const auto& fit = data.fit;
      sipm = data.mapping.sipm;
      channel = data.mapping.channel;
      fit_valid = fit.valid;
      fit_warning = fit_quality_warning(fit);
      fit_status = fit.status;
      covariance_status = fit.covariance_status;
      mean_at_limit = fit.mean_at_limit;
      sigma_at_limit = fit.sigma_at_limit;
      entries = fit.entries;
      entries_in_range = fit.entries_in_range;
      arithmetic_mean = data.arithmetic.mean();
      arithmetic_rms = data.arithmetic.rms();
      charge_fraction = data.charge_fraction;
      peak_seed = fit.peak_seed;
      sigma_seed = fit.sigma_seed;
      fit_mean = fit.mean;
      fit_mean_error = fit.mean_error;
      fit_sigma = fit.sigma;
      fit_sigma_error = fit.sigma_error;
      sigma_over_mean = data.relative_resolution;
      chi2_ndf = fit.chi2_ndf;
      range_low = fit.range_low;
      range_high = fit.range_high;
      selected_sipm_best =
          outcome.sipm_best_window_ids[index] == result.window.id;
      fits.Fill();
    }
  }
  fits.Write();

  TTree summary("window_summary", "Aggregate integration-window metrics");
  Int_t valid_channels = 0, recommended_channels = 0, primary_rank = -1;
  Bool_t eligible = false, selected_best = false, near_optimal = false;
  Bool_t selected_sum = false;
  Double_t mean_resolution = 0.0, median_resolution = 0.0;
  Double_t trimmed_resolution = 0.0, p90_resolution = 0.0;
  Double_t worst_resolution = 0.0, mean_charge_fraction = 0.0;
  Double_t raw_sum_resolution = 0.0, equalized_sum_resolution = 0.0;
  summary.Branch("run", &run, "run/I");
  summary.Branch("crystal", &crystal, "crystal/I");
  summary.Branch("window_id", &window_id, "window_id/I");
  summary.Branch("start", &start, "start/I");
  summary.Branch("width", &width, "width/I");
  summary.Branch("end", &end, "end/I");
  summary.Branch("valid_channels", &valid_channels, "valid_channels/I");
  summary.Branch("recommended_channels", &recommended_channels,
                 "recommended_channels/I");
  summary.Branch("eligible", &eligible, "eligible/O");
  summary.Branch("primary_rank", &primary_rank, "primary_rank/I");
  summary.Branch("selected_common_best", &selected_best,
                 "selected_common_best/O");
  summary.Branch("selected_equalized_sum_best", &selected_sum,
                 "selected_equalized_sum_best/O");
  summary.Branch("near_optimal", &near_optimal, "near_optimal/O");
  summary.Branch("current_window", &current_window, "current_window/O");
  summary.Branch("mean_sigma_over_mean", &mean_resolution,
                 "mean_sigma_over_mean/D");
  summary.Branch("median_sigma_over_mean", &median_resolution,
                 "median_sigma_over_mean/D");
  summary.Branch("trimmed_mean_sigma_over_mean", &trimmed_resolution,
                 "trimmed_mean_sigma_over_mean/D");
  summary.Branch("p90_sigma_over_mean", &p90_resolution,
                 "p90_sigma_over_mean/D");
  summary.Branch("worst_sigma_over_mean", &worst_resolution,
                 "worst_sigma_over_mean/D");
  summary.Branch("mean_charge_fraction_full", &mean_charge_fraction,
                 "mean_charge_fraction_full/D");
  summary.Branch("raw_sum_sigma_over_mean", &raw_sum_resolution,
                 "raw_sum_sigma_over_mean/D");
  summary.Branch("equalized_sum_sigma_over_mean", &equalized_sum_resolution,
                 "equalized_sum_sigma_over_mean/D");
  for (const auto& result : outcome.windows) {
    window_id = result.window.id;
    start = result.window.start;
    width = result.window.width;
    end = result.window.end;
    valid_channels = result.valid_channels;
    recommended_channels = result.recommended_channels;
    eligible = result.eligible;
    primary_rank = result.primary_rank;
    selected_best = result.selected_common;
    selected_sum = result.selected_equalized_sum;
    near_optimal = result.near_optimal;
    current_window = result.current_window;
    mean_resolution = result.mean_resolution;
    median_resolution = result.median_resolution;
    trimmed_resolution = result.trimmed_mean_resolution;
    p90_resolution = result.p90_resolution;
    worst_resolution = result.worst_resolution;
    mean_charge_fraction = result.mean_charge_fraction;
    raw_sum_resolution = result.raw_sum_resolution;
    equalized_sum_resolution = result.equalized_sum_resolution;
    summary.Fill();
  }
  summary.Write();
}

const WindowResult& window_by_id(const ScanOutcome& outcome,
                                 const int window_id) {
  if (window_id < 0 ||
      window_id >= static_cast<int>(outcome.windows.size()) ||
      outcome.windows[static_cast<std::size_t>(window_id)].window.id !=
          window_id) {
    throw std::runtime_error("invalid integration-window identifier");
  }
  return outcome.windows[static_cast<std::size_t>(window_id)];
}

std::pair<double, double> resolution_color_range(const ScanOutcome& outcome) {
  std::vector<double> values;
  values.reserve(outcome.windows.size() * kSipmsPerCrystal);
  for (const auto& result : outcome.windows) {
    for (const auto& channel : result.channels) {
      if (std::isfinite(channel.relative_resolution)) {
        values.push_back(100.0 * channel.relative_resolution);
      }
    }
  }
  if (values.empty()) {
    return {0.0, 1.0};
  }
  const double low = quantile(values, 0.01);
  const double high = quantile(values, 0.99);
  const double padding = 0.04 * std::max(0.01, high - low);
  return {low - padding, high + padding};
}

void style_scan_map(TH2D& histogram, const double minimum,
                    const double maximum) {
  histogram.SetStats(false);
  histogram.GetXaxis()->SetTitle("First integrated sample");
  histogram.GetYaxis()->SetTitle("Number of integrated samples");
  for (int bin = 1; bin <= histogram.GetNbinsX(); ++bin) {
    histogram.GetXaxis()->SetBinLabel(
        bin, std::to_string(static_cast<int>(
                 std::lround(histogram.GetXaxis()->GetBinCenter(bin))))
                 .c_str());
  }
  for (int bin = 1; bin <= histogram.GetNbinsY(); ++bin) {
    histogram.GetYaxis()->SetBinLabel(
        bin, std::to_string(static_cast<int>(
                 std::lround(histogram.GetYaxis()->GetBinCenter(bin))))
                 .c_str());
  }
  histogram.GetXaxis()->CenterLabels();
  histogram.GetYaxis()->CenterLabels();
  histogram.GetZaxis()->SetTitleOffset(1.25);
  if (std::isfinite(minimum) && std::isfinite(maximum) && maximum > minimum) {
    histogram.SetMinimum(minimum);
    histogram.SetMaximum(maximum);
  }
}

void draw_unavailable_cells(const ScanOptions& options) {
  for (int start = options.scan_start_min; start <= options.scan_start_max;
       ++start) {
    for (int width = 1; width <= options.maximum_width; ++width) {
      if (start + width - 1 < adc_calibration::kNumSamples) {
        continue;
      }
      TBox unavailable(start - 0.5, width - 0.5, start + 0.5, width + 0.5);
      unavailable.SetFillColor(kGray + 1);
      unavailable.SetFillStyle(3004);
      unavailable.SetLineColor(kGray + 2);
      unavailable.DrawClone("same");
    }
  }
}

void draw_window_marker(const WindowResult& result, const int style,
                        const int color, const double size) {
  TMarker marker(result.window.start, result.window.width, style);
  marker.SetMarkerColor(color);
  marker.SetMarkerSize(size);
  marker.DrawClone("same");
}

void fill_aggregate_map(TH2D& histogram,
                        const ScanOutcome& outcome,
                        const int metric) {
  for (const auto& result : outcome.windows) {
    double value = std::numeric_limits<double>::quiet_NaN();
    switch (metric) {
      case 0:
        value = 100.0 * result.mean_resolution;
        break;
      case 1:
        value = 100.0 * result.median_resolution;
        break;
      case 2:
        value = 100.0 * result.worst_resolution;
        break;
      case 3:
        value = static_cast<double>(result.recommended_channels);
        break;
      case 4:
        value = 100.0 * result.mean_charge_fraction;
        break;
      case 5:
        value = 100.0 * result.equalized_sum_resolution;
        break;
      default:
        throw std::runtime_error("unknown aggregate-map metric");
    }
    if (std::isfinite(value)) {
      histogram.SetBinContent(
          histogram.GetXaxis()->FindBin(result.window.start),
          histogram.GetYaxis()->FindBin(result.window.width), value);
    }
  }
}

void draw_aggregate_maps(TFile& output,
                         const ScanOptions& options,
                         const RunResult& run,
                         const ScanOutcome& outcome,
                         ReportWriter& report) {
  output.cd();
  const std::string name = "window_scan_aggregate_crystal" +
                           std::to_string(run.spec.crystal);
  TCanvas canvas(name.c_str(), name.c_str(), 1800, 1050);
  canvas.Divide(3, 2, 0.01, 0.01);
  const std::array<std::string, 6> titles = {{
      "Mean of 16 SiPM Gaussian resolutions;First sample;Width;Mean #sigma/#mu (%)",
      "Median of 16 SiPM Gaussian resolutions;First sample;Width;Median #sigma/#mu (%)",
      "Worst SiPM Gaussian resolution;First sample;Width;Worst #sigma/#mu (%)",
      "Warning-free Gaussian fits;First sample;Width;Passing SiPMs",
      "Fitted charge relative to [3,19];First sample;Width;Mean charge fraction (%)",
      "Equalized 16-SiPM sum resolution;First sample;Width;Sum #sigma/#mu (%)"}};
  for (int metric = 0; metric < 6; ++metric) {
    canvas.cd(metric + 1);
    gPad->SetRightMargin(0.16);
    gPad->SetGrid();
    TH2D histogram(
        (name + "_metric" + std::to_string(metric)).c_str(),
        ("Crystal " + std::to_string(run.spec.crystal) + ", run " +
         std::to_string(run.spec.run) + ": " + titles[metric])
            .c_str(),
        options.scan_start_max - options.scan_start_min + 1,
        options.scan_start_min - 0.5, options.scan_start_max + 0.5,
        options.maximum_width, 0.5, options.maximum_width + 0.5);
    fill_aggregate_map(histogram, outcome, metric);
    style_scan_map(histogram, std::numeric_limits<double>::quiet_NaN(),
                   std::numeric_limits<double>::quiet_NaN());
    if (metric == 3) {
      histogram.SetMinimum(0.0);
      histogram.SetMaximum(16.0);
    }
    histogram.DrawCopy("COLZ TEXT");
    draw_unavailable_cells(options);
    const auto& best = window_by_id(outcome, outcome.common_best_window_id);
    draw_window_marker(best, 29, kMagenta + 2, 2.0);
    if (outcome.current_window_id >= 0) {
      draw_window_marker(window_by_id(outcome, outcome.current_window_id), 25,
                         kBlack, 1.6);
    }
    histogram.Write();
  }
  report.save(canvas,
              join_path({options.output, "plots", "window_summary",
                         "aggregate_maps.png"}));
}

void draw_sipm_resolution_maps(TFile& output,
                               const ScanOptions& options,
                               const RunResult& run,
                               const ScanOutcome& outcome,
                               ReportWriter& report) {
  output.cd();
  const std::string name = "window_scan_sipm_maps_crystal" +
                           std::to_string(run.spec.crystal);
  TCanvas canvas(name.c_str(), name.c_str(), 2000, 1500);
  canvas.Divide(4, 4, 0.003, 0.003);
  const auto color_range = resolution_color_range(outcome);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    canvas.cd(sipm + 1);
    gPad->SetRightMargin(0.15);
    gPad->SetGrid();
    const auto& first_channel = outcome.windows.front().channels[
        static_cast<std::size_t>(sipm)];
    TH2D histogram(
        (name + "_sipm" + std::to_string(sipm)).c_str(),
        ("Crystal " + std::to_string(run.spec.crystal) + ", SiPM " +
         std::to_string(sipm) + ", ch " +
         std::to_string(first_channel.mapping.channel) +
         ";First sample;Width;#sigma/#mu (%)")
            .c_str(),
        options.scan_start_max - options.scan_start_min + 1,
        options.scan_start_min - 0.5, options.scan_start_max + 0.5,
        options.maximum_width, 0.5, options.maximum_width + 0.5);
    for (const auto& result : outcome.windows) {
      const auto& channel = result.channels[static_cast<std::size_t>(sipm)];
      if (std::isfinite(channel.relative_resolution)) {
        histogram.SetBinContent(
            histogram.GetXaxis()->FindBin(result.window.start),
            histogram.GetYaxis()->FindBin(result.window.width),
            100.0 * channel.relative_resolution);
      }
    }
    style_scan_map(histogram, color_range.first, color_range.second);
    histogram.GetXaxis()->SetTitleSize(0.045);
    histogram.GetYaxis()->SetTitleSize(0.045);
    histogram.GetZaxis()->SetTitleSize(0.042);
    histogram.DrawCopy("COLZ");
    draw_unavailable_cells(options);
    for (const auto& result : outcome.windows) {
      const auto status =
          result.channels[static_cast<std::size_t>(sipm)].status();
      if (status == FitCellStatus::pass) {
        continue;
      }
      TBox warning(result.window.start - 0.45, result.window.width - 0.45,
                   result.window.start + 0.45, result.window.width + 0.45);
      warning.SetFillStyle(0);
      warning.SetLineWidth(2);
      warning.SetLineColor(status == FitCellStatus::provisional ? kOrange + 7
                                                                : kRed + 1);
      warning.DrawClone("same");
    }
    if (outcome.current_window_id >= 0) {
      draw_window_marker(window_by_id(outcome, outcome.current_window_id), 25,
                         kBlack, 1.25);
    }
    draw_window_marker(window_by_id(outcome, outcome.common_best_window_id), 24,
                       kRed + 1, 1.35);
    const int personal_id =
        outcome.sipm_best_window_ids[static_cast<std::size_t>(sipm)];
    if (personal_id >= 0) {
      draw_window_marker(window_by_id(outcome, personal_id), 29, kMagenta + 2,
                         1.45);
    }
    histogram.Write();
  }
  report.save(canvas,
              join_path({options.output, "plots", "window_summary",
                         "sipm_resolution_maps.png"}));
}

void draw_resolution_matrix(TFile& output,
                            const ScanOptions& options,
                            const RunResult& run,
                            const ScanOutcome& outcome,
                            ReportWriter& report) {
  output.cd();
  const std::string name = "window_scan_resolution_matrix_crystal" +
                           std::to_string(run.spec.crystal);
  TCanvas canvas(name.c_str(), name.c_str(), 1900, 850);
  canvas.SetRightMargin(0.14);
  canvas.SetBottomMargin(0.16);
  TH2D matrix(
      name.c_str(),
      ("Crystal " + std::to_string(run.spec.crystal) + ", run " +
       std::to_string(run.spec.run) +
       ": per-SiPM resolution by window;Window configuration ID;SiPM;#sigma/#mu (%)")
          .c_str(),
      static_cast<int>(outcome.windows.size()), -0.5,
      static_cast<double>(outcome.windows.size()) - 0.5, kSipmsPerCrystal,
      -0.5, kSipmsPerCrystal - 0.5);
  for (const auto& result : outcome.windows) {
    for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
      matrix.SetBinContent(
          result.window.id + 1, sipm + 1,
          100.0 * result.channels[static_cast<std::size_t>(sipm)]
                      .relative_resolution);
    }
  }
  const auto range = resolution_color_range(outcome);
  matrix.SetMinimum(range.first);
  matrix.SetMaximum(range.second);
  matrix.SetStats(false);
  matrix.Draw("COLZ");
  int previous_start = outcome.windows.front().window.start;
  for (const auto& result : outcome.windows) {
    if (result.window.start == previous_start) {
      continue;
    }
    TLine separator(result.window.id - 0.5, -0.5, result.window.id - 0.5,
                    kSipmsPerCrystal - 0.5);
    separator.SetLineColor(kBlack);
    separator.SetLineStyle(2);
    separator.DrawClone();
    previous_start = result.window.start;
  }
  const auto& best = window_by_id(outcome, outcome.common_best_window_id);
  TBox best_box(best.window.id - 0.48, -0.48, best.window.id + 0.48,
                kSipmsPerCrystal - 0.52);
  best_box.SetFillStyle(0);
  best_box.SetLineColor(kMagenta + 2);
  best_box.SetLineWidth(3);
  best_box.DrawClone();
  if (outcome.current_window_id >= 0) {
    const auto& current = window_by_id(outcome, outcome.current_window_id);
    TBox current_box(current.window.id - 0.42, -0.42,
                     current.window.id + 0.42, kSipmsPerCrystal - 0.58);
    current_box.SetFillStyle(0);
    current_box.SetLineColor(kBlack);
    current_box.SetLineWidth(2);
    current_box.DrawClone();
  }
  TLatex note;
  note.SetNDC();
  note.SetTextSize(0.030);
  note.DrawLatex(0.12, 0.025,
                 "Window IDs are ordered by start, then width; exact [start,end] values are in window_summary.csv");
  matrix.Write();
  report.save(canvas,
              join_path({options.output, "plots", "window_summary",
                         "resolution_matrix.png"}));
}

void draw_window_comparison(TFile& output,
                            const ScanOptions& options,
                            const RunResult& run,
                            const ScanOutcome& outcome,
                            ReportWriter& report) {
  output.cd();
  const std::string name = "window_scan_comparison_crystal" +
                           std::to_string(run.spec.crystal);
  TCanvas canvas(name.c_str(), name.c_str(), 1700, 850);
  canvas.Divide(2, 1, 0.01, 0.01);
  const auto& best = window_by_id(outcome, outcome.common_best_window_id);
  const WindowResult* current = outcome.current_window_id >= 0
                                    ? &window_by_id(outcome,
                                                    outcome.current_window_id)
                                    : nullptr;
  canvas.cd(1);
  gPad->SetGridy();
  TH1D common((name + "_common").c_str(),
              ("Crystal " + std::to_string(run.spec.crystal) +
               ": Gaussian resolution;SiPM;#sigma/#mu (%)")
                  .c_str(),
              kSipmsPerCrystal, -0.5, kSipmsPerCrystal - 0.5);
  TH1D current_hist((name + "_current").c_str(), common.GetTitle(),
                    kSipmsPerCrystal, -0.5, kSipmsPerCrystal - 0.5);
  TH1D personal((name + "_personal").c_str(), common.GetTitle(),
                kSipmsPerCrystal, -0.5, kSipmsPerCrystal - 0.5);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    common.SetBinContent(
        sipm + 1,
        100.0 * best.channels[static_cast<std::size_t>(sipm)]
                    .relative_resolution);
    if (current != nullptr) {
      current_hist.SetBinContent(
          sipm + 1,
          100.0 * current->channels[static_cast<std::size_t>(sipm)]
                      .relative_resolution);
    }
    const int personal_id =
        outcome.sipm_best_window_ids[static_cast<std::size_t>(sipm)];
    if (personal_id >= 0) {
      personal.SetBinContent(
          sipm + 1,
          100.0 * window_by_id(outcome, personal_id)
                      .channels[static_cast<std::size_t>(sipm)]
                      .relative_resolution);
    }
  }
  common.SetStats(false);
  common.SetLineColor(kRed + 1);
  common.SetMarkerColor(kRed + 1);
  common.SetMarkerStyle(20);
  common.SetLineWidth(2);
  current_hist.SetLineColor(kBlack);
  current_hist.SetMarkerColor(kBlack);
  current_hist.SetMarkerStyle(24);
  current_hist.SetLineWidth(2);
  personal.SetLineColor(kMagenta + 2);
  personal.SetMarkerColor(kMagenta + 2);
  personal.SetMarkerStyle(29);
  personal.SetLineWidth(2);
  common.SetMinimum(0.95 * std::min(common.GetMinimum(0.0),
                                    current == nullptr
                                        ? common.GetMinimum(0.0)
                                        : current_hist.GetMinimum(0.0)));
  common.SetMaximum(1.12 * std::max(common.GetMaximum(),
                                    current == nullptr
                                        ? common.GetMaximum()
                                        : current_hist.GetMaximum()));
  common.Draw("LP");
  if (current != nullptr) {
    current_hist.Draw("LP same");
  }
  personal.Draw("LP same");
  TLegend legend(0.15, 0.68, 0.88, 0.88);
  legend.SetBorderSize(0);
  std::ostringstream best_label;
  best_label << "Common best [" << best.window.start << ',' << best.window.end
             << "]";
  legend.AddEntry(&common, best_label.str().c_str(), "lp");
  if (current != nullptr) {
    legend.AddEntry(&current_hist, "Current [3,10]", "lp");
  }
  legend.AddEntry(&personal, "Per-SiPM minimum", "lp");
  legend.Draw();
  common.Write();
  current_hist.Write();
  personal.Write();

  canvas.cd(2);
  gPad->SetGridy();
  TH1D charge((name + "_charge").c_str(),
              ("Crystal " + std::to_string(run.spec.crystal) +
               ": fitted charge retained by common best;SiPM;#mu_{window}/#mu_{[3,19]} (%)")
                  .c_str(),
              kSipmsPerCrystal, -0.5, kSipmsPerCrystal - 0.5);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    charge.SetBinContent(
        sipm + 1,
        100.0 * best.channels[static_cast<std::size_t>(sipm)].charge_fraction);
  }
  charge.SetStats(false);
  charge.SetFillColor(kAzure - 9);
  charge.SetLineColor(kAzure + 2);
  charge.SetMinimum(0.0);
  charge.SetMaximum(110.0);
  charge.Draw("hist text");
  TLine full(-0.5, 100.0, kSipmsPerCrystal - 0.5, 100.0);
  full.SetLineStyle(2);
  full.SetLineColor(kBlack);
  full.DrawClone();
  charge.Write();
  report.save(canvas,
              join_path({options.output, "plots", "window_summary",
                         "selected_window_comparison.png"}));
}

void draw_signal_pad(const std::string& object_prefix,
                     const int crystal,
                     const int run,
                     const WindowResult& result,
                     const int sipm,
                     TFile& output) {
  const auto& channel = result.channels[static_cast<std::size_t>(sipm)];
  const auto& values = channel.signals;
  double low = quantile(values, 0.001);
  double high = quantile(values, 0.999);
  if (channel.fit.valid) {
    low = std::min(low, channel.fit.range_low);
    high = std::max(high, channel.fit.range_high);
  }
  const double span = std::max(1.0, high - low);
  low -= 0.03 * span;
  high += 0.03 * span;
  const std::string base = object_prefix + "_sipm" + std::to_string(sipm);
  TH1D histogram(
      (base + "_signal").c_str(),
      ("C" + std::to_string(crystal) + " run " + std::to_string(run) +
       ", SiPM " + std::to_string(sipm) + " ch " +
       std::to_string(channel.mapping.channel) + ", [" +
       std::to_string(result.window.start) + ',' +
       std::to_string(result.window.end) + "] (w=" +
       std::to_string(result.window.width) + ");Integrated ADC;Normalized events")
          .c_str(),
      90, low, high);
  for (const double value : values) {
    histogram.Fill(value);
  }
  const double integral = histogram.Integral();
  if (integral > 0.0) {
    histogram.Scale(1.0 / integral);
  }
  histogram.SetStats(false);
  histogram.SetFillColorAlpha(kAzure - 9, 0.75);
  histogram.SetLineColor(kAzure + 2);
  histogram.SetLineWidth(1);
  histogram.SetMaximum(1.28 * histogram.GetMaximum());
  histogram.DrawCopy("hist");
  if (channel.fit.valid) {
    TF1 model((base + "_fit_counts").c_str(), "gaus", channel.fit.range_low,
              channel.fit.range_high);
    model.SetParameters(channel.fit.amplitude, channel.fit.mean,
                        channel.fit.sigma);
    output.cd();
    model.Write();
    TF1 display((base + "_fit_display").c_str(), "gaus",
                channel.fit.range_low, channel.fit.range_high);
    const double display_amplitude =
        integral > 0.0 && channel.fit.histogram_bin_width > 0.0
            ? channel.fit.amplitude * histogram.GetBinWidth(1) /
                  (channel.fit.histogram_bin_width * integral)
            : 0.0;
    display.SetParameters(display_amplitude, channel.fit.mean,
                          channel.fit.sigma);
    display.SetLineColor(kMagenta + 2);
    display.SetLineWidth(3);
    display.DrawCopy("same");
    for (const double boundary : {channel.fit.range_low,
                                  channel.fit.range_high}) {
      TLine line(boundary, 0.0, boundary, histogram.GetMaximum());
      line.SetLineColor(kMagenta + 2);
      line.SetLineStyle(3);
      line.DrawClone();
    }
  }
  TLatex label;
  label.SetNDC();
  label.SetTextSize(0.042);
  std::ostringstream text;
  if (channel.fit.valid) {
    text << "#mu=" << std::fixed << std::setprecision(1) << channel.fit.mean
         << ", #sigma/#mu=" << std::setprecision(2)
         << 100.0 * channel.relative_resolution << "%";
    label.DrawLatex(0.14, 0.84, text.str().c_str());
    text.str("");
    text.clear();
    text << "#chi^{2}/ndf=" << std::fixed << std::setprecision(2)
         << channel.fit.chi2_ndf << "  " << fit_label(channel.fit);
    label.SetTextColor(channel.status() == FitCellStatus::pass
                           ? kGreen + 3
                           : kOrange + 7);
    label.DrawLatex(0.14, 0.77, text.str().c_str());
  } else {
    label.SetTextColor(kRed + 1);
    text << "INVALID fit, status " << channel.fit.status;
    label.DrawLatex(0.14, 0.82, text.str().c_str());
  }
  output.cd();
  histogram.Write();
}

void draw_signal_canvas(TFile& output,
                        const ScanOptions& options,
                        const RunResult& run,
                        const ScanOutcome& outcome,
                        const std::vector<int>& window_ids,
                        const std::string& name,
                        const std::string& png,
                        ReportWriter& report) {
  (void)options;
  if (window_ids.size() != kSipmsPerCrystal) {
    throw std::runtime_error("signal canvas requires one window per SiPM");
  }
  output.cd();
  TCanvas canvas(name.c_str(), name.c_str(), 1800, 1300);
  canvas.Divide(4, 4, 0.002, 0.002);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    canvas.cd(sipm + 1);
    gPad->SetGridy();
    const auto& result = window_by_id(
        outcome, window_ids[static_cast<std::size_t>(sipm)]);
    draw_signal_pad(name, run.spec.crystal, run.spec.run, result, sipm,
                    output);
  }
  report.save(canvas, png);
}

std::vector<int> repeated_window(const int window_id) {
  return std::vector<int>(kSipmsPerCrystal, window_id);
}

void make_summary_report(TFile& output,
                         const ScanOptions& options,
                         const RunResult& run,
                         const ScanOutcome& outcome) {
  ReportWriter report(
      join_path({options.output, "window_optimization_report.pdf"}));
  draw_aggregate_maps(output, options, run, outcome, report);
  draw_sipm_resolution_maps(output, options, run, outcome, report);
  draw_resolution_matrix(output, options, run, outcome, report);
  draw_window_comparison(output, options, run, outcome, report);
  draw_signal_canvas(
      output, options, run, outcome,
      repeated_window(outcome.common_best_window_id),
      "signals_common_best_crystal" + std::to_string(run.spec.crystal),
      join_path({options.output, "plots", "window_summary",
                 "signals_common_best.png"}),
      report);
  if (outcome.current_window_id >= 0 &&
      outcome.current_window_id != outcome.common_best_window_id) {
    draw_signal_canvas(
        output, options, run, outcome,
        repeated_window(outcome.current_window_id),
        "signals_current_crystal" + std::to_string(run.spec.crystal),
        join_path({options.output, "plots", "window_summary",
                   "signals_current_3_10.png"}),
        report);
  }
  draw_signal_canvas(
      output, options, run, outcome, outcome.sipm_best_window_ids,
      "signals_sipm_best_crystal" + std::to_string(run.spec.crystal),
      join_path({options.output, "plots", "window_summary",
                 "signals_sipm_best.png"}),
      report);
  report.finish();
}

void make_signal_atlas(TFile& output,
                       const ScanOptions& options,
                       const RunResult& run,
                       const ScanOutcome& outcome) {
  if (!options.make_atlas) {
    return;
  }
  ReportWriter report(join_path({options.output, "signal_fit_atlas.pdf"}));
  for (const auto& result : outcome.windows) {
    std::ostringstream stem;
    stem << "window_" << std::setw(2) << std::setfill('0') << result.window.id
         << "_s" << result.window.start << "_w" << result.window.width
         << "_e" << result.window.end;
    draw_signal_canvas(
        output, options, run, outcome, repeated_window(result.window.id),
        "signals_" + stem.str() + "_crystal" +
            std::to_string(run.spec.crystal),
        join_path({options.output, "plots", "signals", stem.str() + ".png"}),
        report);
  }
  report.finish();
}

int run_window_optimization(const ScanOptions& options) {
  const auto mapping = read_mapping(options.mapping);
  const auto run_map = read_run_map(options.run_map);
  const RunSpec run_spec = find_crystal_run(run_map, options.crystal);
  std::vector<ChannelData> channels =
      make_crystal_channels(mapping, options.crystal);

  Options processing;
  processing.mapping = options.mapping;
  processing.run_map = options.run_map;
  processing.input_template = options.input_template;
  processing.output = options.output;
  processing.tree = options.tree;
  processing.window_start = 3;
  processing.window_end = 10;
  processing.pedestal_samples = options.pedestal_samples;
  processing.fit_window_sigma = options.fit_window_sigma;
  processing.max_events = options.max_events;
  processing.only_run = run_spec.run;
  processing.output_explicit = true;

  create_directories(options.output);
  create_directories(join_path({options.output, "plots", "signals"}));
  create_directories(join_path({options.output, "plots", "window_summary"}));
  const RunResult run = process_run(processing, run_spec, channels);
  const ScanOutcome outcome = scan_windows(options, run, channels);
  write_csv_outputs(options, run, outcome);
  write_text_summary(options, run, outcome);

  const std::string root_path =
      join_path({options.output, "window_optimization.root"});
  TFile output(root_path.c_str(), "RECREATE",
               "ADC integration-window optimization", 4);
  if (output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_trees(output, run, outcome);
  make_summary_report(output, options, run, outcome);
  make_signal_atlas(output, options, run, outcome);
  output.Write();
  output.Close();

  const auto& best = window_by_id(outcome, outcome.common_best_window_id);
  std::cout << "Best common window for crystal " << run.spec.crystal << ": ["
            << best.window.start << ',' << best.window.end << "] (width "
            << best.window.width << "), mean sigma/mu "
            << best.mean_resolution << '\n'
            << "Outputs written to " << options.output << std::endl;
  return 0;
}

}  // namespace window_optimizer

int main(int argc, char** argv) {
  try {
    const auto parsed = window_optimizer::parse_scan_options(argc, argv);
    if (parsed.second) {
      window_optimizer::print_scan_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    gStyle->SetPaintTextFormat(".3g");
    TH1::AddDirectory(kFALSE);
    return window_optimizer::run_window_optimization(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
