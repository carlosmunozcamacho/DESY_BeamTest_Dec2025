/**
 * @file optimize_shared_time_estimator.cpp
 * @brief Compare shared-time waveform fits across the channels of one crystal.
 *
 * Inputs are mapped raw signal, confirmation, and pedestal ROOT runs together
 * with the configured shift grid and fit window.  Outputs include candidate,
 * channel, and event-time CSV tables plus a ROOT file, PDF report, plots, and
 * summary text beneath `--output`.
 *
 * Build/run from the project root with
 * `make build/optimize_shared_time_estimator` and
 * `./run_shared_time_estimator_optimization.sh [options]`.  This split-sample
 * timing-estimator optimization is diagnostic and is not the nominal waveform
 * or energy reconstruction.
 */
#define WAVEFORM_ESTIMATOR_NO_MAIN
#include "optimize_waveform_estimator.cpp"

#include "shared_time_estimator.hpp"

#include <TGraph.h>

namespace shared_time_study {

namespace ws = waveform_estimator_study;
namespace st = shared_time_estimator;

constexpr int kChannels = 16;

enum class TimeMode : int { inclusive = 0, leave_one_out = 1 };

struct Options {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output = "outputs/crystal12_shared_time_estimator";
  std::string tree = "events";
  int training_run = 397;
  int confirmation_run = 411;
  int pedestal_run = 430;
  int crystal = 12;
  int pedestal_samples = 3;
  int box_start = 3;
  int box_end = 16;
  int stored_template_start = 3;
  int stored_template_end = 19;
  int fit_start = 4;
  int fit_end = 18;
  int macroblock_width = 200;
  double shift_min = -1.0;
  double shift_max = 1.0;
  double shift_step = 0.05;
  double fit_window_sigma = 2.0;
  long long max_events = -1;
  bool output_explicit = false;
};

struct Config {
  int id = -1;
  std::string key;
  std::string label;
  ws::NoiseModel noise_model = ws::NoiseModel::white;
  double shrinkage = 0.0;
  TimeMode time_mode = TimeMode::inclusive;
};

struct ProfileBank {
  Config config;
  std::vector<double> shifts;
  st::ShiftProfileModels models_by_shift;
  std::vector<std::vector<std::vector<double>>> shifted_templates;
};

struct TimeRecord {
  int run = -1;
  std::uint32_t event_number = 0;
  ws::DataSplit split = ws::DataSplit::training;
  double inclusive_shift = 0.0;
  bool inclusive_boundary = false;
  double loo_mean = 0.0;
  double loo_rms = 0.0;
  int loo_boundary_channels = 0;
};

struct ChannelResult {
  MappingRow mapping;
  std::array<std::vector<double>, ws::kSplitCount> values;
  std::array<GaussianFitResult, ws::kSplitCount> fits;
  std::array<double, ws::kSplitCount> resolution{};
  std::array<double, ws::kSplitCount> pedestal_rms{};
  std::vector<double> confirmation_values;
  GaussianFitResult confirmation_fit;
  double confirmation_resolution = std::numeric_limits<double>::quiet_NaN();
  double confirmation_pedestal_rms = std::numeric_limits<double>::quiet_NaN();
};

struct Evaluation {
  std::string category;
  Config config;
  std::vector<ChannelResult> channels;
  std::array<double, ws::kSplitCount> mean_resolution{};
  std::array<int, ws::kSplitCount> recommended_fits{};
  std::array<double, ws::kSplitCount> mean_pedestal_rms{};
  double confirmation_mean_resolution = std::numeric_limits<double>::quiet_NaN();
  int confirmation_recommended_fits = 0;
  double confirmation_mean_pedestal_rms =
      std::numeric_limits<double>::quiet_NaN();
  std::vector<TimeRecord> time_records;
  bool tuning_eligible = false;
  bool selected_on_tuning = false;
  bool validation_confirmed = false;
  bool lockbox_evaluated = false;
  bool confirmation_evaluated = false;
};

std::string require_argument(const int argc, char** argv, int& index) {
  return require_value(argc, argv, index);
}

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --mapping FILE              Detector mapping CSV\n"
      << "  --input-template PATH       printf-style ROOT input path\n"
      << "  --output DIR                Dedicated output directory\n"
      << "  --tree NAME                 Input TTree (default: events)\n"
      << "  --training-run N            Training/selection run (default: 397)\n"
      << "  --confirmation-run N        Independent run (default: 411)\n"
      << "  --pedestal-run N            Noise run (default: 430)\n"
      << "  --crystal N                 Crystal (default: 12)\n"
      << "  --fit-start N               Shared-fit first sample (default: 4)\n"
      << "  --fit-end N                 Shared-fit last sample (default: 18)\n"
      << "  --shift-min X               Minimum template shift (default: -1)\n"
      << "  --shift-max X               Maximum template shift (default: +1)\n"
      << "  --shift-step X              Shift grid step (default: 0.05)\n"
      << "  --macroblock-width N        Run397 split block width (default: 200)\n"
      << "  --fit-window-sigma X        Gaussian half-range (default: 2)\n"
      << "  --max-events N              Diagnostic event limit; -1 means all\n"
      << "  --help                      Show help\n\n"
      << "Templates and noise are trained only on Run397/Run430 training blocks. "
         "Configuration selection uses Run397 tuning, validation confirms it, "
         "the old Run397 lockbox is exploratory, and Run411 is independent.\n";
}

std::pair<Options, bool> parse_options(const int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--mapping") {
      options.mapping = require_argument(argc, argv, index);
    } else if (argument == "--input-template") {
      options.input_template = require_argument(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_argument(argc, argv, index);
      options.output_explicit = true;
    } else if (argument == "--tree") {
      options.tree = require_argument(argc, argv, index);
    } else if (argument == "--training-run") {
      options.training_run = parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--confirmation-run") {
      options.confirmation_run =
          parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--pedestal-run") {
      options.pedestal_run = parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--crystal") {
      options.crystal = parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--fit-start") {
      options.fit_start = parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--fit-end") {
      options.fit_end = parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--shift-min") {
      options.shift_min = parse_double(require_argument(argc, argv, index), argument);
    } else if (argument == "--shift-max") {
      options.shift_max = parse_double(require_argument(argc, argv, index), argument);
    } else if (argument == "--shift-step") {
      options.shift_step = parse_double(require_argument(argc, argv, index), argument);
    } else if (argument == "--macroblock-width") {
      options.macroblock_width =
          parse_int(require_argument(argc, argv, index), argument);
    } else if (argument == "--fit-window-sigma") {
      options.fit_window_sigma =
          parse_double(require_argument(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.max_events = std::stoll(require_argument(argc, argv, index));
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (options.crystal < 0 || options.crystal >= 25) {
    throw std::runtime_error("--crystal must be in [0,24]");
  }
  if (options.fit_start <= options.stored_template_start ||
      options.fit_end >= options.stored_template_end ||
      options.fit_end < options.fit_start) {
    throw std::runtime_error(
        "fit window must lie strictly inside stored template samples 3-19");
  }
  if (!(options.shift_step > 0.0) || options.shift_min > options.shift_max ||
      options.shift_min < -1.0 || options.shift_max > 1.0) {
    throw std::runtime_error("invalid shift grid; supported range is [-1,+1]");
  }
  if (options.macroblock_width <= 0) {
    throw std::runtime_error("--macroblock-width must be positive");
  }
  if (options.max_events == 0 || options.max_events < -1) {
    throw std::runtime_error("--max-events must be positive or -1");
  }
  if (options.max_events >= 0 && !options.output_explicit) {
    throw std::runtime_error("--max-events requires an explicit --output");
  }
  return {options, help};
}

ws::StudyOptions waveform_options(const Options& options) {
  ws::StudyOptions result;
  result.mapping = options.mapping;
  result.input_template = options.input_template;
  result.output = options.output;
  result.tree = options.tree;
  result.signal_run = options.training_run;
  result.pedestal_run = options.pedestal_run;
  result.crystal = options.crystal;
  result.pedestal_samples = options.pedestal_samples;
  result.box_start = options.box_start;
  result.box_end = options.box_end;
  result.fit_start = options.stored_template_start;
  result.fit_end = options.stored_template_end;
  result.macroblock_width = options.macroblock_width;
  result.fit_window_sigma = options.fit_window_sigma;
  result.max_events = options.max_events;
  result.output_explicit = true;
  return result;
}

std::vector<double> shifts(const Options& options) {
  std::vector<double> result;
  const int count = static_cast<int>(
      std::floor((options.shift_max - options.shift_min) / options.shift_step +
                 0.5));
  for (int index = 0; index <= count; ++index) {
    result.push_back(options.shift_min + index * options.shift_step);
  }
  if (std::abs(result.back() - options.shift_max) > 1.0e-9) {
    result.push_back(options.shift_max);
  }
  return result;
}

std::vector<Config> make_configs() {
  std::vector<Config> configs;
  for (const auto model : {ws::NoiseModel::white, ws::NoiseModel::diagonal,
                           ws::NoiseModel::shrink}) {
    const std::vector<double> shrinkages =
        model == ws::NoiseModel::shrink ? std::vector<double>{0.1, 0.5}
                                        : std::vector<double>{0.0};
    for (const double shrinkage : shrinkages) {
      for (const TimeMode mode : {TimeMode::inclusive,
                                  TimeMode::leave_one_out}) {
        std::ostringstream stem;
        if (model == ws::NoiseModel::white) {
          stem << "white";
        } else if (model == ws::NoiseModel::diagonal) {
          stem << "diagonal";
        } else {
          stem << "shrink" << std::fixed << std::setprecision(1) << shrinkage;
        }
        const std::string mode_key =
            mode == TimeMode::inclusive ? "inclusive" : "loo";
        Config config;
        config.id = 100 + static_cast<int>(configs.size());
        config.key = "shared_" + stem.str() + "_" + mode_key;
        config.label = "Shared time, " + stem.str() + ", " + mode_key;
        config.noise_model = model;
        config.shrinkage = shrinkage;
        config.time_mode = mode;
        configs.push_back(std::move(config));
      }
    }
  }
  return configs;
}

double interpolate_template(const ws::LinearModel& model,
                            const double sample,
                            const Options& options) {
  const double position = sample - options.stored_template_start;
  if (position <= 0.0) {
    return model.waveform_template.front();
  }
  const double last = static_cast<double>(model.waveform_template.size() - 1U);
  if (position >= last) {
    return model.waveform_template.back();
  }
  const std::size_t low = static_cast<std::size_t>(std::floor(position));
  const std::size_t high = low + 1U;
  const double fraction = position - static_cast<double>(low);
  return (1.0 - fraction) * model.waveform_template[low] +
         fraction * model.waveform_template[high];
}

std::vector<std::vector<double>> configured_covariance(
    const ws::LinearModel& model,
    const Config& config,
    const Options& options) {
  const int dimension = options.fit_end - options.fit_start + 1;
  std::vector<std::vector<double>> covariance(
      static_cast<std::size_t>(dimension),
      std::vector<double>(static_cast<std::size_t>(dimension), 0.0));
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column < dimension; ++column) {
      const int source_row = options.fit_start + row - options.stored_template_start;
      const int source_column =
          options.fit_start + column - options.stored_template_start;
      if (config.noise_model == ws::NoiseModel::white) {
        covariance[static_cast<std::size_t>(row)]
                  [static_cast<std::size_t>(column)] = row == column ? 1.0 : 0.0;
      } else if (config.noise_model == ws::NoiseModel::diagonal) {
        covariance[static_cast<std::size_t>(row)]
                  [static_cast<std::size_t>(column)] =
            row == column
                ? model.covariance[static_cast<std::size_t>(source_row)]
                                  [static_cast<std::size_t>(source_row)]
                : 0.0;
      } else {
        double value =
            (1.0 - config.shrinkage) *
            model.covariance[static_cast<std::size_t>(source_row)]
                            [static_cast<std::size_t>(source_column)];
        if (row == column) {
          value += config.shrinkage *
                   model.covariance[static_cast<std::size_t>(source_row)]
                                   [static_cast<std::size_t>(source_row)];
        }
        covariance[static_cast<std::size_t>(row)]
                  [static_cast<std::size_t>(column)] = value;
      }
    }
  }
  return covariance;
}

ProfileBank build_profile_bank(const Config& config,
                               const Options& options,
                               const std::vector<ws::LinearModel>& models) {
  ProfileBank bank;
  bank.config = config;
  bank.shifts = shifts(options);
  bank.models_by_shift.resize(bank.shifts.size());
  bank.shifted_templates.resize(bank.shifts.size());
  const int dimension = options.fit_end - options.fit_start + 1;
  for (std::size_t shift_index = 0; shift_index < bank.shifts.size();
       ++shift_index) {
    bank.models_by_shift[shift_index].resize(kChannels);
    bank.shifted_templates[shift_index].resize(kChannels);
    for (int sipm = 0; sipm < kChannels; ++sipm) {
      const auto& model = models[static_cast<std::size_t>(sipm)];
      ws::LinearModel local;
      const int offset =
          options.fit_start - options.stored_template_start;
      local.covariance.assign(
          static_cast<std::size_t>(dimension),
          std::vector<double>(static_cast<std::size_t>(dimension), 0.0));
      for (int row = 0; row < dimension; ++row) {
        for (int column = 0; column < dimension; ++column) {
          local.covariance[static_cast<std::size_t>(row)]
                          [static_cast<std::size_t>(column)] =
              model.covariance[static_cast<std::size_t>(offset + row)]
                              [static_cast<std::size_t>(offset + column)];
        }
      }
      const auto precision =
          ws::precision_matrix(local, config.noise_model, config.shrinkage);
      const auto assumed_covariance =
          configured_covariance(model, config, options);
      std::vector<double> pulse(static_cast<std::size_t>(dimension), 0.0);
      for (int index = 0; index < dimension; ++index) {
        const double recorded_sample = options.fit_start + index;
        pulse[static_cast<std::size_t>(index)] = interpolate_template(
            model, recorded_sample - bank.shifts[shift_index], options);
      }
      bank.shifted_templates[shift_index][static_cast<std::size_t>(sipm)] = pulse;
      const std::vector<double> constant(static_cast<std::size_t>(dimension), 1.0);
      const auto estimator =
          waveform_estimator::make_gls_estimator({pulse, constant}, precision);
      st::ProfileModel profile;
      profile.amplitude_weights = estimator.parameter_weights.front();
      profile.amplitude_information = 1.0 / std::max(
          1.0e-12, ws::quadratic_form(profile.amplitude_weights,
                                     assumed_covariance));
      bank.models_by_shift[shift_index][static_cast<std::size_t>(sipm)] =
          std::move(profile);
    }
  }
  return bank;
}

std::vector<double> fit_samples(const StoredWaveform& waveform,
                                const ws::LinearModel& model,
                                const Options& options) {
  const auto base = ws::feature_vector(waveform, waveform_options(options));
  const int dimension = options.fit_end - options.fit_start + 1;
  std::vector<double> result(static_cast<std::size_t>(dimension), 0.0);
  for (int index = 0; index < dimension; ++index) {
    const int source = options.fit_start + index - options.stored_template_start;
    result[static_cast<std::size_t>(index)] =
        base[static_cast<std::size_t>(source)] -
        model.noise_mean[static_cast<std::size_t>(source)];
  }
  return result;
}

struct TimeChoice {
  std::uint32_t event_number = 0;
  st::SharedTimeFit fit;
};

std::vector<std::vector<double>> event_samples(
    const std::vector<ChannelData>& channels,
    const std::vector<ws::LinearModel>& models,
    const std::size_t event,
    const Options& options) {
  std::vector<std::vector<double>> samples(static_cast<std::size_t>(kChannels));
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    samples[static_cast<std::size_t>(sipm)] = fit_samples(
        channels[static_cast<std::size_t>(sipm)].event_waveforms[event],
        models[static_cast<std::size_t>(sipm)], options);
  }
  return samples;
}

Evaluation empty_evaluation(const std::string& category,
                            const Config& config,
                            const std::vector<ChannelData>& channels) {
  Evaluation result;
  result.category = category;
  result.config = config;
  result.channels.resize(kChannels);
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    result.channels[static_cast<std::size_t>(sipm)].mapping =
        channels[static_cast<std::size_t>(sipm)].map;
    for (int split = 0; split < ws::kSplitCount; ++split) {
      result.channels[static_cast<std::size_t>(sipm)]
          .resolution[static_cast<std::size_t>(split)] =
          std::numeric_limits<double>::quiet_NaN();
      result.channels[static_cast<std::size_t>(sipm)]
          .pedestal_rms[static_cast<std::size_t>(split)] =
          std::numeric_limits<double>::quiet_NaN();
    }
  }
  for (int split = 0; split < ws::kSplitCount; ++split) {
    result.mean_resolution[static_cast<std::size_t>(split)] =
        std::numeric_limits<double>::quiet_NaN();
    result.mean_pedestal_rms[static_cast<std::size_t>(split)] =
        std::numeric_limits<double>::quiet_NaN();
  }
  return result;
}

void finalize_split(Evaluation& evaluation,
                    const Options& options,
                    const ws::DataSplit split) {
  const std::size_t split_index = static_cast<std::size_t>(split);
  const std::size_t tuning_index =
      static_cast<std::size_t>(ws::DataSplit::tuning);
  std::vector<double> resolutions;
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    auto& channel = evaluation.channels[static_cast<std::size_t>(sipm)];
    if (channel.values[split_index].empty()) {
      continue;
    }
    const GaussianFitResult* anchor =
        split >= ws::DataSplit::validation
            ? &channel.fits[tuning_index]
            : nullptr;
    channel.fits[split_index] = fit_high_energy_peak(
        channel.values[split_index], options.fit_window_sigma,
        "shared_" + evaluation.config.key + "_" + ws::split_name(split) +
            "_sipm" + std::to_string(sipm),
        anchor);
    const auto& fit = channel.fits[split_index];
    if (fit.valid && fit.mean > 0.0) {
      channel.resolution[split_index] = fit.sigma / fit.mean;
      resolutions.push_back(channel.resolution[split_index]);
      if (!fit_quality_warning(fit)) {
        ++evaluation.recommended_fits[split_index];
      }
    }
  }
  evaluation.mean_resolution[split_index] = ws::finite_mean(resolutions);
}

void finalize_pedestal_split(Evaluation& evaluation,
                             const ws::DataSplit split,
                             const std::vector<std::vector<double>>& values) {
  const std::size_t split_index = static_cast<std::size_t>(split);
  std::vector<double> rms_values;
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    const double rms = ws::sample_rms(values[static_cast<std::size_t>(sipm)]);
    evaluation.channels[static_cast<std::size_t>(sipm)]
        .pedestal_rms[split_index] = rms;
    rms_values.push_back(rms);
  }
  evaluation.mean_pedestal_rms[split_index] = ws::finite_mean(rms_values);
}

std::pair<Evaluation, Evaluation> evaluate_shared_run397_pair(
    const Options& options,
    const ProfileBank& bank,
    const RunResult& signal_run,
    const std::vector<ChannelData>& signal_channels,
    const RunResult& pedestal_run,
    const std::vector<ChannelData>& pedestal_channels,
    const std::vector<ws::LinearModel>& models,
    const std::array<bool, ws::kSplitCount>& enabled_splits,
    const bool save_times) {
  Config inclusive_config = bank.config;
  inclusive_config.time_mode = TimeMode::inclusive;
  inclusive_config.key = bank.config.key.substr(
      0U, bank.config.key.rfind('_')) + "_inclusive";
  inclusive_config.label = bank.config.label.substr(
      0U, bank.config.label.rfind(',')) + ", inclusive";
  Config loo_config = inclusive_config;
  loo_config.id = inclusive_config.id + 1;
  loo_config.time_mode = TimeMode::leave_one_out;
  loo_config.key = inclusive_config.key.substr(
      0U, inclusive_config.key.rfind('_')) + "_loo";
  loo_config.label = inclusive_config.label.substr(
      0U, inclusive_config.label.rfind(',')) + ", loo";
  Evaluation inclusive =
      empty_evaluation("shared", inclusive_config, signal_channels);
  Evaluation loo = empty_evaluation("shared", loo_config, signal_channels);
  std::array<std::vector<TimeChoice>, ws::kSplitCount> choices;
  for (std::size_t event = 0; event < signal_run.event_numbers.size(); ++event) {
    const ws::DataSplit split = ws::event_split(
        signal_run.event_numbers[event], options.macroblock_width);
    const std::size_t split_index = static_cast<std::size_t>(split);
    if (!enabled_splits[split_index]) {
      continue;
    }
    const auto samples = event_samples(signal_channels, models, event, options);
    const auto fit = st::fit_shared_time(bank.shifts, bank.models_by_shift,
                                         samples, true);
    for (int sipm = 0; sipm < kChannels; ++sipm) {
      inclusive.channels[static_cast<std::size_t>(sipm)]
          .values[split_index]
          .push_back(fit.amplitudes[static_cast<std::size_t>(sipm)]);
      loo.channels[static_cast<std::size_t>(sipm)]
          .values[split_index]
          .push_back(fit.leave_one_out_amplitudes[
              static_cast<std::size_t>(sipm)]);
    }
    choices[split_index].push_back(
        TimeChoice{signal_run.event_numbers[event], fit});
    if (save_times) {
      TimeRecord record;
      record.run = signal_run.spec.run;
      record.event_number = signal_run.event_numbers[event];
      record.split = split;
      record.inclusive_shift = fit.shift;
      record.inclusive_boundary =
          fit.shift_index == 0U || fit.shift_index + 1U == bank.shifts.size();
      record.loo_mean = ws::finite_mean(fit.leave_one_out_shifts);
      double squared = 0.0;
      for (const double value : fit.leave_one_out_shifts) {
        squared += (value - record.loo_mean) * (value - record.loo_mean);
      }
      record.loo_rms =
          std::sqrt(squared / static_cast<double>(fit.leave_one_out_shifts.size()));
      for (const std::size_t index : fit.leave_one_out_shift_indices) {
        record.loo_boundary_channels +=
            index == 0U || index + 1U == bank.shifts.size();
      }
      inclusive.time_records.push_back(record);
      loo.time_records.push_back(record);
    }
  }

  std::array<std::size_t, ws::kSplitCount> ordinal{};
  std::array<std::vector<std::vector<double>>, ws::kSplitCount> inclusive_ped;
  std::array<std::vector<std::vector<double>>, ws::kSplitCount> loo_ped;
  for (int split = 0; split < ws::kSplitCount; ++split) {
    inclusive_ped[static_cast<std::size_t>(split)].resize(kChannels);
    loo_ped[static_cast<std::size_t>(split)].resize(kChannels);
  }
  for (std::size_t event = 0; event < pedestal_run.event_numbers.size(); ++event) {
    const ws::DataSplit split = ws::event_split(
        pedestal_run.event_numbers[event], options.macroblock_width);
    const std::size_t split_index = static_cast<std::size_t>(split);
    if (!enabled_splits[split_index] || choices[split_index].empty()) {
      continue;
    }
    const TimeChoice& paired =
        choices[split_index][ordinal[split_index]++ % choices[split_index].size()];
    const auto samples = event_samples(pedestal_channels, models, event, options);
    for (int sipm = 0; sipm < kChannels; ++sipm) {
      const std::size_t channel = static_cast<std::size_t>(sipm);
      inclusive_ped[split_index][channel].push_back(ws::dot(
          bank.models_by_shift[paired.fit.shift_index][channel]
              .amplitude_weights,
          samples[channel]));
      const std::size_t loo_shift =
          paired.fit.leave_one_out_shift_indices[channel];
      loo_ped[split_index][channel].push_back(ws::dot(
          bank.models_by_shift[loo_shift][channel].amplitude_weights,
          samples[channel]));
    }
  }
  for (int split = 0; split < ws::kSplitCount; ++split) {
    if (!enabled_splits[static_cast<std::size_t>(split)]) {
      continue;
    }
    const auto data_split = static_cast<ws::DataSplit>(split);
    finalize_split(inclusive, options, data_split);
    finalize_split(loo, options, data_split);
    finalize_pedestal_split(inclusive, data_split,
                            inclusive_ped[static_cast<std::size_t>(split)]);
    finalize_pedestal_split(loo, data_split,
                            loo_ped[static_cast<std::size_t>(split)]);
  }
  const std::size_t tuning = static_cast<std::size_t>(ws::DataSplit::tuning);
  inclusive.tuning_eligible = inclusive.recommended_fits[tuning] == kChannels;
  loo.tuning_eligible = loo.recommended_fits[tuning] == kChannels;
  inclusive.lockbox_evaluated =
      enabled_splits[static_cast<std::size_t>(ws::DataSplit::lockbox)];
  loo.lockbox_evaluated = inclusive.lockbox_evaluated;
  return {std::move(inclusive), std::move(loo)};
}

void finalize_confirmation(Evaluation& evaluation, const Options& options) {
  std::vector<double> resolutions;
  std::vector<double> pedestal_rms;
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    auto& channel = evaluation.channels[static_cast<std::size_t>(sipm)];
    channel.confirmation_fit = fit_high_energy_peak(
        channel.confirmation_values, options.fit_window_sigma,
        "confirmation_" + evaluation.config.key + "_sipm" +
            std::to_string(sipm));
    const auto& fit = channel.confirmation_fit;
    if (fit.valid && fit.mean > 0.0) {
      channel.confirmation_resolution = fit.sigma / fit.mean;
      resolutions.push_back(channel.confirmation_resolution);
      if (!fit_quality_warning(fit)) {
        ++evaluation.confirmation_recommended_fits;
      }
    }
    if (std::isfinite(channel.confirmation_pedestal_rms)) {
      pedestal_rms.push_back(channel.confirmation_pedestal_rms);
    }
  }
  evaluation.confirmation_mean_resolution = ws::finite_mean(resolutions);
  evaluation.confirmation_mean_pedestal_rms = ws::finite_mean(pedestal_rms);
  evaluation.confirmation_evaluated = true;
}

std::pair<Evaluation, Evaluation> evaluate_shared_confirmation_pair(
    const Options& options,
    const ProfileBank& bank,
    const RunResult& signal_run,
    const std::vector<ChannelData>& signal_channels,
    const RunResult& pedestal_run,
    const std::vector<ChannelData>& pedestal_channels,
    const std::vector<ws::LinearModel>& models,
    const bool save_times) {
  Config inclusive_config = bank.config;
  inclusive_config.time_mode = TimeMode::inclusive;
  inclusive_config.key = bank.config.key.substr(
      0U, bank.config.key.rfind('_')) + "_inclusive";
  inclusive_config.label = bank.config.label.substr(
      0U, bank.config.label.rfind(',')) + ", inclusive";
  Config loo_config = inclusive_config;
  loo_config.id = inclusive_config.id + 1;
  loo_config.time_mode = TimeMode::leave_one_out;
  loo_config.key = inclusive_config.key.substr(
      0U, inclusive_config.key.rfind('_')) + "_loo";
  loo_config.label = inclusive_config.label.substr(
      0U, inclusive_config.label.rfind(',')) + ", loo";
  Evaluation inclusive =
      empty_evaluation("shared", inclusive_config, signal_channels);
  Evaluation loo = empty_evaluation("shared", loo_config, signal_channels);
  std::vector<TimeChoice> choices;
  choices.reserve(signal_run.event_numbers.size());
  for (std::size_t event = 0; event < signal_run.event_numbers.size(); ++event) {
    const auto samples = event_samples(signal_channels, models, event, options);
    const auto fit = st::fit_shared_time(bank.shifts, bank.models_by_shift,
                                         samples, true);
    for (int sipm = 0; sipm < kChannels; ++sipm) {
      inclusive.channels[static_cast<std::size_t>(sipm)]
          .confirmation_values.push_back(
              fit.amplitudes[static_cast<std::size_t>(sipm)]);
      loo.channels[static_cast<std::size_t>(sipm)]
          .confirmation_values.push_back(
              fit.leave_one_out_amplitudes[static_cast<std::size_t>(sipm)]);
    }
    choices.push_back(TimeChoice{signal_run.event_numbers[event], fit});
    if (save_times) {
      TimeRecord record;
      record.run = signal_run.spec.run;
      record.event_number = signal_run.event_numbers[event];
      record.split = ws::DataSplit::lockbox;
      record.inclusive_shift = fit.shift;
      record.inclusive_boundary =
          fit.shift_index == 0U || fit.shift_index + 1U == bank.shifts.size();
      record.loo_mean = ws::finite_mean(fit.leave_one_out_shifts);
      double squared = 0.0;
      for (const double value : fit.leave_one_out_shifts) {
        squared += (value - record.loo_mean) * (value - record.loo_mean);
      }
      record.loo_rms =
          std::sqrt(squared / static_cast<double>(fit.leave_one_out_shifts.size()));
      for (const std::size_t index : fit.leave_one_out_shift_indices) {
        record.loo_boundary_channels +=
            index == 0U || index + 1U == bank.shifts.size();
      }
      inclusive.time_records.push_back(record);
      loo.time_records.push_back(record);
    }
  }
  std::vector<std::vector<double>> inclusive_ped(kChannels);
  std::vector<std::vector<double>> loo_ped(kChannels);
  for (std::size_t event = 0; event < pedestal_run.event_numbers.size(); ++event) {
    const TimeChoice& paired = choices[event % choices.size()];
    const auto samples = event_samples(pedestal_channels, models, event, options);
    for (int sipm = 0; sipm < kChannels; ++sipm) {
      const std::size_t channel = static_cast<std::size_t>(sipm);
      inclusive_ped[channel].push_back(ws::dot(
          bank.models_by_shift[paired.fit.shift_index][channel]
              .amplitude_weights,
          samples[channel]));
      const std::size_t loo_shift =
          paired.fit.leave_one_out_shift_indices[channel];
      loo_ped[channel].push_back(ws::dot(
          bank.models_by_shift[loo_shift][channel].amplitude_weights,
          samples[channel]));
    }
  }
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    inclusive.channels[static_cast<std::size_t>(sipm)]
        .confirmation_pedestal_rms =
        ws::sample_rms(inclusive_ped[static_cast<std::size_t>(sipm)]);
    loo.channels[static_cast<std::size_t>(sipm)]
        .confirmation_pedestal_rms =
        ws::sample_rms(loo_ped[static_cast<std::size_t>(sipm)]);
  }
  finalize_confirmation(inclusive, options);
  finalize_confirmation(loo, options);
  return {std::move(inclusive), std::move(loo)};
}

Evaluation evaluate_linear_run397(
    const Options& options,
    const std::string& category,
    const ws::Candidate& candidate,
    const std::vector<ws::LinearModel>& models,
    const RunResult& run397,
    const std::vector<ChannelData>& channels397,
    const RunResult& pedestal_run,
    const std::vector<ChannelData>& pedestal_channels) {
  Config config;
  config.id = candidate.id;
  config.key = candidate.key;
  config.label = candidate.label;
  Evaluation result = empty_evaluation(category, config, channels397);
  const auto waveform = waveform_options(options);
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    const auto& model = models[static_cast<std::size_t>(sipm)];
    const auto weights = ws::candidate_weights(candidate, model, waveform);
    for (std::size_t event = 0; event < run397.event_numbers.size(); ++event) {
      const ws::DataSplit split = ws::event_split(
          run397.event_numbers[event], options.macroblock_width);
      if (split == ws::DataSplit::training) {
        continue;
      }
      result.channels[static_cast<std::size_t>(sipm)]
          .values[static_cast<std::size_t>(split)]
          .push_back(ws::estimate_event(
              channels397[static_cast<std::size_t>(sipm)].event_waveforms[event],
              waveform, model, candidate, weights));
    }
    std::array<std::vector<double>, ws::kSplitCount> pedestal_values;
    std::vector<double> all_pedestal;
    for (std::size_t event = 0; event < pedestal_run.event_numbers.size(); ++event) {
      const double value = ws::estimate_event(
          pedestal_channels[static_cast<std::size_t>(sipm)].event_waveforms[event],
          waveform, model, candidate, weights);
      const ws::DataSplit split = ws::event_split(
          pedestal_run.event_numbers[event], options.macroblock_width);
      pedestal_values[static_cast<std::size_t>(split)].push_back(value);
      all_pedestal.push_back(value);
    }
    for (const ws::DataSplit split : {ws::DataSplit::tuning,
                                      ws::DataSplit::validation,
                                      ws::DataSplit::lockbox}) {
      result.channels[static_cast<std::size_t>(sipm)]
          .pedestal_rms[static_cast<std::size_t>(split)] =
          ws::sample_rms(pedestal_values[static_cast<std::size_t>(split)]);
    }
    (void)all_pedestal;
  }
  for (const ws::DataSplit split : {ws::DataSplit::tuning,
                                    ws::DataSplit::validation,
                                    ws::DataSplit::lockbox}) {
    finalize_split(result, options, split);
    std::vector<double> rms;
    for (const auto& channel : result.channels) {
      rms.push_back(channel.pedestal_rms[static_cast<std::size_t>(split)]);
    }
    result.mean_pedestal_rms[static_cast<std::size_t>(split)] =
        ws::finite_mean(rms);
  }
  const std::size_t tuning = static_cast<std::size_t>(ws::DataSplit::tuning);
  result.tuning_eligible = result.recommended_fits[tuning] == kChannels;
  result.lockbox_evaluated = true;
  return result;
}

void add_linear_confirmation(
    Evaluation& result,
    const Options& options,
    const ws::Candidate& candidate,
    const std::vector<ws::LinearModel>& models,
    const RunResult& run411,
    const std::vector<ChannelData>& channels411,
    const RunResult& pedestal_run,
    const std::vector<ChannelData>& pedestal_channels) {
  const auto waveform = waveform_options(options);
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    const auto& model = models[static_cast<std::size_t>(sipm)];
    const auto weights = ws::candidate_weights(candidate, model, waveform);
    for (const auto& event_waveform :
         channels411[static_cast<std::size_t>(sipm)].event_waveforms) {
      result.channels[static_cast<std::size_t>(sipm)]
          .confirmation_values.push_back(ws::estimate_event(
              event_waveform, waveform, model, candidate, weights));
    }
    std::vector<double> pedestal_values;
    for (const auto& event_waveform :
         pedestal_channels[static_cast<std::size_t>(sipm)].event_waveforms) {
      pedestal_values.push_back(ws::estimate_event(
          event_waveform, waveform, model, candidate, weights));
    }
    result.channels[static_cast<std::size_t>(sipm)]
        .confirmation_pedestal_rms = ws::sample_rms(pedestal_values);
  }
  (void)run411;
  (void)pedestal_run;
  finalize_confirmation(result, options);
}

std::size_t select_shared_candidate(const std::vector<Evaluation>& evaluations) {
  const std::size_t tuning = static_cast<std::size_t>(ws::DataSplit::tuning);
  std::size_t best = evaluations.size();
  double best_resolution = std::numeric_limits<double>::infinity();
  for (std::size_t index = 0; index < evaluations.size(); ++index) {
    const auto& evaluation = evaluations[index];
    if (evaluation.tuning_eligible &&
        evaluation.mean_resolution[tuning] < best_resolution) {
      best = index;
      best_resolution = evaluation.mean_resolution[tuning];
    }
  }
  if (best == evaluations.size()) {
    throw std::runtime_error(
        "no shared-time configuration has 16 recommended tuning fits");
  }
  return best;
}

void write_candidate_csv(const Options& options,
                         const Evaluation& baseline,
                         const Evaluation& phase,
                         const std::vector<Evaluation>& shared) {
  std::ofstream output(join_path({options.output, "candidate_results.csv"}));
  output << "category,candidate_id,key,label,time_mode,noise_model,shrinkage,"
            "tuning_eligible,selected_on_tuning,validation_confirmed,"
            "tuning_resolution,validation_resolution,exploratory_lockbox_resolution,"
            "independent_run411_resolution,tuning_recommended_fits,"
            "validation_recommended_fits,exploratory_lockbox_recommended_fits,"
            "run411_recommended_fits,tuning_pedestal_rms,validation_pedestal_rms,"
            "exploratory_lockbox_pedestal_rms,run411_pedestal_rms,"
            "lockbox_evaluated,run411_evaluated\n";
  output << std::setprecision(10);
  const auto write = [&output](const Evaluation& evaluation) {
    const std::size_t tuning = static_cast<std::size_t>(ws::DataSplit::tuning);
    const std::size_t validation =
        static_cast<std::size_t>(ws::DataSplit::validation);
    const std::size_t lockbox = static_cast<std::size_t>(ws::DataSplit::lockbox);
    output << evaluation.category << ',' << evaluation.config.id << ','
           << evaluation.config.key << ',' << '"' << evaluation.config.label
           << '"' << ','
           << (evaluation.category == "shared"
                   ? (evaluation.config.time_mode == TimeMode::inclusive
                          ? "inclusive"
                          : "leave_one_out")
                   : "none")
           << ',' << static_cast<int>(evaluation.config.noise_model) << ','
           << evaluation.config.shrinkage << ',' << evaluation.tuning_eligible
           << ',' << evaluation.selected_on_tuning << ','
           << evaluation.validation_confirmed << ','
           << evaluation.mean_resolution[tuning] << ','
           << evaluation.mean_resolution[validation] << ',';
    if (evaluation.lockbox_evaluated) {
      output << evaluation.mean_resolution[lockbox];
    }
    output << ',';
    if (evaluation.confirmation_evaluated) {
      output << evaluation.confirmation_mean_resolution;
    }
    output << ',' << evaluation.recommended_fits[tuning] << ','
           << evaluation.recommended_fits[validation] << ',';
    if (evaluation.lockbox_evaluated) {
      output << evaluation.recommended_fits[lockbox];
    }
    output << ',';
    if (evaluation.confirmation_evaluated) {
      output << evaluation.confirmation_recommended_fits;
    }
    output << ',' << evaluation.mean_pedestal_rms[tuning] << ','
           << evaluation.mean_pedestal_rms[validation] << ',';
    if (evaluation.lockbox_evaluated) {
      output << evaluation.mean_pedestal_rms[lockbox];
    }
    output << ',';
    if (evaluation.confirmation_evaluated) {
      output << evaluation.confirmation_mean_pedestal_rms;
    }
    output << ',' << evaluation.lockbox_evaluated << ','
           << evaluation.confirmation_evaluated << '\n';
  };
  write(baseline);
  write(phase);
  for (const auto& evaluation : shared) {
    write(evaluation);
  }
}

void write_channel_csv(const Options& options,
                       const Evaluation& baseline,
                       const Evaluation& phase,
                       const std::vector<Evaluation>& shared) {
  std::ofstream output(join_path({options.output, "channel_results.csv"}));
  output << "category,key,crystal,sipm,hardware_channel,dataset,split,entries,"
            "fit_valid,fit_performance,fit_mean,fit_sigma,resolution,pedestal_rms\n";
  output << std::setprecision(10);
  const auto write = [&output](const Evaluation& evaluation) {
    for (const auto& channel : evaluation.channels) {
      for (const ws::DataSplit split : {ws::DataSplit::tuning,
                                        ws::DataSplit::validation,
                                        ws::DataSplit::lockbox}) {
        if (split == ws::DataSplit::lockbox &&
            !evaluation.lockbox_evaluated) {
          continue;
        }
        const std::size_t index = static_cast<std::size_t>(split);
        const auto& fit = channel.fits[index];
        output << evaluation.category << ',' << evaluation.config.key << ','
               << channel.mapping.crystal << ',' << channel.mapping.sipm << ','
               << channel.mapping.channel << ",run397," << ws::split_name(split)
               << ',' << fit.entries << ',' << fit.valid << ','
               << fit_performance_label(fit) << ',' << fit.mean << ','
               << fit.sigma << ',' << channel.resolution[index] << ','
               << channel.pedestal_rms[index] << '\n';
      }
      if (evaluation.confirmation_evaluated) {
        const auto& fit = channel.confirmation_fit;
        output << evaluation.category << ',' << evaluation.config.key << ','
               << channel.mapping.crystal << ',' << channel.mapping.sipm << ','
               << channel.mapping.channel << ",run411,independent," << fit.entries
               << ',' << fit.valid << ',' << fit_performance_label(fit) << ','
               << fit.mean << ',' << fit.sigma << ','
               << channel.confirmation_resolution << ','
               << channel.confirmation_pedestal_rms << '\n';
      }
    }
  };
  write(baseline);
  write(phase);
  for (const auto& evaluation : shared) {
    write(evaluation);
  }
}

void write_event_times(const Options& options,
                       const Evaluation& selected) {
  std::ofstream output(join_path({options.output, "event_times.csv"}));
  output << "candidate_key,run,event_number,dataset,split,inclusive_shift,"
            "inclusive_at_boundary,loo_mean_shift,loo_rms_shift,"
            "loo_channels_at_boundary\n";
  output << std::setprecision(10);
  for (const auto& record : selected.time_records) {
    output << selected.config.key << ',' << record.run << ','
           << record.event_number << ','
           << (record.run == options.confirmation_run ? "run411_independent"
                                                       : "run397")
           << ','
           << (record.run == options.confirmation_run
                   ? "independent"
                   : ws::split_name(record.split))
           << ',' << record.inclusive_shift << ',' << record.inclusive_boundary
           << ',' << record.loo_mean << ',' << record.loo_rms << ','
           << record.loo_boundary_channels << '\n';
  }
}

void write_summary(const Options& options,
                   const RunResult& run397,
                   const RunResult& run411,
                   const RunResult& run430,
                   const Evaluation& baseline,
                   const Evaluation& phase,
                   const Evaluation& selected) {
  std::ofstream output(join_path({options.output, "summary.txt"}));
  const std::size_t tuning = static_cast<std::size_t>(ws::DataSplit::tuning);
  const std::size_t validation =
      static_cast<std::size_t>(ws::DataSplit::validation);
  const std::size_t lockbox = static_cast<std::size_t>(ws::DataSplit::lockbox);
  output << std::fixed << std::setprecision(4)
         << "Shared event-time waveform estimator\n"
         << "====================================\n"
         << "Crystal " << options.crystal << "; Run397 training/selection events "
         << run397.selected_events << "; Run430 pedestal events "
         << run430.selected_events << "; independent Run411 events "
         << run411.selected_events << ".\n"
         << "Templates: Run397 training only. Noise mean/covariance: Run430 "
            "training only. Stored template samples 3-19; profile fit samples "
         << options.fit_start << '-' << options.fit_end << ".\n"
         << "Shift scan: [" << options.shift_min << ',' << options.shift_max
         << "] in steps of " << options.shift_step
         << ". Each channel fits shifted template + constant; channel noise is "
            "block diagonal.\n\n"
         << "Shared configuration selected on Run397 tuning only: "
         << selected.config.key << " (" << selected.config.label << ").\n"
         << "Run397 validation confirmation versus box: "
         << (selected.validation_confirmed ? "PASS" : "FAIL") << ".\n\n"
         << "Mean over 16 valid Gaussian sigma/mean values (%)\n"
         << "Shared-candidate eligibility requires all 16 tuning fits to be recommended.\n"
         << "                                      Run397 tuning  Run397 validation"
            "  old lockbox*  Run411 independent\n";
  const auto row = [&output, tuning, validation, lockbox](
                       const std::string& label,
                       const Evaluation& evaluation) {
    output << std::left << std::setw(37) << label << std::right << std::setw(16)
           << 100.0 * evaluation.mean_resolution[tuning] << std::setw(20)
           << 100.0 * evaluation.mean_resolution[validation] << std::setw(15)
           << 100.0 * evaluation.mean_resolution[lockbox] << std::setw(20)
           << 100.0 * evaluation.confirmation_mean_resolution << '\n';
  };
  row("Box [3,16]", baseline);
  row("Trained phase correction", phase);
  row("Frozen shared-time estimator", selected);
  const auto timing_stats = [&options, &selected](const int run,
                                                  const ws::DataSplit split) {
    double sum = 0.0;
    double sum_squares = 0.0;
    double boundaries = 0.0;
    std::size_t count = 0U;
    for (const auto& record : selected.time_records) {
      if (record.run != run ||
          (run == options.training_run && record.split != split)) {
        continue;
      }
      sum += record.inclusive_shift;
      sum_squares += record.inclusive_shift * record.inclusive_shift;
      boundaries += record.inclusive_boundary ? 1.0 : 0.0;
      ++count;
    }
    if (count == 0U) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      return std::array<double, 3>{{nan, nan, nan}};
    }
    const double mean = sum / static_cast<double>(count);
    const double variance =
        count > 1U
            ? (sum_squares - static_cast<double>(count) * mean * mean) /
                  static_cast<double>(count - 1U)
            : 0.0;
    return std::array<double, 3>{{
        mean, std::sqrt(std::max(0.0, variance)),
        100.0 * boundaries / static_cast<double>(count)}};
  };
  output << "\nInclusive common-time controls (samples; boundary in %)\n"
         << "                                      mean       RMS    boundary\n";
  const auto time_row = [&output](const std::string& label,
                                   const std::array<double, 3>& values) {
    output << std::left << std::setw(37) << label << std::right << std::setw(10)
           << values[0] << std::setw(10) << values[1] << std::setw(12)
           << values[2] << '\n';
  };
  time_row("Run397 tuning",
           timing_stats(options.training_run, ws::DataSplit::tuning));
  time_row("Run397 validation",
           timing_stats(options.training_run, ws::DataSplit::validation));
  time_row("Run397 old lockbox*",
           timing_stats(options.training_run, ws::DataSplit::lockbox));
  time_row("Run411 independent",
           timing_stats(options.confirmation_run, ws::DataSplit::training));

  output << "\nMean paired Run430 pedestal RMS (box-equivalent ADC units)\n"
         << "                                      tuning  validation  old lockbox*  Run411 pairing\n";
  const auto pedestal_row = [&output, tuning, validation, lockbox](
                                const std::string& label,
                                const Evaluation& evaluation) {
    output << std::left << std::setw(37) << label << std::right << std::setw(10)
           << evaluation.mean_pedestal_rms[tuning] << std::setw(12)
           << evaluation.mean_pedestal_rms[validation] << std::setw(14)
           << evaluation.mean_pedestal_rms[lockbox] << std::setw(16)
           << evaluation.confirmation_mean_pedestal_rms << '\n';
  };
  pedestal_row("Box [3,16]", baseline);
  pedestal_row("Frozen shared-time estimator", selected);
  output << "\n* The Run397 lockbox was opened in the preceding waveform study and is "
            "reported here only as exploratory. It is not independent.\n"
         << "Run411 was not used to train templates/noise, choose the noise "
            "model or inclusive/LOO mode, tune the shift grid, or validate the "
            "choice. The frozen Run397 choice was applied directly.\n\n"
         << "Shared-estimator pedestal RMS uses Run430 waveforms evaluated at "
            "times copied deterministically, in the same split, from signal "
            "events. No time is optimized on pedestal noise.\n";
}

void write_root(TFile& root,
                const Options& options,
                const Evaluation& baseline,
                const Evaluation& phase,
                const std::vector<Evaluation>& shared,
                const Evaluation& selected,
                const ProfileBank& selected_bank) {
  root.cd();
  TTree candidates("candidates", "Shared-time candidate results");
  std::string category;
  std::string key;
  std::string label;
  int candidate_id = -1;
  int time_mode = -1;
  int noise_model = -1;
  double shrinkage = 0.0;
  bool selected_on_tuning = false;
  bool validation_confirmed = false;
  bool lockbox_evaluated = false;
  bool confirmation_evaluated = false;
  double tuning_resolution = 0.0;
  double validation_resolution = 0.0;
  double lockbox_resolution = 0.0;
  double confirmation_resolution = 0.0;
  candidates.Branch("category", &category);
  candidates.Branch("key", &key);
  candidates.Branch("label", &label);
  candidates.Branch("candidate_id", &candidate_id);
  candidates.Branch("time_mode", &time_mode);
  candidates.Branch("noise_model", &noise_model);
  candidates.Branch("shrinkage", &shrinkage);
  candidates.Branch("selected_on_tuning", &selected_on_tuning);
  candidates.Branch("validation_confirmed", &validation_confirmed);
  candidates.Branch("lockbox_evaluated", &lockbox_evaluated);
  candidates.Branch("confirmation_evaluated", &confirmation_evaluated);
  candidates.Branch("tuning_resolution", &tuning_resolution);
  candidates.Branch("validation_resolution", &validation_resolution);
  candidates.Branch("exploratory_lockbox_resolution", &lockbox_resolution);
  candidates.Branch("confirmation_resolution", &confirmation_resolution);
  const auto fill_candidate = [&](const Evaluation& evaluation) {
    category = evaluation.category;
    key = evaluation.config.key;
    label = evaluation.config.label;
    candidate_id = evaluation.config.id;
    time_mode = evaluation.category == "shared"
                    ? static_cast<int>(evaluation.config.time_mode)
                    : -1;
    noise_model = static_cast<int>(evaluation.config.noise_model);
    shrinkage = evaluation.config.shrinkage;
    selected_on_tuning = evaluation.selected_on_tuning;
    validation_confirmed = evaluation.validation_confirmed;
    lockbox_evaluated = evaluation.lockbox_evaluated;
    confirmation_evaluated = evaluation.confirmation_evaluated;
    tuning_resolution = evaluation.mean_resolution[
        static_cast<std::size_t>(ws::DataSplit::tuning)];
    validation_resolution = evaluation.mean_resolution[
        static_cast<std::size_t>(ws::DataSplit::validation)];
    lockbox_resolution = evaluation.lockbox_evaluated
                             ? evaluation.mean_resolution[static_cast<std::size_t>(
                                   ws::DataSplit::lockbox)]
                             : std::numeric_limits<double>::quiet_NaN();
    confirmation_resolution = evaluation.confirmation_evaluated
                                  ? evaluation.confirmation_mean_resolution
                                  : std::numeric_limits<double>::quiet_NaN();
    candidates.Fill();
  };
  fill_candidate(baseline);
  fill_candidate(phase);
  for (const auto& evaluation : shared) {
    fill_candidate(evaluation);
  }
  candidates.Write();

  TTree times("event_times", "Selected shared-time event estimates");
  int run = 0;
  std::uint32_t event_number = 0;
  std::string dataset;
  std::string split;
  double inclusive_shift = 0.0;
  bool inclusive_boundary = false;
  double loo_mean = 0.0;
  double loo_rms = 0.0;
  int loo_boundary_channels = 0;
  times.Branch("run", &run);
  times.Branch("event_number", &event_number);
  times.Branch("dataset", &dataset);
  times.Branch("split", &split);
  times.Branch("inclusive_shift", &inclusive_shift);
  times.Branch("inclusive_boundary", &inclusive_boundary);
  times.Branch("loo_mean", &loo_mean);
  times.Branch("loo_rms", &loo_rms);
  times.Branch("loo_boundary_channels", &loo_boundary_channels);
  for (const auto& record : selected.time_records) {
    run = record.run;
    event_number = record.event_number;
    dataset = run == options.confirmation_run ? "run411_independent" : "run397";
    split = run == options.confirmation_run ? "independent"
                                            : ws::split_name(record.split);
    inclusive_shift = record.inclusive_shift;
    inclusive_boundary = record.inclusive_boundary;
    loo_mean = record.loo_mean;
    loo_rms = record.loo_rms;
    loo_boundary_channels = record.loo_boundary_channels;
    times.Fill();
  }
  times.Write();

  TTree profiles("profiles", "Selected shared-time profile weights");
  ULong64_t shift_index = 0U;
  double shift_value = 0.0;
  int sipm = 0;
  int sample = 0;
  double template_value = 0.0;
  double amplitude_weight = 0.0;
  double amplitude_information = 0.0;
  profiles.Branch("shift_index", &shift_index);
  profiles.Branch("shift", &shift_value);
  profiles.Branch("sipm", &sipm);
  profiles.Branch("sample", &sample);
  profiles.Branch("template", &template_value);
  profiles.Branch("amplitude_weight", &amplitude_weight);
  profiles.Branch("amplitude_information", &amplitude_information);
  for (std::size_t shift = 0U; shift < selected_bank.shifts.size(); ++shift) {
    shift_index = static_cast<ULong64_t>(shift);
    shift_value = selected_bank.shifts[shift];
    for (sipm = 0; sipm < kChannels; ++sipm) {
      const auto& profile = selected_bank.models_by_shift[shift]
                                                          [static_cast<std::size_t>(sipm)];
      amplitude_information = profile.amplitude_information;
      for (std::size_t index = 0U; index < profile.amplitude_weights.size(); ++index) {
        sample = options.fit_start + static_cast<int>(index);
        template_value = selected_bank.shifted_templates[shift]
                                                        [static_cast<std::size_t>(sipm)]
                                                        [index];
        amplitude_weight = profile.amplitude_weights[index];
        profiles.Fill();
      }
    }
  }
  profiles.Write();
}

void draw_summary(TFile& root,
                  const Options& options,
                  const Evaluation& baseline,
                  const Evaluation& phase,
                  const Evaluation& selected,
                  ReportWriter& report) {
  root.cd();
  TCanvas canvas("shared_summary", "Shared-time summary", 1500, 950);
  TLatex text;
  text.SetNDC();
  text.SetTextSize(0.032);
  text.DrawLatex(0.06, 0.93,
                 ("Crystal " + std::to_string(options.crystal) +
                  ": shared event-time waveform estimator")
                     .c_str());
  text.SetTextSize(0.026);
  text.DrawLatex(0.06, 0.87,
                 "Run397 training templates | Run430 training noise | Run397 tuning selection");
  text.DrawLatex(0.06, 0.82,
                 "Run397 validation confirmation | old lockbox exploratory | Run411 independent");
  text.SetTextSize(0.030);
  text.DrawLatex(0.06, 0.74,
                 ("Frozen: " + selected.config.label).c_str());
  text.DrawLatex(0.06, 0.69,
                 (std::string("Validation versus box: ") +
                  (selected.validation_confirmed ? "PASS" : "FAIL"))
                     .c_str());
  text.SetTextSize(0.025);
  text.DrawLatex(0.34, 0.60, "tuning");
  text.DrawLatex(0.49, 0.60, "validation");
  text.DrawLatex(0.64, 0.60, "old lockbox*");
  text.DrawLatex(0.80, 0.60, "Run411");
  const std::vector<std::pair<std::string, const Evaluation*>> rows = {
      {"Box [3,16]", &baseline}, {"Phase correction", &phase},
      {"Shared time", &selected}};
  double y = 0.54;
  for (const auto& row : rows) {
    text.DrawLatex(0.08, y, row.first.c_str());
    const Evaluation& value = *row.second;
    const std::array<double, 4> numbers = {
        value.mean_resolution[static_cast<std::size_t>(ws::DataSplit::tuning)],
        value.mean_resolution[static_cast<std::size_t>(ws::DataSplit::validation)],
        value.mean_resolution[static_cast<std::size_t>(ws::DataSplit::lockbox)],
        value.confirmation_mean_resolution};
    for (int column = 0; column < 4; ++column) {
      std::ostringstream label;
      label << std::fixed << std::setprecision(3)
            << 100.0 * numbers[static_cast<std::size_t>(column)] << "%";
      text.DrawLatex(0.35 + 0.15 * column, y, label.str().c_str());
    }
    y -= 0.06;
  }
  text.DrawLatex(0.06, 0.27,
                 "* Exploratory: the Run397 lockbox was opened in the earlier waveform study.");
  text.DrawLatex(0.06, 0.21,
                 "Run430 noise is evaluated at paired signal-derived times; time is never optimized on noise.");
  report.save(canvas, join_path({options.output, "plots", "summary.png"}));
}

void draw_candidate_scan(TFile& root,
                         const Options& options,
                         const Evaluation& baseline,
                         const Evaluation& phase,
                         const std::vector<Evaluation>& shared,
                         ReportWriter& report) {
  root.cd();
  std::vector<const Evaluation*> all{&baseline, &phase};
  for (const auto& evaluation : shared) {
    all.push_back(&evaluation);
  }
  TCanvas canvas("shared_candidate_scan", "Shared candidate scan", 1800, 950);
  canvas.SetBottomMargin(0.28);
  canvas.SetGridy();
  TH1D tuning("shared_tuning_scan",
              "Run397 selection and confirmation;Candidate;Mean #sigma/#mu (%)",
              static_cast<int>(all.size()), -0.5,
              static_cast<double>(all.size()) - 0.5);
  TH1D validation("shared_validation_scan", tuning.GetTitle(),
                  static_cast<int>(all.size()), -0.5,
                  static_cast<double>(all.size()) - 0.5);
  for (std::size_t index = 0U; index < all.size(); ++index) {
    tuning.SetBinContent(
        static_cast<int>(index + 1U),
        100.0 * all[index]->mean_resolution[
                    static_cast<std::size_t>(ws::DataSplit::tuning)]);
    validation.SetBinContent(
        static_cast<int>(index + 1U),
        100.0 * all[index]->mean_resolution[
                    static_cast<std::size_t>(ws::DataSplit::validation)]);
    tuning.GetXaxis()->SetBinLabel(static_cast<int>(index + 1U),
                                   all[index]->config.key.c_str());
  }
  tuning.GetXaxis()->LabelsOption("v");
  tuning.SetMarkerStyle(20);
  tuning.SetMarkerColor(kAzure + 2);
  validation.SetMarkerStyle(21);
  validation.SetMarkerColor(kOrange + 7);
  tuning.DrawCopy("P");
  validation.DrawCopy("P same");
  TLegend legend(0.72, 0.78, 0.94, 0.91);
  legend.AddEntry(&tuning, "Tuning (select)", "p");
  legend.AddEntry(&validation, "Validation (confirm)", "p");
  legend.DrawClone();
  tuning.Write();
  validation.Write();
  report.save(canvas,
              join_path({options.output, "plots", "candidate_resolutions.png"}));
}

void draw_time_controls(TFile& root,
                        const Options& options,
                        const Evaluation& selected,
                        ReportWriter& report) {
  root.cd();
  TCanvas canvas("shared_time_controls", "Shared-time controls", 1600, 1000);
  canvas.Divide(2, 2, 0.01, 0.01);
  const std::array<std::string, 4> labels = {"Run397 tuning", "Run397 validation",
                                             "Run397 old lockbox (exploratory)",
                                             "Run411 independent"};
  for (int panel = 0; panel < 4; ++panel) {
    canvas.cd(panel + 1);
    const int bins = static_cast<int>(
        std::round((options.shift_max - options.shift_min) / options.shift_step)) +
                     1;
    TH1D histogram(("shared_time_distribution_" + std::to_string(panel)).c_str(),
                   (labels[static_cast<std::size_t>(panel)] +
                    ";Inclusive shared shift (samples);Events")
                       .c_str(),
                   bins, options.shift_min - 0.5 * options.shift_step,
                   options.shift_max + 0.5 * options.shift_step);
    int boundaries = 0;
    int total = 0;
    for (const auto& record : selected.time_records) {
      const bool matches = panel == 3
                               ? record.run == options.confirmation_run
                               : record.run == options.training_run &&
                                     static_cast<int>(record.split) == panel + 1;
      if (!matches) {
        continue;
      }
      histogram.Fill(record.inclusive_shift);
      boundaries += record.inclusive_boundary;
      ++total;
    }
    histogram.SetFillColor(kAzure - 9);
    histogram.SetLineColor(kAzure + 2);
    histogram.DrawCopy("hist");
    TLatex note;
    note.SetNDC();
    note.SetTextSize(0.040);
    std::ostringstream value;
    value << "boundary=" << std::fixed << std::setprecision(2)
          << (total == 0 ? 0.0 : 100.0 * boundaries / total) << "%";
    note.DrawLatex(0.63, 0.84, value.str().c_str());
    histogram.Write();
  }
  report.save(canvas,
              join_path({options.output, "plots", "time_distributions.png"}));
}

void draw_channel_comparison(TFile& root,
                             const Options& options,
                             const Evaluation& baseline,
                             const Evaluation& phase,
                             const Evaluation& selected,
                             ReportWriter& report) {
  root.cd();
  TCanvas canvas("shared_channel_comparison", "Channel comparison", 1650, 800);
  canvas.SetFillColor(kWhite);
  canvas.Divide(2, 1, 0.01, 0.01);
  for (int panel = 0; panel < 2; ++panel) {
    canvas.cd(panel + 1);
    gPad->SetGridy();
    TH1D box(("shared_box_channels_" + std::to_string(panel)).c_str(),
             (std::string(panel == 0 ? "Run397 validation" : "Run411 independent") +
              ";SiPM;Gaussian #sigma/#mu (%)")
                 .c_str(),
             kChannels, -0.5, kChannels - 0.5);
    TH1D phase_hist(("shared_phase_channels_" + std::to_string(panel)).c_str(),
                    box.GetTitle(), kChannels, -0.5, kChannels - 0.5);
    TH1D shared_hist(("shared_selected_channels_" + std::to_string(panel)).c_str(),
                     box.GetTitle(), kChannels, -0.5, kChannels - 0.5);
    for (int sipm = 0; sipm < kChannels; ++sipm) {
      const std::size_t channel = static_cast<std::size_t>(sipm);
      const std::size_t split =
          static_cast<std::size_t>(ws::DataSplit::validation);
      box.SetBinContent(sipm + 1,
                        100.0 * (panel == 0
                                     ? baseline.channels[channel].resolution[split]
                                     : baseline.channels[channel]
                                           .confirmation_resolution));
      phase_hist.SetBinContent(
          sipm + 1,
          100.0 * (panel == 0 ? phase.channels[channel].resolution[split]
                              : phase.channels[channel].confirmation_resolution));
      shared_hist.SetBinContent(
          sipm + 1,
          100.0 * (panel == 0 ? selected.channels[channel].resolution[split]
                              : selected.channels[channel]
                                    .confirmation_resolution));
    }
    box.SetMarkerStyle(24);
    box.SetMarkerColor(kBlack);
    phase_hist.SetMarkerStyle(21);
    phase_hist.SetMarkerColor(kGreen + 2);
    shared_hist.SetMarkerStyle(20);
    shared_hist.SetMarkerColor(kMagenta + 2);
    box.SetMinimum(0.0);
    box.DrawCopy("P");
    phase_hist.DrawCopy("P same");
    shared_hist.DrawCopy("P same");
    if (panel == 0) {
      TLegend legend(0.55, 0.14, 0.94, 0.31);
      legend.AddEntry(&box, "Box [3,16]", "p");
      legend.AddEntry(&phase_hist, "Phase correction", "p");
      legend.AddEntry(&shared_hist, selected.config.label.c_str(), "p");
      legend.DrawClone();
    }
  }
  report.save(canvas,
              join_path({options.output, "plots", "channel_resolutions.png"}));
}

void draw_fit_atlas(TFile& root,
                    const Options& options,
                    const Evaluation& evaluation,
                    const std::string& suffix,
                    ReportWriter& report) {
  root.cd();
  TCanvas canvas(("shared_fit_atlas_" + suffix).c_str(), "Run411 fit atlas",
                 1800, 1350);
  canvas.SetFillColor(kWhite);
  canvas.Divide(4, 4, 0.003, 0.003);
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    canvas.cd(sipm + 1);
    gPad->SetFillColor(kWhite);
    gPad->SetFrameFillColor(kWhite);
    const auto& channel = evaluation.channels[static_cast<std::size_t>(sipm)];
    const auto& values = channel.confirmation_values;
    const auto& fit = channel.confirmation_fit;
    double low = quantile(values, 0.001);
    double high = quantile(values, 0.999);
    const double padding = 0.02 * (high - low);
    TH1D histogram(("shared_fit_" + suffix + "_" + std::to_string(sipm)).c_str(),
                   ("SiPM " + std::to_string(sipm) +
                    ";Signal (box-equivalent ADC);Events")
                       .c_str(),
                   120, low - padding, high + padding);
    for (const double value : values) {
      histogram.Fill(value);
    }
    histogram.SetFillColor(kAzure - 9);
    histogram.SetLineColor(kAzure + 2);
    histogram.DrawCopy("hist");
    if (fit.valid) {
      TF1 gaussian(("shared_gaus_" + suffix + "_" + std::to_string(sipm)).c_str(),
                   "gaus", fit.range_low, fit.range_high);
      gaussian.SetParameters(fit.amplitude, fit.mean, fit.sigma);
      gaussian.SetLineColor(kMagenta + 2);
      gaussian.SetLineWidth(2);
      gaussian.DrawCopy("same");
      TLatex note;
      note.SetNDC();
      note.SetTextSize(0.043);
      std::ostringstream value;
      value << "#sigma/#mu=" << std::fixed << std::setprecision(2)
            << 100.0 * fit.sigma / fit.mean << "%";
      note.DrawLatex(0.56, 0.83, value.str().c_str());
    }
  }
  report.save(canvas,
              join_path({options.output, "plots", "run411_fit_atlas_" + suffix +
                                                     ".png"}));
}

void draw_profile_controls(TFile& root,
                           const Options& options,
                           const ProfileBank& bank,
                           ReportWriter& report) {
  root.cd();
  TCanvas canvas("shared_profile_controls", "Shared profile controls", 1800,
                 1350);
  canvas.Divide(4, 4, 0.003, 0.003);
  const std::array<std::size_t, 3> indices = {
      0U, bank.shifts.size() / 2U, bank.shifts.size() - 1U};
  const std::array<int, 3> colors = {kBlue + 1, kBlack, kRed + 1};
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    canvas.cd(sipm + 1);
    gPad->SetGrid();
    TH1D frame(("shared_profile_frame_" + std::to_string(sipm)).c_str(),
               ("SiPM " + std::to_string(sipm) +
                ";ADC sample;Amplitude weight / max|w|")
                   .c_str(),
               options.fit_end - options.fit_start + 1,
               options.fit_start - 0.5, options.fit_end + 0.5);
    frame.SetMinimum(-1.15);
    frame.SetMaximum(1.15);
    frame.DrawCopy();
    for (int curve = 0; curve < 3; ++curve) {
      const auto& weights =
          bank.models_by_shift[indices[static_cast<std::size_t>(curve)]]
                              [static_cast<std::size_t>(sipm)]
                                  .amplitude_weights;
      double scale = 0.0;
      for (const double weight : weights) {
        scale = std::max(scale, std::abs(weight));
      }
      TH1D histogram(
          ("shared_profile_weight_" + std::to_string(sipm) + "_" +
           std::to_string(curve))
              .c_str(),
          frame.GetTitle(), options.fit_end - options.fit_start + 1,
          options.fit_start - 0.5, options.fit_end + 0.5);
      for (std::size_t sample = 0U; sample < weights.size(); ++sample) {
        histogram.SetBinContent(static_cast<int>(sample + 1U),
                                weights[sample] / scale);
      }
      histogram.SetLineColor(colors[static_cast<std::size_t>(curve)]);
      histogram.SetLineWidth(curve == 1 ? 3 : 2);
      histogram.DrawCopy("hist same");
      if (sipm == 0) {
        // Legend is drawn after all three curves below.
      }
    }
    if (sipm == 0) {
      TLegend legend(0.58, 0.67, 0.94, 0.91);
      for (int curve = 0; curve < 3; ++curve) {
        std::ostringstream label;
        label << "shift " << bank.shifts[indices[static_cast<std::size_t>(curve)]];
        TLine line;
        line.SetLineColor(colors[static_cast<std::size_t>(curve)]);
        line.SetLineWidth(curve == 1 ? 3 : 2);
        legend.AddEntry(line.DrawClone(), label.str().c_str(), "l");
      }
      legend.DrawClone();
    }
  }
  report.save(canvas,
              join_path({options.output, "plots", "profile_weights.png"}));
}

void make_report(TFile& root,
                 const Options& options,
                 const Evaluation& baseline,
                 const Evaluation& phase,
                 const std::vector<Evaluation>& shared,
                 const Evaluation& selected,
                 const ProfileBank& selected_bank) {
  ReportWriter report(
      join_path({options.output, "shared_time_estimator_report.pdf"}));
  draw_summary(root, options, baseline, phase, selected, report);
  draw_candidate_scan(root, options, baseline, phase, shared, report);
  draw_time_controls(root, options, selected, report);
  draw_channel_comparison(root, options, baseline, phase, selected, report);
  draw_fit_atlas(root, options, baseline, "baseline", report);
  draw_fit_atlas(root, options, selected, "shared", report);
  draw_profile_controls(root, options, selected_bank, report);
  report.finish();
}

int run(const Options& options) {
  const ws::StudyOptions waveform = waveform_options(options);
  const auto mapping = read_mapping(options.mapping);
  auto channels397 = ws::make_channels(mapping, options.crystal);
  auto channels430 = ws::make_channels(mapping, options.crystal);
  create_directories(options.output);
  create_directories(join_path({options.output, "plots"}));
  const RunResult run397 =
      ws::load_run(waveform, options.training_run, channels397);
  const RunResult run430 =
      ws::load_run(waveform, options.pedestal_run, channels430);
  const auto models = ws::train_models(waveform, run397, channels397, run430,
                                       channels430);
  const auto linear_candidates = ws::make_candidates(waveform);
  Evaluation baseline = evaluate_linear_run397(
      options, "baseline", linear_candidates[0], models, run397, channels397,
      run430, channels430);
  Evaluation phase = evaluate_linear_run397(
      options, "phase", linear_candidates[1], models, run397, channels397,
      run430, channels430);

  const auto configs = make_configs();
  std::vector<ProfileBank> banks;
  std::vector<Evaluation> shared;
  const std::array<bool, ws::kSplitCount> selection_splits = {
      false, true, true, false};
  for (std::size_t index = 0U; index < configs.size(); index += 2U) {
    banks.push_back(build_profile_bank(configs[index], options, models));
    auto pair = evaluate_shared_run397_pair(
        options, banks.back(), run397, channels397, run430, channels430, models,
        selection_splits, false);
    shared.push_back(std::move(pair.first));
    shared.push_back(std::move(pair.second));
  }
  const std::size_t selected_index = select_shared_candidate(shared);
  const int selected_id = shared[selected_index].config.id;
  const std::size_t bank_index = static_cast<std::size_t>((selected_id - 100) / 2);
  const TimeMode selected_mode = shared[selected_index].config.time_mode;
  const std::array<bool, ws::kSplitCount> frozen_splits = {
      false, true, true, true};
  auto frozen_pair = evaluate_shared_run397_pair(
      options, banks[bank_index], run397, channels397, run430, channels430,
      models, frozen_splits, true);
  Evaluation frozen = selected_mode == TimeMode::inclusive
                          ? std::move(frozen_pair.first)
                          : std::move(frozen_pair.second);
  frozen.selected_on_tuning = true;
  const std::size_t validation =
      static_cast<std::size_t>(ws::DataSplit::validation);
  frozen.validation_confirmed =
      frozen.recommended_fits[validation] == kChannels &&
      baseline.recommended_fits[validation] == kChannels &&
      frozen.mean_resolution[validation] < baseline.mean_resolution[validation];
  shared[selected_index] = frozen;

  // Only after the Run397 tuning choice and validation decision are frozen do
  // we load and evaluate the independent Run411 sample.
  auto channels411 = ws::make_channels(mapping, options.crystal);
  const RunResult run411 =
      ws::load_run(waveform, options.confirmation_run, channels411);
  add_linear_confirmation(baseline, options, linear_candidates[0], models,
                          run411, channels411, run430, channels430);
  add_linear_confirmation(phase, options, linear_candidates[1], models, run411,
                          channels411, run430, channels430);
  auto confirmation_pair = evaluate_shared_confirmation_pair(
      options, banks[bank_index], run411, channels411, run430, channels430,
      models, true);
  Evaluation confirmation = selected_mode == TimeMode::inclusive
                                ? std::move(confirmation_pair.first)
                                : std::move(confirmation_pair.second);
  for (int sipm = 0; sipm < kChannels; ++sipm) {
    frozen.channels[static_cast<std::size_t>(sipm)].confirmation_values =
        std::move(confirmation.channels[static_cast<std::size_t>(sipm)]
                      .confirmation_values);
    frozen.channels[static_cast<std::size_t>(sipm)].confirmation_fit =
        confirmation.channels[static_cast<std::size_t>(sipm)].confirmation_fit;
    frozen.channels[static_cast<std::size_t>(sipm)].confirmation_resolution =
        confirmation.channels[static_cast<std::size_t>(sipm)]
            .confirmation_resolution;
    frozen.channels[static_cast<std::size_t>(sipm)]
        .confirmation_pedestal_rms =
        confirmation.channels[static_cast<std::size_t>(sipm)]
            .confirmation_pedestal_rms;
  }
  frozen.confirmation_mean_resolution = confirmation.confirmation_mean_resolution;
  frozen.confirmation_recommended_fits =
      confirmation.confirmation_recommended_fits;
  frozen.confirmation_mean_pedestal_rms =
      confirmation.confirmation_mean_pedestal_rms;
  frozen.confirmation_evaluated = true;
  frozen.time_records.insert(frozen.time_records.end(),
                             confirmation.time_records.begin(),
                             confirmation.time_records.end());
  shared[selected_index] = frozen;

  write_candidate_csv(options, baseline, phase, shared);
  write_channel_csv(options, baseline, phase, shared);
  write_event_times(options, frozen);
  write_summary(options, run397, run411, run430, baseline, phase, frozen);
  const std::string root_path =
      join_path({options.output, "shared_time_estimator.root"});
  TFile root(root_path.c_str(), "RECREATE", "Shared-time waveform study", 4);
  if (root.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root(root, options, baseline, phase, shared, frozen, banks[bank_index]);
  make_report(root, options, baseline, phase, shared, frozen,
              banks[bank_index]);
  root.Write();
  root.Close();
  std::cout << "Selected shared-time configuration: " << frozen.config.key
            << "\nValidation versus box: "
            << (frozen.validation_confirmed ? "PASS" : "FAIL")
            << "\nIndependent Run411 mean resolution: "
            << 100.0 * frozen.confirmation_mean_resolution
            << "%\nOutputs written to " << options.output << std::endl;
  return 0;
}

}  // namespace shared_time_study

int main(int argc, char** argv) {
  try {
    const auto parsed = shared_time_study::parse_options(argc, argv);
    if (parsed.second) {
      shared_time_study::print_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return shared_time_study::run(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
