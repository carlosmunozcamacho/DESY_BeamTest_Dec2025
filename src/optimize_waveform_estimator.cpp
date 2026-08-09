/**
 * @file optimize_waveform_estimator.cpp
 * @brief Compare linear waveform estimators using frozen event splits.
 *
 * Inputs are the detector mapping plus raw signal and pedestal ROOT runs; the
 * study derives waveform templates and noise models from its training sample.
 * Outputs include candidate, channel, and template/weight CSV tables together
 * with ROOT/PDF reports, plots, and a text summary beneath `--output`.
 *
 * Build/run from the project root with
 * `make build/optimize_waveform_estimator` and
 * `./run_waveform_estimator_optimization.sh [options]`.  This optimization is
 * deliberately separate from, and does not change, the nominal charge
 * reconstruction.
 */
#define ADC_CALIBRATION_NO_MAIN
#include "calibrate_adc.cpp"
#include "waveform_estimator.hpp"

#include <TDecompSVD.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TMatrixD.h>
#include <TMatrixDSym.h>

// A deliberately separate study of linear waveform estimators.  Keeping this
// out of calibrate_adc makes the training/selection split explicit and avoids
// silently changing the production charge definition.
namespace waveform_estimator_study {

constexpr int kFeatureSamples = 17;  // samples 3--19 by default
constexpr int kSplitCount = 4;

enum class DataSplit : int { training = 0, tuning = 1, validation = 2, lockbox = 3 };

const char* split_name(const DataSplit split) {
  switch (split) {
    case DataSplit::training:
      return "training";
    case DataSplit::tuning:
      return "tuning";
    case DataSplit::validation:
      return "validation";
    case DataSplit::lockbox:
      return "lockbox";
  }
  return "unknown";
}

struct StudyOptions {
  std::string mapping = "eeemcal_desy_dec2025_mapping.csv";
  std::string input_template =
      "data/raw/Run%03d.root";
  std::string output = "outputs/crystal12_waveform_estimator";
  std::string tree = "events";
  int signal_run = 397;
  int pedestal_run = 430;
  int crystal = 12;
  int pedestal_samples = 3;
  int box_start = 3;
  int box_end = 16;
  int fit_start = 3;
  int fit_end = 19;
  int macroblock_width = 200;
  double fit_window_sigma = 2.0;
  long long max_events = -1;
  bool output_explicit = false;
};

struct LinearModel {
  std::vector<double> noise_mean;
  std::vector<std::vector<double>> covariance;
  std::vector<double> waveform_template;
  std::vector<double> derivative;
  GaussianFitResult training_box_fit;
  GaussianFitResult training_early_fit;
  GaussianFitResult training_late_fit;
  std::size_t template_events = 0;
  std::size_t early_events = 0;
  std::size_t late_events = 0;
  double late_phase_scale = 1.0;
};

enum class NoiseModel : int { box = 0, white = 1, diagonal = 2, shrink = 3 };

struct Candidate {
  int id = -1;
  std::string key;
  std::string label;
  NoiseModel noise_model = NoiseModel::box;
  double shrinkage = 0.0;
  bool timing_robust = false;
  double blend_alpha = 1.0;
  bool phase_corrected = false;
};

struct ChannelCandidateResult {
  MappingRow mapping;
  std::vector<double> weights;
  std::array<std::vector<double>, kSplitCount> signal_values;
  std::array<std::vector<double>, kSplitCount> pedestal_values;
  std::array<GaussianFitResult, kSplitCount> signal_fits;
  std::array<double, kSplitCount> resolutions{};
  std::array<double, kSplitCount> observed_pedestal_rms{};
  double predicted_pedestal_rms = std::numeric_limits<double>::quiet_NaN();
};

struct CandidateResult {
  Candidate definition;
  std::vector<ChannelCandidateResult> channels;
  std::array<double, kSplitCount> mean_resolution{};
  std::array<double, kSplitCount> median_resolution{};
  std::array<int, kSplitCount> valid_channels{};
  std::array<double, kSplitCount> mean_observed_pedestal_rms{};
  double mean_predicted_pedestal_rms = std::numeric_limits<double>::quiet_NaN();
  bool tuning_eligible = false;
};

void print_study_help(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "  --mapping FILE            Detector mapping CSV\n"
      << "  --input-template PATH     printf-style Run%03d.root path\n"
      << "  --output DIR              Output directory\n"
      << "  --tree NAME               Input TTree (default: events)\n"
      << "  --signal-run N            Beam run (default: 397)\n"
      << "  --pedestal-run N          Pedestal run (default: 430)\n"
      << "  --crystal N               Crystal number (default: 12)\n"
      << "  --pedestal-samples N      Baseline samples [0,N-1] (default: 3)\n"
      << "  --box-start N             Box first sample (default: 3)\n"
      << "  --box-end N               Box last sample (default: 16)\n"
      << "  --fit-start N             Filter first sample (default: 3)\n"
      << "  --fit-end N               Filter last sample (default: 19)\n"
      << "  --macroblock-width N      Event-number block width (default: 200)\n"
      << "  --fit-window-sigma X      Gaussian half-range (default: 2)\n"
      << "  --max-events N            Limit events in each run; -1 means all\n"
      << "  --help                    Show this help\n\n"
      << "Whole event-number macroblocks are assigned 40/20/20/20 percent to "
         "training/tuning/validation/lockbox. The lockbox is not used to choose "
         "an estimator.\n";
}

std::pair<StudyOptions, bool> parse_study_options(const int argc, char** argv) {
  StudyOptions options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--mapping") {
      options.mapping = require_value(argc, argv, index);
    } else if (argument == "--input-template") {
      options.input_template = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
      options.output_explicit = true;
    } else if (argument == "--tree") {
      options.tree = require_value(argc, argv, index);
    } else if (argument == "--signal-run") {
      options.signal_run = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--pedestal-run") {
      options.pedestal_run = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--crystal") {
      options.crystal = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--pedestal-samples") {
      options.pedestal_samples =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--box-start") {
      options.box_start = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--box-end") {
      options.box_end = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--fit-start") {
      options.fit_start = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--fit-end") {
      options.fit_end = parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--macroblock-width") {
      options.macroblock_width =
          parse_int(require_value(argc, argv, index), argument);
    } else if (argument == "--fit-window-sigma") {
      options.fit_window_sigma =
          parse_double(require_value(argc, argv, index), argument);
    } else if (argument == "--max-events") {
      options.max_events = std::stoll(require_value(argc, argv, index));
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (options.crystal < 0 || options.crystal >= 25) {
    throw std::runtime_error("--crystal must be in [0,24]");
  }
  adc_calibration::validate_window(options.box_start, options.box_end);
  adc_calibration::validate_pedestal_samples(options.pedestal_samples,
                                              options.box_start);
  adc_calibration::validate_window(options.fit_start, options.fit_end);
  if (options.fit_start < options.pedestal_samples) {
    throw std::runtime_error("filter samples must not overlap pedestal samples");
  }
  if (options.fit_end - options.fit_start + 1 != kFeatureSamples) {
    throw std::runtime_error(
        "this study currently requires exactly 17 filter samples (default 3-19)");
  }
  if (options.box_start < options.fit_start || options.box_end > options.fit_end) {
    throw std::runtime_error("box window must be contained in filter samples");
  }
  if (options.macroblock_width <= 0) {
    throw std::runtime_error("--macroblock-width must be positive");
  }
  if (options.fit_window_sigma < 1.0 || options.fit_window_sigma > 4.0) {
    throw std::runtime_error("--fit-window-sigma must be in [1,4]");
  }
  if (options.max_events == 0 || options.max_events < -1) {
    throw std::runtime_error("--max-events must be positive or -1");
  }
  if (options.max_events >= 0 && !options.output_explicit) {
    throw std::runtime_error("--max-events requires an explicit --output");
  }
  return {options, help};
}

DataSplit event_split(const std::uint32_t event_number,
                      const int macroblock_width) {
  const std::uint64_t macroblock =
      static_cast<std::uint64_t>(event_number) /
      static_cast<std::uint64_t>(macroblock_width);
  const int phase = static_cast<int>(macroblock % 5U);
  if (phase <= 1) {
    return DataSplit::training;
  }
  if (phase == 2) {
    return DataSplit::tuning;
  }
  return phase == 3 ? DataSplit::validation : DataSplit::lockbox;
}

std::vector<ChannelData> make_channels(const std::vector<MappingRow>& mapping,
                                       const int crystal) {
  std::vector<ChannelData> channels;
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

RunResult load_run(const StudyOptions& options,
                   const int run_number,
                   std::vector<ChannelData>& channels) {
  Options processing;
  processing.mapping = options.mapping;
  processing.input_template = options.input_template;
  processing.output = options.output;
  processing.tree = options.tree;
  processing.window_start = options.box_start;
  processing.window_end = options.box_end;
  processing.pedestal_samples = options.pedestal_samples;
  processing.fit_window_sigma = options.fit_window_sigma;
  processing.max_events = options.max_events;
  processing.only_run = run_number;
  processing.output_explicit = true;
  return process_run(processing, RunSpec{run_number, options.crystal}, channels);
}

std::vector<double> feature_vector(const StoredWaveform& waveform,
                                   const StudyOptions& options) {
  const double pedestal = adc_calibration::pedestal_mean(
      waveform.data(), options.pedestal_samples);
  std::vector<double> values(static_cast<std::size_t>(kFeatureSamples), 0.0);
  for (int sample = options.fit_start; sample <= options.fit_end; ++sample) {
    values[static_cast<std::size_t>(sample - options.fit_start)] =
        static_cast<double>(waveform[static_cast<std::size_t>(sample)]) - pedestal;
  }
  return values;
}

double dot(const std::vector<double>& lhs, const std::vector<double>& rhs) {
  if (lhs.size() != rhs.size()) {
    throw std::runtime_error("internal vector-size mismatch");
  }
  return std::inner_product(lhs.begin(), lhs.end(), rhs.begin(), 0.0);
}

double sample_rms(const std::vector<double>& values) {
  if (values.size() < 2U) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double mean = average(values);
  double sum = 0.0;
  for (const double value : values) {
    sum += (value - mean) * (value - mean);
  }
  return std::sqrt(sum / static_cast<double>(values.size() - 1U));
}

std::vector<double> matrix_vector(
    const std::vector<std::vector<double>>& matrix,
    const std::vector<double>& vector) {
  std::vector<double> result(matrix.size(), 0.0);
  for (std::size_t row = 0; row < matrix.size(); ++row) {
    result[row] = dot(matrix[row], vector);
  }
  return result;
}

std::vector<std::vector<double>> precision_matrix(
    const LinearModel& model, const NoiseModel noise_model,
    const double shrinkage) {
  const int dimension = static_cast<int>(model.covariance.size());
  TMatrixD covariance(dimension, dimension);
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column < dimension; ++column) {
      double value = row == column ? 1.0 : 0.0;
      if (noise_model == NoiseModel::diagonal) {
        value = row == column
                    ? model.covariance[static_cast<std::size_t>(row)]
                                      [static_cast<std::size_t>(row)]
                    : 0.0;
      } else if (noise_model == NoiseModel::shrink) {
        value = (1.0 - shrinkage) *
                model.covariance[static_cast<std::size_t>(row)]
                                [static_cast<std::size_t>(column)];
        if (row == column) {
          value += shrinkage *
                   model.covariance[static_cast<std::size_t>(row)]
                                   [static_cast<std::size_t>(row)];
        }
      }
      covariance(row, column) = value;
    }
  }
  const double trace = [&covariance, dimension]() {
    double value = 0.0;
    for (int index = 0; index < dimension; ++index) {
      value += covariance(index, index);
    }
    return value;
  }();
  const double ridge = std::max(1.0e-9, 1.0e-9 * trace / dimension);
  for (int index = 0; index < dimension; ++index) {
    covariance(index, index) += ridge;
  }
  TDecompSVD decomposition(covariance);
  Bool_t okay = kFALSE;
  const TMatrixD inverse = decomposition.Invert(okay);
  if (!okay) {
    throw std::runtime_error("failed to invert trained noise covariance");
  }
  std::vector<std::vector<double>> result(
      static_cast<std::size_t>(dimension),
      std::vector<double>(static_cast<std::size_t>(dimension), 0.0));
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column < dimension; ++column) {
      result[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
          inverse(row, column);
    }
  }
  return result;
}

int peak_sample(const StoredWaveform& waveform, const StudyOptions& options) {
  const int last = std::min(options.fit_end, 12);
  int best_sample = options.fit_start;
  std::uint16_t best_value = waveform[static_cast<std::size_t>(best_sample)];
  for (int sample = options.fit_start + 1; sample <= last; ++sample) {
    const std::uint16_t value = waveform[static_cast<std::size_t>(sample)];
    if (value > best_value) {
      best_value = value;
      best_sample = sample;
    }
  }
  return best_sample;
}

std::vector<Candidate> make_candidates(const StudyOptions& options) {
  std::vector<Candidate> candidates;
  const auto add = [&candidates](Candidate candidate) {
    candidate.id = static_cast<int>(candidates.size());
    candidates.push_back(std::move(candidate));
  };
  const std::string box_key = "box" + std::to_string(options.box_start) + "_" +
                              std::to_string(options.box_end);
  const std::string box_label = "Box [" + std::to_string(options.box_start) +
                                "," + std::to_string(options.box_end) + "]";
  add(Candidate{-1, box_key, box_label, NoiseModel::box, 0.0,
                false, 1.0, false});
  add(Candidate{-1, box_key + "_phase", box_label + " + trained peak phase",
                NoiseModel::box, 0.0, false, 1.0, true});
  add(Candidate{-1, "mf_white", "Template MF, white", NoiseModel::white,
                0.0, false, 1.0, false});
  add(Candidate{-1, "mf_diagonal", "Template MF, diagonal",
                NoiseModel::diagonal, 0.0, false, 1.0, false});
  for (const double shrinkage : {0.1, 0.25, 0.5}) {
    std::ostringstream key;
    key << "mf_shrink_" << std::fixed << std::setprecision(2) << shrinkage;
    std::ostringstream label;
    label << "Template MF, shrink " << shrinkage;
    add(Candidate{-1, key.str(), label.str(), NoiseModel::shrink, shrinkage,
                  false, 1.0, false});
  }
  add(Candidate{-1, "robust_white", "Template+d+constant, white",
                NoiseModel::white, 0.0, true, 1.0, false});
  add(Candidate{-1, "robust_diagonal", "Template+d+constant, diagonal",
                NoiseModel::diagonal, 0.0, true, 1.0, false});
  for (const double shrinkage : {0.1, 0.5}) {
    std::ostringstream key;
    key << "robust_shrink_" << std::fixed << std::setprecision(2)
        << shrinkage;
    std::ostringstream label;
    label << "Template+d+constant, shrink " << shrinkage;
    add(Candidate{-1, key.str(), label.str(), NoiseModel::shrink, shrinkage,
                  true, 1.0, false});
  }
  for (const NoiseModel model : {NoiseModel::diagonal, NoiseModel::shrink}) {
    for (const double alpha : {0.05, 0.1, 0.2, 0.5}) {
      const double shrinkage = model == NoiseModel::shrink ? 0.1 : 0.0;
      std::ostringstream key;
      key << "blend_" << (model == NoiseModel::diagonal ? "diag" : "shrink010")
          << "_a" << std::fixed << std::setprecision(2) << alpha;
      std::ostringstream label;
      label << "Box/MF " << (model == NoiseModel::diagonal ? "diag" : "shrink .1")
            << ", a=" << alpha;
      add(Candidate{-1, key.str(), label.str(), model, shrinkage, false, alpha,
                    false});
    }
  }
  return candidates;
}

std::vector<double> box_weights(const StudyOptions& options) {
  std::vector<double> weights(static_cast<std::size_t>(kFeatureSamples), 0.0);
  for (int sample = options.box_start; sample <= options.box_end; ++sample) {
    weights[static_cast<std::size_t>(sample - options.fit_start)] = 1.0;
  }
  return weights;
}

std::vector<LinearModel> train_models(
    const StudyOptions& options,
    const RunResult& signal_run,
    const std::vector<ChannelData>& signal_channels,
    const RunResult& pedestal_run,
    const std::vector<ChannelData>& pedestal_channels) {
  std::vector<LinearModel> models(static_cast<std::size_t>(kSipmsPerCrystal));
  const std::vector<double> box = box_weights(options);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    LinearModel& model = models[static_cast<std::size_t>(sipm)];
    model.noise_mean.assign(static_cast<std::size_t>(kFeatureSamples), 0.0);
    model.covariance.assign(
        static_cast<std::size_t>(kFeatureSamples),
        std::vector<double>(static_cast<std::size_t>(kFeatureSamples), 0.0));
    std::vector<std::vector<double>> noise_training;
    for (std::size_t event = 0; event < pedestal_run.event_numbers.size(); ++event) {
      if (event_split(pedestal_run.event_numbers[event],
                      options.macroblock_width) != DataSplit::training) {
        continue;
      }
      noise_training.push_back(feature_vector(
          pedestal_channels[static_cast<std::size_t>(sipm)].event_waveforms[event],
          options));
    }
    if (noise_training.size() < 100U) {
      throw std::runtime_error("too few Run " +
                               std::to_string(options.pedestal_run) +
                               " training events");
    }
    for (const auto& values : noise_training) {
      for (int sample = 0; sample < kFeatureSamples; ++sample) {
        model.noise_mean[static_cast<std::size_t>(sample)] +=
            values[static_cast<std::size_t>(sample)];
      }
    }
    for (double& value : model.noise_mean) {
      value /= static_cast<double>(noise_training.size());
    }
    for (const auto& values : noise_training) {
      for (int row = 0; row < kFeatureSamples; ++row) {
        for (int column = 0; column < kFeatureSamples; ++column) {
          model.covariance[static_cast<std::size_t>(row)]
                          [static_cast<std::size_t>(column)] +=
              (values[static_cast<std::size_t>(row)] -
               model.noise_mean[static_cast<std::size_t>(row)]) *
              (values[static_cast<std::size_t>(column)] -
               model.noise_mean[static_cast<std::size_t>(column)]);
        }
      }
    }
    for (auto& row : model.covariance) {
      for (double& value : row) {
        value /= static_cast<double>(noise_training.size() - 1U);
      }
    }

    std::vector<double> training_box;
    std::vector<double> early_box;
    std::vector<double> late_box;
    std::vector<std::vector<double>> training_waveforms;
    for (std::size_t event = 0; event < signal_run.event_numbers.size(); ++event) {
      if (event_split(signal_run.event_numbers[event],
                      options.macroblock_width) != DataSplit::training) {
        continue;
      }
      const StoredWaveform& waveform =
          signal_channels[static_cast<std::size_t>(sipm)].event_waveforms[event];
      std::vector<double> values = feature_vector(waveform, options);
      for (int sample = 0; sample < kFeatureSamples; ++sample) {
        values[static_cast<std::size_t>(sample)] -=
            model.noise_mean[static_cast<std::size_t>(sample)];
      }
      const double charge = dot(box, values);
      training_box.push_back(charge);
      training_waveforms.push_back(std::move(values));
      const int phase = peak_sample(waveform, options);
      if (phase == 6) {
        early_box.push_back(charge);
      } else if (phase >= 7) {
        late_box.push_back(charge);
      }
    }
    const std::string stem = "waveform_training_sipm" + std::to_string(sipm);
    model.training_box_fit = fit_high_energy_peak(
        training_box, options.fit_window_sigma, stem + "_box");
    if (!model.training_box_fit.valid) {
      throw std::runtime_error("training box fit failed for SiPM " +
                               std::to_string(sipm));
    }
    model.training_early_fit = fit_high_energy_peak(
        early_box, options.fit_window_sigma, stem + "_early",
        &model.training_box_fit);
    model.training_late_fit = fit_high_energy_peak(
        late_box, options.fit_window_sigma, stem + "_late",
        &model.training_box_fit);
    model.early_events = early_box.size();
    model.late_events = late_box.size();
    if (model.training_early_fit.valid && model.training_late_fit.valid &&
        model.training_late_fit.mean > 0.0) {
      model.late_phase_scale =
          model.training_early_fit.mean / model.training_late_fit.mean;
    }

    model.waveform_template.assign(static_cast<std::size_t>(kFeatureSamples),
                                   0.0);
    for (std::size_t event = 0; event < training_box.size(); ++event) {
      const double charge = training_box[event];
      if (charge < model.training_box_fit.range_low ||
          charge > model.training_box_fit.range_high) {
        continue;
      }
      ++model.template_events;
      for (int sample = 0; sample < kFeatureSamples; ++sample) {
        model.waveform_template[static_cast<std::size_t>(sample)] +=
            training_waveforms[event][static_cast<std::size_t>(sample)];
      }
    }
    if (model.template_events < 100U) {
      throw std::runtime_error("too few high-energy template events for SiPM " +
                               std::to_string(sipm));
    }
    for (double& value : model.waveform_template) {
      value /= static_cast<double>(model.template_events);
    }
    const double normalization = dot(box, model.waveform_template);
    if (!(normalization > 0.0)) {
      throw std::runtime_error("non-positive waveform template normalization");
    }
    for (double& value : model.waveform_template) {
      value /= normalization;
    }
    model.derivative.assign(static_cast<std::size_t>(kFeatureSamples), 0.0);
    for (int sample = 0; sample < kFeatureSamples; ++sample) {
      const int before = std::max(0, sample - 1);
      const int after = std::min(kFeatureSamples - 1, sample + 1);
      model.derivative[static_cast<std::size_t>(sample)] =
          0.5 * (model.waveform_template[static_cast<std::size_t>(after)] -
                 model.waveform_template[static_cast<std::size_t>(before)]);
    }
  }
  return models;
}

std::vector<double> candidate_weights(const Candidate& candidate,
                                      const LinearModel& model,
                                      const StudyOptions& options) {
  const std::vector<double> box = box_weights(options);
  if (candidate.noise_model == NoiseModel::box) {
    return box;
  }
  const auto precision =
      precision_matrix(model, candidate.noise_model, candidate.shrinkage);
  std::vector<std::vector<double>> design{model.waveform_template};
  if (candidate.timing_robust) {
    design.push_back(model.derivative);
    design.push_back(std::vector<double>(static_cast<std::size_t>(kFeatureSamples),
                                         1.0));
  }
  // The first GLS parameter is pulse amplitude; derivative and constant are
  // fitted nuisances.  Taking its row imposes unit template response and zero
  // response to both nuisance columns.
  std::vector<double> matched =
      waveform_estimator::make_gls_estimator(design, precision)
          .parameter_weights.front();
  if (candidate.blend_alpha < 1.0) {
    for (std::size_t sample = 0; sample < matched.size(); ++sample) {
      matched[sample] = (1.0 - candidate.blend_alpha) * box[sample] +
                        candidate.blend_alpha * matched[sample];
    }
  }
  return matched;
}

double quadratic_form(const std::vector<double>& weights,
                      const std::vector<std::vector<double>>& covariance) {
  return dot(weights, matrix_vector(covariance, weights));
}

double estimate_event(const StoredWaveform& waveform,
                      const StudyOptions& options,
                      const LinearModel& model,
                      const Candidate& candidate,
                      const std::vector<double>& weights) {
  std::vector<double> values = feature_vector(waveform, options);
  for (int sample = 0; sample < kFeatureSamples; ++sample) {
    values[static_cast<std::size_t>(sample)] -=
        model.noise_mean[static_cast<std::size_t>(sample)];
  }
  double estimate = dot(weights, values);
  if (candidate.phase_corrected && peak_sample(waveform, options) >= 7) {
    estimate *= model.late_phase_scale;
  }
  return estimate;
}

double finite_mean(const std::vector<double>& values) {
  std::vector<double> finite;
  for (const double value : values) {
    if (std::isfinite(value)) {
      finite.push_back(value);
    }
  }
  return finite.empty() ? std::numeric_limits<double>::quiet_NaN()
                        : average(finite);
}

double finite_median(std::vector<double> values) {
  values.erase(std::remove_if(values.begin(), values.end(),
                              [](const double value) {
                                return !std::isfinite(value);
                              }),
               values.end());
  return values.empty() ? std::numeric_limits<double>::quiet_NaN()
                        : quantile(std::move(values), 0.5);
}

std::vector<CandidateResult> evaluate_candidates(
    const StudyOptions& options,
    const std::vector<Candidate>& candidates,
    const std::vector<LinearModel>& models,
    const RunResult& signal_run,
    const std::vector<ChannelData>& signal_channels,
    const RunResult& pedestal_run,
    const std::vector<ChannelData>& pedestal_channels) {
  std::vector<CandidateResult> results;
  results.reserve(candidates.size());
  for (const Candidate& candidate : candidates) {
    CandidateResult result;
    result.definition = candidate;
    result.mean_resolution.fill(std::numeric_limits<double>::quiet_NaN());
    result.median_resolution.fill(std::numeric_limits<double>::quiet_NaN());
    result.mean_observed_pedestal_rms.fill(
        std::numeric_limits<double>::quiet_NaN());
    result.channels.resize(static_cast<std::size_t>(kSipmsPerCrystal));
    std::vector<double> predicted_noise;
    for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
      ChannelCandidateResult& channel =
          result.channels[static_cast<std::size_t>(sipm)];
      channel.resolutions.fill(std::numeric_limits<double>::quiet_NaN());
      channel.observed_pedestal_rms.fill(
          std::numeric_limits<double>::quiet_NaN());
      channel.mapping = signal_channels[static_cast<std::size_t>(sipm)].map;
      const LinearModel& model = models[static_cast<std::size_t>(sipm)];
      channel.weights = candidate_weights(candidate, model, options);
      channel.predicted_pedestal_rms = candidate.phase_corrected
          ? std::numeric_limits<double>::quiet_NaN()
          : std::sqrt(std::max(
                0.0, quadratic_form(channel.weights, model.covariance)));
      predicted_noise.push_back(channel.predicted_pedestal_rms);
      for (std::size_t event = 0; event < signal_run.event_numbers.size(); ++event) {
        const int split = static_cast<int>(event_split(
            signal_run.event_numbers[event], options.macroblock_width));
        if (split == static_cast<int>(DataSplit::lockbox)) {
          continue;
        }
        channel.signal_values[static_cast<std::size_t>(split)].push_back(
            estimate_event(signal_channels[static_cast<std::size_t>(sipm)]
                               .event_waveforms[event],
                           options, model, candidate, channel.weights));
      }
      for (std::size_t event = 0; event < pedestal_run.event_numbers.size(); ++event) {
        const int split = static_cast<int>(event_split(
            pedestal_run.event_numbers[event], options.macroblock_width));
        if (split == static_cast<int>(DataSplit::lockbox)) {
          continue;
        }
        channel.pedestal_values[static_cast<std::size_t>(split)].push_back(
            estimate_event(pedestal_channels[static_cast<std::size_t>(sipm)]
                               .event_waveforms[event],
                           options, model, candidate, channel.weights));
      }
      for (int split = 0; split < static_cast<int>(DataSplit::lockbox);
           ++split) {
        const GaussianFitResult* anchor =
            split >= static_cast<int>(DataSplit::validation)
                ? &channel.signal_fits[static_cast<std::size_t>(DataSplit::tuning)]
                : nullptr;
        channel.signal_fits[static_cast<std::size_t>(split)] =
            fit_high_energy_peak(
                channel.signal_values[static_cast<std::size_t>(split)],
                options.fit_window_sigma,
                "waveform_" + candidate.key + "_sipm" +
                    std::to_string(sipm) + "_" +
                    split_name(static_cast<DataSplit>(split)),
                anchor);
        const auto& fit = channel.signal_fits[static_cast<std::size_t>(split)];
        channel.resolutions[static_cast<std::size_t>(split)] =
            fit.valid && fit.mean > 0.0
                ? fit.sigma / fit.mean
                : std::numeric_limits<double>::quiet_NaN();
        channel.observed_pedestal_rms[static_cast<std::size_t>(split)] =
            sample_rms(channel.pedestal_values[static_cast<std::size_t>(split)]);
      }
    }
    result.mean_predicted_pedestal_rms = finite_mean(predicted_noise);
    for (int split = 0; split < static_cast<int>(DataSplit::lockbox); ++split) {
      std::vector<double> resolutions;
      std::vector<double> pedestal_rms;
      for (const auto& channel : result.channels) {
        const double resolution =
            channel.resolutions[static_cast<std::size_t>(split)];
        if (std::isfinite(resolution)) {
          ++result.valid_channels[static_cast<std::size_t>(split)];
          resolutions.push_back(resolution);
        }
        pedestal_rms.push_back(
            channel.observed_pedestal_rms[static_cast<std::size_t>(split)]);
      }
      result.mean_resolution[static_cast<std::size_t>(split)] =
          finite_mean(resolutions);
      result.median_resolution[static_cast<std::size_t>(split)] =
          finite_median(resolutions);
      result.mean_observed_pedestal_rms[static_cast<std::size_t>(split)] =
          finite_mean(pedestal_rms);
    }
    const std::size_t tuning = static_cast<std::size_t>(DataSplit::tuning);
    result.tuning_eligible =
        result.valid_channels[tuning] == kSipmsPerCrystal &&
        std::isfinite(result.mean_resolution[tuning]) &&
        std::all_of(result.channels.begin(), result.channels.end(),
                    [tuning](const ChannelCandidateResult& channel) {
                      return channel.signal_fits[tuning].valid &&
                             !fit_quality_warning(channel.signal_fits[tuning]);
                    });
    results.push_back(std::move(result));
  }
  return results;
}

void evaluate_frozen_lockbox(
    const StudyOptions& options,
    const std::vector<LinearModel>& models,
    const RunResult& signal_run,
    const std::vector<ChannelData>& signal_channels,
    const RunResult& pedestal_run,
    const std::vector<ChannelData>& pedestal_channels,
    const std::set<std::size_t>& frozen_candidates,
    std::vector<CandidateResult>& results) {
  const std::size_t lockbox = static_cast<std::size_t>(DataSplit::lockbox);
  const std::size_t tuning = static_cast<std::size_t>(DataSplit::tuning);
  for (const std::size_t index : frozen_candidates) {
    if (index >= results.size()) {
      throw std::runtime_error("invalid frozen candidate index");
    }
    CandidateResult& result = results[index];
    std::vector<double> resolutions;
    std::vector<double> pedestal_rms;
    for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
      ChannelCandidateResult& channel =
          result.channels[static_cast<std::size_t>(sipm)];
      const LinearModel& model = models[static_cast<std::size_t>(sipm)];
      for (std::size_t event = 0; event < signal_run.event_numbers.size();
           ++event) {
        if (event_split(signal_run.event_numbers[event],
                        options.macroblock_width) != DataSplit::lockbox) {
          continue;
        }
        channel.signal_values[lockbox].push_back(estimate_event(
            signal_channels[static_cast<std::size_t>(sipm)]
                .event_waveforms[event],
            options, model, result.definition, channel.weights));
      }
      for (std::size_t event = 0; event < pedestal_run.event_numbers.size();
           ++event) {
        if (event_split(pedestal_run.event_numbers[event],
                        options.macroblock_width) != DataSplit::lockbox) {
          continue;
        }
        channel.pedestal_values[lockbox].push_back(estimate_event(
            pedestal_channels[static_cast<std::size_t>(sipm)]
                .event_waveforms[event],
            options, model, result.definition, channel.weights));
      }
      channel.signal_fits[lockbox] = fit_high_energy_peak(
          channel.signal_values[lockbox], options.fit_window_sigma,
          "waveform_" + result.definition.key + "_sipm" +
              std::to_string(sipm) + "_lockbox",
          &channel.signal_fits[tuning]);
      const GaussianFitResult& fit = channel.signal_fits[lockbox];
      channel.resolutions[lockbox] =
          fit.valid && fit.mean > 0.0
              ? fit.sigma / fit.mean
              : std::numeric_limits<double>::quiet_NaN();
      channel.observed_pedestal_rms[lockbox] =
          sample_rms(channel.pedestal_values[lockbox]);
      if (std::isfinite(channel.resolutions[lockbox])) {
        ++result.valid_channels[lockbox];
        resolutions.push_back(channel.resolutions[lockbox]);
      }
      pedestal_rms.push_back(channel.observed_pedestal_rms[lockbox]);
    }
    result.mean_resolution[lockbox] = finite_mean(resolutions);
    result.median_resolution[lockbox] = finite_median(resolutions);
    result.mean_observed_pedestal_rms[lockbox] = finite_mean(pedestal_rms);
  }
}

std::size_t choose_tuning_candidate(const std::vector<CandidateResult>& results) {
  std::size_t best = 0U;
  double best_score = std::numeric_limits<double>::infinity();
  for (std::size_t index = 0; index < results.size(); ++index) {
    const auto& result = results[index];
    const double score =
        result.mean_resolution[static_cast<std::size_t>(DataSplit::tuning)];
    if (result.tuning_eligible && score < best_score) {
      best = index;
      best_score = score;
    }
  }
  if (!std::isfinite(best_score)) {
    throw std::runtime_error("no candidate has 16 valid tuning fits");
  }
  return best;
}

std::size_t choose_recommendation(const std::vector<CandidateResult>& results,
                                  const std::size_t tuned) {
  const std::size_t baseline = 0U;
  if (tuned == baseline) {
    return baseline;
  }
  const auto split = static_cast<std::size_t>(DataSplit::validation);
  const bool complete =
      results[tuned].valid_channels[split] == kSipmsPerCrystal &&
      results[baseline].valid_channels[split] == kSipmsPerCrystal &&
      std::all_of(results[tuned].channels.begin(), results[tuned].channels.end(),
                  [split](const ChannelCandidateResult& channel) {
                    return channel.signal_fits[split].valid &&
                           !fit_quality_warning(channel.signal_fits[split]);
                  }) &&
      std::all_of(results[baseline].channels.begin(),
                  results[baseline].channels.end(),
                  [split](const ChannelCandidateResult& channel) {
                    return channel.signal_fits[split].valid &&
                           !fit_quality_warning(channel.signal_fits[split]);
                  });
  return complete && results[tuned].mean_resolution[split] <
                         results[baseline].mean_resolution[split]
             ? tuned
             : baseline;
}

void write_candidate_csv(const StudyOptions& options,
                         const std::vector<CandidateResult>& results,
                         const std::size_t tuned,
                         const std::size_t recommended) {
  std::ofstream output(join_path({options.output, "candidate_results.csv"}));
  output << "candidate_id,key,label,noise_model,shrinkage,timing_robust,blend_alpha,"
            "phase_corrected,tuning_eligible,selected_on_tuning,recommended_after_validation,"
            "training_resolution,tuning_resolution,validation_resolution,lockbox_resolution,"
            "training_valid_channels,tuning_valid_channels,validation_valid_channels,"
            "lockbox_valid_channels,predicted_pedestal_rms,training_pedestal_rms,"
            "tuning_pedestal_rms,validation_pedestal_rms,lockbox_pedestal_rms\n";
  output << std::setprecision(10);
  for (std::size_t index = 0; index < results.size(); ++index) {
    const auto& result = results[index];
    output << result.definition.id << ',' << result.definition.key << ','
           << '"' << result.definition.label << '"' << ','
           << static_cast<int>(result.definition.noise_model) << ','
           << result.definition.shrinkage << ','
           << result.definition.timing_robust << ','
           << result.definition.blend_alpha << ','
           << result.definition.phase_corrected << ','
           << result.tuning_eligible << ',' << (index == tuned) << ','
           << (index == recommended);
    for (int split = 0; split < kSplitCount; ++split) {
      output << ',' << result.mean_resolution[static_cast<std::size_t>(split)];
    }
    for (int split = 0; split < kSplitCount; ++split) {
      output << ',' << result.valid_channels[static_cast<std::size_t>(split)];
    }
    output << ',' << result.mean_predicted_pedestal_rms;
    for (int split = 0; split < kSplitCount; ++split) {
      output << ','
             << result.mean_observed_pedestal_rms[static_cast<std::size_t>(split)];
    }
    output << '\n';
  }
}

void write_channel_csv(const StudyOptions& options,
                       const std::vector<CandidateResult>& results) {
  std::ofstream output(join_path({options.output, "channel_results.csv"}));
  output << "candidate_id,key,crystal,sipm,hardware_channel,split,entries,fit_valid,"
            "fit_performance,fit_mean,fit_sigma,resolution,chi2_ndf,"
            "predicted_pedestal_rms,observed_pedestal_rms\n";
  output << std::setprecision(10);
  for (const auto& result : results) {
    for (const auto& channel : result.channels) {
      for (int split = 0; split < kSplitCount; ++split) {
        const auto& fit = channel.signal_fits[static_cast<std::size_t>(split)];
        output << result.definition.id << ',' << result.definition.key << ','
               << channel.mapping.crystal << ',' << channel.mapping.sipm << ','
               << channel.mapping.channel << ','
               << split_name(static_cast<DataSplit>(split)) << ','
               << fit.entries << ',' << fit.valid << ','
               << fit_performance_label(fit) << ',' << fit.mean << ','
               << fit.sigma << ','
               << channel.resolutions[static_cast<std::size_t>(split)] << ','
               << fit.chi2_ndf << ',' << channel.predicted_pedestal_rms << ','
               << channel.observed_pedestal_rms[static_cast<std::size_t>(split)]
               << '\n';
      }
    }
  }
}

void write_templates_csv(const StudyOptions& options,
                         const std::vector<LinearModel>& models,
                         const std::vector<CandidateResult>& results) {
  std::ofstream output(
      join_path({options.output, "templates_and_weights.csv"}));
  output << "crystal,sipm,sample,noise_mean,noise_variance,template,derivative,"
            "template_events,early_events,late_events,late_phase_scale,candidate_id,"
            "candidate_key,weight\n";
  output << std::setprecision(10);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    const auto& model = models[static_cast<std::size_t>(sipm)];
    for (const auto& result : results) {
      const auto& weights =
          result.channels[static_cast<std::size_t>(sipm)].weights;
      for (int feature = 0; feature < kFeatureSamples; ++feature) {
        output << options.crystal << ',' << sipm << ','
               << options.fit_start + feature << ','
               << model.noise_mean[static_cast<std::size_t>(feature)] << ','
               << model.covariance[static_cast<std::size_t>(feature)]
                                  [static_cast<std::size_t>(feature)]
               << ',' << model.waveform_template[static_cast<std::size_t>(feature)]
               << ',' << model.derivative[static_cast<std::size_t>(feature)]
               << ',' << model.template_events << ',' << model.early_events << ','
               << model.late_events << ',' << model.late_phase_scale << ','
               << result.definition.id << ',' << result.definition.key << ','
               << weights[static_cast<std::size_t>(feature)] << '\n';
      }
    }
  }
}

void write_summary(const StudyOptions& options,
                   const RunResult& signal_run,
                   const RunResult& pedestal_run,
                   const std::vector<LinearModel>& models,
                   const std::vector<CandidateResult>& results,
                   const std::size_t tuned,
                   const std::size_t recommended) {
  std::ofstream output(join_path({options.output, "summary.txt"}));
  const auto& baseline = results.front();
  const auto& selected = results[tuned];
  const auto& production = results[recommended];
  const auto count_splits = [&options](const RunResult& run) {
    std::array<std::size_t, kSplitCount> counts{};
    for (const std::uint32_t event_number : run.event_numbers) {
      ++counts[static_cast<std::size_t>(
          event_split(event_number, options.macroblock_width))];
    }
    return counts;
  };
  const auto signal_counts = count_splits(signal_run);
  const auto pedestal_counts = count_splits(pedestal_run);
  output << std::fixed << std::setprecision(4)
         << "Waveform-estimator optimization\n"
         << "================================\n"
         << "Signal run: " << options.signal_run << " (crystal "
         << options.crystal << ")\n"
         << "Pedestal run: " << options.pedestal_run << "\n"
         << "Clean common 16-channel events: signal "
         << signal_run.selected_events << ", pedestal "
         << pedestal_run.selected_events << "\n"
         << "Pedestal: mean samples 0-" << options.pedestal_samples - 1
         << "; filter samples " << options.fit_start << '-'
         << options.fit_end << "; baseline box " << options.box_start << '-'
         << options.box_end << "\n"
         << "Split: event-number macroblocks of width "
         << options.macroblock_width
         << ", phases 0-1 training, 2 tuning, 3 validation, 4 lockbox.\n\n"
         << "Selected events by split (training/tuning/validation/lockbox): "
         << "signal " << signal_counts[0] << '/' << signal_counts[1] << '/'
         << signal_counts[2] << '/' << signal_counts[3] << ", pedestal "
         << pedestal_counts[0] << '/' << pedestal_counts[1] << '/'
         << pedestal_counts[2] << '/' << pedestal_counts[3] << ".\n\n"
         << "Templates and Run " << options.pedestal_run
         << " noise mean/covariance were trained only on "
            "training macroblocks. High-energy template events lie inside the "
            "training box-peak Gaussian range. All candidates use one global "
            "configuration, with separately trained weights for each SiPM.\n\n"
         << "Tuning-selected candidate: " << selected.definition.key << " ("
         << selected.definition.label << ")\n"
         << "Recommendation after validation: " << production.definition.key
         << " (" << production.definition.label << ")\n\n"
         << "Mean of 16 per-channel Gaussian sigma/mean (%)\n"
         << "                                   tuning  validation  lockbox\n";
  const auto write_row = [&output](const std::string& label,
                                   const CandidateResult& result) {
    output << std::left << std::setw(34) << label << std::right;
    for (const DataSplit split : {DataSplit::tuning, DataSplit::validation,
                                  DataSplit::lockbox}) {
      output << std::setw(11)
             << 100.0 * result.mean_resolution[static_cast<std::size_t>(split)];
    }
    output << '\n';
  };
  write_row(baseline.definition.label, baseline);
  if (tuned != 0U) {
    write_row("Tuning-selected", selected);
  }
  if (recommended != 0U && recommended != tuned) {
    write_row("Validated recommendation", production);
  }
  output << "\nMean predicted/training-observed Run " << options.pedestal_run
         << " pedestal RMS\n";
  for (const std::size_t index : std::set<std::size_t>{0U, tuned, recommended}) {
    output << "  " << results[index].definition.key << ": ";
    if (std::isfinite(results[index].mean_predicted_pedestal_rms)) {
      output << results[index].mean_predicted_pedestal_rms;
    } else {
      output << "n/a (nonlinear estimator)";
    }
    output << " / "
           << results[index].mean_observed_pedestal_rms[
                  static_cast<std::size_t>(DataSplit::training)]
           << " ADC-sum-equivalent units\n";
  }
  std::vector<double> phase_scales;
  for (const auto& model : models) {
    phase_scales.push_back(model.late_phase_scale);
  }
  output << "\nPeak-phase correction is learned on training only: peak sample 6 "
            "is early, peak >=7 is late, and late charge is multiplied by the "
            "training early/late Gaussian-mean ratio. Mean late scale: "
         << finite_mean(phase_scales) << "\n\n"
         << "Decision rule: minimize the mean resolution over 16 valid tuning "
            "fits. Promote that frozen candidate only if it also beats the box "
            "on validation. The procedural lockbox is reported only after this "
            "decision and was not used to choose the estimator.\n";
}

void write_root_output(TFile& output,
                       const StudyOptions& options,
                       const std::vector<LinearModel>& models,
                       const std::vector<CandidateResult>& results,
                       const std::size_t tuned,
                       const std::size_t recommended) {
  output.cd();
  TTree candidate_tree("candidates", "Waveform estimator candidates");
  int candidate_id = 0;
  std::string key;
  std::string label;
  bool selected_on_tuning = false;
  bool recommended_after_validation = false;
  bool timing_robust = false;
  bool phase_corrected = false;
  double shrinkage = 0.0;
  double blend_alpha = 0.0;
  double resolution[kSplitCount]{};
  double pedestal_rms[kSplitCount]{};
  double predicted_pedestal_rms = 0.0;
  candidate_tree.Branch("candidate_id", &candidate_id);
  candidate_tree.Branch("key", &key);
  candidate_tree.Branch("label", &label);
  candidate_tree.Branch("selected_on_tuning", &selected_on_tuning);
  candidate_tree.Branch("recommended_after_validation",
                        &recommended_after_validation);
  candidate_tree.Branch("timing_robust", &timing_robust);
  candidate_tree.Branch("phase_corrected", &phase_corrected);
  candidate_tree.Branch("shrinkage", &shrinkage);
  candidate_tree.Branch("blend_alpha", &blend_alpha);
  candidate_tree.Branch("resolution", resolution,
                        ("resolution[" + std::to_string(kSplitCount) + "]/D").c_str());
  candidate_tree.Branch("pedestal_rms", pedestal_rms,
                        ("pedestal_rms[" + std::to_string(kSplitCount) + "]/D").c_str());
  candidate_tree.Branch("predicted_pedestal_rms", &predicted_pedestal_rms);
  for (std::size_t index = 0; index < results.size(); ++index) {
    const auto& result = results[index];
    candidate_id = result.definition.id;
    key = result.definition.key;
    label = result.definition.label;
    selected_on_tuning = index == tuned;
    recommended_after_validation = index == recommended;
    timing_robust = result.definition.timing_robust;
    phase_corrected = result.definition.phase_corrected;
    shrinkage = result.definition.shrinkage;
    blend_alpha = result.definition.blend_alpha;
    predicted_pedestal_rms = result.mean_predicted_pedestal_rms;
    for (int split = 0; split < kSplitCount; ++split) {
      resolution[split] = result.mean_resolution[static_cast<std::size_t>(split)];
      pedestal_rms[split] =
          result.mean_observed_pedestal_rms[static_cast<std::size_t>(split)];
    }
    candidate_tree.Fill();
  }
  candidate_tree.Write();

  TTree detail("channel_samples", "Templates, covariance diagonal, and weights");
  int crystal = options.crystal;
  int sipm = 0;
  int sample = 0;
  int hardware_channel = 0;
  double template_value = 0.0;
  double derivative = 0.0;
  double noise_mean = 0.0;
  double noise_variance = 0.0;
  double weight = 0.0;
  double phase_scale = 1.0;
  detail.Branch("crystal", &crystal);
  detail.Branch("sipm", &sipm);
  detail.Branch("hardware_channel", &hardware_channel);
  detail.Branch("sample", &sample);
  detail.Branch("candidate_id", &candidate_id);
  detail.Branch("template", &template_value);
  detail.Branch("derivative", &derivative);
  detail.Branch("noise_mean", &noise_mean);
  detail.Branch("noise_variance", &noise_variance);
  detail.Branch("weight", &weight);
  detail.Branch("late_phase_scale", &phase_scale);
  for (sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    const auto& model = models[static_cast<std::size_t>(sipm)];
    phase_scale = model.late_phase_scale;
    hardware_channel = results.front().channels[static_cast<std::size_t>(sipm)]
                           .mapping.channel;
    for (const auto& result : results) {
      candidate_id = result.definition.id;
      for (int feature = 0; feature < kFeatureSamples; ++feature) {
        sample = options.fit_start + feature;
        template_value =
            model.waveform_template[static_cast<std::size_t>(feature)];
        derivative = model.derivative[static_cast<std::size_t>(feature)];
        noise_mean = model.noise_mean[static_cast<std::size_t>(feature)];
        noise_variance = model.covariance[static_cast<std::size_t>(feature)]
                                         [static_cast<std::size_t>(feature)];
        weight = result.channels[static_cast<std::size_t>(sipm)]
                     .weights[static_cast<std::size_t>(feature)];
        detail.Fill();
      }
    }
  }
  detail.Write();
}

void draw_summary_page(TFile& root,
                       const StudyOptions& options,
                       const std::vector<CandidateResult>& results,
                       const std::size_t tuned,
                       const std::size_t recommended,
                       ReportWriter& report) {
  root.cd();
  TCanvas canvas("waveform_summary", "Waveform estimator summary", 1500, 950);
  TLatex text;
  text.SetNDC();
  text.SetTextSize(0.032);
  text.DrawLatex(0.07, 0.93,
                 ("Crystal " + std::to_string(options.crystal) +
                  ", beam run " + std::to_string(options.signal_run) +
                  ", pedestal run " + std::to_string(options.pedestal_run))
                     .c_str());
  text.SetTextSize(0.027);
  text.DrawLatex(0.07, 0.87,
                 "Training 40% | tuning 20% | validation 20% | procedural lockbox 20%; macroblocks kept intact");
  text.DrawLatex(0.07, 0.82,
                 "Templates and pedestal mean/covariance use training only; selection uses tuning only");
  text.SetTextSize(0.031);
  text.DrawLatex(0.07, 0.74,
                 ("Tuning-selected: " + results[tuned].definition.label).c_str());
  text.DrawLatex(0.07, 0.69,
                 ("Validated recommendation: " +
                  results[recommended].definition.label)
                     .c_str());
  text.SetTextSize(0.026);
  text.DrawLatex(0.10, 0.60, "Mean of 16 Gaussian #sigma/#mu (%)");
  text.DrawLatex(0.38, 0.55, "tuning");
  text.DrawLatex(0.52, 0.55, "validation");
  text.DrawLatex(0.68, 0.55, "lockbox");
  double y = 0.49;
  for (const std::size_t index : std::set<std::size_t>{0U, tuned, recommended}) {
    text.DrawLatex(0.10, y, results[index].definition.key.c_str());
    for (int column = 0; column < 3; ++column) {
      const DataSplit split = static_cast<DataSplit>(column + 1);
      std::ostringstream value;
      value << std::fixed << std::setprecision(3)
            << 100.0 * results[index].mean_resolution[
                            static_cast<std::size_t>(split)];
      text.DrawLatex(0.38 + 0.15 * column, y, value.str().c_str());
    }
    y -= 0.055;
  }
  text.DrawLatex(0.07, 0.25,
                 "A lower predicted pedestal RMS is not sufficient: the beam-peak resolution is the selection metric.");
  text.DrawLatex(0.07, 0.20,
                 "Only the box and validated recommendation were evaluated on lockbox after the decision was frozen.");
  report.save(canvas, join_path({options.output, "plots", "summary.png"}));
}

void draw_templates_page(TFile& root,
                         const StudyOptions& options,
                         const std::vector<LinearModel>& models,
                         const CandidateResult& selected,
                         const std::string& output_stem,
                         ReportWriter& report) {
  root.cd();
  TCanvas canvas(("waveform_" + output_stem).c_str(),
                 selected.definition.label.c_str(), 1800, 1350);
  canvas.Divide(4, 4, 0.003, 0.003);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    canvas.cd(sipm + 1);
    gPad->SetGrid();
    const auto& model = models[static_cast<std::size_t>(sipm)];
    const auto& weights = selected.channels[static_cast<std::size_t>(sipm)].weights;
    TH1D shape((output_stem + "_shape_" + std::to_string(sipm)).c_str(),
               ("SiPM " + std::to_string(sipm) + ";ADC sample;Normalized shape")
                   .c_str(),
               kFeatureSamples, options.fit_start - 0.5,
               options.fit_end + 0.5);
    TH1D weight_hist((output_stem + "_weight_" + std::to_string(sipm)).c_str(),
                     shape.GetTitle(), kFeatureSamples,
                     options.fit_start - 0.5, options.fit_end + 0.5);
    const double template_scale = *std::max_element(
        model.waveform_template.begin(), model.waveform_template.end());
    double weight_scale = 0.0;
    for (const double value : weights) {
      weight_scale = std::max(weight_scale, std::abs(value));
    }
    for (int sample = 0; sample < kFeatureSamples; ++sample) {
      shape.SetBinContent(sample + 1,
                          model.waveform_template[static_cast<std::size_t>(sample)] /
                              template_scale);
      weight_hist.SetBinContent(
          sample + 1, weights[static_cast<std::size_t>(sample)] / weight_scale);
    }
    shape.SetMinimum(-1.15);
    shape.SetMaximum(1.20);
    shape.SetLineColor(kAzure + 2);
    shape.SetLineWidth(3);
    weight_hist.SetLineColor(kRed + 1);
    weight_hist.SetLineWidth(2);
    weight_hist.SetLineStyle(2);
    shape.DrawCopy("hist");
    weight_hist.DrawCopy("hist same");
    if (sipm == 0) {
      TLegend legend(0.52, 0.72, 0.94, 0.91);
      legend.SetTextSize(0.040);
      legend.AddEntry(&shape, "Template / max", "l");
      const std::string weight_label =
          selected.definition.noise_model == NoiseModel::box
              ? "Selected box weights / max|w|"
              : selected.definition.key + " weights / max|w|";
      legend.AddEntry(&weight_hist, weight_label.c_str(), "l");
      legend.DrawClone();
    }
    shape.Write();
    weight_hist.Write();
  }
  report.save(canvas,
              join_path({options.output, "plots", output_stem + ".png"}));
}

void draw_candidate_scan(TFile& root,
                         const StudyOptions& options,
                         const std::vector<CandidateResult>& results,
                         const std::size_t tuned,
                         const std::size_t recommended,
                         ReportWriter& report) {
  root.cd();
  TCanvas canvas("waveform_candidate_scan", "Candidate scan", 1900, 1050);
  canvas.SetBottomMargin(0.27);
  canvas.SetGridy();
  const int bins = static_cast<int>(results.size());
  TH1D tuning("candidate_tuning_resolution",
              "One global estimator across 16 SiPMs;Candidate;Mean Gaussian #sigma/#mu (%)",
              bins, -0.5, bins - 0.5);
  TH1D validation("candidate_validation_resolution", tuning.GetTitle(), bins,
                  -0.5, bins - 0.5);
  TH1D lockbox("candidate_lockbox_resolution", tuning.GetTitle(), bins, -0.5,
               bins - 0.5);
  for (int index = 0; index < bins; ++index) {
    const auto& result = results[static_cast<std::size_t>(index)];
    tuning.SetBinContent(index + 1,
                         100.0 * result.mean_resolution[
                                     static_cast<std::size_t>(DataSplit::tuning)]);
    validation.SetBinContent(
        index + 1,
        100.0 * result.mean_resolution[
                    static_cast<std::size_t>(DataSplit::validation)]);
    const double lockbox_resolution =
        result.mean_resolution[static_cast<std::size_t>(DataSplit::lockbox)];
    if (std::isfinite(lockbox_resolution)) {
      lockbox.SetBinContent(index + 1, 100.0 * lockbox_resolution);
    }
    tuning.GetXaxis()->SetBinLabel(index + 1, result.definition.key.c_str());
  }
  tuning.GetXaxis()->LabelsOption("v");
  tuning.SetMarkerStyle(20);
  tuning.SetMarkerColor(kAzure + 2);
  tuning.SetLineColor(kAzure + 2);
  validation.SetMarkerStyle(21);
  validation.SetMarkerColor(kOrange + 7);
  validation.SetLineColor(kOrange + 7);
  lockbox.SetMarkerStyle(22);
  lockbox.SetMarkerColor(kGreen + 2);
  lockbox.SetLineColor(kGreen + 2);
  tuning.DrawCopy("P");
  validation.DrawCopy("P same");
  lockbox.DrawCopy("P same");
  TLegend legend(0.70, 0.73, 0.94, 0.91);
  legend.AddEntry(&tuning, "Tuning (select)", "p");
  legend.AddEntry(&validation, "Validation (confirm)", "p");
  legend.AddEntry(&lockbox, "Frozen lockbox only", "p");
  legend.DrawClone();
  gPad->Modified();
  gPad->Update();
  for (const auto& marker :
       std::vector<std::pair<std::size_t, int>>{{tuned, kMagenta + 2},
                                                {recommended, kBlack}}) {
    TLine line(static_cast<double>(marker.first), gPad->GetUymin(),
               static_cast<double>(marker.first), gPad->GetUymax());
    line.SetLineColor(marker.second);
    line.SetLineStyle(2);
    line.SetLineWidth(2);
    line.DrawClone();
  }
  tuning.Write();
  validation.Write();
  lockbox.Write();
  report.save(canvas,
              join_path({options.output, "plots", "candidate_scan.png"}));
}

void draw_resolution_comparison(TFile& root,
                                const StudyOptions& options,
                                const std::vector<LinearModel>& models,
                                const CandidateResult& baseline,
                                const CandidateResult& selected,
                                ReportWriter& report) {
  root.cd();
  TCanvas canvas("waveform_resolution_comparison", "Resolution comparison",
                 1700, 950);
  canvas.Divide(2, 2, 0.01, 0.01);
  const std::array<DataSplit, 3> splits = {
      DataSplit::tuning, DataSplit::validation, DataSplit::lockbox};
  for (int panel = 0; panel < 3; ++panel) {
    canvas.cd(panel + 1);
    gPad->SetGridy();
    const DataSplit split = splits[static_cast<std::size_t>(panel)];
    TH1D base(("resolution_base_" + std::string(split_name(split))).c_str(),
              (std::string(split_name(split)) +
               ";SiPM;Gaussian #sigma/#mu (%)")
                  .c_str(),
              kSipmsPerCrystal, -0.5, kSipmsPerCrystal - 0.5);
    TH1D chosen(("resolution_selected_" + std::string(split_name(split))).c_str(),
                base.GetTitle(), kSipmsPerCrystal, -0.5,
                kSipmsPerCrystal - 0.5);
    for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
      base.SetBinContent(
          sipm + 1,
          100.0 * baseline.channels[static_cast<std::size_t>(sipm)]
                      .resolutions[static_cast<std::size_t>(split)]);
      chosen.SetBinContent(
          sipm + 1,
          100.0 * selected.channels[static_cast<std::size_t>(sipm)]
                      .resolutions[static_cast<std::size_t>(split)]);
    }
    base.SetLineColor(kBlack);
    base.SetMarkerColor(kBlack);
    base.SetMarkerStyle(24);
    chosen.SetLineColor(kMagenta + 2);
    chosen.SetMarkerColor(kMagenta + 2);
    chosen.SetMarkerStyle(20);
    base.SetMinimum(0.0);
    base.DrawCopy("P");
    chosen.DrawCopy("P same");
    if (panel == 0) {
      TLegend legend(0.52, 0.72, 0.93, 0.91);
      legend.AddEntry(&base, baseline.definition.label.c_str(), "p");
      legend.AddEntry(&chosen, selected.definition.label.c_str(), "p");
      legend.DrawClone();
    }
    base.Write();
    chosen.Write();
  }
  canvas.cd(4);
  gPad->SetGridy();
  TH1D scales("peak_phase_late_scale",
              "Training-only peak-phase correction;SiPM;late scale early #mu / late #mu",
              kSipmsPerCrystal, -0.5, kSipmsPerCrystal - 0.5);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    scales.SetBinContent(sipm + 1,
                         models[static_cast<std::size_t>(sipm)].late_phase_scale);
  }
  scales.SetMarkerStyle(20);
  scales.DrawCopy("P");
  scales.Write();
  report.save(canvas,
              join_path({options.output, "plots", "resolution_comparison.png"}));
}

void draw_pedestal_page(TFile& root,
                        const StudyOptions& options,
                        const std::vector<CandidateResult>& results,
                        const CandidateResult& baseline,
                        const CandidateResult& selected,
                        ReportWriter& report) {
  root.cd();
  TCanvas canvas("waveform_pedestal_noise", "Pedestal noise", 1700, 800);
  canvas.Divide(2, 1, 0.01, 0.01);
  canvas.cd(1);
  gPad->SetBottomMargin(0.26);
  gPad->SetGridy();
  const int bins = static_cast<int>(results.size());
  TH1D predicted(
      "candidate_predicted_noise",
      ("Run " + std::to_string(options.pedestal_run) +
       " pedestal noise;Candidate;Mean RMS (box-equivalent ADC)")
          .c_str(),
      bins, -0.5, bins - 0.5);
  TH1D observed("candidate_observed_training_noise", predicted.GetTitle(), bins,
                -0.5, bins - 0.5);
  for (int index = 0; index < bins; ++index) {
    const double prediction = results[static_cast<std::size_t>(index)]
                                  .mean_predicted_pedestal_rms;
    if (std::isfinite(prediction)) {
      predicted.SetBinContent(index + 1, prediction);
    }
    observed.SetBinContent(
        index + 1,
        results[static_cast<std::size_t>(index)]
            .mean_observed_pedestal_rms[
                static_cast<std::size_t>(DataSplit::training)]);
    predicted.GetXaxis()->SetBinLabel(
        index + 1, results[static_cast<std::size_t>(index)].definition.key.c_str());
  }
  predicted.GetXaxis()->LabelsOption("v");
  predicted.SetMarkerStyle(24);
  predicted.SetMarkerColor(kBlue + 1);
  observed.SetMarkerStyle(20);
  observed.SetMarkerColor(kRed + 1);
  predicted.DrawCopy("P");
  observed.DrawCopy("P same");
  TLegend legend(0.60, 0.76, 0.94, 0.91);
  legend.AddEntry(&predicted, "Covariance prediction", "p");
  legend.AddEntry(&observed, "Observed training RMS", "p");
  legend.DrawClone();
  canvas.cd(2);
  gPad->SetGridy();
  TH1D base("baseline_lockbox_pedestal_rms",
            "Independent lockbox pedestal noise;SiPM;RMS", kSipmsPerCrystal,
            -0.5, kSipmsPerCrystal - 0.5);
  TH1D chosen("selected_lockbox_pedestal_rms", base.GetTitle(),
              kSipmsPerCrystal, -0.5, kSipmsPerCrystal - 0.5);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    base.SetBinContent(
        sipm + 1,
        baseline.channels[static_cast<std::size_t>(sipm)]
            .observed_pedestal_rms[
                static_cast<std::size_t>(DataSplit::lockbox)]);
    chosen.SetBinContent(
        sipm + 1,
        selected.channels[static_cast<std::size_t>(sipm)]
            .observed_pedestal_rms[
                static_cast<std::size_t>(DataSplit::lockbox)]);
  }
  base.SetMarkerStyle(24);
  base.SetMarkerColor(kBlack);
  chosen.SetMarkerStyle(20);
  chosen.SetMarkerColor(kMagenta + 2);
  base.DrawCopy("P");
  chosen.DrawCopy("P same");
  TLegend legend2(0.54, 0.76, 0.94, 0.91);
  legend2.AddEntry(&base, baseline.definition.label.c_str(), "p");
  legend2.AddEntry(&chosen, selected.definition.label.c_str(), "p");
  legend2.DrawClone();
  predicted.Write();
  observed.Write();
  base.Write();
  chosen.Write();
  report.save(canvas,
              join_path({options.output, "plots", "pedestal_noise.png"}));
}

void draw_fit_atlas(TFile& root,
                    const StudyOptions& options,
                    const CandidateResult& result,
                    const std::string& suffix,
                    ReportWriter& report) {
  root.cd();
  TCanvas canvas(("waveform_fit_atlas_" + suffix).c_str(), "Fit atlas", 1800,
                 1350);
  canvas.Divide(4, 4, 0.003, 0.003);
  const auto split = static_cast<std::size_t>(DataSplit::lockbox);
  for (int sipm = 0; sipm < kSipmsPerCrystal; ++sipm) {
    canvas.cd(sipm + 1);
    const auto& channel = result.channels[static_cast<std::size_t>(sipm)];
    const auto& values = channel.signal_values[split];
    const auto& fit = channel.signal_fits[split];
    double low = quantile(values, 0.001);
    double high = quantile(values, 0.999);
    const double span = high - low;
    low -= 0.02 * span;
    high += 0.02 * span;
    TH1D histogram(("fit_" + suffix + "_sipm" + std::to_string(sipm)).c_str(),
                   ("SiPM " + std::to_string(sipm) + ";Estimator signal;Events")
                       .c_str(),
                   120, low, high);
    for (const double value : values) {
      histogram.Fill(value);
    }
    histogram.SetLineColor(kAzure + 2);
    histogram.SetFillColorAlpha(kAzure - 9, 0.45);
    histogram.DrawCopy("hist");
    if (fit.valid) {
      TF1 gaussian(("display_" + suffix + "_" + std::to_string(sipm)).c_str(),
                   "gaus", fit.range_low, fit.range_high);
      gaussian.SetParameters(fit.amplitude, fit.mean, fit.sigma);
      gaussian.SetLineColor(kMagenta + 2);
      gaussian.SetLineWidth(2);
      gaussian.DrawCopy("same");
      TLatex note;
      note.SetNDC();
      note.SetTextSize(0.045);
      std::ostringstream value;
      value << "#sigma/#mu=" << std::fixed << std::setprecision(2)
            << 100.0 * fit.sigma / fit.mean << "%";
      note.DrawLatex(0.56, 0.83, value.str().c_str());
    }
    histogram.Write();
  }
  report.save(canvas,
              join_path({options.output, "plots", "fit_atlas_" + suffix + ".png"}));
}

void make_report(TFile& root,
                 const StudyOptions& options,
                 const std::vector<LinearModel>& models,
                 const std::vector<CandidateResult>& results,
                 const std::size_t tuned,
                 const std::size_t recommended) {
  ReportWriter report(
      join_path({options.output, "waveform_estimator_report.pdf"}));
  draw_summary_page(root, options, results, tuned, recommended, report);
  draw_templates_page(root, options, models, results[tuned],
                      "templates_weights", report);
  std::size_t quietest_linear = 0U;
  double smallest_prediction = std::numeric_limits<double>::infinity();
  for (std::size_t index = 0; index < results.size(); ++index) {
    const double prediction = results[index].mean_predicted_pedestal_rms;
    if (results[index].definition.noise_model != NoiseModel::box &&
        std::isfinite(prediction) && prediction < smallest_prediction) {
      quietest_linear = index;
      smallest_prediction = prediction;
    }
  }
  if (quietest_linear != 0U) {
    draw_templates_page(root, options, models, results[quietest_linear],
                        "matched_filter_weights", report);
  }
  draw_candidate_scan(root, options, results, tuned, recommended, report);
  draw_resolution_comparison(root, options, models, results.front(),
                             results[tuned], report);
  draw_pedestal_page(root, options, results, results.front(), results[tuned],
                     report);
  draw_fit_atlas(root, options, results.front(), "baseline_lockbox", report);
  if (tuned != 0U) {
    draw_fit_atlas(root, options, results[tuned], "tuned_lockbox", report);
  }
  report.finish();
}

int run_study(const StudyOptions& options) {
  const auto mapping = read_mapping(options.mapping);
  std::vector<ChannelData> signal_channels =
      make_channels(mapping, options.crystal);
  std::vector<ChannelData> pedestal_channels =
      make_channels(mapping, options.crystal);
  create_directories(options.output);
  create_directories(join_path({options.output, "plots"}));
  const RunResult signal_run =
      load_run(options, options.signal_run, signal_channels);
  const RunResult pedestal_run =
      load_run(options, options.pedestal_run, pedestal_channels);
  const auto models = train_models(options, signal_run, signal_channels,
                                   pedestal_run, pedestal_channels);
  const auto candidates = make_candidates(options);
  auto results = evaluate_candidates(
      options, candidates, models, signal_run, signal_channels, pedestal_run,
      pedestal_channels);
  const std::size_t tuned = choose_tuning_candidate(results);
  const std::size_t recommended = choose_recommendation(results, tuned);
  evaluate_frozen_lockbox(options, models, signal_run, signal_channels,
                          pedestal_run, pedestal_channels,
                          std::set<std::size_t>{0U, recommended}, results);
  write_candidate_csv(options, results, tuned, recommended);
  write_channel_csv(options, results);
  write_templates_csv(options, models, results);
  write_summary(options, signal_run, pedestal_run, models, results, tuned,
                recommended);
  const std::string root_path =
      join_path({options.output, "waveform_estimator_optimization.root"});
  TFile root(root_path.c_str(), "RECREATE", "Waveform estimator study", 4);
  if (root.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + root_path);
  }
  write_root_output(root, options, models, results, tuned, recommended);
  make_report(root, options, models, results, tuned, recommended);
  root.Write();
  root.Close();
  std::cout << "Tuning-selected estimator: " << results[tuned].definition.key
            << "\nValidated recommendation: "
            << results[recommended].definition.key << "\nOutputs written to "
            << options.output << std::endl;
  return 0;
}

}  // namespace waveform_estimator_study

#ifndef WAVEFORM_ESTIMATOR_NO_MAIN
int main(int argc, char** argv) {
  try {
    const auto parsed =
        waveform_estimator_study::parse_study_options(argc, argv);
    if (parsed.second) {
      waveform_estimator_study::print_study_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kViridis);
    TH1::AddDirectory(kFALSE);
    return waveform_estimator_study::run_study(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
#endif
