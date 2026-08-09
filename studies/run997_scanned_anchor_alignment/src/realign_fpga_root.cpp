/**
 * @file realign_fpga_root.cpp
 * @brief Rewrite Run 997 using the scanned-anchor timestamp association.
 *
 * The fixed December branch slices and provenance schema match the normal
 * compiled realigner, while metadata additionally records the coherent anchor
 * used to resolve Run 997's initial phase.  Build/run only through the isolated
 * target and wrapper documented in the parent README.
 */
#define TIMESTAMP_AUDIT_NO_MAIN
#include "audit_timestamps.cpp"
#undef TIMESTAMP_AUDIT_NO_MAIN

#include <TBranch.h>
#include <TLeaf.h>
#include <TNamed.h>
#include <TObjArray.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace fpga_realign_app {

constexpr std::size_t kFpgaCount = 4U;
constexpr std::size_t kChannelsPerFpga = 144U;
constexpr std::size_t kHardwareChannels = 576U;
constexpr std::size_t kSamples = 20U;
constexpr std::size_t kWaveformValues = kHardwareChannels * kSamples;

struct Options {
  std::string input;
  std::string output;
  std::string tree = "events";
  int reference_fpga = 2;
  long long max_events = -1;
  bool force = false;
};

struct EventBuffer {
  UInt_t event_number = 0U;
  std::array<UInt_t, kFpgaCount> timestamps{};
  UInt_t num_samples = 0U;
  std::array<UInt_t, kWaveformValues> adc{};
  std::array<UInt_t, kWaveformValues> toa{};
  std::array<UInt_t, kWaveformValues> tot{};
  std::array<UInt_t, kWaveformValues> hamming{};
  std::array<UInt_t, kHardwareChannels> hit_crystal{};
  std::array<UInt_t, kHardwareChannels> hit_sipm_16i{};
  std::array<Bool_t, kHardwareChannels> good_channel_16i{};
  std::array<UInt_t, kHardwareChannels> hit_max{};
  std::array<UInt_t, kHardwareChannels> hit_pedestal{};
};

struct ExpectedBranch {
  const char* name;
  const char* title;
  const char* type;
  int static_length;
};

const std::array<ExpectedBranch, 12> kExpectedBranches{{
    {"event_number", "event_number/i", "UInt_t", 1},
    {"timestamps", "timestamps[4]/i", "UInt_t", 4},
    {"num_samples", "num_samples/i", "UInt_t", 1},
    {"adc", "adc[576][20]/i", "UInt_t", 11520},
    {"toa", "toa[576][20]/i", "UInt_t", 11520},
    {"tot", "tot[576][20]/i", "UInt_t", 11520},
    {"hamming", "hamming[576][20]/i", "UInt_t", 11520},
    {"hit_crystal", "hit_crystal[576]/i", "UInt_t", 576},
    {"hit_sipm_16i", "hit_sipm_16i[576]/i", "UInt_t", 576},
    {"good_channel_16i", "good_channel_16i[576]/O", "Bool_t", 576},
    {"hit_max", "hit_max[576]/i", "UInt_t", 576},
    {"hit_pedestal", "hit_pedestal[576]/i", "UInt_t", 576},
}};

void print_help(const char* program) {
  std::cout
      << "Usage: " << program << " --input FILE --output FILE [options]\n\n"
      << "  --input FILE          Raw run ROOT file\n"
      << "  --output FILE         New timestamp-realigned ROOT file\n"
      << "  --tree NAME           Event tree name (default: events)\n"
      << "  --reference-fpga N    Reference FPGA, 0--3 (default: 2)\n"
      << "  --max-events N        Inspect at most N input rows\n"
      << "  --force               Replace an existing output file\n"
      << "  --help                Show this help\n";
}

std::string require_value(const int argc, char** argv, int& index) {
  if (index + 1 >= argc) {
    throw std::runtime_error(std::string("missing value after ") + argv[index]);
  }
  return argv[++index];
}

std::pair<Options, bool> parse_options(const int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      help = true;
    } else if (argument == "--input") {
      options.input = require_value(argc, argv, index);
    } else if (argument == "--output") {
      options.output = require_value(argc, argv, index);
    } else if (argument == "--tree") {
      options.tree = require_value(argc, argv, index);
    } else if (argument == "--reference-fpga") {
      options.reference_fpga =
          std::stoi(require_value(argc, argv, index));
    } else if (argument == "--max-events") {
      options.max_events =
          std::stoll(require_value(argc, argv, index));
    } else if (argument == "--force") {
      options.force = true;
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (!help && options.input.empty()) {
    throw std::runtime_error("--input is required");
  }
  if (!help && options.output.empty()) {
    throw std::runtime_error("--output is required");
  }
  if (options.reference_fpga < 0 || options.reference_fpga >= 4) {
    throw std::runtime_error("--reference-fpga must be in [0,3]");
  }
  if (options.max_events == 0 || options.max_events < -1) {
    throw std::runtime_error("--max-events must be -1 or positive");
  }
  if (!help && options.input == options.output) {
    throw std::runtime_error("input and output paths must differ");
  }
  return {options, help};
}

void ensure_parent_directory(const std::string& path) {
  const std::size_t separator = path.find_last_of('/');
  if (separator == std::string::npos || separator == 0U) {
    return;
  }
  const std::string parent = path.substr(0U, separator);
  if (gSystem->mkdir(parent.c_str(), kTRUE) != 0 &&
      gSystem->AccessPathName(parent.c_str())) {
    throw std::runtime_error("cannot create output directory: " + parent);
  }
}

void validate_event_schema(TTree& tree) {
  TObjArray* branches = tree.GetListOfBranches();
  if (branches == nullptr ||
      branches->GetEntriesFast() !=
          static_cast<int>(kExpectedBranches.size())) {
    throw std::runtime_error(
        "input event tree does not have the expected 12-branch schema");
  }
  for (std::size_t index = 0; index < kExpectedBranches.size(); ++index) {
    const ExpectedBranch& expected = kExpectedBranches[index];
    TBranch* branch = dynamic_cast<TBranch*>(branches->At(index));
    if (branch == nullptr || std::string(branch->GetName()) != expected.name) {
      throw std::runtime_error("unexpected branch order at position " +
                               std::to_string(index));
    }
    if (std::string(branch->GetTitle()) != expected.title) {
      throw std::runtime_error("unexpected leaf declaration for branch '" +
                               std::string(expected.name) + "': " +
                               branch->GetTitle());
    }
    if (branch->GetNleaves() != 1) {
      throw std::runtime_error("branch '" + std::string(expected.name) +
                               "' must contain exactly one leaf");
    }
    TLeaf* leaf = branch->GetLeaf(expected.name);
    if (leaf == nullptr || std::string(leaf->GetTypeName()) != expected.type ||
        leaf->GetLenStatic() != expected.static_length) {
      throw std::runtime_error("unexpected type or dimensions for branch '" +
                               std::string(expected.name) + "'");
    }
  }
}

void bind_event_tree(TTree& tree, EventBuffer& event) {
  tree.SetBranchStatus("*", 1);
  tree.SetBranchAddress("event_number", &event.event_number);
  tree.SetBranchAddress("timestamps", event.timestamps.data());
  tree.SetBranchAddress("num_samples", &event.num_samples);
  tree.SetBranchAddress("adc", event.adc.data());
  tree.SetBranchAddress("toa", event.toa.data());
  tree.SetBranchAddress("tot", event.tot.data());
  tree.SetBranchAddress("hamming", event.hamming.data());
  tree.SetBranchAddress("hit_crystal", event.hit_crystal.data());
  tree.SetBranchAddress("hit_sipm_16i", event.hit_sipm_16i.data());
  tree.SetBranchAddress("good_channel_16i", event.good_channel_16i.data());
  tree.SetBranchAddress("hit_max", event.hit_max.data());
  tree.SetBranchAddress("hit_pedestal", event.hit_pedestal.data());
  tree.SetCacheSize(64LL * 1024LL * 1024LL);
}

class InputReader {
 public:
  InputReader(const std::string& path, const std::string& tree_name)
      : file_(TFile::Open(path.c_str(), "READ")) {
    if (!file_ || file_->IsZombie()) {
      throw std::runtime_error("cannot open ROOT input: " + path);
    }
    file_->GetObject(tree_name.c_str(), tree_);
    if (tree_ == nullptr) {
      throw std::runtime_error("cannot find tree '" + tree_name + "' in " +
                               path);
    }
    validate_event_schema(*tree_);
    bind_event_tree(*tree_, event_);
  }

  ~InputReader() {
    if (tree_ != nullptr) {
      tree_->ResetBranchAddresses();
    }
    if (file_) {
      const int previous_error_level = gErrorIgnoreLevel;
      gErrorIgnoreLevel = kFatal;
      file_->Close();
      file_.reset();
      gErrorIgnoreLevel = previous_error_level;
    }
  }

  InputReader(const InputReader&) = delete;
  InputReader& operator=(const InputReader&) = delete;

  const EventBuffer& read(const long long entry) {
    if (entry < 0 || entry >= tree_->GetEntries() ||
        tree_->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read input entry " +
                               std::to_string(entry));
    }
    return event_;
  }

  TTree& tree() { return *tree_; }
  TFile& file() { return *file_; }

 private:
  std::unique_ptr<TFile> file_;
  TTree* tree_ = nullptr;
  EventBuffer event_;
};

std::array<TBranch*, kExpectedBranches.size()> create_event_branches(
    TTree& tree, EventBuffer& event) {
  std::array<TBranch*, kExpectedBranches.size()> branches{};
  branches[0] = tree.Branch("event_number", &event.event_number,
                            "event_number/i");
  branches[1] = tree.Branch("timestamps", event.timestamps.data(),
                            "timestamps[4]/i");
  branches[2] = tree.Branch("num_samples", &event.num_samples,
                            "num_samples/i");
  branches[3] = tree.Branch("adc", event.adc.data(), "adc[576][20]/i");
  branches[4] = tree.Branch("toa", event.toa.data(), "toa[576][20]/i");
  branches[5] = tree.Branch("tot", event.tot.data(), "tot[576][20]/i");
  branches[6] = tree.Branch("hamming", event.hamming.data(),
                            "hamming[576][20]/i");
  branches[7] = tree.Branch("hit_crystal", event.hit_crystal.data(),
                            "hit_crystal[576]/i");
  branches[8] = tree.Branch("hit_sipm_16i", event.hit_sipm_16i.data(),
                            "hit_sipm_16i[576]/i");
  branches[9] = tree.Branch("good_channel_16i",
                            event.good_channel_16i.data(),
                            "good_channel_16i[576]/O");
  branches[10] = tree.Branch("hit_max", event.hit_max.data(),
                             "hit_max[576]/i");
  branches[11] = tree.Branch("hit_pedestal", event.hit_pedestal.data(),
                             "hit_pedestal[576]/i");
  for (TBranch* branch : branches) {
    if (branch == nullptr) {
      throw std::runtime_error("failed to create output event branch");
    }
  }
  return branches;
}

template <typename T, std::size_t N>
void copy_channel_slice(std::array<T, N>& destination,
                        const std::array<T, N>& source,
                        const std::size_t fpga) {
  const std::size_t begin = fpga * kChannelsPerFpga;
  std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(begin),
              kChannelsPerFpga,
              destination.begin() + static_cast<std::ptrdiff_t>(begin));
}

template <typename T, std::size_t N>
void copy_waveform_slice(std::array<T, N>& destination,
                         const std::array<T, N>& source,
                         const std::size_t fpga) {
  const std::size_t begin = fpga * kChannelsPerFpga * kSamples;
  const std::size_t count = kChannelsPerFpga * kSamples;
  std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(begin), count,
              destination.begin() + static_cast<std::ptrdiff_t>(begin));
}

void copy_fpga_payload(EventBuffer& destination, const EventBuffer& source,
                       const std::size_t fpga) {
  destination.timestamps[fpga] = source.timestamps[fpga];
  copy_waveform_slice(destination.adc, source.adc, fpga);
  copy_waveform_slice(destination.toa, source.toa, fpga);
  copy_waveform_slice(destination.tot, source.tot, fpga);
  copy_waveform_slice(destination.hamming, source.hamming, fpga);
  copy_channel_slice(destination.hit_crystal, source.hit_crystal, fpga);
  copy_channel_slice(destination.hit_sipm_16i, source.hit_sipm_16i, fpga);
  copy_channel_slice(destination.good_channel_16i,
                     source.good_channel_16i, fpga);
  copy_channel_slice(destination.hit_max, source.hit_max, fpga);
  copy_channel_slice(destination.hit_pedestal, source.hit_pedestal, fpga);
}

int run_realign(const Options& options) {
  if (gSystem->AccessPathName(options.input.c_str())) {
    throw std::runtime_error("input file does not exist: " + options.input);
  }
  if (!options.force && !gSystem->AccessPathName(options.output.c_str())) {
    throw std::runtime_error("output already exists (use --force): " +
                             options.output);
  }

  timestamp_audit_app::Options audit_options;
  audit_options.input_template = options.input;
  audit_options.tree = options.tree;
  audit_options.reference_fpga = options.reference_fpga;
  audit_options.max_events = options.max_events;
  const timestamp_audit_app::TimestampRun timestamps =
      timestamp_audit_app::read_timestamp_run(audit_options, 0);

  std::array<std::unique_ptr<InputReader>, kFpgaCount> readers;
  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    readers[fpga].reset(new InputReader(options.input, options.tree));
  }
  const int compression_settings = readers.front()->file().GetCompressionSettings();
  const std::string event_tree_title = readers.front()->tree().GetTitle();
  const Long64_t input_auto_flush = readers.front()->tree().GetAutoFlush();

  ensure_parent_directory(options.output);
  TFile output(options.output.c_str(), "RECREATE");
  if (output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + options.output);
  }
  output.SetCompressionSettings(compression_settings);

  EventBuffer aligned;
  TTree events(options.tree.c_str(), event_tree_title.c_str());
  const auto output_branches = create_event_branches(events, aligned);
  for (std::size_t index = 0; index < output_branches.size(); ++index) {
    TBranch* input_branch = readers.front()->tree().GetBranch(
        kExpectedBranches[index].name);
    output_branches[index]->SetBasketSize(input_branch->GetBasketSize());
  }
  events.SetAutoFlush(input_auto_flush);

  Long64_t provenance_output_entry = -1;
  Long64_t provenance_trigger_id = -1;
  std::array<Long64_t, kFpgaCount> provenance_source_entry{};
  std::array<UInt_t, kFpgaCount> provenance_source_event_number{};
  std::array<UInt_t, kFpgaCount> provenance_source_timestamp{};
  std::array<Long64_t, kFpgaCount> provenance_source_displacement{};
  Bool_t provenance_originally_same_entry = kFALSE;
  TTree provenance("reassociation",
                   "Source fragments used for each aligned event");
  provenance.Branch("output_entry", &provenance_output_entry,
                    "output_entry/L");
  provenance.Branch("trigger_id", &provenance_trigger_id, "trigger_id/L");
  provenance.Branch("source_entry", provenance_source_entry.data(),
                    "source_entry[4]/L");
  provenance.Branch("source_event_number",
                    provenance_source_event_number.data(),
                    "source_event_number[4]/i");
  provenance.Branch("source_timestamp", provenance_source_timestamp.data(),
                    "source_timestamp[4]/i");
  provenance.Branch("source_displacement",
                    provenance_source_displacement.data(),
                    "source_displacement[4]/L");
  provenance.Branch("originally_same_entry",
                    &provenance_originally_same_entry,
                    "originally_same_entry/O");

  Long64_t scalar_inconsistent = 0;
  for (const std::int64_t trigger_id : timestamps.common_trigger_ids) {
    std::array<const EventBuffer*, kFpgaCount> fragments{};
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      const long long source_entry =
          timestamps.source_entry[fpga].at(trigger_id);
      fragments[fpga] = &readers[fpga]->read(source_entry);
      provenance_source_entry[fpga] = source_entry;
      provenance_source_event_number[fpga] = fragments[fpga]->event_number;
      provenance_source_timestamp[fpga] = fragments[fpga]->timestamps[fpga];
      provenance_source_displacement[fpga] =
          source_entry - timestamps.source_entry[static_cast<std::size_t>(
                             options.reference_fpga)].at(trigger_id);
      const std::int64_t observed_trigger =
          timestamp_reassociation::normalized_trigger_id(
              fragments[fpga]->timestamps[fpga],
              timestamps.base_timestamp[fpga],
              static_cast<std::uint32_t>(timestamps.cadence));
      if (observed_trigger != trigger_id) {
        throw std::runtime_error(
            "second-pass timestamp does not match reassociation map");
      }
    }
    const UInt_t num_samples = fragments.front()->num_samples;
    const bool consistent_num_samples = std::all_of(
        fragments.begin(), fragments.end(),
        [num_samples](const EventBuffer* fragment) {
          return fragment->num_samples == num_samples;
        });
    if (!consistent_num_samples) {
      ++scalar_inconsistent;
      continue;
    }
    if (events.GetEntries() >
        static_cast<Long64_t>(std::numeric_limits<UInt_t>::max())) {
      throw std::runtime_error("output event_number exceeds UInt_t range");
    }
    aligned.event_number = static_cast<UInt_t>(events.GetEntries());
    aligned.num_samples = num_samples;
    for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
      copy_fpga_payload(aligned, *fragments[fpga], fpga);
    }
    provenance_output_entry = events.GetEntries();
    provenance_trigger_id = trigger_id;
    provenance_originally_same_entry = std::all_of(
        provenance_source_entry.begin() + 1,
        provenance_source_entry.end(),
        [&provenance_source_entry](const Long64_t entry) {
          return entry == provenance_source_entry.front();
        });
    events.Fill();
    provenance.Fill();
  }

  Long64_t metadata_input_entries = timestamps.total_entries;
  Long64_t metadata_processed_entries = timestamps.processed_entries;
  Long64_t metadata_candidate_matches =
      static_cast<Long64_t>(timestamps.common_trigger_ids.size());
  Long64_t metadata_output_entries = events.GetEntries();
  Long64_t metadata_dropped_timestamp =
      metadata_processed_entries - metadata_candidate_matches;
  Long64_t metadata_dropped_scalar = scalar_inconsistent;
  UInt_t metadata_cadence = static_cast<UInt_t>(timestamps.cadence);
  std::array<UInt_t, kFpgaCount> metadata_base = timestamps.base_timestamp;
  std::array<UInt_t, kFpgaCount> metadata_phase = timestamps.phase;
  std::array<ULong64_t, kFpgaCount> metadata_unique{};
  std::array<ULong64_t, kFpgaCount> metadata_ambiguous{};
  std::array<ULong64_t, kFpgaCount> metadata_missing_inside_span{};
  std::array<Long64_t, kFpgaCount> metadata_minimum_displacement{};
  std::array<Long64_t, kFpgaCount> metadata_maximum_displacement{};
  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    metadata_unique[fpga] = timestamps.unique_ids[fpga];
    metadata_ambiguous[fpga] = timestamps.duplicate_ids[fpga];
    metadata_missing_inside_span[fpga] =
        timestamps.missing_inside_span[fpga];
    metadata_minimum_displacement[fpga] =
        timestamps.minimum_source_displacement[fpga];
    metadata_maximum_displacement[fpga] =
        timestamps.maximum_source_displacement[fpga];
  }
  Int_t metadata_reference_fpga = options.reference_fpga;
  Long64_t metadata_max_events = options.max_events;
  Long64_t metadata_coherent_rows = timestamps.coherent_entries;
  Long64_t metadata_coherent_prefix = timestamps.coherent_prefix_entries;
  Long64_t metadata_alignment_anchor_start =
      timestamps.alignment_anchor_start;
  Long64_t metadata_alignment_anchor_entries =
      timestamps.alignment_anchor_entries;
  std::array<Long64_t, kFpgaCount> metadata_lattice_shift{};
  for (std::size_t fpga = 0; fpga < kFpgaCount; ++fpga) {
    metadata_lattice_shift[fpga] = timestamps.lattice_shift[fpga];
  }
  Bool_t metadata_input_event_number_equals_entry =
      timestamps.event_number_equals_entry;
  TTree metadata("metadata", "FPGA timestamp realignment summary");
  metadata.Branch("input_entries", &metadata_input_entries,
                  "input_entries/L");
  metadata.Branch("processed_entries", &metadata_processed_entries,
                  "processed_entries/L");
  metadata.Branch("candidate_matches", &metadata_candidate_matches,
                  "candidate_matches/L");
  metadata.Branch("output_entries", &metadata_output_entries,
                  "output_entries/L");
  metadata.Branch("dropped_timestamp", &metadata_dropped_timestamp,
                  "dropped_timestamp/L");
  metadata.Branch("dropped_scalar", &metadata_dropped_scalar,
                  "dropped_scalar/L");
  metadata.Branch("cadence", &metadata_cadence, "cadence/i");
  metadata.Branch("base_timestamp", metadata_base.data(),
                  "base_timestamp[4]/i");
  metadata.Branch("phase", metadata_phase.data(), "phase[4]/i");
  metadata.Branch("unique_ids", metadata_unique.data(), "unique_ids[4]/l");
  metadata.Branch("ambiguous_ids", metadata_ambiguous.data(),
                  "ambiguous_ids[4]/l");
  metadata.Branch("missing_inside_span",
                  metadata_missing_inside_span.data(),
                  "missing_inside_span[4]/l");
  metadata.Branch("minimum_source_displacement",
                  metadata_minimum_displacement.data(),
                  "minimum_source_displacement[4]/L");
  metadata.Branch("maximum_source_displacement",
                  metadata_maximum_displacement.data(),
                  "maximum_source_displacement[4]/L");
  metadata.Branch("reference_fpga", &metadata_reference_fpga,
                  "reference_fpga/I");
  metadata.Branch("max_events", &metadata_max_events, "max_events/L");
  metadata.Branch("coherent_rows", &metadata_coherent_rows,
                  "coherent_rows/L");
  metadata.Branch("coherent_prefix", &metadata_coherent_prefix,
                  "coherent_prefix/L");
  metadata.Branch("alignment_anchor_start",
                  &metadata_alignment_anchor_start,
                  "alignment_anchor_start/L");
  metadata.Branch("alignment_anchor_entries",
                  &metadata_alignment_anchor_entries,
                  "alignment_anchor_entries/L");
  metadata.Branch("lattice_shift", metadata_lattice_shift.data(),
                  "lattice_shift[4]/L");
  metadata.Branch("input_event_number_equals_entry",
                  &metadata_input_event_number_equals_entry,
                  "input_event_number_equals_entry/O");
  metadata.Fill();

  output.cd();
  events.Write("", TObject::kOverwrite);
  provenance.Write("", TObject::kOverwrite);
  metadata.Write("", TObject::kOverwrite);
  TNamed input_path("realignment_input_file", options.input.c_str());
  input_path.Write();
  TNamed semantics(
      "event_number_semantics",
      "Sequential aligned output entry; original per-FPGA values are in "
      "reassociation.source_event_number");
  semantics.Write();
  events.SetDirectory(nullptr);
  provenance.SetDirectory(nullptr);
  metadata.SetDirectory(nullptr);
  output.Close();

  if (metadata_output_entries + metadata_dropped_scalar !=
      metadata_candidate_matches) {
    throw std::logic_error("output accounting mismatch");
  }
  std::cout << "Realignment complete\n"
            << "  input rows: " << metadata_input_entries << '\n'
            << "  inspected rows: " << metadata_processed_entries << '\n'
            << "  aligned rows: " << metadata_output_entries << '\n'
            << "  dropped before four-FPGA match: "
            << metadata_dropped_timestamp << '\n'
            << "  dropped for inconsistent num_samples: "
            << metadata_dropped_scalar << '\n'
            << "  cadence: " << metadata_cadence << '\n'
            << "  alignment anchor: rows "
            << metadata_alignment_anchor_start << ".."
            << metadata_alignment_anchor_start +
                   metadata_alignment_anchor_entries - 1
            << " (" << metadata_alignment_anchor_entries << " rows)\n"
            << "  normalized-ID shifts: ["
            << metadata_lattice_shift[0] << ", "
            << metadata_lattice_shift[1] << ", "
            << metadata_lattice_shift[2] << ", "
            << metadata_lattice_shift[3] << "]\n"
            << "  output: " << options.output << '\n';
  return 0;
}

}  // namespace fpga_realign_app

#ifndef FPGA_REALIGN_NO_MAIN
int main(int argc, char** argv) {
  try {
    const auto parsed = fpga_realign_app::parse_options(argc, argv);
    if (parsed.second) {
      fpga_realign_app::print_help(argv[0]);
      return 0;
    }
    gROOT->SetBatch(kTRUE);
    SetErrorHandler(filtered_root_error_handler);
    TH1::AddDirectory(kFALSE);
    return fpga_realign_app::run_realign(parsed.first);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
#endif
