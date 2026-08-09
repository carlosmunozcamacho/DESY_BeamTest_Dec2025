// align_fpga_events.C
//
// Stand-alone ROOT macro for rebuilding events whose FPGA fragments were
// written on different input rows.  The matching key is the timestamp stored
// for each FPGA.  The macro:
//
//   1. infers the number of FPGAs from timestamps[N],
//   2. infers the timestamp cadence and builds an unambiguous trigger index,
//   3. keeps only triggers present exactly once in every FPGA stream,
//   4. assembles all fixed primitive detector arrays FPGA-by-FPGA, and
//   5. preserves every input branch through TTree::CloneTree(0).
//
// Typical use from a shell:
//
//   root -l -b -q 'align_fpga_events.C("Run411.root","Run411_aligned.root")'
//
// Or interactively:
//
//   root -l
//   root [0] .L align_fpga_events.C+
//   root [1] align_fpga_events("input.root", "aligned.root")
//
// The implementation intentionally uses ROOT run-time branch information
// instead of a campaign-specific event C++ struct.  Consequently, newly added
// fixed-size primitive branches are retained and normally aligned
// automatically.  See "Branch policies" below for the exact rules.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <TBranch.h>
#include <TClass.h>
#include <TError.h>
#include <TFile.h>
#include <TKey.h>
#include <TLeaf.h>
#include <TNamed.h>
#include <TObjArray.h>
#include <TObject.h>
#include <TROOT.h>
#include <TSystem.h>
#include <TTree.h>

namespace standalone_fpga_alignment {

using Timestamp = UInt_t;
using TriggerId = Long64_t;

// ROOT 6.22 can emit false ownership warnings when a multi-cycle TTree is
// opened several times.  Suppress only those two known diagnostics; every
// other ROOT warning/error is passed to ROOT's normal handler.
void filtered_root_error_handler(Int_t level,
                                 Bool_t abort,
                                 const char* location,
                                 const char* message) {
  const std::string where = location == nullptr ? "" : location;
  if (where == "TList::Clear" || where == "THashList::Delete") {
    return;
  }
  DefaultErrorHandler(level, abort, location, message);
}

class ScopedRootErrorHandler {
 public:
  ScopedRootErrorHandler()
      : previous_(SetErrorHandler(filtered_root_error_handler)) {}
  ~ScopedRootErrorHandler() { SetErrorHandler(previous_); }

  ScopedRootErrorHandler(const ScopedRootErrorHandler&) = delete;
  ScopedRootErrorHandler& operator=(const ScopedRootErrorHandler&) = delete;

 private:
  ErrorHandlerFunc_t previous_ = nullptr;
};

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

std::vector<std::string> split_names(const char* text) {
  std::vector<std::string> result;
  if (text == nullptr || std::string(text).empty()) {
    return result;
  }
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    const std::size_t first = item.find_first_not_of(" \t");
    const std::size_t last = item.find_last_not_of(" \t");
    if (first != std::string::npos) {
      result.push_back(item.substr(first, last - first + 1U));
    }
  }
  return result;
}

std::set<std::string> name_set(const char* text) {
  const std::vector<std::string> names = split_names(text);
  return std::set<std::string>(names.begin(), names.end());
}

void require_disjoint(const std::set<std::string>& lhs,
                      const std::set<std::string>& rhs,
                      const std::string& lhs_label,
                      const std::string& rhs_label) {
  for (const std::string& name : lhs) {
    if (rhs.count(name) != 0U) {
      throw std::runtime_error("branch '" + name + "' appears in both " +
                               lhs_label + " and " + rhs_label);
    }
  }
}

void ensure_parent_directory(const std::string& path) {
  const std::size_t slash = path.find_last_of('/');
  if (slash == std::string::npos || slash == 0U) {
    return;
  }
  const std::string parent = path.substr(0U, slash);
  if (gSystem->mkdir(parent.c_str(), kTRUE) != 0 &&
      gSystem->AccessPathName(parent.c_str())) {
    throw std::runtime_error("cannot create output directory: " + parent);
  }
}

// Interpret (value-reference) on the UInt_t timestamp ring.  This is safe
// provided one run spans less than half of the 32-bit timestamp range.
Long64_t signed_modular_delta(const Timestamp value,
                              const Timestamp reference) {
  const UInt_t difference = value - reference;
  if (difference <=
      static_cast<UInt_t>(std::numeric_limits<Int_t>::max())) {
    return static_cast<Long64_t>(difference);
  }
  return static_cast<Long64_t>(difference) -
         (static_cast<Long64_t>(std::numeric_limits<UInt_t>::max()) + 1LL);
}

ULong64_t magnitude(const Long64_t value) {
  return value < 0 ? static_cast<ULong64_t>(-value)
                   : static_cast<ULong64_t>(value);
}

ULong64_t gcd(ULong64_t lhs, ULong64_t rhs) {
  while (rhs != 0U) {
    const ULong64_t remainder = lhs % rhs;
    lhs = rhs;
    rhs = remainder;
  }
  return lhs;
}

TriggerId normalized_trigger_id(const Timestamp timestamp,
                                const Timestamp base,
                                const Timestamp cadence) {
  if (cadence == 0U) {
    throw std::runtime_error("timestamp cadence is zero");
  }
  const Long64_t delta = signed_modular_delta(timestamp, base);
  if (delta % static_cast<Long64_t>(cadence) != 0) {
    throw std::runtime_error(
        "timestamp is not on the inferred base/cadence lattice");
  }
  return delta / static_cast<Long64_t>(cadence);
}

TLeaf* sole_leaf(TBranch& branch) {
  if (branch.GetNleaves() != 1 || branch.GetListOfLeaves() == nullptr) {
    return nullptr;
  }
  return dynamic_cast<TLeaf*>(branch.GetListOfLeaves()->At(0));
}

bool is_fixed_primitive(TBranch& branch, TLeaf*& leaf) {
  leaf = sole_leaf(branch);
  return leaf != nullptr && std::string(branch.GetClassName()).empty() &&
         leaf->GetLeafCount() == nullptr && leaf->GetLenStatic() > 0 &&
         leaf->GetLenType() > 0;
}

// Extract the first fixed array extent from a leaf declaration such as
// "adc[576][20]".  A scalar has leading extent 1.
Long64_t leading_extent(const TLeaf& leaf) {
  const std::string title = leaf.GetTitle();
  std::smatch match;
  if (!std::regex_search(title, match, std::regex("\\[([0-9]+)\\]"))) {
    return 1;
  }
  return std::stoll(match[1].str());
}

std::string join(const std::vector<std::string>& values,
                 const std::string& separator) {
  std::ostringstream result;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0U) {
      result << separator;
    }
    result << values[index];
  }
  return result.str();
}

// A few older ROOT releases print spurious TList ownership diagnostics while
// closing a file after leaves were accessed through run-time introspection.
// Close under kFatal only; normal read/write diagnostics remain visible.
void close_root_file_quietly(std::unique_ptr<TFile>& file,
                             TTree* tree = nullptr) {
  if (!file) return;
  const Int_t previous_error_level = gErrorIgnoreLevel;
  gErrorIgnoreLevel = kFatal;
  if (tree != nullptr) tree->ResetBranchAddresses();
  file->Close();
  file.reset();
  gErrorIgnoreLevel = previous_error_level;
}

void close_root_file_quietly(TFile& file) {
  const Int_t previous_error_level = gErrorIgnoreLevel;
  gErrorIgnoreLevel = kFatal;
  file.Close();
  gErrorIgnoreLevel = previous_error_level;
}

// ---------------------------------------------------------------------------
// Timestamp scan and conservative reassociation
// ---------------------------------------------------------------------------

struct TimestampObservation {
  Timestamp timestamp = 0U;
  Long64_t source_entry = -1;
  Long64_t source_event_number = -1;
};

struct TriggerIndex {
  std::map<TriggerId, TimestampObservation> unique;
  std::map<TriggerId, std::vector<TimestampObservation>> ambiguous;
};

struct Match {
  TriggerId trigger_id = 0;
  std::vector<TimestampObservation> source;
};

struct AlignmentMap {
  Long64_t input_entries = 0;
  Long64_t processed_entries = 0;
  Int_t n_fpga = 0;
  Int_t reference_fpga = -1;
  Timestamp cadence = 0U;
  std::vector<Timestamp> base;
  std::vector<Timestamp> phase;
  std::vector<ULong64_t> unique_ids;
  std::vector<ULong64_t> ambiguous_ids;
  std::vector<ULong64_t> missing_inside_span;
  std::vector<Long64_t> minimum_displacement;
  std::vector<Long64_t> maximum_displacement;
  Long64_t coherent_rows = 0;
  Long64_t coherent_prefix = 0;
  Long64_t first_incoherent_entry = -1;
  Bool_t event_number_equals_entry = kTRUE;
  std::vector<Match> matches;
};

Timestamp read_timestamp_value(const TLeaf& leaf, const Int_t index) {
  if (std::string(leaf.GetTypeName()) != "UInt_t") {
    throw std::runtime_error(
        "the timestamp leaf must have ROOT type UInt_t; found " +
        std::string(leaf.GetTypeName()));
  }
  const void* pointer = leaf.GetValuePointer();
  if (pointer == nullptr) {
    throw std::runtime_error("timestamp leaf has a null value buffer");
  }
  return static_cast<const UInt_t*>(pointer)[index];
}

Long64_t read_integral_value(const TLeaf* leaf) {
  if (leaf == nullptr || leaf->GetValuePointer() == nullptr) {
    return -1;
  }
  const std::string type = leaf->GetTypeName();
  const void* pointer = leaf->GetValuePointer();
  if (type == "Char_t") return *static_cast<const Char_t*>(pointer);
  if (type == "UChar_t") return *static_cast<const UChar_t*>(pointer);
  if (type == "Short_t") return *static_cast<const Short_t*>(pointer);
  if (type == "UShort_t") return *static_cast<const UShort_t*>(pointer);
  if (type == "Int_t") return *static_cast<const Int_t*>(pointer);
  if (type == "UInt_t") return *static_cast<const UInt_t*>(pointer);
  if (type == "Long64_t") return *static_cast<const Long64_t*>(pointer);
  if (type == "ULong64_t") {
    const ULong64_t value = *static_cast<const ULong64_t*>(pointer);
    return value <= static_cast<ULong64_t>(
                        std::numeric_limits<Long64_t>::max())
               ? static_cast<Long64_t>(value)
               : -1;
  }
  return -1;
}

Timestamp infer_cadence(
    const std::vector<std::vector<TimestampObservation>>& streams) {
  ULong64_t result = 0U;
  for (const auto& stream : streams) {
    for (std::size_t index = 1U; index < stream.size(); ++index) {
      const ULong64_t difference =
          magnitude(signed_modular_delta(stream[index].timestamp,
                                         stream[index - 1U].timestamp));
      if (difference != 0U) {
        result = gcd(result, difference);
      }
    }
  }
  if (result == 0U ||
      result > static_cast<ULong64_t>(
                   std::numeric_limits<Timestamp>::max())) {
    throw std::runtime_error("cannot infer a non-zero UInt_t timestamp cadence");
  }
  return static_cast<Timestamp>(result);
}

TriggerIndex make_trigger_index(
    const std::vector<TimestampObservation>& stream,
    const Timestamp base,
    const Timestamp cadence) {
  TriggerIndex result;
  for (const TimestampObservation& observation : stream) {
    const TriggerId trigger =
        normalized_trigger_id(observation.timestamp, base, cadence);
    auto ambiguous = result.ambiguous.find(trigger);
    if (ambiguous != result.ambiguous.end()) {
      ambiguous->second.push_back(observation);
      continue;
    }
    const auto inserted = result.unique.emplace(trigger, observation);
    if (!inserted.second) {
      std::vector<TimestampObservation> duplicates;
      duplicates.push_back(inserted.first->second);
      duplicates.push_back(observation);
      result.unique.erase(inserted.first);
      result.ambiguous.emplace(trigger, std::move(duplicates));
    }
  }
  return result;
}

struct ShiftCandidate {
  TriggerId shift = 0;
  ULong64_t overlap = 0U;
};

// Candidate shifts are sampled from both ends and several quantiles of the
// trigger-ID sets.  Shift zero is the physically selected solution because
// the initial same-row coherent prefix establishes a common trigger.
std::vector<ShiftCandidate> rank_alignment_shifts(
    const std::map<TriggerId, TimestampObservation>& reference,
    const std::map<TriggerId, TimestampObservation>& other) {
  std::vector<TriggerId> reference_ids;
  std::vector<TriggerId> other_ids;
  for (const auto& item : reference) reference_ids.push_back(item.first);
  for (const auto& item : other) other_ids.push_back(item.first);
  if (reference_ids.empty() || other_ids.empty()) {
    throw std::runtime_error("cannot compare an empty timestamp stream");
  }

  std::set<TriggerId> candidate_shifts{0};
  const std::size_t edge =
      std::min<std::size_t>(16U,
                            std::min(reference_ids.size(), other_ids.size()));
  for (std::size_t i = 0; i < edge; ++i) {
    for (std::size_t j = 0; j < edge; ++j) {
      candidate_shifts.insert(reference_ids[i] - other_ids[j]);
      candidate_shifts.insert(
          reference_ids[reference_ids.size() - 1U - i] -
          other_ids[other_ids.size() - 1U - j]);
    }
  }
  for (const double fraction : {0.1, 0.25, 0.5, 0.75, 0.9}) {
    const std::size_t ri = static_cast<std::size_t>(
        fraction * static_cast<double>(reference_ids.size() - 1U));
    const std::size_t oi = static_cast<std::size_t>(
        fraction * static_cast<double>(other_ids.size() - 1U));
    for (int offset = -4; offset <= 4; ++offset) {
      const Long64_t shifted_index = static_cast<Long64_t>(oi) + offset;
      if (shifted_index >= 0 &&
          shifted_index < static_cast<Long64_t>(other_ids.size())) {
        candidate_shifts.insert(
            reference_ids[ri] -
            other_ids[static_cast<std::size_t>(shifted_index)]);
      }
    }
  }

  std::unordered_set<TriggerId> reference_lookup;
  reference_lookup.reserve(reference.size() * 2U);
  for (const auto& item : reference) reference_lookup.insert(item.first);

  std::vector<ShiftCandidate> result;
  for (const TriggerId shift : candidate_shifts) {
    ShiftCandidate candidate;
    candidate.shift = shift;
    for (const auto& item : other) {
      candidate.overlap += reference_lookup.count(item.first + shift);
    }
    result.push_back(candidate);
  }
  std::sort(result.begin(), result.end(),
            [](const ShiftCandidate& lhs, const ShiftCandidate& rhs) {
              if (lhs.overlap != rhs.overlap) {
                return lhs.overlap > rhs.overlap;
              }
              if (std::llabs(lhs.shift) != std::llabs(rhs.shift)) {
                return std::llabs(lhs.shift) < std::llabs(rhs.shift);
              }
              return lhs.shift < rhs.shift;
            });
  return result;
}

AlignmentMap scan_alignment_map(const std::string& input_path,
                                const std::string& tree_name,
                                const std::string& timestamp_branch,
                                const std::string& event_number_branch,
                                Int_t requested_reference_fpga,
                                Long64_t max_input_entries,
                                Timestamp cadence_override,
                                Int_t minimum_coherent_prefix,
                                Double_t minimum_pairwise_overlap) {
  std::unique_ptr<TFile> input(TFile::Open(input_path.c_str(), "READ"));
  if (!input || input->IsZombie()) {
    throw std::runtime_error("cannot open ROOT input file: " + input_path);
  }
  TTree* tree = nullptr;
  input->GetObject(tree_name.c_str(), tree);
  if (tree == nullptr) {
    throw std::runtime_error("cannot find TTree '" + tree_name + "'");
  }
  TBranch* timestamp = tree->GetBranch(timestamp_branch.c_str());
  if (timestamp == nullptr) {
    throw std::runtime_error("cannot find timestamp branch '" +
                             timestamp_branch + "'");
  }
  TLeaf* timestamp_leaf = sole_leaf(*timestamp);
  if (timestamp_leaf == nullptr || timestamp_leaf->GetLeafCount() != nullptr ||
      timestamp_leaf->GetLenStatic() < 1 ||
      leading_extent(*timestamp_leaf) != timestamp_leaf->GetLenStatic()) {
    throw std::runtime_error(
        "timestamp branch must be one fixed one-dimensional array");
  }
  if (std::string(timestamp_leaf->GetTypeName()) != "UInt_t") {
    throw std::runtime_error("timestamp branch must have ROOT type UInt_t");
  }

  AlignmentMap result;
  result.input_entries = tree->GetEntries();
  result.processed_entries =
      max_input_entries < 0
          ? result.input_entries
          : std::min(result.input_entries, max_input_entries);
  result.n_fpga = timestamp_leaf->GetLenStatic();
  if (result.n_fpga < 1) {
    throw std::runtime_error("timestamp array contains no FPGA entries");
  }
  result.reference_fpga =
      requested_reference_fpga < 0 ? result.n_fpga / 2
                                   : requested_reference_fpga;
  if (result.reference_fpga < 0 ||
      result.reference_fpga >= result.n_fpga) {
    throw std::runtime_error("reference_fpga is outside timestamp dimensions");
  }
  if (result.processed_entries < std::max<Long64_t>(
                                     20, minimum_coherent_prefix)) {
    throw std::runtime_error(
        "too few entries for a safe timestamp alignment audit");
  }
  if (!(minimum_pairwise_overlap > 0.0 &&
        minimum_pairwise_overlap <= 1.0)) {
    throw std::runtime_error("minimum_pairwise_overlap must be in (0,1]");
  }

  TLeaf* event_leaf = nullptr;
  if (!event_number_branch.empty()) {
    TBranch* event_branch = tree->GetBranch(event_number_branch.c_str());
    if (event_branch != nullptr) {
      event_leaf = sole_leaf(*event_branch);
    }
  }

  tree->SetBranchStatus("*", 0);
  tree->SetBranchStatus(timestamp_branch.c_str(), 1);
  if (event_leaf != nullptr) {
    tree->SetBranchStatus(event_number_branch.c_str(), 1);
  }

  std::vector<std::vector<TimestampObservation>> streams(
      static_cast<std::size_t>(result.n_fpga));
  std::vector<std::vector<Timestamp>> rows;
  rows.reserve(static_cast<std::size_t>(result.processed_entries));
  for (auto& stream : streams) {
    stream.reserve(static_cast<std::size_t>(result.processed_entries));
  }

  for (Long64_t entry = 0; entry < result.processed_entries; ++entry) {
    if (tree->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read timestamp entry " +
                               std::to_string(entry));
    }
    const Long64_t source_event_number =
        event_leaf == nullptr ? -1 : read_integral_value(event_leaf);
    if (event_leaf != nullptr) {
      result.event_number_equals_entry =
          result.event_number_equals_entry &&
          source_event_number == entry;
    }
    std::vector<Timestamp> row(static_cast<std::size_t>(result.n_fpga));
    for (Int_t fpga = 0; fpga < result.n_fpga; ++fpga) {
      row[static_cast<std::size_t>(fpga)] =
          read_timestamp_value(*timestamp_leaf, fpga);
      TimestampObservation observation;
      observation.timestamp = row[static_cast<std::size_t>(fpga)];
      observation.source_entry = entry;
      observation.source_event_number = source_event_number;
      streams[static_cast<std::size_t>(fpga)].push_back(observation);
    }
    rows.push_back(std::move(row));
  }

  result.cadence =
      cadence_override == 0U ? infer_cadence(streams) : cadence_override;
  result.base.resize(static_cast<std::size_t>(result.n_fpga));
  result.phase.resize(static_cast<std::size_t>(result.n_fpga));
  std::vector<TriggerIndex> indices(
      static_cast<std::size_t>(result.n_fpga));
  for (Int_t fpga = 0; fpga < result.n_fpga; ++fpga) {
    const std::size_t f = static_cast<std::size_t>(fpga);
    result.base[f] = streams[f].front().timestamp;
    result.phase[f] = result.base[f] % result.cadence;
    indices[f] = make_trigger_index(streams[f], result.base[f],
                                    result.cadence);
  }

  // The initial same-row prefix is the physical anchor that distinguishes
  // shift zero from equally good +/- one-trigger set-overlap solutions.
  bool prefix_open = true;
  for (Long64_t entry = 0; entry < result.processed_entries; ++entry) {
    const TriggerId reference_id = normalized_trigger_id(
        rows[static_cast<std::size_t>(entry)]
            [static_cast<std::size_t>(result.reference_fpga)],
        result.base[static_cast<std::size_t>(result.reference_fpga)],
        result.cadence);
    bool coherent = true;
    for (Int_t fpga = 0; fpga < result.n_fpga; ++fpga) {
      const std::size_t f = static_cast<std::size_t>(fpga);
      coherent =
          coherent &&
          normalized_trigger_id(
              rows[static_cast<std::size_t>(entry)][f], result.base[f],
              result.cadence) == reference_id;
    }
    if (coherent) {
      ++result.coherent_rows;
      if (prefix_open) ++result.coherent_prefix;
    } else {
      prefix_open = false;
      if (result.first_incoherent_entry < 0) {
        result.first_incoherent_entry = entry;
      }
    }
  }
  if (result.coherent_prefix < minimum_coherent_prefix) {
    throw std::runtime_error(
        "initial same-row timestamps do not establish a sufficiently long "
        "common physical trigger prefix");
  }

  result.unique_ids.resize(static_cast<std::size_t>(result.n_fpga));
  result.ambiguous_ids.resize(static_cast<std::size_t>(result.n_fpga));
  result.missing_inside_span.resize(static_cast<std::size_t>(result.n_fpga));
  const std::size_t reference =
      static_cast<std::size_t>(result.reference_fpga);
  for (Int_t fpga = 0; fpga < result.n_fpga; ++fpga) {
    const std::size_t f = static_cast<std::size_t>(fpga);
    result.unique_ids[f] = indices[f].unique.size();
    result.ambiguous_ids[f] = indices[f].ambiguous.size();
    if (indices[f].unique.empty()) {
      throw std::runtime_error("an FPGA stream has no unique trigger IDs");
    }
    const TriggerId minimum = indices[f].unique.begin()->first;
    const TriggerId maximum = indices[f].unique.rbegin()->first;
    ULong64_t ambiguous_inside = 0U;
    for (const auto& item : indices[f].ambiguous) {
      ambiguous_inside += item.first >= minimum && item.first <= maximum;
    }
    const ULong64_t span =
        static_cast<ULong64_t>(maximum - minimum + 1LL);
    result.missing_inside_span[f] =
        span - result.unique_ids[f] - ambiguous_inside;

    if (f == reference) continue;
    const std::vector<ShiftCandidate> shifts =
        rank_alignment_shifts(indices[reference].unique, indices[f].unique);
    const auto zero = std::find_if(
        shifts.begin(), shifts.end(),
        [](const ShiftCandidate& candidate) {
          return candidate.shift == 0;
        });
    const ULong64_t minimum_size =
        std::min<ULong64_t>(indices[reference].unique.size(),
                            indices[f].unique.size());
    if (zero == shifts.end() ||
        static_cast<Double_t>(zero->overlap) <
            minimum_pairwise_overlap *
                static_cast<Double_t>(minimum_size) ||
        shifts.front().overlap - zero->overlap >
            std::max<ULong64_t>(10U, minimum_size / 1000U)) {
      throw std::runtime_error(
          "timestamp bases fail the zero-shift overlap safety check for FPGA " +
          std::to_string(fpga));
    }
  }

  // Intersect only unique IDs.  Ambiguous timestamps and incomplete events
  // are deliberately dropped; fragments are never guessed or zero-filled.
  std::size_t smallest = 0U;
  for (std::size_t f = 1U; f < indices.size(); ++f) {
    if (indices[f].unique.size() < indices[smallest].unique.size()) {
      smallest = f;
    }
  }
  for (const auto& candidate : indices[smallest].unique) {
    Match match;
    match.trigger_id = candidate.first;
    match.source.resize(static_cast<std::size_t>(result.n_fpga));
    bool complete = true;
    for (Int_t fpga = 0; fpga < result.n_fpga; ++fpga) {
      const auto found =
          indices[static_cast<std::size_t>(fpga)].unique.find(candidate.first);
      if (found == indices[static_cast<std::size_t>(fpga)].unique.end()) {
        complete = false;
        break;
      }
      match.source[static_cast<std::size_t>(fpga)] = found->second;
    }
    if (complete) result.matches.push_back(std::move(match));
  }
  std::sort(result.matches.begin(), result.matches.end(),
            [](const Match& lhs, const Match& rhs) {
              return lhs.trigger_id < rhs.trigger_id;
            });
  if (result.matches.empty()) {
    throw std::runtime_error("no complete all-FPGA timestamp intersection");
  }

  result.minimum_displacement.assign(
      static_cast<std::size_t>(result.n_fpga),
      std::numeric_limits<Long64_t>::max());
  result.maximum_displacement.assign(
      static_cast<std::size_t>(result.n_fpga),
      std::numeric_limits<Long64_t>::min());
  std::vector<std::set<Long64_t>> used(
      static_cast<std::size_t>(result.n_fpga));
  for (const Match& match : result.matches) {
    const Long64_t reference_entry = match.source[reference].source_entry;
    for (Int_t fpga = 0; fpga < result.n_fpga; ++fpga) {
      const std::size_t f = static_cast<std::size_t>(fpga);
      const Long64_t source_entry = match.source[f].source_entry;
      if (!used[f].insert(source_entry).second) {
        throw std::runtime_error(
            "timestamp reassociation would reuse a source fragment");
      }
      const Long64_t displacement = source_entry - reference_entry;
      result.minimum_displacement[f] =
          std::min(result.minimum_displacement[f], displacement);
      result.maximum_displacement[f] =
          std::max(result.maximum_displacement[f], displacement);
    }
  }

  close_root_file_quietly(input, tree);
  return result;
}

// ---------------------------------------------------------------------------
// Dynamic branch assembly
// ---------------------------------------------------------------------------

enum class BranchMode {
  kSequentialEventNumber,
  kPerFpga,
  kPerChannel,
  kCheckedReference,
  kUncheckedReference
};

const char* mode_name(const BranchMode mode) {
  switch (mode) {
    case BranchMode::kSequentialEventNumber:
      return "sequential_event_number";
    case BranchMode::kPerFpga:
      return "per_fpga";
    case BranchMode::kPerChannel:
      return "per_channel";
    case BranchMode::kCheckedReference:
      return "checked_reference";
    case BranchMode::kUncheckedReference:
      return "reference_copy";
  }
  return "unknown";
}

struct BranchPolicy {
  std::string name;
  std::string declaration;
  BranchMode mode = BranchMode::kUncheckedReference;
  std::string reason;
  Long64_t leading = 1;
  Long64_t elements = 0;
  Long64_t bytes = 0;
  TBranch* destination_branch = nullptr;
  TLeaf* destination_leaf = nullptr;
  std::vector<TBranch*> source_branch;
  std::vector<TLeaf*> source_leaf;
};

class InputReader {
 public:
  InputReader(const std::string& path, const std::string& tree_name)
      : file_(TFile::Open(path.c_str(), "READ")) {
    if (!file_ || file_->IsZombie()) {
      throw std::runtime_error("cannot open ROOT input: " + path);
    }
    file_->GetObject(tree_name.c_str(), tree_);
    if (tree_ == nullptr) {
      throw std::runtime_error("cannot find TTree '" + tree_name + "'");
    }
    tree_->SetBranchStatus("*", 1);
    tree_->SetCacheSize(64LL * 1024LL * 1024LL);
  }

  ~InputReader() {
    close_root_file_quietly(file_, tree_);
    tree_ = nullptr;
  }

  InputReader(const InputReader&) = delete;
  InputReader& operator=(const InputReader&) = delete;

  void read(const Long64_t entry) {
    if (entry < 0 || entry >= tree_->GetEntries() ||
        tree_->GetEntry(entry) <= 0) {
      throw std::runtime_error("failed to read input entry " +
                               std::to_string(entry));
    }
  }

  TTree& tree() { return *tree_; }
  TFile& file() { return *file_; }

 private:
  std::unique_ptr<TFile> file_;
  TTree* tree_ = nullptr;
};

void validate_branch_schema(TTree& reference, TTree& other) {
  const TObjArray* reference_branches = reference.GetListOfBranches();
  const TObjArray* other_branches = other.GetListOfBranches();
  if (reference_branches == nullptr || other_branches == nullptr ||
      reference_branches->GetEntriesFast() !=
          other_branches->GetEntriesFast()) {
    throw std::runtime_error(
        "input readers expose inconsistent branch counts");
  }
  for (int index = 0; index < reference_branches->GetEntriesFast(); ++index) {
    const auto* lhs =
        dynamic_cast<const TBranch*>(reference_branches->At(index));
    const auto* rhs = dynamic_cast<const TBranch*>(other_branches->At(index));
    if (lhs == nullptr || rhs == nullptr ||
        std::string(lhs->GetName()) != rhs->GetName() ||
        std::string(lhs->GetTitle()) != rhs->GetTitle() ||
        std::string(lhs->GetClassName()) != rhs->GetClassName()) {
      throw std::runtime_error(
          "input readers expose inconsistent branch schemas");
    }
  }
}

Long64_t infer_channel_count(TTree& tree,
                             const std::string& channel_anchor_branch,
                             const Int_t n_fpga) {
  if (channel_anchor_branch.empty()) return 0;
  TBranch* branch = tree.GetBranch(channel_anchor_branch.c_str());
  if (branch == nullptr) {
    throw std::runtime_error("cannot find channel anchor branch '" +
                             channel_anchor_branch + "'");
  }
  TLeaf* leaf = nullptr;
  if (!is_fixed_primitive(*branch, leaf)) {
    throw std::runtime_error(
        "channel anchor must be one fixed-size primitive branch");
  }
  const Long64_t count = leading_extent(*leaf);
  if (count <= 0 || count % n_fpga != 0) {
    throw std::runtime_error(
        "channel anchor leading dimension is not divisible by N_FPGA");
  }
  return count;
}

std::vector<BranchPolicy> classify_branches(
    std::vector<std::unique_ptr<InputReader>>& readers,
    const Int_t reference_fpga,
    const Int_t n_fpga,
    const Long64_t channel_count,
    const std::string& event_number_branch,
    const std::set<std::string>& force_per_fpga,
    const std::set<std::string>& force_per_channel,
    const std::set<std::string>& force_reference) {
  TTree& reference =
      readers[static_cast<std::size_t>(reference_fpga)]->tree();
  std::vector<BranchPolicy> policies;
  TObjArray* branches = reference.GetListOfBranches();
  policies.reserve(static_cast<std::size_t>(branches->GetEntriesFast()));

  std::set<std::string> seen;
  for (int index = 0; index < branches->GetEntriesFast(); ++index) {
    auto* branch = dynamic_cast<TBranch*>(branches->At(index));
    if (branch == nullptr) {
      throw std::runtime_error("encountered a non-TBranch tree element");
    }
    BranchPolicy policy;
    policy.name = branch->GetName();
    policy.declaration = branch->GetTitle();
    policy.destination_branch = branch;
    seen.insert(policy.name);

    TLeaf* leaf = nullptr;
    const bool fixed = is_fixed_primitive(*branch, leaf);
    if (fixed) {
      policy.destination_leaf = leaf;
      policy.leading = leading_extent(*leaf);
      policy.elements = leaf->GetLenStatic();
      policy.bytes =
          static_cast<Long64_t>(leaf->GetLenStatic()) * leaf->GetLenType();
    }

    if (policy.name == event_number_branch) {
      if (!fixed || policy.elements != 1) {
        throw std::runtime_error(
            "event-number branch must be one fixed primitive scalar");
      }
      policy.mode = BranchMode::kSequentialEventNumber;
      policy.reason = "renumbered in aligned output order";
    } else if (force_per_fpga.count(policy.name) != 0U) {
      if (!fixed || policy.elements % n_fpga != 0) {
        throw std::runtime_error(
            "forced per-FPGA branch '" + policy.name +
            "' is not a divisible fixed primitive array");
      }
      policy.mode = BranchMode::kPerFpga;
      policy.reason = "explicit force_per_fpga override";
    } else if (force_per_channel.count(policy.name) != 0U) {
      if (!fixed || channel_count <= 0 ||
          policy.elements % n_fpga != 0) {
        throw std::runtime_error(
            "forced per-channel branch '" + policy.name +
            "' is not a divisible fixed primitive array");
      }
      policy.mode = BranchMode::kPerChannel;
      policy.reason = "explicit force_per_channel override";
    } else if (force_reference.count(policy.name) != 0U) {
      policy.mode = BranchMode::kUncheckedReference;
      policy.reason = "explicit force_reference override";
    } else if (fixed && policy.leading == n_fpga) {
      policy.mode = BranchMode::kPerFpga;
      policy.reason = "leading extent equals N_FPGA";
    } else if (fixed && channel_count > 0 &&
               policy.leading == channel_count) {
      policy.mode = BranchMode::kPerChannel;
      policy.reason = "leading extent equals channel-anchor extent";
    } else if (fixed) {
      policy.mode = BranchMode::kCheckedReference;
      policy.reason =
          "event-global fixed primitive; fragments must agree";
    } else {
      policy.mode = BranchMode::kUncheckedReference;
      policy.reason =
          "object, multi-leaf, or variable-size branch copied from reference";
    }

    for (Int_t fpga = 0; fpga < n_fpga; ++fpga) {
      TBranch* source =
          readers[static_cast<std::size_t>(fpga)]->tree().GetBranch(
              policy.name.c_str());
      if (source == nullptr) {
        throw std::runtime_error("branch '" + policy.name +
                                 "' missing from an input reader");
      }
      policy.source_branch.push_back(source);
      policy.source_leaf.push_back(fixed ? sole_leaf(*source) : nullptr);
    }
    policies.push_back(std::move(policy));
  }

  for (const auto& requested :
       {std::make_pair(&force_per_fpga, "force_per_fpga"),
        std::make_pair(&force_per_channel, "force_per_channel"),
        std::make_pair(&force_reference, "force_reference")}) {
    for (const std::string& name : *requested.first) {
      if (seen.count(name) == 0U) {
        throw std::runtime_error(std::string(requested.second) +
                                 " names missing branch '" + name + "'");
      }
    }
  }
  return policies;
}

bool fixed_reference_branches_agree(
    const std::vector<BranchPolicy>& policies,
    const Int_t reference_fpga,
    std::string& first_mismatch) {
  for (const BranchPolicy& policy : policies) {
    if (policy.mode != BranchMode::kCheckedReference) continue;
    const void* reference =
        policy.source_leaf[static_cast<std::size_t>(reference_fpga)]
            ->GetValuePointer();
    if (reference == nullptr) {
      throw std::runtime_error("null leaf buffer for branch '" + policy.name +
                               "'");
    }
    for (std::size_t fpga = 0; fpga < policy.source_leaf.size(); ++fpga) {
      const void* other = policy.source_leaf[fpga]->GetValuePointer();
      if (other == nullptr ||
          std::memcmp(reference, other,
                      static_cast<std::size_t>(policy.bytes)) != 0) {
        first_mismatch = policy.name;
        return false;
      }
    }
  }
  return true;
}

void assemble_partitioned_branches(const std::vector<BranchPolicy>& policies,
                                   const Int_t n_fpga) {
  for (const BranchPolicy& policy : policies) {
    if (policy.mode != BranchMode::kPerFpga &&
        policy.mode != BranchMode::kPerChannel) {
      continue;
    }
    if (policy.bytes % n_fpga != 0) {
      throw std::runtime_error("branch '" + policy.name +
                               "' byte count is not divisible by N_FPGA");
    }
    auto* destination = static_cast<unsigned char*>(
        policy.destination_leaf->GetValuePointer());
    if (destination == nullptr) {
      throw std::runtime_error("null destination buffer for branch '" +
                               policy.name + "'");
    }
    const std::size_t bytes_per_fpga =
        static_cast<std::size_t>(policy.bytes / n_fpga);
    for (Int_t fpga = 0; fpga < n_fpga; ++fpga) {
      const auto* source = static_cast<const unsigned char*>(
          policy.source_leaf[static_cast<std::size_t>(fpga)]
              ->GetValuePointer());
      if (source == nullptr) {
        throw std::runtime_error("null source buffer for branch '" +
                                 policy.name + "'");
      }
      const std::size_t offset =
          static_cast<std::size_t>(fpga) * bytes_per_fpga;
      std::memcpy(destination + offset, source + offset, bytes_per_fpga);
    }
  }
}

void write_sequential_event_number(const std::vector<BranchPolicy>& policies,
                                   const Long64_t output_entry) {
  const auto found = std::find_if(
      policies.begin(), policies.end(),
      [](const BranchPolicy& policy) {
        return policy.mode == BranchMode::kSequentialEventNumber;
      });
  if (found == policies.end()) return;
  void* pointer = found->destination_leaf->GetValuePointer();
  const std::string type = found->destination_leaf->GetTypeName();
  if (pointer == nullptr) {
    throw std::runtime_error("event-number buffer is null");
  }
  if (type == "Char_t") {
    if (output_entry > std::numeric_limits<Char_t>::max()) goto overflow;
    *static_cast<Char_t*>(pointer) = static_cast<Char_t>(output_entry);
  } else if (type == "UChar_t") {
    if (output_entry > std::numeric_limits<UChar_t>::max()) goto overflow;
    *static_cast<UChar_t*>(pointer) = static_cast<UChar_t>(output_entry);
  } else if (type == "Short_t") {
    if (output_entry > std::numeric_limits<Short_t>::max()) goto overflow;
    *static_cast<Short_t*>(pointer) = static_cast<Short_t>(output_entry);
  } else if (type == "UShort_t") {
    if (output_entry > std::numeric_limits<UShort_t>::max()) goto overflow;
    *static_cast<UShort_t*>(pointer) = static_cast<UShort_t>(output_entry);
  } else if (type == "Int_t") {
    if (output_entry > std::numeric_limits<Int_t>::max()) goto overflow;
    *static_cast<Int_t*>(pointer) = static_cast<Int_t>(output_entry);
  } else if (type == "UInt_t") {
    if (output_entry > std::numeric_limits<UInt_t>::max()) goto overflow;
    *static_cast<UInt_t*>(pointer) = static_cast<UInt_t>(output_entry);
  } else if (type == "Long64_t") {
    *static_cast<Long64_t*>(pointer) = output_entry;
  } else if (type == "ULong64_t") {
    *static_cast<ULong64_t*>(pointer) =
        static_cast<ULong64_t>(output_entry);
  } else {
    throw std::runtime_error(
        "event-number branch is not an integer primitive type");
  }
  return;

overflow:
  throw std::runtime_error("aligned event number exceeds branch type range");
}

std::string policy_report(const std::vector<BranchPolicy>& policies,
                          const Int_t n_fpga,
                          const Long64_t channel_count) {
  std::ostringstream report;
  report << "Automatic branch policies (N_FPGA=" << n_fpga;
  if (channel_count > 0) report << ", N_CHANNEL=" << channel_count;
  report << "):\n";
  for (const BranchPolicy& policy : policies) {
    report << "  " << std::left << std::setw(28) << policy.name << " "
           << std::setw(25) << mode_name(policy.mode) << " "
           << policy.reason << '\n';
  }
  return report.str();
}

// ---------------------------------------------------------------------------
// Output metadata
// ---------------------------------------------------------------------------

void write_branch_policy_tree(const std::vector<BranchPolicy>& policies) {
  std::string branch_name;
  std::string declaration;
  std::string policy_name;
  std::string reason;
  Long64_t leading = 0;
  Long64_t elements = 0;
  Long64_t bytes = 0;
  TTree tree("alignment_branch_policy",
             "Automatic and user-overridden branch alignment policies");
  tree.Branch("branch_name", &branch_name);
  tree.Branch("declaration", &declaration);
  tree.Branch("policy", &policy_name);
  tree.Branch("reason", &reason);
  tree.Branch("leading_extent", &leading, "leading_extent/L");
  tree.Branch("elements", &elements, "elements/L");
  tree.Branch("bytes", &bytes, "bytes/L");
  for (const BranchPolicy& policy : policies) {
    branch_name = policy.name;
    declaration = policy.declaration;
    policy_name = mode_name(policy.mode);
    reason = policy.reason;
    leading = policy.leading;
    elements = policy.elements;
    bytes = policy.bytes;
    tree.Fill();
  }
  tree.Write("", TObject::kOverwrite);
}

// Copy the latest cycle of every top-level input object except the event tree
// and names reserved for this macro's provenance.  Trees other than the
// selected event tree are copied unchanged; they are not timestamp-aligned.
void copy_other_top_level_objects(TFile& input,
                                  TFile& output,
                                  const std::string& event_tree_name) {
  const std::set<std::string> reserved{
      event_tree_name, "reassociation", "alignment_metadata",
      "alignment_branch_policy", "realignment_input_file",
      "event_number_semantics", "alignment_semantics",
      "alignment_global_mismatches"};
  std::set<std::string> copied;
  TIter next(input.GetListOfKeys());
  while (TKey* key = dynamic_cast<TKey*>(next())) {
    const std::string name = key->GetName();
    if (reserved.count(name) != 0U || copied.count(name) != 0U) continue;
    std::unique_ptr<TObject> object(key->ReadObj());
    if (!object) {
      throw std::runtime_error("failed to read top-level object '" + name +
                               "'");
    }
    output.cd();
    object->Write(name.c_str(), TObject::kOverwrite);
    copied.insert(name);
  }
}

// ---------------------------------------------------------------------------
// Main implementation
// ---------------------------------------------------------------------------

int run(const char* input_file,
        const char* output_file,
        const char* tree_name,
        const char* timestamp_branch,
        const char* event_number_branch,
        const char* channel_anchor_branch,
        Int_t reference_fpga,
        Long64_t max_input_entries,
        Bool_t overwrite,
        const char* force_per_fpga,
        const char* force_per_channel,
        const char* force_reference,
        UInt_t cadence_override,
        Int_t minimum_coherent_prefix,
        Double_t minimum_pairwise_overlap) {
  const std::string input_path = input_file == nullptr ? "" : input_file;
  const std::string output_path = output_file == nullptr ? "" : output_file;
  const std::string event_tree = tree_name == nullptr ? "" : tree_name;
  const std::string timestamp_name =
      timestamp_branch == nullptr ? "" : timestamp_branch;
  const std::string event_number_name =
      event_number_branch == nullptr ? "" : event_number_branch;
  const std::string channel_anchor =
      channel_anchor_branch == nullptr ? "" : channel_anchor_branch;

  if (input_path.empty() || output_path.empty()) {
    throw std::runtime_error("input and output file paths are required");
  }
  if (event_tree.empty() || timestamp_name.empty()) {
    throw std::runtime_error("tree and timestamp branch names are required");
  }
  if (input_path == output_path) {
    throw std::runtime_error("input and output paths must differ");
  }
  if (max_input_entries == 0 || max_input_entries < -1) {
    throw std::runtime_error("max_input_entries must be -1 or positive");
  }
  if (minimum_coherent_prefix < 1) {
    throw std::runtime_error("minimum_coherent_prefix must be positive");
  }
  if (gSystem->AccessPathName(input_path.c_str())) {
    throw std::runtime_error("input file does not exist: " + input_path);
  }
  if (!overwrite && !gSystem->AccessPathName(output_path.c_str())) {
    throw std::runtime_error(
        "output file already exists; pass overwrite=true to replace it");
  }

  const std::set<std::string> per_fpga = name_set(force_per_fpga);
  const std::set<std::string> per_channel = name_set(force_per_channel);
  const std::set<std::string> reference = name_set(force_reference);
  require_disjoint(per_fpga, per_channel, "force_per_fpga",
                   "force_per_channel");
  require_disjoint(per_fpga, reference, "force_per_fpga",
                   "force_reference");
  require_disjoint(per_channel, reference, "force_per_channel",
                   "force_reference");

  std::cout << "Scanning timestamps in " << input_path << " ...\n";
  const AlignmentMap alignment =
      scan_alignment_map(input_path, event_tree, timestamp_name,
                         event_number_name, reference_fpga,
                         max_input_entries, cadence_override,
                         minimum_coherent_prefix,
                         minimum_pairwise_overlap);
  std::cout << "  detected " << alignment.n_fpga << " FPGA streams\n"
            << "  timestamp cadence: " << alignment.cadence << '\n'
            << "  coherent same-row prefix: "
            << alignment.coherent_prefix << '\n'
            << "  complete unique trigger intersection: "
            << alignment.matches.size() << '\n';

  std::vector<std::unique_ptr<InputReader>> readers;
  readers.reserve(static_cast<std::size_t>(alignment.n_fpga));
  for (Int_t fpga = 0; fpga < alignment.n_fpga; ++fpga) {
    readers.emplace_back(new InputReader(input_path, event_tree));
  }
  for (Int_t fpga = 1; fpga < alignment.n_fpga; ++fpga) {
    validate_branch_schema(readers.front()->tree(),
                           readers[static_cast<std::size_t>(fpga)]->tree());
  }

  const Long64_t channel_count =
      infer_channel_count(readers.front()->tree(), channel_anchor,
                          alignment.n_fpga);
  std::vector<BranchPolicy> policies =
      classify_branches(readers, alignment.reference_fpga,
                        alignment.n_fpga, channel_count, event_number_name,
                        per_fpga, per_channel, reference);
  std::cout << policy_report(policies, alignment.n_fpga, channel_count);

  ensure_parent_directory(output_path);
  TFile output(output_path.c_str(), "RECREATE");
  if (output.IsZombie()) {
    throw std::runtime_error("cannot create ROOT output: " + output_path);
  }
  output.SetCompressionSettings(readers.front()->file().GetCompressionSettings());
  output.cd();

  TTree* events =
      readers[static_cast<std::size_t>(alignment.reference_fpga)]
          ->tree()
          .CloneTree(0);
  if (events == nullptr) {
    throw std::runtime_error("TTree::CloneTree(0) failed");
  }
  events->SetName(event_tree.c_str());

  // CloneTree connects output branches to the reference input tree's live
  // buffers.  Refresh the pointers after cloning for clarity and safety.
  for (BranchPolicy& policy : policies) {
    policy.destination_branch =
        readers[static_cast<std::size_t>(alignment.reference_fpga)]
            ->tree()
            .GetBranch(policy.name.c_str());
    policy.destination_leaf =
        policy.destination_leaf == nullptr
            ? nullptr
            : sole_leaf(*policy.destination_branch);
  }

  // Per-event provenance uses dynamically sized arrays, so it also works for
  // files with a different number of FPGA streams.
  Long64_t provenance_output_entry = -1;
  Long64_t provenance_trigger_id = -1;
  std::vector<Long64_t> provenance_source_entry(
      static_cast<std::size_t>(alignment.n_fpga));
  std::vector<Long64_t> provenance_source_event_number(
      static_cast<std::size_t>(alignment.n_fpga));
  std::vector<UInt_t> provenance_source_timestamp(
      static_cast<std::size_t>(alignment.n_fpga));
  std::vector<Long64_t> provenance_source_displacement(
      static_cast<std::size_t>(alignment.n_fpga));
  Bool_t provenance_originally_same_entry = kFALSE;
  TTree provenance("reassociation",
                   "Source fragments used for each aligned event");
  const std::string source_entry_leaf =
      "source_entry[" + std::to_string(alignment.n_fpga) + "]/L";
  const std::string source_event_leaf =
      "source_event_number[" + std::to_string(alignment.n_fpga) + "]/L";
  const std::string source_timestamp_leaf =
      "source_timestamp[" + std::to_string(alignment.n_fpga) + "]/i";
  const std::string displacement_leaf =
      "source_displacement[" + std::to_string(alignment.n_fpga) + "]/L";
  provenance.Branch("output_entry", &provenance_output_entry,
                    "output_entry/L");
  provenance.Branch("trigger_id", &provenance_trigger_id, "trigger_id/L");
  provenance.Branch("source_entry", provenance_source_entry.data(),
                    source_entry_leaf.c_str());
  provenance.Branch("source_event_number",
                    provenance_source_event_number.data(),
                    source_event_leaf.c_str());
  provenance.Branch("source_timestamp",
                    provenance_source_timestamp.data(),
                    source_timestamp_leaf.c_str());
  provenance.Branch("source_displacement",
                    provenance_source_displacement.data(),
                    displacement_leaf.c_str());
  provenance.Branch("originally_same_entry",
                    &provenance_originally_same_entry,
                    "originally_same_entry/O");

  Long64_t dropped_global_mismatch = 0;
  std::map<std::string, Long64_t> mismatch_by_branch;
  Long64_t progress_step =
      std::max<Long64_t>(1, static_cast<Long64_t>(alignment.matches.size() / 20U));
  for (std::size_t index = 0; index < alignment.matches.size(); ++index) {
    const Match& match = alignment.matches[index];
    for (Int_t fpga = 0; fpga < alignment.n_fpga; ++fpga) {
      const std::size_t f = static_cast<std::size_t>(fpga);
      readers[f]->read(match.source[f].source_entry);
      provenance_source_entry[f] = match.source[f].source_entry;
      provenance_source_event_number[f] =
          match.source[f].source_event_number;
      provenance_source_timestamp[f] = match.source[f].timestamp;
      provenance_source_displacement[f] =
          match.source[f].source_entry -
          match.source[static_cast<std::size_t>(
                           alignment.reference_fpga)]
              .source_entry;
    }

    std::string mismatch;
    if (!fixed_reference_branches_agree(
            policies, alignment.reference_fpga, mismatch)) {
      ++dropped_global_mismatch;
      ++mismatch_by_branch[mismatch];
      continue;
    }
    assemble_partitioned_branches(policies, alignment.n_fpga);
    write_sequential_event_number(policies, events->GetEntries());

    provenance_output_entry = events->GetEntries();
    provenance_trigger_id = match.trigger_id;
    provenance_originally_same_entry = kTRUE;
    for (Int_t fpga = 1; fpga < alignment.n_fpga; ++fpga) {
      provenance_originally_same_entry =
          provenance_originally_same_entry &&
          provenance_source_entry[static_cast<std::size_t>(fpga)] ==
              provenance_source_entry.front();
    }
    if (events->Fill() < 0 || provenance.Fill() < 0) {
      throw std::runtime_error("failed while filling output trees");
    }
    if ((static_cast<Long64_t>(index) + 1) % progress_step == 0) {
      std::cout << "  assembled " << (index + 1U) << "/"
                << alignment.matches.size() << " candidates\r" << std::flush;
    }
  }
  std::cout << '\n';

  // Dynamic summary arrays.
  Long64_t metadata_input_entries = alignment.input_entries;
  Long64_t metadata_processed_entries = alignment.processed_entries;
  Long64_t metadata_candidate_matches =
      static_cast<Long64_t>(alignment.matches.size());
  Long64_t metadata_output_entries = events->GetEntries();
  Long64_t metadata_dropped_timestamp =
      alignment.processed_entries - metadata_candidate_matches;
  Long64_t metadata_dropped_global_mismatch = dropped_global_mismatch;
  UInt_t metadata_cadence = alignment.cadence;
  Int_t metadata_n_fpga = alignment.n_fpga;
  Int_t metadata_reference_fpga = alignment.reference_fpga;
  Long64_t metadata_channel_count = channel_count;
  Long64_t metadata_coherent_rows = alignment.coherent_rows;
  Long64_t metadata_coherent_prefix = alignment.coherent_prefix;
  Long64_t metadata_first_incoherent = alignment.first_incoherent_entry;
  Long64_t metadata_max_input_entries = max_input_entries;
  Bool_t metadata_input_event_number_equals_entry =
      alignment.event_number_equals_entry;
  std::vector<UInt_t> metadata_base = alignment.base;
  std::vector<UInt_t> metadata_phase = alignment.phase;
  std::vector<ULong64_t> metadata_unique = alignment.unique_ids;
  std::vector<ULong64_t> metadata_ambiguous = alignment.ambiguous_ids;
  std::vector<ULong64_t> metadata_missing = alignment.missing_inside_span;
  std::vector<Long64_t> metadata_minimum_displacement =
      alignment.minimum_displacement;
  std::vector<Long64_t> metadata_maximum_displacement =
      alignment.maximum_displacement;

  const std::string u32_array =
      "[" + std::to_string(alignment.n_fpga) + "]/i";
  const std::string u64_array =
      "[" + std::to_string(alignment.n_fpga) + "]/l";
  const std::string i64_array =
      "[" + std::to_string(alignment.n_fpga) + "]/L";
  TTree metadata("alignment_metadata", "FPGA timestamp alignment summary");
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
  metadata.Branch("dropped_global_mismatch",
                  &metadata_dropped_global_mismatch,
                  "dropped_global_mismatch/L");
  metadata.Branch("cadence", &metadata_cadence, "cadence/i");
  metadata.Branch("n_fpga", &metadata_n_fpga, "n_fpga/I");
  metadata.Branch("reference_fpga", &metadata_reference_fpga,
                  "reference_fpga/I");
  metadata.Branch("channel_count", &metadata_channel_count,
                  "channel_count/L");
  metadata.Branch("coherent_rows", &metadata_coherent_rows,
                  "coherent_rows/L");
  metadata.Branch("coherent_prefix", &metadata_coherent_prefix,
                  "coherent_prefix/L");
  metadata.Branch("first_incoherent_entry",
                  &metadata_first_incoherent,
                  "first_incoherent_entry/L");
  metadata.Branch("max_input_entries", &metadata_max_input_entries,
                  "max_input_entries/L");
  metadata.Branch("input_event_number_equals_entry",
                  &metadata_input_event_number_equals_entry,
                  "input_event_number_equals_entry/O");
  metadata.Branch("base_timestamp", metadata_base.data(),
                  ("base_timestamp" + u32_array).c_str());
  metadata.Branch("phase", metadata_phase.data(),
                  ("phase" + u32_array).c_str());
  metadata.Branch("unique_ids", metadata_unique.data(),
                  ("unique_ids" + u64_array).c_str());
  metadata.Branch("ambiguous_ids", metadata_ambiguous.data(),
                  ("ambiguous_ids" + u64_array).c_str());
  metadata.Branch("missing_inside_span", metadata_missing.data(),
                  ("missing_inside_span" + u64_array).c_str());
  metadata.Branch("minimum_source_displacement",
                  metadata_minimum_displacement.data(),
                  ("minimum_source_displacement" + i64_array).c_str());
  metadata.Branch("maximum_source_displacement",
                  metadata_maximum_displacement.data(),
                  ("maximum_source_displacement" + i64_array).c_str());
  metadata.Fill();

  output.cd();
  events->Write("", TObject::kOverwrite);
  provenance.Write("", TObject::kOverwrite);
  metadata.Write("", TObject::kOverwrite);
  write_branch_policy_tree(policies);

  TNamed input_record("realignment_input_file", input_path.c_str());
  input_record.Write("", TObject::kOverwrite);
  TNamed event_semantics(
      "event_number_semantics",
      event_number_name.empty()
          ? "No event-number branch was rewritten."
          : "Sequential aligned output entry; original fragment values are "
            "stored in reassociation.source_event_number.");
  event_semantics.Write("", TObject::kOverwrite);
  TNamed alignment_semantics(
      "alignment_semantics",
      "Only unambiguous timestamp IDs present in every FPGA are retained. "
      "Fixed primitive arrays are assembled according to "
      "alignment_branch_policy; unsupported object or variable branches are "
      "copied from the selected reference fragment.");
  alignment_semantics.Write("", TObject::kOverwrite);
  TNamed mismatch_summary(
      "alignment_global_mismatches",
      [&mismatch_by_branch]() {
        std::ostringstream text;
        if (mismatch_by_branch.empty()) {
          text << "none";
        } else {
          bool first = true;
          for (const auto& item : mismatch_by_branch) {
            if (!first) text << ", ";
            text << item.first << '=' << item.second;
            first = false;
          }
        }
        return text.str();
      }()
          .c_str());
  mismatch_summary.Write("", TObject::kOverwrite);

  // Preserve auxiliary top-level objects, if any.  This is done last and
  // explicitly excludes the names just written above.
  copy_other_top_level_objects(readers.front()->file(), output, event_tree);

  events->SetDirectory(nullptr);
  provenance.SetDirectory(nullptr);
  metadata.SetDirectory(nullptr);
  close_root_file_quietly(output);

  if (metadata_output_entries + dropped_global_mismatch !=
      metadata_candidate_matches) {
    throw std::logic_error("output accounting mismatch");
  }
  std::cout << "Alignment complete\n"
            << "  input entries: " << metadata_input_entries << '\n'
            << "  inspected entries: " << metadata_processed_entries << '\n'
            << "  aligned output entries: " << metadata_output_entries << '\n'
            << "  dropped for incomplete/ambiguous timestamps: "
            << metadata_dropped_timestamp << '\n'
            << "  dropped for inconsistent global primitive branches: "
            << metadata_dropped_global_mismatch << '\n'
            << "  output: " << output_path << '\n';
  return 0;
}

}  // namespace standalone_fpga_alignment

// Public ROOT entry point.  Defaults reproduce the EEE-MCal data convention,
// but names and policy overrides are configurable:
//
//   force_per_fpga     comma-separated fixed primitive branches whose bytes
//                      are split into N_FPGA equal contiguous blocks;
//   force_per_channel  same operation, documented as channel partitioning;
//   force_reference    branches deliberately copied from the reference row
//                      without an equality check.
//
// reference_fpga=-1 selects N_FPGA/2.  max_input_entries=-1 means all rows.
int align_fpga_events(
    const char* input_file,
    const char* output_file,
    const char* tree_name = "events",
    const char* timestamp_branch = "timestamps",
    const char* event_number_branch = "event_number",
    const char* channel_anchor_branch = "adc",
    Int_t reference_fpga = -1,
    Long64_t max_input_entries = -1,
    Bool_t overwrite = kFALSE,
    const char* force_per_fpga = "",
    const char* force_per_channel = "",
    const char* force_reference = "",
    UInt_t cadence_override = 0U,
    Int_t minimum_coherent_prefix = 5,
    Double_t minimum_pairwise_overlap = 0.95) {
  try {
    gROOT->SetBatch(kTRUE);
    standalone_fpga_alignment::ScopedRootErrorHandler error_handler;
    return standalone_fpga_alignment::run(
        input_file, output_file, tree_name, timestamp_branch,
        event_number_branch, channel_anchor_branch, reference_fpga,
        max_input_entries, overwrite, force_per_fpga, force_per_channel,
        force_reference, cadence_override, minimum_coherent_prefix,
        minimum_pairwise_overlap);
  } catch (const std::exception& error) {
    std::cerr << "align_fpga_events error: " << error.what() << '\n';
    return 1;
  }
}
