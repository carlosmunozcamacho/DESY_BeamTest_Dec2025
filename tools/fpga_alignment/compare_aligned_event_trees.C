// compare_aligned_event_trees.C
//
// Byte-for-byte validator for ROOT files produced by the standalone FPGA
// realignment macro.  The comparison deliberately uses ROOT's run-time branch
// and leaf metadata rather than hard-coding the detector's branch names,
// dimensions, or primitive C++ types.
//
// Typical use:
//
//   root -l -b -q 'compare_aligned_event_trees.C("candidate.root",
//                                                "reference.root")'
//
// Return codes:
//   0  The requested trees, schemas, and checked data are identical.
//   1  A schema, entry-count, or data mismatch was found.
//   2  A file/tree could not be read or another validation error occurred.
//
// The public function returns the code above.  ROOT's command-line front end
// does not consistently propagate a macro function's return value as the shell
// process status; scripts which need that distinction should call this
// function from a small ROOT wrapper which exits with its result.

#include <limits>

#include <TBranch.h>
#include <TError.h>
#include <TFile.h>
#include <TLeaf.h>
#include <TObjArray.h>
#include <TTree.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace aligned_event_tree_comparison {

constexpr std::uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnv1aPrime = 1099511628211ULL;
constexpr std::size_t kMaximumDetailedMismatches = 20U;

// ROOT 6.22 can emit false ownership diagnostics while closing multi-cycle
// trees.  Suppress only those known messages; all other ROOT diagnostics keep
// their normal behavior.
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

struct ValidationState {
  bool equal = true;
  std::size_t detailed_mismatches = 0U;

  void mismatch(const std::string& message) {
    equal = false;
    std::cerr << "MISMATCH: " << message << '\n';
  }

  // Data files can have many bad entries after a systematic failure.  Keep the
  // terminal output readable while retaining the total per-branch counts.
  void data_mismatch(const std::string& message) {
    equal = false;
    if (detailed_mismatches < kMaximumDetailedMismatches) {
      std::cerr << "MISMATCH: " << message << '\n';
    } else if (detailed_mismatches == kMaximumDetailedMismatches) {
      std::cerr << "MISMATCH: further entry-level details suppressed\n";
    }
    ++detailed_mismatches;
  }
};

struct BranchStatistics {
  std::string tree_name;
  std::string branch_name;
  Long64_t entries_checked = 0;
  std::uint64_t values_checked = 0U;
  std::uint64_t bytes_checked = 0U;
  std::uint64_t candidate_hash = kFnv1aOffsetBasis;
  std::uint64_t reference_hash = kFnv1aOffsetBasis;
  Long64_t mismatched_entries = 0;
};

std::string text_or_empty(const char* text) {
  return text == nullptr ? std::string() : std::string(text);
}

std::string hexadecimal_hash(const std::uint64_t hash) {
  std::ostringstream output;
  output << "0x" << std::hex << std::setfill('0') << std::setw(16) << hash;
  return output.str();
}

void update_fnv1a(std::uint64_t& hash, const void* data,
                  const std::size_t bytes) {
  const auto* raw = static_cast<const unsigned char*>(data);
  for (std::size_t index = 0U; index < bytes; ++index) {
    hash ^= static_cast<std::uint64_t>(raw[index]);
    hash *= kFnv1aPrime;
  }
}

// ROOT uses these names for leaves backed by fundamental scalar types.  Object
// branches are still schema-checked, but are not suitable for a portable
// bytewise comparison of their in-memory representation.
bool is_primitive_type(const std::string& type) {
  static const std::set<std::string> primitive_types{
      "Bool_t",    "Char_t",    "UChar_t",   "Short_t",
      "UShort_t",  "Int_t",     "UInt_t",    "Long_t",
      "ULong_t",   "Long64_t",  "ULong64_t", "Float_t",
      "Float16_t", "Double_t",  "Double32_t"};
  return primitive_types.count(type) != 0U;
}

std::vector<TLeaf*> leaves_of(TBranch& branch) {
  std::vector<TLeaf*> leaves;
  TObjArray* list = branch.GetListOfLeaves();
  if (list == nullptr) {
    return leaves;
  }
  leaves.reserve(static_cast<std::size_t>(list->GetEntriesFast()));
  for (int index = 0; index < list->GetEntriesFast(); ++index) {
    auto* leaf = dynamic_cast<TLeaf*>(list->At(index));
    if (leaf == nullptr) {
      throw std::runtime_error("branch '" +
                               std::string(branch.GetName()) +
                               "' contains a non-TLeaf object");
    }
    leaves.push_back(leaf);
  }
  return leaves;
}

bool is_fixed_primitive_leaf(const TLeaf& leaf) {
  return leaf.GetLeafCount() == nullptr && leaf.GetLenStatic() > 0 &&
         leaf.GetLenType() > 0 &&
         is_primitive_type(text_or_empty(leaf.GetTypeName()));
}

bool is_fixed_primitive_branch(TBranch& branch) {
  // A non-empty class name identifies an object branch such as
  // std::vector<T>.  CloneTree preserves it, but comparing its object bytes
  // would include pointers and implementation-specific state.
  if (!text_or_empty(branch.GetClassName()).empty()) {
    return false;
  }
  const std::vector<TLeaf*> leaves = leaves_of(branch);
  return !leaves.empty() &&
         std::all_of(leaves.begin(), leaves.end(), [](const TLeaf* leaf) {
           return is_fixed_primitive_leaf(*leaf);
         });
}

std::string leaf_count_name(const TLeaf& leaf) {
  return leaf.GetLeafCount() == nullptr
             ? std::string()
             : text_or_empty(leaf.GetLeafCount()->GetName());
}

bool compare_branch_schema(TBranch& candidate, TBranch& reference,
                           const std::string& tree_name,
                           ValidationState& state) {
  bool equal = true;
  const std::string location =
      tree_name + "." + text_or_empty(candidate.GetName());
  const auto check = [&](const bool condition, const std::string& detail) {
    if (!condition) {
      state.mismatch(location + " schema: " + detail);
      equal = false;
    }
  };

  check(text_or_empty(candidate.GetTitle()) ==
            text_or_empty(reference.GetTitle()),
        "branch titles differ ('" + text_or_empty(candidate.GetTitle()) +
            "' versus '" + text_or_empty(reference.GetTitle()) + "')");
  check(text_or_empty(candidate.GetClassName()) ==
            text_or_empty(reference.GetClassName()),
        "branch class names differ ('" +
            text_or_empty(candidate.GetClassName()) + "' versus '" +
            text_or_empty(reference.GetClassName()) + "')");

  const std::vector<TLeaf*> candidate_leaves = leaves_of(candidate);
  const std::vector<TLeaf*> reference_leaves = leaves_of(reference);
  check(candidate_leaves.size() == reference_leaves.size(),
        "leaf counts differ (" + std::to_string(candidate_leaves.size()) +
            " versus " + std::to_string(reference_leaves.size()) + ")");
  const std::size_t common_leaves =
      std::min(candidate_leaves.size(), reference_leaves.size());
  for (std::size_t index = 0U; index < common_leaves; ++index) {
    const TLeaf& lhs = *candidate_leaves[index];
    const TLeaf& rhs = *reference_leaves[index];
    const std::string prefix =
        "leaf " + std::to_string(index) + " ('" +
        text_or_empty(lhs.GetName()) + "'): ";
    check(text_or_empty(lhs.GetName()) == text_or_empty(rhs.GetName()),
          prefix + "names differ");
    check(text_or_empty(lhs.GetTitle()) == text_or_empty(rhs.GetTitle()),
          prefix + "titles differ ('" + text_or_empty(lhs.GetTitle()) +
              "' versus '" + text_or_empty(rhs.GetTitle()) + "')");
    check(text_or_empty(lhs.GetTypeName()) ==
              text_or_empty(rhs.GetTypeName()),
          prefix + "types differ ('" + text_or_empty(lhs.GetTypeName()) +
              "' versus '" + text_or_empty(rhs.GetTypeName()) + "')");
    check(lhs.GetLenStatic() == rhs.GetLenStatic(),
          prefix + "static lengths differ (" +
              std::to_string(lhs.GetLenStatic()) + " versus " +
              std::to_string(rhs.GetLenStatic()) + ")");
    check(lhs.GetLenType() == rhs.GetLenType(),
          prefix + "element byte sizes differ (" +
              std::to_string(lhs.GetLenType()) + " versus " +
              std::to_string(rhs.GetLenType()) + ")");
    check(lhs.GetOffset() == rhs.GetOffset(),
          prefix + "leaf offsets differ (" + std::to_string(lhs.GetOffset()) +
              " versus " + std::to_string(rhs.GetOffset()) + ")");
    check(leaf_count_name(lhs) == leaf_count_name(rhs),
          prefix + "variable-length count leaves differ ('" +
              leaf_count_name(lhs) + "' versus '" + leaf_count_name(rhs) +
              "')");
  }
  return equal;
}

std::map<std::string, TBranch*> branch_map(TTree& tree) {
  std::map<std::string, TBranch*> branches;
  TObjArray* list = tree.GetListOfBranches();
  if (list == nullptr) {
    return branches;
  }
  for (int index = 0; index < list->GetEntriesFast(); ++index) {
    auto* branch = dynamic_cast<TBranch*>(list->At(index));
    if (branch == nullptr) {
      throw std::runtime_error("tree '" + std::string(tree.GetName()) +
                               "' contains a non-TBranch object");
    }
    const std::string name = branch->GetName();
    if (!branches.emplace(name, branch).second) {
      throw std::runtime_error("tree '" + std::string(tree.GetName()) +
                               "' has duplicate branch name '" + name + "'");
    }
  }
  return branches;
}

// Compare the complete branch schema and return branches which are safe for a
// decoded-memory byte comparison.
std::vector<std::pair<TBranch*, TBranch*> > compare_tree_schema(
    TTree& candidate, TTree& reference, const std::string& display_name,
    ValidationState& state) {
  std::vector<std::pair<TBranch*, TBranch*> > fixed_primitive;
  if (text_or_empty(candidate.GetTitle()) !=
      text_or_empty(reference.GetTitle())) {
    state.mismatch(display_name + " tree titles differ ('" +
                   text_or_empty(candidate.GetTitle()) + "' versus '" +
                   text_or_empty(reference.GetTitle()) + "')");
  }

  const auto candidate_branches = branch_map(candidate);
  const auto reference_branches = branch_map(reference);
  if (candidate_branches.size() != reference_branches.size()) {
    state.mismatch(display_name + " branch counts differ (" +
                   std::to_string(candidate_branches.size()) + " versus " +
                   std::to_string(reference_branches.size()) + ")");
  }

  std::set<std::string> all_names;
  for (const auto& item : candidate_branches) {
    all_names.insert(item.first);
  }
  for (const auto& item : reference_branches) {
    all_names.insert(item.first);
  }

  for (const std::string& name : all_names) {
    const auto lhs = candidate_branches.find(name);
    const auto rhs = reference_branches.find(name);
    if (lhs == candidate_branches.end()) {
      state.mismatch(display_name + " is missing candidate branch '" + name +
                     "'");
      continue;
    }
    if (rhs == reference_branches.end()) {
      state.mismatch(display_name + " is missing reference branch '" + name +
                     "'");
      continue;
    }
    const bool schema_equal =
        compare_branch_schema(*lhs->second, *rhs->second, display_name, state);
    if (schema_equal && is_fixed_primitive_branch(*lhs->second) &&
        is_fixed_primitive_branch(*rhs->second)) {
      fixed_primitive.emplace_back(lhs->second, rhs->second);
    } else if (schema_equal) {
      std::cout << "INFO: " << display_name << "." << name
                << " is schema-checked but not byte-compared "
                   "(object or variable-length branch)\n";
    }
  }
  return fixed_primitive;
}

BranchStatistics compare_fixed_primitive_branch(
    TBranch& candidate, TBranch& reference, const std::string& tree_name,
    const Long64_t entries, ValidationState& state) {
  BranchStatistics statistics;
  statistics.tree_name = tree_name;
  statistics.branch_name = candidate.GetName();
  statistics.entries_checked = entries;

  const std::vector<TLeaf*> candidate_leaves = leaves_of(candidate);
  const std::vector<TLeaf*> reference_leaves = leaves_of(reference);
  for (Long64_t entry = 0; entry < entries; ++entry) {
    if (candidate.GetEntry(entry) < 0) {
      throw std::runtime_error("failed to read candidate " + tree_name + "." +
                               statistics.branch_name + " entry " +
                               std::to_string(entry));
    }
    if (reference.GetEntry(entry) < 0) {
      throw std::runtime_error("failed to read reference " + tree_name + "." +
                               statistics.branch_name + " entry " +
                               std::to_string(entry));
    }

    bool entry_mismatch = false;
    for (std::size_t leaf_index = 0U;
         leaf_index < candidate_leaves.size(); ++leaf_index) {
      TLeaf& lhs = *candidate_leaves[leaf_index];
      TLeaf& rhs = *reference_leaves[leaf_index];
      const std::size_t values =
          static_cast<std::size_t>(lhs.GetLenStatic());
      const std::size_t bytes =
          values * static_cast<std::size_t>(lhs.GetLenType());
      const void* candidate_data = lhs.GetValuePointer();
      const void* reference_data = rhs.GetValuePointer();
      if (candidate_data == nullptr || reference_data == nullptr) {
        throw std::runtime_error("null leaf buffer while reading " +
                                 tree_name + "." + statistics.branch_name);
      }

      update_fnv1a(statistics.candidate_hash, candidate_data, bytes);
      update_fnv1a(statistics.reference_hash, reference_data, bytes);
      statistics.values_checked += values;
      statistics.bytes_checked += bytes;

      if (std::memcmp(candidate_data, reference_data, bytes) != 0) {
        entry_mismatch = true;
        if (state.detailed_mismatches <
            kMaximumDetailedMismatches) {
          const auto* candidate_bytes =
              static_cast<const unsigned char*>(candidate_data);
          const auto* reference_bytes =
              static_cast<const unsigned char*>(reference_data);
          std::size_t first_byte = 0U;
          while (first_byte < bytes &&
                 candidate_bytes[first_byte] ==
                     reference_bytes[first_byte]) {
            ++first_byte;
          }
          state.data_mismatch(
              tree_name + "." + statistics.branch_name + " entry " +
              std::to_string(entry) + ", leaf '" +
              text_or_empty(lhs.GetName()) + "', first differing byte " +
              std::to_string(first_byte));
        } else {
          state.data_mismatch(std::string());
        }
      }
    }
    if (entry_mismatch) {
      ++statistics.mismatched_entries;
    }
  }
  return statistics;
}

void print_statistics(const std::vector<BranchStatistics>& statistics,
                      const std::string& heading) {
  std::cout << "\n" << heading << '\n';
  std::cout << std::left << std::setw(29) << "branch" << std::right
            << std::setw(12) << "entries" << std::setw(16) << "values"
            << std::setw(16) << "bytes" << std::setw(21) << "candidate hash"
            << std::setw(21) << "reference hash" << std::setw(12)
            << "bad rows" << '\n';
  std::cout << std::string(127U, '-') << '\n';
  for (const BranchStatistics& item : statistics) {
    std::cout << std::left
              << std::setw(29)
              << (item.tree_name + "." + item.branch_name)
              << std::right << std::setw(12) << item.entries_checked
              << std::setw(16) << item.values_checked << std::setw(16)
              << item.bytes_checked << std::setw(21)
              << hexadecimal_hash(item.candidate_hash) << std::setw(21)
              << hexadecimal_hash(item.reference_hash) << std::setw(12)
              << item.mismatched_entries << '\n';
  }
}

std::vector<BranchStatistics> compare_all_fixed_primitive_branches(
    TTree& candidate, TTree& reference, const std::string& display_name,
    ValidationState& state) {
  const auto comparable =
      compare_tree_schema(candidate, reference, display_name, state);
  if (candidate.GetEntries() != reference.GetEntries()) {
    state.mismatch(display_name + " entry counts differ (" +
                   std::to_string(candidate.GetEntries()) + " versus " +
                   std::to_string(reference.GetEntries()) + ")");
  }
  const Long64_t entries =
      std::min(candidate.GetEntries(), reference.GetEntries());
  std::vector<BranchStatistics> statistics;
  statistics.reserve(comparable.size());
  for (const auto& pair : comparable) {
    statistics.push_back(compare_fixed_primitive_branch(
        *pair.first, *pair.second, display_name, entries, state));
  }
  return statistics;
}

void compare_selected_reassociation_branches(
    TTree& candidate, TTree& reference, const std::string& display_name,
    ValidationState& state, std::vector<BranchStatistics>& statistics) {
  if (candidate.GetEntries() != reference.GetEntries()) {
    state.mismatch(display_name + " entry counts differ (" +
                   std::to_string(candidate.GetEntries()) + " versus " +
                   std::to_string(reference.GetEntries()) + ")");
  }
  const Long64_t entries =
      std::min(candidate.GetEntries(), reference.GetEntries());

  for (const std::string& name :
       std::vector<std::string>{"trigger_id", "source_entry"}) {
    TBranch* lhs = candidate.GetBranch(name.c_str());
    TBranch* rhs = reference.GetBranch(name.c_str());
    if (lhs == nullptr && rhs == nullptr) {
      std::cout << "INFO: neither " << display_name << " tree has branch '"
                << name << "'; comparison skipped\n";
      continue;
    }
    if (lhs == nullptr || rhs == nullptr) {
      state.mismatch(display_name + "." + name +
                     " exists in only one file");
      continue;
    }
    const bool schema_equal =
        compare_branch_schema(*lhs, *rhs, display_name, state);
    if (!schema_equal) {
      continue;
    }
    if (!is_fixed_primitive_branch(*lhs) ||
        !is_fixed_primitive_branch(*rhs)) {
      state.mismatch(display_name + "." + name +
                     " is not a fixed primitive branch");
      continue;
    }
    statistics.push_back(compare_fixed_primitive_branch(
        *lhs, *rhs, display_name, entries, state));
  }
}

}  // namespace aligned_event_tree_comparison

int compare_aligned_event_trees(
    const char* candidate_file, const char* reference_file,
    const char* event_tree_name = "events",
    const char* reassociation_tree_name = "reassociation") {
  using namespace aligned_event_tree_comparison;
  try {
    if (candidate_file == nullptr || reference_file == nullptr ||
        event_tree_name == nullptr || reassociation_tree_name == nullptr) {
      throw std::invalid_argument("file and tree names must not be null");
    }
    if (std::string(candidate_file) == std::string(reference_file)) {
      std::cout << "WARNING: candidate and reference paths are identical; "
                   "the comparison is valid but not independent\n";
    }

    ScopedRootErrorHandler error_handler;
    std::unique_ptr<TFile> candidate(TFile::Open(candidate_file, "READ"));
    std::unique_ptr<TFile> reference(TFile::Open(reference_file, "READ"));
    if (!candidate || candidate->IsZombie()) {
      throw std::runtime_error("cannot open candidate file: " +
                               std::string(candidate_file));
    }
    if (!reference || reference->IsZombie()) {
      throw std::runtime_error("cannot open reference file: " +
                               std::string(reference_file));
    }

    TTree* candidate_events = nullptr;
    TTree* reference_events = nullptr;
    candidate->GetObject(event_tree_name, candidate_events);
    reference->GetObject(event_tree_name, reference_events);
    if (candidate_events == nullptr) {
      throw std::runtime_error("candidate file has no tree '" +
                               std::string(event_tree_name) + "'");
    }
    if (reference_events == nullptr) {
      throw std::runtime_error("reference file has no tree '" +
                               std::string(event_tree_name) + "'");
    }
    candidate_events->SetBranchStatus("*", 1);
    reference_events->SetBranchStatus("*", 1);

    ValidationState state;
    std::cout << "Candidate: " << candidate_file << '\n'
              << "Reference: " << reference_file << '\n'
              << "Event tree: " << event_tree_name << '\n';
    const std::vector<BranchStatistics> event_statistics =
        compare_all_fixed_primitive_branches(
            *candidate_events, *reference_events, event_tree_name, state);
    print_statistics(event_statistics,
                     "Fixed primitive event-branch comparison");

    TTree* candidate_reassociation = nullptr;
    TTree* reference_reassociation = nullptr;
    candidate->GetObject(reassociation_tree_name, candidate_reassociation);
    reference->GetObject(reassociation_tree_name, reference_reassociation);
    std::vector<BranchStatistics> reassociation_statistics;
    if (candidate_reassociation == nullptr &&
        reference_reassociation == nullptr) {
      std::cout << "\nINFO: neither file contains tree '"
                << reassociation_tree_name
                << "'; provenance comparison skipped\n";
    } else if (candidate_reassociation == nullptr ||
               reference_reassociation == nullptr) {
      state.mismatch("reassociation tree '" +
                     std::string(reassociation_tree_name) +
                     "' exists in only one file");
    } else {
      candidate_reassociation->SetBranchStatus("*", 1);
      reference_reassociation->SetBranchStatus("*", 1);
      if (candidate_reassociation->GetEntries() !=
          candidate_events->GetEntries()) {
        state.mismatch("candidate reassociation/event entry counts differ (" +
                       std::to_string(
                           candidate_reassociation->GetEntries()) +
                       " versus " +
                       std::to_string(candidate_events->GetEntries()) + ")");
      }
      if (reference_reassociation->GetEntries() !=
          reference_events->GetEntries()) {
        state.mismatch("reference reassociation/event entry counts differ (" +
                       std::to_string(
                           reference_reassociation->GetEntries()) +
                       " versus " +
                       std::to_string(reference_events->GetEntries()) + ")");
      }
      compare_selected_reassociation_branches(
          *candidate_reassociation, *reference_reassociation,
          reassociation_tree_name, state, reassociation_statistics);
      print_statistics(reassociation_statistics,
                       "Reassociation provenance comparison");
    }

    std::uint64_t total_values = 0U;
    std::uint64_t total_bytes = 0U;
    Long64_t total_bad_rows = 0;
    for (const BranchStatistics& item : event_statistics) {
      total_values += item.values_checked;
      total_bytes += item.bytes_checked;
      total_bad_rows += item.mismatched_entries;
    }
    for (const BranchStatistics& item : reassociation_statistics) {
      total_values += item.values_checked;
      total_bytes += item.bytes_checked;
      total_bad_rows += item.mismatched_entries;
    }

    std::cout << "\nValidation summary\n"
              << "  fixed primitive values checked: " << total_values << '\n'
              << "  decoded bytes checked:          " << total_bytes << '\n'
              << "  mismatched branch entries:      " << total_bad_rows
              << '\n'
              << "  result: "
              << (state.equal ? "IDENTICAL" : "DIFFERENT") << '\n';
    return state.equal ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 2;
  }
}
