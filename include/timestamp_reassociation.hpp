/*
 * Baseline, header-only timestamp reassociation model for four FPGA streams.
 * It handles uint32 wraparound, infers a common cadence by GCD, normalizes each
 * stream on caller-validated physical bases, quarantines duplicate trigger IDs,
 * and intersects only unambiguous IDs while preserving source provenance and
 * forbidding fragment reuse.  Inputs are timestamp/provenance streams; outputs
 * are validated trigger indices and ordered four-way matches.
 * Build/run via consumers: `make build/audit_timestamps build/realign_fpga_root`;
 * `./build/audit_timestamps --help` or `./build/realign_fpga_root --help`.
 */
#ifndef EEE_MCAL_TIMESTAMP_REASSOCIATION_HPP
#define EEE_MCAL_TIMESTAMP_REASSOCIATION_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace timestamp_reassociation {

constexpr std::size_t kStreamCount = 4U;

using Timestamp = std::uint32_t;
using TriggerId = std::int64_t;
using SourceEntry = std::int64_t;

struct SourceProvenance {
  Timestamp timestamp = 0U;
  SourceEntry source_entry = -1;
  std::uint32_t event_number = 0U;
};

using TimestampStream = std::vector<SourceProvenance>;
using TimestampStreams = std::array<TimestampStream, kStreamCount>;

// Return (value - reference) on the signed representation of the uint32_t
// timestamp ring. A run must span less than half of that ring for the result
// to identify a unique direction.
inline std::int64_t signed_modular_delta(const Timestamp value,
                                         const Timestamp reference) {
  const std::uint32_t difference = value - reference;
  if (difference <=
      static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
    return static_cast<std::int64_t>(difference);
  }
  return static_cast<std::int64_t>(difference) -
         (static_cast<std::int64_t>(
              std::numeric_limits<std::uint32_t>::max()) +
          1LL);
}

inline std::uint64_t positive_magnitude(const std::int64_t value) {
  return value < 0 ? static_cast<std::uint64_t>(-value)
                   : static_cast<std::uint64_t>(value);
}

inline std::uint64_t greatest_common_divisor(std::uint64_t lhs,
                                             std::uint64_t rhs) {
  while (rhs != 0U) {
    const std::uint64_t remainder = lhs % rhs;
    lhs = rhs;
    rhs = remainder;
  }
  return lhs;
}

// Infer the timestamp cadence from source-order differences. Reordering and
// dropped triggers are harmless when every timestamp belongs to the same
// cadence lattice: their differences remain integer multiples of the cadence.
inline Timestamp infer_cadence(const TimestampStreams& streams) {
  std::uint64_t cadence = 0U;
  for (const auto& stream : streams) {
    for (std::size_t index = 1U; index < stream.size(); ++index) {
      const std::uint64_t difference = positive_magnitude(
          signed_modular_delta(stream[index].timestamp,
                               stream[index - 1U].timestamp));
      if (difference != 0U) {
        cadence = greatest_common_divisor(cadence, difference);
      }
    }
  }
  if (cadence == 0U ||
      cadence > std::numeric_limits<Timestamp>::max()) {
    throw std::invalid_argument(
        "cannot infer a non-zero uint32 timestamp cadence");
  }
  return static_cast<Timestamp>(cadence);
}

inline TriggerId normalized_trigger_id(const Timestamp timestamp,
                                       const Timestamp base,
                                       const Timestamp cadence) {
  if (cadence == 0U) {
    throw std::invalid_argument("timestamp cadence must be positive");
  }
  const std::int64_t delta = signed_modular_delta(timestamp, base);
  if (delta % static_cast<std::int64_t>(cadence) != 0) {
    throw std::invalid_argument(
        "timestamp does not lie on the requested base/cadence lattice");
  }
  return delta / static_cast<std::int64_t>(cadence);
}

struct StreamBasePhase {
  Timestamp base = 0U;
  Timestamp phase = 0U;
  Timestamp cadence = 0U;
  TriggerId minimum_trigger_id = 0;
  TriggerId maximum_trigger_id = 0;
  std::size_t observations = 0U;
};

// The caller supplies a base timestamp already verified to represent the same
// physical trigger in every stream. This function deliberately validates that
// choice; it does not infer it from potentially shuffled same-entry pairs.
inline StreamBasePhase validate_stream_base_phase(
    const TimestampStream& stream, const Timestamp base,
    const Timestamp cadence) {
  if (stream.empty()) {
    throw std::invalid_argument("timestamp stream must not be empty");
  }
  if (cadence == 0U) {
    throw std::invalid_argument("timestamp cadence must be positive");
  }

  StreamBasePhase result;
  result.base = base;
  result.phase = base % cadence;
  result.cadence = cadence;
  result.observations = stream.size();
  result.minimum_trigger_id = std::numeric_limits<TriggerId>::max();
  result.maximum_trigger_id = std::numeric_limits<TriggerId>::min();

  std::set<SourceEntry> source_entries;
  for (const auto& observation : stream) {
    if (observation.source_entry < 0) {
      throw std::invalid_argument(
          "timestamp source entries must be non-negative");
    }
    if (!source_entries.insert(observation.source_entry).second) {
      throw std::invalid_argument(
          "a timestamp stream contains a reused source entry");
    }
    const TriggerId trigger =
        normalized_trigger_id(observation.timestamp, base, cadence);
    result.minimum_trigger_id =
        std::min(result.minimum_trigger_id, trigger);
    result.maximum_trigger_id =
        std::max(result.maximum_trigger_id, trigger);
  }
  return result;
}

struct TriggerIndex {
  Timestamp base = 0U;
  Timestamp cadence = 0U;
  std::size_t observation_count = 0U;
  std::map<TriggerId, SourceProvenance> unique;
  std::map<TriggerId, std::vector<SourceProvenance>> ambiguous;
};

// Duplicate normalized IDs are kept as explicit ambiguities and removed from
// the unique index. They must never be resolved silently by source order.
inline TriggerIndex index_unique_trigger_ids(const TimestampStream& stream,
                                             const Timestamp base,
                                             const Timestamp cadence) {
  validate_stream_base_phase(stream, base, cadence);
  TriggerIndex result;
  result.base = base;
  result.cadence = cadence;
  result.observation_count = stream.size();

  for (const auto& observation : stream) {
    const TriggerId trigger =
        normalized_trigger_id(observation.timestamp, base, cadence);
    const auto ambiguous = result.ambiguous.find(trigger);
    if (ambiguous != result.ambiguous.end()) {
      ambiguous->second.push_back(observation);
      continue;
    }
    const auto inserted = result.unique.emplace(trigger, observation);
    if (!inserted.second) {
      std::vector<SourceProvenance> duplicates;
      duplicates.push_back(inserted.first->second);
      duplicates.push_back(observation);
      result.unique.erase(inserted.first);
      result.ambiguous.emplace(trigger, std::move(duplicates));
    }
  }
  return result;
}

using TriggerIndices = std::array<TriggerIndex, kStreamCount>;

inline TriggerIndices index_unique_trigger_ids(
    const TimestampStreams& streams,
    const std::array<Timestamp, kStreamCount>& bases,
    const Timestamp cadence) {
  TriggerIndices result;
  for (std::size_t stream = 0U; stream < kStreamCount; ++stream) {
    result[stream] =
        index_unique_trigger_ids(streams[stream], bases[stream], cadence);
  }
  return result;
}

struct MatchedTrigger {
  TriggerId trigger_id = 0;
  std::array<SourceProvenance, kStreamCount> source{};

  bool originally_same_entry() const {
    const SourceEntry first = source.front().source_entry;
    return std::all_of(source.begin(), source.end(),
                       [first](const SourceProvenance& item) {
                         return item.source_entry == first;
                       });
  }
};

inline void validate_no_source_reuse(
    const std::vector<MatchedTrigger>& matches) {
  std::array<std::set<SourceEntry>, kStreamCount> used;
  for (const auto& match : matches) {
    for (std::size_t stream = 0U; stream < kStreamCount; ++stream) {
      const SourceEntry entry = match.source[stream].source_entry;
      if (entry < 0) {
        throw std::invalid_argument(
            "matched timestamp source entries must be non-negative");
      }
      if (!used[stream].insert(entry).second) {
        throw std::logic_error(
            "timestamp reassociation attempted to reuse a source fragment");
      }
    }
  }
}

// Intersect only unambiguous normalized IDs. Every output row retains the
// exact source entry, event number, and raw timestamp for all four streams.
inline std::vector<MatchedTrigger> intersect_unique_trigger_ids(
    const TriggerIndices& indices) {
  const Timestamp cadence = indices.front().cadence;
  if (cadence == 0U) {
    throw std::invalid_argument("trigger indices require a positive cadence");
  }
  for (const auto& index : indices) {
    if (index.cadence != cadence) {
      throw std::invalid_argument(
          "all trigger indices must use the same cadence");
    }
  }

  std::size_t smallest_stream = 0U;
  for (std::size_t stream = 1U; stream < kStreamCount; ++stream) {
    if (indices[stream].unique.size() <
        indices[smallest_stream].unique.size()) {
      smallest_stream = stream;
    }
  }

  std::vector<MatchedTrigger> result;
  result.reserve(indices[smallest_stream].unique.size());
  for (const auto& candidate : indices[smallest_stream].unique) {
    MatchedTrigger match;
    match.trigger_id = candidate.first;
    bool complete = true;
    for (std::size_t stream = 0U; stream < kStreamCount; ++stream) {
      const auto found = indices[stream].unique.find(candidate.first);
      if (found == indices[stream].unique.end()) {
        complete = false;
        break;
      }
      match.source[stream] = found->second;
    }
    if (complete) {
      result.push_back(match);
    }
  }
  std::sort(result.begin(), result.end(),
            [](const MatchedTrigger& lhs, const MatchedTrigger& rhs) {
              return lhs.trigger_id < rhs.trigger_id;
            });
  validate_no_source_reuse(result);
  return result;
}

}  // namespace timestamp_reassociation

#endif
