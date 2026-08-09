#include "timestamp_reassociation.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using timestamp_reassociation::SourceProvenance;
using timestamp_reassociation::Timestamp;
using timestamp_reassociation::TimestampStream;
using timestamp_reassociation::TimestampStreams;

template <typename Exception, typename Callable>
bool rejects(Callable callable) {
  try {
    callable();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

Timestamp timestamp_for_id(const Timestamp base, const std::int64_t trigger,
                           const Timestamp cadence) {
  const std::int64_t modulus =
      static_cast<std::int64_t>(
          std::numeric_limits<std::uint32_t>::max()) +
      1LL;
  std::int64_t value = static_cast<std::int64_t>(base) +
                       trigger * static_cast<std::int64_t>(cadence);
  value %= modulus;
  if (value < 0) {
    value += modulus;
  }
  return static_cast<Timestamp>(value);
}

TimestampStream make_stream(const Timestamp base, const Timestamp cadence,
                            const std::vector<int>& trigger_order) {
  TimestampStream result;
  result.reserve(trigger_order.size());
  for (std::size_t entry = 0U; entry < trigger_order.size(); ++entry) {
    const int trigger = trigger_order[entry];
    SourceProvenance observation;
    observation.timestamp = timestamp_for_id(base, trigger, cadence);
    observation.source_entry = static_cast<std::int64_t>(entry);
    observation.event_number = static_cast<std::uint32_t>(1000U + entry);
    result.push_back(observation);
  }
  return result;
}

}  // namespace

int main() {
  using namespace timestamp_reassociation;

  assert(signed_modular_delta(120U, 100U) == 20);
  assert(signed_modular_delta(100U, 120U) == -20);
  const Timestamp near_wrap =
      std::numeric_limits<Timestamp>::max() - 9U;
  assert(timestamp_for_id(near_wrap, 1, 20U) == 10U);
  assert(signed_modular_delta(10U, near_wrap) == 20);
  assert(signed_modular_delta(near_wrap, 10U) == -20);

  constexpr Timestamp cadence = 20U;
  const std::array<Timestamp, kStreamCount> bases = {{101U, 65U, 53U, 97U}};
  TimestampStreams streams;
  streams[0] = make_stream(bases[0], cadence, {0, 1, 2, 3, 4, 5});
  streams[1] = make_stream(bases[1], cadence, {0, 2, 1, 3, 5, 4});
  streams[2] = make_stream(bases[2], cadence, {0, 2, 3, 1, 5, 4});
  streams[3] = make_stream(bases[3], cadence, {0, 1, 2, 3, 4, 5});

  assert(infer_cadence(streams) == cadence);
  for (std::size_t stream = 0U; stream < kStreamCount; ++stream) {
    const auto validation =
        validate_stream_base_phase(streams[stream], bases[stream], cadence);
    assert(validation.base == bases[stream]);
    assert(validation.phase == bases[stream] % cadence);
    assert(validation.cadence == cadence);
    assert(validation.observations == 6U);
    assert(validation.minimum_trigger_id == 0);
    assert(validation.maximum_trigger_id == 5);
  }

  const TriggerIndices indices =
      index_unique_trigger_ids(streams, bases, cadence);
  const auto matches = intersect_unique_trigger_ids(indices);
  assert(matches.size() == 6U);
  validate_no_source_reuse(matches);
  for (std::size_t index = 0U; index < matches.size(); ++index) {
    assert(matches[index].trigger_id == static_cast<TriggerId>(index));
    for (std::size_t stream = 0U; stream < kStreamCount; ++stream) {
      assert(normalized_trigger_id(matches[index].source[stream].timestamp,
                                   bases[stream], cadence) ==
             static_cast<TriggerId>(index));
    }
  }
  assert(matches.front().originally_same_entry());
  assert(!matches[1].originally_same_entry());

  TimestampStreams missing = streams;
  missing[2].erase(missing[2].begin() + 2);
  const auto missing_matches = intersect_unique_trigger_ids(
      index_unique_trigger_ids(missing, bases, cadence));
  assert(missing_matches.size() == 5U);
  for (const auto& match : missing_matches) {
    assert(match.trigger_id != 3);
  }

  TimestampStreams duplicate = streams;
  SourceProvenance repeated = duplicate[1][1];
  repeated.source_entry = 20;
  repeated.event_number = 2020U;
  duplicate[1].push_back(repeated);
  const TriggerIndices duplicate_indices =
      index_unique_trigger_ids(duplicate, bases, cadence);
  assert(duplicate_indices[1].ambiguous.size() == 1U);
  assert(duplicate_indices[1].ambiguous.at(2).size() == 2U);
  assert(duplicate_indices[1].unique.count(2) == 0U);
  const auto duplicate_matches =
      intersect_unique_trigger_ids(duplicate_indices);
  assert(duplicate_matches.size() == 5U);

  TimestampStream invalid_phase = streams[0];
  ++invalid_phase[3].timestamp;
  assert(rejects<std::invalid_argument>([&] {
    validate_stream_base_phase(invalid_phase, bases[0], cadence);
  }));
  assert(rejects<std::invalid_argument>([&] {
    normalized_trigger_id(102U, bases[0], cadence);
  }));
  assert(rejects<std::invalid_argument>([&] {
    normalized_trigger_id(101U, bases[0], 0U);
  }));

  TimestampStream reused_entry = streams[0];
  reused_entry[1].source_entry = reused_entry[0].source_entry;
  assert(rejects<std::invalid_argument>([&] {
    index_unique_trigger_ids(reused_entry, bases[0], cadence);
  }));

  TimestampStreams wrapped;
  const std::array<Timestamp, kStreamCount> wrapped_bases =
      {{near_wrap, near_wrap - 4U, near_wrap - 8U, near_wrap - 12U}};
  for (std::size_t stream = 0U; stream < kStreamCount; ++stream) {
    wrapped[stream] =
        make_stream(wrapped_bases[stream], cadence, {0, 1, 3, 2});
  }
  assert(infer_cadence(wrapped) == cadence);
  const auto wrapped_matches = intersect_unique_trigger_ids(
      index_unique_trigger_ids(wrapped, wrapped_bases, cadence));
  assert(wrapped_matches.size() == 4U);
  assert(wrapped_matches[3].trigger_id == 3);

  TimestampStream negative_ids = make_stream(500U, cadence, {-1, 0, 1});
  const auto negative_validation =
      validate_stream_base_phase(negative_ids, 500U, cadence);
  assert(negative_validation.minimum_trigger_id == -1);
  assert(negative_validation.maximum_trigger_id == 1);

  TimestampStreams insufficient;
  for (std::size_t stream = 0U; stream < kStreamCount; ++stream) {
    insufficient[stream] = make_stream(100U, cadence, {0});
  }
  assert(rejects<std::invalid_argument>([&] {
    infer_cadence(insufficient);
  }));
  assert(rejects<std::invalid_argument>([] {
    validate_stream_base_phase(TimestampStream{}, 0U, 20U);
  }));

  TriggerIndices mismatched_cadence = indices;
  mismatched_cadence[3].cadence = 40U;
  assert(rejects<std::invalid_argument>([&] {
    intersect_unique_trigger_ids(mismatched_cadence);
  }));

  std::vector<MatchedTrigger> reused_matches = matches;
  reused_matches[1].source[2].source_entry =
      reused_matches[0].source[2].source_entry;
  assert(rejects<std::logic_error>([&] {
    validate_no_source_reuse(reused_matches);
  }));

  std::cout << "timestamp reassociation unit tests passed\n";
  return 0;
}
