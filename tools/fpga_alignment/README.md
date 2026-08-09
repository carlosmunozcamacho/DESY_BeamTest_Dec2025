# Standalone FPGA timestamp alignment

`align_fpga_events.C` rebuilds complete detector events from FPGA fragments
that were written into different source entries. It matches fragments by the
normalized hardware timestamp, drops incomplete or ambiguous matches, and
writes a new ROOT file whose event tree has the same branch schema as the
input.

The macro is intentionally standalone: copy this directory to another
analysis area and run it with ROOT. It does not depend on the DESY analysis
code elsewhere in this repository.

## Prerequisites

- ROOT with C++11 support. The regression test in this repository uses
  ROOT 6.22/01.
- An event `TTree` named `events` by default.
- A fixed-size unsigned timestamp array named `timestamps`. Its length defines
  the number of FPGAs.
- A fixed-size channel array named `adc`. Its leading dimension defines the
  total number of hardware channels and must be divisible by the FPGA count.
- Enough free disk space for an output file comparable in size to the input.

The input and output paths must be different. Existing output files are not
replaced unless overwrite mode is explicitly requested.

## Running the macro

From the directory containing this README, the simplest interpreted call is:

```bash
root -l -b -q \
  'align_fpga_events.C("misaligned.root","aligned.root")'
```

If ROOT's ACLiC compiler is configured, append `+` to compile the macro. The
first invocation builds a small shared library; subsequent calls reuse it:

```bash
root -l -b -q \
  'align_fpga_events.C+("misaligned.root","aligned.root")'
```

The interpreted and compiled calls execute the same code. Use the interpreted
form if ACLiC reports a compiler/standard-library mismatch; this repository's
older ROOT 6.22/01 installation has that local build-environment limitation.

The full public entry point is:

```cpp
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
    Double_t minimum_pairwise_overlap = 0.95);
```

The parameters are:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `input_file` | required | Misaligned input ROOT file. |
| `output_file` | required | New aligned ROOT file; it must differ from the input path. |
| `tree_name` | `"events"` | Event tree to align. |
| `timestamp_branch` | `"timestamps"` | Fixed `UInt_t` array used to infer the FPGA count and match fragments. |
| `event_number_branch` | `"event_number"` | Scalar integer branch rewritten in aligned-output order. |
| `channel_anchor_branch` | `"adc"` | Fixed primitive array whose leading extent defines the total hardware-channel count; pass an empty string to disable automatic channel-indexed classification. |
| `reference_fpga` | `-1` | FPGA supplying reference-only data and displacement zero; `-1` selects `N_FPGA/2`. |
| `max_input_entries` | `-1` | Maximum input rows to inspect; `-1` processes the full tree. |
| `overwrite` | `kFALSE` | Set `kTRUE` only to intentionally replace an existing output. |
| `force_per_fpga` | `""` | Comma-separated fixed primitive branches to divide into equal FPGA blocks. |
| `force_per_channel` | `""` | Comma-separated fixed primitive branches to divide into equal channel/FPGA blocks. |
| `force_reference` | `""` | Comma-separated branches to copy from the reference fragment without an equality check. |
| `cadence_override` | `0` | Timestamp cadence; zero means infer it from the data. |
| `minimum_coherent_prefix` | `5` | Required number of initially coherent same-row events establishing a common physical timestamp base. |
| `minimum_pairwise_overlap` | `0.95` | Minimum zero-shift unique-trigger overlap for every FPGA relative to the reference. |

The three override lists must be mutually disjoint. The reference FPGA affects
only reference-copy branches and reported source-entry displacements; it does
not change the all-FPGA trigger intersection. The function returns zero after
a successful write and one after reporting an exception.

For example, this replaces an existing output and forces an extra
channel-indexed branch called `baseline`:

```bash
root -l -b -q \
  'align_fpga_events.C("misaligned.root","aligned.root","events","timestamps","event_number","adc",-1,-1,true,"","baseline","")'
```

## How branches are handled

The macro discovers the event-tree schema at run time and prints the policy
assigned to every branch:

- `event_number` is rewritten as a sequential aligned-event number.
- Arrays whose leading dimension is the FPGA count are treated as
  FPGA-indexed. Block `f` is taken from the source entry matched to FPGA `f`.
- Arrays whose leading dimension is the inferred hardware-channel count are
  treated as channel-indexed. The contiguous channel slice belonging to FPGA
  `f` is taken from that FPGA's matched source entry.
- Scalars and other fixed primitive arrays are treated as global event data.
  Their values must agree between all matched fragments; a candidate with a
  mismatch is dropped and counted by branch.
- Object, multi-leaf, and variable-size branches are copied unchanged from
  the matched reference-FPGA row.

This automatically covers the ADC, ToA, ToT, quality, detector-mapping, and
other fixed primitive arrays used in the DESY files, including additional
branches with the same dimensional conventions. The output event tree is
created with `CloneTree(0)`, preserving branch names, order, primitive types,
dimensions, titles, and basket settings.

There is an unavoidable genericity limit: a ROOT schema does not record which
elements of an arbitrary object belong to which FPGA. Variable-length arrays,
multi-leaf structure branches, `TBranchElement` objects, and STL containers
therefore cannot be generically split. They are retained, but copied from the
reference fragment and clearly recorded as `reference_copy` in the branch
policy. Review that policy before using such a branch in physics analysis; add
an experiment-specific conversion or alignment rule if its contents are
actually FPGA-partitioned.

## Matching safeguards and output provenance

The timestamp cadence is inferred from the streams. Timestamps are normalized
relative to a verified common initial state, duplicate normalized IDs are
marked ambiguous, and only IDs present uniquely in every FPGA are retained.
The macro also checks the initial coherent prefix, timestamp-set overlap, and
that no source fragment is reused.

In addition to the aligned `events` tree, the output contains:

- `reassociation`: one row per aligned event, including normalized trigger ID,
  source entry, source event number, raw timestamp, displacement, and whether
  the fragments originally occupied the same source entry.
- `alignment_metadata`: one-row alignment accounting and timestamp diagnostics,
  including FPGA count, cadence, bases, retained and dropped rows, ambiguity
  counts, and displacement ranges.
- `alignment_branch_policy`: the inferred or forced handling of every input
  branch, including the reason, leading extent, element count, and byte count.
- `alignment_global_mismatches`: named metadata with mismatch counts for
  checked global fixed primitive branches.
- Named metadata recording the input path and the rewritten
  `event_number` and alignment semantics.

These records should be retained with the aligned event tree. They make every
output event traceable to the exact fragments in the raw file.

The latest cycle of every other top-level input object is also copied to the
output. Auxiliary trees are copied unchanged; only the selected event tree is
timestamp-aligned.

## Run 411 regression

The established December 2025 Run 411 alignment is:

```bash
mkdir -p test_output

root -l -b -q \
  'align_fpga_events.C("../../data/raw/Run411.root","test_output/Run411_aligned_generic.root")'
```

The expected accounting is 84,078 input rows, 83,960 aligned rows, 118 rows
without a complete unique four-FPGA match, zero global-primitive mismatch
drops, and a timestamp cadence of 20.

Compare the complete candidate event payload and provenance against the
established file with:

```bash
root -l -b -q \
  'compare_aligned_event_trees.C("test_output/Run411_aligned_generic.root","reference/Run411_aligned.root")'
```

The checker compares the event-tree schema, every fixed primitive branch in
all entries, and the `trigger_id` and `source_entry` provenance. It prints an
explicit equality or mismatch summary.
