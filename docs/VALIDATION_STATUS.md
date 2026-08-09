# Validation status

The validation snapshot below was completed on 8 August 2026.  Event files and
generated regression products remain external to the repository.

## Data-independent gate

Command:

```bash
make ROOT_CONFIG=/opt/root/bin/root-config test-all
```

Result: passed with ROOT 6.22/01 and g++ 11.4.  The gate:

- compiled every command-line application, including the Run-997 and
  common-mode study programs;
- passed all 17 C++ numerical/payload tests;
- passed five Python pedestal/common-mode unit tests;
- started every shipped Python analysis CLI with `--help`;
- loaded all ten ROOT analysis macros and both standalone alignment macros.

The workstation's ambient SciPy 1.8 installation warns about its separately
installed NumPy 1.26.  This did not fail a test, but it is not advertised as a
supported package pair; install `requirements.txt` in a clean virtual
environment as documented.

## Run 411 alignment equivalence

The schema-discovering standalone aligner output was compared event by event
with the established campaign-aligned Run 411 file:

- 83,960 aligned events in both files;
- 4,111,605,160 fixed primitive values checked;
- 16,303,016,960 decoded bytes compared;
- all 12 event branches plus `trigger_id` and four-source-entry provenance;
- zero mismatched branch entries: **IDENTICAL**.

The comparison is content-based; different ROOT container sizes/metadata are
not treated as a physics mismatch.

## Frozen high-energy reproduction

`run_cluster_response_v2_reproduction_check.sh` rebuilt the frozen
cluster-response calibration and summary plots from the locally available
hybrid ROOT intermediate in an isolated temporary directory.  All 15
deterministic CSV/PNG products matched the established analysis byte for byte.

ROOT 6.22 emitted its known `TList::Clear` ownership warnings while closing
some historical canvases.  The process exited successfully and every exact
product comparison passed.  PDF/ROOT bytes are intentionally excluded because
serialization metadata can change; their deterministic CSV/PNG content is
covered.

## Static repository check

Run before committing or tagging a version:

```bash
python3 scripts/check_release.py
```

It validates schemas and checksums, parses every Python and shell file, and
rejects raw or generated binaries, symlinks, personal paths, campaign-external
input markers, generated document sources, and editor artifacts.
