# Repository scope

This repository contains the reconstruction software, run configuration, and
compact calibration interfaces for the December 2025 DESY beam test of the
EEE-mCal prototype.

## Included capabilities

- schema-aware FPGA event alignment;
- ADC gain matching, fit-quality tracking, and integration-window scans;
- aligned Run 411 reconstruction and cluster studies;
- dense central-crystal ToT calibration, strict event selection, and the
  cluster-response correction;
- ADC-linearity, phase-scan/template, ToA, pedestal/common-noise, outer-cluster,
  and electronics dynamic-range studies;
- detector mapping, run manifests, and compact reference calibration tables;
- source-level tests and event-level regression procedures.

Baseline reconstruction programs and exploratory studies are labelled
separately in file headers and [PROGRAMS.md](PROGRAMS.md).  Historical methods
are retained when they are needed to reproduce a documented comparison, but
they are not selected silently by the nominal workflow.

## Data and generated products

Raw and aligned ROOT event files are not versioned with the software.  Obtain
the data through the collaboration's data-access mechanism and set `DATA_ROOT`
as described in the top-level README.  Generated plots, ROOT files, and
event-level tables are written beneath `outputs/` and are also not versioned.

The CSV files under `reference/calibration/` are compact derived interfaces,
not event data.  They record the exact channel masks, integration windows, and
response functions needed to audit or reuse the nominal reconstruction.

## Frozen-source provenance

The high-energy reconstruction and cluster-response builder in this repository
match the implementations used to produce the frozen December analysis
products.  Documentation headers and support for the schema-discovering
aligner's equivalent metadata-tree name do not alter their numerical logic.
The event-level reproduction procedure pins the relevant source and input
hashes and compares 15 deterministic CSV/PNG products exactly; see
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).
