# Input data and detector mapping

## Event tree

The December files contain an event `TTree` named `events`.  The campaign
applications expect 20 time samples per channel and 576 hardware-channel slots
(four FPGA blocks of 144 channels).  Only 400 slots are mapped to the 25
crystals; the detector mapping, not CSV row order, identifies those channels.

The original tree contains the following fixed primitive branches:

| Branch | Logical shape | Meaning |
| --- | --- | --- |
| `event_number` | scalar | Source-row event counter. Rewritten sequentially after alignment. |
| `timestamps` | `[n_fpga]` | FPGA hardware timestamp used to associate fragments. |
| `num_samples` | scalar | Number of valid waveform samples; nominally 20. |
| `adc` | `[n_channel][20]` | 10-bit sampled ADC waveform. |
| `toa` | `[n_channel][20]` | Time-of-arrival word; zero means absent. |
| `tot` | `[n_channel][20]` | Time-over-threshold word; zero means absent. |
| `hamming` | `[n_channel][20]` | Link/error diagnostic used by quality selection. |
| `hit_crystal` | `[n_channel]` | Acquisition-side crystal label. The external mapping remains authoritative. |
| `hit_sipm_16i` | `[n_channel]` | Acquisition-side SiPM label. |
| `good_channel_16i` | `[n_channel]` | Acquisition channel-quality flag. |
| `hit_max` | `[n_channel]` | Online maximum diagnostic. |
| `hit_pedestal` | `[n_channel]` | Online pedestal diagnostic. |

The campaign-native compiled realigner validates this exact schema.  The
standalone macro in `tools/fpga_alignment/` discovers fixed branches at run
time and can preserve additional branches.  Object or variable-size branches
cannot be generically split by FPGA and are therefore copied from the reference
fragment; review its printed branch policy before physics use.

## Fragment misalignment

One source row is not necessarily one physical detector event.  Each FPGA
fragment carries its own timestamp, and fragments belonging to a common
trigger can appear at different source entries.  Physics analysis must use an
aligned file or perform the equivalent timestamp association explicitly.

The realigner:

1. infers the timestamp cadence;
2. normalizes each FPGA timestamp stream to a common verified base;
3. rejects duplicate/ambiguous normalized trigger IDs;
4. takes the unique intersection across all FPGA streams;
5. copies the corresponding FPGA/channel slice from each source entry;
6. writes provenance connecting every output event to its source fragments.

For the established Run 411 input, 84,078 source rows produce 83,960 complete
aligned events; 118 rows lack a complete unique four-FPGA match.  The inferred
timestamp cadence is 20.

## Detector map

`eeemcal_desy_dec2025_mapping.csv` has columns:

| Column | Meaning |
| --- | --- |
| `FPGA` | FPGA identifier in the acquisition mapping. |
| `ASIC` | ASIC identifier within the FPGA. |
| `Connector` | Connector/half-ASIC grouping. |
| `Crystal` | Physical crystal number, 0--24. |
| `SiPM` | SiPM number within a crystal, 0--15. |
| `Channel` | Sparse hardware-array index used to address waveform branches. |

`Channel` is not contiguous in physical crystal order.  Never replace the map
with `row_number`, `16*crystal+sipm`, or `hit_crystal` without a dedicated
validation.

## ADC and ToT interpretation

- ADC saturation is code 1023.
- A channel's pedestal is calculated from the leading pulse-free samples,
  samples 0--2 in the frozen reconstruction.
- A non-zero ToT usually occurs in one of the 20 sample slots.  Its slot is a
  timing diagnostic; the word itself is the ToT measurement.
- Exactly one non-zero ToT word supersedes ADC for that channel.  The ADC is
  disrupted by the ToT circuitry and must not be combined with it.
- More than one non-zero ToT word is treated as ambiguous and rejected.
- ToT code 4088 is the observed censored upper code.  It is retained by some
  inclusive diagnostics but rejected by the final strict high-energy sample.

## Run manifests

The CSV files under `config/` are small analysis inputs:

- `calibration_runs.csv`: 25 centered 1 GeV runs for relative ADC gain matching;
- `phase_scan_runs.csv`: phase-zero run for each 16-run fine-phase scan;
- `adc_linearity_runs.csv`: centered 1.0--1.8 GeV channel-linearity scans;
- `high_energy_runs.csv`: high-statistics 2, 3, 4, and 5 GeV runs;
- `high_energy_dense_regularized_evaluation.csv`: dense ToT calibration and
  independent small-collimator evaluation runs;
- `final_fixed_runs_316_412_997_998.csv`: later validation runs reconstructed
  with the frozen calibration.

The manifests contain run identifiers and analysis roles only; they are
versioned so that reconstruction inputs are explicit and reproducible.
