# Frozen calibration interfaces

These files are compact derived products from the December 2025 analysis.  They
are versioned with the software so users can audit the exact
channel masks, integration-window metadata, and final response functions
without committing raw or aligned event files.

| Directory | Provenance | Intended use |
| --- | --- | --- |
| `calibration/adc/` | Centered 1 GeV crystal scans, central `[5,14]`, pedestal samples 0--2 | Relative ADC coefficients and fit quality. |
| `calibration/neighbor/` | Run 411/430 neighbour scan with independent calibration of each candidate window | Frozen valid-channel policy and selected `[6,9]` neighbour coefficients. |
| `calibration/tot/` | Dense 1.2--5.4 GeV calibration scan | Smooth channel ToT nodes and response closure. |
| `calibration/cluster_response/` | Strict training sample after dense channel calibration | Final cluster response and per-run fit status. |

These are derived calibration interfaces, not event-level data.

`MANIFEST.sha256` is generated from paths relative to `reference/`.  Validate
it from the repository root with:

```bash
(cd reference && sha256sum -c MANIFEST.sha256)
```

The full numerical precision is retained in these machine-readable tables.
Documentation and plots should round values according to physical precision.
