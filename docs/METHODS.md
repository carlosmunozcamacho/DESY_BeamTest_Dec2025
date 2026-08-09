# Reconstruction methods

This document records the frozen December choices separately from diagnostic
studies.  Constants in a study output are not automatically production
settings.

## ADC signal and pedestal

For channel `i` and event `e`, the box-integrated ADC signal is

```text
P_ei = mean(adc_ei[0], adc_ei[1], adc_ei[2])
S_ei = sum(adc_ei[s] - P_ei, s in integration window)
```

The waveform studies verified that the signal starts after sample 2.  The
frozen dual-window cluster uses `[5,14]` in central crystal 12 and `[6,9]` in
the eight neighbouring crystals.  Bounds are inclusive.

## Relative ADC gain matching

Each crystal has a 1 GeV run with the beam centered on it.  For every mapped
SiPM channel, `calibrate_adc`:

1. integrates all selected waveforms;
2. locates the rightmost significant signal peak after smoothing the
   histogram used for peak seeding;
3. performs a Gaussian fit in a narrow range around that peak;
4. classifies the fit as recommended, provisional, or invalid;
5. defines the multiplicative coefficient from the fitted peak mean so all
   responsive channels share a common target.

The right-hand Gaussian avoids bias from the low-energy beam component.  The
compact `channel_calibration.csv` retains the coefficient, fitted resolution,
fit status, and window metadata so downstream analyses can reproduce the
channel mask.

Whenever an integration window changes, the affected channels are recalibrated.
In particular, neighbour coefficients for `[6,9]` are not reused from the
central `[5,14]` calibration.

## Crystal and cluster energy

Valid calibrated SiPM signals are summed within a crystal.  If only `n` of the
16 channels are enabled, the crystal response is multiplied by `16/n`.  This
assumes the disabled channels would, on average, carry the same light as the
enabled channels; the selected-channel count is retained for diagnostics.

The nominal cluster is the fixed 3x3 set:

```text
6  7  8
11 12 13
16 17 18
```

The 1 GeV absolute scale is derived from aligned Run 411.  Gaussian fits are
core-resolution descriptors; the complete energy distribution includes a
non-Gaussian low-energy population and is not claimed to be globally Gaussian.

## Hybrid ADC/ToT decision

For each channel, scan all 20 ToT samples:

- one non-zero word: use ToT, regardless of the ADC content;
- zero ToT words and unsaturated ADC: use calibrated ADC;
- zero ToT words and ADC reaching 1023: invalid;
- multiple non-zero ToT words: invalid.

This decision is deliberate: ADC and ToT are not two independent measurements
of the same saturated pulse.  When ToT is present, the circuit perturbs the ADC
waveform and the ADC value is discarded.

No independent neighbour-ToT calibration was established.  Events with ToT in
a non-central 3x3 crystal are therefore rejected by the nominal high-energy
reconstruction.

## Dense per-channel ToT calibration

For a dense beam-energy scan, the eight neighbours are reconstructed with the
frozen ADC calibration.  For each usable event and central SiPM, the calibration
target is

```text
target_i = (E_beam - E_neighbours_ADC) / 16.
```

Thus every event contributes a calibration point; the calibration is not based
only on one mean point per beam energy.  `analyze_high_energy_tot` fits a smooth,
monotone per-channel response and validates closure with a deterministic
training/validation split derived from aligned `trigger_id`.

The nominal event selection for the final high-energy points requires:

- complete, aligned 3x3 event and 20 samples;
- valid enabled channels and no selected-channel Hamming error;
- exactly one ToT word in each of the 16 central channels;
- no central channel at code 4088;
- ADC-only neighbours.

The ToT sample location is recorded and was studied, but phase-aware or
covariance-weighted alternatives did not yield a significant consistent
improvement over the standard dense calibration.

## Frozen cluster-response correction

A small residual non-linearity remained after the channel-wise ToT transfer.
The frozen macro `build_strict_cluster_response_calibration_v2.C` uses only the
strict training events and fits the peak response at the available beam
energies.  It builds a monotone, shape-preserving cluster-level interpolation
from reconstructed local energy to beam energy.  Validation events are not used
to establish the correction.

The recovered December macro is intentionally kept as a frozen implementation.
The reproduction check verifies deterministic CSV and PNG products against the
established analysis.

Its validated support is approximately 1.8--5.4 GeV.  The low-energy scan
points at 1.2, 1.4, and 1.6 GeV lie in the ADC/ToT transition and do not define
usable monotone cluster-response nodes; they collapse near the lower support
boundary in the frozen table.  Run 411 at 1 GeV is therefore reconstructed and
calibrated separately with ADC, not by extrapolating this high-energy curve.
Likewise, applying the correction above 5.4 GeV requires new validation data.

## Common-noise study

The production-independent common-noise study uses only pulse-free samples
0--2 from aligned pedestal Run 430.  For each of the nine cluster crystals it
forms the 16-channel mean at the three samples, then constructs level, slope,
and curvature features.  A ridge/Wiener model predicts one complete-cluster
electronics fluctuation, which is subtracted once per event.

Training, tuning, validation, and lockbox blocks are separated.  The frozen
model is then applied to Run 411.  Simultaneous same-half-ASIC leave-one-channel
subtraction is used only as a pedestal diagnostic because applying it during a
shower could remove physical signal.

## Diagnostic studies

The repository retains, but does not silently enable:

- alternative integration-window scans;
- log-weighted center-of-gravity cuts;
- adaptive/reassociated cluster studies;
- waveform, matched-filter, and phase-scan template estimators;
- ADC linearity scans restricted to truly unsaturated points;
- channel-wise ToA energy corrections;
- ToT covariance and event-correction studies;
- outer-ring cluster extensions;
- independent pedestal Run 579 validation.
- the electronics dynamic-range and noise-scaling projection.

See [PROGRAMS.md](PROGRAMS.md) for the responsible executable and output of
each study.
