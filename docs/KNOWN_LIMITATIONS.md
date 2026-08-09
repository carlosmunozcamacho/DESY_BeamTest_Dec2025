# Known limitations

- **Data are external.** Raw and aligned ROOT files are not distributed here;
  full event-level reproduction requires separate access to the event files.
- **Campaign-native alignment is schema-specific.** `realign_fpga_root` expects
  the original 12 fixed branches and four FPGA blocks.  The standalone macro is
  schema-discovering and is the preferred general utility.
- **Run 997 is exceptional.** It begins outside the stable initial FPGA phase
  assumed by ordinary December runs and uses the scanned-anchor implementation
  under `studies/run997_scanned_anchor_alignment/`.
- **No neighbour-ToT calibration.** The nominal high-energy analysis rejects
  events containing ToT in a non-central 3x3 crystal.
- **ToT upper endpoint is censored.** Code 4088 is excluded from the strict
  final event selection.  Extrapolation beyond calibrated support is not a
  substitute for data.
- **Cluster-response support is limited.** The frozen cluster-level correction
  is validated only over approximately 1.8--5.4 GeV.  It must not be used for
  the separate 1 GeV ADC point or extrapolated beyond 5.4 GeV without a new
  closure study.
- **Missing-channel correction is statistical.** Multiplying a crystal by
  `16/n_valid` assumes equal average light sharing among its SiPMs.
- **Gaussian fits describe the core.** Low-energy tails and beam/collimator
  effects mean a Gaussian is not a global probability model.
- **Study code is intentionally retained.** ToA, template, adaptive-cluster,
  covariance, and common-mode studies are not automatically enabled in nominal
  reconstruction because improvements were not consistently established or
  require new-setting validation.
- **ROOT version sensitivity.** The frozen macros were developed with ROOT
  6.22.  Later ROOT versions should work, but exact graphics serialization and
  fit minimizer details may differ; validate CSV/physics values rather than PDF
  bytes.
