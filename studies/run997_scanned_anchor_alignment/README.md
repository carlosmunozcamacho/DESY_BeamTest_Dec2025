# Run 997 scanned-anchor alignment

Run 997 does not begin with all four FPGA streams on the same physical trigger.
The normal December realigner anchors the phase at the first source row, so it
is intentionally not used for this exceptional file.

This isolated variant scans for a later block of at least five consecutive
same-row coherent triggers and uses that block to determine the integer FPGA
phase.  It retains the normal safeguards: unique normalized trigger IDs,
near-optimal pairwise overlap of at least 95%, no fragment reuse, and complete
four-FPGA output events.  Its metadata records the selected anchor range and
per-FPGA normalized-ID shifts.

From the repository root, run:

```bash
studies/run997_scanned_anchor_alignment/run_fpga_realignment.sh \
  --input "${DATA_ROOT}/Run997.root" \
  --output outputs/high_energy_aligned/Run997_aligned.root
```

The wrapper builds the separate
`build/realign_fpga_root_scanned_anchor` target.  It never overwrites or
replaces the standard realigner source.  Inspect the complete CLI with:

```bash
build/realign_fpga_root_scanned_anchor --help
```

The near-optimal overlap tolerance is the larger of ten events and 0.1% of the
shorter stream.  For Run 997, the physically anchored zero-shift solution is
100 events below the blind maximum out of 99,864 events, so it remains within
this tolerance.  Treat this algorithm as a documented campaign exception,
not the default for ordinary runs.
