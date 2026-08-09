# Electronics dynamic-range projection

`plot_dynamic_range.py` is the numerical study used to estimate the December
setup's beam-equivalent endpoint and the resolution impact of extending that
endpoint to 18--20 GeV.  It is analysis code, not LaTeX/report source.

The calculation:

1. evaluates each of the 16 frozen crystal-12 ToT curves at codes 4088 and
   4095 and uses the first saturating channel as the conservative endpoint;
2. converts central-crystal energy to beam-equivalent energy using the measured
   3x3 neighbour fraction;
3. reads the Run-430 cluster-noise result before and after the validated
   common-mode correction;
4. evaluates ideal 10-bit ADC quantization noise for the frozen channel/window
   weights;
5. fits the measured resolution with
   `R(E)^2 = A^2 + B^2/E + N^2/E^2`, fixing `N` to measured electronics noise;
6. projects two explicitly labelled noise-scaling scenarios to 20 GeV.

The `k_N=1.75` scenario is a mode-change proxy for a 9 mm2 SiPM load, based on
the ratio 35 fC / 20 fC of cited H2GCROC noise values.  The `k_N=3.27` curve is
a deliberately conservative fixed-code stress test equal to `20 GeV / 6.11
GeV`.  Neither is a measurement of a specific future register configuration;
see the comments and generated CSV for the exact assumptions.

The 20 fC and 35 fC values are read from slides 13 and 16 (PDF pages 12 and
15) of J. D. Gonzalez-Martinez, *Performance of H2GCROC3*, TWEPP 2023
([official presentation](https://indico.cern.ch/event/1255624/contributions/5443779/attachments/2662292/4735427/H2GCROCv3_TWEPP_1_5.pdf)).
The physics-mode value is also shown in figure 4(a) of J. D.
Gonzalez-Martinez et al., *Performance of H2GCROC3, the readout ASIC of SiPMs
for the back hadronic sections of the CMS High Granularity Calorimeter*, JINST
19 (2024) C04005 ([doi:10.1088/1748-0221/19/04/C04005](https://doi.org/10.1088/1748-0221/19/04/C04005)).
These are device-characterization references, not evidence that the December
board was operated in either quoted mode.

After the nominal high-energy and Run-411 common-mode workflows have produced
their inputs, run from the repository root:

```bash
python3 studies/dynamic_range/plot_dynamic_range.py
```

Use `--root` to point to another complete December analysis directory and
`--output` to keep a trial separate.  Outputs include endpoint and resolution
projection CSVs, two control figures (PNG/PDF), and `summary.txt` beneath
`outputs/dec_dynamic_range/`.  The script validates the frozen limiting-channel
endpoint before writing the result.
