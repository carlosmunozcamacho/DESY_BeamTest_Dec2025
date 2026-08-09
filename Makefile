CXX ?= g++
# Override ROOT_CONFIG when ROOT is not on PATH, for example:
#   make ROOT_CONFIG=/opt/root/bin/root-config
ROOT_CONFIG ?= root-config

ROOT_PREFIX := $(shell $(ROOT_CONFIG) --prefix)
ROOT_LIBDIR := $(shell $(ROOT_CONFIG) --libdir)
ROOT_CFLAGS := $(shell $(ROOT_CONFIG) --cflags)
ROOT_LIBS := $(shell $(ROOT_CONFIG) --libs)

# ROOT 6.22 advertises C++11 but the analysis uses a few C++14 features; newer
# ROOT releases advertise the newer standard against which they were built and
# must not be forced back to C++14.  Therefore upgrade only ROOT's old C++11
# default and otherwise follow root-config.  CXX_STANDARD remains overridable.
ROOT_STD_FLAG := $(lastword $(filter -std=%,$(ROOT_CFLAGS)))
ROOT_REPORTED_CXX_STANDARD := $(patsubst -std=%,%,$(ROOT_STD_FLAG))
DEFAULT_CXX_STANDARD := $(if $(filter c++11 gnu++11,$(ROOT_REPORTED_CXX_STANDARD)),c++14,$(if $(ROOT_REPORTED_CXX_STANDARD),$(ROOT_REPORTED_CXX_STANDARD),c++14))
CXX_STANDARD ?= $(DEFAULT_CXX_STANDARD)

CPPFLAGS := -Iinclude $(ROOT_CFLAGS)
# Keep the selected standard and active assertions even if a collaborator
# overrides optimization/warning flags through CXXFLAGS on the make command.
CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic
override CXXFLAGS += -std=$(CXX_STANDARD) -UNDEBUG
ROOT_RPATH := -Wl,--disable-new-dtags,-rpath,$(ROOT_LIBDIR)

.PHONY: all all-apps clean check-release sanity test test-all test-pedestal-noise test-python-cli test-root-macro-load test-run411-common-mode

all: build/calibrate_adc

build/calibrate_adc: src/calibrate_adc.cpp include/adc_calibration.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/optimize_adc_window: src/optimize_adc_window.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/adc_window_optimization.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/reconstruct_energy: src/reconstruct_energy.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/energy_reconstruction.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/diagnose_cluster: src/diagnose_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/energy_reconstruction.hpp include/cluster_diagnostics.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/optimize_cluster_window: src/optimize_cluster_window.cpp src/diagnose_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/adc_window_optimization.hpp include/energy_reconstruction.hpp include/cluster_diagnostics.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/optimize_neighbor_window: src/optimize_neighbor_window.cpp src/diagnose_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/adc_window_optimization.hpp include/energy_reconstruction.hpp include/cluster_diagnostics.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/audit_timestamps: src/audit_timestamps.cpp src/diagnose_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/energy_reconstruction.hpp include/cluster_diagnostics.hpp include/timestamp_reassociation.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/realign_fpga_root: src/realign_fpga_root.cpp src/audit_timestamps.cpp src/diagnose_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/energy_reconstruction.hpp include/cluster_diagnostics.hpp include/timestamp_reassociation.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function -Wno-subobject-linkage $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

# Run 997 starts outside the otherwise stable same-row FPGA phase.  Keep its
# scanned-anchor realigner separate: the standard realigner remains the safer
# default for ordinary runs.
build/realign_fpga_root_scanned_anchor: studies/run997_scanned_anchor_alignment/src/realign_fpga_root.cpp studies/run997_scanned_anchor_alignment/src/audit_timestamps.cpp studies/run997_scanned_anchor_alignment/src/timestamp_reassociation.hpp src/diagnose_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/energy_reconstruction.hpp include/cluster_diagnostics.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) -Isrc -Istudies/run997_scanned_anchor_alignment/src $(CXXFLAGS) -Wno-unused-function -Wno-subobject-linkage $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/analyze_high_energy_tot: src/analyze_high_energy_tot.cpp include/high_energy_tot.hpp include/adc_calibration.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/optimize_reassociated_cluster: src/optimize_reassociated_cluster.cpp src/audit_timestamps.cpp src/diagnose_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/energy_reconstruction.hpp include/cluster_diagnostics.hpp include/timestamp_reassociation.hpp include/reassociated_cluster_optimization.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/optimize_waveform_estimator: src/optimize_waveform_estimator.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/waveform_estimator.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/optimize_shared_time_estimator: src/optimize_shared_time_estimator.cpp src/optimize_waveform_estimator.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/waveform_estimator.hpp include/shared_time_estimator.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function -Wno-subobject-linkage $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/evaluate_phase_corrected_cluster: src/evaluate_phase_corrected_cluster.cpp src/audit_timestamps.cpp src/diagnose_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/energy_reconstruction.hpp include/cluster_diagnostics.hpp include/timestamp_reassociation.hpp include/reassociated_cluster_optimization.hpp include/phase_correction.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function -Wno-subobject-linkage $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/evaluate_phase_scan_templates: src/evaluate_phase_scan_templates.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/phase_scan_template.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/evaluate_run411_short_window_templates: src/evaluate_run411_short_window_templates.cpp src/evaluate_phase_scan_templates.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/phase_scan_template.hpp include/channel_template_fit.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function -Wno-subobject-linkage $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/evaluate_high_energy_template_cluster: src/evaluate_high_energy_template_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/high_energy_template_cluster.hpp include/phase_scan_template.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/analyze_adc_linearity: src/analyze_adc_linearity.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/adc_linearity.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/analyze_toa_energy_correlation: src/analyze_toa_energy_correlation.cpp include/adc_calibration.hpp include/toa_energy_correction.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/extract_pedestal_noise: src/extract_pedestal_noise.cpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/plot_phase_scan_template_density_unnormalized: src/plot_phase_scan_template_density_unnormalized.cpp src/evaluate_phase_scan_templates.cpp include/adc_calibration.hpp include/phase_scan_template.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function -Wno-subobject-linkage $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/plot_phase_scan_smoothed_unnormalized_density: src/plot_phase_scan_smoothed_unnormalized_density.cpp src/evaluate_phase_scan_templates.cpp include/adc_calibration.hpp include/phase_scan_template.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function -Wno-subobject-linkage $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/extract_run411_common_mode: studies/run411_common_mode/extract_common_mode_features.cpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/fit_run411_common_mode: studies/run411_common_mode/fit_common_mode_variants.cpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/test_adc_calibration: tests/test_adc_calibration.cpp include/adc_calibration.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_gaussian_fit: tests/test_gaussian_fit.cpp src/calibrate_adc.cpp include/adc_calibration.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/test_window_optimization: tests/test_window_optimization.cpp include/adc_window_optimization.hpp include/adc_calibration.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_energy_reconstruction: tests/test_energy_reconstruction.cpp include/energy_reconstruction.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_cluster_diagnostics: tests/test_cluster_diagnostics.cpp include/cluster_diagnostics.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_timestamp_reassociation: tests/test_timestamp_reassociation.cpp include/timestamp_reassociation.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_fpga_realignment: tests/test_fpga_realignment.cpp src/realign_fpga_root.cpp src/audit_timestamps.cpp src/diagnose_cluster.cpp src/calibrate_adc.cpp include/adc_calibration.hpp include/energy_reconstruction.hpp include/cluster_diagnostics.hpp include/timestamp_reassociation.hpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function -Wno-subobject-linkage $< -o $@ $(ROOT_LIBS) $(ROOT_RPATH)

build/test_high_energy_tot: tests/test_high_energy_tot.cpp include/high_energy_tot.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_reassociated_cluster_optimization: tests/test_reassociated_cluster_optimization.cpp include/reassociated_cluster_optimization.hpp include/cluster_diagnostics.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_waveform_estimator: tests/test_waveform_estimator.cpp include/waveform_estimator.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_shared_time_estimator: tests/test_shared_time_estimator.cpp include/shared_time_estimator.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_phase_correction: tests/test_phase_correction.cpp include/phase_correction.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_phase_scan_template: tests/test_phase_scan_template.cpp include/phase_scan_template.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_channel_template_fit: tests/test_channel_template_fit.cpp include/channel_template_fit.hpp include/phase_scan_template.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_high_energy_template_cluster: tests/test_high_energy_template_cluster.cpp include/high_energy_template_cluster.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_adc_linearity: tests/test_adc_linearity.cpp include/adc_linearity.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

build/test_toa_energy_correction: tests/test_toa_energy_correction.cpp include/toa_energy_correction.hpp Makefile
	mkdir -p build
	$(CXX) -Iinclude $(CXXFLAGS) $< -o $@

# Compile every command-line program, including isolated validation
# tools that are not prerequisites of a numerical unit test.
all-apps: \
	build/calibrate_adc \
	build/optimize_adc_window \
	build/reconstruct_energy \
	build/diagnose_cluster \
	build/optimize_cluster_window \
	build/optimize_neighbor_window \
	build/audit_timestamps \
	build/realign_fpga_root \
	build/realign_fpga_root_scanned_anchor \
	build/analyze_high_energy_tot \
	build/optimize_reassociated_cluster \
	build/optimize_waveform_estimator \
	build/optimize_shared_time_estimator \
	build/evaluate_phase_corrected_cluster \
	build/evaluate_phase_scan_templates \
	build/evaluate_run411_short_window_templates \
	build/evaluate_high_energy_template_cluster \
	build/analyze_adc_linearity \
	build/analyze_toa_energy_correlation \
	build/extract_pedestal_noise \
	build/plot_phase_scan_template_density_unnormalized \
	build/plot_phase_scan_smoothed_unnormalized_density \
	build/extract_run411_common_mode \
	build/fit_run411_common_mode

test: build/reconstruct_energy build/diagnose_cluster build/optimize_cluster_window build/optimize_neighbor_window build/audit_timestamps build/realign_fpga_root build/analyze_high_energy_tot build/optimize_reassociated_cluster build/optimize_waveform_estimator build/optimize_shared_time_estimator build/evaluate_phase_corrected_cluster build/evaluate_phase_scan_templates build/evaluate_run411_short_window_templates build/evaluate_high_energy_template_cluster build/analyze_adc_linearity build/analyze_toa_energy_correlation build/test_adc_calibration build/test_gaussian_fit build/test_window_optimization build/test_energy_reconstruction build/test_cluster_diagnostics build/test_timestamp_reassociation build/test_fpga_realignment build/test_high_energy_tot build/test_reassociated_cluster_optimization build/test_waveform_estimator build/test_shared_time_estimator build/test_phase_correction build/test_phase_scan_template build/test_channel_template_fit build/test_high_energy_template_cluster build/test_adc_linearity build/test_toa_energy_correction
	./build/test_adc_calibration
	ROOTSYS=$(ROOT_PREFIX) LD_LIBRARY_PATH=$(ROOT_LIBDIR):$${LD_LIBRARY_PATH:-} ./build/test_gaussian_fit
	./build/test_window_optimization
	./build/test_energy_reconstruction
	./build/test_cluster_diagnostics
	./build/test_timestamp_reassociation
	ROOTSYS=$(ROOT_PREFIX) LD_LIBRARY_PATH=$(ROOT_LIBDIR):$${LD_LIBRARY_PATH:-} ./build/test_fpga_realignment
	./build/test_high_energy_tot
	./build/test_reassociated_cluster_optimization
	./build/test_waveform_estimator
	./build/test_shared_time_estimator
	./build/test_phase_correction
	./build/test_phase_scan_template
	./build/test_channel_template_fit
	./build/test_high_energy_template_cluster
	./build/test_adc_linearity
	./build/test_toa_energy_correction
	$(MAKE) test-pedestal-noise

test-pedestal-noise:
	MPLCONFIGDIR=/tmp/desy-pedestal-noise-matplotlib python3 tests/test_pedestal_noise.py

test-run411-common-mode:
	MPLCONFIGDIR=/tmp/desy-run411-common-mode-matplotlib python3 -m unittest tests/test_run411_common_mode.py

# Import every shipped analysis script and exercise its argparse entry point.
# This catches missing Python dependencies without reading collaboration data.
test-python-cli:
	@set -e; \
	for script in scripts/*.py studies/*/*.py; do \
	  if [ "$$script" = "scripts/check_release.py" ]; then continue; fi; \
	  echo "Python CLI: $$script"; \
	  MPLCONFIGDIR=/tmp/desy-dec2025-analysis-matplotlib python3 "$$script" --help >/dev/null; \
	done

# Ask ROOT/Cling to parse every analysis macro without executing it.
test-root-macro-load:
	@set -e; \
	for macro in macros/*.C tools/fpga_alignment/*.C; do \
	  echo "ROOT macro: $$macro"; \
	  ROOTSYS=$(ROOT_PREFIX) LD_LIBRARY_PATH=$(ROOT_LIBDIR):$${LD_LIBRARY_PATH:-} \
	    $(ROOT_PREFIX)/bin/root -l -b -q -e \
	    'Int_t e=0; gROOT->ProcessLine(".L '"$$macro"'", &e); gSystem->Exit(e==0?0:1);' \
	    >/dev/null; \
	done

# Complete source-level check.  Event-level reproduction commands are kept
# separate because they require the collaboration ROOT files.
test-all: all-apps test test-run411-common-mode test-python-cli test-root-macro-load

check-release:
	python3 scripts/check_release.py

# Complete source-level gate; beam-test event files are not required.
sanity: check-release test-all

clean:
	rm -rf build
