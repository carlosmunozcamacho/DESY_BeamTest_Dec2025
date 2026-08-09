#!/usr/bin/env python3
"""Run data-independent checks on the December analysis repository.

This script intentionally uses only the Python standard library.  It checks
the items that are easy to get wrong in a source repository:

* required source and documentation files are present;
* the detector mapping and run manifests have the expected schemas;
* frozen reference tables still match ``reference/MANIFEST.sha256``;
* shell and Python files parse;
* no raw/generated binary data, editor backups, symlinks, personal absolute
  paths, campaign-external input markers, or generated report source is tracked.

It does not run ROOT or inspect event files.  Use ``make test-all`` for
the numerical test suite and follow ``docs/REPRODUCIBILITY.md`` for the two
event-level regressions.
"""

from __future__ import annotations

import csv
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence


REPOSITORY = Path(__file__).resolve().parents[1]
REFERENCE = REPOSITORY / "reference"

# Generated directories are allowed in a developer checkout but are ignored by
# Git and are not part of the source tree inspected here.
IGNORED_DIRECTORIES = {".git", "build", "outputs", "__pycache__"}
SOURCE_TEXT_SUFFIXES = {
    "",
    ".c",
    ".cc",
    ".cff",
    ".cpp",
    ".csv",
    ".h",
    ".hpp",
    ".md",
    ".py",
    ".sh",
    ".txt",
    ".template",
    ".sha256",
}
FORBIDDEN_BINARY_SUFFIXES = {
    ".gif",
    ".jpeg",
    ".jpg",
    ".pdf",
    ".png",
    ".root",
    ".so",
    ".zip",
}
FORBIDDEN_REPORT_SUFFIXES = {".aux", ".bib", ".latexmkrc", ".sty", ".tex"}
BACKUP_PATTERNS = ("*~", "*.bak", "*.orig", "*.rej", "*.swp", "*.tmp")

REQUIRED_PATHS = (
    "README.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "Makefile",
    "requirements.txt",
    "eeemcal_desy_dec2025_mapping.csv",
    "docs/DATA_FORMAT.md",
    "docs/METHODS.md",
    "docs/WORKFLOWS.md",
    "docs/PROGRAMS.md",
    "docs/WRAPPERS.md",
    "docs/REPRODUCIBILITY.md",
    "docs/VALIDATION_STATUS.md",
    "docs/KNOWN_LIMITATIONS.md",
    "docs/SCOPE.md",
    "tools/fpga_alignment/align_fpga_events.C",
    "tools/fpga_alignment/compare_aligned_event_trees.C",
    "reference/MANIFEST.sha256",
)

CONFIG_SCHEMAS: dict[str, set[str]] = {
    "config/calibration_runs.csv": {"run", "crystal"},
    "config/phase_scan_runs.csv": {"crystal", "phase0_run"},
    "config/adc_linearity_runs.csv": {"crystal", "energy_gev", "run", "role"},
    "config/high_energy_runs.csv": {"run", "energy_gev"},
    "config/high_energy_dense_runs.csv": {"run", "energy_gev"},
    "config/high_energy_dense_runs_exclude_anomalous.csv": {
        "run",
        "energy_gev",
        "calibrate_tot",
    },
    "config/high_energy_dense_regularized_evaluation.csv": {
        "run",
        "energy_gev",
        "calibrate_tot",
    },
    "config/high_energy_collimated_runs.csv": {"run", "energy_gev"},
    "config/final_fixed_runs_316_412_997_998.csv": {
        "run",
        "energy_gev",
        "calibrate_tot",
    },
}

REFERENCE_SCHEMAS: dict[str, set[str]] = {
    "reference/calibration/adc/channel_calibration.csv": {
        "detector_channel",
        "crystal",
        "sipm",
        "hardware_channel",
        "calibration_coefficient",
        "fit_performance",
    },
    "reference/calibration/neighbor/channel_policy.csv": {
        "detector_channel",
        "crystal",
        "sipm",
        "frozen_enabled",
        "missing_channel_correction",
    },
    "reference/calibration/neighbor/neighbor_calibration_scan.csv": {
        "window_id",
        "start",
        "end",
        "detector_channel",
        "window_coefficient",
    },
    "reference/calibration/tot/dense_tot_channel_calibration.csv": {
        "detector_channel",
        "hardware_channel",
        "response_model",
        "response_c0",
        "response_c1",
        "response_c2",
    },
    "reference/calibration/cluster_response/cluster_response_calibration.csv": {
        "run",
        "beam_energy_gev",
        "calibration_input_gev",
        "calibration_output_gev",
    },
}


def visible_files() -> Iterable[Path]:
    """Yield files that are candidates for publication."""

    for path in REPOSITORY.rglob("*"):
        relative = path.relative_to(REPOSITORY)
        if any(part in IGNORED_DIRECTORIES for part in relative.parts):
            continue
        if path.is_file() or path.is_symlink():
            yield path


def csv_header(path: Path) -> list[str]:
    """Return a CSV header while providing a useful error for empty files."""

    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError(f"empty CSV: {path.relative_to(REPOSITORY)}") from exc


def check_required_paths(errors: list[str]) -> None:
    for relative in REQUIRED_PATHS:
        if not (REPOSITORY / relative).is_file():
            errors.append(f"missing required file: {relative}")


def check_mapping(errors: list[str]) -> None:
    path = REPOSITORY / "eeemcal_desy_dec2025_mapping.csv"
    if not path.is_file():
        return
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {"FPGA", "ASIC", "Connector", "Crystal", "SiPM", "Channel"}
    if not rows or not expected.issubset(rows[0]):
        errors.append(f"mapping header must contain {sorted(expected)}")
        return
    if len(rows) != 400:
        errors.append(f"mapping has {len(rows)} rows; expected 25 x 16 = 400")
        return
    try:
        physical = {(int(row["Crystal"]), int(row["SiPM"])) for row in rows}
        hardware = {int(row["Channel"]) for row in rows}
    except ValueError as exc:
        errors.append(f"mapping contains a non-integer identifier: {exc}")
        return
    expected_physical = {(crystal, sipm) for crystal in range(25) for sipm in range(16)}
    if physical != expected_physical:
        errors.append("mapping does not contain each (crystal, SiPM) pair exactly once")
    if len(hardware) != 400:
        errors.append("mapping hardware Channel values are not unique")


def check_csv_schemas(errors: list[str]) -> None:
    for relative, required_columns in {**CONFIG_SCHEMAS, **REFERENCE_SCHEMAS}.items():
        path = REPOSITORY / relative
        if not path.is_file():
            errors.append(f"missing CSV: {relative}")
            continue
        try:
            columns = set(csv_header(path))
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
            continue
        missing = required_columns - columns
        if missing:
            errors.append(f"{relative} is missing columns: {sorted(missing)}")


def check_tree_hygiene(errors: list[str], warnings: list[str]) -> None:
    for path in visible_files():
        relative = path.relative_to(REPOSITORY)
        if path.is_symlink():
            errors.append(f"symlink is not allowed in the release: {relative}")
            continue
        suffix = path.suffix.lower()
        if suffix in FORBIDDEN_BINARY_SUFFIXES:
            errors.append(f"generated/binary file is not allowed: {relative}")
        if suffix in FORBIDDEN_REPORT_SUFFIXES:
            errors.append(f"report source is not allowed: {relative}")
        if path.stat().st_size > 20 * 1024 * 1024:
            errors.append(f"file exceeds 20 MiB release limit: {relative}")
        if suffix not in SOURCE_TEXT_SUFFIXES and suffix not in FORBIDDEN_BINARY_SUFFIXES:
            warnings.append(f"review unfamiliar file type: {relative}")

    for pattern in BACKUP_PATTERNS:
        for path in REPOSITORY.rglob(pattern):
            relative = path.relative_to(REPOSITORY)
            if not any(part in IGNORED_DIRECTORIES for part in relative.parts):
                errors.append(f"editor/temporary artifact: {relative}")


def check_text_content(errors: list[str]) -> None:
    personal_path = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/")
    # Construct these strings in pieces so this checker does not flag its own
    # source while still rejecting accidental campaign-specific code.
    foreign_campaign_marker = re.compile(
        "|".join(("DESY_" + "Feb2025", "eeemcal_" + "16i_mapping", "Rootfiles/" + "runXXX"))
    )
    for path in visible_files():
        if path.suffix.lower() not in SOURCE_TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"non-UTF-8 text file: {path.relative_to(REPOSITORY)}")
            continue
        relative = path.relative_to(REPOSITORY)
        for number, line in enumerate(text.splitlines(), start=1):
            if personal_path.search(line):
                errors.append(f"personal absolute path in {relative}:{number}")
            if foreign_campaign_marker.search(line):
                errors.append(f"campaign-external input marker in {relative}:{number}")


def check_shell_syntax(errors: list[str]) -> None:
    for path in sorted(REPOSITORY.rglob("*.sh")):
        relative = path.relative_to(REPOSITORY)
        if any(part in IGNORED_DIRECTORIES for part in relative.parts):
            continue
        result = subprocess.run(
            ["bash", "-n", str(path)], capture_output=True, text=True, check=False
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or "unknown bash syntax error"
            errors.append(f"shell syntax failed for {relative}: {detail}")
        if not path.stat().st_mode & 0o111:
            errors.append(f"shell wrapper is not executable: {relative}")


def check_python_syntax(errors: list[str]) -> None:
    for path in sorted(REPOSITORY.rglob("*.py")):
        relative = path.relative_to(REPOSITORY)
        if any(part in IGNORED_DIRECTORIES for part in relative.parts):
            continue
        try:
            source = path.read_text(encoding="utf-8")
            compile(source, str(relative), "exec")
        except (OSError, SyntaxError) as exc:
            errors.append(f"Python syntax failed for {relative}: {exc}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_reference_manifest(errors: list[str]) -> None:
    manifest = REFERENCE / "MANIFEST.sha256"
    if not manifest.is_file():
        return
    listed: set[Path] = set()
    for number, raw_line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or not re.fullmatch(r"[0-9a-f]{64}", fields[0]):
            errors.append(f"invalid checksum line reference/MANIFEST.sha256:{number}")
            continue
        relative = Path(fields[1].lstrip("*"))
        if relative.is_absolute() or ".." in relative.parts:
            errors.append(f"unsafe checksum path at reference/MANIFEST.sha256:{number}")
            continue
        target = REFERENCE / relative
        listed.add(target)
        if not target.is_file():
            errors.append(f"checksum target is missing: reference/{relative}")
        elif sha256(target) != fields[0]:
            errors.append(f"checksum mismatch: reference/{relative}")

    actual = set((REFERENCE / "calibration").rglob("*.csv"))
    missing = actual - listed
    extra = listed - actual
    for path in sorted(missing):
        errors.append(f"reference CSV is absent from manifest: {path.relative_to(REPOSITORY)}")
    for path in sorted(extra):
        errors.append(f"manifest includes a non-reference CSV: {path.relative_to(REPOSITORY)}")


def main(argv: Sequence[str] | None = None) -> int:
    del argv  # Reserved for future optional checks; currently no CLI options.
    errors: list[str] = []
    warnings: list[str] = []

    check_required_paths(errors)
    check_mapping(errors)
    check_csv_schemas(errors)
    check_tree_hygiene(errors, warnings)
    check_text_content(errors)
    check_shell_syntax(errors)
    check_python_syntax(errors)
    check_reference_manifest(errors)

    for warning in sorted(set(warnings)):
        print(f"WARNING: {warning}")
    if errors:
        for error in sorted(set(errors)):
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"release check failed with {len(set(errors))} error(s)", file=sys.stderr)
        return 1

    files = sum(1 for _ in visible_files())
    print(f"repository check passed: {files} tracked-source files inspected")
    print("event-level regressions require local ROOT data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
