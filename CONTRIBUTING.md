# Contributing

This analysis contains frozen reconstruction choices alongside exploratory
studies.  Please keep that distinction explicit.

1. Open an issue or discuss the proposed physics change with the analysis
   maintainers before changing a frozen calibration or event selection.
2. Never overwrite `reference/calibration/`.  Write new products to a new,
   descriptive output directory and record the command and input manifest.
3. Add or update a unit test for numerical logic.  For changes that consume
   beam data, also provide a held-out or byte-level comparison as appropriate.
4. Run `make test-all` and `python3 scripts/check_release.py` before proposing
   the change.
5. Do not commit raw/aligned ROOT files, generated event-level products,
   personal paths, credentials, or unrelated document-build products.
6. Keep command-line interfaces documented through `--help` and update
   `docs/PROGRAMS.md` when adding an executable or workflow.

The maintainers' authorship and data-access policies take precedence over this
technical contribution guide.
