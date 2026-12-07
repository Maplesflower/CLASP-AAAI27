# CPU validation — 2026-12-07

Environment: macOS 14.6 arm64, Python 3.9.6, PyTorch 2.8.0, NumPy 2.0.2, Pillow 11.3.0.

## Passed

- 18 unittest cases: paper token budgets, raster order, original nonconstant scoring parity, constant-readability CLS fallback, positive-rescaling invariance, finite constant signals, invalid input rejection, mock LLaVA batch/list integration, restoration of the original forward method, overlapping-pruner rejection, metric checks, CLI error handling and rejection of non-CLASP methods.
- Editable package installation into the local `.venv` after upgrading its packaging tools.
- Synthetic demonstration and evaluation CLI help run from outside the repository directory, using the installed package. Demo outputs: 576 → 144 / 57 / 28 tokens.
- Python syntax compilation of CLASP code, model wrappers, scripts, examples and tests.
- Scan of copied code/documentation for common credential patterns and machine-specific absolute paths: no matches found in the inspected source files.
- SHA256 verification of 868 protected original-code/result/manuscript/submission files: zero changes.

The local virtual environment inherits installed system packages (`--system-site-packages`). Installation used `--no-deps --no-build-isolation`. Private verification logs and the virtual environment are excluded by `.gitignore`.
