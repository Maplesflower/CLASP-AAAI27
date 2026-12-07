# Scope and provenance

The starting point is the submitted CLASP code archive. Original experiment outputs and manuscripts are not included or modified.

## Release-only changes
- Eq. 4's constant-readability branch returns one, preserving the CLS ranking. Nonconstant normalization retains the archived epsilon (1e-6).
- Reject invalid budgets, incompatible patch layouts and overlapping pruner installation; restore only a CLASP-owned patch.
- Expose tensor-only scoring for CPU testing.
- Replace the hard-coded LLaVA-Med cache snapshot default with its model ID.
- Add a JSONL evaluation interface, explicit sample IDs and fail-fast error handling. No implicit split substitution or silently excluded failed examples.
- Synchronize CUDA around generation timing. This is total generation latency, not the paper's TTFT measurement.

## Reproduction scope
The adapter retains continuous encoder patch features and the normal downstream projector. The archival implementation projects all patches for scoring and projects retained patches again downstream; this release does not introduce a projector-reuse optimization or claim freshly measured latency improvements.

The CLIP hidden-state and attention indexing is inherited from the archived implementation (`select_layer` for both). Record the model layers, preprocessing, vocabulary and checkpoint used in each CLASP run.

The newer rebuttal control experiments are not supplied as complete runnable pipelines: their remote experiment files are unavailable in this local archive. Do not interpret the released code as a verified recreation of every final paper table. Prediction archives from different historical result versions are deliberately not bundled.

## Environment
The paper records Python 3.10, PyTorch 2.4 / CUDA 12.1 and Transformers 4.36.2. The inference requirements here target 4.36.2, consistent with the LLaVA-Med upstream package; they still require validation on the target GPU. CPU tests use the installed local runtime, recorded in `docs/VALIDATION.md`.

Upstream code and model/dataset weights retain their own licenses and access conditions. The copied root LICENSE applies to this project's code; no third-party model weights or medical dataset images are bundled.
