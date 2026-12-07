# CLASP

**Codebook-Locality-Aware Salience Pruning of Visual Tokens for Medical Vision-Language Models**

Local code release prepared for the AAAI-27 paper. CLASP combines CLS attention with readability—the maximum cosine similarity between a projected patch and the language model's input vocabulary—to select visual tokens before language decoding. Selected features remain continuous; patches are not replaced by words.

## Quick start: CPU, no model downloads

From this directory, in your Python environment:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
python examples/synthetic_demo.py
python -m unittest discover -s tests -v
python -m scripts.check_environment
```

The synthetic demo retains 144, 57 and 28 of 576 patches at 25%, 10% and 5% budgets. It tests the algorithm with random tensors; it is not a medical VQA result. See `docs/VALIDATION.md` for what has actually been run locally.

## Full-model evaluation (CUDA)

Use a separate Python 3.10 environment for LLaVA-Med. Install PyTorch 2.4.0 with the appropriate CUDA build, then install this project and the inference dependencies:

```bash
python -m pip install -e .
python -m pip install -r requirements-inference.txt
mkdir -p third_party
git clone https://github.com/microsoft/LLaVA-Med.git third_party/LLaVA-Med
```

The wrapper imports the upstream source from `third_party/LLaVA-Med`. Record the upstream commit (`git -C third_party/LLaVA-Med rev-parse HEAD`) and model snapshot used for your experiments. The current default model identifier is `microsoft/llava-med-v1.5-mistral-7b`; use a local snapshot path for a fixed checkpoint. Downloading model weights requires network access and sufficient storage. No weights or datasets are included here.

The dependency file targets Transformers 4.36.2, consistent with the paper's recorded environment and the [LLaVA-Med package](https://github.com/microsoft/LLaVA-Med). It has not yet been validated on a CUDA machine for this release.

### Prepare an explicit evaluation manifest

Obtain the benchmark data through its original distribution and prepare a JSONL file with one question per line:

```json
{"id":"sample-001","image":"images/sample.jpg","question":"Is a lesion present?","answer":"yes"}
```

Image paths are relative to the manifest directory (absolute paths also work). IDs must be unique. Record the evaluation split and sample IDs used for each run. The runner does not pick a fallback split or subsample automatically. For paper-level reproduction, preserve the original split/subset manifest and preprocessing; an arbitrary manifest does not reproduce the paper tables.

```bash
python -m scripts.evaluate \
  --manifest data/slake/test.jsonl \
  --model microsoft/llava-med-v1.5-mistral-7b \
  --method clasp --keep-ratio 0.10 \
  --output outputs/slake_clasp_10.jsonl

python -m scripts.score_predictions outputs/slake_clasp_10.jsonl
```

Generation is greedy, with a default cap of 64 new tokens. Each output has a metadata sidecar containing run arguments, environment details, completion status and scores. Existing output files are not overwritten. Inference errors are saved and stop the run; scoring refuses error records rather than silently removing samples.

Open-ended scoring uses unique ground-truth token recall, with alphabetic/numeric tokenization matching the main-table scorer. Closed-ended scoring uses the first literal `yes` or `no` in the prediction. Scores are percentages and are accompanied by sample counts. These are absolute dataset scores, not the paper's normalized cross-dataset averages. The saved `latency_s` is synchronized total generation time, **not TTFT**.

### Quilt-LLaVA

Clone [LLaVA](https://github.com/haotian-liu/LLaVA) into `third_party/LLaVA`, obtain the Quilt-LLaVA checkpoint, and pass `--backbone quilt --model /path/to/checkpoint`. Use a separate process/environment for this backbone: both upstream repositories define the `llava` Python namespace. Checkpoint/upstream compatibility and full GPU inference remain to be tested.

## Use the selector in your own code

```python
from clasp.scoring import readability, select_tokens

rho = readability(projector(patches), input_embeddings)
retained, indices = select_tokens(patches, cls_attention, rho, keep_ratio=0.1)
```

Shapes: patches `[B,N,D_visual]`, projected patches `[B,N,D_language]`, vocabulary `[V,D_language]`, attention and readability `[B,N]`. Indices are returned in raster order. For constant readability, the normalized readability gate is one, preserving CLS ranking. At least one token is retained.

For a compatible loaded LLaVA model:

```python
from clasp.clasp import install_clasp, uninstall_clasp

install_clasp(model, keep_ratio=0.1, total_patches=576)
try:
    # Run your normal model inference here.
    pass
finally:
    uninstall_clasp(model)
```

The adapter requires patch-only CLIP features and the declared patch count. Remove other installed pruners first. Cached normalized embeddings assume frozen model weights: reinstall the adapter after changing vocabulary embeddings. Tied selection scores may produce different selected indices across devices.

## Repository contents

- `clasp/`: CLASP adapter, standalone scorer and evaluation metrics.
- `models/`: LLaVA-Med and Quilt-LLaVA model wrappers.
- `scripts/`: maintained evaluation, scoring and environment commands.
- `examples/`: download-free synthetic demonstration.
- `tests/`: CPU algorithm, adapter and metric tests.
- `configs/`: CLASP token budgets.
- `docs/RELEASE_NOTES.md`: changes, provenance and reproduction scope.

The raw datasets, model weights, original prediction archives and newer rebuttal control pipelines are not bundled. This package has not been verified to recreate every final camera-ready table.

## License and citation

The original MIT `LICENSE` is preserved. Upstream code, checkpoints and datasets retain their own terms. Cite the CLASP paper when using this method; a verified bibliographic entry can be added once final publication metadata is available.
