"""Where this checkout expects to find code, models and data.

Every path is an environment variable with a default relative to this file, so the archive
runs from wherever it is unpacked. Nothing here is specific to the machine the experiments
were run on.

    CLASP_ROOT       this checkout. Holds third_party/, hf_cache/ and outputs/.
    CLASP_DATA       the benchmark images and annotations (see README, "Data").
    CLASP_HF_HOME    HuggingFace cache. Defaults to $CLASP_ROOT/hf_cache.
    CLASP_LLAVA_MED  LLaVA-Med v1.5 snapshot. Defaults to its Hugging Face model ID.
    CLASP_QUILT      Quilt-LLaVA snapshot, for the second-backbone experiment (Table 2).
    CLASP_LLAVA_15   LLaVA-1.5-7B snapshot, for the invariance check only (Section 3.2).

The third_party/ directory must contain the two upstream repositories the wrappers import
from; the README gives the two clone commands.
"""
import os

ROOT = os.environ.get("CLASP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.environ.get("CLASP_DATA", os.path.join(ROOT, "data"))

HF_HOME = os.environ.get("CLASP_HF_HOME", os.path.join(ROOT, "hf_cache"))
THIRD_PARTY = os.path.join(ROOT, "third_party")
OUTPUTS = os.environ.get("CLASP_OUTPUTS", os.path.join(ROOT, "outputs"))
RESULTS = os.path.join(OUTPUTS, "results")

LLAVA_MED = os.environ.get("CLASP_LLAVA_MED", "microsoft/llava-med-v1.5-mistral-7b")
QUILT_LLAVA = os.environ.get("CLASP_QUILT", os.path.join(THIRD_PARTY, "quilt_llava"))
LLAVA_15 = os.environ.get("CLASP_LLAVA_15", os.path.join(HF_HOME, "llava-v1.5-7b"))


def setup_hf_env():
    """Point the HuggingFace libraries at the local cache. Call before importing datasets."""
    os.environ.setdefault("HF_HOME", HF_HOME)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(HF_HOME, "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(DATA_ROOT, "hf_cache", "datasets"))
