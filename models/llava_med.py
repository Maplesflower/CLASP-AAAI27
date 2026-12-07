"""Reusable LLaVA-Med inference wrapper.

Loads once. Subclass / patch to inject pruners.
"""
import os, sys, time
from typing import List, Tuple
import torch
from PIL import Image

from clasp.paths import THIRD_PARTY, LLAVA_MED
sys.path.insert(0, f"{THIRD_PARTY}/LLaVA-Med")

from llava.model.language_model.llava_mistral import LlavaMistralForCausalLM
from llava.mm_utils import process_images, tokenizer_image_token
from llava.constants import (
    IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN,
)
from llava.conversation import conv_templates
from transformers import AutoTokenizer


SNAPSHOT = LLAVA_MED


class LlavaMedInferencer:
    def __init__(self, snapshot: str = SNAPSHOT, device: str = "cuda:0",
                 conv_mode: str = "mistral_instruct"):
        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise RuntimeError("Full-model inference requires a CUDA device, e.g. cuda:0")
        self.snapshot = snapshot
        self.device = device
        self.conv_mode = conv_mode

        print(f"[LlavaMed] loading from {snapshot}", flush=True)
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=False)
        self.model = LlavaMistralForCausalLM.from_pretrained(
            snapshot,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map={"": int(device.split(":")[-1])} if device.startswith("cuda:") else "auto",
        )
        vt = self.model.get_vision_tower()
        if not vt.is_loaded:
            vt.load_model()
        vt.to(device=device, dtype=torch.float16)
        self.image_processor = vt.image_processor
        self.model.eval()
        print(f"[LlavaMed] loaded in {time.time()-t0:.1f}s  "
              f"GPU mem={torch.cuda.memory_allocated(int(device.split(':')[-1]))/1e9:.2f}GB",
              flush=True)

    def _build_prompt(self, question: str) -> str:
        conv = conv_templates[self.conv_mode].copy()
        if getattr(self.model.config, "mm_use_im_start_end", False):
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + question
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + question
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    @torch.inference_mode()
    def infer(self, image: Image.Image, question: str, max_new_tokens: int = 128) -> dict:
        """Run one VQA inference. Returns dict with answer + metrics."""
        image = image.convert("RGB")
        prompt = self._build_prompt(question)
        input_ids = tokenizer_image_token(
            prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(self.device)
        image_tensor = process_images([image], self.image_processor, self.model.config).to(
            self.device, dtype=torch.float16
        )

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        output_ids = self.model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image.size],
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0

        # LLaVA-Med's generate returns ONLY newly generated tokens
        # (does not include input prefix). Decode directly.
        new_tokens = output_ids[0]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        return {
            "answer": answer,
            "latency_s": round(elapsed, 3),
            "input_tokens": int(input_ids.shape[1]),
            "output_tokens": int(new_tokens.shape[0]),
            "image_size": list(image.size),
        }
