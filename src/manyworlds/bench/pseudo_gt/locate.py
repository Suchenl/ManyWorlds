"""LocateAnything-3B (NVlabs Eagle/Embodied) text -> boxes on single frames.

Runs in an env with transformers 4.57 (the checkpoint ships remote code written for 4.57; the bench
metric env has transformers 5). Only torch / transformers / PIL are imported here.

    loc = LocateAnything()                                  # path from configs/model_paths.yaml
    boxes = loc.ground(img, "robot arm", multi=True)        # [(x0, y0, x1, y1), ...] pixels
"""

from __future__ import annotations

import os
import re

MODEL_KEY = ("metrics", "locateanything_3b")
_BOX4 = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


def parse_boxes(answer: str, width: int, height: int) -> list[tuple[float, float, float, float]]:
    """Model coordinates are integers in [0, 1000]."""
    out = []
    for m in _BOX4.finditer(answer or ""):
        x0, y0, x1, y1 = (int(g) for g in m.groups())
        if x1 <= x0 or y1 <= y0:
            continue
        out.append((x0 / 1000 * width, y0 / 1000 * height, x1 / 1000 * width, y1 / 1000 * height))
    return out


def prompt_for(phrase: str, multi: bool) -> str:
    if multi:
        return f"Locate all the instances that match the following description: {phrase}."
    return f"Locate a single instance that matches the following description: {phrase}."


class LocateAnything:
    def __init__(self, model_path: str | None = None, device: str = "cuda", mode: str = "hybrid"):
        import torch
        import transformers.utils as tu
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        if os.environ.get("LA_DISABLE_FLASH", "1") == "1":
            # the remote code imports flash_attn when it is installed; the env's flash_attn wheel is ABI-broken
            tu.is_flash_attn_2_available = lambda: False

        if model_path is None:
            from ..paths import resolve

            model_path = str(resolve(*MODEL_KEY))
        self.model_path = model_path
        self.torch = torch
        self.device = device
        self.mode = mode
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                               attn_implementation="sdpa").to(device).eval()

    def generate(self, image, question: str, max_new_tokens: int = 1024, seed: int = 0) -> str:
        torch = self.torch
        torch.manual_seed(seed)
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": question}]}]
        text = self.processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos, return_tensors="pt").to(self.device)
        with torch.no_grad():
            resp = self.model.generate(
                pixel_values=inputs["pixel_values"].to(torch.bfloat16), input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"], image_grid_hws=inputs.get("image_grid_hws"),
                tokenizer=self.tokenizer, max_new_tokens=max_new_tokens, use_cache=True,
                generation_mode=self.mode, temperature=0.7, do_sample=True, top_p=0.9,
                repetition_penalty=1.1, verbose=False)
        return resp[0] if isinstance(resp, tuple) else resp

    def ground(self, image, phrase: str, multi: bool = True, seed: int = 0) -> tuple[list, str]:
        """image: PIL RGB. Returns (boxes in pixels, raw answer)."""
        ans = self.generate(image, prompt_for(phrase, multi), seed=seed)
        if isinstance(ans, (list, tuple)):
            ans = ans[0]
        w, h = image.size
        return parse_boxes(str(ans), w, h), str(ans)
