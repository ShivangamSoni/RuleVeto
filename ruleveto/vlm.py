"""Loading a VLM and reading its Yes/No answers from the first output token.

For a prompt with question q, the answer score is

    pi_q(m) = sigmoid(l_Y - l_N),   l_A = log sum_{v in A} P(first token = v)

where Y and N hold "Yes" and "No" in lower, title and upper case. The scorers also return the Yes/No mass
exp(l_Y) + exp(l_N), the share of the first-token probability that went to any Yes or No token.

Both scorers encode the image and the shared start of a meme's prompts once and continue every question from that
cached prefix, in batches of at most `max_batch` questions.
"""
from __future__ import annotations

import copy
import math

import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

# The model revisions the paper used.
MODELS = {
    "qwen": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    "internvl": ("OpenGVLab/InternVL3_5-4B-HF", "6bd4487402110ef9889ba50eb7aefeb302526fed"),
}


def offload_device_map(model_id: str, revision: str, offload_layers: int) -> dict:
    """Device map that keeps the last `offload_layers` decoder layers in CPU memory and everything else on the GPU.

    Accelerate still runs the offloaded layers on the GPU, copying their weights over for each forward pass, so the
    arithmetic is the same as with the whole model on the GPU; only memory use changes.
    """
    from accelerate import init_empty_weights

    cfg = AutoConfig.from_pretrained(model_id, revision=revision)
    with init_empty_weights():
        m = AutoModelForImageTextToText.from_config(cfg)
    lm = m.model.language_model
    n = len(lm.layers)
    if not 0 <= offload_layers < n:
        raise ValueError(f"offload_layers must be in [0, {n - 1}]")
    dm = {name: 0 for name, _ in m.named_children() if name != "model"}
    dm.update({f"model.{name}": 0 for name, _ in m.model.named_children() if name != "language_model"})
    dm.update({f"model.language_model.{name}": 0 for name, _ in lm.named_children() if name != "layers"})
    for i in range(n):
        dm[f"model.language_model.layers.{i}"] = "cpu" if i >= n - offload_layers else 0
    names = [k for k, _ in m.named_parameters()] + [k for k, _ in m.named_buffers()]
    missing = [k for k in names if not any(k == p or k.startswith(p + ".") for p in dm)]
    if missing:
        raise RuntimeError(f"device map misses {missing[:5]}")
    return dm


def load_vlm(model: str = "qwen", offload_layers: int = 0):
    """The model in bfloat16 on the first GPU, without quantization. Returns (model, processor, revision)."""
    model_id, revision = MODELS[model]
    device_map = offload_device_map(model_id, revision, offload_layers) if offload_layers else "cuda:0"
    vlm = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16,
                                                      device_map=device_map)
    vlm.eval()
    vlm._input_device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    processor.tokenizer.padding_side = "left"
    return vlm, processor, revision


def load_image(path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def blank_image() -> Image.Image:
    """The picture shown for answers without the picture: 448 x 448 pixels of grey (RGB 128, 128, 128)."""
    return Image.new("RGB", (448, 448), (128, 128, 128))


def token_ids(tokenizer, words) -> list[int]:
    """Ids of the words that are a single token."""
    ids = []
    for w in words:
        t = tokenizer.encode(w, add_special_tokens=False)
        if len(t) == 1:
            ids.append(t[0])
    return sorted(set(ids))


class _YesNo:
    def __init__(self, model, processor, max_batch: int = 8):
        self.model, self.processor = model, processor
        self.dev = getattr(model, "_input_device", None) or model.device
        self.max_batch = max_batch
        tok = processor.tokenizer
        self.yes = token_ids(tok, ["Yes", "yes", "YES"])
        self.no = token_ids(tok, ["No", "no", "NO"])
        if not self.yes or not self.no:
            raise RuntimeError("Yes/No are not single tokens for this tokenizer")

    def yes_no(self, last_logits: torch.Tensor) -> tuple[list[float], list[float]]:
        """Answer score and Yes/No mass from the logits of the answer position."""
        logp = torch.log_softmax(last_logits.float(), dim=-1)
        ly = torch.logsumexp(logp[:, self.yes], dim=-1)
        ln = torch.logsumexp(logp[:, self.no], dim=-1)
        return torch.sigmoid(ly - ln).tolist(), (torch.exp(ly) + torch.exp(ln)).tolist()

    @staticmethod
    def _common_prefix(ids: list[torch.Tensor]) -> int:
        n = min(len(x) for x in ids)
        k = 0
        while k < n and all(x[k] == ids[0][k] for x in ids[1:]):
            k += 1
        return k

    @staticmethod
    def _right_padded(suffixes: list[torch.Tensor], pad: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Questions continue after the prefix; right padding keeps pad tokens after every real token."""
        b, n = len(suffixes), max(len(s) for s in suffixes)
        ids = torch.full((b, n), pad, dtype=torch.long)
        mask = torch.zeros((b, n), dtype=torch.long)
        for i, s in enumerate(suffixes):
            ids[i, :len(s)] = s
            mask[i, :len(s)] = 1
        return ids, mask


class YesNoScorer(_YesNo):
    """Qwen3-VL scorer. Qwen3-VL places text and image tokens with multimodal rotary positions (M-RoPE), so the
    positions of the continued questions are set from the offset the model computed for the prefix."""

    def _chat_texts(self, prompts: list[str]) -> list[str]:
        msgs = [[{"role": "user", "content": [{"type": "image", "image": None}, {"type": "text", "text": p}]}]
                for p in prompts]
        return [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]

    @torch.inference_mode()
    def score_full(self, image: Image.Image, prompts: list[str]) -> tuple[list[float], list[float]]:
        """Reference: every prompt as a full, left-padded row (the image is encoded once per prompt)."""
        x = self.processor(text=self._chat_texts(prompts), images=[image] * len(prompts), return_tensors="pt",
                           padding=True).to(self.dev)
        out = self.model(**x, logits_to_keep=1)
        self.model.model.rope_deltas = None
        return self.yes_no(out.logits[:, -1, :])

    @torch.inference_mode()
    def __call__(self, image: Image.Image, prompts: list[str]) -> tuple[list[float], list[float]]:
        dev = self.dev
        encs = [self.processor(text=[t], images=[image], return_tensors="pt") for t in self._chat_texts(prompts)]
        ids = [e["input_ids"][0] for e in encs]
        P = self._common_prefix(ids)
        img_pos = (encs[0]["mm_token_type_ids"][0] != 0).nonzero()
        if P >= min(len(x) for x in ids) or len(img_pos) == 0 or img_pos.max().item() >= P:
            return self.score_full(image, prompts)       # the prefix must hold the whole image
        e0 = encs[0]
        out = self.model(input_ids=e0["input_ids"][:, :P].to(dev),
                         attention_mask=torch.ones(1, P, dtype=torch.long, device=dev),
                         pixel_values=e0["pixel_values"].to(dev), image_grid_thw=e0["image_grid_thw"].to(dev),
                         mm_token_type_ids=e0["mm_token_type_ids"][:, :P].to(dev), use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        delta = self.model.model.rope_deltas.to(dev)        # text position -> M-RoPE position
        suffixes = [x[P:] for x in ids]
        chunks = [suffixes[i:i + self.max_batch] for i in range(0, len(suffixes), self.max_batch)]
        pad = self.processor.tokenizer.pad_token_id
        p_out, m_out = [], []
        for suf in chunks:
            B = len(suf)
            suf_ids, suf_mask = self._right_padded(suf, pad)
            L = suf_ids.shape[1]
            c = cache if len(chunks) == 1 else copy.deepcopy(cache)
            c.batch_repeat_interleave(B)
            text_pos = (P + torch.arange(L)).view(1, L).expand(B, L).to(dev)
            position_ids = torch.cat([text_pos[None], (text_pos + delta)[None].expand(3, B, L)], dim=0)
            out = self.model(input_ids=suf_ids.to(dev),
                             attention_mask=torch.cat([torch.ones(B, P, dtype=torch.long), suf_mask], 1).to(dev),
                             position_ids=position_ids, past_key_values=c, use_cache=True, logits_to_keep=L)
            last = torch.tensor([len(s) - 1 for s in suf], device=dev)
            p, m = self.yes_no(out.logits[torch.arange(B, device=dev), last, :])
            p_out += p
            m_out += m
            del out, c
        self.model.model.rope_deltas = None
        return p_out, m_out


class GenericYesNoScorer(_YesNo):
    """Scorer for models with ordinary one-dimensional positions, such as InternVL3.5.

    InternVL's processor tiles large images; one 448 x 448 tile (`image_kwargs={"crop_to_patches": False}`) keeps
    every meme within an 8 GB GPU.
    """

    def __init__(self, model, processor, max_batch: int = 8, image_kwargs: dict | None = None):
        super().__init__(model, processor, max_batch)
        self.image_kwargs = dict(image_kwargs or {})
        self.image_token_id = getattr(model.config, "image_token_id", None)
        if self.image_token_id is None:
            raise RuntimeError("the model config has no image_token_id")
        self.image_tokens = None

    def _chat_texts(self, prompts: list[str]) -> list[str]:
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}] for p in prompts]
        return [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]

    def _encode(self, image, text: str) -> dict:
        e = self.processor(text=[text], images=[image], return_tensors="pt", **self.image_kwargs)
        self.image_tokens = int((e["input_ids"][0] == self.image_token_id).sum())
        return e

    @torch.inference_mode()
    def score_full(self, image, prompts: list[str]) -> tuple[list[float], list[float]]:
        """Reference: one full forward pass per question."""
        p_out, m_out = [], []
        for t in self._chat_texts(prompts):
            out = self.model(**self._encode(image, t).to(self.dev), logits_to_keep=1)
            p, m = self.yes_no(out.logits[:, -1, :])
            p_out += p
            m_out += m
        return p_out, m_out

    @torch.inference_mode()
    def __call__(self, image, prompts: list[str]) -> tuple[list[float], list[float]]:
        dev = self.dev
        encs = [self._encode(image, t) for t in self._chat_texts(prompts)]
        ids = [e["input_ids"][0] for e in encs]
        P = self._common_prefix(ids)
        img_pos = (ids[0] == self.image_token_id).nonzero()
        if P >= min(len(x) for x in ids) or len(img_pos) == 0 or img_pos.max().item() >= P:
            return self.score_full(image, prompts)
        e0 = encs[0]
        extra = {k: v.to(dev) for k, v in e0.items() if k not in ("input_ids", "attention_mask")}
        out = self.model(input_ids=e0["input_ids"][:, :P].to(dev),
                         attention_mask=torch.ones(1, P, dtype=torch.long, device=dev),
                         use_cache=True, logits_to_keep=1, **extra)
        cache = out.past_key_values
        suffixes = [x[P:] for x in ids]
        chunks = [suffixes[i:i + self.max_batch] for i in range(0, len(suffixes), self.max_batch)]
        pad = self.processor.tokenizer.pad_token_id
        if pad is None:
            pad = self.processor.tokenizer.eos_token_id
        p_out, m_out = [], []
        for suf in chunks:
            B = len(suf)
            suf_ids, suf_mask = self._right_padded(suf, pad)
            L = suf_ids.shape[1]
            c = copy.deepcopy(cache)
            c.batch_repeat_interleave(B)
            pos = (P + torch.arange(L)).view(1, L).expand(B, L).to(dev)
            out = self.model(input_ids=suf_ids.to(dev),
                             attention_mask=torch.cat([torch.ones(B, P, dtype=torch.long), suf_mask], 1).to(dev),
                             position_ids=pos, cache_position=P + torch.arange(L, device=dev),
                             past_key_values=c, use_cache=True, logits_to_keep=L)
            last = torch.tensor([len(s) - 1 for s in suf], device=dev)
            p, m = self.yes_no(out.logits[torch.arange(B, device=dev), last, :])
            p_out += p
            m_out += m
            del out, c
        return p_out, m_out


def check_against_full(scorer, image, prompts: list[str], max_dlogit: float = 0.5,
                       max_mean_dlogit: float = 0.25) -> dict:
    """Compare cached-prefix scoring with full scoring on one meme.

    bfloat16 logits are coarse (a step of 0.125 at the size of these logits), so the check is on the log-odds: no
    answer may move by more than `max_dlogit` and the mean move must stay below `max_mean_dlogit`. Wrong cache
    positions move answers far more.
    """
    def lo(p):
        p = min(max(p, 1e-7), 1 - 1e-7)
        return math.log(p / (1 - p))
    a, _ = scorer(image, prompts)
    b, _ = scorer.score_full(image, prompts)
    dl = [abs(lo(x) - lo(y)) for x, y in zip(a, b)]
    r = {"max_abs_dlogodds": max(dl), "mean_abs_dlogodds": sum(dl) / len(dl),
         "max_abs_dp": max(abs(x - y) for x, y in zip(a, b))}
    if r["max_abs_dlogodds"] > max_dlogit or r["mean_abs_dlogodds"] > max_mean_dlogit:
        raise RuntimeError(f"cached-prefix scores differ from full scoring: {r}")
    return r
