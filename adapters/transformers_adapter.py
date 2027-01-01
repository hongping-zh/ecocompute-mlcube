"""Hugging Face Transformers + bitsandbytes reference adapter (issue #19).

Extracts the reference inference stack — model/tokenizer loading, quantization
config construction, decode-only KV-cache prefill/decode, synchronous greedy
generation, CUDA synchronization and resource cleanup — out of entrypoint.py
behind the four-operation AdapterBase contract (docs/backends.md).

All heavy engine imports (torch, transformers, bitsandbytes) stay strictly
lazy inside load() / build_quant_config(), so CPU contract tests and no-GPU
dry runs work with zero ML dependencies installed.
"""
from __future__ import annotations

import gc
import importlib.metadata
import sys

from .base import AdapterBase, GenerationResult, REFERENCE_ENGINE

# Fixed prompt repeated to reach the target context length, matching the
# reference runner so there is no corpus-dependent prompt variance.
DEFAULT_PROMPT_TEXT = "Explain in detail how large language models work."

# Supported precisions on the Transformers + bitsandbytes reference stack.
SUPPORTED_PRECISIONS = ("FP16", "NF4", "INT8")


def _pkg_version(name: str) -> str:
    """Read an installed package version without importing the package."""
    try:
        return importlib.metadata.version(name)
    except Exception:
        return ""


def build_quant_config(precision: str, *, bnb_config_cls=None, torch_module=None):
    """Build a BitsAndBytesConfig for NF4/INT8, or None for FP16.

    Raises ValueError on unsupported precisions rather than silently
    substituting FP16 or another format (docs/backends.md, rule 1).
    """
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"transformers engine supports {SUPPORTED_PRECISIONS}, "
            f"got {precision!r}")
    if precision == "FP16":
        return None
    if bnb_config_cls is None:
        from transformers import BitsAndBytesConfig as bnb_config_cls
    if precision == "NF4":
        if torch_module is None:
            import torch as torch_module
        return bnb_config_cls(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_module.float16,
        )
    return bnb_config_cls(load_in_8bit=True)


def fit_prompt_to_context_length(tok, text: str, context_length: int) -> list[int]:
    """Tokenize ``text``, then tile/truncate the ids to exactly ``context_length``.

    The measured input should span the requested context length: without this the
    fixed one-sentence prompt (~20 tokens) is measured whatever ``context_length``
    says, making the recorded value nominal rather than real.
    """
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError("tokenizer produced no tokens for the measurement prompt")
    reps = (context_length + len(ids) - 1) // len(ids)
    return (ids * reps)[:context_length]


def crop_past_key_values(cache, length: int):
    """Truncate a KV cache to its first ``length`` positions.

    ``DynamicCache.crop`` mutates newer transformers caches; older versions
    return a tuple of per-layer (key, value) tensors, which is rebuilt here.
    Any other cache type is unsupported: failing loudly is safer than silently
    decoding from an unrewound cache.
    """
    if cache is None:
        return cache
    crop = getattr(cache, "crop", None)
    if callable(crop):
        crop(length)
        return cache
    if isinstance(cache, tuple):
        cropped = []
        for layer in cache:
            if isinstance(layer, (tuple, list)):
                cropped.append(tuple(
                    t[:, :, :length, :] if getattr(t, "ndim", None) == 4 else t
                    for t in layer))
            else:
                cropped.append(layer)
        return tuple(cropped)
    raise TypeError(
        "unsupported KV cache type for cropping: %s"
        % type(cache).__name__)


def prefill_for_decode(model, input_ids, attention_mask):
    """Prefill the prompt once and return (kv_cache, first-greedy-token seed).

    The prefill is deliberately outside the power-sampler window: the measured
    loop only consumes the cached prefix and decodes new tokens.
    """
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    cache = getattr(out, "past_key_values", None)
    if cache is None:
        raise RuntimeError("model did not return a KV cache (use_cache=True)")
    seed = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return cache, seed


def decode_cached(model, cache, seed_token, prompt_len, tokens, batch_size, torch_module):
    """Generate exactly ``tokens`` greedy tokens per sequence from a cached prompt.

    The prefill's greedy argmax is the first generated token, so only
    ``tokens - 1`` further forward passes are needed. Each step feeds one new
    token with explicit position_ids/attention_mask, matching a single-stream
    ``model.generate`` decode pass without re-running the prompt prefill. The
    cache is rewound to ``prompt_len`` first so repeated iterations all decode
    from the same prefill state. Returns ``(cache, last_token, tokens_generated)``.
    """
    cache = crop_past_key_values(cache, prompt_len)
    next_token = seed_token
    steps = max(int(tokens) - 1, 0)
    for step in range(steps):
        position_ids = torch_module.full(
            (batch_size, 1), prompt_len + step, dtype=torch_module.long,
            device=next_token.device)
        attention_mask = torch_module.ones(
            (batch_size, prompt_len + step + 1), dtype=torch_module.long,
            device=next_token.device)
        out = model(input_ids=next_token, attention_mask=attention_mask,
                    position_ids=position_ids, past_key_values=cache,
                    use_cache=True)
        cache = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return cache, next_token, max(int(tokens), 0) * int(batch_size)


def _to_device(tensor, device):
    to_fn = getattr(tensor, "to", None)
    return to_fn(device) if callable(to_fn) else tensor


def _row_to_ids(row) -> list[int]:
    if hasattr(row, "tolist"):
        return list(row.tolist())
    return list(row)


class TransformersAdapter(AdapterBase):
    """Reference Hugging Face Transformers + bitsandbytes adapter.

    Registry name: ``transformers``.

    Optional constructor overrides (``torch_module``, ``auto_model_cls``,
    ``auto_tokenizer_cls``, ``bnb_config_cls``) allow CPU contract tests to
    exercise load/generate/decode/synchronize/close without torch or a GPU.
    """

    engine_name = REFERENCE_ENGINE
    SUPPORTED_PRECISIONS = SUPPORTED_PRECISIONS

    def __init__(self, *, device: str = "cuda", torch_module=None,
                 auto_model_cls=None, auto_tokenizer_cls=None,
                 bnb_config_cls=None):
        self.engine_version = _pkg_version("transformers")
        self.device = device
        self._torch_override = torch_module
        self._auto_model_cls = auto_model_cls
        self._auto_tokenizer_cls = auto_tokenizer_cls
        self._bnb_config_cls = bnb_config_cls

        self.torch = None
        self.tokenizer = None
        self.model = None
        self.loaded = False
        self.closed = False
        self.sync_count = 0
        self._model_name: str | None = None
        self._precision: str | None = None
        self._cache = None
        self._seed_token = None
        self._prompt_len = 0
        self._batch_size = 1

    def _resolve_deps(self):
        torch_mod = self._torch_override
        if torch_mod is None:
            import torch as torch_mod
        auto_model = self._auto_model_cls
        auto_tok = self._auto_tokenizer_cls
        if auto_model is None or auto_tok is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            if auto_model is None:
                auto_model = AutoModelForCausalLM
            if auto_tok is None:
                auto_tok = AutoTokenizer
        return torch_mod, auto_model, auto_tok

    def load(self, model_name: str, precision: str):
        """Validate precision, lazily import dependencies, and load model."""
        if precision not in self.SUPPORTED_PRECISIONS:
            raise ValueError(
                f"transformers engine supports {self.SUPPORTED_PRECISIONS}, "
                f"got {precision!r}")

        torch_mod, auto_model, auto_tok = self._resolve_deps()
        self.torch = torch_mod
        try:
            tok = auto_tok.from_pretrained(model_name)
            if getattr(tok, "pad_token", None) is None:
                tok.pad_token = getattr(tok, "eos_token", None)
            kwargs = {"torch_dtype": torch_mod.float16, "device_map": self.device}
            qc = build_quant_config(
                precision,
                bnb_config_cls=self._bnb_config_cls,
                torch_module=torch_mod,
            )
            if qc is not None:
                kwargs["quantization_config"] = qc
            model = auto_model.from_pretrained(model_name, **kwargs)
            model.eval()
        except Exception:
            self.close()
            raise

        self.tokenizer = tok
        self.model = model
        self._model_name = model_name
        self._precision = precision
        self._cache = None
        self._seed_token = None
        self._prompt_len = 0
        self._batch_size = 1
        self.loaded = True
        self.closed = False
        return self

    def generate(self, prompts, tokens: int) -> GenerationResult:
        """Synchronous greedy decode of ``tokens`` new tokens per prompt."""
        if not self.loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("generate() called before load()")
        if tokens < 1:
            raise ValueError("tokens must be >= 1")
        prompt_list = list(prompts)
        if not prompt_list:
            return GenerationResult([], 0)

        enc = self.tokenizer(prompt_list, return_tensors="pt", padding=True)
        input_ids = _to_device(enc["input_ids"], self.device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = _to_device(attention_mask, self.device)

        prompt_width = int(input_ids.shape[1])
        gen_kwargs = {
            "input_ids": input_ids,
            "min_new_tokens": int(tokens),
            "max_new_tokens": int(tokens),
            "do_sample": False,
        }
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask

        with self.torch.no_grad():
            out_ids = self.model.generate(**gen_kwargs)

        texts: list[str] = []
        new_tokens = 0
        for row in out_ids:
            seq = _row_to_ids(row)[prompt_width:]
            new_tokens += len(seq)
            texts.append(self.tokenizer.decode(seq, skip_special_tokens=True))
        return GenerationResult(texts, new_tokens)

    # -- Protocol v1.2 decode-only KV-cache helpers -------------------------

    def clamp_context_length(self, context_length: int) -> int:
        """Clamp context_length to model.config.max_position_embeddings (A5)."""
        max_pos = getattr(getattr(self.model, "config", None),
                          "max_position_embeddings", None)
        if max_pos and context_length > max_pos:
            print("[ecocompute-mlcube] context_length=%d exceeds the model's maximum "
                  "(%d); clamping to %d" % (context_length, max_pos, max_pos),
                  file=sys.stderr)
            return int(max_pos)
        return int(context_length)

    def prepare_decode(self, prompt_text: str, context_length: int,
                       batch_size: int) -> int:
        """Prefill the fixed prompt once outside the measurement window.

        Returns the effective (possibly clamped) context_length.
        """
        if not self.loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("prepare_decode() called before load()")
        effective_ctx = self.clamp_context_length(context_length)
        ids = fit_prompt_to_context_length(self.tokenizer, prompt_text, effective_ctx)
        input_ids = _to_device(
            self.torch.tensor([ids] * int(batch_size), dtype=self.torch.long),
            self.device,
        )
        attention_mask = self.torch.ones_like(input_ids)
        self._prompt_len = int(input_ids.shape[1])
        self._batch_size = int(batch_size)
        with self.torch.no_grad():
            self._cache, self._seed_token = prefill_for_decode(
                self.model, input_ids, attention_mask)
        return effective_ctx

    def decode_cached_step(self, tokens: int) -> int:
        """Decode ``tokens`` greedy tokens per sequence from the cached prefix."""
        if not self.loaded or self.model is None:
            raise RuntimeError("decode_cached_step() called before load()")
        if self._cache is None or self._seed_token is None:
            raise RuntimeError("decode_cached_step() called before prepare_decode()")
        with self.torch.no_grad():
            self._cache, _, new_tokens = decode_cached(
                self.model, self._cache, self._seed_token,
                self._prompt_len, tokens, self._batch_size, self.torch)
        return new_tokens

    def rewind_cache(self) -> None:
        """Rewind the KV cache back to the prefilled prompt length."""
        if self._cache is not None:
            self._cache = crop_past_key_values(self._cache, self._prompt_len)

    def synchronize(self):
        """Wait for all CUDA work submitted by PyTorch / Transformers."""
        self.sync_count += 1
        cuda = getattr(self.torch, "cuda", None) if self.torch is not None else None
        if cuda is None:
            return
        sync_fn = getattr(cuda, "synchronize", None)
        if not callable(sync_fn):
            return
        is_avail = getattr(cuda, "is_available", None)
        if callable(is_avail) and not is_avail():
            return
        sync_fn()

    def close(self):
        """Release model, tokenizer, KV cache and GPU memory (idempotent)."""
        self._cache = None
        self._seed_token = None
        self._prompt_len = 0
        self.model = None
        self.tokenizer = None
        self.loaded = False
        self.closed = True
        gc.collect()
        cuda = getattr(self.torch, "cuda", None) if self.torch is not None else None
        if cuda is not None:
            empty_cache = getattr(cuda, "empty_cache", None)
            if callable(empty_cache):
                try:
                    is_avail = getattr(cuda, "is_available", None)
                    if not callable(is_avail) or is_avail():
                        empty_cache()
                except Exception:
                    pass
