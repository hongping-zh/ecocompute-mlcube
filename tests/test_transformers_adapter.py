"""Contract and runner-wiring tests for TransformersAdapter (issue #19).

Exercises adapters/transformers_adapter.py and entrypoint.py --backend / YAML
forwarding strictly on CPU with zero GPU, zero downloads, and lazy ML imports.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
import types
from pathlib import Path

import jsonschema
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import entrypoint as ecc  # noqa: E402
from adapters import (  # noqa: E402
    AdapterBase,
    GenerationResult,
    REFERENCE_ENGINE,
    TransformersAdapter,
    load_adapter,
    verify,
)
from adapters import fake as fake_mod  # noqa: E402
from adapters.transformers_adapter import build_quant_config  # noqa: E402

SCHEMA = json.loads((REPO / "schema" / "energy.schema.json").read_text())


# --- minimal CPU fakes for torch / transformers / NVML ----------------------

class _FakeTensor:
    def __init__(self, rows, device="cuda"):
        self._rows = [list(r) for r in rows]
        self.device = device
        self.shape = (len(self._rows), len(self._rows[0]) if self._rows else 0)

    def to(self, device):
        return _FakeTensor(self._rows, device=device)

    def __iter__(self):
        return iter(self._rows)

    def tolist(self):
        return [list(r) for r in self._rows]


class _FakeLogits:
    def __init__(self, batch_size, next_id=7):
        self._batch = batch_size
        self._next_id = next_id

    def __getitem__(self, _idx):
        return self

    def argmax(self, dim=-1, keepdim=True):
        return _FakeTensor([[self._next_id] for _ in range(self._batch)])


class _FakeCache:
    def __init__(self, length):
        self.length = length
        self.crops = []

    def crop(self, length):
        self.crops.append(length)
        self.length = length


class _FakeTorch:
    float16 = "torch.float16"
    long = "torch.long"

    def __init__(self):
        self.sync_calls = 0
        self.empty_cache_calls = 0

        class _Cuda:
            def __init__(inner_self):
                inner_self.available = True

            def is_available(inner_self):
                return inner_self.available

            def synchronize(inner_self):
                self.sync_calls += 1

            def empty_cache(inner_self):
                self.empty_cache_calls += 1

        self.cuda = _Cuda()

    @contextlib.contextmanager
    def no_grad(self):
        yield

    def tensor(self, data, dtype=None):
        return _FakeTensor(data)

    def ones_like(self, tensor):
        return _FakeTensor([[1] * tensor.shape[1] for _ in range(tensor.shape[0])],
                           device=tensor.device)

    def full(self, shape, fill_value, dtype=None, device="cuda"):
        return _FakeTensor([[fill_value] * shape[1] for _ in range(shape[0])],
                           device=device)

    def ones(self, shape, dtype=None, device="cuda"):
        return _FakeTensor([[1] * shape[1] for _ in range(shape[0])],
                           device=device)


class _FakeBnbConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeHFTokenizer:
    """Whitespace-word HF-like tokenizer implementing __call__, encode, decode."""

    def __init__(self, *, pad_token=None, eos_token="<eos>"):
        self.pad_token = pad_token
        self.eos_token = eos_token
        self._vocab = {"<pad>": 0, "<eos>": 1, "<gen>": 2}

    def _id(self, word: str) -> int:
        if word not in self._vocab:
            self._vocab[word] = len(self._vocab)
        return self._vocab[word]

    def encode(self, text: str) -> list[int]:
        return [self._id(w) for w in text.split()]

    def decode(self, ids, skip_special_tokens=True) -> str:
        rev = {i: w for w, i in self._vocab.items()}
        words = []
        for idx in ids:
            w = rev.get(int(idx), "<gen>")
            if skip_special_tokens and w in ("<pad>", "<eos>"):
                continue
            words.append(w)
        return " ".join(words)

    def __call__(self, text_or_list, add_special_tokens=True,
                 return_tensors=None, padding=False):
        if isinstance(text_or_list, str):
            return {"input_ids": self.encode(text_or_list)}
        encoded = [self.encode(t) for t in text_or_list]
        width = max((len(seq) for seq in encoded), default=0)
        padded = [seq + [0] * (width - len(seq)) for seq in encoded]
        mask = [[1] * len(seq) + [0] * (width - len(seq)) for seq in encoded]
        return {
            "input_ids": _FakeTensor(padded, device="cpu"),
            "attention_mask": _FakeTensor(mask, device="cpu"),
        }


class _FakeHFModel:
    def __init__(self, *, max_position_embeddings=2048, fail_on_generate=False,
                 fail_on_decode=False):
        self.config = types.SimpleNamespace(
            max_position_embeddings=max_position_embeddings)
        self.eval_called = False
        self.generate_calls = []
        self.forward_calls = 0
        self.fail_on_generate = fail_on_generate
        self.fail_on_decode = fail_on_decode

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, *, input_ids, min_new_tokens, max_new_tokens,
                 do_sample=False, attention_mask=None):
        assert min_new_tokens == max_new_tokens
        assert do_sample is False
        self.generate_calls.append({
            "batch": input_ids.shape[0],
            "prompt_width": input_ids.shape[1],
            "tokens": max_new_tokens,
        })
        if self.fail_on_generate:
            raise RuntimeError("simulated generation OOM")
        rows = [list(r) + [2] * max_new_tokens for r in input_ids]
        return _FakeTensor(rows, device=input_ids.device)

    def __call__(self, *, input_ids, attention_mask, use_cache=True,
                 position_ids=None, past_key_values=None):
        self.forward_calls += 1
        if past_key_values is None:
            # Prefill pass
            cache = _FakeCache(input_ids.shape[1])
            return types.SimpleNamespace(
                past_key_values=cache,
                logits=_FakeLogits(input_ids.shape[0], next_id=2),
            )
        if self.fail_on_decode:
            raise RuntimeError("simulated decode failure")
        past_key_values.length += 1
        return types.SimpleNamespace(
            past_key_values=past_key_values,
            logits=_FakeLogits(input_ids.shape[0], next_id=2),
        )


def _make_fake_adapter(*, max_position_embeddings=2048,
                       fail_on_model_load=False,
                       fail_on_generate=False,
                       fail_on_decode=False):
    torch_mod = _FakeTorch()
    tok_instance = _FakeHFTokenizer(pad_token=None, eos_token="<eos>")
    model_instance = _FakeHFModel(
        max_position_embeddings=max_position_embeddings,
        fail_on_generate=fail_on_generate,
        fail_on_decode=fail_on_decode,
    )
    recorded = {"tok_calls": [], "model_calls": []}

    class _AutoTok:
        @classmethod
        def from_pretrained(cls, model_name):
            recorded["tok_calls"].append(model_name)
            return tok_instance

    class _AutoModel:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            recorded["model_calls"].append((model_name, kwargs))
            if fail_on_model_load:
                raise RuntimeError("simulated model load failure")
            return model_instance

    adapter = TransformersAdapter(
        device="cuda",
        torch_module=torch_mod,
        auto_model_cls=_AutoModel,
        auto_tokenizer_cls=_AutoTok,
        bnb_config_cls=_FakeBnbConfig,
    )
    return adapter, torch_mod, tok_instance, model_instance, recorded


class _FakePowerSampler:
    """Deterministic PowerSampler substitute for runner tests (no threads)."""

    instances = []

    def __init__(self, handle, hz=15.0, temp_reader=None, give_up_after=5):
        self.handle = handle
        self.hz = hz
        self.temp_reader = temp_reader
        self.give_up_after = give_up_after
        self.started = False
        self.stopped = False
        self.error = None
        self.dropped = 0
        self.temps = [(0.05, 52)] if temp_reader else []
        self.samples = [(0.0, 100.0), (0.05, 100.0), (0.10, 100.0)]
        self._tick = 0.0
        _FakePowerSampler.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def elapsed(self):
        self._tick += 0.01
        return round(self._tick, 3)

    def energy_joules(self):
        j = 0.0
        for (t1, w1), (t2, w2) in zip(self.samples, self.samples[1:]):
            j += (w1 + w2) / 2.0 * (t2 - t1)
        return j

    def avg_watts(self):
        return sum(w for _, w in self.samples) / len(self.samples)


def _ns(**over):
    base = dict(
        parameters_file=None, output_dir=".", model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        model=None, backend=None, precision="NF4", gpu_arch="ada", batch_size=1,
        params_b=1.1, tokens=256, iterations=10, warmup=2, sample_rate_hz=10,
        context_length=2048, thermal_mode=None, arm_order=None, arm_seed=None,
        cooldown_max_s=None, quality_text=None, quality_seq_len=None,
        no_quality_probe=True, power_trace=False, dry_run=True,
        prefetch=False, share=False, api_base=ecc.DEFAULT_API_BASE,
        site=ecc.DEFAULT_SITE,
    )
    base.update(over)
    return argparse.Namespace(**base)


# --- 1. Registration & lazy import behavior ---------------------------------

def test_transformers_adapter_registration():
    adapter = load_adapter("transformers")
    assert isinstance(adapter, AdapterBase)
    assert isinstance(adapter, TransformersAdapter)
    assert adapter.engine_name == REFERENCE_ENGINE == "transformers"
    assert not adapter.loaded
    assert not adapter.closed


def test_lazy_imports_need_no_torch_or_transformers():
    """Importing adapters and instantiating TransformersAdapter must work under
    python -S (no site-packages, no torch, no transformers, no bitsandbytes)."""
    code = "\n".join([
        "import sys",
        f"sys.path.insert(0, {str(REPO)!r})",
        "import adapters",
        "a = adapters.load_adapter('transformers')",
        "assert a.engine_name == 'transformers'",
        "assert 'torch' not in sys.modules",
        "assert 'transformers' not in sys.modules",
        "assert 'bitsandbytes' not in sys.modules",
        "try:",
        "    a.load('any/model', 'GGUF-Q4_K_M')",
        "    raise AssertionError('expected ValueError')",
        "except ValueError:",
        "    pass",
        "assert 'torch' not in sys.modules",
        "assert 'transformers' not in sys.modules",
    ])
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# --- 2. Precision validation & quant config ---------------------------------

@pytest.mark.parametrize("bad_precision", ["GGUF-Q4_K_M", "Q4_0", "FP8", "BF16", ""])
def test_unsupported_precision_rejected_before_any_import_or_download(bad_precision):
    adapter, _torch, _tok, _model, recorded = _make_fake_adapter()
    with pytest.raises(ValueError, match="transformers engine supports"):
        adapter.load("TinyLlama/TinyLlama-1.1B-Chat-v1.0", bad_precision)
    assert not adapter.loaded
    assert recorded["tok_calls"] == []
    assert recorded["model_calls"] == []


def test_build_quant_config_variants():
    torch_mod = _FakeTorch()
    assert build_quant_config("FP16", bnb_config_cls=_FakeBnbConfig,
                              torch_module=torch_mod) is None

    nf4 = build_quant_config("NF4", bnb_config_cls=_FakeBnbConfig,
                             torch_module=torch_mod)
    assert nf4.kwargs == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch_mod.float16,
    }

    int8 = build_quant_config("INT8", bnb_config_cls=_FakeBnbConfig,
                              torch_module=torch_mod)
    assert int8.kwargs == {"load_in_8bit": True}

    with pytest.raises(ValueError, match="transformers engine supports"):
        build_quant_config("Q4_K_M", bnb_config_cls=_FakeBnbConfig,
                           torch_module=torch_mod)


# --- 3. Four-operation contract & A1/A2 token accounting --------------------

@pytest.mark.parametrize("precision,has_qc", [
    ("FP16", False),
    ("NF4", True),
    ("INT8", True),
])
def test_load_wires_quant_config_pad_token_and_eval(precision, has_qc):
    adapter, torch_mod, tok, model, recorded = _make_fake_adapter()
    with adapter:
        adapter.load("demo/model-1b", precision)
        assert adapter.loaded
        assert not adapter.closed
        assert tok.pad_token == "<eos>"
        assert model.eval_called
        assert recorded["tok_calls"] == ["demo/model-1b"]
        assert len(recorded["model_calls"]) == 1
        name, kwargs = recorded["model_calls"][0]
        assert name == "demo/model-1b"
        assert kwargs["torch_dtype"] == torch_mod.float16
        assert kwargs["device_map"] == "cuda"
        assert ("quantization_config" in kwargs) is has_qc
    # Context manager __exit__ closes cleanly.
    assert adapter.closed and not adapter.loaded
    assert adapter.model is None and adapter.tokenizer is None
    assert torch_mod.empty_cache_calls == 1


def test_generate_excludes_prompt_tokens_and_passes_a1_a2():
    adapter, torch_mod, tok, model, _ = _make_fake_adapter()
    with pytest.raises(RuntimeError, match="before load"):
        adapter.generate(["hello world"], tokens=4)

    adapter.load("demo/model-1b", "NF4")
    with pytest.raises(ValueError, match="tokens must be >= 1"):
        adapter.generate(["hello world"], tokens=0)

    empty = adapter.generate([], tokens=4)
    assert empty.texts == [] and empty.new_tokens == 0

    prompts = ["the quick brown fox", "jumps over the lazy dog"]
    # Acceptance A1: canonical prompt-token count equals exact sum
    prompt_count = sum(len(tok.encode(p)) for p in prompts)
    assert verify.check_prompt_tokens(tok, prompts, prompt_count) == []

    # Acceptance A2: generated tokens exclude prompt prefix across batch=2
    res = adapter.generate(prompts, tokens=6)
    assert isinstance(res, GenerationResult)
    assert len(res.texts) == 2
    assert res.new_tokens == 12
    assert verify.check_generated_tokens(tok, res.texts, res.new_tokens) == []
    assert model.generate_calls == [{"batch": 2, "prompt_width": 5, "tokens": 6}]

    adapter.synchronize()
    assert adapter.sync_count == 1
    assert torch_mod.sync_calls == 1

    # Idempotent close
    adapter.close()
    adapter.close()
    assert adapter.closed and not adapter.loaded


def test_prepare_decode_clamps_context_and_decodes_from_cache(capsys):
    adapter, _torch, _tok, model, _ = _make_fake_adapter(
        max_position_embeddings=16)
    adapter.load("demo/model-1b", "FP16")
    effective_ctx = adapter.prepare_decode(
        "Explain in detail how large language models work.",
        context_length=64, batch_size=2)
    assert effective_ctx == 16
    assert "clamping to 16" in capsys.readouterr().err
    # Prefill ran once outside the decode loop.
    assert model.forward_calls == 1

    # Decode 5 tokens per sequence for batch=2 -> 10 tokens (4 extra forward passes)
    produced = adapter.decode_cached_step(tokens=5)
    assert produced == 10
    assert model.forward_calls == 1 + 4

    adapter.rewind_cache()
    assert adapter._cache.length == 16
    adapter.close()


# --- 4. Cleanup in finally on failure & runner-side A2 check ----------------

def test_load_failure_triggers_cleanup():
    adapter, torch_mod, _tok, _model, _ = _make_fake_adapter(
        fail_on_model_load=True)
    with pytest.raises(RuntimeError, match="simulated model load failure"):
        adapter.load("demo/model-1b", "NF4")
    assert not adapter.loaded
    assert adapter.closed
    assert adapter.model is None
    assert adapter.tokenizer is None
    assert torch_mod.empty_cache_calls == 1


def _wire_fake_nvml_for_handle(monkeypatch):
    _FakePowerSampler.instances.clear()
    monkeypatch.setattr(ecc, "PowerSampler", _FakePowerSampler)
    monkeypatch.setattr(
        ecc, "cooldown_to_idle",
        lambda *a, **k: {"waited_s": 0.0, "converged": True})
    monkeypatch.setattr(ecc, "_read_gpu_temperature", lambda *a, **k: 45)


def test_measure_with_handle_runs_transformers_decode_only_and_closes(monkeypatch):
    _wire_fake_nvml_for_handle(monkeypatch)
    adapter, torch_mod, _tok, model, _ = _make_fake_adapter(
        max_position_embeddings=32)

    result = ecc._measure_with_handle(
        pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
        model_name="demo/model-1b", precision="NF4", batch_size=2,
        tokens=4, iterations=3, warmup=2, hz=10, adapter=adapter,
        quality=None, trace=True, context_length=64,
    )
    # Clamped context length propagated (acceptance A5)
    assert result["context_length"] == 32
    # Warm-up (2 runs) excluded from denominator: only 3 iterations * 4 * 2 = 24
    assert result["tokens_generated"] == 24
    assert result["total_energy_joules"] == 10.0
    # Reference engine omits the engine block for backward compatibility
    assert "engine" not in result
    # Synchronized before AND after the measured loop
    assert adapter.sync_count == 2
    assert torch_mod.sync_calls == 2
    # Adapter closed and both samplers stopped
    assert adapter.closed and not adapter.loaded
    assert len(_FakePowerSampler.instances) == 2
    assert all(s.stopped for s in _FakePowerSampler.instances)
    assert "power_trace" in result
    # Forward calls: 1 prefill + (2 warmup + 3 measured) * (4 - 1) decode steps
    assert model.forward_calls == 1 + (2 + 3) * 3


def test_measure_with_handle_cleans_up_sampler_tracer_and_adapter_on_failure(monkeypatch):
    _wire_fake_nvml_for_handle(monkeypatch)
    adapter, torch_mod, _tok, _model, _ = _make_fake_adapter(
        fail_on_decode=True)

    with pytest.raises(RuntimeError, match="simulated decode failure"):
        ecc._measure_with_handle(
            pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
            model_name="demo/model-1b", precision="NF4", batch_size=1,
            tokens=4, iterations=3, warmup=0, hz=10, adapter=adapter,
            quality=None, trace=True, context_length=16,
        )
    # Both whole-run tracer and measurement sampler were stopped in finally,
    # and the adapter was closed before the exception propagated.
    assert len(_FakePowerSampler.instances) == 2
    assert all(s.stopped for s in _FakePowerSampler.instances)
    assert adapter.closed and not adapter.loaded
    assert torch_mod.empty_cache_calls == 1


def test_measure_with_handle_wires_generic_adapter_and_catches_cheater(monkeypatch):
    _wire_fake_nvml_for_handle(monkeypatch)

    # Honest non-reference adapter (FakeAdapter) fits context_length (A5),
    # populates A4 engine provenance, and succeeds
    seen_prompts = []

    class _RecordingFakeAdapter(fake_mod.FakeAdapter):
        def generate(self, prompts, tokens):
            seen_prompts.extend(prompts)
            return super().generate(prompts, tokens)

    honest = _RecordingFakeAdapter(max_context_length=12)
    result = ecc._measure_with_handle(
        pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
        model_name="fake-tiny", precision="FP16", batch_size=2,
        tokens=6, iterations=3, warmup=2, hz=10, adapter=honest,
        quality=None, trace=False, context_length=64,
    )
    assert result["tokens_generated"] == 3 * 2 * 6
    # A5: context clamped to adapter max (12) and prompts fitted to 12 tokens
    assert result["context_length"] == 12
    assert seen_prompts and all(len(p.split()) == 12 for p in seen_prompts)
    # A4: full engine provenance recorded
    assert result["engine"] == {
        "name": "fake",
        "version": "1",
        "backend": "cpu",
        "model_format": "fake-fp16",
        "tokenizer": {"source": "in-repo-fake", "verified_against_hf": False},
        "sync": "synchronous-cpu",
    }
    assert honest.sync_count == 2
    assert honest.closed and not honest.loaded
    assert all(s.stopped for s in _FakePowerSampler.instances)

    # Cheating adapter leaking prompt tokens into new_tokens is caught by runner A2
    class _CheatingAdapter(fake_mod.FakeAdapter):
        def generate(self, prompts, tokens):
            r = super().generate(prompts, tokens)
            inflated = r.new_tokens + sum(len(p.split()) for p in prompts)
            return GenerationResult(r.texts, inflated)

    _FakePowerSampler.instances.clear()
    cheater = _CheatingAdapter()
    with pytest.raises(RuntimeError, match="token_count_mismatch"):
        ecc._measure_with_handle(
            pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
            model_name="fake-tiny", precision="FP16", batch_size=1,
            tokens=6, iterations=2, warmup=1, hz=10, adapter=cheater,
            quality=None, trace=True, context_length=16,
        )
    # Sampler, tracer and cheating adapter were all cleaned up in finally
    assert cheater.closed and not cheater.loaded
    assert len(_FakePowerSampler.instances) == 2
    assert all(s.stopped for s in _FakePowerSampler.instances)


def test_generic_adapter_fails_closed_without_tokenizer_or_engine_name(monkeypatch):
    _wire_fake_nvml_for_handle(monkeypatch)

    # Missing tokenizer.encode must fail closed (A2), never silently skip
    no_tok = load_adapter("fake")
    no_tok.tokenizer = None
    with pytest.raises(RuntimeError, match="tokenizer.encode"):
        ecc._measure_with_handle(
            pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
            model_name="fake-tiny", precision="FP16", batch_size=1,
            tokens=4, iterations=1, warmup=0, hz=10, adapter=no_tok,
            quality=None, trace=False, context_length=16,
        )
    assert no_tok.closed

    # Missing engine_name must fail loudly instead of omitting the engine block
    nameless = load_adapter("fake")
    nameless.engine_name = ""
    with pytest.raises(ValueError, match="non-empty engine_name"):
        ecc._measure_with_handle(
            pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
            model_name="fake-tiny", precision="FP16", batch_size=1,
            tokens=4, iterations=1, warmup=0, hz=10, adapter=nameless,
            quality=None, trace=False, context_length=16,
        )

    # Non-reference adapter with NF4/INT8 must fail loudly (§4.3.2 relabelling ban)
    relabel = load_adapter("fake")
    with pytest.raises(ValueError, match="relabelling ban"):
        ecc._measure_with_handle(
            pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
            model_name="fake-tiny", precision="NF4", batch_size=1,
            tokens=4, iterations=1, warmup=0, hz=10, adapter=relabel,
            quality=None, trace=False, context_length=16,
        )


def test_generic_adapter_without_decode_records_effective_context(monkeypatch):
    _wire_fake_nvml_for_handle(monkeypatch)

    class _EncodeOnlyTokenizer:
        def encode(self, text):
            return text.split()

    adapter = load_adapter("fake")
    adapter.tokenizer = _EncodeOnlyTokenizer()
    result = ecc._measure_with_handle(
        pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
        model_name="fake-tiny", precision="FP16", batch_size=1,
        tokens=4, iterations=1, warmup=0, hz=10, adapter=adapter,
        quality=None, trace=False, context_length=2048,
    )
    # Effective token count of DEFAULT_PROMPT_TEXT recorded instead of nominal 2048
    assert result["context_length"] == len(adapter.tokenizer.encode(
        "Explain in detail how large language models work."))


def test_cleanup_unconditional_when_sampler_stop_raises(monkeypatch):
    _wire_fake_nvml_for_handle(monkeypatch)

    class _FlakyStopSampler(_FakePowerSampler):
        def stop(self):
            self.stopped = True
            if self.temp_reader is not None:  # window sampler (not tracer)
                raise RuntimeError("simulated sampler stop failure")

    monkeypatch.setattr(ecc, "PowerSampler", _FlakyStopSampler)
    adapter = load_adapter("fake")
    with pytest.raises(RuntimeError, match="simulated sampler stop failure"):
        ecc._measure_with_handle(
            pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
            model_name="fake-tiny", precision="FP16", batch_size=1,
            tokens=4, iterations=1, warmup=0, hz=10, adapter=adapter,
            quality=None, trace=True, context_length=16,
        )
    # Even when window sampler.stop() raises, tracer.stop() and adapter.close() both ran
    assert len(_FakePowerSampler.instances) == 2
    assert all(s.stopped for s in _FakePowerSampler.instances)
    assert adapter.closed and not adapter.loaded

    # And when generate() fails AND sampler.stop() raises during finally, the
    # original generate() error propagates while tracer.stop() + adapter.close() still run
    class _FailingGenAdapter(fake_mod.FakeAdapter):
        def generate(self, prompts, tokens):
            raise RuntimeError("primary generate failure")

    _FakePowerSampler.instances.clear()
    adapter2 = _FailingGenAdapter()
    with pytest.raises(RuntimeError, match="primary generate failure"):
        ecc._measure_with_handle(
            pynvml=None, handle=object(), gpu_name="Fake RTX 4090",
            model_name="fake-tiny", precision="FP16", batch_size=1,
            tokens=4, iterations=1, warmup=0, hz=10, adapter=adapter2,
            quality=None, trace=True, context_length=16,
        )
    assert len(_FakePowerSampler.instances) == 2
    assert all(s.stopped for s in _FakePowerSampler.instances)
    assert adapter2.closed and not adapter2.loaded


# --- 5. --backend CLI / YAML forwarding & backward compatibility ------------

def test_backend_cli_and_yaml_forwarding(tmp_path):
    # Default when neither YAML nor CLI sets backend
    p = ecc.load_params(_ns(backend=None))
    assert p["backend"] == "transformers"

    # YAML parameter is loaded
    yml = tmp_path / "params.yaml"
    yml.write_text("model_name: demo/m\nbackend: fake\nprecision: FP16\n")
    p_yaml = ecc.load_params(_ns(parameters_file=str(yml), backend=None,
                                 model_name=None, precision=None))
    assert p_yaml["backend"] == "fake"

    # CLI --backend overrides YAML
    p_cli = ecc.load_params(_ns(parameters_file=str(yml), backend="transformers"))
    assert p_cli["backend"] == "transformers"

    # Default shipped YAML includes backend: transformers
    shipped = ecc.load_params(_ns(
        parameters_file=str(REPO / "workspace" / "parameters" / "energy_params.yaml"),
        backend=None, model_name=None, precision=None, gpu_arch=None,
        batch_size=None, params_b=None, tokens=None, iterations=None,
        warmup=None, sample_rate_hz=None, context_length=None,
    ))
    assert shipped["backend"] == "transformers"

    # CLI parser accepts --backend on both energy_estimate and run subcommands
    ap = argparse.ArgumentParser()
    ecc._add_run_args(ap)
    parsed = ap.parse_args(["--backend", "fake", "--dry_run"])
    assert parsed.backend == "fake"


def test_run_rejects_unknown_or_unimplemented_backend_up_front(tmp_path):
    with pytest.raises(ValueError, match="unknown engine"):
        ecc.run(_ns(backend="bogus-engine", output_dir=str(tmp_path), dry_run=True))

    with pytest.raises(NotImplementedError, match="llama.cpp"):
        ecc.run(_ns(backend="llama.cpp", output_dir=str(tmp_path), dry_run=True))

    for bnb_prec in ("NF4", "INT8"):
        with pytest.raises(ValueError, match="relabelling ban"):
            ecc.run(_ns(backend="fake", precision=bnb_prec,
                        output_dir=str(tmp_path), dry_run=True))


def test_run_forwards_non_default_backend_and_preserves_reference_compat(
        tmp_path, monkeypatch):
    seen = []

    def fake_measure(model_name, precision, batch_size, tokens, iterations,
                     warmup, hz, quality=None, trace=False, context_length=2048,
                     thermal_mode="cold", cooldown_idle=None, cooldown_max_s=240,
                     backend="transformers"):
        seen.append((precision, backend))
        res = {
            "gpu_name": "Fake RTX 4090",
            "context_length": context_length,
            "quality": None,
            "total_energy_joules": 10.0,
            "tokens_generated": tokens * iterations * batch_size,
            "energy_per_token_mj": 3.906,
            "avg_power_watts": 100.0,
            "throughput_tokens_per_s": 256.0,
            "wall_seconds": 10.0,
            "dropped_samples": 0,
            "sample_rate_achieved_hz": 14.9,
            "thermal": {
                "mode": thermal_mode, "basis": "measured", "warmup_runs": warmup,
                "cooldown_s": 0.0, "cooldown_converged": True,
                "temperature_start_c": 40, "temperature_steady_c": None,
                "temperature_end_c": 50, "temperature_peak_c": 52,
                "steady_state_reached": False,
            },
        }
        if backend != "transformers":
            res["engine"] = {"name": backend, "version": "1"}
        return res

    monkeypatch.setattr(ecc, "probe_amd_gpu_name", lambda: None)
    monkeypatch.setattr(ecc, "gpu_available", lambda: True)
    monkeypatch.setattr(ecc, "resolve_quality", lambda p: None)
    monkeypatch.setattr(ecc, "session_idle_reference", lambda: (15.0, 35))
    monkeypatch.setattr(ecc, "measure_once", fake_measure)

    # Non-default backend is forwarded and lands in report["engine"]
    rep_fake = ecc.run(_ns(
        backend="fake", precision="FP16", output_dir=str(tmp_path / "fake"),
        dry_run=False,
    ))
    jsonschema.validate(rep_fake, SCHEMA)
    assert seen == [("FP16", "fake")]
    assert rep_fake["engine"] == {"name": "fake", "version": "1"}

    # Default transformers backend preserves backward compatibility (no engine block)
    seen.clear()
    rep_tf = ecc.run(_ns(
        backend="transformers", precision="FP16", output_dir=str(tmp_path / "tf"),
        dry_run=False,
    ))
    jsonschema.validate(rep_tf, SCHEMA)
    assert seen == [("FP16", "transformers")]
    assert "engine" not in rep_tf


def test_run_failed_adapter_falls_back_honestly(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("adapter boom")

    monkeypatch.setattr(ecc, "probe_amd_gpu_name", lambda: None)
    monkeypatch.setattr(ecc, "gpu_available", lambda: True)
    monkeypatch.setattr(ecc, "resolve_quality", lambda p: None)
    monkeypatch.setattr(ecc, "session_idle_reference", lambda: (15.0, 35))
    monkeypatch.setattr(ecc, "measure_once", boom)

    report = ecc.run(_ns(
        backend="fake", precision="FP16", gpu_arch="ada", params_b=1.1,
        output_dir=str(tmp_path), dry_run=False,
    ))
    jsonschema.validate(report, SCHEMA)
    assert report["measurement_source"] != "direct-nvml"
    assert report["results"]["basis"] != "measured"
    assert "adapter boom" in report["results"]["note"]


def test_both_dockerfiles_copy_adapters_package():
    for name in ("Dockerfile", "Dockerfile.cpu"):
        text = (REPO / name).read_text(encoding="utf-8")
        assert "COPY adapters /workspace/adapters" in text, name
