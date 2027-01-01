"""Inference-engine adapters (schema 1.3-r6, docs/backends.md).

The adapter isolates everything engine-specific — model loading, tokenisation,
generation, synchronisation — behind four operations, so the common runner
keeps NVML lifecycle, power sampling, phase markers and report construction.

Status: the contract, runner-side token verification (adapters/verify.py),
the CPU reference fake adapter (adapters/fake) and the Hugging Face
Transformers + bitsandbytes reference adapter (adapters/transformers_adapter.py)
are wired into entrypoint.py via --backend / YAML ``backend`` (default:
``transformers``). Heavy engine imports remain lazy so CPU contract tests and
dry runs require no GPU or ML libraries.
"""
from __future__ import annotations

from .base import AdapterBase, GenerationResult, KNOWN_ENGINES, REFERENCE_ENGINE, load_adapter
from .transformers_adapter import TransformersAdapter

__all__ = [
    "AdapterBase",
    "GenerationResult",
    "KNOWN_ENGINES",
    "REFERENCE_ENGINE",
    "TransformersAdapter",
    "load_adapter",
]
