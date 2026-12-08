"""Common inference interface for the frozen Hana Seq2Seq model."""

import os
from time import perf_counter
from typing import Optional

# CPU is the tested local generation default.
# Explicit device configuration is respected.
os.environ.setdefault("SEQ2SEQ_DEVICE", "cpu")

import importlib.util
from pathlib import Path

_INFERENCE_PATH = Path(__file__).resolve().parent / "inference.py"

_spec = importlib.util.spec_from_file_location(
    "_hana_seq2seq_frozen_inference",
    _INFERENCE_PATH
)

if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load Hana Seq2Seq inference")

_inference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inference)

generate = _inference.generate

MODEL_NAME = "Seq2Seq_LSTM_v1.0"


def generate_response(
    text: str,
    language: str,
    context: Optional[list[str]] = None,
    **generation_options
) -> dict:
    """Generate a response using the frozen decoding configuration.

    Supported languages: ar, en.
    Context: chronological list of previous dialogue turns.
    Custom decoding settings are not supported by this adapter.
    """

    if generation_options:
        raise ValueError(
            "Unsupported generation options: "
            + ", ".join(sorted(generation_options))
        )

    start = perf_counter()

    result = generate(
        message=text,
        language=language,
        context=context
    )

    elapsed = perf_counter() - start

    return {
        "response": result["response"],
        "model_name": MODEL_NAME,
        "generation_time_seconds": elapsed,
        "token_count": result["token_count"],
        "ended_with_eos": result["ended_with_eos"]
    }
