"""
Model registration patch for the compression benchmark.

Registers baseline and compressed handler variants into BFCL's
MODEL_CONFIG_MAPPING so they can be used with ``bfcl generate`` / ``bfcl evaluate``.

Import this module to apply the patch:
    import model_patch              # auto-registers all models
    model_patch.register(...)       # or register manually

Each (model, mode) pair gets a unique BFCL registry key:
    Qwen3-30B-A3B-baseline
    Qwen3-30B-A3B-compressed-k1-t2
"""

import os
import sys
from pathlib import Path

# Ensure local modules are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig

from config import (
    COMPRESS_AFTER_TURN,
    COMPRESS_MODE,
    CONTEXT_WINDOW,
    DEFAULT_MODEL,
    KEEP_RECENT_TURNS,
    KEEP_RECENT_TOKENS_BUDGET,
    MODEL_REGISTRY,
    PRESERVED_RECENT_TURNS,
    QUALITY_GUARD_ENABLED,
    QUALITY_GUARD_MAX_RETRIES,
    RESERVE_TOKENS,
    SUMMARY_MAX_TOKENS,
    TOKEN_THRESHOLD,
    USE_STRUCTURED_INSTRUCTIONS,
    get_prompt_log_dir,
)
from handler import BaselineHandler, make_compressed_handler_class


def register(
    model_key=DEFAULT_MODEL,
    compress_after_turn=COMPRESS_AFTER_TURN,
    keep_recent_turns=KEEP_RECENT_TURNS,
    compress_mode=COMPRESS_MODE,
    token_threshold=TOKEN_THRESHOLD,
    summary_max_tokens=SUMMARY_MAX_TOKENS,
    context_window=CONTEXT_WINDOW,
    reserve_tokens=RESERVE_TOKENS,
    keep_recent_tokens=KEEP_RECENT_TOKENS_BUDGET,
    quality_guard_enabled=QUALITY_GUARD_ENABLED,
    quality_guard_max_retries=QUALITY_GUARD_MAX_RETRIES,
    use_structured_instructions=USE_STRUCTURED_INSTRUCTIONS,
    preserved_recent_turns=PRESERVED_RECENT_TURNS,
    disable_thinking=True,
):
    """Register baseline + compressed handlers for the given model."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_key}'. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )

    model_info = MODEL_REGISTRY[model_key]
    model_path = model_info["model_path"]

    # ---- Baseline handler ----
    baseline_key = f"{model_key}-baseline"
    BaselineHandler._prompt_log_dir = str(get_prompt_log_dir("baseline"))

    MODEL_CONFIG_MAPPING[baseline_key] = ModelConfig(
        model_name=model_path,
        display_name=f"{model_key} (Baseline, prompt collector)",
        url="",
        org="benchmark",
        license="",
        model_handler=BaselineHandler,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=True,
    )

    # ---- Compressed handler ----
    compressed_key = (
        f"{model_key}-compressed-k{keep_recent_turns}-t{compress_after_turn}"
    )
    prompt_log_dir = str(get_prompt_log_dir("compressed"))

    CompressedHandlerCls = make_compressed_handler_class(
        compress_after_turn=compress_after_turn,
        keep_recent_turns=keep_recent_turns,
        compress_mode=compress_mode,
        token_threshold=token_threshold,
        summary_max_tokens=summary_max_tokens,
        prompt_log_dir=prompt_log_dir,
        context_window=context_window,
        reserve_tokens=reserve_tokens,
        keep_recent_tokens=keep_recent_tokens,
        quality_guard_enabled=quality_guard_enabled,
        quality_guard_max_retries=quality_guard_max_retries,
        use_structured_instructions=use_structured_instructions,
        preserved_recent_turns=preserved_recent_turns,
        disable_thinking=disable_thinking,
    )

    MODEL_CONFIG_MAPPING[compressed_key] = ModelConfig(
        model_name=model_path,
        display_name=(
            f"{model_key} (Compressed k={keep_recent_turns} t={compress_after_turn})"
        ),
        url="",
        org="benchmark",
        license="",
        model_handler=CompressedHandlerCls,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=True,
    )

    print(
        f"[model_patch] Registered: {baseline_key}, {compressed_key} "
        f"(model={model_path})"
    )
    return baseline_key, compressed_key


def register_all(
    compress_after_turn=COMPRESS_AFTER_TURN,
    keep_recent_turns=KEEP_RECENT_TURNS,
    compress_mode=COMPRESS_MODE,
    token_threshold=TOKEN_THRESHOLD,
):
    """Register all models in MODEL_REGISTRY."""
    keys = []
    for model_key in MODEL_REGISTRY:
        keys.append(
            register(
                model_key,
                compress_after_turn=compress_after_turn,
                keep_recent_turns=keep_recent_turns,
                compress_mode=compress_mode,
                token_threshold=token_threshold,
            )
        )
    return keys


# Auto-register default model on import
_baseline_key, _compressed_key = register()
