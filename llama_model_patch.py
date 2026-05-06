"""
Model registration for Llama-3.3-70B-Instruct benchmark.

Registers baseline and compressed handler variants using OpenAI-compatible
API through the vllm_tool_proxy.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig

from config import (
    COMPRESS_AFTER_TURN,
    COMPRESS_MODE,
    CONTEXT_WINDOW,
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
    RESULTS_DIR,
)
from llama_handler import LlamaBaselineHandler, make_llama_compressed_handler_class


def get_llama_result_dir(mode: str) -> Path:
    return RESULTS_DIR / f"llama70b_{mode}" / "bfcl_results"


def get_llama_score_dir(mode: str) -> Path:
    return RESULTS_DIR / f"llama70b_{mode}" / "bfcl_scores"


def get_llama_prompt_log_dir(mode: str) -> Path:
    return RESULTS_DIR / f"llama70b_{mode}" / "prompt_logs"


def register_llama(
    model_key="Llama-3.3-70B-Instruct",
    proxy_url="http://localhost:6003/v1",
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
):
    """Register Llama-3.3-70B-Instruct baseline + compressed handlers."""
    model_info = MODEL_REGISTRY[model_key]
    model_path = model_info["model_path"]

    # ---- Baseline handler ----
    baseline_key = f"{model_key}-baseline"
    LlamaBaselineHandler._prompt_log_dir = str(get_llama_prompt_log_dir("baseline"))
    LlamaBaselineHandler._proxy_url = proxy_url

    MODEL_CONFIG_MAPPING[baseline_key] = ModelConfig(
        model_name=model_path,
        display_name=f"{model_key} (Baseline, via proxy)",
        url="",
        org="benchmark",
        license="",
        model_handler=LlamaBaselineHandler,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=True,
    )

    # ---- Compressed handler ----
    compressed_key = f"{model_key}-compressed-k{keep_recent_turns}-t{compress_after_turn}"
    prompt_log_dir = str(get_llama_prompt_log_dir("compressed"))

    CompressedHandlerCls = make_llama_compressed_handler_class(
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
        proxy_url=proxy_url,
    )

    MODEL_CONFIG_MAPPING[compressed_key] = ModelConfig(
        model_name=model_path,
        display_name=f"{model_key} (Compressed k={keep_recent_turns} t={compress_after_turn})",
        url="",
        org="benchmark",
        license="",
        model_handler=CompressedHandlerCls,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=True,
    )

    print(f"[llama_model_patch] Registered: {baseline_key}, {compressed_key}")
    return baseline_key, compressed_key
