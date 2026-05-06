"""
Configuration for BFCL Compression Benchmark.

All tuneable parameters and paths are centralized here.
Modify this file to adjust compression settings, model paths, and output directories.
"""

import os
from pathlib import Path

# ============================================================
# Project paths
# ============================================================
BENCH_ROOT = Path(__file__).parent.resolve()
RESULTS_DIR = BENCH_ROOT / "results"

# ============================================================
# Model configuration
# ============================================================
# Map of short model names → (vLLM model path, tokenizer path)
MODEL_REGISTRY = {
    "Qwen3-30B-A3B": {
        "model_path": "/root/share/models/Qwen3-30B-A3B",
        "tokenizer_path": "/root/share/models/Qwen3-30B-A3B",
    },
    "Qwen3-235B-A22B": {
        "model_path": "/root/share/models/Qwen3-235B-A22B",
        "tokenizer_path": "/root/share/models/Qwen3-235B-A22B",
    },
    "GLM-4-9B-0414": {
        "model_path": "/root/share/models/GLM-4-9B-0414",
        "tokenizer_path": "/root/share/models/GLM-4-9B-0414",
    },
    "Llama-3.3-70B-Instruct": {
        "model_path": "/root/share/models/Llama-3.3-70B-Instruct",
        "tokenizer_path": "/root/share/models/Llama-3.3-70B-Instruct",
    },
}

DEFAULT_MODEL = "Qwen3-30B-A3B"

# ============================================================
# vLLM endpoint
# ============================================================
# Change these to point to your vLLM serving instance
VLLM_API_BASE = os.environ.get("VLLM_API_BASE", "http://localhost:8005/v1")
VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")

# Proxy URL for remote access (optional)
PROXY_URL = os.environ.get("PROXY_URL", "")

# ============================================================
# BFCL test categories
# ============================================================
# Multi-turn categories: primary targets for compression testing
MULTI_TURN_CATEGORIES = [
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
]

# Agentic categories: also involve multi-step reasoning
AGENTIC_CATEGORIES = [
    "memory_kv",
    "memory_vector",
    "memory_rec_sum",
    "web_search_base",
    "web_search_no_snippet",
]

# Single-turn categories: for sanity check (compression should not apply)
SINGLE_TURN_CATEGORIES = [
    "simple",
    "live_simple",
]

# Default categories for the benchmark
DEFAULT_CATEGORIES = ["multi_turn_base"]

# ============================================================
# Compression settings
# ============================================================

# Mode: "turn" = compress at fixed turn, "auto" = compress on token threshold,
#        "token_budget" = OpenClaw mode (trigger when context exceeds budget)
COMPRESS_MODE = "token_budget"

# For "turn" mode: start compression checks from this turn index (0-based).
# E.g., 2 means at the start of turn 2, compress earlier turns.
COMPRESS_AFTER_TURN = 2

# Number of most recent user turns to keep verbatim (not compressed).
KEEP_RECENT_TURNS = 1

# For "auto" mode: minimum estimated token count of compressible messages
# to trigger compression.
TOKEN_THRESHOLD = 2000

# Maximum tokens for the LLM-generated summary.
SUMMARY_MAX_TOKENS = 512

# ============================================================
# OpenClaw compaction settings (token_budget mode)
# ============================================================

# Model context window in tokens (used by token_budget mode)
# Set low so trigger fires on almost every entry — actual compression
# decision is gated by find_cut_point + KEEP_RECENT_TOKENS_BUDGET.
CONTEXT_WINDOW = 6000

# Reserve tokens: compaction triggers when context > window - reserve
# Trigger condition: total_tokens > 6000 - 1000 = 5000
# Since system prompt alone is 4500-9700, this fires on virtually all entries.
# Entries with conv < 2000 will still be skipped by find_cut_point (C1 covers all).
RESERVE_TOKENS = 1000

# Keep recent tokens: how many tokens of recent conversation to preserve (C1).
# find_cut_point walks backward from end accumulating conversation tokens
# (excluding system). Only messages beyond this budget get summarized.
# C1=2000 means entries with conv < 2000 won't actually compress.
# In BFCL long_context: ~28/200 entries have conv >= 2000.
KEEP_RECENT_TOKENS_BUDGET = 2000

# Quality guard: disabled — summarized content is short (0-2100 tok)
QUALITY_GUARD_ENABLED = False
QUALITY_GUARD_MAX_RETRIES = 0

# Use OpenClaw's structured section instructions (## Decisions, ## Open TODOs, etc.)
USE_STRUCTURED_INSTRUCTIONS = True

# Recent turns preserved verbatim: embed truncated text of the N most recent
# user turns *within* the summarized range into the summary itself.
# Set to 1 since summarized range is small.
PRESERVED_RECENT_TURNS = 1

# ============================================================
# Output directories
# ============================================================

def get_result_dir(mode: str) -> Path:
    """Get BFCL result directory for a given mode."""
    return RESULTS_DIR / mode / "bfcl_results"

def get_score_dir(mode: str) -> Path:
    """Get BFCL score directory for a given mode."""
    return RESULTS_DIR / mode / "bfcl_scores"

def get_prompt_log_dir(mode: str) -> Path:
    """Get prompt log directory for a given mode."""
    return RESULTS_DIR / mode / "prompt_logs"

COMPARISON_DIR = RESULTS_DIR / "comparison"
