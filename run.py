#!/usr/bin/env python3
"""
BFCL Compression Benchmark – Main CLI Runner.

Wraps BFCL's generation and evaluation pipelines with custom handlers that
collect prompts and optionally compress context at turn boundaries.

Usage:
    # Run baseline (no compression, prompt collection only)
    python run.py generate --mode baseline --test-category multi_turn_base

    # Run with compression
    python run.py generate --mode compressed --test-category multi_turn_base \\
        --compress-after-turn 2 --keep-recent-turns 1

    # Run both modes
    python run.py generate --mode both --test-category multi_turn_base

    # Evaluate results
    python run.py evaluate --mode both

    # Compare baseline vs compressed
    python run.py compare

    # Full pipeline: generate + evaluate + compare
    python run.py all --test-category multi_turn_base
"""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

# ---- Setup paths ----
BENCH_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(BENCH_ROOT))

# ---- Setup environment BEFORE importing bfcl ----
from config import (
    COMPRESS_AFTER_TURN,
    COMPRESS_MODE,
    CONTEXT_WINDOW,
    DEFAULT_CATEGORIES,
    DEFAULT_MODEL,
    KEEP_RECENT_TURNS,
    KEEP_RECENT_TOKENS_BUDGET,
    MODEL_REGISTRY,
    PROXY_URL,
    QUALITY_GUARD_ENABLED,
    QUALITY_GUARD_MAX_RETRIES,
    RESERVE_TOKENS,
    SUMMARY_MAX_TOKENS,
    TOKEN_THRESHOLD,
    USE_STRUCTURED_INSTRUCTIONS,
    VLLM_API_BASE,
    VLLM_API_KEY,
    get_prompt_log_dir,
    get_result_dir,
    get_score_dir,
)


def setup_env(model_key):
    """Set environment variables for connecting to the vLLM endpoint."""
    api_base = PROXY_URL if PROXY_URL else VLLM_API_BASE
    os.environ.setdefault("REMOTE_OPENAI_BASE_URL", api_base)
    os.environ.setdefault("REMOTE_OPENAI_API_KEY", VLLM_API_KEY)

    if model_key in MODEL_REGISTRY:
        tokenizer = MODEL_REGISTRY[model_key]["tokenizer_path"]
        os.environ["REMOTE_OPENAI_TOKENIZER_PATH"] = tokenizer


def build_bfcl_args(
    model_registry_key,
    test_categories,
    result_dir,
    temperature=0.001,
    include_input_log=False,
    num_threads=None,
    allow_overwrite=True,
):
    """Build the args namespace expected by BFCL's generation_main."""
    return SimpleNamespace(
        model=[model_registry_key],
        test_category=test_categories,
        temperature=temperature,
        include_input_log=include_input_log,
        exclude_state_log=False,
        num_gpus=1,
        num_threads=num_threads,
        gpu_memory_utilization=0.9,
        backend="vllm",
        skip_server_setup=True,
        local_model_path=None,
        result_dir=Path(result_dir),
        allow_overwrite=allow_overwrite,
        run_ids=False,
        enable_lora=False,
        max_lora_rank=None,
        lora_modules=None,
    )


# =====================================================================
# CLI commands
# =====================================================================

def cmd_generate(args):
    """Generate model responses (baseline and/or compressed)."""
    setup_env(args.model)

    # Register custom handlers
    import model_patch
    # Re-register with user-specified compression params
    from model_patch import register
    baseline_key, compressed_key = register(
        model_key=args.model,
        compress_after_turn=args.compress_after_turn,
        keep_recent_turns=args.keep_recent_turns,
        compress_mode=args.compress_mode,
        token_threshold=args.token_threshold,
        summary_max_tokens=args.summary_max_tokens,
    )

    from dotenv import load_dotenv
    from bfcl_eval.constants.eval_config import DOTENV_PATH
    from bfcl_eval._llm_response_generation import main as generation_main
    load_dotenv(dotenv_path=DOTENV_PATH, verbose=True, override=True)

    modes = (
        ["baseline", "compressed"] if args.mode == "both"
        else [args.mode]
    )

    for mode in modes:
        key = baseline_key if mode == "baseline" else compressed_key
        result_dir = get_result_dir(mode)
        result_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*70}")
        print(f"  Generating: mode={mode}  model={key}")
        print(f"  Categories: {args.test_category}")
        print(f"  Result dir: {result_dir}")
        if mode == "compressed":
            print(
                f"  Compression: mode={args.compress_mode} "
                f"after_turn={args.compress_after_turn} "
                f"keep_recent={args.keep_recent_turns}"
            )
        print(f"{'='*70}\n")

        bfcl_args = build_bfcl_args(
            model_registry_key=key,
            test_categories=args.test_category,
            result_dir=result_dir,
            temperature=args.temperature,
            include_input_log=args.include_input_log,
            num_threads=args.num_threads,
            allow_overwrite=args.allow_overwrite,
        )
        generation_main(bfcl_args)

    print("\n[generate] Done.")


def cmd_evaluate(args):
    """Evaluate generated results using BFCL's evaluation pipeline."""
    setup_env(args.model)

    import model_patch
    from model_patch import register
    baseline_key, compressed_key = register(
        model_key=args.model,
        compress_after_turn=args.compress_after_turn,
        keep_recent_turns=args.keep_recent_turns,
    )

    from dotenv import load_dotenv
    from bfcl_eval.constants.eval_config import DOTENV_PATH
    from bfcl_eval.eval_checker.eval_runner import main as evaluation_main
    load_dotenv(dotenv_path=DOTENV_PATH, verbose=True, override=True)

    modes = (
        ["baseline", "compressed"] if args.mode == "both"
        else [args.mode]
    )

    for mode in modes:
        key = baseline_key if mode == "baseline" else compressed_key
        result_dir = get_result_dir(mode)
        score_dir = get_score_dir(mode)
        score_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*70}")
        print(f"  Evaluating: mode={mode}  model={key}")
        print(f"  Result dir: {result_dir}")
        print(f"  Score dir:  {score_dir}")
        print(f"{'='*70}\n")

        evaluation_main(
            [key],
            args.test_category,
            str(result_dir),
            str(score_dir),
            partial_eval=True,
        )

    print("\n[evaluate] Done.")


def cmd_compare(args):
    """Compare baseline vs compressed results."""
    setup_env(args.model)

    import model_patch
    from model_patch import register
    baseline_key, compressed_key = register(
        model_key=args.model,
        compress_after_turn=args.compress_after_turn,
        keep_recent_turns=args.keep_recent_turns,
    )

    from compare import run_comparison
    run_comparison(
        model_key=args.model,
        baseline_key=baseline_key,
        compressed_key=compressed_key,
        compress_after_turn=args.compress_after_turn,
        keep_recent_turns=args.keep_recent_turns,
    )


def cmd_all(args):
    """Run the full pipeline: generate → evaluate → compare."""
    cmd_generate(args)
    cmd_evaluate(args)
    cmd_compare(args)


# =====================================================================
# Argument parsing
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="BFCL Compression Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Common arguments added to all subcommands
    def add_common_args(p):
        p.add_argument(
            "--model", default=DEFAULT_MODEL,
            help=f"Model key from config.MODEL_REGISTRY (default: {DEFAULT_MODEL})",
        )
        p.add_argument(
            "--test-category", nargs="+", default=DEFAULT_CATEGORIES,
            help="BFCL test categories (default: multi_turn_base)",
        )
        p.add_argument(
            "--mode", choices=["baseline", "compressed", "both"], default="both",
            help="Which mode(s) to run (default: both)",
        )

    def add_compress_args(p):
        p.add_argument(
            "--compress-after-turn", type=int, default=COMPRESS_AFTER_TURN,
            help=f"Start compression from this turn index (default: {COMPRESS_AFTER_TURN})",
        )
        p.add_argument(
            "--keep-recent-turns", type=int, default=KEEP_RECENT_TURNS,
            help=f"Recent turns to keep uncompressed (default: {KEEP_RECENT_TURNS})",
        )
        p.add_argument(
            "--compress-mode", choices=["turn", "auto", "token_budget"], default=COMPRESS_MODE,
            help=f"Compression trigger mode (default: {COMPRESS_MODE})",
        )
        p.add_argument(
            "--token-threshold", type=int, default=TOKEN_THRESHOLD,
            help=f"Token threshold for auto mode (default: {TOKEN_THRESHOLD})",
        )
        p.add_argument(
            "--summary-max-tokens", type=int, default=SUMMARY_MAX_TOKENS,
            help=f"Max tokens for generated summary (default: {SUMMARY_MAX_TOKENS})",
        )

    # ---- generate ----
    p_gen = subparsers.add_parser("generate", help="Generate model responses")
    add_common_args(p_gen)
    add_compress_args(p_gen)
    p_gen.add_argument("--temperature", type=float, default=0.001)
    p_gen.add_argument("--include-input-log", action="store_true", default=False)
    p_gen.add_argument("--num-threads", type=int, default=None)
    p_gen.add_argument(
        "--allow-overwrite", "-o", action="store_true", default=False,
        help="Overwrite existing results (default: False, enables resume)",
    )

    # ---- evaluate ----
    p_eval = subparsers.add_parser("evaluate", help="Evaluate generated results")
    add_common_args(p_eval)
    add_compress_args(p_eval)

    # ---- compare ----
    p_comp = subparsers.add_parser("compare", help="Compare baseline vs compressed")
    add_common_args(p_comp)
    add_compress_args(p_comp)

    # ---- all ----
    p_all = subparsers.add_parser("all", help="Full pipeline: generate+evaluate+compare")
    add_common_args(p_all)
    add_compress_args(p_all)
    p_all.add_argument("--temperature", type=float, default=0.001)
    p_all.add_argument("--include-input-log", action="store_true", default=False)
    p_all.add_argument("--num-threads", type=int, default=None)
    p_all.add_argument(
        "--allow-overwrite", "-o", action="store_true", default=True,
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    cmd_map = {
        "generate": cmd_generate,
        "evaluate": cmd_evaluate,
        "compare": cmd_compare,
        "all": cmd_all,
    }
    cmd_map[args.command](args)


if __name__ == "__main__":
    main()
