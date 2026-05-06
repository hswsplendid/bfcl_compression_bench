#!/usr/bin/env python3
"""
Batch retest script for compressed samples with:
  1. Backward snap fix (already applied in compressor.py)
  2. Thinking enabled (disable_thinking=False)

Runs the 10 compressed samples in batches of 4, with health checks
after each batch.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

BENCH_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(BENCH_ROOT))

# ---- Configuration ----
COMPRESSED_SAMPLE_IDS = [8, 62, 65, 67, 89, 95, 103, 110, 121, 131]
BATCH_SIZE = 4
CATEGORY = "multi_turn_long_context"
BFCL_ROOT = Path("/root/gorilla/berkeley-function-call-leaderboard")
TEST_IDS_FILE = BFCL_ROOT / "test_case_ids_to_generate.json"

# Result directory for this retest run
RETEST_RESULT_DIR = BENCH_ROOT / "results" / "retest_backsnap_think"
RETEST_PROMPT_LOG_DIR = RETEST_RESULT_DIR / "prompt_logs"


def check_health():
    """Check vLLM, proxy, and swap status. Returns (ok, report)."""
    report = []
    ok = True

    # vLLM
    try:
        import urllib.request
        resp = urllib.request.urlopen("http://localhost:8005/v1/models", timeout=10)
        data = json.loads(resp.read())
        models = [m["id"] for m in data["data"]]
        report.append(f"  vLLM: OK ({models})")
    except Exception as e:
        report.append(f"  vLLM: FAIL ({e})")
        ok = False

    # Proxy
    try:
        resp = urllib.request.urlopen("http://localhost:6003/v1/models", timeout=10)
        data = json.loads(resp.read())
        models = [m["id"] for m in data["data"]]
        report.append(f"  Proxy: OK ({models})")
    except Exception as e:
        report.append(f"  Proxy: FAIL ({e})")
        ok = False

    # Swap
    try:
        result = subprocess.run(["free", "-h"], capture_output=True, text=True)
        for line in result.stdout.splitlines():
            if "Swap" in line:
                report.append(f"  Swap: {line.strip()}")
    except Exception as e:
        report.append(f"  Swap check failed: {e}")

    return ok, "\n".join(report)


def write_run_ids_file(entry_ids):
    """Write test_case_ids_to_generate.json for a batch."""
    full_ids = [f"{CATEGORY}_{i}" for i in entry_ids]
    data = {CATEGORY: full_ids}
    with open(TEST_IDS_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Written {TEST_IDS_FILE} with {len(full_ids)} IDs: {full_ids}")


def run_batch(entry_ids, batch_num):
    """Run generation for a batch of entry IDs."""
    from config import (
        COMPRESS_AFTER_TURN, COMPRESS_MODE, CONTEXT_WINDOW,
        DEFAULT_MODEL, KEEP_RECENT_TURNS, KEEP_RECENT_TOKENS_BUDGET,
        MODEL_REGISTRY, QUALITY_GUARD_ENABLED, QUALITY_GUARD_MAX_RETRIES,
        RESERVE_TOKENS, SUMMARY_MAX_TOKENS, TOKEN_THRESHOLD,
        USE_STRUCTURED_INSTRUCTIONS, PRESERVED_RECENT_TURNS,
        VLLM_API_BASE, VLLM_API_KEY, PROXY_URL,
    )

    # Setup environment
    api_base = PROXY_URL if PROXY_URL else VLLM_API_BASE
    os.environ["REMOTE_OPENAI_BASE_URL"] = api_base
    os.environ["REMOTE_OPENAI_API_KEY"] = VLLM_API_KEY
    os.environ["REMOTE_OPENAI_TOKENIZER_PATH"] = MODEL_REGISTRY[DEFAULT_MODEL]["tokenizer_path"]

    # Register handler with disable_thinking=False
    from model_patch import register
    baseline_key, compressed_key = register(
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
        disable_thinking=False,  # <-- KEY CHANGE: enable thinking
    )

    # Override prompt log dir for the retest
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    handler_cls = MODEL_CONFIG_MAPPING[compressed_key].model_handler
    handler_cls._prompt_log_dir = str(RETEST_PROMPT_LOG_DIR)

    # Write run_ids file for this batch
    write_run_ids_file(entry_ids)

    # Build BFCL args
    result_dir = RETEST_RESULT_DIR / "bfcl_results"
    result_dir.mkdir(parents=True, exist_ok=True)

    from dotenv import load_dotenv
    from bfcl_eval.constants.eval_config import DOTENV_PATH
    load_dotenv(dotenv_path=DOTENV_PATH, verbose=True, override=True)

    bfcl_args = SimpleNamespace(
        model=[compressed_key],
        test_category=[CATEGORY],
        temperature=0.001,
        include_input_log=False,
        exclude_state_log=False,
        num_gpus=1,
        num_threads=1,  # Sequential for stability
        gpu_memory_utilization=0.9,
        backend="vllm",
        skip_server_setup=True,
        local_model_path=None,
        result_dir=result_dir,
        allow_overwrite=True,
        run_ids=True,  # <-- Use run_ids mechanism
        enable_lora=False,
        max_lora_rank=None,
        lora_modules=None,
    )

    from bfcl_eval._llm_response_generation import main as generation_main
    generation_main(bfcl_args)


def check_results(entry_ids):
    """Check which entries have been generated and their status."""
    result_file = (
        RETEST_RESULT_DIR / "bfcl_results"
        / "Qwen3-30B-A3B-compressed-k1-t2"
        / "multi_turn"
        / "BFCL_v4_multi_turn_long_context_result.json"
    )

    if not result_file.exists():
        print(f"  Result file not found: {result_file}")
        return {}

    results = {}
    with open(result_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            eid = entry.get("id", "")
            results[eid] = entry

    expected_ids = {f"{CATEGORY}_{i}" for i in entry_ids}
    found = expected_ids & set(results.keys())
    missing = expected_ids - set(results.keys())

    print(f"\n  Results check:")
    print(f"    Expected: {len(expected_ids)}, Found: {len(found)}, Missing: {len(missing)}")
    if missing:
        print(f"    Missing IDs: {sorted(missing)}")

    for eid in sorted(found):
        r = results[eid]
        result_data = r.get("result", [])
        n_turns = len(result_data)
        # Check prompt snapshots for compression events
        snapshots = r.get("prompt_snapshots", [])
        compressions = [s for s in snapshots if s.get("type") == "compression"]
        print(f"    {eid}: {n_turns} turns, {len(compressions)} compressions")
        for comp in compressions:
            pre = comp.get("pre_tokens_est", "?")
            post = comp.get("post_tokens_est", "?")
            c1 = comp.get("C1_tokens", "?")
            print(f"      compression: {pre}→{post} tokens, C1={c1}")

    return results


def check_prompt_logs(entry_ids):
    """Check prompt logs for compression details."""
    log_dir = RETEST_PROMPT_LOG_DIR
    if not log_dir.exists():
        print(f"  Prompt log dir not found: {log_dir}")
        return

    for i in entry_ids:
        log_file = log_dir / f"{CATEGORY}_{i}.jsonl"
        if not log_file.exists():
            print(f"  No prompt log for {CATEGORY}_{i}")
            continue

        with open(log_file) as f:
            entries = [json.loads(line) for line in f if line.strip()]

        compressions = [e for e in entries if e.get("type") == "compression"]
        queries = [e for e in entries if e.get("type") == "query"]
        print(f"  {CATEGORY}_{i}: {len(queries)} queries, {len(compressions)} compressions")
        for comp in compressions:
            info = comp.get("compression_info", {})
            c1 = info.get("C1_tokens", "?")
            c2 = info.get("C2_tokens", "?")
            print(f"    C1={c1} C2={c2} cut_point={info.get('cut_point', '?')}")


def main():
    print("=" * 70)
    print("  RETEST: Compressed samples with backward snap + thinking enabled")
    print(f"  Samples: {COMPRESSED_SAMPLE_IDS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Output dir: {RETEST_RESULT_DIR}")
    print("=" * 70)

    # Pre-flight health check
    print("\n[Pre-flight] Health check...")
    ok, report = check_health()
    print(report)
    if not ok:
        print("ABORT: Health check failed!")
        sys.exit(1)

    # Create output directories
    RETEST_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    RETEST_PROMPT_LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Split into batches
    batches = []
    for i in range(0, len(COMPRESSED_SAMPLE_IDS), BATCH_SIZE):
        batches.append(COMPRESSED_SAMPLE_IDS[i:i + BATCH_SIZE])

    print(f"\n  {len(batches)} batches: {batches}")

    all_completed = []
    for batch_idx, batch_ids in enumerate(batches):
        print(f"\n{'='*70}")
        print(f"  BATCH {batch_idx + 1}/{len(batches)}: IDs {batch_ids}")
        print(f"{'='*70}")

        t0 = time.time()
        try:
            run_batch(batch_ids, batch_idx + 1)
        except Exception as e:
            print(f"\n  ERROR in batch {batch_idx + 1}: {e}")
            import traceback
            traceback.print_exc()

            print("\n  [Post-error] Health check...")
            ok, report = check_health()
            print(report)
            print(f"\n  Failed batch IDs: {batch_ids}")
            print(f"  Completed so far: {all_completed}")
            print(f"\n  To resume, edit COMPRESSED_SAMPLE_IDS to start from the failed batch.")
            sys.exit(1)

        elapsed = time.time() - t0
        print(f"\n  Batch {batch_idx + 1} completed in {elapsed:.1f}s")

        # Post-batch health check
        print(f"\n  [Post-batch] Health check...")
        ok, report = check_health()
        print(report)

        # Check results
        all_so_far = all_completed + batch_ids
        check_results(all_so_far)
        check_prompt_logs(batch_ids)

        all_completed.extend(batch_ids)

        if batch_idx < len(batches) - 1:
            print(f"\n  --- Completed batch {batch_idx + 1}/{len(batches)} ---")
            print(f"  Completed IDs: {all_completed}")
            print(f"  Remaining: {[b for b in batches[batch_idx + 1:]]}")

            if not ok:
                print("\n  WARNING: Health check issues detected!")
                print("  Pausing. Fix issues and re-run to continue from next batch.")
                sys.exit(1)

    # Final summary
    print(f"\n{'='*70}")
    print(f"  ALL BATCHES COMPLETE")
    print(f"  Completed IDs: {all_completed}")
    print(f"  Results: {RETEST_RESULT_DIR / 'bfcl_results'}")
    print(f"  Prompt logs: {RETEST_PROMPT_LOG_DIR}")
    print(f"{'='*70}")

    # Show final results
    check_results(all_completed)

    # Cleanup run_ids file
    if TEST_IDS_FILE.exists():
        TEST_IDS_FILE.unlink()
        print(f"\n  Cleaned up {TEST_IDS_FILE}")


if __name__ == "__main__":
    main()
