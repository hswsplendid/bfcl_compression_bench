#!/usr/bin/env python3
"""
GLM-4-9B-0414 BFCL multi_turn_long_context test runner.

Tests both baseline and compressed modes on the first 20 samples.
Runs in batches of 4 with health checks, swap monitoring, and
per-sample validation.

Usage:
    python3 run_glm4_test.py --mode baseline        # baseline only
    python3 run_glm4_test.py --mode compressed       # compressed only
    python3 run_glm4_test.py --mode both             # both (default)
    python3 run_glm4_test.py --mode compressed --ids 5 6 7  # specific IDs
"""

import argparse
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
MODEL_KEY = "GLM-4-9B-0414"
PROXY_URL = "http://localhost:6003/v1"
VLLM_URL = "http://localhost:8005/v1"
CATEGORY = "multi_turn_long_context"
BFCL_ROOT = Path("/root/gorilla/berkeley-function-call-leaderboard")
TEST_IDS_FILE = BFCL_ROOT / "test_case_ids_to_generate.json"

# Which samples to test (first 20 out of 200)
ALL_SAMPLE_IDS = list(range(20))
BATCH_SIZE = 4

# Result directories
RESULTS_BASE = BENCH_ROOT / "results"

# Swap threshold (MB) - warn if used swap exceeds this
SWAP_WARN_THRESHOLD_MB = 8000


def get_dirs(mode):
    """Get result/prompt_log dirs for a mode."""
    base = RESULTS_BASE / f"glm4_{mode}"
    return {
        "result_dir": base / "bfcl_results",
        "prompt_log_dir": base / "prompt_logs",
        "score_dir": base / "bfcl_scores",
    }


# ==============================================================
# Health checks
# ==============================================================

def check_health(verbose=True):
    """Check vLLM, proxy, and swap. Returns (ok, report, swap_used_mb)."""
    import urllib.request
    lines = []
    ok = True
    swap_used_mb = 0

    for name, url in [("vLLM", f"{VLLM_URL}/models"),
                       ("Proxy", f"{PROXY_URL}/models")]:
        try:
            resp = urllib.request.urlopen(url, timeout=15)
            data = json.loads(resp.read())
            models = [m["id"] for m in data.get("data", [])]
            lines.append(f"  {name}: OK ({', '.join(models[:1])})")
        except Exception as e:
            lines.append(f"  {name}: FAIL ({e})")
            ok = False

    # Swap check
    try:
        r = subprocess.run(["free", "-m"], capture_output=True, text=True)
        for l in r.stdout.splitlines():
            if "Swap" in l:
                parts = l.split()
                if len(parts) >= 3:
                    swap_used_mb = int(parts[2])
                lines.append(f"  Swap used: {swap_used_mb}MB")
                if swap_used_mb > SWAP_WARN_THRESHOLD_MB:
                    lines.append(f"  *** SWAP WARNING: {swap_used_mb}MB > {SWAP_WARN_THRESHOLD_MB}MB ***")
    except Exception as e:
        lines.append(f"  Swap check failed: {e}")

    # Check CB process (vllm engine body)
    try:
        r = subprocess.run(["pgrep", "-f", "split_engine_core_launcher"], capture_output=True, text=True)
        pids = r.stdout.strip().split("\n")
        pids = [p for p in pids if p]
        lines.append(f"  Engine procs: {len(pids)} running")
        if len(pids) == 0:
            lines.append("  *** ENGINE PROCS: NONE RUNNING! ***")
            ok = False
    except:
        pass

    report = "\n".join(lines)
    if verbose:
        print(report)
    return ok, report, swap_used_mb


def fix_swap():
    """Try to free swap by clearing caches."""
    print("  [FIX] Attempting to free swap...")
    try:
        subprocess.run(["sync"], check=True)
        subprocess.run(["bash", "-c", "echo 3 > /proc/sys/vm/drop_caches"], check=True)
        time.sleep(2)
        r = subprocess.run(["free", "-m"], capture_output=True, text=True)
        for l in r.stdout.splitlines():
            if "Swap" in l:
                print(f"  [FIX] After clearing: {l.strip()}")
    except Exception as e:
        print(f"  [FIX] Error: {e}")


# ==============================================================
# Result management
# ==============================================================

def get_result_file(mode):
    """Get the BFCL result JSONL file path."""
    dirs = get_dirs(mode)
    handler_key = (
        f"{MODEL_KEY}-baseline" if mode == "baseline"
        else f"{MODEL_KEY}-compressed-k1-t2"
    )
    return (
        dirs["result_dir"] / handler_key
        / "multi_turn" / f"BFCL_v4_{CATEGORY}_result.json"
    )


def load_results(mode):
    """Load existing result entries as dict {id: entry}."""
    result_file = get_result_file(mode)
    if not result_file.exists():
        return {}
    results = {}
    with open(result_file) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                e = json.loads(line.strip())
                results[e["id"]] = e
            except:
                pass
    return results


def is_entry_valid(entry):
    """Check if a result entry looks valid."""
    result = entry.get("result", [])
    if not result:
        return False, "empty result"
    # Check for corrupted single-char results
    if all(isinstance(r, str) and len(r) <= 2 for r in result):
        return False, f"corrupted: {len(result)} tiny results"
    snapshots = entry.get("prompt_snapshots", [])
    if not snapshots:
        return False, "no prompt_snapshots"
    return True, "ok"


def has_prompt_log(mode, entry_id):
    """Check if prompt log exists."""
    dirs = get_dirs(mode)
    log_path = Path(dirs["prompt_log_dir"]) / f"{entry_id}.jsonl"
    return log_path.exists() and log_path.stat().st_size > 0


def analyze_entry(entry, mode):
    """Analyze a single result entry. Returns (valid, has_compression, c1_ok)."""
    eid = entry["id"]
    result = entry.get("result", [])
    snapshots = entry.get("prompt_snapshots", [])
    compressions = [s for s in snapshots if s.get("type") == "compression"]
    queries = [s for s in snapshots if s.get("type") == "query"]

    valid, reason = is_entry_valid(entry)
    has_log = has_prompt_log(mode, eid)
    has_compression = len(compressions) > 0
    c1_ok = True

    print(f"  {eid}:")
    print(f"    valid={valid} ({reason}), turns={len(result)}, "
          f"queries={len(queries)}, compressions={len(compressions)}, "
          f"log={'YES' if has_log else 'MISSING'}")

    for ci, comp in enumerate(compressions):
        pre = comp.get("pre_tokens_est", "?")
        post = comp.get("post_tokens_est", "?")
        c1 = comp.get("C1_tokens", "?")
        c2 = comp.get("C2_tokens", "?")
        print(f"    compression #{ci+1}: {pre}->{post} tok, C1={c1}, C2={c2}")
        if c1 != "?" and c1 < 2000:
            print(f"    *** WARNING: C1={c1} < 2000! ***")
            c1_ok = False

    return valid, has_compression, c1_ok


# ==============================================================
# BFCL generation
# ==============================================================

def setup_env():
    """Setup environment for BFCL."""
    from config import MODEL_REGISTRY, VLLM_API_KEY
    os.environ["OPENAI_BASE_URL"] = PROXY_URL
    os.environ["OPENAI_API_KEY"] = "EMPTY"
    # Also set REMOTE_ vars for compatibility
    os.environ["REMOTE_OPENAI_BASE_URL"] = PROXY_URL
    os.environ["REMOTE_OPENAI_API_KEY"] = "EMPTY"


def register_handlers():
    """Register GLM-4 handlers."""
    from glm_model_patch import register_glm4
    baseline_key, compressed_key = register_glm4(
        model_key=MODEL_KEY,
        proxy_url=PROXY_URL,
    )
    return baseline_key, compressed_key


def run_batch(entry_ids, handler_key, mode):
    """Run generation for a batch of entry IDs."""
    dirs = get_dirs(mode)
    result_dir = dirs["result_dir"]
    result_dir.mkdir(parents=True, exist_ok=True)
    Path(dirs["prompt_log_dir"]).mkdir(parents=True, exist_ok=True)

    # Write test IDs
    full_ids = [f"{CATEGORY}_{i}" for i in entry_ids]
    with open(TEST_IDS_FILE, "w") as f:
        json.dump({CATEGORY: full_ids}, f, indent=2)

    from dotenv import load_dotenv
    from bfcl_eval.constants.eval_config import DOTENV_PATH
    load_dotenv(dotenv_path=DOTENV_PATH, verbose=True, override=True)

    bfcl_args = SimpleNamespace(
        model=[handler_key],
        test_category=[CATEGORY],
        temperature=0.001,
        include_input_log=False,
        exclude_state_log=False,
        num_gpus=1,
        num_threads=1,
        gpu_memory_utilization=0.9,
        backend="vllm",
        skip_server_setup=True,
        local_model_path=None,
        result_dir=result_dir,
        allow_overwrite=True,
        run_ids=True,
        enable_lora=False,
        max_lora_rank=None,
        lora_modules=None,
    )

    from bfcl_eval._llm_response_generation import main as generation_main
    generation_main(bfcl_args)


def run_evaluation(handler_key, mode):
    """Run BFCL evaluation on generated results."""
    dirs = get_dirs(mode)
    score_dir = dirs["score_dir"]
    score_dir.mkdir(parents=True, exist_ok=True)

    from dotenv import load_dotenv
    from bfcl_eval.constants.eval_config import DOTENV_PATH
    load_dotenv(dotenv_path=DOTENV_PATH, verbose=True, override=True)

    from bfcl_eval.eval_checker.eval_runner import main as evaluation_main
    evaluation_main(
        model=[handler_key],
        test_categories=[CATEGORY],
        result_dir=dirs["result_dir"],
        score_dir=score_dir,
        partial_eval=True,
    )


def load_scores(mode, handler_key):
    """Load evaluation scores."""
    dirs = get_dirs(mode)
    score_file = (
        dirs["score_dir"] / handler_key
        / "multi_turn" / f"BFCL_v4_{CATEGORY}_score.json"
    )
    if not score_file.exists():
        # Try alternate patterns
        score_dir = dirs["score_dir"]
        candidates = list(score_dir.rglob(f"*{CATEGORY}*score*"))
        if candidates:
            score_file = candidates[0]
        else:
            return None

    scores = {}
    with open(score_file) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                e = json.loads(line.strip())
                scores[e["id"]] = e
            except:
                pass
    return scores


# ==============================================================
# Main test logic
# ==============================================================

def find_remaining_ids(mode, handler_key, target_ids):
    """Find which IDs still need to be run."""
    existing = load_results(mode)
    good = []
    bad = []
    remaining = []

    for sid in target_ids:
        full_id = f"{CATEGORY}_{sid}"
        if full_id in existing:
            valid, reason = is_entry_valid(existing[full_id])
            log_ok = has_prompt_log(mode, full_id)
            if valid and log_ok:
                good.append(sid)
            else:
                bad.append((sid, reason, log_ok))
                remaining.append(sid)
        else:
            remaining.append(sid)

    return good, bad, remaining


def run_mode(mode, handler_key, target_ids, force_ids=None, batch_size=4):
    """Run tests for a single mode (baseline or compressed)."""
    print(f"\n{'='*70}")
    print(f"  MODE: {mode.upper()} | Handler: {handler_key}")
    print(f"  Target IDs: {target_ids[:10]}{'...' if len(target_ids) > 10 else ''}")
    print(f"{'='*70}")

    if force_ids is not None:
        good, bad, remaining = [], [], force_ids
    else:
        good, bad, remaining = find_remaining_ids(mode, handler_key, target_ids)

    print(f"\n[Status]")
    print(f"  Good (keep): {good}")
    if bad:
        print(f"  Bad (re-run): {[(s, r) for s, r, _ in bad]}")
    print(f"  Remaining: {remaining}")

    if not remaining:
        print("  All entries complete!")
        return True

    # Split into batches
    batches = [remaining[i:i + batch_size] for i in range(0, len(remaining), batch_size)]
    print(f"  Batches: {batches}")

    all_completed = list(good)  # Start with already-good IDs

    for bi, batch in enumerate(batches):
        print(f"\n{'='*60}")
        print(f"  BATCH {bi+1}/{len(batches)} [{mode}]: IDs {batch}")
        print(f"{'='*60}")

        # Pre-batch health check
        print("\n  [Pre-batch health]")
        ok, report, swap_mb = check_health()
        if not ok:
            print("  *** Services down! Attempting recovery... ***")
            time.sleep(5)
            ok, report, swap_mb = check_health()
            if not ok:
                print("  ABORT: Cannot recover services!")
                return False

        if swap_mb > SWAP_WARN_THRESHOLD_MB:
            print("  [SWAP] High swap usage, attempting cleanup...")
            fix_swap()
            _, _, swap_mb = check_health(verbose=False)
            if swap_mb > SWAP_WARN_THRESHOLD_MB:
                print(f"  [SWAP] Still high ({swap_mb}MB), proceeding with caution...")

        # Run batch
        t0 = time.time()
        try:
            run_batch(batch, handler_key, mode)
        except Exception as e:
            print(f"\n  *** ERROR in batch {bi+1}: {e} ***")
            import traceback
            traceback.print_exc()

            print("\n  [Post-error health]")
            ok, report, swap_mb = check_health()
            if not ok:
                print("  Services crashed! Stopping.")
                print(f"  Completed so far: {all_completed}")
                print(f"  Failed batch: {batch}")
                return False
            # If services OK, try to continue with remaining batches
            print("  Services OK, will try remaining batches...")
            continue

        elapsed = time.time() - t0
        print(f"\n  Batch done in {elapsed:.0f}s")

        # Validate batch results
        results = load_results(mode)
        batch_ok = True
        for sid in batch:
            fid = f"{CATEGORY}_{sid}"
            if fid in results:
                valid, has_comp, c1_ok = analyze_entry(results[fid], mode)
                if not valid:
                    print(f"    *** {fid}: INVALID ***")
                    batch_ok = False
                elif mode == "compressed" and has_comp and not c1_ok:
                    print(f"    *** {fid}: C1 < 2000! (but result exists) ***")
                all_completed.append(sid)
            else:
                print(f"    *** {fid}: NOT FOUND in results! ***")
                batch_ok = False

        # Post-batch health check
        print(f"\n  [Post-batch health]")
        ok, report, swap_mb = check_health()

        if not ok:
            print("  *** Services crashed after batch! ***")
            if swap_mb > SWAP_WARN_THRESHOLD_MB:
                fix_swap()
            time.sleep(5)
            ok, _, _ = check_health()
            if not ok:
                print("  Cannot recover. Stopping.")
                print(f"  Completed: {all_completed}")
                return False

        if not batch_ok:
            print("  *** Some entries failed in this batch ***")

    return True


def print_final_summary(modes, handler_keys, target_ids):
    """Print final summary with accuracy analysis."""
    print(f"\n{'='*70}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*70}")

    for mode, key in zip(modes, handler_keys):
        print(f"\n--- {mode.upper()} (handler={key}) ---")
        results = load_results(mode)
        total = 0
        valid_count = 0
        compression_count = 0

        for sid in target_ids:
            fid = f"{CATEGORY}_{sid}"
            if fid in results:
                total += 1
                valid, has_comp, c1_ok = analyze_entry(results[fid], mode)
                if valid:
                    valid_count += 1
                if has_comp:
                    compression_count += 1
            else:
                print(f"  {fid}: MISSING")

        print(f"\n  Total: {total}/{len(target_ids)}, Valid: {valid_count}, "
              f"With compression: {compression_count}")


def run_evaluation_and_compare(modes, handler_keys, target_ids):
    """Run evaluation and compare accuracy."""
    print(f"\n{'='*70}")
    print(f"  EVALUATION & COMPARISON")
    print(f"{'='*70}")

    for mode, key in zip(modes, handler_keys):
        print(f"\n--- Evaluating {mode.upper()} ---")
        try:
            run_evaluation(key, mode)
        except Exception as e:
            print(f"  Evaluation error: {e}")
            import traceback
            traceback.print_exc()
            continue

        # Load and display scores
        scores = load_scores(mode, key)
        if scores:
            correct = sum(1 for s in scores.values() if s.get("valid", False))
            total = len(scores)
            print(f"\n  Accuracy: {correct}/{total} = {correct/total*100:.1f}%")

            # Show per-sample results
            for sid in target_ids:
                fid = f"{CATEGORY}_{sid}"
                if fid in scores:
                    s = scores[fid]
                    status = "PASS" if s.get("valid", False) else "FAIL"
                    print(f"    {fid}: {status}")
        else:
            print("  No scores found.")


def main():
    parser = argparse.ArgumentParser(description="GLM-4 BFCL multi_turn_long_context test")
    parser.add_argument("--mode", choices=["baseline", "compressed", "both"],
                        default="both", help="Test mode")
    parser.add_argument("--ids", nargs="*", type=int, default=None,
                        help="Specific sample IDs to run")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only run evaluation (skip generation)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="Batch size")
    args = parser.parse_args()

    batch_size = args.batch_size

    target_ids = args.ids if args.ids else ALL_SAMPLE_IDS

    print("=" * 70)
    print(f"  GLM-4-9B-0414 BFCL multi_turn_long_context Test")
    print(f"  Mode: {args.mode}")
    print(f"  Samples: {target_ids}")
    print(f"  Batch size: {batch_size}")
    print("=" * 70)

    # Health check
    print("\n[Pre-flight health check]")
    ok, report, swap_mb = check_health()
    if not ok:
        print("ABORT: Services not ready!")
        sys.exit(1)

    # Setup
    setup_env()
    baseline_key, compressed_key = register_handlers()

    modes = (
        ["baseline", "compressed"] if args.mode == "both"
        else [args.mode]
    )
    handler_keys = []
    for m in modes:
        handler_keys.append(baseline_key if m == "baseline" else compressed_key)

    if not args.eval_only:
        # Run generation for each mode
        for mode, key in zip(modes, handler_keys):
            success = run_mode(mode, key, target_ids,
                               force_ids=args.ids, batch_size=batch_size)
            if not success:
                print(f"\n  {mode} testing stopped due to errors.")

    # Print summary
    print_final_summary(modes, handler_keys, target_ids)

    # Run evaluation
    run_evaluation_and_compare(modes, handler_keys, target_ids)


if __name__ == "__main__":
    main()
