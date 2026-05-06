#!/usr/bin/env python3
"""
Retest backward-snap compressor with thinking DISABLED.

Same as retest_incremental.py but with disable_thinking=True,
results stored in results/retest_backsnap_nothink/.
Accepts optional CLI args to specify which IDs to run.

Usage:
    python3 retest_backsnap_nothink.py                     # auto-detect remaining
    python3 retest_backsnap_nothink.py 103 110 121 131     # run specific IDs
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
ALL_SAMPLE_IDS = [8, 62, 65, 67, 89, 95, 103, 110, 121, 131]
CATEGORY = "multi_turn_long_context"
BFCL_ROOT = Path("/root/gorilla/berkeley-function-call-leaderboard")
TEST_IDS_FILE = BFCL_ROOT / "test_case_ids_to_generate.json"

RETEST_DIR = BENCH_ROOT / "results" / "retest_backsnap_nothink"
RESULT_DIR = RETEST_DIR / "bfcl_results"
PROMPT_LOG_DIR = RETEST_DIR / "prompt_logs"
RESULT_FILE = (
    RESULT_DIR / "Qwen3-30B-A3B-compressed-k1-t2"
    / "multi_turn" / "BFCL_v4_multi_turn_long_context_result.json"
)

BATCH_SIZE = 4


def check_health():
    """Return (ok, report_str)."""
    import urllib.request
    lines = []
    ok = True
    for name, url in [("vLLM", "http://localhost:8005/v1/models"),
                       ("Proxy", "http://localhost:6003/v1/models")]:
        try:
            resp = urllib.request.urlopen(url, timeout=10)
            data = json.loads(resp.read())
            lines.append(f"  {name}: OK")
        except Exception as e:
            lines.append(f"  {name}: FAIL ({e})")
            ok = False
    try:
        r = subprocess.run(["free", "-h"], capture_output=True, text=True)
        for l in r.stdout.splitlines():
            if "Swap" in l:
                lines.append(f"  {l.strip()}")
    except:
        pass
    return ok, "\n".join(lines)


def load_existing_results():
    """Load existing result entries as dict {id: entry}."""
    if not RESULT_FILE.exists():
        return {}
    results = {}
    with open(RESULT_FILE) as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line.strip())
            results[e["id"]] = e
    return results


def is_entry_valid(entry):
    """Check if an entry looks valid (not corrupted)."""
    result = entry.get("result", [])
    if not result:
        return False, "empty result"
    if all(isinstance(r, str) and len(r) <= 2 for r in result):
        return False, f"corrupted: result split into {len(result)} chars"
    snapshots = entry.get("prompt_snapshots", [])
    if not snapshots:
        return False, "no prompt_snapshots"
    return True, "ok"


def has_prompt_log(entry_id):
    """Check if prompt log exists and is non-empty."""
    log_path = PROMPT_LOG_DIR / f"{entry_id}.jsonl"
    return log_path.exists() and log_path.stat().st_size > 0


def analyze_entry(entry):
    """Analyze a single entry: compressions, C1, validity."""
    eid = entry["id"]
    result = entry.get("result", [])
    snapshots = entry.get("prompt_snapshots", [])
    compressions = [s for s in snapshots if s.get("type") == "compression"]
    queries = [s for s in snapshots if s.get("type") == "query"]

    valid, reason = is_entry_valid(entry)
    has_log = has_prompt_log(eid)

    print(f"  {eid}:")
    print(f"    valid={valid} ({reason}), turns={len(result)}, "
          f"queries={len(queries)}, compressions={len(compressions)}, "
          f"prompt_log={'YES' if has_log else 'MISSING'}")

    for ci, comp in enumerate(compressions):
        pre = comp.get("pre_tokens_est", "?")
        post = comp.get("post_tokens_est", "?")
        c1 = comp.get("C1_tokens", "?")
        c2 = comp.get("C2_tokens", "?")
        cut = comp.get("cut_index", "?")
        print(f"    compression #{ci+1}: {pre}->{post} tok, "
              f"C1={c1}, C2={c2}, cut_idx={cut}")
        if c1 != "?" and c1 < 2000:
            print(f"    *** WARNING: C1={c1} < 2000! ***")

    log_path = PROMPT_LOG_DIR / f"{eid}.jsonl"
    if log_path.exists():
        with open(log_path) as f:
            log_entries = [json.loads(l.strip()) for l in f if l.strip()]
        log_comps = [le for le in log_entries if le.get("type") == "compression"]
        for ci, lc in enumerate(log_comps):
            info = lc.get("compression_info", {})
            c1 = info.get("C1_tokens", "?")
            c2 = info.get("C2_tokens", "?")
            if c1 != "?":
                print(f"    prompt_log comp #{ci+1}: C1={c1}, C2={c2}")

    return valid, has_log


def find_remaining_ids(force_ids=None):
    """Determine which IDs still need to be run."""
    if force_ids is not None:
        # When specific IDs given, always run them (overwrite)
        return [], [], force_ids

    existing = load_existing_results()
    remaining = []
    good = []
    bad = []

    for sid in ALL_SAMPLE_IDS:
        full_id = f"{CATEGORY}_{sid}"
        if full_id in existing:
            valid, reason = is_entry_valid(existing[full_id])
            has_log = has_prompt_log(full_id)
            if valid and has_log:
                good.append(sid)
            else:
                bad.append((sid, reason, has_log))
                remaining.append(sid)
        else:
            remaining.append(sid)

    return good, bad, remaining


def setup_env():
    """Setup environment for BFCL generation."""
    from config import (DEFAULT_MODEL, MODEL_REGISTRY, VLLM_API_BASE,
                        VLLM_API_KEY, PROXY_URL)
    api_base = PROXY_URL if PROXY_URL else VLLM_API_BASE
    os.environ["REMOTE_OPENAI_BASE_URL"] = api_base
    os.environ["REMOTE_OPENAI_API_KEY"] = VLLM_API_KEY
    os.environ["REMOTE_OPENAI_TOKENIZER_PATH"] = MODEL_REGISTRY[DEFAULT_MODEL]["tokenizer_path"]


def register_handler():
    """Register compressed handler with thinking DISABLED (backward snap still active)."""
    from config import (
        COMPRESS_AFTER_TURN, COMPRESS_MODE, CONTEXT_WINDOW,
        DEFAULT_MODEL, KEEP_RECENT_TURNS, KEEP_RECENT_TOKENS_BUDGET,
        QUALITY_GUARD_ENABLED, QUALITY_GUARD_MAX_RETRIES,
        RESERVE_TOKENS, SUMMARY_MAX_TOKENS, TOKEN_THRESHOLD,
        USE_STRUCTURED_INSTRUCTIONS, PRESERVED_RECENT_TURNS,
    )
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
        disable_thinking=True,  # KEY: thinking DISABLED
    )

    # Override prompt log dir
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    handler_cls = MODEL_CONFIG_MAPPING[compressed_key].model_handler
    handler_cls._prompt_log_dir = str(PROMPT_LOG_DIR)

    return compressed_key


def run_ids(entry_ids, compressed_key):
    """Run generation for specific entry IDs via BFCL."""
    full_ids = [f"{CATEGORY}_{i}" for i in entry_ids]
    with open(TEST_IDS_FILE, "w") as f:
        json.dump({CATEGORY: full_ids}, f, indent=2)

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
        num_threads=1,
        gpu_memory_utilization=0.9,
        backend="vllm",
        skip_server_setup=True,
        local_model_path=None,
        result_dir=RESULT_DIR,
        allow_overwrite=True,
        run_ids=True,
        enable_lora=False,
        max_lora_rank=None,
        lora_modules=None,
    )

    from bfcl_eval._llm_response_generation import main as generation_main
    generation_main(bfcl_args)


def main():
    # Parse CLI args for specific IDs
    force_ids = None
    if len(sys.argv) > 1:
        force_ids = [int(x) for x in sys.argv[1:]]
        for sid in force_ids:
            if sid not in ALL_SAMPLE_IDS:
                print(f"ERROR: {sid} not in ALL_SAMPLE_IDS={ALL_SAMPLE_IDS}")
                sys.exit(1)

    print("=" * 70)
    print("  RETEST: backward snap + thinking DISABLED")
    print("=" * 70)

    # Health check
    ok, report = check_health()
    print(f"\n[Health]\n{report}")
    if not ok:
        print("ABORT: Services down!")
        sys.exit(1)

    # Create dirs
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PROMPT_LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Determine what needs to be done
    good, bad, remaining = find_remaining_ids(force_ids)
    print(f"\n[Status]")
    if force_ids:
        print(f"  Force run IDs: {force_ids}")
    else:
        print(f"  Good (keep): {good}")
        print(f"  Bad (re-run): {[(s, r) for s, r, _ in bad]}")
        print(f"  Missing: {[s for s in remaining if s not in [b[0] for b in bad]]}")
    print(f"  Total to run: {remaining}")

    if not remaining:
        print("\nAll entries complete! Analyzing...")
        existing = load_existing_results()
        for sid in ALL_SAMPLE_IDS:
            fid = f"{CATEGORY}_{sid}"
            if fid in existing:
                analyze_entry(existing[fid])
        return

    # Setup
    setup_env()
    compressed_key = register_handler()

    # Run in batches
    batches = []
    for i in range(0, len(remaining), BATCH_SIZE):
        batches.append(remaining[i:i + BATCH_SIZE])

    print(f"\n  Batches to run: {batches}")

    for bi, batch in enumerate(batches):
        print(f"\n{'='*70}")
        print(f"  BATCH {bi+1}/{len(batches)}: {batch}")
        print(f"{'='*70}")

        t0 = time.time()
        try:
            run_ids(batch, compressed_key)
        except Exception as e:
            print(f"\n  ERROR: {e}")
            import traceback
            traceback.print_exc()
            ok, report = check_health()
            print(f"\n[Post-error health]\n{report}")
            print(f"  Remaining unfinished: {batch}")
            sys.exit(1)

        elapsed = time.time() - t0
        print(f"\n  Batch done in {elapsed:.0f}s")

        # Analyze this batch
        existing = load_existing_results()
        all_ok = True
        for sid in batch:
            fid = f"{CATEGORY}_{sid}"
            if fid in existing:
                valid, has_log = analyze_entry(existing[fid])
                if not valid or not has_log:
                    print(f"    *** {fid}: NEEDS RE-RUN (valid={valid}, log={has_log})")
                    all_ok = False
            else:
                print(f"    *** {fid}: NOT FOUND in results!")
                all_ok = False

        # Health check after batch
        ok, report = check_health()
        print(f"\n[Post-batch health]\n{report}")

        if not ok:
            print("  WARNING: Service issues! Stopping.")
            sys.exit(1)

        if not all_ok:
            print("  WARNING: Some entries failed! Check above.")

    # Final summary
    print(f"\n{'='*70}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*70}")
    existing = load_existing_results()
    for sid in ALL_SAMPLE_IDS:
        fid = f"{CATEGORY}_{sid}"
        if fid in existing:
            analyze_entry(existing[fid])
        else:
            print(f"  {fid}: MISSING")


if __name__ == "__main__":
    main()
