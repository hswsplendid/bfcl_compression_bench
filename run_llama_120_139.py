#!/usr/bin/env python3
"""
Llama-3.3-70B-Instruct BFCL multi_turn_long_context test runner for samples 120-139.

Runs in batches of 4 with strict monitoring:
- After each batch: check swap, vLLM, proxy health
- Validate C1 > 2000 for compressed samples with compression events
- Preserve valid results, never delete prompt logs
- If services crash, recover and continue from where we left off

Usage:
    python3 run_llama_120_139.py --mode baseline
    python3 run_llama_120_139.py --mode compressed
    python3 run_llama_120_139.py --mode both
    python3 run_llama_120_139.py --mode baseline --ids 80 81 82 83
    python3 run_llama_120_139.py --eval-only          # only evaluate
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

BENCH_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(BENCH_ROOT))

# ---- Configuration ----
MODEL_KEY = "Llama-3.3-70B-Instruct"
PROXY_URL = "http://localhost:6003/v1"
VLLM_URL = "http://localhost:8005/v1"
CATEGORY = "multi_turn_long_context"
BFCL_ROOT = Path("/root/gorilla/berkeley-function-call-leaderboard")
TEST_IDS_FILE = BFCL_ROOT / "test_case_ids_to_generate.json"

# Default target: samples 120-139
DEFAULT_IDS = list(range(120, 140))
BATCH_SIZE = 4

# Result directories
RESULTS_BASE = BENCH_ROOT / "results"

SWAP_WARN_MB = 8000
C1_MIN_TOKENS = 2000

# Max retries for vllm restart
MAX_RESTART_RETRIES = 2


def log(msg, level="INFO"):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)


# ==============================================================
# Health & Recovery
# ==============================================================

def check_vllm():
    """Check vLLM health. Returns True if responsive."""
    try:
        resp = urllib.request.urlopen(f"{VLLM_URL}/models", timeout=15)
        data = json.loads(resp.read())
        models = [m["id"] for m in data.get("data", [])]
        return True, models
    except Exception as e:
        return False, str(e)


def check_proxy():
    """Check proxy health. Returns True if responsive."""
    try:
        resp = urllib.request.urlopen(f"{PROXY_URL}/models", timeout=15)
        data = json.loads(resp.read())
        models = [m["id"] for m in data.get("data", [])]
        return True, models
    except Exception as e:
        return False, str(e)


def get_swap_used():
    """Get swap used in MB."""
    try:
        r = subprocess.run(["free", "-m"], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if "Swap" in line:
                parts = line.split()
                if len(parts) >= 3:
                    return int(parts[2])
    except:
        pass
    return -1


def get_gpu_info():
    """Get GPU memory usage."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )
        gpus = []
        for line in r.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                gpus.append({"id": int(parts[0]), "used_mb": int(parts[1]), "total_mb": int(parts[2])})
        return gpus
    except:
        return []


def full_health_check():
    """Comprehensive health check. Returns (all_ok, details_dict)."""
    details = {}

    # vLLM
    vllm_ok, vllm_info = check_vllm()
    details["vllm"] = {"ok": vllm_ok, "info": vllm_info}

    # Proxy
    proxy_ok, proxy_info = check_proxy()
    details["proxy"] = {"ok": proxy_ok, "info": proxy_info}

    # Swap
    swap_mb = get_swap_used()
    details["swap"] = {"used_mb": swap_mb, "warn": swap_mb > SWAP_WARN_MB}

    # GPU
    gpus = get_gpu_info()
    details["gpus"] = gpus

    # Engine processes
    try:
        r = subprocess.run(["pgrep", "-f", "split_engine_core_launcher"], capture_output=True, text=True)
        pids = [p for p in r.stdout.strip().split("\n") if p]
        details["engine_procs"] = len(pids)
    except:
        details["engine_procs"] = -1

    all_ok = vllm_ok and proxy_ok
    return all_ok, details


def print_health(details):
    """Print health check details."""
    v = details["vllm"]
    p = details["proxy"]
    s = details["swap"]
    log(f"  vLLM: {'OK' if v['ok'] else 'FAIL'} ({v['info']})")
    log(f"  Proxy: {'OK' if p['ok'] else 'FAIL'} ({p['info']})")
    log(f"  Swap: {s['used_mb']}MB {'⚠ HIGH' if s['warn'] else '✓'}")
    log(f"  Engine procs: {details['engine_procs']}")
    # Show GPUs 0-3 (used by vLLM)
    for g in details.get("gpus", []):
        if g["id"] <= 3:
            log(f"  GPU{g['id']}: {g['used_mb']}/{g['total_mb']} MB")


def fix_swap():
    """Try to reduce swap usage."""
    log("Attempting to free swap...")
    try:
        subprocess.run(["sync"], check=True, timeout=10)
        subprocess.run(["bash", "-c", "echo 3 > /proc/sys/vm/drop_caches"], check=True, timeout=10)
        time.sleep(3)
        new_swap = get_swap_used()
        log(f"Swap after cleanup: {new_swap}MB")
    except Exception as e:
        log(f"Swap cleanup error: {e}", "WARN")


def restart_proxy():
    """Restart the proxy server."""
    log("Restarting proxy...")
    # Kill existing
    subprocess.run(["pkill", "-f", "vllm_tool_proxy"], capture_output=True)
    time.sleep(2)

    # Start proxy
    cmd = (
        "nohup python -m vllm_tool_proxy.vllm_tool_proxy.server "
        "--backend-url http://10.10.111.43:8005 "
        "--port 6003 --tool-parser auto --native-template "
        "> /tmp/proxy.log 2>&1 &"
    )
    subprocess.run(["bash", "-c", cmd])
    time.sleep(5)

    ok, info = check_proxy()
    if ok:
        log(f"Proxy restarted successfully: {info}")
    else:
        log(f"Proxy restart FAILED: {info}", "ERROR")
    return ok


def wait_for_services(timeout=300):
    """Wait for vLLM and proxy to be ready."""
    log(f"Waiting for services (timeout={timeout}s)...")
    start = time.time()
    while time.time() - start < timeout:
        vllm_ok, _ = check_vllm()
        proxy_ok, _ = check_proxy()
        if vllm_ok and proxy_ok:
            log("All services ready!")
            return True
        if vllm_ok and not proxy_ok:
            log("vLLM ready, proxy not. Starting proxy...")
            restart_proxy()
            time.sleep(3)
            continue
        time.sleep(10)
        elapsed = int(time.time() - start)
        if elapsed % 30 == 0:
            log(f"  Still waiting... ({elapsed}s)")
    log("Timeout waiting for services!", "ERROR")
    return False


def ensure_services():
    """Ensure vLLM and proxy are running. Recovery if needed."""
    all_ok, details = full_health_check()
    print_health(details)

    if all_ok:
        return True

    # Try proxy restart first
    if details["vllm"]["ok"] and not details["proxy"]["ok"]:
        return restart_proxy()

    # vLLM is down - more serious
    if not details["vllm"]["ok"]:
        log("vLLM is down! Checking swap and attempting recovery...", "ERROR")

        if details["swap"]["warn"]:
            fix_swap()

        # Check if engine processes still exist
        if details["engine_procs"] > 0:
            log("Engine procs still running, vLLM controller may have crashed")
            log("Please restart vLLM manually: cd /root/vllm && ./split_serve.sh --all")
            log("Then re-run this script")
            return False

        log("All engine processes dead. Full restart needed.", "ERROR")
        log("Please restart vLLM: cd /root/vllm && ./split_serve.sh --all")
        return False

    return all_ok


# ==============================================================
# Result Management (Preserve existing results!)
# ==============================================================

def get_dirs(mode):
    """Get result/prompt_log dirs."""
    base = RESULTS_BASE / f"llama70b_{mode}"
    return {
        "result_dir": base / "bfcl_results",
        "prompt_log_dir": base / "prompt_logs",
        "score_dir": base / "bfcl_scores",
    }


def get_handler_key(mode):
    if mode == "baseline":
        return f"{MODEL_KEY}-baseline"
    else:
        return f"{MODEL_KEY}-compressed-k1-t2"


def get_result_file(mode):
    dirs = get_dirs(mode)
    handler_key = get_handler_key(mode)
    return (
        dirs["result_dir"] / handler_key
        / "multi_turn" / f"BFCL_v4_{CATEGORY}_result.json"
    )


def load_results(mode):
    """Load existing results as dict {id_str: entry}."""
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


def save_results(mode, results_dict):
    """Save results dict back to JSONL, preserving all entries."""
    result_file = get_result_file(mode)
    result_file.parent.mkdir(parents=True, exist_ok=True)
    with open(result_file, "w") as f:
        for eid in sorted(results_dict.keys()):
            f.write(json.dumps(results_dict[eid], ensure_ascii=False) + "\n")


def backup_results(mode):
    """Backup current result file before modification."""
    result_file = get_result_file(mode)
    if result_file.exists():
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_path = result_file.parent / f"BFCL_v4_{CATEGORY}_result_backup_{ts}.json"
        import shutil
        shutil.copy2(result_file, backup_path)
        log(f"Backed up results to {backup_path.name}")


def analyze_entry(entry, mode, verbose=True):
    """Analyze a single result entry.
    Returns dict with: valid, turns, compressions, c1_ok, c1_values
    """
    eid = entry["id"]
    result = entry.get("result", [])
    snapshots = entry.get("prompt_snapshots", [])
    compressions = [s for s in snapshots if s.get("type") == "compression"]

    turns = len(result) if isinstance(result, list) else 0
    valid = turns > 0 and not all(
        isinstance(r, str) and len(r) <= 2 for r in result
    ) if isinstance(result, list) else False

    # Check for force_terminated
    force_terminated = False
    if isinstance(result, list):
        for r in result:
            if isinstance(r, list):
                for item in r:
                    if isinstance(item, dict) and "force_terminated" in str(item):
                        force_terminated = True

    c1_values = []
    c1_ok = True
    for comp in compressions:
        c1 = comp.get("C1_tokens", 0)
        c2 = comp.get("C2_tokens", 0)
        c1_values.append(c1)
        if c1 < C1_MIN_TOKENS:
            c1_ok = False

    info = {
        "valid": valid,
        "turns": turns,
        "compressions": len(compressions),
        "c1_ok": c1_ok,
        "c1_values": c1_values,
        "force_terminated": force_terminated,
    }

    if verbose:
        comp_str = ""
        if compressions:
            comp_str = " | compressions: " + ", ".join(
                f"C1={comp.get('C1_tokens','?')}/C2={comp.get('C2_tokens','?')}"
                for comp in compressions
            )
            if not c1_ok:
                comp_str += " ⚠ C1<2000!"

        ft_str = " [FORCE_TERMINATED]" if force_terminated else ""
        log(f"  {eid}: valid={valid}, turns={turns}{comp_str}{ft_str}")

    return info


# ==============================================================
# BFCL Generation
# ==============================================================

def setup_env():
    os.environ["OPENAI_BASE_URL"] = PROXY_URL
    os.environ["OPENAI_API_KEY"] = "EMPTY"
    os.environ["REMOTE_OPENAI_BASE_URL"] = PROXY_URL
    os.environ["REMOTE_OPENAI_API_KEY"] = "EMPTY"


def register_handlers():
    from llama_model_patch import register_llama
    baseline_key, compressed_key = register_llama(
        model_key=MODEL_KEY,
        proxy_url=PROXY_URL,
    )
    return baseline_key, compressed_key


def run_generation_batch(entry_ids, handler_key, mode):
    """Run BFCL generation for a batch of numeric IDs."""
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
    """Run BFCL evaluation."""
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
    """Load eval scores from JSONL file."""
    dirs = get_dirs(mode)
    score_file = (
        dirs["score_dir"] / handler_key
        / "multi_turn" / f"BFCL_v4_{CATEGORY}_score.json"
    )
    if not score_file.exists():
        candidates = list(dirs["score_dir"].rglob(f"*{CATEGORY}*score*"))
        if candidates:
            score_file = candidates[0]
        else:
            return None, None

    summary = None
    scores = {}
    with open(score_file) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                e = json.loads(line.strip())
                if "id" in e:
                    scores[e["id"]] = e
                elif "accuracy" in e:
                    summary = e
            except:
                pass
    return summary, scores


# ==============================================================
# Main Test Logic
# ==============================================================

def find_completed_ids(mode, target_ids):
    """Find which target IDs already have valid results."""
    results = load_results(mode)
    completed = []
    need_run = []

    for sid in target_ids:
        fid = f"{CATEGORY}_{sid}"
        if fid in results:
            info = analyze_entry(results[fid], mode, verbose=False)
            if info["valid"]:
                completed.append(sid)
            else:
                need_run.append(sid)
        else:
            need_run.append(sid)

    return completed, need_run


def run_test_mode(mode, handler_key, target_ids, batch_size=4):
    """Run tests for a single mode with batch-4 health checking."""
    log(f"{'='*70}")
    log(f"MODE: {mode.upper()} | Handler: {handler_key}")
    log(f"Target IDs: {target_ids}")
    log(f"{'='*70}")

    # Check what's already done
    completed, need_run = find_completed_ids(mode, target_ids)

    log(f"Already completed: {completed}")
    log(f"Need to run: {need_run}")

    if not need_run:
        log("All entries complete! Skipping generation.")
        return True

    # Backup existing results before adding new ones
    backup_results(mode)

    # Split into batches
    batches = [need_run[i:i+batch_size] for i in range(0, len(need_run), batch_size)]
    log(f"Batches to run: {batches}")

    for bi, batch in enumerate(batches):
        log(f"\n{'='*60}")
        log(f"BATCH {bi+1}/{len(batches)} [{mode}]: IDs {batch}")
        log(f"{'='*60}")

        # Pre-batch health check
        log("--- Pre-batch health check ---")
        if not ensure_services():
            log("Services not available! Stopping.", "ERROR")
            log(f"Completed so far: {completed}")
            return False

        # Run the batch
        t0 = time.time()
        try:
            run_generation_batch(batch, handler_key, mode)
        except Exception as e:
            log(f"ERROR in batch: {e}", "ERROR")
            import traceback
            traceback.print_exc()

            # Check if services are still alive
            all_ok, details = full_health_check()
            print_health(details)
            if not all_ok:
                log("Services crashed during batch!", "ERROR")
                if details["swap"]["warn"]:
                    fix_swap()
                # Try to recover proxy at least
                if details["vllm"]["ok"] and not details["proxy"]["ok"]:
                    restart_proxy()
                    # Retry this batch
                    log("Retrying batch after proxy restart...")
                    try:
                        run_generation_batch(batch, handler_key, mode)
                    except Exception as e2:
                        log(f"Retry also failed: {e2}", "ERROR")
                        log(f"Completed so far: {completed}")
                        return False
                else:
                    log(f"vLLM down. Completed so far: {completed}", "ERROR")
                    return False
            else:
                log("Services still OK, continuing...")

        elapsed = time.time() - t0
        log(f"Batch completed in {elapsed:.0f}s")

        # Validate batch results
        log("--- Validating batch results ---")
        results = load_results(mode)
        batch_issues = []

        for sid in batch:
            fid = f"{CATEGORY}_{sid}"
            if fid in results:
                info = analyze_entry(results[fid], mode, verbose=True)

                if not info["valid"]:
                    batch_issues.append((sid, "invalid result"))
                elif mode == "compressed" and info["compressions"] > 0 and not info["c1_ok"]:
                    batch_issues.append((sid, f"C1 < {C1_MIN_TOKENS}: {info['c1_values']}"))
                else:
                    completed.append(sid)
            else:
                batch_issues.append((sid, "not found in results"))
                log(f"  ⚠ {fid}: NOT FOUND in results!", "WARN")

        if batch_issues:
            log(f"Batch issues: {batch_issues}", "WARN")
            # Add to completed anyway (they produced output, just may be wrong)
            for sid, reason in batch_issues:
                if sid not in completed:
                    completed.append(sid)

        # Post-batch health + swap check
        log("--- Post-batch health check ---")
        all_ok, details = full_health_check()
        print_health(details)

        if details["swap"]["warn"]:
            log("High swap usage, cleaning up...", "WARN")
            fix_swap()

        if not all_ok:
            log("Services degraded after batch!", "WARN")
            if not ensure_services():
                log(f"Cannot recover services. Completed: {completed}", "ERROR")
                return False

        log(f"Progress: {len(completed)}/{len(target_ids)} completed")

    log(f"\nAll batches done for {mode}. Completed: {sorted(completed)}")
    return True


def run_eval_and_report(modes, handler_keys, target_ids):
    """Run BFCL evaluation and print comparison."""
    log(f"\n{'='*70}")
    log("EVALUATION & COMPARISON")
    log(f"{'='*70}")

    mode_results = {}

    for mode, key in zip(modes, handler_keys):
        log(f"\n--- Evaluating {mode.upper()} ---")
        try:
            run_evaluation(key, mode)
        except Exception as e:
            log(f"Evaluation error: {e}", "ERROR")
            import traceback
            traceback.print_exc()
            continue

        summary, scores = load_scores(mode, key)
        mode_results[mode] = {"summary": summary, "scores": scores}

        if summary:
            log(f"BFCL Summary: accuracy={summary.get('accuracy', '?')}, "
                f"correct={summary.get('correct_count', '?')}/{summary.get('total_count', '?')}")

        if scores:
            pass_ids = []
            fail_ids = []
            for sid in target_ids:
                fid = f"{CATEGORY}_{sid}"
                if fid in scores:
                    if scores[fid].get("valid", False):
                        pass_ids.append(sid)
                    else:
                        fail_ids.append(sid)
            log(f"PASS ({len(pass_ids)}): {pass_ids}")
            log(f"FAIL ({len(fail_ids)}): {fail_ids}")

    # Comparison table
    if len(modes) == 2 and all(m in mode_results for m in modes):
        log(f"\n{'='*80}")
        log(f"COMPARISON TABLE (Samples 120-139)")
        log(f"{'='*80}")
        log(f"{'ID':>4} | {'Baseline':^10} | {'Compressed':^12} | {'Same':^5} | Notes")
        log("-" * 70)

        b_pass = c_pass = same = 0
        for sid in target_ids:
            fid = f"{CATEGORY}_{sid}"

            b_scores = mode_results[modes[0]].get("scores", {})
            c_scores = mode_results[modes[1]].get("scores", {})

            b_valid = b_scores.get(fid, {}).get("valid", False) if b_scores else False
            c_valid = c_scores.get(fid, {}).get("valid", False) if c_scores else False

            b_str = "PASS" if b_valid else "FAIL"
            c_str = "PASS" if c_valid else "FAIL"
            is_same = b_valid == c_valid
            same_str = "✓" if is_same else "✗"
            if is_same:
                same += 1
            if b_valid:
                b_pass += 1
            if c_valid:
                c_pass += 1

            # Get compression info
            notes = ""
            results = load_results("compressed")
            cfid = fid
            if cfid in results:
                info = analyze_entry(results[cfid], "compressed", verbose=False)
                if info["compressions"] > 0:
                    notes = f"[{info['compressions']} comp, C1={info['c1_values']}]"

            log(f"{sid:>4} | {b_str:^10} | {c_str:^12} | {same_str:^5} | {notes}")

        log("-" * 70)
        n = len(target_ids)
        log(f"Total: Baseline {b_pass}/{n}={b_pass/n*100:.1f}%, "
            f"Compressed {c_pass}/{n}={c_pass/n*100:.1f}%, "
            f"Same: {same}/{n}")


def main():
    parser = argparse.ArgumentParser(description="Llama-3.3-70B BFCL test: samples 120-139")
    parser.add_argument("--mode", choices=["baseline", "compressed", "both"],
                        default="both")
    parser.add_argument("--ids", nargs="*", type=int, default=None,
                        help="Specific sample IDs (default: 20-39)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only evaluate, skip generation")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    target_ids = args.ids if args.ids else DEFAULT_IDS

    log(f"{'='*70}")
    log(f"Llama-3.3-70B-Instruct BFCL Test: Samples {target_ids[0]}-{target_ids[-1]}")
    log(f"Mode: {args.mode} | Batch size: {args.batch_size}")
    log(f"{'='*70}")

    # Initial health check
    log("\n--- Initial health check ---")
    if not ensure_services():
        if not args.eval_only:
            log("Services not ready! Please start vLLM and proxy first.", "ERROR")
            sys.exit(1)
        else:
            log("Services not ready, but --eval-only mode, continuing...", "WARN")

    # Setup
    setup_env()
    baseline_key, compressed_key = register_handlers()

    modes = ["baseline", "compressed"] if args.mode == "both" else [args.mode]
    handler_keys = [baseline_key if m == "baseline" else compressed_key for m in modes]

    # Generation
    if not args.eval_only:
        for mode, key in zip(modes, handler_keys):
            success = run_test_mode(mode, key, target_ids, args.batch_size)
            if not success:
                log(f"{mode} testing stopped due to errors.", "ERROR")
                log("Run again to continue from where we left off.")

        # Summary of generated results
        log(f"\n{'='*70}")
        log("GENERATION SUMMARY")
        log(f"{'='*70}")
        for mode in modes:
            results = load_results(mode)
            found = 0
            for sid in target_ids:
                fid = f"{CATEGORY}_{sid}"
                if fid in results:
                    found += 1
            log(f"  {mode}: {found}/{len(target_ids)} results generated")

    # Evaluation
    run_eval_and_report(modes, handler_keys, target_ids)

    log("\nDone!")


if __name__ == "__main__":
    main()
