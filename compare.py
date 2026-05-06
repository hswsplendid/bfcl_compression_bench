#!/usr/bin/env python3
"""
Compare baseline vs compressed BFCL evaluation results.

Reads BFCL result files, prompt logs, and score CSVs to produce a
comprehensive comparison report covering:
  1. Per-category accuracy comparison
  2. Per-test-case diff (which entries changed outcome)
  3. Compression statistics (token savings, summary lengths)
  4. Prompt-level data for KV-cache reuse analysis
"""

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import COMPARISON_DIR, get_prompt_log_dir, get_result_dir, get_score_dir


# =====================================================================
# 1. Score comparison
# =====================================================================

def load_scores_csv(score_dir: Path):
    """Load BFCL overall scores from data_overall.csv."""
    csv_path = score_dir / "data_overall.csv"
    if not csv_path.exists():
        return None
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def load_category_scores(score_dir: Path):
    """Load per-category score CSVs."""
    scores = {}
    for csv_file in score_dir.glob("data_*.csv"):
        if csv_file.name == "data_overall.csv":
            continue
        cat_name = csv_file.stem.replace("data_", "")
        with open(csv_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                scores[cat_name] = dict(row)
    return scores


# =====================================================================
# 2. Result file comparison
# =====================================================================

def load_result_files(result_dir: Path, model_key: str):
    """Load all BFCL result JSONL files for a model."""
    model_dir = result_dir / model_key.replace("/", "_")
    results = {}
    if not model_dir.exists():
        return results

    for jsonl_file in model_dir.rglob("*.json"):
        for line in open(jsonl_file, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                results[entry["id"]] = entry
            except (json.JSONDecodeError, KeyError):
                continue
    return results


def compare_results(baseline_results, compressed_results):
    """Compare test results entry by entry."""
    common_ids = set(baseline_results.keys()) & set(compressed_results.keys())
    diff_entries = []

    for test_id in sorted(common_ids):
        b = baseline_results[test_id]
        c = compressed_results[test_id]

        b_result = json.dumps(b.get("result", ""), sort_keys=True)
        c_result = json.dumps(c.get("result", ""), sort_keys=True)

        if b_result != c_result:
            diff_entries.append({
                "test_id": test_id,
                "baseline_result": b.get("result"),
                "compressed_result": c.get("result"),
            })

    return {
        "total_common": len(common_ids),
        "total_different": len(diff_entries),
        "match_rate": (
            (len(common_ids) - len(diff_entries)) / len(common_ids) * 100
            if common_ids else 0
        ),
        "diff_entries": diff_entries[:50],  # cap for readability
        "baseline_only": len(set(baseline_results) - set(compressed_results)),
        "compressed_only": len(set(compressed_results) - set(baseline_results)),
    }


# =====================================================================
# 3. Prompt log analysis
# =====================================================================

def analyze_prompt_logs(log_dir: Path):
    """Analyze prompt log JSONL files for compression stats."""
    stats = {
        "total_queries": 0,
        "total_compressions": 0,
        "token_savings": [],           # per compression event
        "summary_lengths": [],
        "summary_times": [],
        "per_test": {},
    }

    if not log_dir.exists():
        return stats

    for jsonl_file in log_dir.glob("*.jsonl"):
        test_id = jsonl_file.stem
        test_stats = {
            "queries": 0,
            "compressions": 0,
            "prompt_tokens": [],
        }

        for line in open(jsonl_file, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            if entry.get("type") == "query":
                stats["total_queries"] += 1
                test_stats["queries"] += 1
                test_stats["prompt_tokens"].append(
                    entry.get("prompt_tokens_est", 0)
                )

            elif entry.get("type") == "compression":
                stats["total_compressions"] += 1
                test_stats["compressions"] += 1

                info = entry.get("compression_info", entry)
                pre_tok = info.get("original_tokens_est", entry.get("pre_prompt_tokens_est", 0))
                post_tok = info.get("compressed_tokens_est", entry.get("post_prompt_tokens_est", 0))
                if pre_tok > 0:
                    stats["token_savings"].append({
                        "test_id": test_id,
                        "pre_tokens": pre_tok,
                        "post_tokens": post_tok,
                        "saved_tokens": pre_tok - post_tok,
                        "saving_pct": round((pre_tok - post_tok) / pre_tok * 100, 1),
                    })
                stats["summary_lengths"].append(
                    info.get("summary_char_length", 0)
                )
                stats["summary_times"].append(
                    info.get("summary_generation_time_s", 0)
                )

        stats["per_test"][test_id] = test_stats

    return stats


def analyze_kv_cache_reuse(log_dir: Path):
    """Analyze compression events for KV-cache prefix reuse potential.

    For each compression event, compare the pre- and post-compression
    formatted prompts to find the common prefix length.
    """
    reuse_data = []

    if not log_dir.exists():
        return reuse_data

    for jsonl_file in log_dir.glob("*.jsonl"):
        for line in open(jsonl_file, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            if entry.get("type") != "compression":
                continue

            pre = entry.get("pre_formatted_prompt", "")
            post = entry.get("post_formatted_prompt", "")

            if not pre or not post:
                continue

            # Find common prefix length
            common_len = 0
            for a, b in zip(pre, post):
                if a == b:
                    common_len += 1
                else:
                    break

            reuse_data.append({
                "test_id": entry.get("test_id", ""),
                "turn": entry.get("turn", 0),
                "pre_prompt_len": len(pre),
                "post_prompt_len": len(post),
                "common_prefix_len": common_len,
                "common_prefix_tokens_est": common_len // 4,
                "reuse_ratio_pre": round(common_len / len(pre) * 100, 1) if pre else 0,
                "reuse_ratio_post": round(common_len / len(post) * 100, 1) if post else 0,
            })

    return reuse_data


# =====================================================================
# 4. Report generation
# =====================================================================

def generate_report(
    model_key,
    baseline_key,
    compressed_key,
    compress_after_turn,
    keep_recent_turns,
):
    """Generate the full comparison report."""
    report = {
        "model": model_key,
        "baseline_key": baseline_key,
        "compressed_key": compressed_key,
        "compression_config": {
            "compress_after_turn": compress_after_turn,
            "keep_recent_turns": keep_recent_turns,
        },
        "sections": {},
    }

    # ---- A. Score comparison ----
    baseline_scores = load_scores_csv(get_score_dir("baseline"))
    compressed_scores = load_scores_csv(get_score_dir("compressed"))

    if baseline_scores and compressed_scores:
        report["sections"]["scores"] = {
            "baseline": baseline_scores,
            "compressed": compressed_scores,
        }
        print("\n" + "=" * 70)
        print("  Score Comparison")
        print("=" * 70)
        # Print side by side
        if baseline_scores and compressed_scores:
            b = baseline_scores[0] if baseline_scores else {}
            c = compressed_scores[0] if compressed_scores else {}
            print(f"  {'Metric':<30} {'Baseline':>12} {'Compressed':>12} {'Δ':>8}")
            print(f"  {'-'*62}")
            for key in b:
                if key in ("Rank", "Model"):
                    continue
                bv = b.get(key, "N/A")
                cv = c.get(key, "N/A")
                try:
                    delta = f"{float(cv) - float(bv):+.2f}"
                except (ValueError, TypeError):
                    delta = "-"
                print(f"  {key:<30} {bv:>12} {cv:>12} {delta:>8}")
    else:
        print("\n[compare] Score CSVs not found. Run `evaluate` first.")

    # ---- B. Result comparison ----
    baseline_results = load_result_files(
        get_result_dir("baseline"), baseline_key
    )
    compressed_results = load_result_files(
        get_result_dir("compressed"), compressed_key
    )

    if baseline_results and compressed_results:
        result_diff = compare_results(baseline_results, compressed_results)
        report["sections"]["result_diff"] = result_diff

        print(f"\n{'=' * 70}")
        print("  Result Comparison (entry-level)")
        print(f"{'=' * 70}")
        print(f"  Common test cases: {result_diff['total_common']}")
        print(f"  Different results: {result_diff['total_different']}")
        print(f"  Match rate:        {result_diff['match_rate']:.1f}%")
        if result_diff["diff_entries"]:
            print(f"\n  First {min(10, len(result_diff['diff_entries']))} differing entries:")
            for d in result_diff["diff_entries"][:10]:
                print(f"    {d['test_id']}")
    else:
        print("\n[compare] Result files not found for comparison.")

    # ---- C. Compression statistics ----
    compressed_log_stats = analyze_prompt_logs(get_prompt_log_dir("compressed"))
    baseline_log_stats = analyze_prompt_logs(get_prompt_log_dir("baseline"))

    report["sections"]["compression_stats"] = compressed_log_stats

    print(f"\n{'=' * 70}")
    print("  Compression Statistics")
    print(f"{'=' * 70}")
    print(f"  Total queries:       {compressed_log_stats['total_queries']}")
    print(f"  Compression events:  {compressed_log_stats['total_compressions']}")

    if compressed_log_stats["token_savings"]:
        savings = compressed_log_stats["token_savings"]
        avg_saving = sum(s["saving_pct"] for s in savings) / len(savings)
        avg_pre = sum(s["pre_tokens"] for s in savings) / len(savings)
        avg_post = sum(s["post_tokens"] for s in savings) / len(savings)
        print(f"  Avg pre-compression tokens:  {avg_pre:.0f}")
        print(f"  Avg post-compression tokens: {avg_post:.0f}")
        print(f"  Avg token saving:            {avg_saving:.1f}%")

    if compressed_log_stats["summary_times"]:
        times = compressed_log_stats["summary_times"]
        avg_time = sum(times) / len(times)
        print(f"  Avg summary gen time:        {avg_time:.2f}s")

    # ---- D. KV-cache reuse analysis ----
    kv_reuse = analyze_kv_cache_reuse(get_prompt_log_dir("compressed"))
    report["sections"]["kv_cache_reuse"] = kv_reuse

    if kv_reuse:
        print(f"\n{'=' * 70}")
        print("  KV-Cache Reuse Analysis")
        print(f"{'=' * 70}")
        avg_reuse_pre = sum(r["reuse_ratio_pre"] for r in kv_reuse) / len(kv_reuse)
        avg_reuse_post = sum(r["reuse_ratio_post"] for r in kv_reuse) / len(kv_reuse)
        avg_prefix = sum(r["common_prefix_tokens_est"] for r in kv_reuse) / len(kv_reuse)
        print(f"  Compression events analyzed: {len(kv_reuse)}")
        print(f"  Avg common prefix tokens:    {avg_prefix:.0f}")
        print(f"  Avg reuse ratio (vs pre):    {avg_reuse_pre:.1f}%")
        print(f"  Avg reuse ratio (vs post):   {avg_reuse_post:.1f}%")

        print(f"\n  Per-event breakdown:")
        print(f"  {'Test ID':<40} {'Pre':>6} {'Post':>6} {'Prefix':>7} {'Reuse%':>7}")
        print(f"  {'-'*68}")
        for r in kv_reuse[:20]:
            print(
                f"  {r['test_id']:<40} "
                f"{r['pre_prompt_len']//4:>6} "
                f"{r['post_prompt_len']//4:>6} "
                f"{r['common_prefix_tokens_est']:>7} "
                f"{r['reuse_ratio_post']:>6.1f}%"
            )

    return report


def run_comparison(
    model_key,
    baseline_key,
    compressed_key,
    compress_after_turn=2,
    keep_recent_turns=1,
):
    """Entry point for comparison. Generates and saves the report."""
    report = generate_report(
        model_key=model_key,
        baseline_key=baseline_key,
        compressed_key=compressed_key,
        compress_after_turn=compress_after_turn,
        keep_recent_turns=keep_recent_turns,
    )

    # Save report
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    report_path = COMPARISON_DIR / "comparison_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n[compare] Report saved to {report_path}")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare baseline vs compressed BFCL results")
    parser.add_argument("--model", default="Qwen3-30B-A3B")
    parser.add_argument("--compress-after-turn", type=int, default=2)
    parser.add_argument("--keep-recent-turns", type=int, default=1)
    args = parser.parse_args()

    baseline_key = f"{args.model}-baseline"
    compressed_key = (
        f"{args.model}-compressed-k{args.keep_recent_turns}-t{args.compress_after_turn}"
    )

    run_comparison(
        model_key=args.model,
        baseline_key=baseline_key,
        compressed_key=compressed_key,
        compress_after_turn=args.compress_after_turn,
        keep_recent_turns=args.keep_recent_turns,
    )
