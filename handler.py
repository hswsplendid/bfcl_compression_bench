"""
Custom BFCL handlers with prompt collection and optional context compression.

These handlers extend QwenFCHandler (which uses the completions API with manual
prompt formatting) to:
  1. Collect the full formatted prompt at every inference step
  2. Optionally compress older conversation turns at turn boundaries
  3. Save prompt logs for later KV-cache reuse analysis

Class hierarchy:
    BaseHandler → OSSHandler(EnforceOverrides) → QwenFCHandler → BenchmarkHandler
                                                                ├─ BaselineHandler
                                                                └─ CompressedHandler

Thread safety: uses threading.local() for per-test-case state, since BFCL runs
multiple test cases concurrently in a ThreadPoolExecutor sharing one handler.
"""

import json
import os
import sys
import threading
from copy import deepcopy
from pathlib import Path

# Ensure local modules are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from overrides import override

from compressor import ContextCompressor, should_compact, estimate_tokens as est_tokens


class BenchmarkHandler(QwenFCHandler):
    """QwenFCHandler extended with prompt collection and optional compression.

    Configure behaviour by setting class attributes in subclasses:
        _prompt_log_dir        – str/Path: directory for prompt JSONL files
        _compress_enabled      – bool: enable context compression
        _compress_mode         – "turn" | "auto" | "token_budget"
        _compress_after_turn   – int: earliest turn index for compression
        _keep_recent_turns     – int: recent turns to preserve verbatim
        _token_threshold       – int: min estimated tokens to trigger (auto mode)
        _summary_max_tokens    – int: summary length cap
        _save_full_prompts     – bool: write full formatted prompts to disk
        _context_window        – int: model context window in tokens
        _reserve_tokens        – int: tokens to reserve (token_budget mode)
        _keep_recent_tokens    – int: recent tokens to keep (token_budget mode)
        _quality_guard_enabled – bool: enable summary quality guard
        _quality_guard_max_retries – int: max quality guard retries
        _use_structured_instructions – bool: use OpenClaw structured prompt
        _preserved_recent_turns – int: recent turns to embed verbatim in summary
    """

    # ---- Default configuration (override in subclasses) ----
    _prompt_log_dir: str = None
    _compress_enabled: bool = False
    _compress_mode: str = "turn"
    _compress_after_turn: int = 2
    _keep_recent_turns: int = 1
    _token_threshold: int = 2000
    _summary_max_tokens: int = 1024
    _save_full_prompts: bool = True
    _context_window: int = 131072
    _reserve_tokens: int = 16384
    _keep_recent_tokens: int = 20000
    _quality_guard_enabled: bool = True
    _quality_guard_max_retries: int = 1
    _use_structured_instructions: bool = True
    _preserved_recent_turns: int = 3
    _disable_thinking: bool = True  # Append empty <think> block to suppress Qwen3 thinking

    def __init__(self, model_name, temperature, registry_name, is_fc_model,
                 dtype="bfloat16", **kwargs):
        super().__init__(model_name, temperature, registry_name, is_fc_model,
                         dtype=dtype, **kwargs)
        self._tls = threading.local()
        self._compressor = None
        self._compressor_initialized = False

    # ------------------------------------------------------------------
    # Compressor management (lazy, thread-safe)
    # ------------------------------------------------------------------

    def _get_compressor(self):
        """Return the shared ContextCompressor instance, creating it on first call."""
        if not self._compress_enabled:
            return None
        if not self._compressor_initialized:
            model_id = getattr(self, "model_path_or_id", None) or self.model_name
            self._compressor = ContextCompressor(
                api_base=self.base_url,
                model_name=model_id,
                api_key=self.api_key,
                summary_max_tokens=self._summary_max_tokens,
                context_window=self._context_window,
                reserve_tokens=self._reserve_tokens,
                keep_recent_tokens=self._keep_recent_tokens,
                quality_guard_enabled=self._quality_guard_enabled,
                quality_guard_max_retries=self._quality_guard_max_retries,
                use_structured_instructions=self._use_structured_instructions,
                preserved_recent_turns=self._preserved_recent_turns,
            )
            self._compressor_initialized = True
        return self._compressor

    # ------------------------------------------------------------------
    # Inference wrapper – initializes per-thread state, saves logs
    # ------------------------------------------------------------------

    @override
    def inference(self, test_entry, include_input_log, exclude_state_log):
        """Wrap inference to initialize tracking and save logs afterward."""
        tls = self._tls

        # Per-test-case state
        tls.test_id = test_entry["id"]
        tls.turn_idx = -1       # will be set to 0 in add_first_turn_message
        tls.step_idx = 0
        tls.prompt_snapshots = []       # compact stats → into metadata
        tls.full_prompt_entries = []    # full text → to disk
        tls.total_turns = len(test_entry.get("question", []))
        tls.previous_summary = None     # iterative summary state (OpenClaw)

        # Standard BFCL inference (routes to multi/single turn prompting)
        result, metadata = super().inference(
            test_entry, include_input_log, exclude_state_log
        )

        # Inject our tracking data into metadata
        metadata["prompt_snapshots"] = list(tls.prompt_snapshots)

        # Persist full prompt logs
        if self._save_full_prompts and self._prompt_log_dir:
            self._save_prompt_log_to_disk()

        return result, metadata

    # ------------------------------------------------------------------
    # Turn tracking hooks
    # ------------------------------------------------------------------

    @override
    def add_first_turn_message_prompting(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        self._tls.turn_idx = 0
        self._tls.step_idx = 0
        return super().add_first_turn_message_prompting(
            inference_data, first_turn_message
        )

    @override
    def _add_next_turn_user_message_prompting(
        self, inference_data: dict, user_message: list[dict]
    ) -> dict:
        tls = self._tls
        tls.turn_idx = getattr(tls, "turn_idx", 0) + 1
        tls.step_idx = 0

        # Apply compression BEFORE adding the new user message
        if self._compress_enabled:
            self._maybe_compress(inference_data)

        return super()._add_next_turn_user_message_prompting(
            inference_data, user_message
        )

    # ------------------------------------------------------------------
    # Prompt formatting – suppress Qwen3 thinking mode
    # ------------------------------------------------------------------

    @override
    def _format_prompt(self, messages, function):
        formatted_prompt = super()._format_prompt(messages, function)
        if self._disable_thinking and formatted_prompt.endswith("<|im_start|>assistant\n"):
            formatted_prompt += "<think>\n\n</think>\n\n"
        return formatted_prompt

    # ------------------------------------------------------------------
    # Prompt collection at every model query
    # ------------------------------------------------------------------

    @override
    def _query_prompting(self, inference_data: dict):
        tls = self._tls
        messages = inference_data["message"]
        function = inference_data["function"]

        # Format prompt (same logic as OSSHandler._query_prompting)
        formatted_prompt = self._format_prompt(messages, function)
        prompt_tokens = len(formatted_prompt) // 4

        # Compact snapshot → stored in BFCL result metadata
        tls.prompt_snapshots.append({
            "type": "query",
            "turn": getattr(tls, "turn_idx", 0),
            "step": getattr(tls, "step_idx", 0),
            "message_count": len(messages),
            "prompt_char_len": len(formatted_prompt),
            "prompt_tokens_est": prompt_tokens,
        })

        # Full prompt → saved to disk for KV-cache analysis
        if self._save_full_prompts:
            tls.full_prompt_entries.append({
                "type": "query",
                "test_id": getattr(tls, "test_id", ""),
                "turn": getattr(tls, "turn_idx", 0),
                "step": getattr(tls, "step_idx", 0),
                "formatted_prompt": formatted_prompt,
                "message_count": len(messages),
                "prompt_char_len": len(formatted_prompt),
                "prompt_tokens_est": prompt_tokens,
            })

        tls.step_idx = getattr(tls, "step_idx", 0) + 1

        # Delegate to OSSHandler which formats & sends the request
        return super()._query_prompting(inference_data)

    # ------------------------------------------------------------------
    # Compression logic
    # ------------------------------------------------------------------

    def _maybe_compress(self, inference_data):
        """Check whether compression should fire and apply it."""
        tls = self._tls
        turn_idx = getattr(tls, "turn_idx", 0)

        do_compress = False

        if self._compress_mode == "turn":
            do_compress = turn_idx >= self._compress_after_turn
        elif self._compress_mode == "auto":
            token_est = self._estimate_message_tokens(inference_data["message"])
            do_compress = (
                turn_idx >= self._compress_after_turn
                and token_est >= self._token_threshold
            )
        elif self._compress_mode == "token_budget":
            # OpenClaw mode: trigger based on token budget
            token_est = self._estimate_message_tokens(inference_data["message"])
            do_compress = should_compact(
                token_est, self._context_window, self._reserve_tokens
            )

        if not do_compress:
            return

        compressor = self._get_compressor()
        if compressor is None:
            return

        # Snapshot pre-compression formatted prompt (for KV-cache analysis)
        pre_formatted = None
        if self._save_full_prompts:
            pre_formatted = self._format_prompt(
                inference_data["message"], inference_data["function"]
            )

        pre_msg_count = len(inference_data["message"])
        pre_tokens = self._estimate_message_tokens(inference_data["message"])

        # Get previous summary for iterative updates (OpenClaw feature)
        prev_summary = getattr(tls, "previous_summary", None)

        # Run compression
        use_token_budget = self._compress_mode == "token_budget"
        compressed_messages, info = compressor.compress(
            inference_data["message"],
            keep_recent_turns=self._keep_recent_turns,
            previous_summary=prev_summary,
            use_token_budget=use_token_budget,
        )

        if info is None:
            return  # nothing to compress

        # Apply compressed messages
        inference_data["message"] = compressed_messages

        # Store summary for iterative updates in subsequent compressions
        # Extract the summary text from the injected user message
        for msg in compressed_messages:
            if msg.get("role") == "user" and "[Previous conversation summary]" in str(msg.get("content", "")):
                content = str(msg["content"])
                start = content.find("[Previous conversation summary]\n") + len("[Previous conversation summary]\n")
                end = content.find("\n[End of summary.")
                if end > start:
                    tls.previous_summary = content[start:end]
                break

        # Snapshot post-compression formatted prompt
        post_formatted = None
        if self._save_full_prompts:
            post_formatted = self._format_prompt(
                inference_data["message"], inference_data["function"]
            )

        # Record compression event
        compression_snapshot = {
            "type": "compression",
            "turn": turn_idx,
            "pre_message_count": pre_msg_count,
            "post_message_count": len(compressed_messages),
            "pre_tokens_est": pre_tokens,
            "post_tokens_est": self._estimate_message_tokens(compressed_messages),
            **info,
        }
        tls.prompt_snapshots.append(compression_snapshot)

        if self._save_full_prompts:
            tls.full_prompt_entries.append({
                "type": "compression",
                "test_id": getattr(tls, "test_id", ""),
                "turn": turn_idx,
                "pre_formatted_prompt": pre_formatted,
                "post_formatted_prompt": post_formatted,
                "pre_prompt_char_len": len(pre_formatted) if pre_formatted else 0,
                "post_prompt_char_len": len(post_formatted) if post_formatted else 0,
                "pre_prompt_tokens_est": (len(pre_formatted) // 4) if pre_formatted else 0,
                "post_prompt_tokens_est": (len(post_formatted) // 4) if post_formatted else 0,
                "compression_info": info,
            })

        print(
            f"  [COMPRESS] test={getattr(tls, 'test_id', '?')} turn={turn_idx} "
            f"msgs: {pre_msg_count}→{len(compressed_messages)} "
            f"tokens_est: {pre_tokens}→{self._estimate_message_tokens(compressed_messages)} "
            f"summary_time={info.get('summary_generation_time_s', '?')}s"
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_message_tokens(messages):
        """Quick token estimate for a message list (chars/4)."""
        total = 0
        for msg in messages:
            for key in ("content", "reasoning_content"):
                val = msg.get(key, "")
                if val:
                    total += len(str(val))
            if "tool_calls" in msg:
                total += len(json.dumps(msg["tool_calls"]))
        return total // 4

    def _save_prompt_log_to_disk(self):
        """Persist full prompt entries to a JSONL file (one per test case)."""
        tls = self._tls
        test_id = getattr(tls, "test_id", "unknown")
        entries = getattr(tls, "full_prompt_entries", [])

        if not entries:
            return

        log_dir = Path(self._prompt_log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        safe_id = test_id.replace("/", "_").replace("\\", "_")
        filepath = log_dir / f"{safe_id}.jsonl"

        with open(filepath, "w", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# =====================================================================
# Concrete handler classes – used for model registration
# =====================================================================

class BaselineHandler(BenchmarkHandler):
    """Prompt collection only, no compression."""
    _compress_enabled = False
    _save_full_prompts = True


class CompressedHandler(BenchmarkHandler):
    """Prompt collection + context compression at turn boundaries."""
    _compress_enabled = True
    _compress_mode = "turn"
    _compress_after_turn = 2
    _keep_recent_turns = 1
    _token_threshold = 2000
    _summary_max_tokens = 1024
    _save_full_prompts = True
    _context_window = 131072
    _reserve_tokens = 16384
    _keep_recent_tokens = 20000
    _quality_guard_enabled = True
    _quality_guard_max_retries = 1
    _use_structured_instructions = True


def make_compressed_handler_class(
    compress_after_turn=2,
    keep_recent_turns=1,
    compress_mode="turn",
    token_threshold=2000,
    summary_max_tokens=1024,
    prompt_log_dir=None,
    context_window=131072,
    reserve_tokens=16384,
    keep_recent_tokens=20000,
    quality_guard_enabled=True,
    quality_guard_max_retries=1,
    use_structured_instructions=True,
    preserved_recent_turns=3,
    disable_thinking=True,
):
    """Factory: create a CompressedHandler subclass with custom settings.

    Useful for registering multiple compression configurations as separate
    BFCL models.
    """
    attrs = {
        "_compress_enabled": True,
        "_compress_mode": compress_mode,
        "_compress_after_turn": compress_after_turn,
        "_keep_recent_turns": keep_recent_turns,
        "_token_threshold": token_threshold,
        "_summary_max_tokens": summary_max_tokens,
        "_prompt_log_dir": prompt_log_dir,
        "_save_full_prompts": True,
        "_context_window": context_window,
        "_reserve_tokens": reserve_tokens,
        "_keep_recent_tokens": keep_recent_tokens,
        "_quality_guard_enabled": quality_guard_enabled,
        "_quality_guard_max_retries": quality_guard_max_retries,
        "_use_structured_instructions": use_structured_instructions,
        "_preserved_recent_turns": preserved_recent_turns,
        "_disable_thinking": disable_thinking,
    }
    name = (
        f"CompressedHandler_k{keep_recent_turns}_t{compress_after_turn}"
        f"_{compress_mode}"
    )
    return type(name, (BenchmarkHandler,), attrs)
