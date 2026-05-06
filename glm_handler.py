"""
GLM-4 BFCL handler with prompt collection and optional context compression.

Extends OpenAICompletionsHandler (which uses chat.completions with tool_calls)
to add:
  1. Prompt collection at every inference step
  2. Optional context compression at turn boundaries
  3. Prompt logs saved to disk for analysis

Works with the vllm_tool_proxy which translates tool calls for GLM-4.
"""

import json
import os
import sys
import threading
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from openai import OpenAI
from overrides import override

from compressor import ContextCompressor, should_compact, estimate_tokens as est_tokens


class GLMBenchmarkHandler(OpenAICompletionsHandler):
    """OpenAICompletionsHandler extended with prompt collection and compression.

    Uses the vllm_tool_proxy for GLM-4 tool calling support.
    """

    # ---- Configuration (override in subclasses) ----
    _prompt_log_dir: str = None
    _compress_enabled: bool = False
    _compress_mode: str = "token_budget"
    _compress_after_turn: int = 2
    _keep_recent_turns: int = 1
    _token_threshold: int = 2000
    _summary_max_tokens: int = 1024
    _save_full_prompts: bool = True
    _context_window: int = 32768
    _reserve_tokens: int = 1000
    _keep_recent_tokens: int = 2000
    _quality_guard_enabled: bool = False
    _quality_guard_max_retries: int = 0
    _use_structured_instructions: bool = True
    _preserved_recent_turns: int = 1

    # Proxy connection
    _proxy_url: str = "http://localhost:6003/v1"
    _proxy_api_key: str = "EMPTY"

    def __init__(self, model_name, temperature, registry_name, is_fc_model,
                 **kwargs):
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        # Override client to point at proxy
        self.client = OpenAI(
            api_key=self._proxy_api_key,
            base_url=self._proxy_url,
        )
        self._tls = threading.local()
        self._compressor = None
        self._compressor_initialized = False

    # ------------------------------------------------------------------
    # Compressor management
    # ------------------------------------------------------------------

    def _get_compressor(self):
        if not self._compress_enabled:
            return None
        if not self._compressor_initialized:
            self._compressor = ContextCompressor(
                api_base=self._proxy_url,
                model_name=self.model_name,
                api_key=self._proxy_api_key,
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
    # Inference wrapper
    # ------------------------------------------------------------------

    @override
    def inference(self, test_entry, include_input_log, exclude_state_log):
        tls = self._tls
        tls.test_id = test_entry["id"]
        tls.turn_idx = -1
        tls.step_idx = 0
        tls.prompt_snapshots = []
        tls.full_prompt_entries = []
        tls.total_turns = len(test_entry.get("question", []))
        tls.previous_summary = None

        result, metadata = super().inference(test_entry, include_input_log, exclude_state_log)
        metadata["prompt_snapshots"] = list(tls.prompt_snapshots)

        if self._save_full_prompts and self._prompt_log_dir:
            self._save_prompt_log_to_disk()

        return result, metadata

    # ------------------------------------------------------------------
    # Turn tracking hooks (FC mode)
    # ------------------------------------------------------------------

    @override
    def add_first_turn_message_FC(self, inference_data: dict, first_turn_message: list[dict]) -> dict:
        self._tls.turn_idx = 0
        self._tls.step_idx = 0
        return super().add_first_turn_message_FC(inference_data, first_turn_message)

    @override
    def _add_next_turn_user_message_FC(self, inference_data: dict, user_message: list[dict]) -> dict:
        tls = self._tls
        tls.turn_idx = getattr(tls, "turn_idx", 0) + 1
        tls.step_idx = 0

        if self._compress_enabled:
            self._maybe_compress(inference_data)

        return super()._add_next_turn_user_message_FC(inference_data, user_message)

    # ------------------------------------------------------------------
    # Prompt collection at every FC query
    # ------------------------------------------------------------------

    @override
    def _query_FC(self, inference_data):
        tls = self._tls
        messages = inference_data["message"]
        tools = inference_data.get("tools", [])

        msg_tokens = self._estimate_message_tokens(messages)
        tool_tokens = len(json.dumps(tools)) // 4 if tools else 0
        prompt_tokens = msg_tokens + tool_tokens

        tls.prompt_snapshots.append({
            "type": "query",
            "turn": getattr(tls, "turn_idx", 0),
            "step": getattr(tls, "step_idx", 0),
            "message_count": len(messages),
            "prompt_tokens_est": prompt_tokens,
        })

        if self._save_full_prompts:
            tls.full_prompt_entries.append({
                "type": "query",
                "test_id": getattr(tls, "test_id", ""),
                "turn": getattr(tls, "turn_idx", 0),
                "step": getattr(tls, "step_idx", 0),
                "message_count": len(messages),
                "prompt_tokens_est": prompt_tokens,
                "messages": self._normalize_messages(messages),
            })

        tls.step_idx = getattr(tls, "step_idx", 0) + 1
        return super()._query_FC(inference_data)

    # ------------------------------------------------------------------
    # Compression logic
    # ------------------------------------------------------------------

    def _maybe_compress(self, inference_data):
        tls = self._tls
        turn_idx = getattr(tls, "turn_idx", 0)

        # Include tools in token estimate since they're sent separately in FC mode
        msg_tokens = self._estimate_message_tokens(inference_data["message"])
        tools = inference_data.get("tools", [])
        tool_tokens = len(json.dumps(tools)) // 4 if tools else 0
        total_tokens = msg_tokens + tool_tokens

        do_compress = False
        if self._compress_mode == "turn":
            do_compress = turn_idx >= self._compress_after_turn
        elif self._compress_mode == "auto":
            do_compress = (
                turn_idx >= self._compress_after_turn
                and total_tokens >= self._token_threshold
            )
        elif self._compress_mode == "token_budget":
            do_compress = should_compact(
                total_tokens, self._context_window, self._reserve_tokens
            )

        if not do_compress:
            return

        compressor = self._get_compressor()
        if compressor is None:
            return

        pre_msg_count = len(inference_data["message"])
        pre_tokens = self._estimate_message_tokens(inference_data["message"])

        prev_summary = getattr(tls, "previous_summary", None)

        # Convert any Pydantic objects to plain dicts before passing to compressor
        normalized_messages = self._normalize_messages(inference_data["message"])

        use_token_budget = self._compress_mode == "token_budget"
        compressed_messages, info = compressor.compress(
            normalized_messages,
            keep_recent_turns=self._keep_recent_turns,
            previous_summary=prev_summary,
            use_token_budget=use_token_budget,
        )

        if info is None:
            return

        inference_data["message"] = compressed_messages

        # Store summary for iterative updates
        for msg in compressed_messages:
            if msg.get("role") == "user" and "[Previous conversation summary]" in str(msg.get("content", "")):
                content = str(msg["content"])
                start = content.find("[Previous conversation summary]\n") + len("[Previous conversation summary]\n")
                end = content.find("\n[End of summary.")
                if end > start:
                    tls.previous_summary = content[start:end]
                break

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
                "compression_info": info,
                "messages_before": self._normalize_messages(normalized_messages),
                "messages_after": self._normalize_messages(compressed_messages),
            })

        print(
            f"  [COMPRESS] test={getattr(tls, 'test_id', '?')} turn={turn_idx} "
            f"msgs: {pre_msg_count}→{len(compressed_messages)} "
            f"tokens_est: {pre_tokens}→{self._estimate_message_tokens(compressed_messages)} "
            f"C1={info.get('C1_tokens', '?')} C2={info.get('C2_tokens', '?')}"
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_messages(messages):
        """Convert any Pydantic objects in message list to plain dicts."""
        normalized = []
        for msg in messages:
            if hasattr(msg, 'model_dump'):
                d = msg.model_dump(exclude_none=True)
            elif not isinstance(msg, dict):
                d = {"role": "unknown", "content": str(msg)}
            else:
                d = msg
            # Normalize tool_calls: ensure they're plain dicts
            if "tool_calls" in d and d["tool_calls"]:
                new_tcs = []
                for tc in d["tool_calls"]:
                    if hasattr(tc, 'model_dump'):
                        tc = tc.model_dump(exclude_none=True)
                    new_tcs.append(tc)
                d["tool_calls"] = new_tcs
            normalized.append(d)
        return normalized

    @staticmethod
    def _estimate_message_tokens(messages):
        total = 0
        for msg in messages:
            # Handle both dict and Pydantic ChatCompletionMessage objects
            if hasattr(msg, 'model_dump'):
                msg = msg.model_dump(exclude_none=True)
            elif not isinstance(msg, dict):
                msg = dict(msg) if hasattr(msg, '__iter__') else {"content": str(msg)}
            for key in ("content", "reasoning_content"):
                val = msg.get(key, "")
                if val:
                    total += len(str(val))
            if "tool_calls" in msg:
                total += len(json.dumps(msg["tool_calls"]))
        return total // 4

    def _save_prompt_log_to_disk(self):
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
# Concrete handler classes
# =====================================================================

class GLMBaselineHandler(GLMBenchmarkHandler):
    """Prompt collection only, no compression."""
    _compress_enabled = False
    _save_full_prompts = True


class GLMCompressedHandler(GLMBenchmarkHandler):
    """Prompt collection + context compression."""
    _compress_enabled = True
    _save_full_prompts = True


def make_glm_compressed_handler_class(
    compress_after_turn=2,
    keep_recent_turns=1,
    compress_mode="token_budget",
    token_threshold=2000,
    summary_max_tokens=512,
    prompt_log_dir=None,
    context_window=6000,
    reserve_tokens=1000,
    keep_recent_tokens=2000,
    quality_guard_enabled=False,
    quality_guard_max_retries=0,
    use_structured_instructions=True,
    preserved_recent_turns=1,
    proxy_url="http://localhost:6003/v1",
):
    """Factory: create a GLMCompressedHandler subclass with custom settings."""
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
        "_proxy_url": proxy_url,
    }
    name = f"GLMCompressedHandler_k{keep_recent_turns}_t{compress_after_turn}_{compress_mode}"
    return type(name, (GLMBenchmarkHandler,), attrs)
