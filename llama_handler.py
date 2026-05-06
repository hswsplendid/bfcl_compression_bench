"""
Llama-3.3-70B-Instruct BFCL handler with prompt collection and optional context compression.

Reuses the generic handler logic from glm_handler (which is model-agnostic,
using the OpenAI-compatible API via vllm_tool_proxy).

Special handling: Llama-3.3's chat template only supports single tool-calls
per assistant message. We split multi-tool-call messages before sending.
"""

import json
import ast
import sys
import os
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from glm_handler import (
    GLMBenchmarkHandler,
    GLMBaselineHandler,
    GLMCompressedHandler,
    make_glm_compressed_handler_class,
)
from overrides import override


def split_multi_tool_calls(messages):
    """Split assistant messages with multiple tool_calls into single-tool-call messages.
    Also sanitize assistant messages with empty/None tool_calls by removing the key.

    Llama-3.3's chat template requires exactly 1 tool_call per assistant message,
    and rejects messages with tool_calls present but length != 1.
    """
    result = []
    i = 0
    while i < len(messages):
        msg = messages[i]

        # Get tool_calls from dict or Pydantic object
        if hasattr(msg, 'model_dump'):
            msg_dict = msg.model_dump(exclude_none=True)
            is_pydantic = True
        elif isinstance(msg, dict):
            msg_dict = msg
            is_pydantic = False
        else:
            result.append(msg)
            i += 1
            continue

        tool_calls = msg_dict.get("tool_calls") or []
        role = msg_dict.get("role", "")

        if role == "assistant" and len(tool_calls) == 0:
            # Sanitize: convert to dict without tool_calls key
            # This prevents Llama's template from seeing tool_calls=[] which it rejects
            clean = {k: v for k, v in msg_dict.items() if k != "tool_calls"}
            result.append(clean)
            i += 1
        elif role == "assistant" and len(tool_calls) > 1:
            # Build a map of tool_call_id -> tool result message
            tool_result_map = {}
            j = i + 1
            while j < len(messages):
                next_msg = messages[j]
                if hasattr(next_msg, 'model_dump'):
                    next_dict = next_msg.model_dump(exclude_none=True)
                elif isinstance(next_msg, dict):
                    next_dict = next_msg
                else:
                    break
                if next_dict.get("role") == "tool":
                    tc_id = next_dict.get("tool_call_id", "")
                    tool_result_map[tc_id] = next_msg
                    j += 1
                else:
                    break

            # Emit one assistant + one tool per tool_call
            for tc in tool_calls:
                # Build single-tool-call assistant message
                split_msg = deepcopy(msg_dict)
                split_msg["tool_calls"] = [tc]
                if split_msg.get("content") is None:
                    split_msg.pop("content", None)
                result.append(split_msg)

                # Find and append corresponding tool result
                tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
                if tc_id in tool_result_map:
                    result.append(tool_result_map[tc_id])

            # Skip past all consumed tool messages
            i = j
        elif role == "assistant" and is_pydantic:
            # Single tool_call in Pydantic object - convert to dict for consistency
            result.append(msg_dict)
            i += 1
        else:
            result.append(msg)
            i += 1

    return result


class LlamaBenchmarkHandler(GLMBenchmarkHandler):
    """OpenAICompletionsHandler extended with prompt collection and compression for Llama.

    Adds message preprocessing to split multi-tool-call assistant messages.
    Adds type coercion for tool call arguments (Llama often outputs "true" instead of true, etc).
    """

    @override
    def _query_FC(self, inference_data):
        # Split multi-tool-call messages and sanitize empty tool_calls
        inference_data["message"] = split_multi_tool_calls(inference_data["message"])
        return super()._query_FC(inference_data)

    @override
    def decode_execute(self, result, has_tool_call_tag=False):
        """Override decode_execute to coerce string-typed args before conversion.

        Llama-3.3 often outputs JSON string types where booleans/ints/lists are expected:
          {"a": "true"} instead of {"a": true}
          {"lines": "1"} instead of {"lines": 1}
          {"numbers": "[3, 16, 60]"} instead of {"numbers": [3, 16, 60]}
        """
        if self.is_fc_model:
            coerced = _coerce_tool_call_args(result)
            return _convert_to_function_call_coerced(coerced)
        return super().decode_execute(result, has_tool_call_tag)


def _coerce_value(v):
    """Coerce a string value to its proper Python type if possible."""
    if not isinstance(v, str):
        return v
    low = v.lower().strip()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null" or low == "none":
        return None
    # Try int
    try:
        return int(v)
    except (ValueError, TypeError):
        pass
    # Try float
    try:
        return float(v)
    except (ValueError, TypeError):
        pass
    # Try list/dict via ast.literal_eval
    stripped = v.strip()
    if stripped and stripped[0] in ("[", "{", "("):
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, (list, dict, tuple)):
                return parsed
        except (ValueError, SyntaxError):
            pass
    return v


def _coerce_tool_call_args(function_call_list):
    """Coerce string-typed arguments in tool call results."""
    if isinstance(function_call_list, dict):
        function_call_list = [function_call_list]
    coerced = []
    for fc in function_call_list:
        new_fc = {}
        for name, args_str in fc.items():
            if isinstance(args_str, str):
                try:
                    args = json.loads(args_str)
                except (json.JSONDecodeError, TypeError):
                    new_fc[name] = args_str
                    continue
            elif isinstance(args_str, dict):
                args = args_str
            else:
                new_fc[name] = args_str
                continue
            # Coerce each value
            coerced_args = {k: _coerce_value(v) for k, v in args.items()}
            new_fc[name] = coerced_args
        coerced.append(new_fc)
    return coerced


def _convert_to_function_call_coerced(function_call_list):
    """Convert coerced function calls to executable strings."""
    execution_list = []
    for fc in function_call_list:
        for name, args in fc.items():
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    execution_list.append(f"{name}()")
                    continue
            if isinstance(args, dict):
                parts = [f"{k}={repr(v)}" for k, v in args.items()]
                execution_list.append(f"{name}({','.join(parts)})")
            else:
                execution_list.append(f"{name}()")
    return execution_list


class LlamaBaselineHandler(LlamaBenchmarkHandler):
    """Prompt collection only, no compression (Llama)."""
    _compress_enabled = False
    _save_full_prompts = True


class LlamaCompressedHandler(LlamaBenchmarkHandler):
    """Prompt collection + context compression (Llama)."""
    _compress_enabled = True
    _save_full_prompts = True


def make_llama_compressed_handler_class(**kwargs):
    """Factory: create a LlamaCompressedHandler subclass with custom settings."""
    cls = make_glm_compressed_handler_class(**kwargs)
    # Re-parent to LlamaBenchmarkHandler to get the split_multi_tool_calls preprocessing
    cls = type(
        cls.__name__.replace("GLM", "Llama"),
        (LlamaBenchmarkHandler,),
        {k: v for k, v in cls.__dict__.items() if not k.startswith("__")},
    )
    return cls
