"""Parse tool calls from raw LLM-generated text.

Supports multiple model-specific formats:
- ``qwen`` / ``granite``: ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``
  Also accepts the Hermes-style XML body Qwen3.5 emits:
  ``<tool_call><function=NAME><parameter=KEY>VAL</parameter>...</function></tool_call>``
- ``functiongemma``: ``<start_function_call>call:NAME{key:<escape>val,...}<end_function_call>``
- ``lfm``: ``<|tool_call_start|>[NAME(arg="val")]<|tool_call_end|>``
- ``auto``: tries all formats in order.
"""

from __future__ import annotations

import ast
import json
import re


def parse_tool_call_from_text(text: str, tool_call_format: str = "auto") -> dict | None:
    """Extract the first tool call from raw generated text."""
    text = text.strip()
    parsers = {
        "qwen": _parse_qwen_granite,
        "granite": _parse_qwen_granite,
        "functiongemma": _parse_functiongemma,
        "lfm": _parse_lfm,
    }

    if tool_call_format != "auto" and tool_call_format in parsers:
        result = parsers[tool_call_format](text)
        if result is not None:
            return result
    else:
        for parser in parsers.values():
            result = parser(text)
            if result is not None:
                return result

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "name" in parsed:
            return parsed
    except json.JSONDecodeError:
        pass

    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith("<"):
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and "name" in obj:
                return obj
        except json.JSONDecodeError:
            continue

    return None


def _parse_qwen_granite(text: str) -> dict | None:
    # Qwen3 / Granite: JSON body inside <tool_call>...</tool_call>
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                return obj
        except json.JSONDecodeError:
            pass

    # Qwen3.5 emits a Hermes-style XML body:
    #   <tool_call>
    #     <function=NAME>
    #       <parameter=KEY>VAL</parameter>
    #       ...
    #     </function>
    #   </tool_call>
    m = re.search(
        r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>",
        text,
        re.DOTALL,
    )
    if m:
        name = m.group(1)
        body = m.group(2)
        args: dict = {}
        for pm in re.finditer(
            r"<parameter=(\w+)>(.*?)</parameter>", body, re.DOTALL
        ):
            key = pm.group(1)
            val = pm.group(2).strip()
            try:
                args[key] = json.loads(val)
            except (json.JSONDecodeError, ValueError):
                args[key] = val
        return {"name": name, "arguments": args}

    return None


def _parse_functiongemma(text: str) -> dict | None:
    m = re.search(
        r"<start_function_call>\s*call:(\w+)\{(.*?)\}\s*<end_function_call>",
        text,
        re.DOTALL,
    )
    if not m:
        return None

    name = m.group(1)
    body = m.group(2)

    args = {}
    for pair in re.finditer(r"(\w+):<escape>(.*?)<escape>", body, re.DOTALL):
        key = pair.group(1)
        val = pair.group(2)
        try:
            args[key] = json.loads(val)
        except (json.JSONDecodeError, ValueError):
            args[key] = val

    return {"name": name, "arguments": args}


def _parse_lfm(text: str) -> dict | None:
    m = re.search(
        r"<\|tool_call_start\|>\s*\[(\w+)\((.*?)\)\]\s*<\|tool_call_end\|>",
        text,
        re.DOTALL,
    )
    if not m:
        return None

    name = m.group(1)
    args_str = m.group(2).strip()

    if not args_str:
        return {"name": name, "arguments": {}}

    try:
        args = ast.literal_eval(f"dict({args_str})")
        return {"name": name, "arguments": args}
    except (ValueError, SyntaxError):
        pass

    args = {}
    for pair in re.finditer(r'(\w+)\s*=\s*(".*?"|\'.*?\'|\[.*?\]|\d+)', args_str):
        key = pair.group(1)
        val = pair.group(2)
        try:
            args[key] = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            args[key] = val
    return {"name": name, "arguments": args} if args else None
