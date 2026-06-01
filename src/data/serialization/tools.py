from __future__ import annotations

"""
JSON Schema definitions for the 5 CodeBench tools, in HuggingFace TRL
tool-calling format.
"""

from typing import Any

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "EDIT",
            "description": (
                "Replace existing lines in the file. "
                "Returns a post-edit snippet confirming the change."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {
                        "type": "integer",
                        "description": "1-based line number where the replaced range starts (inclusive).",
                    },
                    "end": {
                        "type": "integer",
                        "description": "1-based line number where the replaced range ends (inclusive).",
                    },
                    "content": {
                        "type": "string",
                        "description": "Replacement text for the specified lines.",
                    },
                },
                "required": ["start", "end", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ADD",
            "description": (
                "Insert new lines before the given line. "
                "Use start=1 to prepend; use a line number past the end to append. "
                "Returns a post-edit snippet confirming the insertion."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {
                        "type": "integer",
                        "description": "1-based line number before which to insert.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text to insert (lines joined by '\\n').",
                    },
                },
                "required": ["start", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "DELETE",
            "description": (
                "Remove lines in the given range. "
                "Returns a post-edit snippet confirming the deletion."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {
                        "type": "integer",
                        "description": "1-based line number where the deleted range starts (inclusive).",
                    },
                    "end": {
                        "type": "integer",
                        "description": "1-based line number where the deleted range ends (inclusive).",
                    },
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "EXECUTE",
            "description": (
                "Run the current code with the given inputs. "
                "If no inputs are provided, the first test case inputs are used. "
                "Returns standard output, or standard error if an exception was raised."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "inputs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Stdin values to feed the program, one per input() call.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "SUBMIT",
            "description": (
                "Submit the current code to the grader. "
                "Returns a feedback string with the grading result."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "GIVE_UP",
            "description": (
                "Stop working on the exercise. "
                "Use this when you cannot solve the problem."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]
