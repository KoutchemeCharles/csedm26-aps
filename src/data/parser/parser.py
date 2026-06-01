"""
CodeBench keystroke log parser.

Converts raw CodeMirror event logs into sequences of agentic tool calls:
  EDIT   -- net code change between two boundaries (unified diff)
  ADD    -- pure insertion of new lines (no existing lines modified)
  DELETE -- pure removal of lines
  EXECUTE -- local test run (saida_testar event)
  SUBMIT  -- graded submission (submit event)

Boundary triggers:
  - saida_testar / submit events
  - edit to a non-adjacent line (|Δline| > 1 from previous touched line-range)
"""

import json
import re
import difflib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

# ── constants ────────────────────────────────────────────────────────────────
LOG_TS_FORMAT = "%Y-%m-%d %H:%M:%S.%f"


# ── data model ────────────────────────────────────────────────────────────────

@dataclass
class RawEvent:
    ts: float
    etype: str
    payload: object   # parsed JSON, raw string, or None


@dataclass
class ToolCall:
    kind: str              # EDIT | ADD | DELETE | EXECUTE | SUBMIT
    ts_start: float
    ts_end: float
    # edit fields
    code_before: Optional[str] = None
    code_after:  Optional[str] = None
    diff: Optional[str] = None
    # execute / submit fields
    raw_result: Optional[str] = None
    stdout: Optional[str] = None
    stderr: Optional[str] = None
    is_error: bool = False
    code_snapshot: Optional[str] = None   # full code when EXECUTE/SUBMIT was called
    inputs: Optional[list] = None          # stdin values echoed in stdout (EXECUTE only)


# ── editor state (CodeMirror delta replayer) ──────────────────────────────────

class EditorState:
    """
    Mutable line buffer.  Applies CodeMirror change deltas in order.

    A delta has the shape:
      { "from": {"line": L, "ch": C},
        "to":   {"line": L, "ch": C},
        "text": ["line0", "line1", ...],   # lines to insert
        "removed": ["..."],                 # content that was there (for verification)
        "origin": "..." }

    Semantics: delete the character range [from, to), then insert `text`
    joined by newlines at that position.
    """

    def __init__(self):
        # CodeMirror line numbers are 1-based in the logs for the *first* line
        # but the change events reference 0-based indices occasionally because
        # the very first change in the sample writes to line 1 (the editor had
        # a blank line 0 already). We keep a 0-based internal list.
        self.lines: list[str] = [""]   # one empty line = empty document

    # ------------------------------------------------------------------
    def apply(self, delta: dict) -> None:
        fr = delta["from"]
        to = delta["to"]
        text_in: list[str] = delta["text"]   # list of strings

        fl, fc = fr["line"], fr["ch"]
        tl, tc = to["line"], to["ch"]

        # Grow the buffer if the delta references lines beyond current length
        while len(self.lines) <= max(fl, tl):
            self.lines.append("")

        before = self.lines[fl][:fc]
        after  = self.lines[tl][tc:]

        new_segment = [s for s in text_in]   # copy
        new_segment[0]  = before + new_segment[0]
        new_segment[-1] = new_segment[-1] + after

        self.lines = self.lines[:fl] + new_segment + self.lines[tl + 1:]

    # ------------------------------------------------------------------
    def snapshot(self) -> str:
        return "\n".join(self.lines)


# ── log parsing ───────────────────────────────────────────────────────────────

_TS_PREFIX = re.compile(r"^\d{4}-\d{1,2}-\d{1,2} \d{2}:\d{2}:\d{2}\.\d+#")

def parse_events(raw: str) -> list[RawEvent]:
    """
    Parse raw log text into RawEvent objects.

    Multi-line payloads (e.g. saida_testar stdout that continues on the
    next lines without a timestamp) are joined as continuation lines.
    """
    # First pass: group continuation lines with their owning event line
    grouped: list[str] = []
    for line in raw.splitlines():
        if _TS_PREFIX.match(line):
            grouped.append(line)
        else:
            # continuation – append to previous event's payload
            if grouped:
                grouped[-1] = grouped[-1] + "\n" + line
            # (lines before any event are dropped)

    events: list[RawEvent] = []
    for line in grouped:
        line = line.strip()
        if not line:
            continue
        parts = line.split("#", 2)
        if len(parts) < 2:
            continue
        ts_str, etype = parts[0].strip(), parts[1].strip()
        payload_str = parts[2] if len(parts) == 3 else None

        try:
            ts = datetime.strptime(ts_str, LOG_TS_FORMAT).timestamp()
        except ValueError:
            continue

        payload = None
        if payload_str is not None:
            try:
                payload = json.loads(payload_str)
            except (json.JSONDecodeError, ValueError):
                payload = payload_str   # keep as raw string (execute output etc.)

        events.append(RawEvent(ts=ts, etype=etype, payload=payload))
    return events


# ── diff / classification helpers ────────────────────────────────────────────

def normalize_code(code: str) -> str:
    """Normalize code: strip trailing whitespace per line, trailing blank lines.

    Internal blank lines are preserved — they are part of the student's editor
    state and dropping them would shift the line numbers used by subsequent
    tool calls. Whitespace-only edits are filtered downstream in
    ``classify_edit`` (where the *resulting tool call* is inspected).
    """
    lines = [line.rstrip() for line in code.splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def compute_diff(before: str, after: str, n_context: int = 1) -> str:
    """Unified diff between two code snapshots (for display / training)."""
    return "\n".join(difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        fromfile="before",
        tofile="after",
        lineterm="",
        n=n_context,
    ))


def compute_snippet(before: str, after: str, n_context: int = 1) -> str:
    """Post-edit snippet: show the modified region of `after` with surrounding context.

    Replaces the unified-diff representation. Only the `after` side is shown
    (no `-` lines); each rendered line is prefixed with its absolute 1-based
    line number in the post-edit buffer.

    For a pure deletion the modified "region" is a point in `after`; the
    snippet shows `n_context` lines on either side of that point.
    """
    b_lines = before.splitlines() if before else []
    a_lines = after.splitlines() if after else []

    matcher = difflib.SequenceMatcher(None, b_lines, a_lines, autojunk=False)
    changed = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    if not changed:
        return ""

    n_after = len(a_lines)
    j_start = min(j1 for _, _, _, j1, _ in changed)
    j_end = max(j2 for _, _, _, _, j2 in changed)  # exclusive

    win_start = max(0, j_start - n_context)
    win_end = min(n_after, j_end + n_context)  # exclusive

    if j_start < j_end:
        header = f"@@ lines {j_start + 1}-{j_end} @@"
    elif n_after == 0:
        return "@@ empty file @@"
    elif j_start <= 0:
        header = "@@ deletion at start of file @@"
    elif j_start >= n_after:
        header = "@@ deletion at end of file @@"
    else:
        header = f"@@ deletion between lines {j_start} and {j_start + 1} @@"

    if not a_lines:
        return f"{header}\n(empty file)"

    width = max(2, len(str(win_end)))
    out = [header]
    for idx in range(win_start, win_end):
        out.append(f"{str(idx + 1).rjust(width)}: {a_lines[idx]}")
    return "\n".join(out)


def classify_edit(before: str, after: str, ts_start: float, ts_end: float) -> ToolCall:
    """
    Given the net code change over a segment, produce the correct ToolCall.

    Classification rules (from the paper):
      ADD    -- only new lines appended or inserted; no pre-existing line text changed
      DELETE -- only lines removed; no remaining line text changed
      EDIT   -- anything else (line content modified, or mixed add+delete)

    Returns ``None`` (and ``segment`` will keep accumulating) when the change
    is either no-op-after-normalisation or would yield a tool call whose
    ``content`` field is whitespace-only — e.g. a student inserting a single
    blank line. Folding those into the next real edit avoids emitting
    ``ADD start=N, content=""`` calls that carry no learning signal.
    """
    before = normalize_code(before)
    after  = normalize_code(after)

    if before == after:
        return None   # no net change; drop this segment

    diff_str = compute_diff(before, after)

    b_lines = before.splitlines()
    a_lines = after.splitlines()

    # Count changed, added, removed lines via difflib SequenceMatcher
    matcher = difflib.SequenceMatcher(None, b_lines, a_lines, autojunk=False)
    ops = matcher.get_opcodes()

    changed_ops = [op for op in ops if op[0] != "equal"]
    only_inserts = all(op[0] == "insert" for op in changed_ops)
    only_deletes = all(op[0] == "delete" for op in changed_ops)

    # Only classify as ADD/DELETE when there is a single contiguous
    # insert/delete opcode.  Multiple non-contiguous changes cannot be
    # faithfully represented by one ADD (start/content) or one DELETE
    # (start/end) call, so they fall through to EDIT whose spanning
    # representation captures everything in a single tool call.
    if only_inserts and len(changed_ops) == 1 and len(a_lines) > len(b_lines):
        kind = "ADD"
    elif only_deletes and len(changed_ops) == 1 and len(a_lines) < len(b_lines):
        kind = "DELETE"
    else:
        kind = "EDIT"

    # Drop whitespace-only ADDs/EDITs (content would be empty / all blank).
    # DELETE has no content arg, so it is always emitted when classified.
    if kind in ("ADD", "EDIT"):
        if kind == "ADD":
            ins = changed_ops[0]
            content_lines = a_lines[ins[3]:ins[4]]
        else:
            first, last = changed_ops[0], changed_ops[-1]
            content_lines = a_lines[first[3]:last[4]]
        if all(not line.strip() for line in content_lines):
            return None

    return ToolCall(
        kind=kind,
        ts_start=ts_start,
        ts_end=ts_end,
        code_before=before,
        code_after=after,
        diff=diff_str,
    )


# ── execute / submit result parsing ──────────────────────────────────────────

def parse_execute_result(raw: str) -> tuple[str, str, bool]:
    """
    Parse saida_testar payload.  Returns (stdout, stderr, is_error).

    Format:
      $ python3 main.py\n<output lines>
    Errors look like tracebacks ending with an Error: line.
    """
    if not isinstance(raw, str):
        raw = str(raw)

    # Strip the command line
    lines = raw.strip().splitlines()
    if lines and lines[0].startswith("$"):
        lines = lines[1:]
    content = "\n".join(lines)

    # Detect error: presence of common Python exception names
    error_pattern = re.compile(
        r"(Traceback|SyntaxError|IndentationError|NameError|TypeError"
        r"|ValueError|AttributeError|ImportError|ZeroDivisionError"
        r"|RuntimeError|KeyError|IndexError)[\s:]",
        re.IGNORECASE
    )
    is_error = bool(error_pattern.search(content))
    stderr = content if is_error else ""
    stdout = "" if is_error else content

    return stdout, stderr, is_error




# ── input extraction from stdout ─────────────────────────────────────────────

import ast as _ast
import re as _re

def _count_inputs_before_first_print(code: str) -> int:
    """
    Walk the AST and return the number of input() calls that appear
    before the first top-level print() call in linear execution order.

    Handles the common CS1 patterns:
      x = input()
      x = int(input())
      x = float(input("prompt"))
      print(x)

    Falls back to regex count if code is unparseable.
    """
    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return len(_re.findall(r'\binput\s*\(', code))

    input_count = 0

    def has_input_call(node):
        """Recursively check if any input() call exists in this expression."""
        if (isinstance(node, _ast.Call) and
                isinstance(node.func, _ast.Name) and
                node.func.id == 'input'):
            return True
        return any(has_input_call(c) for c in _ast.iter_child_nodes(node))

    def count_inputs_in_expr(node):
        """Count all input() calls in an expression subtree."""
        total = 0
        if (isinstance(node, _ast.Call) and
                isinstance(node.func, _ast.Name) and
                node.func.id == 'input'):
            total += 1
        for child in _ast.iter_child_nodes(node):
            total += count_inputs_in_expr(child)
        return total

    def is_print_call(node):
        return (isinstance(node, _ast.Call) and
                isinstance(node.func, _ast.Name) and
                node.func.id == 'print')

    # Walk top-level statements in order; stop at first print()
    for stmt in _ast.walk(tree):
        # Only process statement-level nodes in body order
        break  # ast.walk is unordered; use explicit traversal below

    def walk_body(stmts):
        nonlocal input_count
        for stmt in stmts:
            if isinstance(stmt, _ast.Expr):
                if is_print_call(stmt.value):
                    return True   # hit a print — stop
                if has_input_call(stmt.value):
                    input_count += count_inputs_in_expr(stmt.value)
            elif isinstance(stmt, (_ast.Assign, _ast.AugAssign, _ast.AnnAssign)):
                val = stmt.value if hasattr(stmt, 'value') and stmt.value else None
                if val and has_input_call(val):
                    input_count += count_inputs_in_expr(val)
            # Recurse into control flow bodies (for, while, if, with, try)
            for attr in ('body', 'orelse', 'handlers', 'finalbody'):
                sub = getattr(stmt, attr, [])
                if isinstance(sub, list):
                    if walk_body(sub):
                        return True
        return False

    walk_body(tree.body)
    return input_count


def extract_inputs(code: str, raw_stdout: str) -> list[str]:
    """
    Given the code that was executed and the raw stdout (stdin-echo included),
    return the list of values the student provided as stdin inputs.

    The terminal echoes each stdin line to stdout before the program's own
    print() output, so the first N lines of stdout are the N input() values.
    N is determined by static analysis of the code.
    """
    if not raw_stdout or not raw_stdout.strip():
        return []
    lines = raw_stdout.strip().splitlines()
    n = min(_count_inputs_before_first_print(code), len(lines))
    return lines[:n]


def split_stdout_inputs(code: str, raw_stdout: str) -> tuple:
    """
    Returns (inputs: list[str], clean_stdout: str).
    inputs        -- echoed stdin values
    clean_stdout  -- remaining printed output (after removing echoed inputs)
    """
    if not raw_stdout or not raw_stdout.strip():
        return [], ""
    lines = raw_stdout.strip().splitlines()
    n = min(_count_inputs_before_first_print(code), len(lines))
    return lines[:n], "\n".join(lines[n:])

# ── adjacency helper ────────────────────────────────────────────────────────

def _adjacent(r1: tuple[int, int], r2: tuple[int, int]) -> bool:
    """True iff two line-ranges overlap or touch within 1 line."""
    lo1, hi1 = r1
    lo2, hi2 = r2
    return lo2 <= hi1 + 1 and lo1 <= hi2 + 1


# ── main segmentation loop ────────────────────────────────────────────────────

def segment(events: list[RawEvent]) -> list[ToolCall]:
    """
    Replay all change deltas, detect segment boundaries by adjacency, emit ToolCalls.

    Two line-edits belong to the same segment iff:
      1. no EXECUTE / SUBMIT event occurs between them, and
      2. no edit to a non-adjacent line occurs between them.
    """
    state  = EditorState()
    actions: list[ToolCall] = []

    seg_start_code = state.snapshot()
    seg_start_ts   = events[0].ts if events else 0.0
    last_ts        = seg_start_ts
    prev_range: tuple[int, int] | None = None  # post-apply line-range of last change

    def flush(current_code: str, ts_end: float):
        nonlocal seg_start_code, seg_start_ts
        tc = classify_edit(seg_start_code, current_code, seg_start_ts, ts_end)
        if tc is not None:
            actions.append(tc)
            seg_start_code = current_code
            seg_start_ts   = ts_end
        # Else: leave seg_start_code unchanged so that whitespace-only changes
        # (which classify_edit drops) get folded into the next real edit's
        # diff. EXECUTE/SUBMIT events still snapshot the live editor state via
        # ``state.snapshot()`` so functional behaviour is unaffected.

    for ev in events:
        etype, ts, payload = ev.etype, ev.ts, ev.payload

        # ── execution / submit boundaries ─────────────────────────────
        if etype == "saida_testar":
            current_code = state.snapshot()
            flush(current_code, ts)
            stdout, stderr, is_err = parse_execute_result(
                payload if isinstance(payload, str) else ""
            )
            actions.append(ToolCall(
                kind="EXECUTE",
                ts_start=ts, ts_end=ts,
                raw_result=payload if isinstance(payload, str) else str(payload),
                stdout=stdout, stderr=stderr, is_error=is_err,
                code_snapshot=current_code,
            ))
            prev_range = None
            continue

        if etype == "submit":
            current_code = state.snapshot()
            flush(current_code, ts)
            msg = payload if isinstance(payload, str) else str(payload)
            actions.append(ToolCall(
                kind="SUBMIT",
                ts_start=ts, ts_end=ts,
                raw_result=msg,
                code_snapshot=current_code,
            ))
            prev_range = None
            continue

        # ── apply code changes, break on non-adjacent line jump ───────
        if etype == "change" and isinstance(payload, dict):
            f_line = payload["from"]["line"]
            t_line = payload["to"]["line"]
            cur_range = (min(f_line, t_line), max(f_line, t_line))

            if prev_range is not None and not _adjacent(prev_range, cur_range):
                flush(state.snapshot(), ts)

            state.apply(payload)
            n_new = len(payload.get("text", [""]))
            prev_range = (f_line, f_line + n_new - 1)
            last_ts = ts

    # Flush any trailing segment
    flush(state.snapshot(), last_ts)
    return actions


# ── pretty printing ───────────────────────────────────────────────────────────

def format_action(tc: ToolCall, index: int) -> str:
    lines = []
    ts = datetime.fromtimestamp(tc.ts_start).strftime("%H:%M:%S.%f")[:-3]
    header = f"[{index:02d}] {tc.kind:<8}  @{ts}"

    if tc.kind in ("EDIT", "ADD", "DELETE"):
        lines.append(header)
        if tc.diff:
            for dl in tc.diff.splitlines():
                lines.append("    " + dl)
        else:
            lines.append("    (no diff)")

    elif tc.kind == "EXECUTE":
        lines.append(header)
        if tc.inputs:
            lines.append(f"    stdin : {', '.join(tc.inputs)}")
        if tc.is_error:
            lines.append(f"    [ERROR]")
            for l in (tc.stderr or "").splitlines():
                lines.append("    " + l)
        else:
            out_lines = (tc.stdout or "(empty)").strip().splitlines()
            for l in out_lines:
                lines.append("    stdout: " + l)

    elif tc.kind == "SUBMIT":
        lines.append(header)
        lines.append(f"    {tc.raw_result}")

    return "\n".join(lines)


# ── entry point ───────────────────────────────────────────────────────────────

def parse_log(log_text: str) -> list[ToolCall]:
    events = parse_events(log_text)
    actions = segment(events)
    # Post-process: extract inputs from EXECUTE stdout using code snapshot
    for tc in actions:
        if tc.kind == "EXECUTE" and not tc.is_error and tc.code_snapshot:
            tc.inputs, tc.stdout = split_stdout_inputs(tc.code_snapshot, tc.stdout or "")
    return actions


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "sample.log"
    with open(path) as f:
        text = f.read()

    actions = parse_log(text)

    print(f"=== {len(actions)} tool calls extracted ===\n")
    for i, tc in enumerate(actions):
        print(format_action(tc, i))
        print()