# Design decisions — Agentic Student Simulation (CSEDM 2026)

This document captures the **why** behind non-obvious choices in the experiment
pipeline. It is the place to look when (1) returning to the project after a
long break, (2) reviewing a method section before submission, or (3) debating
whether to change something. CLAUDE.md describes *what* is implemented and
*where* — this file explains *why*.

If you change one of the decisions below, update both this file and CLAUDE.md.

---

## 1. Tool-call abstraction over raw keystrokes

CodeBench logs are sequences of fine-grained CodeMirror events (single
character inserts, viewport scrolls, focus changes). We collapse these into
**6 discrete tool calls** — `EDIT`, `ADD`, `DELETE`, `EXECUTE`, `SUBMIT`,
`GIVE_UP`. The motivation:

- **Trainable as next-token prediction.** Tool calls map cleanly onto the
  function-calling format that modern instruction-tuned LLMs (Qwen3.5,
  Granite, etc.) already understand. Raw keystrokes do not.
- **Comparable across students.** Two students who type at very different
  speeds but produce the same edits should produce the same training trace.
- **Reasonable granularity for behavioural modelling.** Per-character events
  inflate sequence length 100× without adding signal that an LLM can use.

**EDIT vs ADD vs DELETE** is decided by `difflib.SequenceMatcher` opcodes —
pure inserts → ADD, pure deletes → DELETE, otherwise EDIT. This split exists
so that `ADD` and `DELETE` can omit the redundant arg (no `end` for ADD, no
`content` for DELETE), reducing argument-prediction noise.

## 2. Snippet-based tool results, not full programs

The tool result returned to the model after `EDIT/ADD/DELETE` is a small
post-edit snippet (1 line of context above and below the modified region),
**not** the full program and **not** a unified diff.

- **No full program:** dramatically lowers context cost. The model already
  emitted the args, so it can reconstruct the full state itself; what it
  actually needs is to *see* the new state of the affected region.
- **No `-` lines:** unified diffs duplicate information already in the args.
  Snippets only show the new state.
- **Why 1 line of context:** zero context loses orientation (the model can't
  tell which function it's in); 3+ lines bloats the conversation. 1 line is
  the empirical sweet spot.

The earlier `>50%` full-program fallback was dropped on 2026-04-27 — it added
complexity for no measurable accuracy gain.

## 3. Segmentation by structural adjacency, not time

A "segment" is one contiguous edit operation that gets emitted as one tool
call. Boundaries are triggered by:

1. `saida_testar` event (student ran their code),
2. `submit` event,
3. An edit to a non-adjacent line (|Δline| > 1 from the previous touched
   line-range).

**No time thresholds.** Time-based segmentation (e.g. "edits within 5s
collapse together") was deliberately avoided because:

- Different students have wildly different typing speeds; a single threshold
  is wrong for both fast and slow typers.
- It makes the dataset non-deterministic relative to the source logs.
- Structural adjacency captures the same intent ("the student is working on
  one region") without a tunable hyperparameter.

## 4. Code normalization: trim trailing, preserve internal blanks

Per line, trailing whitespace is stripped; trailing blank lines are removed
before computing the snippet. **Internal blank lines are kept.**

This matters because line numbers in subsequent tool calls must match what
the student saw in their editor. Stripping internal blanks would shift line
numbers and break replay (verified by replaying serialized CSVs through the
`ToolExecutor` — 100% match across 553,955 tool calls).

Whitespace-only segments are dropped at `classify_edit` (no `ADD/EDIT` with
empty content is ever emitted). When dropped, `segment.flush` does **not**
advance `seg_start_code`, so the whitespace folds into the next real edit's
diff. This preserves line-number consistency without losing the change.

## 5. `final_grade` resolution order

Resolved in this order:

1. Execution log `GRADE:` field on the last SUBMITION block (canonical).
2. If absent, look at SUBMIT's `raw_result`:
   - Pass keyword (`congratulations` / `parabéns`) → 100.
   - Generic-failure keyword (`did not produce the correct output` /
     `não imprimiu a saída correta`) → 0.
3. `\d+%` regex on `raw_result`.

The fail-keyword fallback exists because **~5% of submissions per semester**
have a SUBMITION block in `executions/` with no `GRADE:` field — the grader
bails on wrong-output cases without writing a percentage. Without this
fallback those 5% would silently become NaN.

The executions-log separator regex must match the **whole** line
(`^[\*\-]+\s*$`). A partial-prefix regex silently drops all but the first
SUBMITION/TEST block, producing widespread NaN grades and empty
`all_test_cases()`. This is the easiest way to break the dataset.

## 6. `GIVE_UP` as the implicit terminal action

If the last action in a trajectory is not a successful `SUBMIT` (no
"Congratulations"), we append a synthetic `GIVE_UP` call. This converts
*absence of completion* into an *explicit signal* the model can predict.
Without it, the model would learn that conversations just trail off, which is
a much weaker training signal than learning that students *abandoned*.

## 7. `EXECUTE` carries `inputs`

When a student runs their code, the actual stdin they used matters — running
`input()` with `"5\n3"` versus `"hello"` produces totally different
behaviours.  We extract these via AST-based stdout-echo parsing
(`split_stdout_inputs`), falling back to the first test case from the
`executions/` log when the parse fails.

This makes `EXECUTE` a faithful tool call rather than a no-arg "run it"
event.

## 8. Evaluation: bin-mode sampling (Worden et al. 2026)

`mode=bin` is the default for evaluation; `mode=all` is reserved for final
reported numbers.

For each trajectory of `n_steps` assistant turns:

1. **Skip the first bin** (the first `bin_size` steps). Cold-start steps are
   mostly boilerplate (imports, function signature) and over-represent
   `EDIT`s that are not interesting behaviourally.
2. **Walk the remaining trajectory in fixed windows of `bin_size=5` steps.**
3. **Within each window, take at most 2 steps** — the first edit-type
   (`EDIT`/`ADD`/`DELETE`) and the first non-edit-type (`EXECUTE`/`SUBMIT`).

Why this matters:

- **Position coverage:** windows are spread across the trajectory, so early,
  mid, and late progress are all represented. Uniform sampling over-weights
  long conversations and the cold-start prefix.
- **Action coverage:** forcing one edit + one non-edit per window prevents
  the metric from being dominated by `EDIT` (the majority class). Per-class
  F1 on `EXECUTE`/`SUBMIT` would be noisy without this.
- **Cost:** ~60-70% fewer samples than `mode=all` → faster iteration loops
  during model development.

Implementation: [src/data/inference_dataset.py:78](../src/data/inference_dataset.py#L78).

## 9. Inference-time prompt sorting

Prefixes are sorted **longest-first** before being submitted to vLLM, then
reordered to original positions before writing the JSONL.

Reason: vLLM's continuous batching benefits from grouping similar-length
sequences. Submitting longest-first lets the engine fill KV-cache slots more
predictably, reducing tail latency from a handful of very long prompts. The
output is reordered so downstream notebooks can still index by sample index.

Implementation: [src/trl/Inference.py:113-124](../src/trl/Inference.py#L113-L124).

## 10. Greedy decoding for evaluation, sampling defaults for the model card

`model.gen_kwargs` carries the **non-thinking text-task profile** from each
model's HF card (e.g. Qwen3.5-0.8B: temp=1.0, top_p=1.0, presence_penalty=2.0).
`task.gen_kwargs` overrides them per key. Eval task configs set
`gen_kwargs.temperature: 0.0` for **greedy decoding**.

This split exists because:

- The model card defaults are what the providers tested and recommend; we
  inherit them so generation behaves the way the model was designed to.
- Reported metrics must be deterministic, so eval forces greedy. Mixing
  temperatures across runs would make accuracy numbers irreproducible.

## 11. Cross-semester train/test split

**The pipeline trains on 2023-1 and evaluates on 2024-1.** Different semesters
have disjoint student sets by construction (each semester enrolls a new cohort),
so no explicit split step is needed — there is zero student-level leakage.

The within-semester `split_by_student` (80/20, seed=42) utility is kept for
potential within-semester experiments and for the SFT internal train/val split
(`val_ratio` in the task config), but it is not used in the main evaluation
pipeline. Its output (`datasets/codebench/splits/test.csv`) is a 20% holdout of
**2024-1 only** (45 students, 886 rows) — do not pass this file to `EditMetrics`
or any eval script. Always use the full `2024-1.csv` (227 students, 3722 rows).

**Why full `2024-1.csv` for `EditMetrics`?** `EditMetrics` iterates the dataset
CSV row by row and looks up predictions by `(student_id, exercise_id)`. Passing
`splits/test.csv` silently restricts scoring to ~24% of students, dropping ~75%
of matched pairs and underreporting `n_matched_pairs`, CodeBLEU, and grade
proximity. The correct dataset for all eval scripts is always `2024-1.csv`.

**Why cross-semester?** A within-semester student-disjoint split (the original
design) still exposes the same *exercises* in both train and test — the model
can learn exercise-specific patterns that generalise trivially, inflating all
metrics. A cross-semester split forces generalisation to a different problem set
and cohort, which is the setting the paper evaluates.

## 12. SFT precision: bf16 on Ampere+, fp16 on older GPUs

`SFTExperiment._supports_bf16()` picks the precision dynamically:
sm ≥ 8 (Ampere+) → bf16, otherwise fp16. The chosen dtype is passed to
`UnslothModel.load()` so the load dtype, autocast, and PEFT adapters all
agree.

Why Qwen3.5 cannot run on V100 (sm_70):

- Unsloth refuses fp16 for `qwen3_5` and silently force-casts the model to
  fp32 internally — but Accelerate's fp16 autocast (set from `SFTConfig`)
  still runs, producing a `BFloat16 != Half` dtype mismatch in `q_proj`
  during gradient-checkpointing recompute.
- The mismatch comes from Unsloth-patched RoPE/RMSNorm emitting bf16
  activations vs the LoRA base linear in Half.
- A100/H100/H200 sidestep this entirely with native bf16 + FA2.

Inference inherits this constraint: V100 has no FA2 and is fp16-only, so
Qwen3.5 inference runs on the same A100/H100/H200 partitions as training.

## 13. SFT context length: 4096

`max_seq_length=4096`, reverted from 8192 on 2026-05-01.

The 8192 bump captured more of the long tail (~33.5% of 2024-1 conversations
exceeded 4096), but 4096 is faster, fits the GPU budget more comfortably,
and the long-tail conversations are dropped by `make_sft_dataset` rather
than truncated. Truncating mid-conversation would break the chat template
and the executor replay invariant.

## 14. Per-record serialize parallelism in worker processes

`Serialize.py` runs the per-record work in a `ProcessPoolExecutor` (worker
count = `SLURM_CPUS_PER_TASK`). The iterator is **path-walk only** — workers
read each codemirror log themselves rather than the main process eagerly
reading and dispatching contents.

Reason: the main-process eager-read pattern serialised IO and saturated the
single coordinator process. Path-walk pushes IO into the workers, where it
parallelises naturally. Empty logs are filtered downstream when `parse_log`
returns no actions, so the eager `skip_empty` pre-read was redundant.

## 15. Single-shot async vLLM submission

`VLLMEngine.batch_query` submits **every prompt at once** to
`AsyncLLMEngine.generate` and collects results as they stream in. We do not
chunk into batches.

Reason: vLLM's continuous batching is already optimal — chunking on top of
it just leaves GPU idle between chunks. The async engine's background tasks
must bind to a running event loop, which is why initialisation happens
inside `_generate_all` rather than in `__init__`.

## 16. JIT-parsing of `tool_calls[*].function.arguments`

Serialized conversations store `arguments` as a JSON-encoded **string** for
cross-model compatibility. Some chat templates (Qwen3.5) iterate this field
with Jinja's `|items` filter, which requires a mapping — passing a string
crashes.

`_normalize_tool_call_args` deep-copies the messages and parses any
string-typed `arguments` to dict before `apply_chat_template`. Older Qwen3 /
Granite templates tolerate strings; the normalisation is harmless for them.

The on-disk format stays as strings because OpenAI's spec requires that
form and round-tripping through any OpenAI-compatible serializer would
re-encode anyway.

## 17. Invalid tool args produce informative error strings, not exceptions

`CodeState.apply_*` validates args and on failure returns
`"Invalid <OP>: ... Operation not executed."` rather than raising. The error
string becomes the tool message in the model's conversation.

Reason: during inference rollouts the model must *recover* from its own bad
tool calls. Raising an exception would crash the rollout; surfacing the error
as a tool message lets the model see the failure, learn from it (in
training), and generate a corrected next call (in inference).

## 18. Edit quality metrics: CodeBLEU + grade proximity on matched pairs

**Why only matched modification pairs?** Edit quality is defined as a property
of the edit the model *chose to make*. If the model predicted `EXECUTE` instead
of `EDIT`, there is no predicted edit to score — the comparison is undefined.
Restricting to pairs where both GT and predicted action are in
{EDIT, ADD, DELETE} ensures the metric measures edit quality, not a mix of
edit quality and action-type prediction.

**Why CodeBLEU over token edit distance?** Token edit distance (Levenshtein on
tokenised code) treats syntactically broken and syntactically correct outputs
the same if they have the same character-level distance. CodeBLEU combines
four components — n-gram match, weighted n-gram match, AST-level match, and
data-flow match — giving credit for structural and semantic similarity beyond
flat token overlap.

**Why `v(c) = passed_tests / total_tests`?**
This is CodeBench's own grading function. It is well-defined per assignment
(test cases are identical across students for a given exercise, so `v(c)` is
not student-specific). Pass rate was validated against CodeBench's logged
outputs at 98.4% per-test agreement across 1,500 sampled submissions; the
minor divergence (~1.6%) is due to platform-side differences (locale, buffer
flushing) that are not reproducible locally.

**Why cache test cases per assignment?** Test cases are a property of the
assignment autograder — they are identical for every student who attempts the
same exercise in the same semester. Loading them once per
`(semester, class_id, assessment_id, exercise_id)` key and reusing them across
all trajectories in that assignment is both correct and ~N× cheaper than
loading them per trajectory (where N is the class size).

---

## Things that are NOT design decisions

These are implementation conveniences, not load-bearing choices, and can be
changed without theoretical impact:

- The choice of `difflib.SequenceMatcher` (any equivalent diff library would
  work).
- DotMap for config access (could be plain dicts).
- `ProcessPoolExecutor` vs `multiprocessing.Pool` for serialize.
- The exact directory layout under
  `/path/to/experiments/`.

If you find yourself updating one of these and wondering whether to document
the change here, the answer is no — only document it if it affects the
*method*, not the *plumbing*.
