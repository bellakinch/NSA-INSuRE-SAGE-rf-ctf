"""Trace extractor: one row per model turn, joining what the model read, reasoned, sent and got back (9 Nov 2026).

Usage::

    python -m insure_eval.traces <batch_dir> [<batch_dir> ...] --out <dir> [--arm NAME ...]

Why: the evidence for one turn of a mode-M run is spread over four places. The request body and
the raw reply, reasoning included, are only in ``model_io.jsonl.gz``; what the server ran, under
which name, and the card it returned are in the transcript's tool records; the nudges and the
client's parse are in its turn records; the label is in the batch's ``evaluator/labels.jsonl``.
Week 11's question is why a turn went the way it did (the reasoning that preceded a refusal, a
lookup word or a garbled name), so every turn needs all of it on one row. This module joins them
for the **last attempt** of every run (:func:`insure_eval.io_view.load_run`, which splits attempts
through :mod:`insure_core.transcripts`) and writes three tables:

``turns``
    One row per model turn (a turn with a model I/O record or a TurnRecord):

    * who: arm (the batch folder name), run id, capture (the label's level), track, trial,
      case id, attempt, turn;
    * the request: its tokens as logged (Ollama's ``prompt_eval_count``) and exact
      (:func:`insure_eval.harmony_tokens.count_by_source`, with the split by source and the memory
      part), the check between them, the messages, the cards still sent verbatim and those sent as
      a keep3 stub, the turns whose cards this request swapped to a stub, and the tokens a prefix
      cache must re-process (``io_view``);
    * the nudges preceding the turn (user messages the harness added after the model's last
      message in this request) and the nudge the harness added after it;
    * the reply: the model's reasoning (``message.thinking``), its visible content, the calls as
      it sent them (name and arguments), ``done_reason``, and its tokens by part
      (:func:`insure_eval.harmony_tokens.count_output`: thinking, content, call framing,
      arguments, stop, unexplained);
    * an HTTP error: the status, the full error body, the raw text an HTTP 500 parse error quotes
      and its tokens;
    * the client's parse (the TurnRecord's calls, unparsed and text-recovered calls, a recovered
      parse error);
    * what ran: per call, the name as sent, the tool that ran (the envelope's ``tool``: the
      recovered name when the wrapper ran the call under another tool), the recovery rule and
      whether the card carried a recovery hint (and the card's ``(called as ...)`` prefix), the
      arguments, the full card, the note the client appended to the card it sent back (a call the
      model wrote as text: ``note: your message wrote this call as text ...``), the first turn whose
      request sent the card as a stub, the refusal (``is_error``, error class, corrective
      sentence), the handles it produced. Flat columns join the values of a turn's calls with
      ``" || "`` (every turn of the logged batches has at most one call); ``tool_events`` keeps
      the list;
    * the run-level outcome repeated on each row: verified, payload right, ended by, calls,
      tokens.

``runs``
    One row per run: the outcome and label, the interface counts (refused, unserved, interface
    errors as :mod:`insure_eval.arms` counts them), HTTP 500, capped and empty turns, nudges, the
    tokens (outcome, logged sums, unreported, exact), the exact output split, reasoning chars,
    stubs, handles, and the sanity checks below.

``handles``
    One row per handle the run produced: the run's inputs (from the task message), every output
    of every call (the envelope's out records: id, output name, kind, provenance, visibility, the
    value and display of a scalar, dtype and shape of an array) and every literal the server
    minted from a number the model typed (the envelope's ``ext.literals``). Each row has the
    producing tool (as run and as sent), the turn and call that produced it, whether that call was
    refused, the first turn whose request sent that call's card as a stub and whether the stub
    lists the id, and the turns whose calls passed it. A later call can return the same id again
    (the server answers a repeated identical call with the handles it already made; a number typed
    again maps to its literal handle): those turns are ``again_in_turns``, and the first call stays
    the producer. ``card_turns`` / ``card_stub_turns`` list every card that showed the id (the
    producing cards and the ``handles`` lookups that showed it, ``lookup_turns``) with the turn it
    became a stub; a use is stub-only (``stub_only_use_turns``, :func:`stub_only_at`) when every
    such card before it had become a stub. On the logged batches this reproduces
    :mod:`insure_eval.arms_plan`'s ``kind_mismatch_stub_only`` (a text search of the request) in
    6 of 7 batches; the two M-named refusals it adds name a handle that a later card mentions only
    as another call's argument, which the text search counts as shown.

Sanity checks (per run; :data:`CHECKS`), all re-computed from the files, never assumed:

* ``rows_eq_transcript_turns``: the trace has as many turn rows as the attempt has TurnRecords;
* ``transcript_turns_eq_outcome``: those equal the outcome's ``turns``;
* ``io_records_eq_turns``: the model I/O records of the attempt are keyed by the same turns;
* ``tokens_eq_io_view``: per turn, the exact request tokens and their split, the logged count,
  the output parts and the raw-text tokens equal :func:`insure_eval.io_view.analyse`'s, and the
  run's exact totals equal :func:`insure_eval.io_view.run_summary`'s (computed separately: this
  module renders each request and reply itself);
* ``logged_sums_eq_outcome``: the logged prompt and eval counts sum to the outcome's
  ``tokens_in`` and ``tokens_out``;
* ``exact_eq_logged``: no turn's exact request count differs from its logged count;
* ``request_hashes``: every TurnRecord's ``request_sha256`` equals its model I/O record's;
* ``cards_verbatim``: every card that a later request sent verbatim is the transcript's card,
  byte for byte (or the card followed by the client's note), and every call except one at the
  last turn is found in a later request (joined by ``tool_call_id``);
* ``nudges_match``: the nudges preceding turn t are exactly the TurnRecord nudge of turn t-1;
* ``stub_ids_match``: every stub lists exactly the visible handles its call produced;
* ``facts_eq_arms``: the run row's verified, payload right, calls, refused, unserved, interface
  errors, HTTP 500 (and unrecovered), tokens, ended by, trial, track, capture and turns equal
  :func:`insure_eval.arms.run_facts` on the same run (the pre-registered analysis library).

A check is None where it cannot apply (no model I/O log, no outcome).

Refusals: for each refused call, the handles its corrective sentence names
(:func:`insure_eval.arms_plan.named_handles`: ``pass S9 (...)``, ``submit one of ...``) and whether
the request of that turn showed every one of them only in stubs (:func:`stub_only_at`). The run row
counts the kind_mismatch refusals where it did (``kind_mismatch_stub_only``) next to
``arms_plan.plan_facts``' count (``kind_mismatch_stub_only_arms_plan``), and the manifest sums both
per batch.

Outputs (``--out``): ``<arm>.turns.jsonl``, ``<arm>.runs.jsonl`` and ``<arm>.handles.jsonl`` with
every text in full; the same as CSV with every text cut to :data:`CSV_TEXT_LIMIT` characters
(lists and objects written as JSON, then cut); ``all.turns.csv``, ``all.runs.csv`` and
``all.handles.csv`` over every batch given; and ``manifest.json`` (row counts, check counts, the
module's sha256). Exit 0 when every check passes, 1 when one fails, 2 when the command cannot run.

Truth wall: the label's outcome fields are read (verified, payload right, process pass, first
failure, error class, char accuracy); its truth and answer fields never are. The capture comes
from the label's level, or the evaluator's case record of the batch when a run has no label.
Nothing under the sponsor's folders is read. Evaluator side; nothing in the solving path imports
this module. It needs tiktoken (the ``analysis`` extra) for the exact counts, and loads
:mod:`insure_eval.arms` (numpy, scipy) for the ``facts_eq_arms`` check.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from insure_core.transcripts import read_records, result_endings, resume_state
from insure_eval import harmony_tokens as ht
from insure_eval import io_view

#: Version of the row layout; bump on any change to the columns or their meaning.
TRACE_VERSION = 1
#: Characters a text keeps in the CSV files (the JSONL files keep every character).
CSV_TEXT_LIMIT = 500
#: Joins the values of a turn's calls in a flat column.
JOIN = " || "
#: A handle id as the server writes it: A# arrays, S# scalars, T# tables.
HANDLE_ID = re.compile(r"[AST]\d+")
_INPUT = re.compile(r"\b([AST]\d+) = input(?: \| ([^|;\n]+?))?\s*(?:\||;|$)", re.MULTILINE)
_CALLED_AS = re.compile(r"^(?:isError: )?\((called as [^)]*)\)")
#: Output parts of :func:`insure_eval.harmony_tokens.count_output` carried as ``out_<part>``.
OUT_KEYS: tuple[str, ...] = (*ht.OUTPUT_PARTS, "total_rendered", "eval_count", "unexplained")
#: The per-run sanity checks (module docstring), in report order.
CHECKS: tuple[str, ...] = ("rows_eq_transcript_turns", "transcript_turns_eq_outcome", "io_records_eq_turns",
                           "tokens_eq_io_view", "logged_sums_eq_outcome", "exact_eq_logged", "request_hashes",
                           "cards_verbatim", "nudges_match", "stub_ids_match", "facts_eq_arms")

#: Run-row counts the manifest sums per batch (``sums``; plus ``stub_only_handles``, the handles a
#: call passed while every card that had shown them was a stub).
BATCH_SUMS: tuple[str, ...] = (
    "verified", "payload_right", "calls", "refused", "unserved", "interface_errors", "kind_mismatch",
    "recovered_names", "hinted", "recovered_text_calls", "client_notes", "http500", "unrecovered_http500",
    "capped_turns", "empty_turns", "nudges", "turns_with_reasoning", "trace_rows", "tokens_in", "tokens_out",
    "tokens_in_exact", "tokens_out_exact", "out_thinking_sum", "out_unexplained_sum", "reasoning_chars")

IDENT_COLUMNS = ["arm", "run_id", "case_id", "capture", "track", "trial", "attempt"]
RUN_OUTCOME_COLUMNS = ["run_verified", "run_payload_right", "run_ended_by", "run_calls", "run_turns",
                       "run_tokens_in", "run_tokens_out", "run_tokens_in_exact", "run_tokens_out_exact"]
TURN_COLUMNS = [
    *IDENT_COLUMNS, "turn", "http_status", "done_reason", "finish_reason",
    "req_tokens_logged", "req_tokens_exact", "req_check", "req_truncated", "req_n_messages", "req_cards_verbatim",
    "req_stubs", "req_swapped_turns", "req_reprocess", "req_memory_tokens", *[f"req_src_{k}" for k in ht.PROMPT_SOURCES],
    "nudges_before", "nudge_after",
    "reasoning", "reasoning_chars", "content", "calls_sent", "n_calls_sent", "call_names_sent",
    *[f"out_{k}" for k in OUT_KEYS],
    "http_error_body", "parse_error_raw", "parse_error_raw_tokens",
    "client_calls", "unparsed_calls", "recovered_text_calls", "recovered_parse_error",
    "n_tool_events", "tool_name_sent", "served_name", "tool_ran", "recovery_rule", "recovery_hint", "called_as",
    "tool_arguments", "card", "card_chars", "client_note", "card_stub_turn", "is_error", "error_class",
    "error_sentence", "refusal_named_handles", "refusal_named_stub_only", "produced",
    "tool_events",
    "prompt_eval_ms", "eval_ms", "wall_s", "ctx_margin", "hash_ok",
    *RUN_OUTCOME_COLUMNS,
]
RUN_COLUMNS = [
    *IDENT_COLUMNS, "attempts", "resume_state", "model", "config_id", "history_thinking", "recover_parse_errors",
    "context_policy", "recovery_hints", "memory_version", "memory_items", "trial_seed",
    "labelled", "verified", "payload_right", "process_pass", "label_outcome", "first_failure", "label_error_class",
    "char_accuracy", "ended_by", "gave_up_reason", "infra_error",
    "calls", "tool_events", "refused", "unserved", "interface_errors", "kind_mismatch", "kind_mismatch_stub_only",
    "kind_mismatch_stub_only_arms_plan", "recovered_names", "hinted",
    "recovered_text_calls", "client_notes", "recovered_parse_errors",
    "turns_transcript", "turns_outcome", "trace_rows", "io_records", "http500", "unrecovered_http500",
    "capped_turns", "empty_turns", "nudges",
    "tokens_in", "tokens_out", "tokens_in_logged_sum", "tokens_out_logged_sum", "tokens_in_unreported",
    "tokens_out_unreported", "tokens_in_exact", "tokens_out_exact", "req_tokens_exact_sum", "reprocess_sum",
    *[f"out_{k}_sum" for k in (*ht.OUTPUT_PARTS, "total_rendered", "unexplained")],
    "reasoning_chars", "turns_with_reasoning", "cards_stubbed", "handles", "wall_s",
    *[f"chk_{c}" for c in CHECKS], "check_notes",
]
HANDLE_COLUMNS = [
    *IDENT_COLUMNS, "handle", "origin", "producing_tool", "name_sent", "output_name", "kind", "provenance",
    "visible", "value", "display", "dtype", "shape", "rows", "turn_produced", "call_index", "call_is_error",
    "card_stub_turn", "listed_in_stub", "again_in_turns", "lookup_turns", "card_turns", "card_stub_turns",
    "used_in_turns", "n_uses", "first_use_turn", "stub_only_use_turns", "used_after_stub",
]


# ----------------------------------------------------------------------------- small readers


def trial_of(run_id: str | None) -> int | None:
    """The trial number of a run id (``r009-c-15b272e2-t1`` -> 1); None without a ``-t<n>`` end."""
    m = re.search(r"-t(\d+)$", str(run_id or ""))
    return int(m.group(1)) if m else None


def track_of(level: str | None) -> str:
    """The track of a capture: its prefix (``txt``, ``img``), else ``other`` (as in arms)."""
    return (level or "other").split("_")[0]


def batch_labels(batch_dir: str | Path) -> dict[str, dict[str, Any]]:
    """run id -> its last label: the one in ``results.jsonl``, overridden by
    ``evaluator/labels.jsonl`` (a re-label), as :mod:`insure_eval.arms` reads them."""
    batch = Path(batch_dir)
    out: dict[str, dict[str, Any]] = {}
    for r in read_records(batch / "results.jsonl"):
        if isinstance(r.get("outcome"), dict) and r["outcome"].get("run_id"):
            out[r["outcome"]["run_id"]] = r.get("label") or {}
    for r in read_records(batch / "evaluator" / "labels.jsonl"):
        if r.get("run"):
            out[r["run"]] = r
    return out


def case_level(batch_dir: str | Path, case_id: str | None) -> str | None:
    """The level (capture) of a case from the batch's evaluator case record; only that field."""
    path = Path(batch_dir) / "evaluator" / "cases" / f"{case_id}.json"
    if not case_id or not path.is_file():
        return None
    try:
        level = json.loads(path.read_text(encoding="utf-8")).get("level")
    except (json.JSONDecodeError, OSError):
        return None
    return level if isinstance(level, str) else None


def label_view(label: Mapping[str, Any] | None) -> dict[str, Any]:
    """The outcome fields of a label (never its truth or answer fields). A blind case's label
    (9 Nov 2026: ``blind`` set, ``success`` None) gives verified and payload right None, unknown,
    never False."""
    lab = dict(label or {})
    score = lab.get("score") if isinstance(lab.get("score"), dict) else {}
    acc = score.get("char_accuracy")
    known = bool(lab) and not lab.get("blind") and lab.get("success") is not None
    return {
        "labelled": bool(lab), "verified": bool(lab.get("success")) if known else None,
        "payload_right": (lab.get("outcome") == "correct") if known else None,
        "process_pass": lab.get("process_pass"), "label_outcome": lab.get("outcome"),
        "first_failure": lab.get("first_failure"), "label_error_class": lab.get("error_class"),
        "char_accuracy": acc if isinstance(acc, (int, float)) and not isinstance(acc, bool) else None,
    }


def _usage(resp: Mapping[str, Any] | None, native: str, openai: str) -> int | None:
    """A usage number of a reply: Ollama's native field, else the OpenAI-compatible one."""
    if not resp:
        return None
    v = resp.get(native)
    if isinstance(v, int):
        return v
    u = resp.get("usage")
    v = u.get(openai) if isinstance(u, dict) else None
    return v if isinstance(v, int) else None


def _reply_message(resp: Mapping[str, Any] | None) -> dict[str, Any]:
    """The assistant message of a reply (native ``message`` or OpenAI ``choices[0].message``)."""
    if not resp:
        return {}
    msg = resp.get("message")
    if isinstance(msg, dict):
        return msg
    choices = resp.get("choices") if isinstance(resp.get("choices"), list) else []
    first = (choices[0] or {}) if choices else {}
    return first.get("message") or {} if isinstance(first, dict) else {}


def _ms(ns: Any) -> float | None:
    return round(ns / 1e6, 3) if isinstance(ns, (int, float)) and not isinstance(ns, bool) else None


def _args_json(args: Any) -> str:
    """Call arguments as compact JSON (a string the model sent is kept as it is)."""
    return args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------------- stubs, nudges, handles


def is_stub(text: Any) -> bool:
    """Whether a tool message's content is a keep3 / keep3_named stub (``[cleared: ...``)."""
    return isinstance(text, str) and text.startswith(ht.STUB_PREFIX)


def _split_top(text: str) -> list[str]:
    """``text`` split at the commas outside parentheses."""
    out: list[str] = []
    depth, start = 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    return [s.strip() for s in out if s.strip()]


def stub_ids(text: str) -> list[str]:
    """The handle ids a stub lists, in order: ``[cleared: produced A7, T8; handles(op=describe) to
    re-inspect]`` -> ``["A7", "T8"]``; a named stub (``A7 level, T8 lines; ...``) gives the same.
    A hidden scalar under interface I1 (``mean(A1) = 1.23``) names no id and adds none; ``produced
    nothing`` gives []. [] for a text that is not a stub."""
    if not is_stub(text):
        return []
    body = text[len(ht.STUB_PREFIX):].strip()
    if body.startswith("produced "):
        body = body[len("produced "):]
    head, sep, _ = body.rpartition("; ")
    what = head if sep else body.rstrip("]")
    if what.strip() == "nothing":
        return []
    ids: list[str] = []
    for item in _split_top(what):
        parts = item.split()
        if parts and HANDLE_ID.fullmatch(parts[0]) and len(parts) <= 2 and "=" not in item:
            ids.append(parts[0])
    return ids


def request_nudges(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    """The nudges that precede a turn: the user messages of its request that come after the
    model's last message (the task, the request's first user message, is never one)."""
    last_model = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    first_user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
    return [str(m.get("content") or "") for i, m in enumerate(messages)
            if i > last_model and i != first_user and m.get("role") == "user"]


def handle_refs(value: Any) -> list[str]:
    """Handle ids an argument value passes: a string that is exactly an id, or such strings inside
    lists and objects, in order."""
    if isinstance(value, str):
        return [value.strip()] if HANDLE_ID.fullmatch(value.strip()) else []
    if isinstance(value, list):
        return [r for v in value for r in handle_refs(v)]
    if isinstance(value, dict):
        return [r for v in value.values() for r in handle_refs(v)]
    return []


def stub_only_at(handle: Mapping[str, Any], turn: int) -> bool:
    """Whether the request of ``turn`` showed a handle only inside stubs: at least one card showed
    it before ``turn``, and every such card had become a stub by ``turn`` (a handle row's
    ``card_turns`` and ``card_stub_turns``; an input, shown in the task, is never stub-only)."""
    cards = [(p, s) for p, s in zip(handle.get("card_turns") or [], handle.get("card_stub_turns") or [])
             if p is not None and p > 0 and p < turn]
    if handle.get("origin") == "input" or not cards:
        return False
    return all(s is not None and s <= turn for _, s in cards)


_LIST_ENTRY = re.compile(r"(?:live: |; )([AST]\d+) ")
#: A newest-first list (``host.list_newest_first``, fix W13-3, 9 Nov 2026): ``live, newest first:
#: invert_framing(A21, A20): A33 bytes ..., A34 bytes_alt ...; S28 ...``. An entry starts after
#: ``: ``, ``, `` or ``; ``; an id inside a call's arguments is followed by ``,`` or ``)``.
_NEWEST_FIRST_LIST = re.compile(r"^(?:isError: )?(?:\(called as [^)]*\)\s*)?live, newest first")
_NEWEST_ENTRY = re.compile(r"(?:: |, |; )([AST]\d+) ")


def lookup_shown(envelope: Mapping[str, Any], card: str) -> list[str]:
    """The handles a ``handles`` lookup card showed: the id of ``op=describe`` or ``op=peek``, and
    the entries an ``op=list`` card printed (a long list is cut, ``... (+29 more)``, so only the
    ids written on the card count; a newest-first list is read by its own entry form). [] for any
    other card or a refused lookup."""
    if envelope.get("tool") != "handles" or envelope.get("error"):
        return []
    ext = envelope.get("ext") if isinstance(envelope.get("ext"), dict) else {}
    out: list[str] = []
    for key in ("describe", "peek"):
        item = ext.get(key)
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            out.append(item["id"])
    listed = ext.get("handles")
    if isinstance(listed, list):
        printed = set((_NEWEST_ENTRY if _NEWEST_FIRST_LIST.match(card) else _LIST_ENTRY).findall(card))
        out.extend(h for h in listed if isinstance(h, str) and h in printed)
    return out


def input_handles(task_text: str) -> list[tuple[str, str | None]]:
    """The inputs a task message declares (``Inputs: A1 = input | c64[40175] | eager``): (id, type)."""
    line = next((ln for ln in task_text.splitlines() if ln.startswith("Inputs:")), "")
    return [(m.group(1), (m.group(2) or "").strip() or None) for m in _INPUT.finditer(line)]


def event_view(ev: Mapping[str, Any], turn: int, served: set[str]) -> dict[str, Any]:
    """One tool record of the transcript as the trace shows it (module docstring)."""
    env = ev.get("envelope") if isinstance(ev.get("envelope"), dict) else {}
    ext = env.get("ext") if isinstance(env.get("ext"), dict) else {}
    err = env.get("error") if isinstance(env.get("error"), dict) else {}
    card = str(ev.get("card") or "")
    called = _CALLED_AS.match(card)
    name_sent = ev.get("name")
    return {
        "turn": turn, "call_id": ev.get("call_id"), "call_index": env.get("call"),
        "name_sent": name_sent, "served_name": name_sent in served,
        "tool_ran": env.get("tool") or name_sent, "pack": env.get("pack"),
        "recovery_rule": ext.get("recovery_rule"), "recovery_hint": bool(ext.get("recovery_hint")),
        "called_as": called.group(1) if called else None,
        "recovered_text_call": bool(ev.get("recovered_text_call")),
        "recovered_parse_error": bool(ev.get("recovered_parse_error")),
        "arguments": ev.get("arguments"), "is_error": bool(ev.get("is_error")), "status": env.get("status"),
        "error_class": err.get("class"), "error_sentence": err.get("sentence"), "card": card,
        "produced": [o.get("id") for o in env.get("out") or [] if isinstance(o, dict) and o.get("id")],
        "literals": [lit.get("handle") for lit in ext.get("literals") or [] if isinstance(lit, dict) and lit.get("handle")],
        "aliases_used": ext.get("aliases_used"), "handle_only": ext.get("handle_only"),
        "calls_left": (env.get("budget") or {}).get("calls_left") if isinstance(env.get("budget"), dict) else None,
        "wall_ms": ev.get("wall_ms"),
    }


# ----------------------------------------------------------------------------- one run


@dataclass
class RunTrace:
    """The three tables' rows for one run, and its checks."""

    run: dict[str, Any]
    turns: list[dict[str, Any]]
    handles: list[dict[str, Any]]
    checks: dict[str, bool | None]
    notes: list[str] = field(default_factory=list)


def _join(values: Iterable[Any]) -> str | None:
    vals = [str(v) for v in values if v is not None and v != ""]
    return JOIN.join(vals) if vals else None


def _sum(values: Iterable[Any]) -> int | None:
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(vals) if vals else None


def trace_run(run_dir: str | Path, *, arm: str, label: Mapping[str, Any] | None = None,
              level: str | None = None, endings: Sequence[str] | None = None) -> RunTrace:
    """The trace of the last attempt of the run in ``run_dir`` (module docstring).

    Raises:
        FileNotFoundError: no ``transcript.jsonl`` in ``run_dir``.
    """
    run = io_view.load_run(run_dir)
    h = run.header or {}
    served = set(h.get("served_tools") or [])
    exact = run.exact
    level = (label or {}).get("level") or level
    ident = {"arm": arm, "run_id": run.run_id, "case_id": h.get("case_id"), "capture": level,
             "track": track_of(level), "trial": trial_of(run.run_id), "attempt": run.attempt}
    notes: list[str] = []

    events_by_turn = {t: [event_view(ev, t, served) for ev in evs] for t, evs in run.tools.items()}
    events = [e for t in sorted(events_by_turn) for e in events_by_turn[t]]
    by_cid = {str(e["call_id"]): e for e in events if e["call_id"] is not None}

    # pre-pass over the requests: where each call's card was sent verbatim and where as a stub
    # (tool messages are joined to the transcript's tool records by tool_call_id)
    stub_turn: dict[str, int] = {}
    stub_text: dict[str, str] = {}
    verbatim_turn: dict[str, int] = {}
    card_diffs: list[str] = []
    req_tools: dict[int, tuple[int, int, list[int | None]]] = {}  # turn -> (verbatim, stubs, swapped turns)
    for t in sorted(run.io):
        n_stub = n_verbatim = 0
        swapped: list[int | None] = []
        for m in (run.io[t].get("request") or {}).get("messages") or []:
            if m.get("role") != "tool":
                continue
            cid = str(m.get("tool_call_id") or "")
            text = str(m.get("content") or "")
            ev = by_cid.get(cid)
            if is_stub(text):
                n_stub += 1
                if cid not in stub_turn:
                    stub_turn[cid], stub_text[cid] = t, text
                    swapped.append(ev["turn"] if ev else None)
            else:
                n_verbatim += 1
                if ev is not None and cid not in verbatim_turn:
                    verbatim_turn[cid] = t
                    if text != ev["card"]:
                        if text.startswith(ev["card"]):  # the client appended a note (a text-recovered call)
                            ev["client_note"] = text[len(ev["card"]):].lstrip("\n")
                        else:
                            card_diffs.append(f"turn {ev['turn']} call {cid}: request card differs from transcript card")
        req_tools[t] = (n_verbatim, n_stub, swapped)
    for e in events:
        e.setdefault("client_note", None)
        e["card_stub_turn"] = stub_turn.get(str(e["call_id"]))

    steps = io_view.analyse(run)
    step_of = {s.turn: s for s in steps}

    rows: list[dict[str, Any]] = []
    for t in sorted(set(run.io) | set(run.turns)):
        rec = run.io.get(t)
        tr = run.turns.get(t) or {}
        req = (rec or {}).get("request") or {}
        msgs = list(req.get("messages") or [])
        resp = (rec or {}).get("response") if rec else None
        resp = resp if isinstance(resp, dict) else None
        n_verbatim, n_stub, swapped = req_tools.get(t, (0, 0, []))
        nudges = request_nudges(msgs) if rec else []

        # tokens in: logged and exact (rendered here, independently of io_view)
        logged_in = _usage(resp, "prompt_eval_count", "prompt_tokens") if resp else tr.get("prompt_tokens")
        exact_in: int | None = None
        split: dict[str, int] = {}
        if exact and rec is not None and req:
            exact_in, split = ht.count_by_source(req, date=ht.server_date(rec.get("t_sent_utc")))
        http_status = (rec or {}).get("http_status")
        if exact_in is None:
            check = "n/a"
        elif http_status is None:
            check = "not sent"
        elif logged_in is None:
            check = "no usage"
        else:
            check = "ok" if exact_in == logged_in else f"mismatch {exact_in - logged_in:+d}"
        num_ctx = (req.get("options") or {}).get("num_ctx") if isinstance(req.get("options"), dict) else None
        num_ctx = num_ctx if isinstance(num_ctx, int) else run.n_ctx

        # the reply
        msg = _reply_message(resp)
        reasoning = str(msg.get("thinking") or msg.get("reasoning_content") or "")
        content = str(msg.get("content") or "")
        calls_sent = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            calls_sent.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
        out = ht.count_output(resp) if (exact and resp) else None
        logged_out = _usage(resp, "eval_count", "completion_tokens") if resp else tr.get("completion_tokens")
        error_body = (rec or {}).get("error_body")
        raw = io_view.parse_error_raw(error_body)
        raw_tokens = ht.ntok(raw) if (exact and raw is not None) else None

        evs = events_by_turn.get(t, [])
        step = step_of.get(t)
        row: dict[str, Any] = {
            **ident, "turn": t, "http_status": http_status,
            "done_reason": (resp or {}).get("done_reason"), "finish_reason": tr.get("finish_reason"),
            "req_tokens_logged": logged_in, "req_tokens_exact": exact_in, "req_check": check,
            "req_truncated": bool(exact_in is not None and num_ctx is not None and exact_in > num_ctx),
            "req_n_messages": len(msgs) if rec else None, "req_cards_verbatim": n_verbatim if rec else None,
            "req_stubs": n_stub if rec else None, "req_swapped_turns": swapped,
            "req_reprocess": step.reprocess if step is not None else None,
            "req_memory_tokens": split.get("instructions:memory") if split else None,
            **{f"req_src_{k}": (split.get(k) if split else None) for k in ht.PROMPT_SOURCES},
            "nudges_before": nudges, "nudge_after": tr.get("nudge"),
            "reasoning": reasoning, "reasoning_chars": len(reasoning), "content": content,
            "calls_sent": calls_sent, "n_calls_sent": len(calls_sent),
            "call_names_sent": _join(c["name"] for c in calls_sent),
            **{f"out_{k}": (out.get(k) if out else None) for k in OUT_KEYS},
            "http_error_body": error_body, "parse_error_raw": raw, "parse_error_raw_tokens": raw_tokens,
            "client_calls": [{"call_id": c.get("call_id"), "name": c.get("name"), "arguments_raw": c.get("arguments_raw"),
                              "parsed_ok": c.get("parsed_ok")} for c in tr.get("tool_calls") or []],
            "unparsed_calls": tr.get("unparsed_calls"), "recovered_text_calls": tr.get("recovered_text_calls"),
            "recovered_parse_error": tr.get("recovered_parse_error"),
            "n_tool_events": len(evs),
            "tool_name_sent": _join(e["name_sent"] for e in evs),
            "served_name": all(e["served_name"] for e in evs) if evs else None,
            "tool_ran": _join(e["tool_ran"] for e in evs),
            "recovery_rule": _join(e["recovery_rule"] for e in evs),
            "recovery_hint": any(e["recovery_hint"] for e in evs) if evs else None,
            "called_as": _join(e["called_as"] for e in evs),
            "tool_arguments": _join(_args_json(e["arguments"]) for e in evs),
            "card": _join(e["card"] for e in evs), "card_chars": sum(len(e["card"]) for e in evs) if evs else None,
            "client_note": _join(e["client_note"] for e in evs),
            # one call: its card's stub turn (an int); several: joined like the other flat columns
            "card_stub_turn": evs[0]["card_stub_turn"] if len(evs) == 1 else _join(e["card_stub_turn"] for e in evs),
            "is_error": any(e["is_error"] for e in evs) if evs else None,
            "error_class": _join(e["error_class"] for e in evs),
            "error_sentence": _join(e["error_sentence"] for e in evs),
            "produced": " ".join(i for e in evs for i in e["produced"]) or None,
            "tool_events": evs,
            "prompt_eval_ms": _ms((resp or {}).get("prompt_eval_duration")), "eval_ms": _ms((resp or {}).get("eval_duration")),
            "wall_s": (rec or {}).get("wall_s", tr.get("wall_s")), "ctx_margin": tr.get("ctx_margin"),
            "hash_ok": (tr.get("request_sha256") == rec.get("request_sha256"))
            if (rec is not None and tr.get("request_sha256")) else None,
            "_logged_out": logged_out,
        }
        rows.append(row)

    # ------------------------------------------------------------------ handles
    uses: dict[str, list[int]] = {}
    for e in events:
        for ref in handle_refs(e["arguments"]):
            if e["turn"] not in uses.setdefault(ref, []):
                uses[ref].append(e["turn"])
    # A handle is produced once, by its first call; a later call can return the same id again (the
    # server answers a repeated identical call with the handles it already made, and a number typed
    # again maps to the literal handle it already minted). Every card that showed the id is kept (the
    # producing cards and the handles lookups that showed it), so a use counts as "after the stub"
    # only when every earlier card showing the id was a stub by then.
    first: dict[str, dict[str, Any]] = {}
    shown: dict[str, list[tuple[int, int | None, str]]] = {}  # id -> (card turn, its stub turn, kind)

    def add(hid: str, turn: int, stub: int | None, **kw: Any) -> None:
        shown.setdefault(hid, []).append((turn, stub, "produced"))
        if hid not in first:
            first[hid] = {**ident, "handle": hid, "turn_produced": turn, "card_stub_turn": stub, **kw}

    lookups: list[tuple[str, int, int | None]] = []  # (id, card turn, its stub turn), added after production

    first_req = next(((run.io[t].get("request") or {}) for t in sorted(run.io)), {})
    task = next((str(m.get("content") or "") for m in first_req.get("messages") or [] if m.get("role") == "user"), "")
    for hid, typ in input_handles(task):
        add(hid, 0, None, origin="input", producing_tool=None, name_sent=None, output_name="input", kind="input",
            provenance="input", visible=True, value=None, display=typ, dtype=None, shape=None, rows=None,
            call_index=None, call_is_error=None, listed_in_stub=None)
    for t in sorted(run.tools):
        for ev, view in zip(run.tools[t], events_by_turn[t]):
            env = ev.get("envelope") if isinstance(ev.get("envelope"), dict) else {}
            st = view["card_stub_turn"]
            listed = stub_ids(stub_text[str(view["call_id"])]) if st is not None else None
            common = {"producing_tool": view["tool_ran"], "name_sent": view["name_sent"],
                      "call_index": view["call_index"], "call_is_error": view["is_error"]}
            ext = env.get("ext") if isinstance(env.get("ext"), dict) else {}
            for lit in ext.get("literals") or []:
                if isinstance(lit, dict) and lit.get("handle"):
                    add(str(lit["handle"]), t, st, origin="literal", output_name=f"literal:{lit.get('param')}",
                        kind="literal", provenance=lit.get("provenance"), visible=True, value=lit.get("value"),
                        display=None, dtype=None, shape=None, rows=None,
                        listed_in_stub=(lit["handle"] in listed) if listed is not None else None, **common)
            for o in env.get("out") or []:
                if not isinstance(o, dict) or not o.get("id"):
                    continue
                add(str(o["id"]), t, st, origin="tool", output_name=o.get("name"), kind=o.get("kind"),
                    provenance=o.get("provenance"), visible=o.get("visible"), value=o.get("value"),
                    display=o.get("display"), dtype=o.get("dtype"), shape=o.get("shape"), rows=o.get("rows"),
                    listed_in_stub=(o["id"] in listed) if listed is not None else None, **common)
            lookups.extend((hid, t, st) for hid in lookup_shown(env, view["card"]))
    for hid, t, st in lookups:
        if hid in shown:
            shown[hid].append((t, st, "lookup"))
    handles: list[dict[str, Any]] = []
    for hid, row in first.items():
        cards = sorted(shown[hid], key=lambda c: c[0])
        row.update(card_turns=[p for p, _, _ in cards], card_stub_turns=[s for _, s, _ in cards])
        used = sorted(uses.get(hid, []))
        stub_only = [u for u in used if stub_only_at(row, u)]
        row.update(again_in_turns=[p for p, _, k in cards[1:] if k == "produced"],
                   lookup_turns=[p for p, _, k in cards if k == "lookup"], used_in_turns=used, n_uses=len(used),
                   first_use_turn=used[0] if used else None, stub_only_use_turns=stub_only,
                   used_after_stub=bool(stub_only))
        handles.append({k: row.get(k) for k in HANDLE_COLUMNS})

    # ------------------------------------------------------------------ run row and checks
    outcome = run.outcome or {}
    lab = label_view(label)
    unreported = [r for r in rows if r["http_status"] is not None and r["req_tokens_logged"] is None]
    if not unreported:
        tin_un, tout_un = 0, 0
    elif exact:
        tin_un = sum(r["req_tokens_exact"] or 0 for r in unreported)
        tout_un = sum(r["parse_error_raw_tokens"] or 0 for r in unreported)
    else:
        tin_un = tout_un = None
    tin, tout = outcome.get("tokens_in"), outcome.get("tokens_out")
    tin_exact = None if tin is None or tin_un is None else tin + tin_un
    tout_exact = None if tout is None or tout_un is None else tout + tout_un
    refused = sum(1 for e in events if e["is_error"])
    unserved = sum(1 for e in events if not e["served_name"])
    turn_recs = run.turns

    # refusals: the handles the corrective sentence names, and whether this turn's request showed
    # every one of them only in stubs (arms_plan.named_handles parses the sentence)
    from insure_eval import arms_plan  # evaluator side; imported here because it loads scipy

    by_handle = {hrow["handle"]: hrow for hrow in handles}
    for r in rows:
        refusals = [e for e in r["tool_events"] if e["is_error"]]
        for e in r["tool_events"]:
            e["named_handles"] = arms_plan.named_handles(e["error_sentence"] or "") if e["is_error"] else []
            e["named_stub_only"] = (all(i in by_handle and stub_only_at(by_handle[i], r["turn"]) for i in e["named_handles"])
                                    if e["named_handles"] else None)
        r["refusal_named_handles"] = " ".join(i for e in refusals for i in e["named_handles"]) or None
        named = [e["named_stub_only"] for e in refusals if e["named_stub_only"] is not None]
        r["refusal_named_stub_only"] = any(named) if named else None

    checks: dict[str, bool | None] = {c: None for c in CHECKS}
    checks["rows_eq_transcript_turns"] = len(rows) == len(turn_recs)
    checks["transcript_turns_eq_outcome"] = (len(turn_recs) == outcome.get("turns")) if run.outcome else None
    checks["io_records_eq_turns"] = (set(run.io) == set(turn_recs)) if run.io else None
    if run.io:
        diffs = _io_view_diffs(rows, step_of, io_view.run_summary(run, steps), tin_exact, tout_exact)
        checks["tokens_eq_io_view"] = not diffs
        notes.extend(diffs[:5])
        if run.outcome:
            checks["logged_sums_eq_outcome"] = (_sum(r["req_tokens_logged"] for r in rows) == tin
                                                and _sum(r["_logged_out"] for r in rows) == tout)
        if exact:
            checks["exact_eq_logged"] = not any(str(r["req_check"]).startswith("mismatch") for r in rows)
        hashes = [r["hash_ok"] for r in rows if r["hash_ok"] is not None]
        checks["request_hashes"] = all(hashes) if hashes else None
        last_turn = max(rows[-1]["turn"], 0) if rows else 0
        unjoined = [e for e in events if str(e["call_id"]) not in stub_turn and str(e["call_id"]) not in verbatim_turn
                    and e["turn"] != last_turn]
        notes.extend(card_diffs[:5])
        notes.extend(f"turn {e['turn']} call {e['call_id']} is in no later request" for e in unjoined[:5])
        checks["cards_verbatim"] = not card_diffs and not unjoined
        nudge_bad = []
        prev: dict[str, Any] | None = None
        for r in rows:
            if r["req_n_messages"] is not None and prev is not None:
                want = [prev["nudge_after"]] if prev["nudge_after"] else []
                if r["nudges_before"] != want:
                    nudge_bad.append(r["turn"])
            prev = r
        notes.extend(f"turn {t}: nudges in the request differ from the TurnRecord nudge of turn {t - 1}" for t in nudge_bad[:5])
        checks["nudges_match"] = not nudge_bad
        stub_bad = []
        for cid, text in stub_text.items():
            e = by_cid.get(cid)
            if e is None:
                continue
            visible = [o.get("id") for ev in run.tools.get(e["turn"], []) if str(ev.get("call_id")) == cid
                       for o in ((ev.get("envelope") or {}).get("out") or []) if o.get("visible", True) and o.get("id")]
            if stub_ids(text) != visible:
                stub_bad.append(cid)
        notes.extend(f"call {c}: the stub's ids differ from its visible outputs" for c in stub_bad[:5])
        checks["stub_ids_match"] = not stub_bad if stub_text else None
    if len(rows) != len(turn_recs):
        notes.append(f"{len(rows)} turn rows against {len(turn_recs)} TurnRecords")

    run_row: dict[str, Any] = {
        **ident, "attempts": run.attempts, "resume_state": resume_state(list(endings)) if endings is not None else None,
        "model": h.get("model"), "config_id": h.get("config_id"), "history_thinking": h.get("history_thinking") or "drop",
        "recover_parse_errors": bool(h.get("recover_parse_errors")), "context_policy": h.get("context_policy"),
        "recovery_hints": bool(h.get("recovery_hints")), "memory_version": h.get("memory_version"),
        "memory_items": len(h.get("memory_items") or []), "trial_seed": h.get("trial_seed"),
        **lab, "ended_by": outcome.get("ended_by"), "gave_up_reason": outcome.get("gave_up_reason"),
        "infra_error": outcome.get("infra_error") if run.outcome else "no outcome",
        "calls": outcome.get("calls"), "tool_events": len(events), "refused": refused, "unserved": unserved,
        "interface_errors": sum(1 for e in events if e["is_error"] or not e["served_name"]),
        "kind_mismatch": sum(1 for e in events if e["is_error"] and e["error_class"] == "kind_mismatch"),
        "kind_mismatch_stub_only": sum(1 for e in events if e["is_error"] and e["error_class"] == "kind_mismatch"
                                       and e["named_stub_only"]),
        "kind_mismatch_stub_only_arms_plan": arms_plan.plan_facts(Path(run_dir), {})["kind_mismatch_stub_only"]
        if h else None,
        "recovered_names": sum(1 for e in events if e["recovery_rule"]),
        "hinted": sum(1 for e in events if e["recovery_hint"]),
        "recovered_text_calls": sum(1 for e in events if e["recovered_text_call"]),
        "client_notes": sum(1 for e in events if e["client_note"]),
        "recovered_parse_errors": sum(1 for r in rows if r["recovered_parse_error"]),
        "turns_transcript": len(turn_recs), "turns_outcome": outcome.get("turns"), "trace_rows": len(rows),
        "io_records": len(run.io), "http500": sum(1 for r in rows if r["http_status"] == 500),
        "unrecovered_http500": sum(1 for r in rows if r["http_status"] == 500 and not r["recovered_parse_error"]),
        "capped_turns": sum(1 for r in rows if r["done_reason"] == "length"),
        # an answered reply that was not cut at the cap and holds no call and no text
        "empty_turns": sum(1 for r in rows if r["http_status"] == 200 and r["done_reason"] != "length"
                           and r["n_calls_sent"] == 0 and not r["content"] and not r["n_tool_events"]),
        "nudges": sum(1 for r in rows if r["nudge_after"]),
        "tokens_in": tin, "tokens_out": tout,
        "tokens_in_logged_sum": _sum(r["req_tokens_logged"] for r in rows),
        "tokens_out_logged_sum": _sum(r["_logged_out"] for r in rows),
        "tokens_in_unreported": tin_un, "tokens_out_unreported": tout_un,
        "tokens_in_exact": tin_exact, "tokens_out_exact": tout_exact,
        "req_tokens_exact_sum": _sum(r["req_tokens_exact"] for r in rows if r["http_status"] is not None),
        "reprocess_sum": _sum(r["req_reprocess"] for r in rows),
        **{f"out_{k}_sum": _sum(r[f"out_{k}"] for r in rows) for k in (*ht.OUTPUT_PARTS, "total_rendered", "unexplained")},
        "reasoning_chars": sum(r["reasoning_chars"] for r in rows),
        "turns_with_reasoning": sum(1 for r in rows if r["reasoning_chars"]),
        "cards_stubbed": len(stub_turn), "handles": len(handles), "wall_s": outcome.get("wall_s"),
    }
    # the per-run facts of the pre-registered analysis library, read from the same files
    from insure_eval import arms

    facts = arms.run_facts(Path(run_dir), label, exact_tokens=False)
    if facts is not None:
        arms_diffs = _arms_diffs(run_row, facts)
        checks["facts_eq_arms"] = not arms_diffs
        notes.extend(arms_diffs[:5])
    run_row.update({f"chk_{c}": v for c, v in checks.items()}, check_notes=notes)
    run_outcome = {"run_verified": lab["verified"], "run_payload_right": lab["payload_right"],
                   "run_ended_by": outcome.get("ended_by"), "run_calls": outcome.get("calls"),
                   "run_turns": outcome.get("turns"), "run_tokens_in": tin, "run_tokens_out": tout,
                   "run_tokens_in_exact": tin_exact, "run_tokens_out_exact": tout_exact}
    for r in rows:
        r.pop("_logged_out", None)
        r.update(run_outcome)
    return RunTrace(run_row, rows, handles, checks, notes)


#: Run-row field -> :func:`insure_eval.arms.run_facts` field, compared by the ``facts_eq_arms`` check.
ARMS_FACTS: dict[str, str] = {
    "verified": "verified", "payload_right": "payload_right", "calls": "calls", "refused": "refused",
    "unserved": "unserved", "interface_errors": "interface_errors", "http500": "http500",
    "unrecovered_http500": "unrecovered_http500", "tokens_in": "tokens_in", "tokens_out": "tokens_out",
    "ended_by": "ended_by", "trial": "trial", "track": "track", "capture": "level", "turns_transcript": "turns",
}


def _arms_diffs(run_row: Mapping[str, Any], facts: Mapping[str, Any]) -> list[str]:
    """Where the run row differs from the arms library's facts of the same run. The label fields are
    compared only for a labelled run whose label knows them: arms reads a missing label, and a blind
    label's unknown success (:func:`label_view` gives None), as not verified (review BL-1, 9 Nov
    2026: every labelled blind run failed this check, so the traces exited 1 on a blind batch). A
    count the outcome lacks is 0 there."""
    diffs: list[str] = []
    for mine, theirs in ARMS_FACTS.items():
        if mine in ("verified", "payload_right") and (not run_row.get("labelled") or run_row.get(mine) is None):
            continue
        a, b = run_row.get(mine), facts.get(theirs)
        if mine in ("calls", "tokens_in", "tokens_out") and a is None:
            a = 0
        if a != b:
            diffs.append(f"{mine} {a!r} != arms {theirs} {b!r}")
    return diffs


def _io_view_diffs(rows: Sequence[Mapping[str, Any]], step_of: Mapping[int, io_view.Step],
                   summary: Mapping[str, Any], tin_exact: int | None, tout_exact: int | None) -> list[str]:
    """Where this module's numbers differ from io_view's (the ``tokens_eq_io_view`` check)."""
    diffs: list[str] = []
    for r in rows:
        s = step_of.get(r["turn"])
        if s is None:
            diffs.append(f"turn {r['turn']}: not in io_view")
            continue
        if s.rendered != r["req_tokens_exact"]:
            diffs.append(f"turn {r['turn']}: request exact {r['req_tokens_exact']} != io_view {s.rendered}")
        if s.logged_prompt != r["req_tokens_logged"]:
            diffs.append(f"turn {r['turn']}: request logged {r['req_tokens_logged']} != io_view {s.logged_prompt}")
        if s.split is not None and any(s.split.get(k) != r[f"req_src_{k}"] for k in ht.PROMPT_SOURCES):
            diffs.append(f"turn {r['turn']}: request split differs from io_view")
        o = s.output
        for k in OUT_KEYS:
            if (o.get(k) if o else None) != r[f"out_{k}"]:
                diffs.append(f"turn {r['turn']}: out_{k} {r[f'out_{k}']} != io_view {o.get(k) if o else None}")
        if s.error_raw_tokens != r["parse_error_raw_tokens"]:
            diffs.append(f"turn {r['turn']}: raw-text tokens differ from io_view")
        if s.thinking != r["reasoning"] or s.content != r["content"]:
            diffs.append(f"turn {r['turn']}: reply text differs from io_view")
    if summary.get("tokens_in_exact") != tin_exact or summary.get("tokens_out_exact") != tout_exact:
        diffs.append(f"run exact tokens ({tin_exact}, {tout_exact}) != io_view "
                     f"({summary.get('tokens_in_exact')}, {summary.get('tokens_out_exact')})")
    return diffs


# ----------------------------------------------------------------------------- batches


@dataclass
class BatchTrace:
    """Every run of one batch folder."""

    arm: str
    batch_dir: Path
    runs: list[RunTrace]

    @property
    def run_rows(self) -> list[dict[str, Any]]:
        return [r.run for r in self.runs]

    @property
    def turn_rows(self) -> list[dict[str, Any]]:
        return [row for r in self.runs for row in r.turns]

    @property
    def handle_rows(self) -> list[dict[str, Any]]:
        return [row for r in self.runs for row in r.handles]

    def check_counts(self) -> dict[str, dict[str, int]]:
        """Per check: runs that passed, failed and where it did not apply."""
        out: dict[str, dict[str, int]] = {}
        for c in CHECKS:
            vals = [r.checks.get(c) for r in self.runs]
            out[c] = {"pass": sum(1 for v in vals if v is True), "fail": sum(1 for v in vals if v is False),
                      "n/a": sum(1 for v in vals if v is None)}
        return out


def trace_batch(batch_dir: str | Path, *, arm: str | None = None) -> BatchTrace:
    """The trace of every run folder (one holding a transcript) of a batch, in name order."""
    batch = Path(batch_dir)
    arm = arm or batch.name
    labels = batch_labels(batch)
    endings = result_endings(batch / "results.jsonl")
    traces: list[RunTrace] = []
    for rd in io_view.run_dirs(batch):
        label = labels.get(rd.name)
        header_case = None
        if not (label or {}).get("level"):
            seg = read_records(rd / "transcript.jsonl")
            header_case = next((r.get("case_id") for r in reversed(seg) if r.get("rec") == "header"), None)
        level = (label or {}).get("level") or case_level(batch, header_case)
        traces.append(trace_run(rd, arm=arm, label=label, level=level, endings=endings.get(rd.name)))
    return BatchTrace(arm, batch, traces)


# ----------------------------------------------------------------------------- writing


def csv_value(v: Any, limit: int = CSV_TEXT_LIMIT) -> Any:
    """A value as the CSV files hold it: None as empty, lists and objects as JSON, every text cut
    to ``limit`` characters."""
    if v is None:
        return ""
    if isinstance(v, (list, dict)):
        v = json.dumps(v, ensure_ascii=False)
    if isinstance(v, str):
        return v[:limit]
    return v


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write rows as JSON lines (every text in full); returns the number written."""
    n = 0
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str],
              limit: int = CSV_TEXT_LIMIT) -> int:
    """Write rows as CSV in ``columns`` order (keys outside it are appended), texts cut to ``limit``."""
    cols = list(columns)
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: csv_value(r.get(k), limit) for k in cols})
    return len(rows)


def module_sha256() -> str:
    """sha256 of this module's source (normalised line ends), recorded in the manifest."""
    text = Path(__file__).read_text(encoding="utf-8").replace("\r\n", "\n")
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_outputs(batches: Sequence[BatchTrace], out_dir: str | Path) -> dict[str, Any]:
    """Write every table (module docstring) under ``out_dir`` and return the manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = (("turns", TURN_COLUMNS, "turn_rows"), ("runs", RUN_COLUMNS, "run_rows"),
              ("handles", HANDLE_COLUMNS, "handle_rows"))
    manifest: dict[str, Any] = {"trace_version": TRACE_VERSION, "module_sha256": module_sha256(),
                                "csv_text_limit": CSV_TEXT_LIMIT, "attempt": "last", "batches": {}, "files": []}
    combined: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in tables}
    for b in batches:
        entry: dict[str, Any] = {"batch_dir": str(b.batch_dir.resolve()), "runs": len(b.runs)}
        for name, cols, attr in tables:
            rows = getattr(b, attr)
            write_jsonl(out / f"{b.arm}.{name}.jsonl", rows)
            write_csv(out / f"{b.arm}.{name}.csv", rows, cols)
            manifest["files"] += [f"{b.arm}.{name}.jsonl", f"{b.arm}.{name}.csv"]
            entry[f"{name[:-1]}_rows"] = len(rows)
            combined[name].extend(rows)
        entry["transcript_turns"] = sum(r.run["turns_transcript"] for r in b.runs)
        entry["io_records"] = sum(r.run["io_records"] for r in b.runs)
        entry["kind_mismatch_stub_only"] = {
            "trace": sum(r.run["kind_mismatch_stub_only"] or 0 for r in b.runs),
            "arms_plan": sum(r.run["kind_mismatch_stub_only_arms_plan"] or 0 for r in b.runs)}
        entry["sums"] = {k: sum(int(r.run.get(k) or 0) for r in b.runs) for k in BATCH_SUMS}
        entry["sums"]["stub_only_handles"] = sum(1 for h in b.handle_rows if h["used_after_stub"])
        entry["checks"] = b.check_counts()
        entry["failed"] = {r.run["run_id"]: {"checks": [c for c, v in r.checks.items() if v is False], "notes": r.notes}
                           for r in b.runs if any(v is False for v in r.checks.values())}
        manifest["batches"][b.arm] = entry
    for name, cols, _ in tables:
        write_csv(out / f"all.{name}.csv", combined[name], cols)
        manifest["files"].append(f"all.{name}.csv")
    manifest["totals"] = {"runs": len(combined["runs"]), "turn_rows": len(combined["turns"]),
                          "handle_rows": len(combined["handles"]),
                          "transcript_turns": sum(e["transcript_turns"] for e in manifest["batches"].values()),
                          "runs_failing_a_check": sum(len(e["failed"]) for e in manifest["batches"].values())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["files"].append("manifest.json")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m insure_eval.traces", description=__doc__.split("\n\n")[0])
    ap.add_argument("batch_dirs", nargs="+", help="batch folders (run folders with transcript.jsonl and model_io.jsonl.gz)")
    ap.add_argument("--out", required=True, help="output folder for the tables and manifest.json")
    ap.add_argument("--arm", nargs="+", help="arm names, one per batch folder (default: the folder names)")
    a = ap.parse_args(argv)
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    dirs = [Path(d) for d in a.batch_dirs]
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:
        print(f"not a folder: {', '.join(missing)}", file=sys.stderr)
        return 2
    arms = list(a.arm) if a.arm else [d.name for d in dirs]
    if len(arms) != len(dirs):
        print(f"--arm gives {len(arms)} names for {len(dirs)} batch folders", file=sys.stderr)
        return 2
    if len(set(arms)) != len(arms):
        print(f"two batch folders share an arm name ({arms}); name them with --arm", file=sys.stderr)
        return 2
    batches = [trace_batch(d, arm=arm) for d, arm in zip(dirs, arms)]
    manifest = write_outputs(batches, a.out)
    for arm, e in manifest["batches"].items():
        failed = {c: v["fail"] for c, v in e["checks"].items() if v["fail"]}
        km = e["kind_mismatch_stub_only"]
        print(f"{arm}: {e['runs']} runs, {e['turn_rows']} turn rows (transcript turns {e['transcript_turns']}, "
              f"model I/O records {e['io_records']}), {e['handle_rows']} handle rows; "
              f"checks {'all pass' if not failed else 'FAILED ' + json.dumps(failed)}; "
              f"kind_mismatch stub-only {km['trace']} (arms_plan {km['arms_plan']})")
    t = manifest["totals"]
    print(f"total: {t['runs']} runs, {t['turn_rows']} turn rows, {t['handle_rows']} handle rows; "
          f"runs failing a check: {t['runs_failing_a_check']}; wrote {len(manifest['files'])} files to {a.out}")
    return 1 if t["runs_failing_a_check"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
