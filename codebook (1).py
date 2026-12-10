"""Error codebook (v0 and v1) and the rule-based turn labeller for tool-choice errors (Week 12, 9 Nov
2026; codebook v1 rules, Week 13).

Usage::

    python -m insure_eval.codebook <traces_dir> --out <labels_dir> [--codebook-out <codebook.json>]
                                   [--rules v0|v1] [--seed N] [--events 100] [--reading 30]
                                   [--sample-key <sample100_key.jsonl>] [--labeller2 <labeller2.jsonl>
                                   [--resolutions <json>]] [--ablation]

**Rules v1** (the default since Week 13; ``--rules v0`` reproduces the Week 12 labels of
``runs/traces-9nov/labels`` record for record). v1 is codebook v1
(``runs/traces-9nov/codebook/codebook_v1.json``: the agreement stage's proposals P1 to P12, the two
new types F-RESTART-STAGE and F-IGNORED-CORRECTION, the severity-first primary) plus the review
fixes F1 (an abandoned lineage is judged at the time of the restart: a later identical re-run that
returns the same ids does not rescue it), F5 (a verbatim refusal sentence that names a handle with
its role shows it; a value-only peek card does not show its identity) and F6 (a scalar peek's
``count`` is dropped when calls are compared). Each change is one feature of :data:`V1_FEATURES`;
``--ablation`` reports v0 with each feature alone, so every count change can be traced to a rule.
With ``--sample-key`` the double-labelling events of an earlier sample (same event ids) are
re-labelled instead of drawing a new sample, and with ``--labeller2`` their agreement with the
second labeller is measured again (``agreement_<rules>.json``).

Why: the trace tables (:mod:`insure_eval.traces`) put every turn of a mode-M run on one row, but a
row says what happened, not what went wrong. Week 12 needs a closed vocabulary of the ways a turn's
tool choice fails, a rule for each that a script can apply to all 2,078 logged turns, and a sample
of error events that two people can label by hand to measure how far the rules can be trusted.

This module holds:

``CODEBOOK_V0`` and ``CODEBOOK``
    The error types of codebook v0 and v1 as data: id, group, name, definition, decision rule (the
    observable signals), what is not this type, the likely cause class (one of
    :data:`CAUSE_CLASSES`), severity, and whether the type counts as an error. v0 was drafted
    from 30 runs drawn by :func:`reading_sample` and refined against every turn the rules flag;
    v1 is v0 with the merged proposals (:data:`V1_TYPE_EDITS`, :data:`V1_NEW_TYPES`, the tables
    insure_eval.fixplan wrote codebook_v1.json from) and the review notes of :data:`V1_RULE_NOTES`.
    The emsec 0.3.1 facts the rules need (tool parameters, defaults, the ladder's stage order, what
    each handle parameter takes) are the constants below; they come from the tools block and
    system prompt of the logged request bodies and the pack's procedure.

:func:`label_turns`
    The rule-based labeller. It takes trace turn rows (any number of runs, any order), rebuilds
    each run's handle index from the rows alone (the cards, the produced ids, the turn each card
    became a keep3 stub, the ``handles`` lookups), and returns one record per turn with every
    code that fired (multi-label) and the evidence that fired it.

:func:`reading_sample`, :func:`select_error_events`, :func:`event_packet`
    The 30-run reading sample (stratified by arm and capture) and the 100-event double-labelling
    sample (stratified by arm and by the rule's primary code), each with a fixed seed; a packet
    holds what a person needs to label one event and never the rule's labels.

Outputs of the CLI (``--out``): ``labels.jsonl`` (one record per turn, evidence included),
``labels.csv`` (one row per turn, codes joined), ``counts.json`` and ``counts.csv`` (per arm and
code: turns, per run and per 100 runs; error events; the codes that dominate each arm, also
without the captures no run of the arm solved), ``sample100.jsonl`` (the blind packets),
``sample100_key.jsonl`` (the rule labels, evidence, stratum and weight of each event),
``reading_sample30.json``, ``reconcile.json`` (the labels against the trace run table: refused
calls, unserved names, HTTP 500, capped and empty turns, text calls) and ``manifest.json``. With
``--codebook-out`` it also writes the codebook as JSON, with two example turn ids per type and
the fire counts; with ``--turn1-batches`` it compares the turn-1 requests of paired batches
(``turn1_draws.json``). Exit 0 when the labels reconcile with the run table and the rebuilt handle
index equals the trace's handle table, 1 otherwise, 2 when the command cannot run.

Truth wall: the labeller reads trace rows, whose label columns are outcome fields only (verified,
payload right, ended by); no truth or answer field is read. Evaluator side; nothing in the
solving path imports this module. Standard library only.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

#: Version of the codebook (and of the label record layout) the labeller applies by default.
CODEBOOK_VERSION = "v1"
#: The rule sets: v0 reproduces the Week 12 labels exactly; v1 applies every feature of :data:`V1_FEATURES`.
RULE_VERSIONS: tuple[str, ...] = ("v0", "v1")
#: What v1 changes in v0's rules, one feature per proposal (codebook v1) or review fix. P3 (repeat
#: precedence) states what v0 already did, so it is no feature.
V1_FEATURES: dict[str, str] = {
    "F1": "F-ABANDON is judged at the time of the restart: only a use between the abandoned call and the restart "
          "counts (v0 counted any later use, so a later identical re-run, which returns the same ids, rescued it); "
          "a call identical to any earlier accepted pack call is a re-display, not a restart, and a refused call "
          "is no restart (reviews A1 and A8)",
    "F6": "a scalar peek's count is dropped when calls are compared (it does not change the card)",
    "P1": "shown: a verbatim card gives the handle's identity (producing, describe or list card, or a refusal sentence "
          "that names it with its role, review F5); a value-only peek card shows the value, not the identity",
    "P2": "use: an output counts as used only when an accepted call consumes it in a parameter of its own kind",
    "P4": "server-unreported: every handle argument is checked against the parameter's producing tool and output name",
    "P5": "H-STALE is a lineage check: two calls of one tool in the arguments' ancestry (submit_answer included)",
    "P6": "H-STALE evidence from_refusal_list: the stale handle was the first of several a refusal listed",
    "P7": "F-RESTART-STAGE: a waveform re-run with another variant or L after a status-1 waveform card",
    "P8": "F-IGNORED-CORRECTION: the calls after a refusal that named the fix, or after a hinted card, do not apply it",
    "P9": "primary_by_severity: the most severe error code (outcome > blocking > wasted > minor)",
    "P10": "list_truncated: a repeated or stub-time handles list after a cut list card (cause interface/naming)",
    "P11": "F-INTENT-MISMATCH evidence: the outcome of the mismatched call; turn flag lookup_op_mismatch",
    "P12": "E-BUDGET by calls left at or below the reserve, not by the nudge text",
}
#: Seed of both samples (the date the codebook was drafted).
DEFAULT_SEED = 20261109
#: The cause classes a type is assigned to.
CAUSE_CLASSES: tuple[str, ...] = ("interface/naming", "context/stub", "reasoning/misreading",
                                  "sampling/runtime", "capability limit")
#: Severity of a type: the call or reply failed, it ran but was wasted, it was harmless, it hurt the
#: answer, or it is a cost and not an error.
SEVERITIES: tuple[str, ...] = ("blocking", "wasted", "minor", "outcome", "cost")
#: The arms of the logged batches, in report order (other arm names sort after them).
ARM_ORDER: tuple[str, ...] = ("M-drop", "M-keep", "M-named", "ON-B", "ON-A-expl", "SHAM-B", "SHAM-A-expl")

# ----------------------------------------------------------------------------- emsec 0.3.1 facts

#: Parameters of each served tool (emsec 0.3.1 lock, the tools block of every logged request).
TOOL_PARAMS: dict[str, tuple[str, ...]] = {
    "handles": ("op", "id", "start", "count"),
    "submit_answer": ("answer", "alternatives", "reading", "confirm"),
    "give_up": ("reason",),
    "emsec_profile": ("x", "fs_hz"),
    "emsec_invert_carrier": ("x", "level", "fs_hz"),
    "emsec_invert_timing": ("v", "lines", "variant", "waveform"),
    "emsec_invert_waveform": ("v", "L", "variant", "waveform"),
    "emsec_classify_payload": ("bits",),
    "emsec_invert_framing": ("bits", "soft", "route", "amp", "edge", "ambiguous"),
    "emsec_invert_payload": ("stream", "stream_alt", "route", "carrier_kind", "n_frames", "ambiguous", "edge"),
    "emsec_score": ("block",),
}
#: Schema defaults: an argument equal to its default is dropped when calls are compared.
DEFAULTS: dict[str, Any] = {"level": "auto", "variant": "auto", "fs_hz": 25000000}
#: The ladder's order (system prompt steps 1 to 8); a call at stage <= an unconsumed earlier
#: stage restarts the pipeline.
STAGES: dict[str, int] = {"emsec_profile": 0, "emsec_invert_carrier": 1, "emsec_invert_timing": 2,
                          "emsec_invert_waveform": 3, "emsec_classify_payload": 4, "emsec_invert_framing": 5,
                          "emsec_invert_payload": 6, "emsec_score": 7}
#: The ops of the ``handles`` tool; a name that is one of them (or ``functions.<op>``) is a lookup word.
LOOKUP_OPS: tuple[str, ...] = ("describe", "list", "peek", "release")
#: The harness's last-calls warning (a nudge before the turn).
SUBMIT_NOW = "submit now:"
#: The budget reserve: the client adds the warning once the latest card shows calls left at or
#: below it (the emsec spec's budget: 40 calls, reserve 6; P12).
RESERVE = 6
#: What each handle parameter takes: (tool, parameter) -> the (producing tool, output name) pairs
#: the procedure feeds it (emsec 0.3.1 ``procedures/emsec_recover.json``, the same table as
#: :meth:`insure_eval.faithfulness.Pack.right_handles`; a test checks they agree). P2 and P4 use it.
PARAM_SOURCES: dict[tuple[str, str], frozenset[tuple[str, str]]] = {
    ("emsec_profile", "x"): frozenset({("input", "input")}),
    ("emsec_invert_carrier", "x"): frozenset({("input", "input")}),
    ("emsec_invert_timing", "v"): frozenset({("emsec_invert_carrier", "level")}),
    ("emsec_invert_timing", "lines"): frozenset({("emsec_invert_carrier", "lines")}),
    ("emsec_invert_timing", "waveform"): frozenset({("emsec_invert_carrier", "waveform")}),
    ("emsec_invert_waveform", "v"): frozenset({("emsec_invert_carrier", "level")}),
    ("emsec_invert_waveform", "L"): frozenset({("emsec_invert_timing", "L"), ("emsec_invert_timing", "runner_up")}),
    ("emsec_invert_waveform", "waveform"): frozenset({("emsec_invert_carrier", "waveform")}),
    ("emsec_classify_payload", "bits"): frozenset({("emsec_invert_waveform", "bits")}),
    ("emsec_invert_framing", "bits"): frozenset({("emsec_invert_waveform", "bits")}),
    ("emsec_invert_framing", "soft"): frozenset({("emsec_invert_waveform", "soft")}),
    ("emsec_invert_framing", "route"): frozenset({("emsec_classify_payload", "route")}),
    ("emsec_invert_framing", "amp"): frozenset({("emsec_invert_waveform", "amp")}),
    ("emsec_invert_framing", "edge"): frozenset({("emsec_invert_waveform", "edge")}),
    ("emsec_invert_framing", "ambiguous"): frozenset({("emsec_invert_waveform", "ambiguous")}),
    ("emsec_invert_payload", "stream"): frozenset({("emsec_invert_framing", "bytes")}),
    ("emsec_invert_payload", "stream_alt"): frozenset({("emsec_invert_framing", "bytes_alt")}),
    ("emsec_invert_payload", "route"): frozenset({("emsec_classify_payload", "route")}),
    ("emsec_invert_payload", "carrier_kind"): frozenset({("emsec_invert_carrier", "carrier_kind")}),
    ("emsec_invert_payload", "n_frames"): frozenset({("emsec_invert_framing", "n_frames")}),
    ("emsec_invert_payload", "ambiguous"): frozenset({("emsec_invert_framing", "ambiguous")}),
    ("emsec_invert_payload", "edge"): frozenset({("emsec_invert_waveform", "edge")}),
    ("emsec_score", "block"): frozenset({("emsec_invert_payload", "payload"), ("emsec_invert_payload", "payload_alt")}),
    ("submit_answer", "answer"): frozenset({("emsec_invert_payload", "payload"), ("emsec_invert_payload", "payload_alt")}),
    ("submit_answer", "alternatives"): frozenset({("emsec_invert_payload", "payload"),
                                                  ("emsec_invert_payload", "payload_alt")}),
}

HANDLE_ID = re.compile(r"^[AST]\d+$")
_SEG = re.compile(r"^([AST]\d+) = (?:(\w+)\((.*)\)\.|\.\.\.)(\w+)(?: = (.*))?$")
_CALLED_AS = re.compile(r"^(?:isError: )?\(called as [^)]*\)\s*")
_LIST_ENTRY = re.compile(r"(?:live: |; )([AST]\d+) ")
_DESCRIBE_HEAD = re.compile(r"^([AST]\d+) = ")
_PASS = re.compile(r"(?:pass|submit)(?: one of)? ((?:[AST]\d+ \([^)]*\)(?:, )?)+)")
_PASS_ITEM = re.compile(r"([AST]\d+) \((\w+)(?: = [^)]*)?\)")
_IS_NAME = re.compile(r"([AST]\d+) is (\w+)(?: from (\w+))?\.?\s*$")
_NEEDS = re.compile(r"^(\w+) needs the [\w-]+ handle from (\w+)")
_EXPECTS = re.compile(r"^(\w+) expects emsec\.(\w+) for (\w+); you hold emsec\.(\w+) \(([AST]\d+)\); (\w+) produce")
_NO_PARAM = re.compile(r"has no parameter (\S+?);")
_BOTH = re.compile(r"got both (\w+) and (\w+)")
_GARBLE = re.compile(r"[?…¨]")
_LOOKUP_INTENT = re.compile(r"(?:let'?s|we(?:'ll| will| should| need to| can)|need to|to)\s+(?:re-?)?"
                            r"(?:inspect|describe|peek|list|check)\b[^.!?\n]*[.!?]?\s*$", re.IGNORECASE)
#: The handles a refusal sentence names with their role (P1): ``pass S9 (carrier_kind = 1)``,
#: ``S12 is status``, ``you hold emsec.bytes_alt (A34)``, ``A33, A41 are emsec.bytes``.
_ROLE_PAREN = re.compile(r"([AST]\d+) \((\w+)(?: = ([^)]*))?\)")
_ROLE_IS = re.compile(r"(?<![\w\"])([AST]\d+) is (?:emsec\.)?(\w+)")
_ROLE_HOLD = re.compile(r"emsec\.(\w+) \(([AST]\d+)\)")
_ROLE_ARE = re.compile(r"((?:[AST]\d+, )*[AST]\d+) are emsec\.(\w+)")
#: A handles list card cut at the card limit (P10).
_LIST_CUT = re.compile(r"\(\+\d+ (?:more|older)")
_HINT_CARD = re.compile(r"^\(called as [^:)]*: ")
#: The Week 13 card forms (9 Nov 2026), read only where their own text marks them, so every card
#: of the default layout parses exactly as before:
#:
#: * ``host.card_layout: name_first`` (fix W13-4): a multi-output card writes the call once, then
#:   each output name before its id (``invert_framing(A21, A20): bytes A33 u8[461] eager | bytes_alt
#:   A34 u8[461] eager | phase S35 = 9``). A default card never starts with a call expression.
#: * ``host.list_newest_first`` (fix W13-3): ``live, newest first: invert_framing(A21, A20): A33
#:   bytes u8[461] eager, A34 bytes_alt ...; S28 classify_payload(A21).route = 1; ...``. An entry
#:   starts after a ``: ``, a ``, `` inside a call's group or a ``; ``; an id inside a call's
#:   arguments is followed by ``,`` or ``)``, never by a space.
#: * the name-first unknown-handle sentence: ``... the newest handles are bytes A33, bytes_alt A34
#:   from emsec_invert_framing; ...``.
_NAME_FIRST_HEAD = re.compile(r"^\w+\([^()]*\): (?=\w+ [AST]\d+(?: |$))")
_NAME_FIRST_SEG = re.compile(r"^(\w+) ([AST]\d+)(?: = (.*)| .*)?$")
_NEWEST_FIRST_HEAD = "live, newest first"
_NEWEST_ENTRY = re.compile(r"(?:: |, |; )([AST]\d+) ")
_NEWEST_NAMED = re.compile(r"the newest handles are (.+?) from (\w+)")
_NAME_ID = re.compile(r"(\w+) ([AST]\d+)")


# ----------------------------------------------------------------------------- the codebook


@dataclass(frozen=True)
class CodeType:
    """One error type of the codebook."""

    id: str
    group: str
    name: str
    definition: str
    decision_rule: str
    not_this: str
    cause: str
    severity: str
    error: bool = True


#: Codebook v0 (Week 12), as the v0 rules apply it.
CODEBOOK_V0: tuple[CodeType, ...] = (
    # -- the reply carried no usable call -------------------------------------------------------
    CodeType("R-PARSE500", "reply", "HTTP-500 parse error",
             "Ollama could not parse the reply's tool call and answered HTTP 500 (error parsing tool call); "
             "the raw text it quotes is reasoning run into the call's JSON.",
             "http_status == 500 and the error body quotes the raw output (parse_error_raw is not null). "
             "Evidence: whether the client recovered the call (recovered_parse_error).",
             "Not a 200 reply with no call (R-EMPTY, R-NO-CALL) and not a connection failure (no HTTP status).",
             "sampling/runtime", "blocking"),
    CodeType("R-EMPTY", "reply", "Empty reply",
             "HTTP 200 and the model sampled tokens, but Ollama returned no reasoning, no content and no "
             "call: the call header was garbled and swallowed.",
             "http_status == 200, no tool event, done_reason == 'stop', reasoning and content empty "
             "(out_unexplained > 0 when exact counts exist).",
             "Not a reply cut at the cap (R-CAP), not a reply with reasoning and no call (R-NO-CALL).",
             "sampling/runtime", "blocking"),
    CodeType("R-NO-CALL", "reply", "Reasoning without a call",
             "The reply has reasoning but no call: the reasoning stopped before a call, or the call was "
             "written inside the reasoning channel ('commentary to=functions.X ...').",
             "http_status == 200, no tool event, done_reason == 'stop', reasoning not empty. Evidence: "
             "'call_in_reasoning' when the reasoning contains 'to=functions.'.",
             "Not R-EMPTY (nothing returned), not R-CAP (cut at the token cap), not R-TEXT-CALL (the call "
             "was found in the visible content and ran).",
             "sampling/runtime", "blocking"),
    CodeType("R-CAP", "reply", "Reply cut at the token cap",
             "The reply reached num_predict (2,048 tokens) inside the reasoning and carried no call; at "
             "turn 1 it is an over-long plan of the whole ladder.",
             "done_reason == 'length' and no tool event. Evidence: turn, out_thinking.",
             "Not R-NO-CALL (the reasoning ended by itself); a capped reply whose call still ran is not "
             "coded.",
             "sampling/runtime", "blocking"),
    CodeType("R-TEXT-CALL", "reply", "Call written as text",
             "The model wrote the call's JSON in its visible content instead of a tool call; the client "
             "recovered it and ran it.",
             "recovered_text_calls > 0 on the turn (the call ran). Evidence: the content.",
             "Not R-PARSE500 (an HTTP error) and not a call whose name was garbled (N-GARBLED).",
             "sampling/runtime", "minor"),
    # -- the tool name ---------------------------------------------------------------------------
    CodeType("N-GARBLED", "name", "Garbled tool name",
             "The call's name is not a served tool and not a lookup word: a cut or corrupted name "
             "('emit?', 'ems...?', '...????').",
             "served_name is false and the recovery rule is not handles_name. Evidence: the name sent, "
             "the recovery rule (unique_params ran the intended tool, lookup_args ran handles, none ran "
             "nothing) and the tool that ran.",
             "Not a lookup word (N-LOOKUP-WORD), not a served name used for the wrong tool (N-WRONG-TOOL).",
             "sampling/runtime", "minor"),
    CodeType("N-LOOKUP-WORD", "name", "Lookup word as tool name",
             "A handles op used as a tool name: describe, list, peek, functions.describe, "
             "functions.list, functions.peek.",
             "served_name is false and recovery_rule == 'handles_name' (the server ran it as handles).",
             "Not a lookup sent under a pack tool's name (N-LOOKUP-MISROUTED), not a garbled name.",
             "interface/naming", "minor"),
    CodeType("N-LOOKUP-MISROUTED", "name", "Lookup sent under a pack tool's name",
             "A lookup (op and id arguments) sent under the name of a served pack tool, usually the tool "
             "that produced the handle (emsec_invert_carrier {op: describe, id: S9}).",
             "served_name is true, the tool that ran is handles and the name sent is not handles "
             "(recovery_rule == 'lookup_args').",
             "Not a lookup word (N-LOOKUP-WORD) and not a garbled name with lookup arguments (N-GARBLED).",
             "interface/naming", "minor"),
    CodeType("N-WRONG-TOOL", "name", "Wrong tool",
             "A served tool name with the arguments of another tool (emsec_score called with "
             "v, lines, variant, waveform): the call meant another step.",
             "Refused with 'has no parameter X', and every argument key is a parameter of one other "
             "served tool but not every key is a parameter of the tool called. Evidence: the tools the "
             "keys fit.",
             "Not a wrong parameter name on the right tool (A-PARAM-NAME), not a garbled name.",
             "sampling/runtime", "blocking"),
    # -- the arguments ---------------------------------------------------------------------------
    CodeType("A-PARAM-NAME", "argument", "Wrong parameter name or extra key",
             "A well-formed parameter the tool does not take (payload, payload_alt, bits for "
             "emsec_score) or two keys for one parameter (bytes and stream).",
             "Refused (schema) with 'has no parameter X' or 'got both X and Y', the keys are not garbled "
             "and do not all fit another tool.",
             "Not N-WRONG-TOOL (the keys fit another tool), not A-GARBLED-ARGS ('?' in a key or value).",
             "interface/naming", "blocking"),
    CodeType("A-GARBLED-ARGS", "argument", "Garbled arguments",
             "The arguments carry a corrupted key or value ('output': '?', 'i': '?'): reasoning leaked "
             "into the call's JSON.",
             "Refused (schema) and a key or a string value contains '?' or an ellipsis character.",
             "Not A-PARAM-NAME (a clean but wrong name).",
             "sampling/runtime", "blocking"),
    CodeType("A-TYPED-NUMBER", "argument", "Typed number instead of a handle",
             "A number (or a numeric string) where the parameter takes a handle id ('waveform': '0').",
             "Refused (kind_mismatch) with '..., not a number', or the value passed is not a handle id.",
             "Not a number where the schema allows one (fs_hz takes a number; never coded).",
             "reasoning/misreading", "blocking"),
    CodeType("A-ENUM-INVALID", "argument", "Enum value not in the list",
             "A variant or level the tool does not list (sweep_downstream, a timing variant, sent to "
             "emsec_invert_waveform).",
             "Refused (schema) with '<param> takes one of ...'.",
             "Not A-VARIANT-INAPPLICABLE (a listed value the capture does not support).",
             "reasoning/misreading", "blocking"),
    CodeType("A-VARIANT-INAPPLICABLE", "argument", "Method that does not apply to this capture",
             "A listed level method or variant the tool refuses for this capture (real_part on a "
             "suppressed carrier; edge on a capture with no edge period).",
             "Refused (range) with 'does not apply' or 'no edge bit period'.",
             "Not A-ENUM-INVALID (unlisted value), not A-NO-RESULT (valid inputs, no result).",
             "interface/naming", "blocking"),
    CodeType("A-NO-RESULT", "argument", "Tool found no result on this input",
             "The tool ran on valid inputs and found nothing (no usable bit period), usually on a level "
             "signal from an unsuitable upstream method.",
             "Refused (range) with any other sentence ('no usable L_samples_per_bit').",
             "Not A-VARIANT-INAPPLICABLE (the method itself was refused).",
             "capability limit", "blocking"),
    # -- the handles passed ----------------------------------------------------------------------
    CodeType("H-SIBLING-STUB", "handle", "Sibling output, right handle only in a stub",
             "Another output of the right producing tool (status S12 or f_hz S10 for carrier_kind S9), "
             "while the request showed the right handle only inside keep3 stubs.",
             "Refused (kind_mismatch); the passed handle and the handle the sentence names come from the "
             "same tool; every named right handle was shown only in stubs at this turn. Evidence: passed "
             "and right handles with output names, the context policy (keep3_named stubs show names).",
             "Not H-SIBLING-CARD (the right card was verbatim), not H-ALT-SWAP (x and x_alt), not "
             "H-HOMONYM (same name, other tool).",
             "context/stub", "blocking"),
    CodeType("H-SIBLING-CARD", "handle", "Sibling output, right handle visible",
             "Another output of the right producing tool while the right handle's card was still "
             "verbatim in the request (off-by-one reading, A7 level passed as waveform).",
             "As H-SIBLING-STUB, but at least one named right handle was in a verbatim card.",
             "Not H-SIBLING-STUB.",
             "reasoning/misreading", "blocking"),
    CodeType("H-ALT-SWAP", "handle", "Primary and alternative swapped",
             "bytes_alt passed as stream (or payload_alt as answer, or the two swapped): the names "
             "differ only by the _alt suffix.",
             "Refused (kind_mismatch) and the passed handle's output name and the required name differ "
             "only by '_alt'; or an accepted submit_answer whose answer is an '_alt' output (the prompt: "
             "submit the payload, with payload_alt as an alternative).",
             "Not H-SIBLING-* (other names).",
             "reasoning/misreading", "blocking"),
    CodeType("H-HOMONYM", "handle", "Same output name from the wrong tool",
             "An output with the required name but from another tool: ambiguous from "
             "emsec_invert_waveform where emsec_invert_framing's ambiguous is needed.",
             "Refused (kind_mismatch), the passed handle's output name equals the required name, the "
             "producing tools differ.",
             "Not H-OTHER-TOOL (different name).",
             "interface/naming", "blocking"),
    CodeType("H-OTHER-TOOL", "handle", "Output of another tool",
             "A handle of another tool with another name: bytes as the score block or the answer, "
             "n_frames from framing as amp.",
             "Refused (kind_mismatch), the passed handle comes from another tool than the required one "
             "and its output name differs.",
             "Not H-HOMONYM, not H-SIBLING-*.",
             "reasoning/misreading", "blocking"),
    CodeType("H-NONEXISTENT", "handle", "Handle that does not exist",
             "An id never produced in the run: a wrong prefix (S141 for A141) or a miscounted id (A35).",
             "Refused with 'does not exist in this run' (unknown_handle or kind_mismatch); or any "
             "argument that is a handle id no earlier call produced and that is not an input (the server "
             "reports one problem per refusal, so a second bad id is found here; evidence "
             "server_reported false).",
             "Not a stale or sibling handle (those exist).",
             "reasoning/misreading", "blocking"),
    CodeType("H-STALE", "handle", "Mixed lineage (stale handle)",
             "The arguments take outputs of two different calls of the same tool, so one of them is "
             "stale (amp of the latest waveform call with ambiguous of an earlier one).",
             "Among the arguments, handles produced by at least two different calls of one tool. "
             "Accepted calls are coded too: the server cannot see the mix.",
             "Not a deliberate branch (runner_up of the same timing call is one call).",
             "context/stub", "wasted"),
    # -- lookups ---------------------------------------------------------------------------------
    CodeType("L-VISIBLE", "lookup", "Unnecessary lookup",
             "A handles describe of a handle whose card was still verbatim in the request (or an input), "
             "a peek of a scalar whose value a verbatim card prints, or a list when no card was a stub.",
             "The tool that ran is handles; op describe (any id) or peek (an S# id) and the id's producing "
             "or lookup card was verbatim at this turn or the id is an input; op list with req_stubs == 0.",
             "Not L-STUB (only a stub showed it). Not a peek of an array or table: no card prints their "
             "elements, so the peek shows something new.",
             "reasoning/misreading", "wasted"),
    CodeType("L-STUB", "lookup", "Lookup of a handle shown only in stubs (cost)",
             "A lookup of a handle whose every card had become a keep3 stub, or a list while stubs "
             "exist: the recovery the stub asks for. A cost, not an error.",
             "The tool that ran is handles and the target was shown only in stubs (list: req_stubs > 0).",
             "Not L-VISIBLE.",
             "context/stub", "cost", error=False),
    # -- control flow ----------------------------------------------------------------------------
    CodeType("F-REPEAT-VISIBLE", "flow", "Loop: repeat of a visible call",
             "The same tool with the same arguments (defaults dropped) as an earlier call whose card was "
             "still verbatim in the request: no new information.",
             "(tool that ran, normalised arguments) equals an earlier call's, and that call's card was "
             "verbatim at this turn.",
             "Not F-REPEAT-STUBBED (the earlier card was a stub). A different variant is not a repeat.",
             "reasoning/misreading", "wasted"),
    CodeType("F-REPEAT-STUBBED", "flow", "Repeat of a call whose card is a stub",
             "An identical call to one whose card had become a stub: re-running a step to see its card "
             "again, or forgetting it was done.",
             "As F-REPEAT-VISIBLE, but every earlier identical call's card was a stub at this turn.",
             "Not F-REPEAT-VISIBLE.",
             "context/stub", "wasted"),
    CodeType("F-SAME-REFUSAL", "flow", "Ignored correction",
             "A refused call that draws the same corrective sentence as an earlier refusal of the same "
             "tool, with changed arguments: the correction was not applied.",
             "Refused, and an earlier refusal in the run has the same tool, error class and sentence; "
             "the arguments differ.",
             "Not an identical repeat (F-REPEAT-*).",
             "reasoning/misreading", "blocking"),
    CodeType("F-ABANDON", "flow", "Abandoned lineage",
             "The previous pipeline step's outputs are never used: the model restarts an earlier or the "
             "same step (a new variant) before emsec_invert_payload has checked the lineage, against "
             "'If payload has verified = 0, try another variant'.",
             "The most recent accepted pack call before this turn is a stage 1-5 step (carrier .. "
             "framing), none of its outputs is passed by any later call in the run, and this call is a "
             "pack call at the same or an earlier stage.",
             "Not exploration after emsec_invert_payload reported verified = 0 (the previous call is "
             "stage 6 or 7).",
             "reasoning/misreading", "wasted"),
    CodeType("F-INTENT-MISMATCH", "flow", "Reasoning says lookup, call does a step",
             "The reasoning ends by announcing a lookup ('Let's inspect S98.') but the call sent is a "
             "pack step, not a handles lookup.",
             "The last sentence of the reasoning matches a lookup intent (inspect, describe, peek, list, "
             "check) and the tool that ran is a pack tool.",
             "Not a lookup sent under a pack tool's name (that ran as handles: N-LOOKUP-MISROUTED).",
             "sampling/runtime", "wasted"),
    # -- submit ----------------------------------------------------------------------------------
    CodeType("S-UNVERIFIED", "submit", "Premature submit of an unverified answer",
             "submit_answer of a payload whose verified output is 0, or of a handle the server refused "
             "as unverified.",
             "error_class == 'unverified' on submit_answer, or an accepted submit whose answer's "
             "emsec_invert_payload call reported verified = 0.",
             "Not a submit of a non-payload handle (H-OTHER-TOOL).",
             "reasoning/misreading", "outcome"),
    CodeType("S-CONFIRM-UNVERIFIED", "submit", "Confirm of an unverified answer",
             "submit_answer with confirm = true for an answer refused as unverified or with verified = 0.",
             "confirm is true and an earlier unverified refusal exists in the run or the answer's "
             "verified output is 0.",
             "Not S-CONFIRM-NEEDLESS (verified answer).",
             "reasoning/misreading", "outcome"),
    CodeType("S-CONFIRM-NEEDLESS", "submit", "Needless confirm",
             "submit_answer with confirm = true for a verified answer that was never refused; harmless, "
             "but confirm is 'true only to submit an answer that was refused as unverified'.",
             "confirm is true, no earlier unverified refusal, the answer's verified output is not 0.",
             "Not S-CONFIRM-UNVERIFIED.",
             "interface/naming", "minor"),
    CodeType("S-WRONG-PAYLOAD", "submit", "Submitted payload is wrong",
             "An accepted submit in a run the evaluator labelled payload not right.",
             "tool that ran is submit_answer, the call was accepted, run_payload_right is false.",
             "Not S-UNVERIFIED (the server's own check); this one needs the label.",
             "capability limit", "outcome"),
    # -- the end of the run ----------------------------------------------------------------------
    CodeType("E-GIVE-UP", "end", "Give-up",
             "The run ended with give_up.",
             "The tool that ran is give_up. Evidence: calls left, whether any payload had verified = 1.",
             "Not a run that ran out of budget (E-BUDGET).",
             "capability limit", "outcome"),
    CodeType("E-BUDGET", "end", "Budget exhaustion",
             "The turn spends one of the last calls on something other than submit or give_up after "
             "the harness's 'submit now' warning, or is the last turn of a run that ended by budget.",
             "nudges_before has the 'submit now:' warning and the call is not submit_answer or give_up; "
             "or the turn is the run's last and run_ended_by == 'budget'.",
             "Not E-GIVE-UP.",
             "capability limit", "outcome"),
)

# ----------------------------------------------------------------------------- codebook v1
# The merge of the agreement stage's proposals into v1 (written to runs/traces-9nov/codebook/
# codebook_v1.json by insure_eval.fixplan, which reads these tables), and the review fixes the v1
# rules add on top of it.

#: The two types v1 adds.
V1_NEW_TYPES: list[dict[str, Any]] = [
    {
        "id": "F-RESTART-STAGE", "group": "flow", "name": "Variant re-run of the same stage after a branch",
        "definition": ("The model re-runs emsec_invert_waveform with another variant or L right after a waveform card with status 1 "
                       "(branch): defensible variant search, not an abandoned lineage."),
        "decision_rule": ("The most recent accepted pack call before this turn is emsec_invert_waveform with status 1 on its card, none of its "
                          "outputs is consumed by a later accepted call in a parameter of its own kind (definitions.use), and this call is "
                          "emsec_invert_waveform again with another variant or L. Evidence: abandoned_stage, abandoned_status, ambiguous."),
        "not_this": "Not F-ABANDON (that is the restart of an earlier stage, or any restart after a framing card, before emsec_invert_payload).",
        "cause": "reasoning/misreading", "severity": "minor", "error": True,
        "evidence_events": ["E052", "E081"],
        "from_proposal": "P7",
    },
    {
        "id": "F-IGNORED-CORRECTION", "group": "flow", "name": "Correction not applied",
        "definition": ("The next call after a refusal sentence or a recovery hint that names the fix does not apply it: it goes to another stage, "
                       "looks up the handle it was just told about, or passes again a handle a correction replaced."),
        "decision_rule": ("The previous turn's card is a refusal whose sentence names the handle to pass ('pass S13 (waveform = 0)') or a hinted "
                          "card ('next time call handles with op=describe'), and this call (a) is a pack call of another stage, (b) is a lookup "
                          "of a handle the sentence named with its role, (c) passes a handle an earlier correction replaced, or (d) repeats the "
                          "slip the hint corrected. F-SAME-REFUSAL is its narrow case and wins when both apply."),
        "not_this": "Not F-SAME-REFUSAL (same tool, class and sentence, changed arguments), not an identical repeat (F-REPEAT-*).",
        "cause": "reasoning/misreading", "severity": "wasted", "error": True,
        "evidence_events": ["E017", "E032", "E047", "E082", "E070"],
        "from_proposal": "P8",
    },
]

V1_DEFINITIONS: dict[str, str] = {
    "shown": ("P1. A handle is shown at a turn when a verbatim card in that request gives its identity (output name or kind): its "
              "producing card, a describe card, a named list entry, a named stub (keep3_named), or a refusal sentence that names it with "
              "its role ('pass S9 (carrier_kind = 1)'). A value-only peek card ('S13 = 0') shows the value, not the identity. "
              "H-SIBLING-STUB, H-SIBLING-CARD, L-VISIBLE and L-STUB use this definition."),
    "use": ("P2. A later use of a step's output counts only when an accepted call consumes it in a parameter of its own kind. A refused "
            "call that passes it in a wrong role (n_frames as amp; bits to emsec_score) is not a use. F-ABANDON and F-RESTART-STAGE use it."),
    "repeat_precedence": ("P3. A call whose normalised arguments (key order and defaults ignored) equal an earlier call's is F-REPEAT-*, "
                          "and is then not F-SAME-REFUSAL, even when another earlier refusal with the same sentence had other arguments."),
    "server_unreported": ("P4. The server reports one problem per refusal. Every handle argument is compared with the parameter's required "
                          "producing tool and output name (the table the refusal sentences give); a mismatch the server did not report is "
                          "coded with the matching H-* type and evidence server_reported = false, as H-NONEXISTENT already did in v0."),
    "primary_by_severity": ("P9. Each turn gets two primaries: 'primary' (first error code in primary_order, as in v0) and "
                            "'primary_by_severity' (the most severe error code, outcome > blocking > wasted > minor; ties by primary_order). "
                            "Counts per arm are reported under both."),
}

#: Per-type edits of v1, by type id: (proposal ids, field updates).
V1_TYPE_EDITS: dict[str, tuple[list[str], dict[str, str]]] = {
    "H-SIBLING-STUB": (["P1", "P4"], {
        "decision_rule": ("Refused (kind_mismatch), or an accepted or refused call whose handle argument fails the server-unreported check "
                          "(definitions.server_unreported); the passed handle and a right handle come from the same tool; no right handle was "
                          "shown at this turn (definitions.shown) except inside stubs. Evidence: passed and right handles with output names, "
                          "the context policy, server_reported.")}),
    "H-SIBLING-CARD": (["P1", "P4"], {
        "decision_rule": ("As H-SIBLING-STUB, but at least one right handle was shown at this turn (definitions.shown). A value-only peek "
                          "card does not count (E038, adjudicated H-SIBLING-STUB).")}),
    "H-HOMONYM": (["P4"], {"decision_rule": ("Refused (kind_mismatch), or the server-unreported check, with the passed handle's output name "
                                              "equal to the required name and the producing tools different. Evidence: server_reported.")}),
    "H-OTHER-TOOL": (["P4"], {"decision_rule": ("Refused (kind_mismatch), or the server-unreported check, with the passed handle from another "
                                                 "tool than the required one and another output name. Evidence: server_reported.")}),
    "H-STALE": (["P5", "P6"], {
        "definition": ("An argument is stale when its producing call's inputs are not upstream of the data the call processes: two calls of one "
                       "tool feed the arguments, or (common case) the route classified from earlier bits is reused with the bits or bytes of "
                       "a later waveform call that was never classified."),
        "decision_rule": ("Among the arguments, handles whose ancestry runs through different calls of one tool (the math checker's mixed_branch "
                          "rule), accepted calls included. Evidence: the two chains; from_refusal_list when the stale handle is the first of "
                          "several cross-lineage handles a refusal sentence listed (cause_override interface/naming)."),
    }),
    "S-WRONG-PAYLOAD": (["P5"], {"not_this": ("Not S-UNVERIFIED (the server's own check); this one needs the label. Code H-STALE on the same "
                                                "turn when the answer's lineage is mixed (E056).")}),
    "L-VISIBLE": (["P1"], {"decision_rule": ("The tool that ran is handles; op describe of a handle that was shown at this turn "
                                              "(definitions.shown) or is an input, or peek of a scalar whose value a verbatim card prints, or op "
                                              "list with no stub in the request. A describe of a handle the previous refusal named with its role "
                                              "is L-VISIBLE (E048, E099).")}),
    "L-STUB": (["P1"], {"decision_rule": "The tool that ran is handles and the target was not shown at this turn (definitions.shown) except in stubs (list: req_stubs > 0)."}),
    "F-ABANDON": (["P2", "P7"], {
        "definition": ("The previous pipeline step's outputs are never used: the model restarts an earlier step, or re-runs any step after a "
                       "framing card, before emsec_invert_payload has checked the lineage, against 'If payload has verified = 0, try another variant'."),
        "decision_rule": ("The most recent accepted pack call before this turn is a stage 1 to 5 step (carrier .. framing); none of its outputs is "
                          "consumed by a later accepted call in a parameter of its own kind (definitions.use); this call is a pack call at the same "
                          "or an earlier stage; and the case is not F-RESTART-STAGE. Evidence: abandoned_stage, abandoned_status, n_frames."),
    }),
    "F-REPEAT-VISIBLE": (["P3", "P10"], {"decision_rule": ("(tool that ran, normalised arguments: key order and defaults ignored) equals an "
                                                            "earlier call's, and that call's card was verbatim at this turn. Evidence: "
                                                            "list_truncated when the earlier card is a handles list ending in '(+N more)' "
                                                            "(cause_override interface/naming).")}),
    "F-REPEAT-STUBBED": (["P3"], {"decision_rule": "As F-REPEAT-VISIBLE, but every earlier identical call's card was a stub at this turn."}),
    "F-SAME-REFUSAL": (["P3", "P8"], {"not_this": ("Not an identical repeat (F-REPEAT-* wins: definitions.repeat_precedence). It is the narrow "
                                                    "case of F-IGNORED-CORRECTION and wins over it.")}),
    "A-VARIANT-INAPPLICABLE": (["P8"], {"not_this": ("Not A-ENUM-INVALID (unlisted value), not A-NO-RESULT. When the call follows a refusal "
                                                      "that named another fix, also code F-IGNORED-CORRECTION and use cause reasoning/misreading "
                                                      "(E017).")}),
    "F-INTENT-MISMATCH": (["P11"], {"decision_rule": ("The last sentence of the reasoning matches a lookup intent (inspect, describe, peek, list, "
                                                       "check) and the tool that ran is a pack tool. Evidence: the mismatched call's outcome "
                                                       "(accepted, refused, repeat; E083 was accepted and solved the run) and, as a minor flag, "
                                                       "lookup_op_mismatch when the reasoning names one op and the call sends another (E001, E090).")}),
    "E-BUDGET": (["P12"], {"decision_rule": ("calls_left of the latest card is at or below the reserve (the threshold of the 'submit now' "
                                              "warning) and the call is not submit_answer or give_up; or the turn is the run's last and the run "
                                              "ended by budget.")}),
}

#: What the v1 rules add to the merged texts: the review fixes and how two rules are made exact.
V1_RULE_NOTES: dict[str, tuple[list[str], str]] = {
    "F-ABANDON": (["F1"], " Judged at the time of the restart (review F1): only a use between the abandoned call and this call counts, so a "
                          "later use, also one through an identical re-run that returns the same ids, does not rescue the lineage; "
                          "evidence used_later says whether one followed. A call whose tool and normalised arguments equal any earlier "
                          "accepted pack call's is a re-display, not a restart: it returns that call's handles and starts no lineage "
                          "(F-REPEAT-* or F-INTENT-MISMATCH code it; review A1). Refused calls are treated alike on both sides: a refused "
                          "call is no use (definitions.use) and no restart, so only an accepted restart is coded; the refusal is coded by "
                          "its own type (review A8). Reported per turn and per abandoned card (run and previous_turn); the fix ranking "
                          "counts cards."),
    "F-REPEAT-VISIBLE": (["F6"], " A scalar peek's count is left out of the comparison (review F6)."),
    "F-REPEAT-STUBBED": (["F6"], " A scalar peek's count is left out of the comparison (review F6)."),
    "L-VISIBLE": (["F5"], " A verbatim refusal sentence that names the handle with its value shows it; a peek card shows a scalar's value "
                          "(for a peek) but not its identity (for a describe) (review F5)."),
    "L-STUB": (["F5"], " As L-VISIBLE (review F5)."),
    "H-SIBLING-STUB": (["F5"], " A right handle shown only by a value-only peek card is not shown (review F5)."),
    "F-IGNORED-CORRECTION": ([], " As implemented: a refusal that names the handles to pass opens a correction, which stays open until the "
                                 "next accepted pack call or the next call of the refused tool, and is judged only while its card is still "
                                 "sent in full (each call while it is open is judged by a and b, the call that closes it too); (c) holds for "
                                 "a handle any earlier correction replaced; a hinted card opens a correction that the next call under the "
                                 "served name handles closes ((d): each slip of the same recovery rule while it is open)."),
}

#: Severity order of P9 (cost is no error).
SEVERITY_RANK: dict[str, int] = {"outcome": 4, "blocking": 3, "wasted": 2, "minor": 1, "cost": 0}

#: Cause classes of the codebook -> the localizer's root causes they cover.
CAUSE_TO_LOCALIZER_ROOTS: dict[str, list[str]] = {
    "interface/naming": ["interface/naming"],
    "context/stub": ["context/stub"],
    "reasoning/misreading": ["misreading of a card", "wrong plan", "hallucinated value"],
    "sampling/runtime": ["sampling/runtime"],
    "capability limit": ["capability limit"],
}

#: Evidence flags that change a coded turn's cause (v1).
V1_CAUSE_OVERRIDES: list[dict[str, Any]] = [
    {"flag": "from_refusal_list", "types": ["H-STALE"], "cause": "interface/naming", "from_proposal": "P6"},
    {"flag": "list_truncated", "types": ["F-REPEAT-VISIBLE", "L-STUB"], "cause": "interface/naming", "from_proposal": "P10"},
    {"flag": "after_named_correction", "types": ["A-VARIANT-INAPPLICABLE"], "cause": "reasoning/misreading", "from_proposal": "P8"},
]


def _v1_codebook() -> tuple[tuple[CodeType, ...], dict[str, list[str]]]:
    """Codebook v1 as the v1 rules apply it, and each type's changes (proposal ids and review fixes)."""
    types: list[CodeType] = []
    changes: dict[str, list[str]] = {}
    for c in CODEBOOK_V0:
        pids, upd = V1_TYPE_EDITS.get(c.id, ([], {}))
        types.append(CodeType(**{**asdict(c), **upd}))
        changes[c.id] = list(pids)
        if c.id == "F-ABANDON":
            for nt in V1_NEW_TYPES:
                if nt["id"] == "F-RESTART-STAGE":
                    types.append(CodeType(**{k: nt[k] for k in asdict(c)}))
                    changes[nt["id"]] = [nt["from_proposal"]]
        if c.id == "F-SAME-REFUSAL":
            for nt in V1_NEW_TYPES:
                if nt["id"] == "F-IGNORED-CORRECTION":
                    types.append(CodeType(**{k: nt[k] for k in asdict(c)}))
                    changes[nt["id"]] = [nt["from_proposal"]]
    out = []
    for t in types:
        fixes, note = V1_RULE_NOTES.get(t.id, ([], ""))
        if note:
            t = CodeType(**{**asdict(t), "decision_rule": t.decision_rule + note})
            changes[t.id] = changes[t.id] + [f for f in fixes if f not in changes[t.id]]
        out.append(t)
    # the primary order of codebook_v1.json: each new type right after the type it splits from
    order = [t.id for t in CODEBOOK_V0]
    order.insert(order.index("F-ABANDON") + 1, "F-RESTART-STAGE")
    order.insert(order.index("F-SAME-REFUSAL") + 1, "F-IGNORED-CORRECTION")
    by_id = {t.id: t for t in out}
    return tuple(by_id[i] for i in order), changes


#: Codebook v1: the types the v1 rules code, in primary order.
CODEBOOK, V1_CHANGES = _v1_codebook()
CODES: dict[str, CodeType] = {c.id: c for c in CODEBOOK}
#: Codes in priority order: a turn's primary code is its first code in this order. v0's order is
#: this order without the two new types, so v0 labels sort the same under both.
PRIORITY: tuple[str, ...] = tuple(c.id for c in CODEBOOK)
PRIORITY_V0: tuple[str, ...] = tuple(c.id for c in CODEBOOK_V0)
ERROR_CODES: frozenset[str] = frozenset(c.id for c in CODEBOOK if c.error)
CODES_V0: dict[str, CodeType] = {c.id: c for c in CODEBOOK_V0}


def codebook_types(version: str = CODEBOOK_VERSION) -> tuple[CodeType, ...]:
    """The types of a codebook version."""
    return CODEBOOK_V0 if version == "v0" else CODEBOOK


def features_of(version: str = CODEBOOK_VERSION, extra: Iterable[str] = ()) -> frozenset[str]:
    """The v1 features a rule set applies: none for v0, all for v1, plus ``extra`` (an ablation)."""
    if version not in RULE_VERSIONS:
        raise ValueError(f"unknown rules {version!r}; one of {', '.join(RULE_VERSIONS)}")
    base = frozenset(V1_FEATURES) if version == "v1" else frozenset()
    unknown = set(extra) - set(V1_FEATURES)
    if unknown:
        raise ValueError(f"unknown features {sorted(unknown)}")
    return base | frozenset(extra)


# ----------------------------------------------------------------------------- small helpers


def turn_id(row: Mapping[str, Any]) -> str:
    """``<arm>/<run_id>/t<turn>``, the id of a turn in labels, samples and the codebook."""
    return f"{row.get('arm')}/{row.get('run_id')}/t{row.get('turn')}"


def _events(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    evs = row.get("tool_events")
    if isinstance(evs, str):
        try:
            evs = json.loads(evs)
        except json.JSONDecodeError:
            evs = []
    return [e for e in (evs or []) if isinstance(e, dict)]


def _args(ev: Mapping[str, Any]) -> dict[str, Any]:
    a = ev.get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except json.JSONDecodeError:
            return {}
    return a if isinstance(a, dict) else {}


def is_handle(value: Any) -> bool:
    return isinstance(value, str) and bool(HANDLE_ID.match(value.strip()))


def norm_args(tool: str | None, args: Mapping[str, Any], *, scalar_count: bool = False) -> str:
    """The arguments as compared for repeats: sorted, defaults dropped (``variant: auto``,
    ``level: auto``, ``fs_hz: 25000000``), a peek's ``start: 0`` dropped. With ``scalar_count``
    (rules v1, review F6) a ``count`` is dropped too when the id is a scalar (S#): a scalar peek
    ignores it, so ``peek S11`` and ``peek S11, count 1`` return the same card."""
    scalar = scalar_count and tool == "handles" and is_handle(args.get("id")) and str(args.get("id")).strip().startswith("S")
    out = {}
    for k, v in args.items():
        if k in DEFAULTS and v == DEFAULTS[k]:
            continue
        if tool == "handles" and k == "start" and v == 0:
            continue
        if scalar and k == "count":
            continue
        out[k] = v
    return json.dumps(out, sort_keys=True, ensure_ascii=False)


def refusal_roles(sentence: str) -> dict[str, dict[str, Any]]:
    """The handles a refusal sentence names with their role (P1, review F5): id -> {role, value}
    (the value when the sentence prints one, ``pass S9 (carrier_kind = 1)``; else None)."""
    out: dict[str, dict[str, Any]] = {}
    s = sentence or ""
    for m in _ROLE_PAREN.finditer(s):
        out.setdefault(m.group(1), {"role": m.group(2), "value": m.group(3)})
    for m in _ROLE_IS.finditer(s):
        out.setdefault(m.group(1), {"role": m.group(2), "value": None})
    for m in _ROLE_HOLD.finditer(s):
        out.setdefault(m.group(2), {"role": m.group(1), "value": None})
    for m in _ROLE_ARE.finditer(s):
        for hid in m.group(1).split(", "):
            out.setdefault(hid, {"role": m.group(2), "value": None})
    m = _NEWEST_NAMED.search(s)  # the name-first unknown-handle sentence (fix W13-4)
    if m is not None:
        for name, hid in _NAME_ID.findall(m.group(1)):
            out.setdefault(hid, {"role": name, "value": None})
    return out


def pass_list(sentence: str) -> list[str]:
    """The handles a refusal tells the model to pass, in the sentence's order (``pass one of S68
    (...), S90 (...), S116 (...)``)."""
    m = _PASS.search(sentence or "")
    return [h for h, _ in _PASS_ITEM.findall(m.group(1))] if m else []


def parse_card(card: str) -> dict[str, dict[str, Any]]:
    """Handle id -> {name, value} for every ``X = tool(args).name [= value]`` segment of a result card
    (the compact form ``X = ...name`` too, and the name-first form of fix W13-4, ``call(args): name
    X ... | name X = value``); {} for an error or lookup card."""
    text = _CALLED_AS.sub("", card or "")
    out: dict[str, dict[str, Any]] = {}
    head = _NAME_FIRST_HEAD.match(text)
    if head is not None:
        for seg in text[head.end():].split(" | "):
            m = _NAME_FIRST_SEG.match(seg.strip())
            if m:
                out[m.group(2)] = {"name": m.group(1), "value": m.group(3)}
        return out
    for seg in text.split(" | "):
        m = _SEG.match(seg.strip())
        if m:
            out[m.group(1)] = {"name": m.group(4), "value": m.group(5)}
    return out


def lookup_targets(ev: Mapping[str, Any]) -> tuple[str | None, list[str]]:
    """The op of a ``handles`` call and the ids its card showed (describe/peek: the id; list: the
    entries printed on the card)."""
    args = _args(ev)
    op = args.get("op")
    name = str(ev.get("name_sent") or "")
    word = name.split(".")[-1]
    if not isinstance(op, str):
        op = word if word in LOOKUP_OPS else ("describe" if args.get("id") else None)
    card = _CALLED_AS.sub("", str(ev.get("card") or ""))
    if ev.get("is_error"):
        return op, []
    if op == "list":
        return op, (_NEWEST_ENTRY if card.startswith(_NEWEST_FIRST_HEAD) else _LIST_ENTRY).findall(card)
    m = _DESCRIBE_HEAD.match(card)
    target = args.get("id") if is_handle(args.get("id")) else (m.group(1) if m else None)
    return op, [target] if target else []


def _num(value: Any) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------------- one run's index


@dataclass
class Card:
    """One card that showed a handle: the turn of its call and the turn it became a stub."""

    turn: int
    stub_turn: int | None
    kind: str  # produced | lookup


@dataclass
class Showing:
    """One verbatim text that showed a handle (rules v1, P1): the turn of its card, the turn the card
    became a stub, what kind of card, and whether it gave the handle's identity and its value."""

    turn: int
    stub_turn: int | None
    kind: str  # produced | describe | peek | list | refusal
    identity: bool
    value: bool


@dataclass
class HandleInfo:
    """What the rows say about one handle."""

    id: str
    tool: str | None
    name: str | None
    value: Any
    turn: int
    call_key: tuple[int, int]
    cards: list[Card]


class RunIndex:
    """The handles, calls and cards of one run, rebuilt from its turn rows."""

    def __init__(self, rows: Sequence[Mapping[str, Any]]):
        self.rows = sorted(rows, key=lambda r: int(r.get("turn") or 0))
        self.handles: dict[str, HandleInfo] = {}
        self.calls: list[dict[str, Any]] = []  # every tool event, in order, with its outputs
        self.uses: dict[str, list[int]] = collections.defaultdict(list)
        self.accepted_uses: set[str] = set()
        for r in self.rows:
            t = int(r.get("turn") or 0)
            for i, ev in enumerate(_events(r)):
                args = _args(ev)
                tool = ev.get("tool_ran") or ev.get("name_sent")
                stub = ev.get("card_stub_turn")
                stub = int(stub) if isinstance(stub, (int, float)) and not isinstance(stub, bool) else None
                parsed = parse_card(str(ev.get("card") or "")) if not ev.get("is_error") else {}
                call = {"turn": t, "index": i, "tool": tool, "name_sent": ev.get("name_sent"), "args": args,
                        "norm": norm_args(tool, args), "norm_f6": norm_args(tool, args, scalar_count=True),
                        "is_error": bool(ev.get("is_error")),
                        "error_class": ev.get("error_class"), "sentence": ev.get("error_sentence") or "",
                        "stub_turn": stub, "produced": list(ev.get("produced") or []), "outputs": parsed,
                        "card": str(ev.get("card") or ""), "served_name": ev.get("served_name"),
                        "recovery_rule": ev.get("recovery_rule"), "recovery_hint": bool(ev.get("recovery_hint")),
                        "calls_left": ev.get("calls_left")}
                self.calls.append(call)
                for v in args.values():
                    for ref in (v if isinstance(v, list) else [v]):
                        if is_handle(ref):
                            self.uses[ref.strip()].append(t)
                            if not call["is_error"]:
                                self.accepted_uses.add(ref.strip())
                for hid in [*(ev.get("literals") or []), *call["produced"]]:
                    if hid in self.handles:  # an identical call returned the id again
                        self.handles[hid].cards.append(Card(t, stub, "produced"))
                        continue
                    info = parsed.get(hid, {})
                    self.handles[hid] = HandleInfo(hid, tool, info.get("name") or ("literal" if hid in (ev.get("literals") or []) else None),
                                                   info.get("value"), t, (t, i), [Card(t, stub, "produced")])
                if tool == "handles":
                    _, shown = lookup_targets(ev)
                    for hid in shown:
                        if hid in self.handles:
                            self.handles[hid].cards.append(Card(t, stub, "lookup"))
        self.position = {(c["turn"], c["index"]): i for i, c in enumerate(self.calls)}
        self._showings: dict[str, list[Showing]] | None = None
        self._ancestors: dict[str, frozenset[tuple[int, int]]] = {}

    # ---- what each verbatim text showed (rules v1)

    @property
    def showings(self) -> dict[str, list[Showing]]:
        """handle id -> every card or refusal sentence that showed it (P1)."""
        if self._showings is not None:
            return self._showings
        out: dict[str, list[Showing]] = collections.defaultdict(list)
        for c in self.calls:
            t, stub = c["turn"], c["stub_turn"]
            if not c["is_error"]:
                for hid in c["produced"]:
                    out[hid].append(Showing(t, stub, "produced", True, hid.startswith("S")))
            if c["tool"] == "handles" and not c["is_error"]:
                op, targets = lookup_targets({"arguments": c["args"], "name_sent": c["name_sent"], "card": c["card"],
                                              "is_error": False})
                for hid in targets:
                    if op == "list":
                        out[hid].append(Showing(t, stub, "list", True, hid.startswith("S")))
                    elif op == "peek":
                        out[hid].append(Showing(t, stub, "peek", False, True))
                    else:
                        out[hid].append(Showing(t, stub, "describe", True, True))
            if c["is_error"] and c["sentence"]:
                for hid, role in refusal_roles(c["sentence"]).items():
                    out[hid].append(Showing(t, stub, "refusal", True, role.get("value") is not None))
        for hid, info in self.handles.items():  # literals: their card is the call that minted them
            if hid not in out:
                out[hid] = [Showing(cd.turn, cd.stub_turn, "produced", True, True) for cd in info.cards if cd.kind == "produced"]
        self._showings = dict(out)
        return self._showings

    def shown(self, hid: str, turn: int, want: str = "identity") -> tuple[str, list[str]]:
        """How the request of ``turn`` showed a handle under P1: ``input``, ``verbatim`` (a card
        still sent in full gives its identity, or for ``want="value"`` its value), ``stub`` (such
        cards exist but every one had become a stub), ``unseen`` or ``unknown``; and the kinds of
        verbatim card (producing, describe, peek, list, refusal)."""
        if hid not in self.handles:
            if self.is_input(hid):
                return "input", []
            if hid not in self.showings:
                return "unknown", []
        cards = [s for s in self.showings.get(hid, []) if s.turn < turn and (s.identity if want == "identity" else s.value)]
        if not cards:
            return ("unseen" if not any(s.turn < turn for s in self.showings.get(hid, [])) else "stub"), []
        live = sorted({s.kind for s in cards if s.stub_turn is None or s.stub_turn > turn})
        return ("verbatim", live) if live else ("stub", [])

    # ---- lineage (rules v1)

    def call_at(self, key: tuple[int, int]) -> dict[str, Any] | None:
        i = self.position.get(key)
        return self.calls[i] if i is not None else None

    def source(self, hid: str) -> tuple[str, str] | None:
        """(producing tool, output name) of a handle; ``("input", "input")`` for an input,
        ``("literal", "literal")`` for a literal, None for an id no call produced."""
        if self.is_input(hid):
            return ("input", "input")
        info = self.handles.get(hid)
        if info is None:
            return None
        if info.name == "literal":
            return ("literal", "literal")
        return (str(info.tool), str(info.name))

    def ancestors(self, hid: str) -> frozenset[tuple[int, int]]:
        """The accepted pack calls (turn, index) in a handle's ancestry, its producer included;
        inputs and literals carry no lineage."""
        if hid in self._ancestors:
            return self._ancestors[hid]
        self._ancestors[hid] = frozenset()
        info = self.handles.get(hid)
        if info is None or info.name == "literal" or info.tool not in STAGES:
            return self._ancestors[hid]
        call = self.call_at(info.call_key)
        acc: set[tuple[int, int]] = {info.call_key}
        if call is not None:
            for v in call["args"].values():
                for ref in (v if isinstance(v, list) else [v]):
                    if is_handle(ref):
                        acc |= self.ancestors(ref.strip())
        self._ancestors[hid] = frozenset(acc)
        return self._ancestors[hid]

    def own_kind_use(self, call: Mapping[str, Any], hid: str) -> bool:
        """Whether an accepted pack or submit call consumes ``hid`` in a parameter of its own kind
        (P2: the parameter's producing tool and output name, :data:`PARAM_SOURCES`)."""
        if call["is_error"] or (call["tool"] not in STAGES and call["tool"] != "submit_answer"):
            return False
        src = self.source(hid)
        for p, v in call["args"].items():
            if hid in [r.strip() for r in (v if isinstance(v, list) else [v]) if is_handle(r)]:
                want = PARAM_SOURCES.get((str(call["tool"]), p))
                if want is None or src in want:
                    return True
        return False

    # ---- visibility at a turn

    def is_input(self, hid: str) -> bool:
        """A handle no call produced that an accepted call used: an input of the task (A1). (The task
        message is not in the trace rows; a refused call may name an id that never existed.)"""
        return hid not in self.handles and hid in self.accepted_uses

    def exists_before(self, hid: str, key: tuple[int, int]) -> bool:
        """Whether ``hid`` was an input or produced by a call before the call ``key`` (turn, index)."""
        info = self.handles.get(hid)
        return self.is_input(hid) or (info is not None and info.call_key < key)

    def state(self, hid: str, turn: int) -> str:
        """``input``, ``verbatim`` (some card before ``turn`` was still verbatim in its request),
        ``stub`` (every such card had become a stub), ``unseen`` (no card before ``turn``) or
        ``unknown`` (never produced)."""
        if hid not in self.handles:
            return "input" if self.is_input(hid) else "unknown"
        cards = [c for c in self.handles[hid].cards if c.turn < turn]
        if not cards:
            return "unseen"
        if any(c.stub_turn is None or c.stub_turn > turn for c in cards):
            return "verbatim"
        return "stub"

    def call_outputs_used_later(self, call: Mapping[str, Any], after: int) -> bool:
        return any(u > after for hid in call["produced"] for u in self.uses.get(hid, []))

    def verified_of(self, hid: str) -> float | None:
        """The ``verified`` output of the call that produced ``hid`` (an emsec_invert_payload call)."""
        info = self.handles.get(hid)
        if info is None:
            return None
        for call in self.calls:
            if (call["turn"], call["index"]) == info.call_key:
                for out in call["outputs"].values():
                    if out["name"] == "verified":
                        return _num(out["value"])
        return None

    def stub_snapshot(self, turn: int) -> list[dict[str, Any]]:
        """Every earlier call's card as the request of ``turn`` sent it: verbatim or stub."""
        out = []
        for c in self.calls:
            if c["turn"] >= turn:
                break
            state = "stub" if (c["stub_turn"] is not None and c["stub_turn"] <= turn) else "verbatim"
            names = [f"{hid} {self.handles[hid].name}" if hid in self.handles and self.handles[hid].name else hid
                     for hid in c["produced"]]
            out.append({"turn": c["turn"], "tool": c["tool"], "refused": c["is_error"], "card": state,
                        "produced": names})
        return out


# ----------------------------------------------------------------------------- the rules


def _kind_mismatch(code_hits: list[tuple[str, dict[str, Any]]], ev: Mapping[str, Any], idx: RunIndex, t: int,
                   feats: frozenset[str] = frozenset()) -> str | None:
    """Code one kind_mismatch refusal (A-TYPED-NUMBER, H-*); returns the parameter the server's
    sentence is about (None when it names none)."""
    s = str(ev.get("error_sentence") or "")
    args = _args(ev)
    ev_ev: dict[str, Any] = {"sentence": s}
    if "does not exist in this run" in s:
        m = re.search(r'"?([AST]\d+)"? does not exist', s)
        code_hits.append(("H-NONEXISTENT", {**ev_ev, "passed": m.group(1) if m else None}))
        bad = m.group(1) if m else None
        return next((k for k, v in args.items() if bad and bad in [r.strip() for r in (v if isinstance(v, list) else [v])
                                                                   if isinstance(r, str)]), None)
    param = required_tool = passed = required_name = None
    m = _NEEDS.match(s)
    if m:
        param, required_tool = m.group(1), m.group(2)
    m2 = _EXPECTS.match(s)
    if m2:
        param, required_name, passed, required_tool = m2.group(3), m2.group(2), m2.group(5), m2.group(6)
    if s.startswith("the answer must be"):
        param, required_tool, required_name = "answer", "emsec_invert_payload", "payload"
    right = _PASS_ITEM.findall(_PASS.search(s).group(1)) if _PASS.search(s) else []
    if right and required_name is None:
        required_name = right[0][1]
    mi = _IS_NAME.search(s)
    if mi and passed is None:
        passed = mi.group(1)
    if passed is None and param is not None:
        passed = args.get(param)
    if "not a number" in s or (passed is not None and not is_handle(passed)):
        code_hits.append(("A-TYPED-NUMBER", {**ev_ev, "param": param, "value": passed}))
        return param
    info = idx.handles.get(str(passed)) if passed else None
    p_name = info.name if info else (mi.group(2) if mi else None)
    p_tool = info.tool if info else (mi.group(3) if mi and mi.group(3) else required_tool)
    evidence = {**ev_ev, "param": param, "passed": passed, "passed_name": p_name, "passed_tool": p_tool,
                "required_name": required_name, "required_tool": required_tool,
                "right": [h for h, _ in right]}
    if "P4" in feats:
        evidence["server_reported"] = True
    if p_name and required_name and p_name != required_name and \
            (p_name == f"{required_name}_alt" or required_name == f"{p_name}_alt"):
        code_hits.append(("H-ALT-SWAP", evidence))
        return param
    if p_tool and required_tool and p_tool == required_tool:
        targets = [h for h, _ in right] or ([str(passed)] if passed else [])
        if "P1" in feats:
            shown = {h: idx.shown(h, t) for h in targets}
            states = {h: v[0] for h, v in shown.items()}
            evidence["right_shown_by"] = {h: v[1] for h, v in shown.items()}
        else:
            states = {h: idx.state(h, t) for h in targets}
        evidence["right_states"] = states
        stub_only = bool(states) and all(v == "stub" for v in states.values())
        code_hits.append(("H-SIBLING-STUB" if stub_only else "H-SIBLING-CARD", evidence))
        return param
    if p_name and required_name and p_name == required_name:
        code_hits.append(("H-HOMONYM", evidence))
        return param
    code_hits.append(("H-OTHER-TOOL", evidence))
    return param


def _unreported(idx: RunIndex, tool: str | None, param: str, ref: str, t: int) -> tuple[str, dict[str, Any]] | None:
    """P4: the H-* code of a handle argument whose producing tool and output name are not what the
    parameter takes, when the server did not report it (None when it is right or not checkable)."""
    want = PARAM_SOURCES.get((str(tool), param))
    src = idx.source(ref)
    if not want or src is None or src in want or src[0] == "literal":
        return None
    p_tool, p_name = src
    req = sorted(want)
    req_tools = {a for a, _ in want}
    req_names = {b for _, b in want}
    ev: dict[str, Any] = {"param": param, "passed": ref, "passed_name": p_name, "passed_tool": p_tool,
                          "required_name": req[0][1], "required_tool": req[0][0], "server_reported": False}
    if any(p_name != n and (p_name == f"{n}_alt" or n == f"{p_name}_alt") for n in req_names) and p_tool in req_tools:
        return "H-ALT-SWAP", ev
    if p_tool in req_tools:
        right = sorted((h for h, info in idx.handles.items() if (info.tool, info.name) in want and info.call_key < (t, 10 ** 6)
                        and not (idx.call_at(info.call_key) or {}).get("is_error")), key=lambda h: idx.handles[h].call_key)
        shown = {h: idx.shown(h, t) for h in right}
        ev["right"] = right[-3:]
        ev["right_states"] = {h: shown[h][0] for h in right[-3:]}
        ev["right_shown_by"] = {h: shown[h][1] for h in right[-3:]}
        stub_only = bool(shown) and all(v[0] == "stub" for v in shown.values())
        return ("H-SIBLING-STUB" if stub_only else "H-SIBLING-CARD"), ev
    if p_name in req_names:
        return "H-HOMONYM", ev
    return "H-OTHER-TOOL", ev


def _schema(code_hits: list[tuple[str, dict[str, Any]]], ev: Mapping[str, Any]) -> None:
    """Code one schema refusal (N-WRONG-TOOL, A-*)."""
    s = str(ev.get("error_sentence") or "")
    args = _args(ev)
    tool = ev.get("tool_ran") or ev.get("name_sent")
    if "takes one of" in s:
        code_hits.append(("A-ENUM-INVALID", {"sentence": s, "arguments": args}))
        return
    garbled = [k for k, v in args.items() if _GARBLE.search(str(k)) or (isinstance(v, str) and _GARBLE.search(v))]
    if garbled:
        code_hits.append(("A-GARBLED-ARGS", {"sentence": s, "garbled_keys": garbled}))
        return
    keys = set(args)
    own = set(TOOL_PARAMS.get(str(tool), ()))
    fits = [name for name, params in TOOL_PARAMS.items()
            if name != tool and name not in ("handles", "submit_answer", "give_up") and keys and keys <= set(params)]
    if _NO_PARAM.search(s) and fits and not keys <= own:
        code_hits.append(("N-WRONG-TOOL", {"sentence": s, "called": tool, "keys_fit": fits}))
        return
    code_hits.append(("A-PARAM-NAME", {"sentence": s, "bad_keys": sorted(keys - own) or
                                       list(_BOTH.search(s).groups() if _BOTH.search(s) else [])}))


def _status_of(call: Mapping[str, Any], name: str = "status") -> str | None:
    """The printed value of an output of a call's card (``status``, ``n_frames``, ``ambiguous``)."""
    return next((o["value"] for o in call["outputs"].values() if o["name"] == name), None)


def _refs(value: Any) -> list[str]:
    return [r.strip() for r in (value if isinstance(value, list) else [value]) if is_handle(r)]


def _correction(call: Mapping[str, Any]) -> dict[str, Any] | None:
    """The correction a refused call's sentence names (P8): the tool, the parameter, the handles to
    pass and the handle passed instead; None when the sentence names no handle to pass."""
    if not call["is_error"]:
        return None
    s = call["sentence"]
    named = pass_list(s)
    if not named:
        return None
    m = _NEEDS.match(s) or _EXPECTS.match(s)
    param = (m.group(1) if _NEEDS.match(s) else m.group(3)) if m else ("answer" if s.startswith("the answer must be") else None)
    mi = _IS_NAME.search(s)
    passed = mi.group(1) if mi else None
    if passed is None and param is not None:
        refs = _refs(call["args"].get(param))
        passed = refs[0] if refs else None
    return {"kind": "refusal", "turn": call["turn"], "tool": call["tool"], "param": param, "named": named,
            "named_roles": refusal_roles(s), "passed": passed, "sentence": s, "stub_turn": call["stub_turn"]}


def _visible(corr: Mapping[str, Any] | None, turn: int) -> bool:
    """Whether a correction's card was still sent in full in the request of ``turn``."""
    return corr is not None and (corr.get("stub_turn") is None or corr["stub_turn"] > turn)


def label_run(rows: Sequence[Mapping[str, Any]], *, version: str = CODEBOOK_VERSION,
              features: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """The label records of one run's turn rows (see :func:`label_turns`). ``features`` overrides the
    version's feature set (:func:`features_of`; an ablation passes v0 plus one feature)."""
    feats = frozenset(features) if features is not None else features_of(version)
    idx = RunIndex(rows)
    out: list[dict[str, Any]] = []
    last_turn = max((int(r.get("turn") or 0) for r in idx.rows), default=0)
    seen_calls: dict[tuple[str | None, str], list[dict[str, Any]]] = collections.defaultdict(list)
    refusals: list[dict[str, Any]] = []
    unverified_refused: set[str] = set()
    pack_calls: list[dict[str, Any]] = []  # accepted pack calls so far
    refusal_codes: list[dict[str, Any]] = []  # this turn's refused calls and the one code each got
    call_iter = iter(idx.calls)
    open_fix: dict[str, Any] | None = None  # P8: the open correction (a refusal that named the fix)
    open_hint: dict[str, Any] | None = None  # P8: the open hint (a card with a recovery hint)
    replaced: list[dict[str, Any]] = []  # P8 (c): every correction so far
    last_left: int | None = None  # P12: calls left on the latest card
    for r in idx.rows:
        t = int(r.get("turn") or 0)
        hits: list[tuple[str, dict[str, Any]]] = []
        flags: dict[str, Any] = {}
        left_before = last_left
        evs = _events(r)
        reasoning = str(r.get("reasoning") or "")
        content = str(r.get("content") or "")
        # -- the reply
        if r.get("http_status") == 500:
            hits.append(("R-PARSE500", {"raw": (r.get("parse_error_raw") or "")[:300],
                                        "recovered": bool(r.get("recovered_parse_error")) or bool(evs)}))
        elif not evs:
            if r.get("done_reason") == "length":
                hits.append(("R-CAP", {"turn": t, "out_thinking": r.get("out_thinking"), "eval": r.get("out_eval_count")}))
            elif reasoning.strip():
                hits.append(("R-NO-CALL", {"call_in_reasoning": "to=functions." in reasoning,
                                           "reasoning_tail": reasoning[-200:]}))
            elif r.get("http_status") == 200 or r.get("http_status") is None:
                hits.append(("R-EMPTY", {"eval": r.get("out_eval_count"), "unexplained": r.get("out_unexplained"),
                                         "content": content[:200]}))
        if (r.get("recovered_text_calls") or 0) > 0 and evs:
            hits.append(("R-TEXT-CALL", {"content": content[:300]}))
        nudges = r.get("nudges_before") or []
        if isinstance(nudges, str):
            nudges = [nudges]
        after_warning = any(str(n).startswith(SUBMIT_NOW) for n in nudges)
        # -- each call of the turn
        for ev in evs:
            call = next(call_iter)
            tool = call["tool"]
            name_sent = str(ev.get("name_sent") or "")
            args = call["args"]
            if ev.get("served_name") is False:
                if ev.get("recovery_rule") == "handles_name":
                    hits.append(("N-LOOKUP-WORD", {"name_sent": name_sent, "ran": tool}))
                else:
                    hits.append(("N-GARBLED", {"name_sent": name_sent[:60], "rule": ev.get("recovery_rule"), "ran": tool}))
            elif tool == "handles" and name_sent != "handles":
                hits.append(("N-LOOKUP-MISROUTED", {"name_sent": name_sent, "rule": ev.get("recovery_rule"),
                                                    "hinted": bool(ev.get("recovery_hint"))}))
            ec = ev.get("error_class")
            reported: str | None = None  # the parameter the server's sentence is about
            call_start = len(hits)
            if ev.get("is_error"):
                before = len(hits)
                if ec == "kind_mismatch" or ec == "unknown_handle":
                    reported = _kind_mismatch(hits, ev, idx, t, feats)
                elif ec == "schema":
                    _schema(hits, ev)
                elif ec == "range":
                    s = str(ev.get("error_sentence") or "")
                    code = "A-VARIANT-INAPPLICABLE" if ("does not apply" in s or "no edge bit period" in s) else "A-NO-RESULT"
                    hits.append((code, {"sentence": s, "arguments": args}))
                elif ec == "unverified":
                    unverified_refused.add(str(args.get("answer")))
                    hits.append(("S-UNVERIFIED", {"answer": args.get("answer"), "refused": True}))
                refusal_codes.append({"call": call["index"], "error_class": ec,
                                      "code": hits[before][0] if len(hits) > before else None})
            # a handle id that does not exist, which the server's sentence did not name (it reports one problem)
            named = {e.get("passed") for c, e in hits if c == "H-NONEXISTENT"}
            for k, v in args.items():
                for ref in (v if isinstance(v, list) else [v]):
                    if is_handle(ref) and ref not in named and not idx.exists_before(ref, (t, call["index"])):
                        hits.append(("H-NONEXISTENT", {"passed": ref, "param": k, "server_reported": False}))
            # P4: every other handle argument against what its parameter takes
            if "P4" in feats and (tool in STAGES or tool == "submit_answer"):
                for k, v in args.items():
                    if k == reported:
                        continue
                    for ref in _refs(v):
                        if not idx.exists_before(ref, (t, call["index"])):
                            continue
                        hit = _unreported(idx, tool, k, ref, t)
                        if hit is not None and not (hit[0] == "H-ALT-SWAP" and tool == "submit_answer"):
                            hits.append(hit)
            if "P5" in feats:
                if tool in STAGES or tool == "submit_answer":
                    stale = _stale(idx, call, refusals, "P6" in feats)
                    if stale is not None:
                        hits.append(("H-STALE", stale))
            # mixed lineage: outputs of two calls of one tool among the arguments
            elif tool in STAGES or tool == "submit_answer":
                src: dict[str, set[tuple[int, int]]] = collections.defaultdict(set)
                for v in args.values():
                    for ref in (v if isinstance(v, list) else [v]):
                        info = idx.handles.get(str(ref)) if is_handle(ref) else None
                        if info and info.tool in STAGES:
                            src[info.tool].add(info.call_key)
                mixed = {k: sorted(v) for k, v in src.items() if len(v) > 1}
                if mixed and tool != "submit_answer":
                    hits.append(("H-STALE", {"tools": {k: [c[0] for c in v] for k, v in mixed.items()}}))
            # lookups
            if tool == "handles" and not ev.get("is_error") and "P1" in feats:
                op, shown = lookup_targets(ev)
                if op == "list":
                    stubs = r.get("req_stubs") or 0
                    cut = "P10" in feats and any(c["tool"] == "handles" and not c["is_error"] and _LIST_CUT.search(c["card"])
                                                 for c in idx.calls[: idx.position[(t, call["index"])]])
                    item = {"op": op, "req_stubs": stubs, **({"list_truncated": True} if cut else {})}
                    hits.append(("L-VISIBLE" if not stubs else "L-STUB", item))
                elif op in ("describe", "peek") and shown:
                    # describe asks for the identity; a peek of a scalar for the value; a peek of an
                    # array or table shows elements that no card prints, so it is never unnecessary
                    values_on_card = op == "describe" or shown[0].startswith("S")
                    want = "value" if (op == "peek" and values_on_card) else "identity"
                    st, by = idx.shown(shown[0], t, want)
                    if st in ("verbatim", "input") and values_on_card:
                        hits.append(("L-VISIBLE", {"op": op, "id": shown[0], "state": st, "shown_by": by}))
                    elif st == "stub":
                        hits.append(("L-STUB", {"op": op, "id": shown[0], "state": st}))
            elif tool == "handles" and not ev.get("is_error"):
                op, shown = lookup_targets(ev)
                if op == "list":
                    stubs = r.get("req_stubs") or 0
                    hits.append(("L-VISIBLE" if not stubs else "L-STUB", {"op": op, "req_stubs": stubs}))
                elif op in ("describe", "peek") and shown:
                    st = idx.state(shown[0], t)
                    # a peek of an array or table shows elements that no card prints: not unnecessary
                    values_on_card = op == "describe" or shown[0].startswith("S")
                    if st in ("verbatim", "input") and values_on_card:
                        hits.append(("L-VISIBLE", {"op": op, "id": shown[0], "state": st}))
                    elif st == "stub":
                        hits.append(("L-STUB", {"op": op, "id": shown[0], "state": st}))
            # repeats
            norm_key = "norm_f6" if "F6" in feats else "norm"
            key = (tool, call[norm_key])
            repeat = tool not in (None, "submit_answer", "give_up") and bool(seen_calls.get(key))
            if repeat:
                earlier = seen_calls[key]
                vis = [c["turn"] for c in earlier if c["stub_turn"] is None or c["stub_turn"] > t]
                item = {"earlier_turns": [c["turn"] for c in earlier], "earlier_refused": earlier[-1]["is_error"]}
                if "P10" in feats and vis and tool == "handles" and any(_LIST_CUT.search(c["card"]) for c in earlier):
                    item["list_truncated"] = True
                hits.append(("F-REPEAT-VISIBLE" if vis else "F-REPEAT-STUBBED", item))
            elif ev.get("is_error"):
                same = [c for c in refusals if c["tool"] == tool and c["error_class"] == ec and c["sentence"] == call["sentence"]]
                if same:
                    hits.append(("F-SAME-REFUSAL", {"earlier_turns": [c["turn"] for c in same]}))
            # abandoned lineage. Under F1 (review A1 and A8, 9 Nov 2026) a call that repeats any earlier
            # accepted pack call (tool and normalised arguments) re-displays that call's handles: it
            # restarts nothing and starts no lineage (F-REPEAT-* or F-INTENT-MISMATCH code it); and a
            # refused call is no restart, as a refused call is no use (definitions.use)
            redisplay = "F1" in feats and any(key == (c["tool"], c[norm_key]) for c in pack_calls)
            restart_counts = not ("F1" in feats and (redisplay or ev.get("is_error")))
            if tool in STAGES and STAGES[tool] >= 1 and pack_calls and restart_counts:
                prev = pack_calls[-1]
                ps = STAGES.get(prev["tool"], 99)
                if "F1" in feats or "P2" in feats:
                    between = idx.calls[idx.position[(prev["turn"], prev["index"])] + 1: idx.position[(t, call["index"])] + 1]
                    if "P2" in feats:
                        used = any(idx.own_kind_use(c, h) for c in between for h in prev["produced"])
                    else:
                        used = any(h in _refs(v) for c in between for v in c["args"].values() for h in prev["produced"])
                    if "F1" not in feats:  # P2 alone keeps v0's hindsight: any later accepted own-kind use
                        used = used or any(idx.own_kind_use(c, h) for c in idx.calls[idx.position[(prev["turn"], prev["index"])] + 1:]
                                           for h in prev["produced"])
                    abandoned = not used
                else:
                    consumes = any(is_handle(v) and v in prev["produced"] for v in args.values())
                    abandoned = not consumes and not idx.call_outputs_used_later(prev, prev["turn"])
                if 1 <= ps <= 5 and STAGES[tool] <= ps and abandoned:
                    if not (key == (prev["tool"], prev[norm_key])):  # an identical re-run returns the same handles
                        item = {"previous": prev["tool"], "previous_turn": prev["turn"], "restart": tool}
                        code = "F-ABANDON"
                        if feats & {"F1", "P2", "P7"}:
                            later = idx.calls[idx.position[(t, call["index"])] + 1:]
                            item.update(abandoned_stage=ps, abandoned_status=_status_of(prev),
                                        n_frames=_status_of(prev, "n_frames") if prev["tool"] == "emsec_invert_framing" else None,
                                        used_later=any(idx.own_kind_use(c, h) for c in later for h in prev["produced"]))
                        if "P7" in feats and prev["tool"] == tool == "emsec_invert_waveform" and _status_of(prev) == "1" \
                                and all(_refs(args.get(p)) == _refs(prev["args"].get(p)) for p in ("v", "waveform")) \
                                and (args.get("variant", "auto") != prev["args"].get("variant", "auto")
                                     or _refs(args.get("L")) != _refs(prev["args"].get("L"))):
                            code = "F-RESTART-STAGE"
                            item["ambiguous"] = _status_of(prev, "ambiguous")
                        hits.append((code, item))
            # reasoning says lookup, the call is a step
            if tool in STAGES and reasoning:
                tail = re.split(r"(?<=[.!?])\s+", reasoning.strip())[-1] if reasoning.strip() else ""
                if _LOOKUP_INTENT.search(tail):
                    item = {"reasoning_last_sentence": tail[-200:], "ran": tool}
                    if "P11" in feats:
                        item["outcome"] = "repeat" if repeat else ("refused" if ev.get("is_error") else "accepted")
                    hits.append(("F-INTENT-MISMATCH", item))
            if "P11" in feats and tool == "handles" and reasoning.strip():
                tail = re.split(r"(?<=[.!?])\s+", reasoning.strip())[-1]
                said = re.findall(r"\b(describe|peek|list)\b", tail, re.IGNORECASE)
                op_sent, _ = lookup_targets(ev)
                if said and op_sent and said[-1].lower() != op_sent:
                    flags.setdefault("lookup_op_mismatch", []).append({"said": said[-1].lower(), "sent": op_sent})
            # a correction that is not applied
            if "P8" in feats:
                ignored = _ignored_correction(idx, call, open_fix, open_hint, replaced)
                codes_here = {c for c, _ in hits[call_start:]}
                if ignored is not None and not codes_here & {"F-SAME-REFUSAL", "F-REPEAT-VISIBLE", "F-REPEAT-STUBBED"}:
                    hits.append(("F-IGNORED-CORRECTION", ignored))
                    for c, e in hits[call_start:]:
                        if c == "A-VARIANT-INAPPLICABLE" and ignored.get("correction") == "refusal":
                            e["after_named_correction"] = True
                open_fix, open_hint = _advance_corrections(call, open_fix, open_hint, replaced)
            # submit and give-up
            if tool == "submit_answer" and not ev.get("is_error"):
                ans = str(args.get("answer"))
                ver = idx.verified_of(ans)
                info = idx.handles.get(ans)
                if info is not None and str(info.name or "").endswith("_alt"):
                    hits.append(("H-ALT-SWAP", {"param": "answer", "passed": ans, "passed_name": info.name,
                                                "accepted": True}))
                if ver == 0:
                    hits.append(("S-UNVERIFIED", {"answer": ans, "verified": ver, "refused": False}))
                if args.get("confirm") is True:
                    if ans in unverified_refused or ver == 0:
                        hits.append(("S-CONFIRM-UNVERIFIED", {"answer": ans, "verified": ver}))
                    else:
                        hits.append(("S-CONFIRM-NEEDLESS", {"answer": ans, "verified": ver}))
                if r.get("run_payload_right") is False:
                    hits.append(("S-WRONG-PAYLOAD", {"answer": ans, "verified": ver}))
            if tool == "give_up":
                any_verified = any(_num(o["value"]) == 1 for c in idx.calls if c["turn"] < t
                                   for o in c["outputs"].values() if o["name"] == "verified")
                hits.append(("E-GIVE-UP", {"reason": str(args.get("reason"))[:200], "any_verified_before": any_verified}))
            # bookkeeping
            seen_calls[key].append(call)
            if ev.get("is_error"):
                refusals.append(call)
            elif tool in STAGES and not redisplay:
                pack_calls.append(call)
        # -- the budget
        tools_now = {c for c in (ev.get("tool_ran") for ev in evs)}
        if "P12" in feats:
            if left_before is not None and left_before <= RESERVE and not tools_now & {"submit_answer", "give_up"}:
                hits.append(("E-BUDGET", {"signal": "calls left at or below the reserve", "calls_left": left_before,
                                          "reserve": RESERVE, "calls": sorted(str(x) for x in tools_now)}))
            elif t == last_turn and r.get("run_ended_by") == "budget":
                hits.append(("E-BUDGET", {"signal": "last turn of a budget-ended run"}))
        elif after_warning and not tools_now & {"submit_answer", "give_up"}:
            hits.append(("E-BUDGET", {"signal": "after submit-now warning", "calls": sorted(str(x) for x in tools_now)}))
        elif t == last_turn and r.get("run_ended_by") == "budget":
            hits.append(("E-BUDGET", {"signal": "last turn of a budget-ended run"}))
        for ev in evs:
            if isinstance(ev.get("calls_left"), int) and not isinstance(ev.get("calls_left"), bool):
                last_left = ev["calls_left"]
        rec = _record(r, hits, feats, flags)
        rec["refusals"] = refusal_codes
        rec["unserved_calls"] = sum(1 for ev in evs if ev.get("served_name") is False)
        out.append(rec)
        refusal_codes = []
    return out


def _stale(idx: RunIndex, call: Mapping[str, Any], refusals: Sequence[Mapping[str, Any]], p6: bool) -> dict[str, Any] | None:
    """P5: the H-STALE evidence of a call whose arguments' ancestry runs through two calls of one
    tool (for submit_answer, the answer's ancestry); None when it is one chain."""
    tool = call["tool"]
    params = ["answer"] if tool == "submit_answer" else [p for p in call["args"] if p in TOOL_PARAMS.get(str(tool), ())]
    anc: dict[str, frozenset[tuple[int, int]]] = {}
    for p in params:
        for ref in _refs(call["args"].get(p)):
            if idx.handles.get(ref) is not None:
                anc[f"{p}={ref}"] = idx.ancestors(ref)
    by_tool: dict[str, set[tuple[int, int]]] = collections.defaultdict(set)
    for keys in anc.values():
        for k in keys:
            c = idx.call_at(k)
            if c is not None:
                by_tool[str(c["tool"])].add(k)
    mixed = {tl: sorted(ks) for tl, ks in by_tool.items() if len(ks) > 1}
    if not mixed:
        return None
    stale: list[str] = []
    for tl, ks in mixed.items():
        newest = max(ks)
        for arg, a in anc.items():
            if any(k in a for k in ks if k != newest) and arg not in stale:
                stale.append(arg)
    # introduced here: no single argument's own ancestry is mixed already
    introduced = not any(len({k for k in a if (idx.call_at(k) or {}).get("tool") == tl}) > 1 for a in anc.values() for tl in mixed)
    ev: dict[str, Any] = {"tools": {tl: [k[0] for k in ks] for tl, ks in mixed.items()}, "stale": stale, "introduced": introduced}
    if p6:
        first = {pass_list(c["sentence"])[0] for c in refusals if len(pass_list(c["sentence"])) > 1}
        if any(a.split("=", 1)[1] in first for a in stale):
            ev["from_refusal_list"] = True
    return ev


def _ignored_correction(idx: RunIndex, call: Mapping[str, Any], open_fix: Mapping[str, Any] | None,
                        open_hint: Mapping[str, Any] | None, replaced: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """P8: the F-IGNORED-CORRECTION evidence of a call made while a correction is open, or None."""
    tool = call["tool"]
    t = call["turn"]
    if _visible(open_hint, t) and call["recovery_rule"] and call["recovery_rule"] == open_hint["rule"]:
        return {"correction": "hint", "how": "d: repeats the slip the hint corrected", "rule": call["recovery_rule"],
                "hint_turn": open_hint["turn"]}
    for c in replaced:  # (c): a handle an earlier correction replaced, passed again for that parameter
        if tool == c["tool"] and c["param"] and c["passed"] and c["passed"] in _refs(call["args"].get(c["param"])) \
                and c["passed"] not in c["named"]:
            return {"correction": "refusal", "how": "c: passes again a handle a correction replaced", "param": c["param"],
                    "passed": c["passed"], "named": c["named"], "correction_turn": c["turn"]}
    if open_fix is None or not _visible(open_fix, t):
        return None
    if tool in STAGES and open_fix["tool"] in STAGES and tool != open_fix["tool"]:
        return {"correction": "refusal", "how": "a: a pack call of another stage", "corrected_tool": open_fix["tool"],
                "named": open_fix["named"], "correction_turn": open_fix["turn"]}
    if tool == "handles" and not call["is_error"]:
        op, targets = lookup_targets({"arguments": call["args"], "name_sent": call["name_sent"], "card": call["card"],
                                      "is_error": False})
        hit = [h for h in targets if h in open_fix["named_roles"]] if op in ("describe", "peek") else []
        if hit:
            return {"correction": "refusal", "how": "b: a lookup of a handle the sentence named with its role", "id": hit[0],
                    "correction_turn": open_fix["turn"]}
    return None


def _advance_corrections(call: Mapping[str, Any], open_fix: dict[str, Any] | None, open_hint: dict[str, Any] | None,
                         replaced: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The corrections still open after ``call`` (P8): a refusal that names the fix opens one, which
    the next accepted pack call or the next call of the refused tool closes; a hinted card opens a
    hint correction, which the next call under the served name handles closes."""
    if open_fix is not None and (call["tool"] == open_fix["tool"] or (call["tool"] in STAGES and not call["is_error"])):
        open_fix = None
    if open_hint is not None and call["name_sent"] == "handles":
        open_hint = None
    corr = _correction(call)
    if corr is not None:
        open_fix = corr
        replaced.append(corr)
    if call["recovery_hint"] and call["recovery_rule"]:
        open_hint = {"turn": call["turn"], "rule": call["recovery_rule"], "stub_turn": call["stub_turn"]}
    return open_fix, open_hint


def primary_by_severity(error_codes: Sequence[str]) -> str | None:
    """P9: the most severe error code (outcome > blocking > wasted > minor; ties by primary order)."""
    if not error_codes:
        return None
    return min(error_codes, key=lambda c: (-SEVERITY_RANK[CODES[c].severity], PRIORITY.index(c)))


def code_cause(code: str, evidence: Sequence[Mapping[str, Any]]) -> str:
    """A coded turn's cause class: the type's, or the override an evidence flag sets (v1)."""
    for o in V1_CAUSE_OVERRIDES:
        if code in o["types"] and any(e.get(o["flag"]) for e in evidence):
            return str(o["cause"])
    return CODES[code].cause


def _record(row: Mapping[str, Any], hits: list[tuple[str, dict[str, Any]]], feats: frozenset[str] = frozenset(),
            flags: Mapping[str, Any] | None = None) -> dict[str, Any]:
    codes: list[str] = []
    evidence: dict[str, list[dict[str, Any]]] = {}
    for code, ev in hits:
        if code not in codes:
            codes.append(code)
        evidence.setdefault(code, []).append(ev)
    codes.sort(key=PRIORITY.index)
    errors = [c for c in codes if c in ERROR_CODES]
    rec = {"turn_id": turn_id(row), "arm": row.get("arm"), "run_id": row.get("run_id"), "capture": row.get("capture"),
           "track": row.get("track"), "trial": row.get("trial"), "turn": row.get("turn"),
           "codes": codes, "error_codes": errors, "error": bool(errors), "primary": errors[0] if errors else None,
           "evidence": evidence}
    if feats:
        rec["rules"] = "v1" if feats == frozenset(V1_FEATURES) else "v0+" + "+".join(sorted(feats))
        if "P9" in feats:
            rec["primary_by_severity"] = primary_by_severity(errors)
        rec["causes"] = {c: code_cause(c, evidence[c]) for c in codes}
        if flags:
            rec["flags"] = dict(flags)
    return rec


def label_turns(trace_rows: Iterable[Mapping[str, Any]], *, version: str = CODEBOOK_VERSION,
                features: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Label every turn of the given trace turn rows (any runs, any order) with the rules of
    ``version`` (``features``: an explicit feature set instead, see :func:`label_run`).

    Each record: ``turn_id``, arm, run id, capture, track, trial, turn; ``codes`` (every code that
    fired, in :data:`PRIORITY` order), ``error_codes`` (those that count as errors), ``error``,
    ``primary`` (the first error code), and ``evidence`` (code -> the signals that fired it, one
    entry per call). Rules v1 add ``rules``, ``primary_by_severity`` (P9), ``causes`` (code -> cause
    class after the evidence overrides) and, when set, ``flags`` (turn flags such as
    lookup_op_mismatch, P11). Records come back sorted by arm (:data:`ARM_ORDER`), run id and turn.
    """
    by_run: dict[tuple[Any, Any], list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in trace_rows:
        by_run[(r.get("arm"), r.get("run_id"))].append(r)
    feats = frozenset(features) if features is not None else features_of(version)
    out: list[dict[str, Any]] = []
    for key in sorted(by_run, key=lambda k: (_arm_rank(k[0]), str(k[0]), str(k[1]))):
        out.extend(label_run(by_run[key], features=feats))
    return out


def _arm_rank(arm: Any) -> int:
    return ARM_ORDER.index(arm) if arm in ARM_ORDER else len(ARM_ORDER)


# ----------------------------------------------------------------------------- counts


def _dominant(ls: Sequence[Mapping[str, Any]], top: int = 6) -> list[dict[str, Any]]:
    """The error codes with the most coded turns among ``ls`` (ties: codebook order)."""
    per: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for l in ls:
        for c in l["error_codes"]:
            per[c].append(l)
    total = sum(len(v) for v in per.values())
    ranked = sorted(per.items(), key=lambda kv: (-len(kv[1]), PRIORITY.index(kv[0])))
    return [{"code": cid, "name": CODES[cid].name, "turns": len(v), "runs": len({l["run_id"] for l in v}),
             "captures": sorted({str(l["capture"]) for l in v}),
             "share_of_error_codes": round(len(v) / total, 3) if total else None, "cause": CODES[cid].cause}
            for cid, v in ranked[:top]]


#: Codes whose evidence names the abandoned card (``previous_turn``): counted per card too (review F4).
LINEAGE_CODES: tuple[str, ...] = ("F-ABANDON", "F-RESTART-STAGE")


def lineage_counts(labels: Sequence[Mapping[str, Any]], code: str = "F-ABANDON") -> dict[str, Any]:
    """Review F4: a code of :data:`LINEAGE_CODES` per turn and per abandoned card, a card being one
    (run, previous_turn) (consecutive refused restarts keep the same most recent accepted call, so one
    card can be counted on several turns); with the abandoned tool of each card."""
    cards: dict[tuple[str, str, Any], str] = {}
    turns = 0
    for l in labels:
        for e in (l.get("evidence") or {}).get(code) or []:
            turns += 1
            cards.setdefault((str(l["arm"]), str(l["run_id"]), e.get("previous_turn")), str(e.get("previous")))
            break
    return {"turns": turns, "cards": len(cards), "runs": len({(a, r) for a, r, _ in cards}),
            "cards_by_previous_tool": dict(collections.Counter(cards.values()).most_common())}


def count_codes(labels: Sequence[Mapping[str, Any]], runs_per_arm: Mapping[str, int],
                run_rows: Sequence[Mapping[str, Any]] | None = None, *, version: str | None = None) -> dict[str, Any]:
    """Per arm and code: turns coded, runs and captures with the code, per run and per 100 runs;
    error events (turns with an error code); the dominant codes, overall and (with ``run_rows``) on
    the captures where at least one of the arm's runs was verified, so that a capture no run solves
    does not decide the ranking; the coded turns by cause class. Labels of rules v1 also give each
    code's turns as the severity-first primary (P9), causes after the evidence overrides, and the
    abandoned lineages per card (review F4)."""
    arms = sorted({str(l["arm"]) for l in labels}, key=lambda a: (_arm_rank(a), a))
    v1 = (version or ("v1" if any("rules" in l for l in labels) else "v0")) != "v0"
    types = CODEBOOK if v1 else CODEBOOK_V0
    table: dict[str, Any] = {}
    for arm in arms:
        ls = [l for l in labels if l["arm"] == arm]
        n_runs = runs_per_arm.get(arm) or len({l["run_id"] for l in ls})
        events = [l for l in ls if l["error"]]
        per_code: dict[str, Any] = {}
        for c in types:
            turns_with = [l for l in ls if c.id in l["codes"]]
            n = len(turns_with)
            per_code[c.id] = {"turns": n, "runs": len({l["run_id"] for l in turns_with}),
                              "captures": len({l["capture"] for l in turns_with}),
                              "per_run": round(n / n_runs, 4) if n_runs else None,
                              "per_100_runs": round(100 * n / n_runs, 1) if n_runs else None,
                              "primary": sum(1 for l in events if l["primary"] == c.id)}
            if v1:
                per_code[c.id]["primary_by_severity"] = sum(1 for l in events if l.get("primary_by_severity") == c.id)
        entry: dict[str, Any] = {
            "runs": n_runs, "turns": len(ls), "error_events": len(events),
            "error_events_per_100_runs": round(100 * len(events) / n_runs, 1) if n_runs else None,
            "runs_with_error": len({l["run_id"] for l in events}),
            "codes": per_code, "dominant": _dominant(events), "by_cause": _by_cause(per_code)}
        if v1:
            causes = collections.Counter(l["causes"][c] for l in ls for c in l["error_codes"] if c in (l.get("causes") or {}))
            entry["by_cause"] = {c: causes.get(c, 0) for c in CAUSE_CLASSES}
            entry["by_cause_type_default"] = _by_cause(per_code)
            entry["lineages"] = {c: lineage_counts(ls, c) for c in LINEAGE_CODES}
        if run_rows is not None:
            rr = [r for r in run_rows if str(r["arm"]) == arm]
            solved = {str(r["capture"]) for r in rr if r.get("verified")}
            unsolved = sorted({str(r["capture"]) for r in rr} - solved)
            on_solved = [l for l in events if str(l["capture"]) in solved]
            entry.update(unsolved_captures=unsolved,
                         runs_on_solved_captures=sum(1 for r in rr if str(r["capture"]) in solved),
                         error_events_on_solved_captures=len(on_solved),
                         dominant_on_solved_captures=_dominant(on_solved))
        table[arm] = entry
    return table


#: Reconciliation of the labels with the trace's run table: (run-table sum, how the labels count it).
RECONCILE: dict[str, str] = {
    "refused": "refused calls that got exactly one refusal code",
    "unserved": "calls under an unserved name (N-GARBLED + N-LOOKUP-WORD)",
    "unrecovered_http500": "R-PARSE500 turns with no recovered call",
    "capped_turns": "turns with done_reason length (R-CAP, or a capped reply whose call ran)",
    "empty_turns": "R-EMPTY + R-NO-CALL",
    "recovered_text_calls": "R-TEXT-CALL turns",
}


def reconcile(labels: Sequence[Mapping[str, Any]], run_rows: Sequence[Mapping[str, Any]],
              trace_rows: Sequence[Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Per arm, each count of :data:`RECONCILE` from the run table and from the labels, and whether
    they are equal. A refused call with no code, or a refusal that got two, makes ``refused`` fail."""
    arms = sorted({str(r["arm"]) for r in run_rows} | {str(l["arm"]) for l in labels}, key=lambda a: (_arm_rank(a), a))
    capped = collections.Counter(str(r["arm"]) for r in (trace_rows or []) if r.get("done_reason") == "length")
    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        rr = [r for r in run_rows if str(r["arm"]) == arm]
        ls = [l for l in labels if str(l["arm"]) == arm]
        refusals = [x for l in ls for x in l.get("refusals", [])]
        from_labels = {
            "refused": sum(1 for x in refusals if x["code"] is not None),
            "unserved": sum(len(l["evidence"].get("N-GARBLED", [])) + len(l["evidence"].get("N-LOOKUP-WORD", [])) for l in ls),
            "unrecovered_http500": sum(1 for l in ls if "R-PARSE500" in l["codes"]
                                       and not any(e.get("recovered") for e in l["evidence"]["R-PARSE500"])),
            "capped_turns": capped[arm] if trace_rows is not None else sum(1 for l in ls if "R-CAP" in l["codes"]),
            "empty_turns": sum(1 for l in ls if "R-EMPTY" in l["codes"] or "R-NO-CALL" in l["codes"]),
            "recovered_text_calls": sum(1 for l in ls if "R-TEXT-CALL" in l["codes"]),
        }
        entry: dict[str, Any] = {}
        for k in RECONCILE:
            want = sum(int(r.get(k) or 0) for r in rr)
            entry[k] = {"runs_table": want, "labels": from_labels[k], "equal": want == from_labels[k]}
        entry["refused_calls_without_code"] = sum(1 for x in refusals if x["code"] is None)
        entry["r_cap_turns"] = sum(1 for l in ls if "R-CAP" in l["codes"])
        out[arm] = entry
    return out


def _by_cause(per_code: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    out = {c: 0 for c in CAUSE_CLASSES}
    for cid, v in per_code.items():
        if CODES[cid].error:
            out[CODES[cid].cause] += v["turns"]
    return out


# ----------------------------------------------------------------------------- samples


def reading_sample(run_rows: Sequence[Mapping[str, Any]], n: int = 30, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """``n`` runs stratified by arm and capture, with a fixed seed.

    Each arm gets ``n`` x its share of the runs (rounded); arms with fewer distinct captures are
    filled first. Within an arm, every pick takes a capture not yet picked in that arm among those
    picked least often overall (ties broken by the seeded generator), then one of that capture's
    runs in the arm at random. So every capture appears once before any appears twice, as far as the
    arms' captures allow.
    """
    rng = random.Random(seed)
    by_arm: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in run_rows:
        by_arm[str(r["arm"])].append(r)
    arms = sorted(by_arm, key=lambda a: (_arm_rank(a), a))
    total = sum(len(v) for v in by_arm.values())
    alloc = {a: round(n * len(by_arm[a]) / total) for a in arms}
    order = sorted(arms, key=lambda a: (len({r["capture"] for r in by_arm[a]}), _arm_rank(a), a))
    count: collections.Counter[str] = collections.Counter()
    picks: list[dict[str, Any]] = []
    for a in order:
        used: set[str] = set()
        for _ in range(alloc[a]):
            caps = sorted({str(r["capture"]) for r in by_arm[a]} - used)
            if not caps:
                break
            low = min(count[c] for c in caps)
            cap = rng.choice([c for c in caps if count[c] == low])
            used.add(cap)
            count[cap] += 1
            run = rng.choice(sorted((r for r in by_arm[a] if r["capture"] == cap), key=lambda r: r["run_id"]))
            picks.append({"arm": a, "run_id": run["run_id"], "capture": cap, "track": run.get("track"),
                          "label_outcome": run.get("label_outcome"), "ended_by": run.get("ended_by")})
    picks.sort(key=lambda p: (_arm_rank(p["arm"]), p["arm"], p["run_id"]))
    return picks


def select_error_events(labels: Sequence[Mapping[str, Any]], n: int = 100, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """``n`` error events stratified by arm and by primary code, with a fixed seed.

    Strata are (arm, primary code). Each stratum's events are shuffled by the seeded generator; the
    strata are visited in a seeded order, one event per stratum per round, until ``n`` events are
    taken (a balanced allocation: every stratum gets an event before any gets a second). Each pick
    carries its stratum's size and the number taken, so a rate can be re-weighted
    (weight = stratum size / taken).
    """
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    for l in labels:
        if l["error"]:
            strata[(str(l["arm"]), str(l["primary"]))].append(l)
    keys = sorted(strata, key=lambda k: (_arm_rank(k[0]), k[0], PRIORITY.index(k[1])))
    pools = {k: rng.sample(strata[k], len(strata[k])) for k in keys}
    order = rng.sample(keys, len(keys))
    taken: dict[tuple[str, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    left = n
    while left > 0 and any(pools[k] for k in order):
        for k in order:
            if left == 0:
                break
            if pools[k]:
                taken[k].append(pools[k].pop())
                left -= 1
    picks = []
    for k in keys:
        for l in taken.get(k, []):
            picks.append({"label": l, "stratum": f"{k[0]}|{k[1]}", "stratum_size": len(strata[k]),
                          "stratum_taken": len(taken[k]), "weight": round(len(strata[k]) / len(taken[k]), 4)})
    order_ids = rng.sample(range(len(picks)), len(picks))  # blind order: not grouped by arm or code
    for pos, i in enumerate(order_ids, start=1):
        picks[i]["event_id"] = f"E{pos:03d}"
    picks.sort(key=lambda p: p["event_id"])
    return picks


def _call_view(row: Mapping[str, Any]) -> dict[str, Any]:
    evs = _events(row)
    return {"turn": row.get("turn"),
            "calls_as_sent": row.get("calls_sent") or [],
            "tool_that_ran": [e.get("tool_ran") for e in evs],
            "card": [e.get("card") for e in evs],
            "http_status": row.get("http_status"), "done_reason": row.get("done_reason"),
            "nudge_after": row.get("nudge_after")}


def event_packet(row: Mapping[str, Any], run_rows: Sequence[Mapping[str, Any]], run_row: Mapping[str, Any] | None,
                 event_id: str) -> dict[str, Any]:
    """What a person needs to label one turn, and never the rule's labels or evidence.

    The turn: reasoning, visible content, the calls as sent, the tool that ran, the card, the client's
    note, HTTP status and the raw text of a parse error, done_reason, the nudges before and after.
    The previous two turns: their calls and cards. The stub state: every earlier call's card as this
    turn's request sent it (verbatim or a keep3 stub) with the handles it produced and their output
    names. The context: context policy, reasoning kept or dropped, recovery hints, memory, budget
    left, the run's outcome (needed for a wrong submit)."""
    t = int(row.get("turn") or 0)
    rows = sorted(run_rows, key=lambda r: int(r.get("turn") or 0))
    prev = [r for r in rows if int(r.get("turn") or 0) < t][-2:]
    idx = RunIndex(rows)
    evs = _events(row)
    run_row = run_row or {}
    return {
        "event_id": event_id, "capture": row.get("capture"), "turn": t,
        "context": {"context_policy": run_row.get("context_policy"), "history_thinking": run_row.get("history_thinking"),
                    "recovery_hints": run_row.get("recovery_hints"), "memory_items": run_row.get("memory_items"),
                    "served_tools": list(TOOL_PARAMS)},
        "this_turn": {
            "nudges_before": row.get("nudges_before") or [],
            "reasoning": row.get("reasoning") or "", "content": row.get("content") or "",
            "done_reason": row.get("done_reason"), "http_status": row.get("http_status"),
            "parse_error_raw": row.get("parse_error_raw"),
            "calls_as_sent": row.get("calls_sent") or [],
            "tool_that_ran": [e.get("tool_ran") for e in evs],
            "arguments_run": [e.get("arguments") for e in evs],
            "card": [e.get("card") for e in evs],
            "client_note": row.get("client_note"),
            "calls_left_after": [e.get("calls_left") for e in evs],
            "nudge_after": row.get("nudge_after")},
        "previous_turns": [_call_view(r) for r in prev],
        "stub_state": {"req_stubs": row.get("req_stubs"), "req_cards_verbatim": row.get("req_cards_verbatim"),
                       "stub_shows_output_names": run_row.get("context_policy") == "keep3_named",
                       "cards": idx.stub_snapshot(t)},
        "run_outcome": {"verified": row.get("run_verified"), "payload_right": row.get("run_payload_right"),
                        "ended_by": row.get("run_ended_by"), "turns": row.get("run_turns")},
        "your_labels": {"codes": [], "primary": None, "cause": None, "notes": ""},
    }


# ----------------------------------------------------------------------------- the codebook as data


def codebook_json(labels: Sequence[Mapping[str, Any]], reading: Sequence[Mapping[str, Any]], seed: int,
                  version: str = "v0") -> dict[str, Any]:
    """The codebook as data: the types (with two example turn ids each, preferring turns of the
    reading sample, then the seeded order) and the fire counts over all labelled turns. Version v1
    also carries the v1 definitions, the severity order, the cause overrides, each type's changes
    against v0 (proposal ids and review fixes) and the per-card lineage counts."""
    if version != "v0":
        return _codebook_json_v1(labels, reading, seed)
    rng = random.Random(seed)
    in_reading = {(p["arm"], p["run_id"]) for p in reading}
    types = []
    for c in CODEBOOK_V0:
        fired = [l for l in labels if c.id in l["codes"]]
        first = [l["turn_id"] for l in fired if (l["arm"], l["run_id"]) in in_reading]
        rest = [l["turn_id"] for l in fired if (l["arm"], l["run_id"]) not in in_reading]
        rng.shuffle(first)
        rng.shuffle(rest)
        candidates = first + rest
        ex = candidates[:1]
        # the second example from another run when there is one
        other_run = [tid for tid in candidates[1:] if ex and tid.rsplit("/", 1)[0] != ex[0].rsplit("/", 1)[0]]
        ex += (other_run or candidates[1:])[:1]
        types.append({**asdict(c), "examples": ex,
                      "examples_from_reading_sample": [e for e in ex if tuple(e.split("/")[:2]) in in_reading],
                      "turns_coded": len(fired), "runs_coded": len({(l["arm"], l["run_id"]) for l in fired})})
    return {"codebook_version": "v0", "unit": "turn (one model request and its reply)",
            "scope": "tool-choice errors of mode-M runs on emsec 0.3.1 (gpt-oss:20b)",
            "cause_classes": list(CAUSE_CLASSES), "severities": list(SEVERITIES),
            "multi_label": True, "primary_order": list(PRIORITY_V0), "seed": seed,
            "reading_sample": list(reading), "types": types, "module_sha256": module_sha256()}


def _codebook_json_v1(labels: Sequence[Mapping[str, Any]], reading: Sequence[Mapping[str, Any]], seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    in_reading = {(p["arm"], p["run_id"]) for p in reading}
    types = []
    for c in CODEBOOK:
        fired = [l for l in labels if c.id in l["codes"]]
        first = [l["turn_id"] for l in fired if (l["arm"], l["run_id"]) in in_reading]
        rest = [l["turn_id"] for l in fired if (l["arm"], l["run_id"]) not in in_reading]
        rng.shuffle(first)
        rng.shuffle(rest)
        candidates = first + rest
        ex = candidates[:1]
        other_run = [tid for tid in candidates[1:] if ex and tid.rsplit("/", 1)[0] != ex[0].rsplit("/", 1)[0]]
        ex += (other_run or candidates[1:])[:1]
        entry = {**asdict(c), "examples": ex,
                 "examples_from_reading_sample": [e for e in ex if tuple(e.split("/")[:2]) in in_reading],
                 "turns_coded": len(fired), "runs_coded": len({(l["arm"], l["run_id"]) for l in fired}),
                 "primary_coded": sum(1 for l in fired if l["primary"] == c.id),
                 "primary_by_severity_coded": sum(1 for l in fired if l.get("primary_by_severity") == c.id),
                 "v1_changes": V1_CHANGES.get(c.id, [])}
        if c.id in LINEAGE_CODES:
            entry["cards_coded"] = lineage_counts(labels, c.id)["cards"]
        types.append(entry)
    return {"codebook_version": "v1", "unit": "turn (one model request and its reply)",
            "scope": "tool-choice errors of mode-M runs on emsec 0.3.1 (gpt-oss:20b)",
            "cause_classes": list(CAUSE_CLASSES), "severities": list(SEVERITIES),
            "multi_label": True, "primary_order": list(PRIORITY), "seed": seed,
            "status": ("Codebook v1 as the rule labeller applies it (insure_eval.codebook --rules v1): the definitions of "
                       "runs/traces-9nov/codebook/codebook_v1.json with the review fixes F1, F5 and F6; turns_coded and runs_coded "
                       "are v1 counts."),
            "definitions": V1_DEFINITIONS, "severity_rank": SEVERITY_RANK, "cause_to_localizer_roots": CAUSE_TO_LOCALIZER_ROOTS,
            "cause_overrides": V1_CAUSE_OVERRIDES, "features": V1_FEATURES,
            "reading_sample": list(reading), "types": types, "module_sha256": module_sha256()}


# ----------------------------------------------------------------------------- turn-1 draws


def turn1_draws(batch_dirs: Sequence[Path], arms: Sequence[str]) -> dict[str, Any]:
    """Whether a turn-1 cap (R-CAP) is a property of the arm or of the draw.

    Turn 1 has no history, so its request body is the same in every arm of a paired batch; the
    chat template also renders the server's date. For each run id seen in two arms this compares
    the turn-1 request bodies (sorted JSON), the date the template rendered
    (:func:`insure_eval.harmony_tokens.server_date`) and the reply's done_reason. Reads each run's
    ``model_io.jsonl.gz`` (last attempt)."""
    from insure_core.transcripts import MODEL_IO_GZ, load_model_io
    from insure_eval.harmony_tokens import server_date

    per_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for arm, bdir in zip(arms, batch_dirs):
        runs: dict[str, dict[str, Any]] = {}
        for run_dir in sorted(p.parent for p in Path(bdir).glob(f"*/{MODEL_IO_GZ}")):
            recs = list(load_model_io(run_dir))
            if not recs:
                continue
            last = max(int(r.get("attempt") or 1) for r in recs)
            first = [r for r in recs if int(r.get("attempt") or 1) == last and r.get("turn") == 1]
            if not first:
                continue
            rec = first[-1]
            resp = rec.get("response") if isinstance(rec.get("response"), dict) else {}
            runs[run_dir.name] = {
                "body_sha256": "sha256:" + hashlib.sha256(json.dumps(rec.get("request"), sort_keys=True).encode("utf-8")).hexdigest(),
                "date": str(server_date(rec.get("t_sent_utc"))), "done_reason": resp.get("done_reason"),
                "eval_count": resp.get("eval_count")}
        per_arm[arm] = runs
    pairs: dict[str, Any] = {}
    names = list(per_arm)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = sorted(set(per_arm[a]) & set(per_arm[b]))
            same_body = [k for k in common if per_arm[a][k]["body_sha256"] == per_arm[b][k]["body_sha256"]]
            same_date = [k for k in same_body if per_arm[a][k]["date"] == per_arm[b][k]["date"]]
            diff_date = [k for k in same_body if per_arm[a][k]["date"] != per_arm[b][k]["date"]]
            pairs[f"{a}|{b}"] = {
                "runs": len(common), "identical_turn1_body": len(same_body),
                "same_date": len(same_date),
                "same_date_same_done_reason": sum(per_arm[a][k]["done_reason"] == per_arm[b][k]["done_reason"] for k in same_date),
                "different_date": len(diff_date),
                "different_date_same_done_reason": sum(per_arm[a][k]["done_reason"] == per_arm[b][k]["done_reason"] for k in diff_date)}
    return {"arms": {a: {"runs": len(v), "turn1_capped": sum(1 for x in v.values() if x["done_reason"] == "length"),
                         "dates": dict(collections.Counter(x["date"] for x in v.values()))} for a, v in per_arm.items()},
            "pairs": pairs}


# ----------------------------------------------------------------------------- files


def module_sha256() -> str:
    return "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_traces(traces_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """The turn rows and run rows of every arm in a traces folder (its manifest's batches; else every
    ``<arm>.turns.jsonl``)."""
    manifest = traces_dir / "manifest.json"
    arms: list[str] = []
    if manifest.is_file():
        arms = list(json.loads(manifest.read_text(encoding="utf-8")).get("batches", {}))
    if not arms:
        arms = sorted(p.name[: -len(".turns.jsonl")] for p in traces_dir.glob("*.turns.jsonl"))
    turns: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for a in arms:
        turns += read_jsonl(traces_dir / f"{a}.turns.jsonl")
        runs += read_jsonl(traces_dir / f"{a}.runs.jsonl")
    return turns, runs, arms


def check_against_handles(traces_dir: Path, arms: Sequence[str], turns: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Compare the handle index rebuilt from the turn rows with the trace's handle table: producing
    tool, output name and producing turn of every tool output."""
    by_run: dict[tuple[str, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in turns:
        by_run[(str(r["arm"]), str(r["run_id"]))].append(r)
    agree = differ = 0
    for a in arms:
        path = traces_dir / f"{a}.handles.jsonl"
        if not path.is_file():
            continue
        idxs: dict[str, RunIndex] = {}
        for h in read_jsonl(path):
            if h.get("origin") != "tool":
                continue
            rid = str(h["run_id"])
            if rid not in idxs:
                idxs[rid] = RunIndex(by_run[(a, rid)])
            info = idxs[rid].handles.get(h["handle"])
            if info and info.tool == h["producing_tool"] and info.name == h["output_name"] and info.turn == h["turn_produced"]:
                agree += 1
            else:
                differ += 1
    return {"agree": agree, "differ": differ}


def _csv_cell(v: Any) -> Any:
    if isinstance(v, (list, dict)):
        v = json.dumps(v, ensure_ascii=False)
    return v


# ----------------------------------------------------------------------------- re-labelled samples, agreement, ablation

#: The key fields an earlier sample keeps when its events are re-labelled.
SAMPLE_FIELDS: tuple[str, ...] = ("event_id", "turn_id", "arm", "run_id", "turn", "stratum", "stratum_size", "stratum_taken",
                                  "weight")


def relabel_sample(key_rows: Sequence[Mapping[str, Any]], labels: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The events of an earlier double-labelling sample (same event ids, strata and weights) with the
    given labels' codes; the earlier rule labels stay beside them as ``primary_before`` and
    ``codes_before``. Raises ``KeyError`` for an event whose turn the labels do not have."""
    by_tid = {l["turn_id"]: l for l in labels}
    out = []
    for k in key_rows:
        l = by_tid[k["turn_id"]]
        out.append({**{f: k.get(f) for f in SAMPLE_FIELDS}, "primary": l["primary"],
                    "primary_by_severity": l.get("primary_by_severity"), "codes": l["codes"], "error_codes": l["error_codes"],
                    "causes": l.get("causes"), "evidence": l["evidence"],
                    "primary_before": k.get("primary"), "codes_before": k.get("codes")})
    return out


def sample_agreement(key_rows: Sequence[Mapping[str, Any]], l2_rows: Sequence[Mapping[str, Any]],
                     resolutions: Mapping[str, Any] | None = None, *, n_boot: int = 2000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Cohen's kappa of the rule primaries of a (re-labelled) sample against the second labeller's,
    with a bootstrap interval (:mod:`insure_eval.label_agreement`); a turn the rules no longer code is
    the category ``none``. Also against the adjudicated primary (the second labeller's, or the
    resolution's ``adjudicated_primary`` where one exists), and for the severity-first primary."""
    from insure_eval import label_agreement as la

    l2 = {r["event_id"]: r for r in l2_rows}
    res = (resolutions or {}).get("resolutions", {}) if resolutions else {}
    rows = [k for k in key_rows if k["event_id"] in l2]
    if len(rows) != len(key_rows) or len(l2) != len(key_rows):
        raise ValueError("the sample key and the second labeller's file cover different events")

    def block(rule_field: str, ref: str) -> dict[str, Any]:
        pairs = []
        for k in rows:
            r2 = l2[k["event_id"]]
            other = (res.get(k["event_id"], {}).get("adjudicated_primary") or r2["primary"]) if ref == "adjudicated" else r2["primary"]
            pairs.append((str(k.get(rule_field) or "none"), str(other)))
        w = [float(k.get("weight") or 1.0) for k in rows]
        kap = la.cohen_kappa(pairs)
        kw = la.cohen_kappa(pairs, w)
        return {"agree": sum(1 for a, b in pairs if a == b), "n": len(pairs), "kappa": kap["kappa"],
                "kappa_ci95_bootstrap": la.bootstrap_kappa(pairs, None, n_boot, seed), "kappa_weighted": kw["kappa"],
                "disagreements": [{"event_id": k["event_id"], "turn_id": k["turn_id"], "rule": a, "reference": b}
                                  for k, (a, b) in zip(rows, pairs) if a != b]}

    changed = [{"event_id": k["event_id"], "turn_id": k["turn_id"], "before": k.get("primary_before"), "after": k.get("primary")}
               for k in rows if k.get("primary_before") is not None and k.get("primary_before") != k.get("primary")]
    return {"events": len(rows), "primary_vs_labeller2": block("primary", "labeller2"),
            "primary_vs_adjudicated": block("primary", "adjudicated"),
            "primary_by_severity_vs_labeller2": block("primary_by_severity", "labeller2") if any("primary_by_severity" in k for k in rows) else None,
            "primary_changed_from_before": changed,
            "note": ("the second labeller coded these events with codebook v0 (its proposals P1 to P12 written beside); "
                     "'adjudicated' takes the resolution's adjudicated_primary where the resolutions file gives one")}


#: The codes v1 adds or widens, which the double-labelling sample barely covers (review A9).
V1_SUPPLEMENT_CODES: tuple[str, ...] = ("H-STALE", "F-IGNORED-CORRECTION", "F-RESTART-STAGE")
#: What the v0-coded agreement says about v1 (agreement_v1.json ``note_v1``; review A9).
V1_AGREEMENT_NOTE = ("rules v1: this agreement is on the sampled events only, against a second labeller who coded with v0. "
                     "It is not a bound for v1: the error turns v1 adds are outside the sample, and a second labeller coding "
                     "with v1 need not agree more (v1_coverage). The supplementary sample (sample_v1_supplement*.jsonl) is for "
                     "a second labeller coding with v1, before the v1 counts are relied on.")


def v1_coverage(v1: Sequence[Mapping[str, Any]], v0: Sequence[Mapping[str, Any]], key_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How much of what v1 adds a sample covers: the error turns only v1 codes, and the turns and
    primaries of each :data:`V1_SUPPLEMENT_CODES` code, with how many of each are in the sample."""
    v0_err = {l["turn_id"] for l in v0 if l["error"]}
    sampled = {k["turn_id"] for k in key_rows}
    only = [l for l in v1 if l["error"] and l["turn_id"] not in v0_err]
    codes = {}
    for c in V1_SUPPLEMENT_CODES:
        turns = [l for l in v1 if c in l["codes"]]
        prim = [l for l in turns if l["primary"] == c]
        codes[c] = {"turns": len(turns), "turns_sampled": sum(1 for l in turns if l["turn_id"] in sampled),
                    "primaries": len(prim), "primaries_sampled": sum(1 for l in prim if l["turn_id"] in sampled)}
    return {"v1_only_error_turns": len(only), "v1_only_in_sample": sum(1 for l in only if l["turn_id"] in sampled),
            "codes": codes}


def v1_supplement(v1: Sequence[Mapping[str, Any]], v0: Sequence[Mapping[str, Any]], key_rows: Sequence[Mapping[str, Any]],
                  *, n: int, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """A supplementary double-labelling sample for a second labeller coding with v1 (review A9): the
    turns not in the earlier sample that are errors only under v1 (stratum ``v1-only <primary>``) or
    carry a :data:`V1_SUPPLEMENT_CODES` code (stratum ``<code>``). All of them when there are at most
    ``n``; otherwise a seeded draw that takes from every stratum in turn. Each event has its
    stratum's size, the number taken and the weight size / taken; ids S001, S002, ..."""
    v0_err = {l["turn_id"] for l in v0 if l["error"]}
    sampled = {k["turn_id"] for k in key_rows}
    strata: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for l in v1:
        if l["turn_id"] in sampled or not l["error"]:
            continue
        code = next((c for c in V1_SUPPLEMENT_CODES if c in l["codes"]), None)
        if code is not None:
            strata[code].append(l)
        elif l["turn_id"] not in v0_err:
            strata[f"v1-only {l['primary']}"].append(l)
    rng = random.Random(seed)
    pools = {s: rng.sample(ls, len(ls)) for s, ls in sorted(strata.items())}
    taken: dict[str, list[Mapping[str, Any]]] = {s: [] for s in pools}
    total = sum(len(v) for v in pools.values())
    while sum(len(v) for v in taken.values()) < min(n, total):
        for s, pool in pools.items():
            if pool and sum(len(v) for v in taken.values()) < min(n, total):
                taken[s].append(pool.pop())
    out = []
    for s in sorted(taken):
        for l in sorted(taken[s], key=lambda x: str(x["turn_id"])):
            size, k = len(strata[s]), len(taken[s])
            out.append({"turn_id": l["turn_id"], "arm": l["arm"], "run_id": l["run_id"], "turn": l["turn"], "stratum": s,
                        "stratum_size": size, "stratum_taken": k, "weight": round(size / k, 4), "primary": l["primary"],
                        "primary_by_severity": l.get("primary_by_severity"), "codes": l["codes"],
                        "error_codes": l["error_codes"], "evidence": l["evidence"]})
    for i, e in enumerate(out, 1):
        e["event_id"] = f"S{i:03d}"
    return out


#: Features that need another one to act (P6 flags H-STALE evidence, which P5 codes).
FEATURE_NEEDS: dict[str, tuple[str, ...]] = {"P6": ("P5",)}


def ablation(turns: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> dict[str, Any]:
    """Rules v0, v0 with each v1 feature alone (and what it needs, :data:`FEATURE_NEEDS`), and v1:
    per arm the error events and the turns of every code whose count any of them changes."""
    def summary(ls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm in arms:
            la_ = [l for l in ls if l["arm"] == arm]
            out[arm] = {"error_events": sum(1 for l in la_ if l["error"]),
                        "codes": dict(collections.Counter(c for l in la_ for c in l["codes"]))}
        return out

    sets = {"v0": frozenset(), **{f: frozenset({f, *FEATURE_NEEDS.get(f, ())}) for f in V1_FEATURES}, "v1": frozenset(V1_FEATURES)}
    res = {name: summary(label_turns(turns, features=fs)) for name, fs in sets.items()}
    base = res["v0"]
    changed = sorted({c for name, s in res.items() for arm in arms for c in set(s[arm]["codes"]) | set(base[arm]["codes"])
                      if s[arm]["codes"].get(c, 0) != base[arm]["codes"].get(c, 0)}, key=PRIORITY.index)
    rows = {name: {arm: {"error_events": s[arm]["error_events"], **{c: s[arm]["codes"].get(c, 0) for c in changed}} for arm in arms}
            for name, s in res.items()}
    return {"features": {name: sorted(fs) for name, fs in sets.items()}, "codes_changed": changed, "per_rule_set": rows,
            "note": "each row is v0 with that feature alone (P6 with P5); v1 has every feature; codes are turns coded"}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m insure_eval.codebook", description=__doc__.split("\n\n")[0])
    ap.add_argument("traces_dir", help="a folder written by python -m insure_eval.traces")
    ap.add_argument("--out", required=True, help="output folder for the labels, counts and samples")
    ap.add_argument("--codebook-out", help="also write the codebook as JSON to this path")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--events", type=int, default=100, help="error events to sample for double labelling")
    ap.add_argument("--reading", type=int, default=30, help="runs in the reading sample")
    ap.add_argument("--turn1-batches", nargs="+", help="batch folders to compare turn-1 bodies, dates and caps across "
                                                       "(writes turn1_draws.json)")
    ap.add_argument("--turn1-arms", nargs="+", help="arm names for --turn1-batches (default: the folder names)")
    ap.add_argument("--rules", choices=RULE_VERSIONS, default=CODEBOOK_VERSION,
                    help="rule set (default v1; v0 reproduces the Week 12 labels)")
    ap.add_argument("--sample-key", help="re-label the events of this earlier sample100_key.jsonl instead of drawing a sample")
    ap.add_argument("--labeller2", help="the second labeller's labels of those events (writes agreement_<rules>.json)")
    ap.add_argument("--resolutions", help="the second labeller's resolutions (adjudicated primaries)")
    ap.add_argument("--ablation", action="store_true", help="also label with v0 plus each v1 feature alone (ablation.json)")
    ap.add_argument("--v1-supplement", type=int, default=0, metavar="N",
                    help="rules v1: also draw up to N events v1 adds, outside the sample, for a second labeller coding "
                         "with v1 (sample_v1_supplement.jsonl and its key)")
    a = ap.parse_args(argv)
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    tdir = Path(a.traces_dir)
    if not tdir.is_dir():
        print(f"not a folder: {tdir}", file=sys.stderr)
        return 2
    turns, runs, arms = load_traces(tdir)
    if not turns:
        print(f"no turn rows in {tdir}", file=sys.stderr)
        return 2
    for p in (a.sample_key, a.labeller2, a.resolutions):
        if p and not Path(p).is_file():
            print(f"missing file: {p}", file=sys.stderr)
            return 2
    if a.labeller2 and not a.sample_key:
        print("--labeller2 needs --sample-key (the events it labelled)", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    labels = label_turns(turns, version=a.rules)
    runs_per_arm = collections.Counter(str(r["arm"]) for r in runs)
    counts = count_codes(labels, runs_per_arm, runs, version=a.rules)
    reading = reading_sample(runs, n=a.reading, seed=a.seed)
    events = select_error_events(labels, n=a.events, seed=a.seed)
    rows_by_run: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in turns:
        rows_by_run[(str(r["arm"]), str(r["run_id"]))].append(r)
    run_by_key = {(str(r["arm"]), str(r["run_id"])): r for r in runs}
    row_by_tid = {turn_id(r): r for r in turns}

    write_jsonl(out / "labels.jsonl", labels)
    v1 = a.rules != "v0"
    with (out / "labels.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["turn_id", "arm", "run_id", "capture", "track", "trial", "turn", "error", "primary", "codes", "error_codes",
                    *(["primary_by_severity"] if v1 else [])])
        for l in labels:
            w.writerow([l["turn_id"], l["arm"], l["run_id"], l["capture"], l["track"], l["trial"], l["turn"],
                        l["error"], l["primary"] or "", " ".join(l["codes"]), " ".join(l["error_codes"]),
                        *([l.get("primary_by_severity") or ""] if v1 else [])])
    (out / "counts.json").write_text(json.dumps(counts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "counts.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "name", "group", "cause", "severity", "error",
                    *[f"{arm}:{k}" for arm in counts for k in ("turns", "runs", "per_100_runs")], "all:turns"])
        for c in codebook_types(a.rules):
            cells = [counts[arm]["codes"][c.id][k] for arm in counts for k in ("turns", "runs", "per_100_runs")]
            w.writerow([c.id, c.name, c.group, c.cause, c.severity, c.error, *cells,
                        sum(counts[arm]["codes"][c.id]["turns"] for arm in counts)])
        w.writerow(["ERROR_EVENTS", "turns with an error code", "", "", "", "",
                    *[x for arm in counts for x in (counts[arm]["error_events"], counts[arm]["runs_with_error"],
                                                    counts[arm]["error_events_per_100_runs"])],
                    sum(counts[arm]["error_events"] for arm in counts)])
    packets, keys = [], []
    if a.sample_key:
        keys = relabel_sample(read_jsonl(Path(a.sample_key)), labels)
        for k in keys:
            row = row_by_tid[k["turn_id"]]
            rk = (str(k["arm"]), str(k["run_id"]))
            packets.append(event_packet(row, rows_by_run[rk], run_by_key.get(rk), str(k["event_id"])))
    else:
        for p in events:
            l = p["label"]
            row = row_by_tid[l["turn_id"]]
            k = (str(l["arm"]), str(l["run_id"]))
            packets.append(event_packet(row, rows_by_run[k], run_by_key.get(k), p["event_id"]))
            keys.append({"event_id": p["event_id"], "turn_id": l["turn_id"], "arm": l["arm"], "run_id": l["run_id"],
                         "turn": l["turn"], "stratum": p["stratum"], "stratum_size": p["stratum_size"],
                         "stratum_taken": p["stratum_taken"], "weight": p["weight"], "primary": l["primary"],
                         "codes": l["codes"], "error_codes": l["error_codes"], "evidence": l["evidence"],
                         **({"primary_by_severity": l.get("primary_by_severity")} if v1 else {})})
    write_jsonl(out / "sample100.jsonl", packets)
    write_jsonl(out / "sample100_key.jsonl", keys)
    v0_labels = label_turns(turns, version="v0") if v1 and (a.labeller2 or a.v1_supplement > 0) else None
    supplement: list[dict[str, Any]] = []
    if v0_labels is not None and a.v1_supplement > 0:
        supplement = v1_supplement(labels, v0_labels, keys, n=a.v1_supplement, seed=a.seed)
        write_jsonl(out / "sample_v1_supplement.jsonl",
                    [event_packet(row_by_tid[k["turn_id"]], rows_by_run[(str(k["arm"]), str(k["run_id"]))],
                                  run_by_key.get((str(k["arm"]), str(k["run_id"]))), k["event_id"]) for k in supplement])
        write_jsonl(out / "sample_v1_supplement_key.jsonl", supplement)
    agreement = None
    if a.labeller2:
        res_doc = json.loads(Path(a.resolutions).read_text(encoding="utf-8")) if a.resolutions else None
        agreement = sample_agreement(keys, read_jsonl(Path(a.labeller2)), res_doc, seed=a.seed)
        agreement["inputs"] = {"sample_key": str(Path(a.sample_key).resolve()), "labeller2": str(Path(a.labeller2).resolve()),
                               "resolutions": str(Path(a.resolutions).resolve()) if a.resolutions else None,
                               "rules": a.rules}
        if v0_labels is not None:
            agreement["note_v1"] = V1_AGREEMENT_NOTE
            agreement["v1_coverage"] = v1_coverage(labels, v0_labels, keys)
        (out / f"agreement_{a.rules}.json").write_text(json.dumps(agreement, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    abl = ablation(turns, arms) if a.ablation else None
    if abl is not None:
        (out / "ablation.json").write_text(json.dumps(abl, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "reading_sample30.json").write_text(json.dumps({"seed": a.seed, "n": len(reading), "runs": reading},
                                                          indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    handle_check = check_against_handles(tdir, arms, turns)
    recon = reconcile(labels, runs, turns)
    (out / "reconcile.json").write_text(json.dumps(recon, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    recon_ok = all(v["equal"] for e in recon.values() for k, v in e.items() if isinstance(v, dict)) and \
        not any(e["refused_calls_without_code"] for e in recon.values())
    tmanifest = tdir / "manifest.json"
    manifest = {
        "codebook_version": a.rules, "module_sha256": module_sha256(), "seed": a.seed,
        "traces_dir": str(tdir.resolve()),
        "traces_manifest_sha256": ("sha256:" + hashlib.sha256(tmanifest.read_bytes()).hexdigest()) if tmanifest.is_file() else None,
        "arms": arms, "runs": len(runs), "turns_labelled": len(labels),
        "error_events": sum(1 for l in labels if l["error"]),
        "sample_events": len(packets),
        "sample_strata": len({k["stratum"] for k in keys}) if a.sample_key else len({p["stratum"] for p in events}),
        "reading_runs": len(reading), "handle_index_vs_trace_handles": handle_check,
        "reconcile_with_run_table": "pass" if recon_ok else "FAIL",
        "context_policy_by_arm": {arm: sorted({str(r.get("context_policy")) for r in runs if r["arm"] == arm}) for arm in arms},
        "files": ["labels.jsonl", "labels.csv", "counts.json", "counts.csv", "sample100.jsonl",
                  "sample100_key.jsonl", "reading_sample30.json", "reconcile.json", "manifest.json"],
    }
    if v1:
        manifest["features"] = sorted(features_of(a.rules), key=lambda f: (f[0], int(f[1:])))
    if a.sample_key:
        manifest["sample_from"] = str(Path(a.sample_key).resolve())
    if agreement is not None:
        manifest["files"].append(f"agreement_{a.rules}.json")
        manifest["agreement"] = {k: {"agree": agreement[k]["agree"], "n": agreement[k]["n"], "kappa": round(agreement[k]["kappa"], 4)}
                                 for k in ("primary_vs_labeller2", "primary_vs_adjudicated", "primary_by_severity_vs_labeller2")
                                 if agreement.get(k)}
    if abl is not None:
        manifest["files"].append("ablation.json")
    if supplement:
        manifest["files"] += ["sample_v1_supplement.jsonl", "sample_v1_supplement_key.jsonl"]
        manifest["v1_supplement"] = {"events": len(supplement), "strata": dict(collections.Counter(k["stratum"] for k in supplement))}
    if a.turn1_batches:
        t1_dirs = [Path(d) for d in a.turn1_batches]
        t1_arms = list(a.turn1_arms) if a.turn1_arms else [d.name for d in t1_dirs]
        if len(t1_arms) != len(t1_dirs) or any(not d.is_dir() for d in t1_dirs):
            print("--turn1-batches: a folder is missing or --turn1-arms does not name one arm per folder", file=sys.stderr)
            return 2
        draws = turn1_draws(t1_dirs, t1_arms)
        (out / "turn1_draws.json").write_text(json.dumps(draws, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest["files"].append("turn1_draws.json")
        manifest["turn1_draws"] = {k: v for k, v in draws["pairs"].items()}
    if a.codebook_out:
        cb = codebook_json(labels, reading, a.seed, a.rules)
        cpath = Path(a.codebook_out)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(cb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest["codebook_out"] = str(cpath.resolve())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"rules {a.rules}: labelled {len(labels)} turns of {len(runs)} runs in {len(arms)} arms; "
          f"{manifest['error_events']} error events; sample {len(packets)} events in {manifest['sample_strata']} strata")
    if agreement is not None:
        for k, v in manifest["agreement"].items():
            print(f"  agreement {k}: {v['agree']}/{v['n']}, kappa {v['kappa']}")
        if agreement.get("v1_coverage"):
            cov = agreement["v1_coverage"]
            print(f"  v1 coverage of the sample: {cov['v1_only_in_sample']} of {cov['v1_only_error_turns']} v1-only error turns; "
                  + ", ".join(f"{c} {x['turns_sampled']}/{x['turns']} turns" for c, x in cov["codes"].items()))
    if supplement:
        print(f"  v1 supplement for a second labeller coding with v1: {len(supplement)} events in "
              f"{len(manifest['v1_supplement']['strata'])} strata")
    print(f"handle index vs trace handle table: {handle_check['agree']} agree, {handle_check['differ']} differ")
    print(f"reconcile with the run table ({', '.join(RECONCILE)}): {manifest['reconcile_with_run_table']}")
    for arm, v in counts.items():
        dom = ", ".join(f"{d['code']} {d['turns']}" for d in v["dominant"][:4])
        print(f"  {arm}: {v['runs']} runs, {v['error_events']} error events "
              f"({v['error_events_per_100_runs']} per 100 runs); top: {dom}")
        if v.get("unsolved_captures"):
            dom = ", ".join(f"{d['code']} {d['turns']}/{d['runs']} runs" for d in v["dominant_on_solved_captures"][:4])
            print(f"      without {', '.join(v['unsolved_captures'])} (no run verified): {dom}")
    return 0 if recon_ok and not handle_check["differ"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
