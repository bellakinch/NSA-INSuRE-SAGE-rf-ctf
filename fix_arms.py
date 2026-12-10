"""Pre-registered analysis of the Week 13 client-fix arm (9 Nov 2026).

Usage (from the framework folder; the plan is configs/week13-9nov/PREREG-fix-client.json)::

    # 1. trace tables and codebook v1 labels of every arm (exit 0 required for both)
    .venv\\Scripts\\python.exe -m insure_eval.traces runs\\names-io-11oct\\M-named runs\\week13-9nov\\NAMED-rerun `
        runs\\week13-9nov\\FIX-client --out runs\\week13-9nov\\fix-client\\traces
    .venv\\Scripts\\python.exe -m insure_eval.codebook runs\\week13-9nov\\fix-client\\traces `
        --out runs\\week13-9nov\\fix-client\\labels --rules v1
    # 2. the analysis (--control only when the named arm was re-run interleaved with FIX-client)
    .venv\\Scripts\\python.exe -m insure_eval.fix_arms --a runs\\names-io-11oct\\M-named --b runs\\week13-9nov\\FIX-client `
        --control runs\\week13-9nov\\NAMED-rerun --labels-file runs\\week13-9nov\\fix-client\\labels\\labels.jsonl `
        --json runs\\week13-9nov\\fix-client\\analysis.json --md runs\\week13-9nov\\fix-client\\analysis.md

Why a module of its own. :mod:`insure_eval.arms` and :mod:`insure_eval.arms_plan` are frozen (their
normalised-text sha256 values are registered in the 11 and 12 October PREREGs; tests fail on any
edit). The fix-client plan has a binary primary (runs whose turn-1 reply was cut at the cap,
exact McNemar), endpoints from the codebook v1 labels, and a treatment that changes the system
prompt (the one-step line), so the prompt check must allow exactly that line. This module reuses
both libraries unchanged:

* **per-run facts** (:func:`run_extra`, through ``arms.load_arm``'s ``extra`` hook), from the last
  attempt:

  - ``turn1_capped``: turn 1's reply reached ``num_predict`` (``TurnRecord.finish_reason ==
    "length"``; the codebook's R-CAP at turn 1); ``capped_turns``: any turn;
  - ``turn1_tokens_out``: turn 1's ``completion_tokens``;
  - ``error_events``: the run's turns that codebook v1 labels as an error (``error`` true in
    labels.jsonl); ``alt_or_nonexistent``: its turns coded H-ALT-SWAP or H-NONEXISTENT, the two
    errors the name-first card targets;
  - ``refused_unknown_handle``: refused calls of class ``unknown_handle``;
  - ``list_cards_cut``: handles-list cards cut at the card limit (``(+N more)`` or ``(+N older``);
  - the facts of :func:`insure_eval.arms_plan.plan_facts` (lookup words, handles calls, hints,
    kind_mismatch refusals);
  - ``system_core_sha256``: the system prompt with part 4 (memory) cut off and the one-step line
    taken out once when the header says ``one_step`` (None without a model I/O log).

* **the plan** (:data:`PLAN`): primary ``turn1_capped`` FIX-client against M-named (B - A), exact
  McNemar; secondary (Holm across 7): interface errors, error events, tokens out (exact), tokens in
  (exact), wall time, turns, alt swaps + nonexistent handles, each by the exact cluster-level
  signed-rank test on the 18 capture means; safety: verified and payload right (McNemar,
  Clopper-Pearson); sensitivity of the primary: img_24 left out, per track; mechanism counts,
  descriptive.

* **the concurrent control** (``--control``, when the named arm was re-run interleaved with
  FIX-client): the same primary and secondaries of FIX-client against the re-run (a pre-registered
  sensitivity analysis of the primary), and the re-run against M-named on the primary and on
  interface errors (the draw-to-draw and drift check of the sequential comparison).

Everything else (pairing by (case_id, trial), last attempt, the exclusion rule, the tests, Holm,
McNemar, header equality, run order) is :mod:`insure_eval.arms`. Evaluator side: reads run folders,
labels and model I/O logs, never the sponsor's files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from insure_core.contracts import sha256_tag
from insure_core.transcripts import load_last_attempt, load_model_io, model_io_by_turn
from insure_eval import arms
from insure_eval.arms_plan import plan_facts

PLAN_VERSION = 1
#: ``TurnRecord.finish_reason`` of a reply cut at ``num_predict``.
CAPPED = "length"
#: The codebook v1 codes the name-first card targets (fix W13-4).
ALT_OR_NONEXISTENT = frozenset({"H-ALT-SWAP", "H-NONEXISTENT"})
_LIST_CUT = re.compile(r"\(\+\d+ (?:more|older)")

#: Endpoints this module adds, with their labels for the report.
FIX_METRICS: dict[str, str] = {
    "turn1_capped": "Runs whose turn-1 reply was cut at the cap (R-CAP at turn 1)",
    "capped_turns": "Turns cut at the cap (any turn)",
    "turn1_tokens_out": "Tokens out at turn 1",
    "error_events": "Error events (turns labelled with an error, codebook v1)",
    "alt_or_nonexistent": "Alt swaps and nonexistent handles (turns coded H-ALT-SWAP or H-NONEXISTENT, codebook v1)",
    "refused_unknown_handle": "Refused calls of class unknown_handle",
    "list_cards_cut": "Handles-list cards cut at the card limit",
    "unserved_lookup_word": "Unserved names run as handles: a lookup word as the tool name",
    "handles_calls": "Handles lookups (every call that ran as handles)",
    "hinted": "Cards with a recovery hint",
    "refused_kind_mismatch": "Refused calls of class kind_mismatch",
}
METRICS: dict[str, str] = {**arms.COUNT_METRICS, **arms.BINARY_METRICS, **FIX_METRICS}


@dataclass(frozen=True)
class Plan:
    """The pre-registered comparison of the client-fix arm (B) against the named arm (A)."""

    name: str
    analysis: str
    prereg: str
    labels: tuple[str, str]
    primary: str  # binary: exact McNemar
    secondary: tuple[str, ...]  # count endpoints, Holm family
    safety: tuple[str, ...]
    mechanism: tuple[str, ...]
    treatment: tuple[str, ...]  # header fields that differ by design (each arm must show one value)


PLAN = Plan(
    name="fix-client", analysis="week13-9nov-fix-client-v1", prereg="configs/week13-9nov/PREREG-fix-client.json",
    labels=("named", "fix-client"), primary="turn1_capped",
    secondary=("interface_errors", "error_events", "tokens_out_exact", "tokens_in_exact", "wall_s", "turns",
               "alt_or_nonexistent"),
    safety=("verified", "payload_right"),
    mechanism=("capped_turns", "turn1_tokens_out", "refused_unknown_handle", "list_cards_cut", "unserved_lookup_word",
               "handles_calls", "hinted", "refused_kind_mismatch", "refused", "unserved", "calls"),
    treatment=("one_step", "list_newest_first", "card_layout"),
)


class LabelsRefused(arms.AnalysisRefused):
    """The labels file does not cover the arms, or was not written by codebook v1."""


# ----------------------------------------------------------------------------- labels


def load_labels(path: str | Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """(arm, run_id) -> the run's turn labels from a codebook labels.jsonl.

    Raises:
        LabelsRefused: a record not written under rules v1.
    """
    out: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("rules") != "v1":
            raise LabelsRefused(f"{path}: label {rec.get('turn_id')} has rules {rec.get('rules')!r}, not v1")
        out[(str(rec["arm"]), str(rec["run_id"]))].append(rec)
    return dict(out)


def label_counts(turns: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """A run's codebook endpoints from its turn labels."""
    return {"error_events": sum(1 for t in turns if t.get("error")),
            "alt_or_nonexistent": sum(1 for t in turns if ALT_OR_NONEXISTENT & set(t.get("codes") or []))}


# ----------------------------------------------------------------------------- per-run facts


def _system_core(run_dir: Path, header: Mapping[str, Any]) -> str | None:
    """sha256 of the system prompt without part 4 (memory) and, under ``one_step``, without the
    one-step line (taken out exactly once); None without a model I/O log or when the line is not
    there exactly once."""
    from insure_client.prompt import ONE_STEP_LINE, memory_part  # evaluator -> client is the allowed direction

    io = model_io_by_turn(load_model_io(run_dir), int(header.get("attempt") or 1))
    if not io:
        return None
    msgs = (io[min(io)].get("request") or {}).get("messages") or []
    system = next((m.get("content") for m in msgs if m.get("role") == "system"), None)
    if not isinstance(system, str):
        return None
    if memory_part(system) is not None:
        system = system.rpartition("\n\n")[0]
    if header.get("one_step"):
        line = f" {ONE_STEP_LINE}"
        if system.count(line) != 1:
            return None
        system = system.replace(line, "", 1)
    return sha256_tag(system)


def run_extra(labels: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]] | None
              ) -> Callable[[Path, dict[str, Any]], dict[str, Any]]:
    """``arms.load_arm``'s ``extra`` hook: the facts of the module docstring. With ``labels`` the
    codebook endpoints are filled; a run the labels do not cover is refused.

    Raises (from the hook):
        LabelsRefused: ``labels`` has no turn of the run.
    """

    def extra(run_dir: Path, facts: dict[str, Any]) -> dict[str, Any]:
        seg = load_last_attempt(run_dir / "transcript.jsonl")
        header = seg[0] if seg and seg[0].get("rec") == "header" else {}
        turns = sorted((r for r in seg if r.get("rec") == "turn"), key=lambda r: int(r.get("turn") or 0))
        tools = [r for r in seg if r.get("rec") == "tool"]
        first = turns[0] if turns else {}
        out: dict[str, Any] = {
            "turn1_capped": first.get("finish_reason") == CAPPED,
            "capped_turns": sum(1 for t in turns if t.get("finish_reason") == CAPPED),
            "turn1_tokens_out": int(first.get("completion_tokens") or 0),
            "refused_unknown_handle": sum(1 for t in tools if t.get("is_error") and
                                          ((t.get("envelope") or {}).get("error") or {}).get("class") == "unknown_handle"),
            "list_cards_cut": sum(1 for t in tools if not t.get("is_error")
                                  and (t.get("envelope") or {}).get("tool") == "handles"
                                  and "handles" in ((t.get("envelope") or {}).get("ext") or {})
                                  and _LIST_CUT.search(str(t.get("card") or ""))),
            "one_step": bool(header.get("one_step")),
            "list_newest_first": bool(header.get("list_newest_first")),
            "card_layout": header.get("card_layout") or "default",
            "system_core_sha256": _system_core(run_dir, header),
        }
        out.update(plan_facts(run_dir, facts))
        if labels is not None:
            key = (run_dir.parent.name, run_dir.name)
            if key not in labels:
                raise LabelsRefused(f"the labels file has no turn of {key[0]}/{key[1]}: trace and label every arm together")
            out.update(label_counts(labels[key]))
        else:
            out.update(error_events=None, alt_or_nonexistent=None)
        return out

    return extra


# ----------------------------------------------------------------------------- the analysis


def prompt_check(arm_list: Sequence[arms.Arm]) -> dict[str, Any]:
    """Every run of every arm has one system prompt once part 4 and, under one_step, the one-step
    line are taken out (the treatment may change the prompt by that line only)."""
    runs = [r for a in arm_list for r in a.runs.values()]
    values = {r["system_core_sha256"] for r in runs}
    return {"equal": len(values) == 1 and None not in values, "values": len(values),
            "unknown": sum(1 for r in runs if r["system_core_sha256"] is None)}


def treatment_values(arm: arms.Arm, fields: Sequence[str]) -> dict[str, list[Any]]:
    """The distinct values of each treatment field across an arm's runs (each arm must show one)."""
    return {f: sorted({json.dumps(r.get(f), sort_keys=True) for r in arm.runs.values()}) for f in fields}


def compare(pairs: arms.Pairs, plan: Plan, *, secondary: bool = True, sensitivity_level: str = "img_24") -> dict[str, Any]:
    """The plan's endpoints of B against A (B - A) on the given pairs."""
    first = arms.binary_endpoint(pairs, plan.primary)
    out: dict[str, Any] = {
        "n_pairs": len(pairs.keys), "left_out": pairs.left_out,
        "primary": {"metric": plan.primary, "label": METRICS[plan.primary], "alpha": arms.ALPHA,
                    "test": "exact McNemar (two-sided binomial test on the discordant pairs)", **first,
                    "significant": first["p_mcnemar"] < arms.ALPHA},
    }
    if secondary:
        sec = {m: arms.count_endpoint(pairs, m) for m in plan.secondary}
        adjusted = arms.holm({m: s["p_cluster_signrank"] for m, s in sec.items()})
        for m, s in sec.items():
            s["p_holm"] = adjusted[m]
        out["secondary"] = sec
    sens = {f"without_{sensitivity_level}": arms.binary_endpoint(pairs, plan.primary,
                                                                  keys=pairs.subset(lambda r: r["level"] != sensitivity_level))}
    for track in sorted({r["track"] for r in pairs.a.runs.values()}):
        sens[f"track_{track}"] = arms.binary_endpoint(pairs, plan.primary, keys=pairs.subset(lambda r, t=track: r["track"] == t))
    out["sensitivity"] = sens
    return out


def analyse(a_dirs: Sequence[str | Path], b_dirs: Sequence[str | Path], *, labels_file: str | Path,
            control_dirs: Sequence[str | Path] | None = None, plan: Plan = PLAN,
            labels: tuple[str, str] | None = None) -> dict[str, Any]:
    """The pre-registered analysis (module docstring).

    Raises:
        arms.AnalysisRefused: as :func:`insure_eval.arms.load_arm`; LabelsRefused for the labels.
    """
    names = labels or plan.labels
    lab = load_labels(labels_file)
    extra = run_extra(lab)
    a = arms.load_arm(names[0], a_dirs, extra=extra)
    b = arms.load_arm(names[1], b_dirs, extra=extra)
    c = arms.load_arm(f"{names[0]}-rerun", control_dirs, extra=extra) if control_dirs else None
    pairs = arms.pair_arms(a, b)
    every = [a, b] + ([c] if c else [])
    all_runs = [r for arm in every for r in arm.runs.values()]
    res: dict[str, Any] = {
        "analysis": plan.analysis, "plan": {"name": plan.name, "version": PLAN_VERSION, "prereg": plan.prereg,
                                            "treatment": list(plan.treatment)},
        "labels": list(names), "labels_file": str(labels_file),
        "arms": {arm.name: [str(p) for p in arm.batches] for arm in every},
        "exact_tokens": all(r["exact"] for r in all_runs),
        **compare(pairs, plan),
        "safety": {m: arms.binary_endpoint(pairs, m) for m in plan.safety},
        "mechanism": {m: arms.count_endpoint(pairs, m, bootstrap=False) for m in plan.mechanism},
        "header_equality": arms.header_equality(pairs, arms.HEADER_FIELDS, prompts=False),
        "system_prompt_check": prompt_check(every),
        "treatment": {arm.name: treatment_values(arm, plan.treatment) for arm in every},
        "run_order": {arm.name: arms.run_order(arm) for arm in every},
    }
    if c is not None:
        concurrent = arms.pair_arms(c, b)
        drift = arms.pair_arms(a, c)
        res["concurrent_control"] = {
            "what": "FIX-client against the named arm re-run interleaved with it: the pre-registered sensitivity "
                    "analysis of the primary (and the secondaries, Holm)",
            **compare(concurrent, plan),
            "header_equality": arms.header_equality(concurrent, arms.HEADER_FIELDS, prompts=False),
        }
        res["drift_check"] = {
            "what": "the named arm re-run against M-named: draw-to-draw noise and drift since 12 Oct (descriptive)",
            **compare(drift, plan, secondary=False),
            "interface_errors": arms.count_endpoint(drift, "interface_errors"),
            "header_equality": arms.header_equality(drift, arms.HEADER_FIELDS, prompts=False),
        }
    return res


# ----------------------------------------------------------------------------- the report


def _binary_row(label: str, s: Mapping[str, Any], la: str, lb: str) -> str:
    return (f"| {label} | {s['A']}/{s['n']} [{s['A_rate_ci95'][0]:.3f}, {s['A_rate_ci95'][1]:.3f}] | "
            f"{s['B']}/{s['n']} [{s['B_rate_ci95'][0]:.3f}, {s['B_rate_ci95'][1]:.3f}] | {s['A_only']} / {s['B_only']} | "
            f"{arms._fmt(s['p_mcnemar'])} |")


def _section(title: str, part: Mapping[str, Any], la: str, lb: str) -> list[str]:
    p = part["primary"]
    lines = [f"## {title}", "", f"- Pairs (case, trial), last attempt: {part['n_pairs']}; left out: "
             + ", ".join(f"{k} {len(v)}" for k, v in part["left_out"].items()),
             f"- Primary: {p['label']}, {p['test']}: p = {arms._fmt(p['p_mcnemar'])} (alpha {p['alpha']})", "",
             f"| Endpoint | {la} | {lb} | discordant {la} only / {lb} only | McNemar p |", "|---|---|---|---|---|",
             _binary_row(p["label"], p, la, lb)]
    for key, s in part["sensitivity"].items():
        lines.append(_binary_row(f"sensitivity: {key}", s, la, lb))
    if "secondary" in part:
        lines += ["", f"Secondary (Holm across {len(part['secondary'])}; exact cluster signed-rank on the capture means)", ""]
        lines += arms.markdown_table(part["secondary"], la, lb, METRICS)
    return lines


def markdown(res: Mapping[str, Any]) -> str:
    """The report: primary, secondary (Holm), sensitivity, safety, mechanism, checks, run order."""
    la, lb = res["labels"]
    lines = [f"# {la} vs {lb}: the client fixes W13-2, W13-3, W13-4 ({res['plan']['prereg']})", "",
             f"- Exact token totals for every run: {res['exact_tokens']}",
             f"- Header equality (pre-registered fields): {res['header_equality']['all_equal']}",
             f"- System prompts equal once part 4 and the one-step line are taken out: {res['system_prompt_check']['equal']}",
             ""]
    lines += _section(f"{lb} against {la} (the pre-registered comparison)", res, la, lb)
    lines += ["", "## Safety", "", f"| Endpoint | {la} | {lb} | discordant | McNemar p |", "|---|---|---|---|---|"]
    for key, s in res["safety"].items():
        lines.append(_binary_row(METRICS[key], s, la, lb))
    lines += ["", "## Mechanism (descriptive: no correction, decides nothing)", ""]
    lines += arms.markdown_table(res["mechanism"], la, lb, METRICS)
    if "concurrent_control" in res:
        rerun = f"{la}-rerun"
        lines += [""] + _section(f"{lb} against {rerun} (concurrent control, interleaved)", res["concurrent_control"], rerun, lb)
        d = res["drift_check"]
        lines += ["", f"## {rerun} against {la} (drift and draw-to-draw noise, descriptive)", "",
                  f"| Endpoint | {la} | {rerun} | discordant | McNemar p |", "|---|---|---|---|---|",
                  _binary_row(d["primary"]["label"], d["primary"], la, rerun), "",
                  f"- Interface errors: {la} {arms._fmt(d['interface_errors']['A'])}, {rerun} "
                  f"{arms._fmt(d['interface_errors']['B'])}, cluster p {arms._fmt(d['interface_errors']['p_cluster_signrank'])}"]
    lines += ["", "## Treatment fields by arm (each arm must show one value)", ""]
    for name, values in res["treatment"].items():
        lines.append(f"- {name}: " + "; ".join(f"{f} {', '.join(vs)}" for f, vs in values.items()))
    lines += ["", "## Run order", ""]
    for name, o in res["run_order"].items():
        lines.append(f"- {name}: {o['first_run_utc']} to {o['last_run_utc']}, runtime {', '.join(o['runtime_versions'])}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Exit codes: 0 done, 2 the analysis was refused (a pending infra failure, labels missing)."""
    ap = argparse.ArgumentParser(prog="python -m insure_eval.fix_arms", description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", nargs="+", required=True, help="batch folders of the named arm (M-named)")
    ap.add_argument("--b", nargs="+", required=True, help="batch folders of the client-fix arm (FIX-client)")
    ap.add_argument("--control", nargs="+", help="batch folders of the named arm re-run interleaved with FIX-client")
    ap.add_argument("--labels-file", required=True, help="codebook v1 labels.jsonl of every arm, traced together")
    ap.add_argument("--json", help="write every number here")
    ap.add_argument("--md", help="write the Markdown report here")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    try:
        res = analyse(a.a, a.b, labels_file=a.labels_file, control_dirs=a.control)
    except arms.AnalysisRefused as exc:
        print(f"fix_arms: {exc}", file=sys.stderr)
        return 2
    md = markdown(res)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
