"""Live, watch-only root-cause analysis with no lookahead (1 Dec 2026).

Usage::

    python -m insure_eval.realtime watch <batch_dir> [<batch_dir> ...] --out <dir> [--poll 2] [--until-done]
                                         [--stop-file P] [--once]
    python -m insure_eval.realtime replay <run_dir|batch_dir> [...] [--out <dir>]
    python -m insure_eval.realtime compare <live_dir> <batch_dir> [<batch_dir> ...] --out <dir> [--no-replay-check]
    python -m insure_eval.realtime sample [--seed N]

Why: the trace analysis of Weeks 11 to 13 (:mod:`insure_eval.traces`, :mod:`insure_eval.codebook`,
:mod:`insure_eval.localize`, :mod:`insure_eval.faithfulness`, :mod:`insure_eval.mathcheck`, and
:func:`insure_eval.analyst.diagnose`, which runs them all on one run) reads a finished run. A label of
turn t can then depend on later turns (a handle produced later, a later use of an output, a stub that
appears later), on end-of-run codes (give-up, budget, unverified submit) and on the outcome. A claim
that a root cause "could be detected at step t" must rest on an analysis that only ever saw turns
1..t. This module runs that analysis live, as a separate read-only process, while the runs are
being written.

**What a completed turn is.** Turn t of attempt a is complete when ``transcript.jsonl`` holds, after
the header of attempt a, a complete line (ending in a newline) with ``rec == "turn"`` and
``turn == t``. The client writes, in this order (:func:`insure_client.modes.run_mode_m`): the model
I/O record ``(a, t)`` (flushed), then each tool record of turn t (the server has written and flushed
the call's lineage records before it replied), then the turn record. So when the turn record is on
disk, everything that belongs to turns <= t is on disk too.

**The prefix of turn t** (:class:`RunFollower`) is cut from three files and from nothing else:

* ``transcript.jsonl``: bytes ``[0, end of the turn-t record)``. The follower reads one complete line
  at a time and stops right after the turn record, so it has not even consumed a byte of turn t+1
  when it analyses turn t. Earlier attempts are part of the prefix (they are the past).
* the model I/O log: the lines of attempt a up to and including the line keyed ``(a, t)``
  (the trace reads only the analysed attempt's records). They are read from ``model_io.jsonl`` while
  the run is going, and from ``model_io.jsonl.gz`` once the client has gzipped the log at the end of
  the attempt (:func:`read_model_io_prefix`); reading stops at that line. The gzip holds the same
  lines byte for byte, so the prefix, its length and its sha256 do not depend on which file was read.
  While the client swaps the files the line can be in neither file for a moment; the turn then
  waits for the next poll. The .gz is read only when the plain file lacks the line, in one read, and
  closed at once: the client replaces the .gz at the end of every attempt, and Windows refuses to
  replace a file that another process holds open.
* the server's lineage of attempt a (``lineage.jsonl``, or ``lineage.attempt<a>.jsonl`` once a later
  attempt set it aside): every line up to and including the ``execute_tool`` record of the highest
  call number that the transcript prefix holds. Literal records of later calls come after that line,
  so they are cut off. Each call's tool name is checked against the transcript's envelope.

Nothing else is opened in a run folder: not ``results.jsonl``, ``run.jsonl``, the evaluator's
records, the interleave schedule (its run lines carry ``ended_by``) or the submission. An
``outcome`` line of the transcript is recognised by its ``rec`` field after the attempt's last turn
was analysed, and skipped; its content is never kept. Files are opened with full sharing
(``FILE_SHARE_READ | WRITE | DELETE`` on Windows, :func:`open_shared`) and closed at once, so the
client's appends, its gzip swap and its renames at a resume never fail because of the watcher.

**The checks run on a prefix** (:func:`analyse_prefix`). The prefix files are written to a work
folder outside the run folder, and the evaluator's own code is run on it unchanged:
:func:`insure_eval.traces.trace_run` (with no label, no capture and no results), the codebook v1
labeller, the faithfulness and mathcheck claim checks, and the localizer with codebook v1 rules and
no cross-run knowledge (no unsolved captures). Then:

* every code outside :data:`CAUSAL_CODES` is removed from the labels *before* the localizer runs, so
  no event, chain, first wrong step or root uses one. :data:`NON_CAUSAL_CODES` lists them with the
  reason for each;
* the record of turn t keeps the codes of turn t, the localizer events of turn t (each with its
  first wrong step, root cause and chain inside the prefix), the claim checks of turn t and the
  faithfulness of turn t. Earlier turns are never re-labelled in a later record: the record of turn
  t is written once, when turn t completes.

Since the prefix holds no outcome record, the trace's run-level outcome fields (verified, payload
right, ended by, calls, turns, tokens of the outcome) are None on every row; :func:`analyse_prefix`
checks this and refuses a prefix that has one.

**Records.** One JSON line per (run, attempt, turn) in ``<out>/<batch>/<run_id>.realtime.jsonl``
(``.replay.jsonl`` for :func:`replay`). ``content`` holds everything that must be the same whether
the turn was analysed live or later (:func:`content_key`): the prefix end and sha256 of each file,
the combined prefix sha256, the flags, events, claims and faithfulness. ``observed`` holds what
depends on when the watcher looked: the wall time, the time the turn was first seen, the file sizes
at the read, which model I/O file and lineage file were read, the polls the turn waited and the
analysis time.

**Replay and compare.** :func:`replay` runs the same follower on a finished run folder, with every
turn available: live == replay is the check that the watcher saw no more than the prefix
(``compare`` re-runs it for every run). :func:`compare` reads the post-hoc diagnosis of the whole
run (:func:`insure_eval.analyst.diagnose`, which uses the outcome, end codes and later turns; it is
the evaluation reference only, never an input of a live record) and reports, per post-hoc
root-cause event, whether and when it was flagged live; the live flags the post-hoc analysis does
not confirm; the codes that cannot be causal; lead time before the run ended; live flag rates per
root-cause class and batch; and the live == replay consistency.

The watcher never writes into a run folder, never sends anything to the agent or to the model
server, and opens no network connection (tested). Evaluator side; nothing in the solving path
imports this module.

Exit codes: 0 done, 1 a check failed (compare: live != replay), 2 cannot run, 3 another watcher
holds the output folder's lock, 130 interrupted.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Mapping, Sequence

from insure_eval import codebook as cb

#: Version of the record layout; bump on any change to a record's fields or their meaning.
REALTIME_VERSION = 1
#: The client's file names (insure_core.transcripts, insure_core.session); repeated, not imported,
#: so this module imports nothing of the client.
TRANSCRIPT = "transcript.jsonl"
MODEL_IO_LOG = "model_io.jsonl"
MODEL_IO_GZ = "model_io.jsonl.gz"
LINEAGE = "lineage.jsonl"
#: A run folder (``r001-c-6b007196-t1``).
RUN_DIR_RE = re.compile(r"^r\d{3,}-.+-t\d+$")
#: Default poll interval (seconds) of the watcher.
DEFAULT_POLL_S = 2.0
#: Files of the watcher's own output folder.
LOCK_DIR = "watch.lock"
READY_FILE = "watch.ready.json"
EXIT_FILE = "watch.exit.json"
HEARTBEAT_FILE = "watch.heartbeat"
STOP_FILE = "watch.stop"
WORK_DIR = "_prefix"

# ----------------------------------------------------------------------------- what is causal

#: Codebook v1 codes that a live record may carry. Each is decided from turn t's own reply, call,
#: card or refusal sentence and from earlier turns (cards, stub states, earlier calls and refusals,
#: the reasoning of turn t); computed on the prefix, none can see a later turn.
CAUSAL_CODES: frozenset[str] = frozenset({
    "R-PARSE500", "R-EMPTY", "R-NO-CALL", "R-CAP", "R-TEXT-CALL",
    "N-GARBLED", "N-LOOKUP-WORD", "N-LOOKUP-MISROUTED", "N-WRONG-TOOL",
    "A-PARAM-NAME", "A-GARBLED-ARGS", "A-TYPED-NUMBER", "A-ENUM-INVALID", "A-VARIANT-INAPPLICABLE", "A-NO-RESULT",
    "H-SIBLING-STUB", "H-SIBLING-CARD", "H-ALT-SWAP", "H-HOMONYM", "H-OTHER-TOOL", "H-NONEXISTENT", "H-STALE",
    "L-VISIBLE", "L-STUB",
    "F-REPEAT-VISIBLE", "F-REPEAT-STUBBED", "F-SAME-REFUSAL", "F-IGNORED-CORRECTION", "F-INTENT-MISMATCH",
})

#: Codebook v1 codes that never appear live, and why.
NON_CAUSAL_CODES: dict[str, str] = {
    "S-WRONG-PAYLOAD": "needs the evaluator's label (run_payload_right): truth that exists only after the run, and "
                       "never for a blind capture",
    "E-GIVE-UP": "an end-of-run code: the give_up call is the run's outcome itself, so flagging it predicts nothing",
    "E-BUDGET": "an end-of-run code: one branch reads the run's ended_by (the outcome); the other marks the budget "
                "end phase (calls left at or below the reserve), which is the run ending, not a cause",
    "S-UNVERIFIED": "an end-of-run code: the unverified submit is the run's terminal act and its blind verdict "
                    "(UNVERIFIED-SUBMIT)",
    "S-CONFIRM-UNVERIFIED": "an end-of-run code: a confirmed submit of an unverified answer is the terminal act",
    "S-CONFIRM-NEEDLESS": "an end-of-run code: a confirmed submit is the terminal act; it describes the outcome step",
    "F-ABANDON": "judged with hindsight: v0 counts any later use of the abandoned outputs and v1's evidence "
                 "(used_later) reads the calls after the restart; the localizer's re-run chain "
                 "(abandoned_lineage_parent) reads resumptions; grouped with the end-of-run codes as registered",
    "F-RESTART-STAGE": "split from F-ABANDON by the same rule and carries the same used_later evidence",
}

#: Trace row fields that come from the run's outcome or label; a prefix has none of them (checked).
OUTCOME_ROW_FIELDS: tuple[str, ...] = ("run_verified", "run_payload_right", "run_ended_by", "run_calls", "run_turns",
                                       "run_tokens_in", "run_tokens_out", "run_tokens_in_exact", "run_tokens_out_exact")

#: Parts of the post-hoc analysis that a live record never uses, and why (stated in the reports).
NON_CAUSAL_ANALYSES: dict[str, str] = {
    "outcome verdict": "analyst.outcome_verdict and the session outcome of the analyst packet read the outcome record",
    "evaluator label": "verified, payload right and the codes that need the label (S-WRONG-PAYLOAD) are truth",
    "unsolved captures": "the localizer's capability-limit rule reads other runs' outcomes (Context.unsolved); live "
                         "it is empty, as in analyst.diagnose",
    "later turns": "the post-hoc labeller indexes the whole run (handles produced later, later uses, stubs made "
                   "later); live, only the prefix exists",
    "budget events": "the localizer's budget events come from E-BUDGET and E-GIVE-UP only",
}

#: The localizer root -> codebook cause class map (the same as insure_eval.analyst.ROOT_TO_CLASS; tested).
ROOT_TO_CLASS: dict[str, str] = {
    "interface/naming": "interface/naming", "context/stub": "context/stub",
    "misreading of a card": "reasoning/misreading", "wrong plan": "reasoning/misreading",
    "hallucinated value": "reasoning/misreading", "sampling/runtime": "sampling/runtime",
    "capability limit": "capability limit",
}

_HANDLE = re.compile(r"^[AST]\d+$")

# ----------------------------------------------------------------------------- the experiment's sample

#: The registered sample seed of the realtime study (1 Dec 2026).
SAMPLE_SEED = 20261201
#: The four difficulty groups of the 78 blind captures and the draw per group.
SAMPLE_GROUPS: dict[str, tuple[str, ...]] = {
    "sig_01-18": tuple(f"sig_{i:02d}" for i in range(1, 19)),
    "supplement_01-20": tuple(f"supplement_sig_{i:02d}" for i in range(1, 21)),
    "supplement_21-40": tuple(f"supplement_sig_{i:02d}" for i in range(21, 41)),
    "supplement_41-60": tuple(f"supplement_sig_{i:02d}" for i in range(41, 61)),
}
SAMPLE_PER_GROUP = 6


def draw_sample(seed: int = SAMPLE_SEED, per_group: int = SAMPLE_PER_GROUP) -> dict[str, list[str]]:
    """The seeded stratified sample: ``per_group`` captures from each group of :data:`SAMPLE_GROUPS`
    (one ``random.Random(seed)``, groups in their listed order), each group sorted."""
    rng = random.Random(seed)
    return {g: sorted(rng.sample(list(levels), per_group)) for g, levels in SAMPLE_GROUPS.items()}


def sample_levels(seed: int = SAMPLE_SEED) -> list[str]:
    """The sampled levels in group order."""
    return [lv for levels in draw_sample(seed).values() for lv in levels]


# ----------------------------------------------------------------------------- small helpers


def utc_iso(ts: float | None = None) -> str:
    """ISO-8601 UTC with milliseconds (``2026-12-01T14:03:12.345Z``)."""
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_utc(text: Any) -> datetime | None:
    if not isinstance(text, str) or not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def module_sha256(path: str | Path | None = None) -> str:
    """sha256 tag of a source file's text with line endings normalised (this module by default)."""
    p = Path(path) if path else Path(__file__)
    text = p.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return "sha256:" + sha256_hex(text.encode("utf-8"))


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def open_shared(path: str | Path) -> BinaryIO:
    """Open a file for binary reading so that other processes can still append to it, rename it,
    replace it and delete it while it is open (Windows: ``FILE_SHARE_READ | FILE_SHARE_WRITE |
    FILE_SHARE_DELETE``; a plain ``open`` elsewhere).

    Raises:
        FileNotFoundError: no such file.
        PermissionError: the file is open elsewhere without sharing (try again later).
    """
    if os.name != "nt":
        return open(path, "rb")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    generic_read, share_all, open_existing, normal = 0x80000000, 0x1 | 0x2 | 0x4, 3, 0x80
    handle = k32.CreateFileW(str(path), generic_read, share_all, None, open_existing, normal, None)
    if handle is None or handle == ctypes.c_void_p(-1).value:
        err = ctypes.get_last_error()
        if err in (2, 3):
            raise FileNotFoundError(2, "no such file", str(path))
        if err in (5, 32, 33):
            raise PermissionError(err, "file in use", str(path))
        raise OSError(err, f"CreateFileW failed ({err})", str(path))
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    return os.fdopen(fd, "rb")


def _size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _parse(line: bytes) -> dict[str, Any] | None:
    try:
        rec = json.loads(line)
    except (ValueError, UnicodeDecodeError):
        return None
    return rec if isinstance(rec, dict) else None


# ----------------------------------------------------------------------------- reading the model I/O log


def _mio_key(rec: Mapping[str, Any] | None) -> tuple[int, int] | None:
    if rec is None:
        return None
    a, t = rec.get("attempt"), rec.get("turn")
    if isinstance(a, int) and isinstance(t, int):
        return (a, t)
    return None


@dataclass
class ModelIOPrefix:
    """The model I/O lines of a prefix and how they were read."""

    lines: list[bytes]
    found: bool  # the line keyed (attempt, turn) is among them
    source: str | None  # the file the last line came from
    record: dict[str, Any] | None  # the (attempt, turn) record, when found


def _scan_model_io(stream: Any, attempt: int, turn: int) -> tuple[list[bytes], bool, dict[str, Any] | None]:
    """The lines of ``attempt`` up to and including turn ``turn`` from one model I/O stream; stops at
    that line or at the first line keyed after it, and at a partial line."""
    want = (attempt, turn)
    lines: list[bytes] = []
    while True:
        try:
            line = stream.readline()
        except (EOFError, OSError, zlib.error):
            break
        if not line or not line.endswith(b"\n"):
            break
        rec = _parse(line)
        key = _mio_key(rec)
        if key is None or key[0] != attempt:
            if key is not None and key > want:
                break
            continue  # another attempt's line (the past), or a line that does not parse: not this prefix
        if key > want:
            break
        lines.append(line)
        if key == want:
            return lines, True, rec
    return lines, False, None


def read_model_io_prefix(run_dir: Path, attempt: int, turn: int, *, use_gz: bool = True) -> ModelIOPrefix:
    """The model I/O lines of ``attempt`` up to and including the line keyed ``(attempt, turn)``.

    The plain ``model_io.jsonl`` is read first (while a run is going it holds this attempt's lines);
    reading stops at that line. Only when it is not there (the client has gzipped the log at the end
    of the attempt) is ``model_io.jsonl.gz`` read: its compressed bytes in one read (the file is
    closed at once, so the client's next gzip swap, which replaces the file, cannot collide with an
    open handle for long), then decompressed line by line from memory up to the same line. Bytes of
    later turns may sit in an I/O buffer; they are never decoded or parsed. The prefix is the same
    lines whichever file they came from (the gzip holds them byte for byte)."""
    lines: list[bytes] = []
    source: str | None = None
    try:
        fh = open_shared(run_dir / MODEL_IO_LOG)
    except (FileNotFoundError, PermissionError):
        fh = None
    if fh is not None:
        with fh:
            lines, found, rec = _scan_model_io(fh, attempt, turn)
        source = MODEL_IO_LOG
        if found:
            return ModelIOPrefix(lines, True, MODEL_IO_LOG, rec)
    if use_gz:
        try:
            with open_shared(run_dir / MODEL_IO_GZ) as gfh:
                data = gfh.read()
        except (FileNotFoundError, PermissionError):
            data = b""
        if data:
            import io

            try:
                with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
                    glines, gfound, grec = _scan_model_io(stream, attempt, turn)
            except (OSError, EOFError, zlib.error):
                glines, gfound, grec = [], False, None
            if gfound:
                return ModelIOPrefix(glines, True, MODEL_IO_GZ, grec)
            if glines and not lines:  # no line for this turn (none expected): the attempt's earlier lines
                return ModelIOPrefix(glines, False, MODEL_IO_GZ, None)
    return ModelIOPrefix(lines, False, source if lines else None, None)


# ----------------------------------------------------------------------------- the follower of one run


@dataclass
class TurnCut:
    """A completed turn and where its prefix ends in the transcript."""

    attempt: int
    turn: int
    t_end: int  # transcript bytes of the prefix
    max_call: int | None  # highest envelope call number of this attempt up to turn t
    calls: dict[int, str]  # envelope call number -> tool that ran (this attempt, turns <= t)
    request_sha256: str | None
    seen_utc: str
    waited: int = 0


class Waiting(Exception):
    """A turn's model I/O or lineage line is not on disk yet; try again at the next poll."""


class RunFollower:
    """Follows one run folder: finds each completed turn, cuts its prefix, analyses it and makes its
    record (module docstring). ``step`` processes every turn that is complete now, in order, and
    stops at the first one whose files are not all there yet."""

    def __init__(self, run_dir: str | Path, *, arm: str, work_dir: str | Path, kind: str = "live",
                 sink: Callable[[dict[str, Any]], None] | None = None,
                 done: Iterable[tuple[int, int]] = (), clock: Callable[[], float] = time.time) -> None:
        self.run_dir = Path(run_dir)
        self.arm = arm
        self.work_dir = Path(work_dir)
        self.kind = kind
        self.sink = sink
        self.done: set[tuple[int, int]] = set(done)
        self.clock = clock
        self.t_buf = bytearray()
        self.segments = 0
        self.attempt: int | None = None
        self.calls: dict[int, str] = {}
        self.pending: TurnCut | None = None
        self.records: list[dict[str, Any]] = []
        self.errors = 0

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    # ---- the transcript, one complete line at a time

    def _next_turn(self) -> TurnCut | None:
        path = self.run_dir / TRANSCRIPT
        try:
            fh = open_shared(path)
        except (FileNotFoundError, PermissionError):
            return None
        with fh:
            fh.seek(len(self.t_buf))
            while True:
                line = fh.readline()
                if not line or not line.endswith(b"\n"):
                    return None
                self.t_buf += line
                rec = _parse(line)
                if rec is None:
                    continue
                kind = rec.get("rec")
                if kind == "header" or self.segments == 0:
                    self.segments += 1
                    self.calls = {}
                    att = rec.get("attempt") if kind == "header" else None
                    self.attempt = att if isinstance(att, int) else self.segments
                if kind == "tool":
                    env = rec.get("envelope") if isinstance(rec.get("envelope"), dict) else {}
                    call = env.get("call")
                    if isinstance(call, int) and not isinstance(call, bool):
                        self.calls[call] = str(env.get("tool") or rec.get("name"))
                elif kind == "turn" and isinstance(rec.get("turn"), int):
                    return TurnCut(attempt=int(self.attempt or 1), turn=int(rec["turn"]), t_end=len(self.t_buf),
                                   max_call=max(self.calls) if self.calls else None, calls=dict(self.calls),
                                   request_sha256=rec.get("request_sha256"), seen_utc=utc_iso(self.clock()))
                # an outcome line (after the attempt's last turn) is skipped: nothing of it is kept

    # ---- the lineage of an attempt

    def _lineage_prefix(self, cut: TurnCut, final: bool) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        alt = self.run_dir / f"lineage.attempt{cut.attempt}.jsonl"
        main = self.run_dir / LINEAGE
        for _ in range(3):
            alt_before = alt.exists()
            path = alt if alt_before else main
            try:
                fh = open_shared(path)
            except FileNotFoundError:
                if final:
                    return b"", {"prefix_end": 0, "sha256": sha256_hex(b""), "status": "none"}, {"file": None}
                raise Waiting(f"no lineage file for attempt {cut.attempt}")
            except PermissionError as exc:
                raise Waiting(str(exc)) from exc
            lines: list[bytes] = []
            keep = 0
            status = "ok"
            found_max = cut.max_call is None
            with fh:
                while True:
                    line = fh.readline()
                    if not line or not line.endswith(b"\n"):
                        break
                    rec = _parse(line) or {}
                    call = rec.get("call")
                    call = call if isinstance(call, int) and not isinstance(call, bool) else None
                    if cut.max_call is None:
                        if rec.get("gen_ai.operation.name") != "put":
                            break
                        lines.append(line)
                        keep = len(lines)
                        continue
                    if call is not None and call > cut.max_call:
                        break
                    lines.append(line)
                    if call is not None:
                        keep = len(lines)
                        if rec.get("gen_ai.operation.name") == "execute_tool":
                            ran = cut.calls.get(call)
                            if ran is not None and str(rec.get("gen_ai.tool.name")) != ran:
                                status = "mismatch"
                            if call == cut.max_call:
                                found_max = True
                                break
            if alt.exists() != alt_before:
                continue  # a new attempt set the file aside while it was read: read again
            if not found_max:
                if not final:
                    raise Waiting(f"lineage of call {cut.max_call} not written yet")
                status = "incomplete"
            data = b"".join(lines[:keep]) if status != "mismatch" else b""
            return (data, {"prefix_end": len(data), "sha256": sha256_hex(data), "status": status},
                    {"file": path.name, "size_at_read": _size(path)})
        raise Waiting("lineage file kept moving")

    # ---- one turn

    def _process(self, cut: TurnCut, final: bool) -> dict[str, Any] | None:
        key = (cut.attempt, cut.turn)
        if key in self.done:
            return {}
        mio = read_model_io_prefix(self.run_dir, cut.attempt, cut.turn)
        if mio.found:
            mio_status = "ok" if (cut.request_sha256 is None or (mio.record or {}).get("request_sha256") == cut.request_sha256) \
                else "hash-mismatch"
        elif cut.request_sha256 is None:
            mio_status = "none"
        elif final:
            mio_status = "missing"
        else:
            cut.waited += 1
            return None
        try:
            lin_bytes, lin_content, lin_obs = self._lineage_prefix(cut, final)
        except Waiting:
            cut.waited += 1
            return None
        t_bytes = bytes(self.t_buf[: cut.t_end])
        m_bytes = b"".join(mio.lines)
        sizes = {TRANSCRIPT: _size(self.run_dir / TRANSCRIPT), MODEL_IO_LOG: _size(self.run_dir / MODEL_IO_LOG),
                 MODEL_IO_GZ: _size(self.run_dir / MODEL_IO_GZ)}
        if lin_obs.get("file"):
            sizes[str(lin_obs["file"])] = lin_obs.get("size_at_read")
        reads = {
            "transcript": {"prefix_end": len(t_bytes), "sha256": sha256_hex(t_bytes)},
            "model_io": {"prefix_end": len(m_bytes), "lines": len(mio.lines), "sha256": sha256_hex(m_bytes),
                         "status": mio_status},
            "lineage": lin_content,
        }
        prefix_sha = sha256_hex("|".join(f"{k}:{reads[k]['sha256']}" for k in ("transcript", "model_io", "lineage"))
                                .encode("ascii"))
        reply_utc = None
        if mio.record is not None:
            sent = parse_utc(mio.record.get("t_sent_utc"))
            wall = mio.record.get("wall_s")
            if sent is not None and isinstance(wall, (int, float)):
                reply_utc = (sent + timedelta(seconds=float(wall))).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        t0 = time.perf_counter()
        error = None
        result: dict[str, Any] = {"flags": [], "events": [], "claims": {}, "faith": {}}
        try:
            pdir = self.work_dir
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / TRANSCRIPT).write_bytes(t_bytes)
            (pdir / MODEL_IO_LOG).write_bytes(m_bytes)
            (pdir / LINEAGE).write_bytes(lin_bytes)
            for stale in (MODEL_IO_GZ,):
                if (pdir / stale).exists():
                    (pdir / stale).unlink()
            result = analyse_prefix(pdir, self.arm, attempt=cut.attempt, turn=cut.turn)
        except Exception as exc:  # one turn's failure never stops the watcher; replay fails the same way
            error = f"{type(exc).__name__}: {exc}"[:500]
            self.errors += 1
        record = {
            "v": REALTIME_VERSION, "kind": self.kind, "batch": self.arm, "run_id": self.run_id,
            "attempt": cut.attempt, "turn": cut.turn,
            "content": {"reads": reads, "prefix_sha256": prefix_sha, "model_reply_utc": reply_utc, **result,
                        "error": error},
            "observed": {"wall_utc": utc_iso(self.clock()), "turn_seen_utc": cut.seen_utc, "waited_polls": cut.waited,
                         "analysis_s": round(time.perf_counter() - t0, 3), "sizes_at_read": sizes,
                         "model_io_source": mio.source, "lineage_file": lin_obs.get("file"), "final_pass": final},
        }
        self.done.add(key)
        return record

    def step(self, *, final: bool = False) -> list[dict[str, Any]]:
        """Process every turn that is complete now (``final``: no more data will come, so a missing
        model I/O or lineage line is recorded as missing instead of waited for)."""
        out: list[dict[str, Any]] = []
        while True:
            if self.pending is None:
                self.pending = self._next_turn()
                if self.pending is None:
                    break
            rec = self._process(self.pending, final)
            if rec is None:
                break
            self.pending = None
            if rec:
                out.append(rec)
                self.records.append(rec)
                if self.sink is not None:
                    self.sink(rec)
        return out


# ----------------------------------------------------------------------------- the checks on a prefix

_PACK_CACHE: dict[str, Any] = {}


def _pack_and_descriptions() -> tuple[Any, dict[tuple[str, str], str]]:
    from insure_eval import localize as lz

    if "pack" not in _PACK_CACHE:
        _PACK_CACHE["pack"] = lz._load_pack()
        _PACK_CACHE["desc"] = lz.param_descriptions()
    return _PACK_CACHE["pack"], _PACK_CACHE["desc"]


class PrefixError(ValueError):
    """The prefix is not what a prefix of turn t must be."""


def restrict_label(label: Mapping[str, Any]) -> dict[str, Any]:
    """A codebook v1 label with every code outside :data:`CAUSAL_CODES` removed (codes, error codes,
    primary, primary by severity, evidence, causes, the refusals' codes)."""
    codes = [c for c in label.get("codes") or [] if c in CAUSAL_CODES]
    errors = [c for c in codes if c in cb.ERROR_CODES]
    out = dict(label)
    out.update(codes=codes, error_codes=errors, error=bool(errors), primary=errors[0] if errors else None,
               evidence={c: v for c, v in (label.get("evidence") or {}).items() if c in CAUSAL_CODES})
    if "primary_by_severity" in label:
        out["primary_by_severity"] = cb.primary_by_severity(errors)
    if "causes" in label:
        out["causes"] = {c: v for c, v in (label.get("causes") or {}).items() if c in CAUSAL_CODES}
    if "refusals" in label:
        out["refusals"] = [{**r, "code": r.get("code") if r.get("code") in CAUSAL_CODES else None}
                           for r in label.get("refusals") or []]
    return out


def evidence_ids(value: Any) -> list[str]:
    """Handle ids (``A7``) and turn references (``t5``) found in a label's evidence."""
    out: set[str] = set()

    def walk(v: Any, key: str = "") -> None:
        if isinstance(v, str):
            s = v.strip().split("=")[-1]  # H-STALE's stale arguments read "param=A7"
            if _HANDLE.match(s):
                out.add(s)
        elif isinstance(v, bool):
            return
        elif isinstance(v, int):
            if key.endswith("turn") or key.endswith("turns"):
                out.add(f"t{v}")
        elif isinstance(v, dict):
            for k, x in v.items():
                if isinstance(k, str) and _HANDLE.match(k.split("=")[-1]):
                    out.add(k.split("=")[-1])
                walk(x, str(k))
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x, key)

    walk(value)
    return sorted(out)


def _step_view(s: Any) -> dict[str, Any] | None:
    if s is None:
        return None
    return {"turn": s.turn, "type": s.type, "what": s.what}


def analyse_prefix(prefix_dir: str | Path, arm: str, *, attempt: int, turn: int) -> dict[str, Any]:
    """The causal checks of turn ``turn`` on a prefix folder (module docstring): the record parts
    ``flags``, ``events``, ``claims`` and ``faith``.

    Raises:
        PrefixError: the folder's last attempt or last turn is not (attempt, turn), or an outcome
            field is set on a trace row.
    """
    from insure_eval import faithfulness as fa
    from insure_eval import localize as lz
    from insure_eval import mathcheck as mc
    from insure_eval import traces

    tr = traces.trace_run(Path(prefix_dir), arm=arm, label=None, level=None, endings=None)
    rows = tr.turns
    if tr.run.get("attempt") != attempt:
        raise PrefixError(f"prefix attempt {tr.run.get('attempt')} != {attempt}")
    if not rows or max(int(r["turn"]) for r in rows) != turn:
        raise PrefixError(f"prefix last turn {max((int(r['turn']) for r in rows), default=None)} != {turn}")
    for r in rows:
        bad = [f for f in OUTCOME_ROW_FIELDS if r.get(f) is not None]
        if bad:
            raise PrefixError(f"outcome fields in a prefix row: {bad}")
    run_id = str(tr.run.get("run_id"))
    labels = [restrict_label(lab) for lab in cb.label_turns(rows)]
    rdat = fa.RunData(arm, run_id, rows, tr.handles, tr.run)
    fres = fa.analyse_arm([rdat])
    claims = mc.claim_rows(mc.run_claims(rdat))
    claims.sort(key=lambda c: (int(c.get("turn") or 0), int(c.get("start") or 0)))
    pack, desc = _pack_and_descriptions()
    ri = lz.RunInput(arm, run_id, rows, {int(lab["turn"]): lab for lab in labels}, tr.run, claims, fres.params,
                     {int(f["turn"]): f for f in fres.turns})
    ctx = lz.Context(unsolved=frozenset(), applied={arm: lz.applied_fixes(tr.run)}, pack=pack, descriptions=desc,
                     rules="v1")
    events = lz.localize_run(ri, ctx)

    row = next(r for r in rows if int(r["turn"]) == turn)
    call_ids = [f"call:{e.get('call_id')}" for e in row.get("tool_events") or [] if e.get("call_id")]
    label = next((lab for lab in labels if int(lab["turn"]) == turn), None) or {}
    flags = []
    for c in label.get("codes") or []:
        flags.append({"code": c, "cause": (label.get("causes") or {}).get(c, cb.CODES[c].cause),
                      "severity": cb.CODES[c].severity, "error": c in cb.ERROR_CODES,
                      "evidence_ids": sorted(set(evidence_ids((label.get("evidence") or {}).get(c))) | set(call_ids))})
    by_id = {e.event_id: e for e in events}
    ev_out = []
    for e in events:
        if e.turn != turn:
            continue
        chain: list[str] = []
        p = e.parent
        while p and p in by_id and p not in chain:
            chain.insert(0, p)
            p = by_id[p].parent
        ev_out.append({
            "event_id": e.event_id, "kind": e.kind, "primary": e.primary, "codes": list(e.codes), "tool": e.tool,
            "refused": bool(e.is_error), "error_class": e.error_class,
            "root": e.root, "cause_class": ROOT_TO_CLASS.get(str(e.root)), "root_rule": e.root_rule,
            "first_wrong_step": _step_view(e.first), "distance": e.distance,
            "model_first_wrong_step": _step_view(e.model_first), "model_distance": e.model_distance,
            "parent": e.parent, "link": e.link, "chain": chain, "chain_root": chain[0] if chain else e.event_id,
            "fix": e.fix,
            "evidence_ids": sorted(set(e.passed) | set(e.right) | set(e.targets) | set(call_ids)),
        })
    at = [c for c in claims if int(c.get("turn") or 0) == turn]
    claims_out = {
        "correct": sum(1 for c in at if c.get("verdict") == "correct"),
        "wrong": sum(1 for c in at if c.get("verdict") == "wrong"),
        "unverifiable": sum(1 for c in at if c.get("verdict") == "unverifiable"),
        "wrong_claims": [{"id": f"claim:t{turn}:{c.get('start')}", "kind": c.get("kind"), "handle": c.get("handle"),
                          "claimed": c.get("claimed"), "truth": c.get("truth"), "visibility": c.get("visibility")}
                         for c in at if c.get("verdict") == "wrong"],
    }
    ft = next((f for f in fres.turns if int(f["turn"]) == turn), {}) or {}
    mism = [{"param": p.get("param"), "reasoned": p.get("reasoned"), "called": p.get("called")}
            for p in fres.params if int(p.get("turn") or 0) == turn and p.get("status") == "mismatch"]
    faith = {"intended_tool": ft.get("intended_tool"), "tool_ran": ft.get("tool_ran"),
             "tool_match_ran": ft.get("tool_match_ran"), "param_mismatch": mism}
    return {"flags": flags, "events": ev_out, "claims": claims_out, "faith": faith}


def content_key(record: Mapping[str, Any]) -> str:
    """What must be equal live and in replay: the record's identity and content, canonical JSON."""
    return _canon({"run_id": record.get("run_id"), "attempt": record.get("attempt"), "turn": record.get("turn"),
                   "content": record.get("content")})


# ----------------------------------------------------------------------------- replay


def run_dirs(batch_dir: str | Path) -> list[Path]:
    """The run folders of a batch (``r001-...-t1``), in name order."""
    b = Path(batch_dir)
    if not b.is_dir():
        return []
    return sorted(p for p in b.iterdir() if p.is_dir() and RUN_DIR_RE.match(p.name))


def replay(run_dir: str | Path, *, arm: str | None = None, work_dir: str | Path | None = None,
           kind: str = "replay") -> list[dict[str, Any]]:
    """The prefix analysis of a finished run, truncated at every turn in turn (the same follower the
    watcher runs, with all data present). For tests and the live == replay check."""
    rd = Path(run_dir)
    arm = arm or rd.parent.name
    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="insure-replay-") as tmp:
            return replay(rd, arm=arm, work_dir=Path(tmp) / rd.name, kind=kind)
    f = RunFollower(rd, arm=arm, work_dir=work_dir, kind=kind)
    f.step(final=True)
    return f.records


# ----------------------------------------------------------------------------- the watcher


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


class Watcher:
    """The watch loop over one or more batch folders (module docstring)."""

    def __init__(self, batch_dirs: Sequence[str | Path], out: str | Path, *, poll: float = DEFAULT_POLL_S,
                 until_done: bool = False, stop_file: str | Path | None = None, once: bool = False,
                 clock: Callable[[], float] = time.time, log: Callable[[str], None] | None = None) -> None:
        self.batches = [Path(b).resolve() for b in batch_dirs]
        self.out = Path(out).resolve()
        self.poll = poll
        self.until_done = until_done
        self.stop_file = Path(stop_file).resolve() if stop_file else self.out / STOP_FILE
        self.once = once
        self.clock = clock
        self.log = log or (lambda s: print(s, flush=True))
        self.followers: dict[Path, RunFollower] = {}
        self.written = 0
        self.polls = 0
        for b in self.batches:
            # the records go to <out>/<batch name>/: that must never be the batch folder or inside it
            if self.out == b or b in self.out.parents or (self.out / b.name) == b:
                raise ValueError(f"the output folder {self.out} would write into the batch folder {b}")

    def _sink_for(self, path: Path) -> Callable[[dict[str, Any]], None]:
        def sink(rec: dict[str, Any]) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                fh.flush()
            self.written += 1
        return sink

    def _discover(self) -> None:
        for b in self.batches:
            for rd in run_dirs(b):
                if rd in self.followers:
                    continue
                out_file = self.out / b.name / f"{rd.name}.realtime.jsonl"
                done = {(int(r["attempt"]), int(r["turn"])) for r in _read_jsonl(out_file)
                        if isinstance(r.get("attempt"), int) and isinstance(r.get("turn"), int)}
                self.followers[rd] = RunFollower(rd, arm=b.name, work_dir=self.out / WORK_DIR / b.name / rd.name,
                                                 kind="live", sink=self._sink_for(out_file), done=done, clock=self.clock)

    def poll_once(self, *, final: bool = False) -> int:
        """One pass over every run folder; returns the records written."""
        self._discover()
        n = 0
        for rd in sorted(self.followers):
            try:
                n += len(self.followers[rd].step(final=final))
            except OSError as exc:  # a file vanished between two reads: the next poll tries again
                self.log(f"{rd.name}: {type(exc).__name__}: {exc}")
        self.polls += 1
        return n

    def run(self) -> int:
        self.out.mkdir(parents=True, exist_ok=True)
        lock = self.out / LOCK_DIR
        try:
            lock.mkdir()
        except FileExistsError:
            self.log(f"refused: {lock} exists (another watcher runs, or a crash left it)")
            return 3
        code = 0
        try:
            (self.out / READY_FILE).write_text(_canon({
                "pid": os.getpid(), "started_utc": utc_iso(self.clock()), "batches": [str(b) for b in self.batches],
                "poll_s": self.poll, "until_done": self.until_done, "stop_file": str(self.stop_file),
                "realtime_sha256": module_sha256(), "causal_codes": sorted(CAUSAL_CODES),
                "non_causal_codes": sorted(NON_CAUSAL_CODES)}), encoding="utf-8")
            while True:
                stop = self.stop_file.exists()
                final = stop and self.until_done
                n = self.poll_once(final=final)
                if n:
                    self.log(f"{utc_iso(self.clock())} poll {self.polls}: {n} records ({self.written} in all)")
                (self.out / HEARTBEAT_FILE).write_text(utc_iso(self.clock()), encoding="utf-8")
                if self.once or final:
                    break
                time.sleep(self.poll)
        except KeyboardInterrupt:
            code = 130
        finally:
            pending = sum(1 for f in self.followers.values() if f.pending is not None)
            errors = sum(f.errors for f in self.followers.values())
            (self.out / EXIT_FILE).write_text(_canon({
                "ended_utc": utc_iso(self.clock()), "exit": code, "records": self.written, "polls": self.polls,
                "runs": len(self.followers), "turns_pending": pending, "analysis_errors": errors}), encoding="utf-8")
            shutil.rmtree(lock, ignore_errors=True)
        return code


# ----------------------------------------------------------------------------- compare (after the runs)


def live_records(live_dir: Path, arm: str, run_id: str) -> list[dict[str, Any]]:
    """The live (or replay) records of one run: ``<live_dir>/<arm>/<run_id>.realtime.jsonl``, else
    ``.replay.jsonl``."""
    for suffix in (".realtime.jsonl", ".replay.jsonl"):
        recs = _read_jsonl(live_dir / arm / f"{run_id}{suffix}")
        if recs:
            return recs
    return []


def _median(xs: Sequence[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _secs(a: Any, b: Any) -> float | None:
    da, db = parse_utc(a), parse_utc(b)
    if da is None or db is None:
        return None
    return round((da - db).total_seconds(), 3)


def _match(post: Mapping[str, Any], live_events: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    codes = set(post.get("codes") or [post.get("code")])
    for ev in live_events:
        if ev.get("kind") == post.get("kind") and codes & set(ev.get("codes") or []):
            return ev
    return None


def compare_run(run_dir: Path, live_dir: Path, *, replay_check: bool = True) -> dict[str, Any]:
    """The live records of one run against the post-hoc diagnosis of the whole run."""
    from insure_eval import analyst, io_view

    arm = run_dir.parent.name
    diag = analyst.diagnose(run_dir)
    run = io_view.load_run(run_dir)
    attempt = run.attempt
    recs_all = live_records(live_dir, arm, run_dir.name)
    recs = [r for r in recs_all if r.get("attempt") == attempt]
    by_turn = {int(r["turn"]): r for r in recs}
    is_live = any(r.get("kind") == "live" for r in recs)
    last_turn = max(run.turns) if run.turns else 0
    end_io = run.io.get(max(run.io)) if run.io else None
    end_utc = None
    if end_io is not None:
        sent = parse_utc(end_io.get("t_sent_utc"))
        if sent is not None and isinstance(end_io.get("wall_s"), (int, float)):
            end_utc = (sent + timedelta(seconds=float(end_io["wall_s"]))).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    ended_by = (run.outcome or {}).get("ended_by")

    post_events = []
    for e in diag.events:
        lr = by_turn.get(int(e["turn"]))
        m = _match(e, (lr or {}).get("content", {}).get("events") or []) if lr else None
        fws = (e.get("first_wrong_step") or {}).get("turn")
        item = {
            "event_id": e["event_id"], "turn": e["turn"], "kind": e["kind"], "code": e["code"], "codes": e["codes"],
            "root_event": not e.get("parent"), "causal": e["code"] in CAUSAL_CODES,
            "post_root": e.get("localizer_root"), "post_class": e.get("mechanical_cause"), "post_first_wrong_turn": fws,
            "live_recorded": lr is not None, "detected": m is not None,
        }
        if m is not None:
            item.update(
                detect_turn=e["turn"], latency_turns_from_event=0,
                latency_turns_from_first_wrong_step=(e["turn"] - fws) if isinstance(fws, int) else None,
                latency_s=_secs(lr["observed"]["wall_utc"], lr["content"].get("model_reply_utc")) if is_live else None,
                live_root=m.get("root"), live_class=m.get("cause_class"),
                same_class=m.get("cause_class") == e.get("mechanical_cause"),
                same_first_wrong_turn=(m.get("first_wrong_step") or {}).get("turn") == fws)
        post_events.append(item)

    post_at: dict[int, list[Mapping[str, Any]]] = {}
    for e in diag.events:
        post_at.setdefault(int(e["turn"]), []).append(e)
    live_events = []
    for t, r in sorted(by_turn.items()):
        for ev in r.get("content", {}).get("events") or []:
            confirmed = any(p.get("kind") == ev.get("kind") and set(p.get("codes") or []) & set(ev.get("codes") or [])
                            for p in post_at.get(t, []))
            live_events.append({"event_id": ev["event_id"], "turn": t, "kind": ev["kind"], "primary": ev["primary"],
                                "cause_class": ev.get("cause_class"), "chain_root": ev.get("chain_root") == ev["event_id"],
                                "confirmed_post_hoc": confirmed})

    # per code and turn: the post-hoc labels (whole run) against the live flags (prefix)
    code_cmp: dict[str, dict[str, int]] = {}
    for lab in diag.labels:
        t = int(lab["turn"])
        post_codes = set(lab.get("codes") or [])
        live_codes = {f["code"] for f in (by_turn.get(t) or {}).get("content", {}).get("flags") or []}
        for c in post_codes | live_codes:
            d = code_cmp.setdefault(c, {"both": 0, "post_only": 0, "live_only": 0})
            if c in post_codes and c in live_codes:
                d["both"] += 1
            elif c in post_codes:
                d["post_only"] += 1
            else:
                d["live_only"] += 1

    flagged = [r for _, r in sorted(by_turn.items()) if any(ev for ev in r.get("content", {}).get("events") or [])]
    first = flagged[0] if flagged else None
    lead = {"ended_by": ended_by, "last_turn": last_turn,
            "first_flag_turn": int(first["turn"]) if first else None,
            "lead_turns": (last_turn - int(first["turn"])) if first else None,
            "lead_s": _secs(end_utc, first["observed"]["wall_utc"]) if (first and is_live) else None}

    consistency = None
    if replay_check:
        rep = replay(run_dir)
        want = {(r["attempt"], r["turn"]): content_key(r) for r in rep}
        have = {(r["attempt"], r["turn"]): content_key(r) for r in recs_all}
        equal = sum(1 for k, v in want.items() if have.get(k) == v)
        consistency = {"replay_records": len(want), "live_records": len(have), "equal": equal,
                       "missing_live": sorted(f"a{a}t{t}" for (a, t) in want if (a, t) not in have),
                       "different": sorted(f"a{a}t{t}" for (a, t) in want if (a, t) in have and have[(a, t)] != want[(a, t)]),
                       "extra_live": sorted(f"a{a}t{t}" for (a, t) in have if (a, t) not in want)}
    errors = sum(1 for r in recs if r.get("content", {}).get("error"))
    return {"arm": arm, "run_id": run_dir.name, "attempt": attempt, "kind": "live" if is_live else "replay",
            "turns": last_turn, "live_records": len(recs), "analysis_errors": errors, "ended_by": ended_by,
            "outcome_verdict": (diag.packet.get("session") or {}).get("outcome"),
            "post_events": post_events, "live_events": live_events, "codes": code_cmp, "lead": lead,
            "consistency": consistency,
            "non_causal_post_codes": sorted({e["code"] for e in diag.events if e["code"] in NON_CAUSAL_CODES})}


def _rate(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def summarise(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The registered summaries over a set of compared runs."""
    pe = [e for r in runs for e in r["post_events"]]
    roots = [e for e in pe if e["root_event"]]
    roots_c = [e for e in roots if e["causal"]]
    det = [e for e in roots_c if e["detected"]]
    all_c = [e for e in pe if e["causal"]]
    le = [e for r in runs for e in r["live_events"]]
    lat_t = [e["latency_turns_from_first_wrong_step"] for e in det if e.get("latency_turns_from_first_wrong_step") is not None]
    lat_s = [e["latency_s"] for e in det if e.get("latency_s") is not None]
    non_causal: dict[str, int] = {}
    for e in pe:
        if not e["causal"]:
            non_causal[e["code"]] = non_causal.get(e["code"], 0) + 1
    by_code: dict[str, dict[str, int]] = {}
    for r in runs:
        for c, d in r["codes"].items():
            x = by_code.setdefault(c, {"both": 0, "post_only": 0, "live_only": 0})
            for k in x:
                x[k] += d[k]
    leads = [r["lead"] for r in runs if r["lead"]["first_flag_turn"] is not None]
    abstain = [x for x in leads if x["ended_by"] in ("give_up", "budget", "no_tool_calls", "max_turns")]
    classes: dict[str, int] = {}
    roots_live: dict[str, int] = {}
    for e in le:
        k = str(e["cause_class"])
        classes[k] = classes.get(k, 0) + 1
        if e["chain_root"]:
            roots_live[k] = roots_live.get(k, 0) + 1
    post_classes: dict[str, int] = {}
    for e in roots:
        k = str(e["post_class"])
        post_classes[k] = post_classes.get(k, 0) + 1
    cons = [r["consistency"] for r in runs if r["consistency"] is not None]
    rec_total = sum(c["replay_records"] for c in cons)
    rec_equal = sum(c["equal"] for c in cons)
    n_runs = len(runs)
    return {
        "runs": n_runs, "turns": sum(r["turns"] for r in runs),
        "primary": {
            "post_root_events": len(roots), "post_root_events_causal": len(roots_c), "detected_live": len(det),
            "recall": _rate(len(det), len(roots_c)),
            "median_latency_turns_from_first_wrong_step": _median(lat_t),
            "median_latency_s_from_model_reply": _median(lat_s),
        },
        "all_post_events": {"events": len(pe), "causal": len(all_c), "detected": sum(1 for e in all_c if e["detected"]),
                            "recall": _rate(sum(1 for e in all_c if e["detected"]), len(all_c))},
        "root_agreement": {"same_class": sum(1 for e in det if e.get("same_class")),
                           "same_first_wrong_turn": sum(1 for e in det if e.get("same_first_wrong_turn")),
                           "of": len(det)},
        "false_flags": {"live_events": len(le), "unconfirmed": sum(1 for e in le if not e["confirmed_post_hoc"]),
                        "rate": _rate(sum(1 for e in le if not e["confirmed_post_hoc"]), len(le))},
        "non_causal_post_events": dict(sorted(non_causal.items())),
        "codes": dict(sorted(by_code.items())),
        "lead": {"runs_flagged": len(leads), "median_lead_turns": _median([x["lead_turns"] for x in leads]),
                 "median_lead_s": _median([x["lead_s"] for x in leads if x["lead_s"] is not None]),
                 "abstain_runs_flagged": len(abstain),
                 "median_lead_turns_before_abstain": _median([x["lead_turns"] for x in abstain]),
                 "median_lead_s_before_abstain": _median([x["lead_s"] for x in abstain if x["lead_s"] is not None])},
        "live_class_rates_per_run": {k: round(v / n_runs, 4) for k, v in sorted(classes.items())} if n_runs else {},
        "live_chain_root_rates_per_run": {k: round(v / n_runs, 4) for k, v in sorted(roots_live.items())} if n_runs else {},
        "post_root_class_rates_per_run": {k: round(v / n_runs, 4) for k, v in sorted(post_classes.items())} if n_runs else {},
        "consistency": {"records": rec_total, "equal": rec_equal, "rate": _rate(rec_equal, rec_total),
                        "runs_checked": len(cons)},
        "analysis_errors": sum(r["analysis_errors"] for r in runs),
    }


def report_md(rep: Mapping[str, Any]) -> str:
    """The compare report as Markdown."""
    lines = ["# Live root-cause analysis against the post-hoc diagnosis", "",
             f"Written {rep['written_utc']} by insure_eval.realtime compare (records: {rep['live_dir']}).", "",
             "The post-hoc reference is analyst.diagnose on the whole finished run: it uses the outcome, the end-of-run "
             "codes and later turns. That is allowed here for evaluation only; no live record was made from it. "
             "A live record of turn t was made from the bytes of turns 1..t only.", ""]
    if rep.get("replay_only"):
        lines += ["**These are replay records of finished runs, not live records**: detection and lead in turns are "
                  "what a live watcher would have recorded (live == replay is the tested property), but no latency in "
                  "seconds exists.", ""]
    for name, s in [*rep["batches"].items(), ("all", rep["all"])]:
        p = s["primary"]
        lines += [f"## {name}", "",
                  f"* runs {s['runs']}, turns {s['turns']}, analysis errors {s['analysis_errors']}",
                  f"* **primary**: post-hoc root-cause events {p['post_root_events']}, of which causal "
                  f"{p['post_root_events_causal']}; flagged live {p['detected_live']} (recall {p['recall']}); median "
                  f"latency {p['median_latency_turns_from_first_wrong_step']} turns from the post-hoc first wrong step, "
                  f"{p['median_latency_s_from_model_reply']} s from the model's reply",
                  f"* all post-hoc events: {s['all_post_events']}",
                  f"* root agreement on detected events: {s['root_agreement']}",
                  f"* live flags not confirmed post-hoc: {s['false_flags']['unconfirmed']} of "
                  f"{s['false_flags']['live_events']} (rate {s['false_flags']['rate']})",
                  f"* lead before the run ended: {s['lead']}",
                  f"* live == replay: {s['consistency']}",
                  f"* post-hoc events with a non-causal primary code: {s['non_causal_post_events']}",
                  f"* live flag rates per run by cause class: {s['live_class_rates_per_run']}",
                  f"* live chain roots per run by cause class: {s['live_chain_root_rates_per_run']}",
                  f"* post-hoc root events per run by cause class: {s['post_root_class_rates_per_run']}", ""]
    lines += ["## Codes: post-hoc labels (whole run) against live flags (prefix), turns", "",
              "| code | causal | both | post-hoc only | live only |", "|---|---|---|---|---|"]
    for c, d in rep["all"]["codes"].items():
        lines.append(f"| {c} | {'yes' if c in CAUSAL_CODES else 'no'} | {d['both']} | {d['post_only']} | {d['live_only']} |")
    lines += ["", "## Non-causal codes (never live)", ""]
    lines += [f"* {c}: {why}" for c, why in NON_CAUSAL_CODES.items()]
    return "\n".join(lines) + "\n"


def compare(live_dir: str | Path, batch_dirs: Sequence[str | Path], out: str | Path, *,
            replay_check: bool = True) -> dict[str, Any]:
    """Compare live records with the post-hoc diagnosis for every run of the batches; writes
    ``compare.json``, ``compare.md`` and ``runs.jsonl`` to ``out``."""
    live = Path(live_dir)
    out_dir = Path(out)
    batches: dict[str, Any] = {}
    all_runs: list[dict[str, Any]] = []
    for b in batch_dirs:
        bd = Path(b)
        runs = []
        for rd in run_dirs(bd):
            if not (rd / TRANSCRIPT).is_file():
                continue
            runs.append(compare_run(rd, live, replay_check=replay_check))
        batches[bd.name] = summarise(runs)
        all_runs += runs
    rep = {"written_utc": utc_iso(), "live_dir": str(live), "batches": batches, "all": summarise(all_runs),
           "replay_only": bool(all_runs) and all(r["kind"] == "replay" for r in all_runs),
           "causal_codes": sorted(CAUSAL_CODES), "non_causal_codes": NON_CAUSAL_CODES,
           "non_causal_analyses": NON_CAUSAL_ANALYSES, "realtime_sha256": module_sha256()}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compare.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (out_dir / "compare.md").write_text(report_md(rep), encoding="utf-8")
    with open(out_dir / "runs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in all_runs:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return rep


# ----------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m insure_eval.realtime", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch", help="follow batch folders live and write one record per completed turn")
    w.add_argument("batch_dirs", nargs="+", type=Path)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--poll", type=float, default=DEFAULT_POLL_S)
    w.add_argument("--until-done", action="store_true",
                   help="exit after a final pass once the stop file exists (default <out>/watch.stop)")
    w.add_argument("--stop-file", type=Path, default=None)
    w.add_argument("--once", action="store_true", help="one pass, then exit")
    r = sub.add_parser("replay", help="the prefix analysis of finished runs, truncated at each turn")
    r.add_argument("dirs", nargs="+", type=Path, help="run folders or batch folders")
    r.add_argument("--out", type=Path, default=None, help="write <out>/<batch>/<run_id>.replay.jsonl (else stdout)")
    c = sub.add_parser("compare", help="live records against the post-hoc diagnosis, after the runs")
    c.add_argument("live_dir", type=Path)
    c.add_argument("batch_dirs", nargs="+", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--no-replay-check", action="store_true")
    s = sub.add_parser("sample", help="print the registered stratified sample of blind captures")
    s.add_argument("--seed", type=int, default=SAMPLE_SEED)
    args = p.parse_args(argv)

    if args.cmd == "sample":
        print(json.dumps({"seed": args.seed, "groups": draw_sample(args.seed), "levels": sample_levels(args.seed)}, indent=1))
        return 0
    if args.cmd == "watch":
        try:
            watcher = Watcher(args.batch_dirs, args.out, poll=args.poll, until_done=args.until_done,
                              stop_file=args.stop_file, once=args.once)
        except ValueError as exc:
            print(f"cannot run: {exc}", file=sys.stderr)
            return 2
        return watcher.run()
    if args.cmd == "replay":
        targets: list[Path] = []
        for d in args.dirs:
            if (d / TRANSCRIPT).is_file():
                targets.append(d)
            else:
                targets += [rd for rd in run_dirs(d) if (rd / TRANSCRIPT).is_file()]
        if not targets:
            print("cannot run: no run folder with a transcript", file=sys.stderr)
            return 2
        for rd in targets:
            work = Path(tempfile.mkdtemp(prefix="insure-replay-"))
            try:
                recs = replay(rd, work_dir=work / rd.name)
            finally:
                shutil.rmtree(work, ignore_errors=True)
            if args.out is None:
                for rec in recs:
                    print(json.dumps(rec, ensure_ascii=False, default=str))
                continue
            path = args.out / rd.parent.name / f"{rd.name}.replay.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                for rec in recs:
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            print(f"{rd.parent.name}/{rd.name}: {len(recs)} records, "
                  f"{sum(len(x['content']['events']) for x in recs)} live events", flush=True)
        return 0
    if args.cmd == "compare":
        missing = [str(b) for b in args.batch_dirs if not Path(b).is_dir()]
        if missing or not Path(args.live_dir).is_dir():
            print(f"cannot run: missing {missing or args.live_dir}", file=sys.stderr)
            return 2
        rep = compare(args.live_dir, args.batch_dirs, args.out, replay_check=not args.no_replay_check)
        cons = rep["all"]["consistency"]
        print(f"compare: {rep['all']['runs']} runs; recall {rep['all']['primary']['recall']}; "
              f"live == replay {cons['equal']}/{cons['records']}; written to {args.out}")
        return 0 if cons["records"] == cons["equal"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
