# Tool names, token accounting and long-term memory (8 to 12 October 2026)

gpt-oss:20b (Ollama 0.32.14) ran mode M on emsec 0.3.1 over the 18 training captures, 2 trials each. Every batch uses the same 36 case ids and per-trial seeds, so runs pair one to one. All tests pass (555 with Ollama up and `INSURE_FULL_CAPTURES=1`). The leakage check is clean on every new batch.

Details are in:

* `DEVELOPER.md` section 14;
* the investigation reports in `runs/investigate-8oct/`;
* the analyses in `runs/names-io-11oct/out/` and `runs/memory-xfit-11oct/analysis-*.md`.

## 1. Incorrect tool names: cause and fixes

**Root cause** (`runs/investigate-8oct/A-names-live`, checked by the critique, E).

* The client threw away gpt-oss's reasoning (`message.thinking`) and never sent it back.
* With no reasoning in the history, the model stops opening its reasoning channel after about two calls.
* At the first step that needs a decision, right after `emsec_invert_timing`, it reasons inside the tool-call header instead: `to=functions.emt...?? Wait the tool name: emsec_invert_waveform`.
* Ollama returns that fragment as the tool name. When the reasoning lands in the arguments instead, Ollama returns an HTTP 500 parse error.

The `?` and `…` characters are fluent hesitation tokens. They are not numeric corruption: sampling, think level, flash attention, KV cache, CPU-only runs and renaming the tools all left the rate unchanged.

**Fix 1: keep the reasoning in the history.** Config fields: `model.history_thinking: keep` and `model.recover_parse_errors: true`.

**Fix 2: named stubs and recovery hints.** Config fields: `context_policy: keep3_named` and `host.recovery_hints: true`.

* With reasoning kept, the model correctly looked up which cleared handle was which. It wrote the lookup as `functions.describe`, because the keep3 stub had dropped the output names.
* Stubs now keep the names, for example `S9 carrier_kind, S10 f_hz`. Never values.
* A recovered lookup word gets a one-sentence correction.

| Batch (36 runs each, same seeds) | Garbled names | Lookup-word names | Refused calls | HTTP-500 turns | Interface errors | Verified |
|---|---|---|---|---|---|---|
| 5 Oct, emsec 0.3.0 | 13 | 0 | 47 | 26 | 60 | 33/36 |
| drop: 0.3.1, old client (`M-drop`) | 17 | 2 | 59 | 18 | 78 | 34/36 |
| keep: reasoning kept (`M-keep`) | **0** | 17 | 26 | **0** | 43 | 34/36 |
| keep + named stubs + hints (`M-named`) | **0** | **3** | **5** | **0** | **8** | 34/36 |

Pre-registered tests (exact cluster-level signed-rank on the 18 capture means):

* **drop vs keep:** interface failures 96 → 43, p = 0.032.
* **keep vs named:** interface errors 43 → 8, p = 0.0088.

Refusals where the right handle was shown only in a stub went 10 → 0, and handles lookups 29 → 5. The only failures are img_24 (both trials, every arm), which the tools cannot decode.

## 2. Tokens: exact definitions

* **Tokens in for one turn** is Ollama's `prompt_eval_count`: the exact token length of the **whole** rendered prompt. That prompt is:
  * the template frame (75 tokens);
  * the tool list (2,707);
  * our instructions (582);
  * the task (about 96);
  * every earlier call, result or stub, and nudge;
  * with `keep`, the earlier reasoning that follows the last nudge.

  The count is the full length even when Ollama serves the prompt from its cache; the cache saves time, not tokens.
* **Tokens in for a run** is the sum over turns, so the preamble is counted on every turn.
* **Tokens out** is `eval_count`: every sampled token. That is the reasoning, the call header, the arguments and the stop token.
* **The counter is exact.** `insure_eval.harmony_tokens` renders Ollama's template offline and counts with o200k_harmony.
  * It equals `prompt_eval_count` with a difference of 0 on every logged turn, which is thousands of requests.
  * It also counts the turns Ollama answered with an HTTP 500, which Ollama itself never reported.
* **Every request and reply is now logged in full** in `<run>/model_io.jsonl.gz`.
  * `python -m insure_eval.io_view <run>` prints each step's new input with tokens by source, and its output (reasoning, text and call) with tokens by part.
  * `python -m insure_eval.leakcheck <batch>` scans every input and output for paths, ids, payload content and truth parameters. Hint files are read only with `--hints`.

| Per run, mean | drop | keep |
|---|---|---|
| Tokens in | 54,580 | 58,875 |
| Tool descriptions, share of tokens in | 63 % | 55 % |
| Kept reasoning, share of tokens in | 0 % | 12.5 % |
| Tokens out | 1,612 | 1,774 |
| Reasoning, share of tokens out | 65 % | 72 % |
| Output not explained by a logged field | 4.7 % | 0.1 % (73 % before the I/O log) |

## 3. Long-term memory: built, then compared

**What was built.** `src/insure_memory` is a procedural memory, as in architecture §7 and tier 1a.

* An offline consolidator turns finished runs into "episodes", reading only a whitelist of fields that excludes model text, numbers and truth.
* Three templates propose items in a closed vocabulary.
* A write gate admits an item only with at least 2 source captures and at least 1 oracle-correct, process-pass source run.
* The audit checks deny-lists, numbers, card values and n-grams against model text, decoded payloads and target-fold truth.
* At most 3 items go into prompt part 4.
* A plan-time guard refuses a memory built from any capture the batch will run.

**Design.** 2-fold cross-fit by capture.

* Each fold's memory was built only from the keep runs on the other fold.
* Arms: OFF (= `M-keep`), ON, and SHAM (a block of the same length copied from the prompt).
* Pre-registered rule: fold B passed the go/no-go, so its result is confirmatory. Fold A did not (0.56 targeted errors per run, threshold 1.0), so it was run as exploratory (`runs/memory-xfit-11oct/DEVIATIONS.md` D1).

**What it learned.** For example:

* "To inspect a handle call handles(op=describe, id=...); describe and list are not tools."
* "emsec_invert_payload: pass carrier_kind the carrier_kind handle from emsec_invert_carrier ..."

| | OFF | SHAM | ON (memory) |
|---|---|---|---|
| Interface errors, fold B (confirmatory, 18 pairs) | 19 | 14 | 5 (p = 0.22) |
| Interface errors, all 36 pairs (exploratory) | 43 | 40 | 11 (p = 0.059; cross-checks 0.044, 0.031) |
| Lookup-word names, all 36 | 17 | 30 | 3 |
| Verified, all 36 | 34/36 | 33/36 | 34/36 |

**Reading.**

* Memory cut interface errors by about 75 %, and SHAM did not, so the content matters.
* The confirmatory fold alone is not significant at 9 captures.
* Memory never lowered success, and its prompt cost (+63 to +112 tokens per turn) was offset by fewer turns.
* The engineering fix (named stubs) reached a similar error level (8) with p = 0.0088.
* So on this ladder, memory rediscovered the same lesson that an interface change now enforces.

## Not done or still open

* All arms ran one after the other, not interleaved. This is recorded, and the Ollama version and model digest are equal across arms.
* img_24 is undecodable by the tools. It now ends without a wrong answer: budget, give_up or no answer.
* The memory experiment ran on the keep client, not on the named-stub client. On the named client there is little left for it to learn.
* Hint-based truth checks (`--hints`) need your sign-off before the evaluator reads hint files.
* Nothing was pushed to git.
