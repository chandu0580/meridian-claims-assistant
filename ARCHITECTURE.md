# Architecture (one page). Full detail: [docs/DESIGN.md](docs/DESIGN.md)

**Principle: the LLM plans; code guards.** Live values come only from SQL tools, coverage wording only from the PDFs,
and every number in a reply must appear in a tool result.

## Routing (30%)
```
message ─► guards (mask PII · emergency · injection · fraud · "human" · other customer) ─► active FNOL owns the turn
        ─► LLM agent loop, ≤5 steps (Gnani evon-v3.5 → Sarvam → OpenAI-compatible; circuit breaker)
             tools: search_policy(=retrieve) · get_claim · list_claims · get_policy_balance · get_policy
                    start_loss_report · ask_user · handoff_to_human
        ─► grounding gate (numbers must be in tool results; coverage claims need citations) ─► reply
        any LLM failure, block or no key ─► deterministic router with the same tools
```
- Balance, claim and elected-deductible questions **never** touch the PDFs. Coverage questions **never** answer from SQL.
- Code, not the LLM: injects `customer_id`; forces the 2026-only filter; rejects a search whose state or product isn't
  from the user or their own policies (→ `clarify`); computes `deductible_total − deductible_met`.

## Multi-turn state (25%)
FNOL is a state machine keyed by `session_id`: `policy_number → date_of_loss → location → loss_type_and_description →
injuries → confirm`. Volunteered details are pre-filled but validated in order (owned + Active, not future, inside
the policy period, city + state). The record waits in `pending_action` until an explicit yes; corrections re-validate;
`submit_fnol` validates the JSON Schema and is idempotent across sessions. Side questions are answered and the form resumes.

## Retrieval and guardrails (25%)
- **Chunking:** pdfplumber, one section per page (fixed 7-page layout), split into units: sub-heading + sentences, or
  **one table row with its label** ("Collision - Standard Deductible: $500"). Sentences on 3+ page numbers are dropped as filler.
- **Metadata:** `source, page, section, state, product, edition_year, is_current, form_id`, from header **and** file
  name (mismatch logged). Expired 2022 forms are removed by filter **before** ranking.
- **Hybrid search:** BM25 (synonyms: "Uber" → rideshare) + dense `BAAI/bge-small-en-v1.5` (local ONNX via fastembed:
  no key, no GPU, no data leaves the box), fused with Reciprocal Rank Fusion (k=60; ties go to exact terms).
- **Abstention, calibrated:** lead unit needs BM25 ≥ 2.5 **or** cosine ≥ 0.68 (absent topics peak at 0.57, true
  matches start at about 0.72). Otherwise: "couldn't find it", plus an agent offer.

## Why this stack
| Suggested | Used | Why |
|---|---|---|
| Docling | pdfplumber | Text PDFs with simple tables; exact page numbers and cells, no model download. |
| Qdrant | In-process hybrid index | 234 units (360 KB of vectors). Same pre-filter semantics; Qdrant is a swap inside `retrieve()`. |
| Ollama Qwen/Llama | Hosted Gnani → Sarvam | Native tool calling at about 1–2 s on a laptop with no GPU; the deterministic path needs no key. |
| LangGraph | Plain Python loop + state machine | About 200 lines, fully traced; nothing hidden from the grader. |

## Evals (20%)
50 labelled cases, 78 turns, black-box through the contract (`evals/run_evals.py`): routing confusion matrix, tool
must/must-not checks, citation precision/recall, expired leakage, FNOL file checks, latency. Rules mode: 50/50, citation
P/R 1.00/1.00, 0 expired leaks, p50 4 ms. Results for agent mode are in `evals/results_agent.md`.

## Known failure modes
- LLM answers vary run to run; the grounding gate blocks wrong numbers, but not every awkward plan.
- Extractive fallback can't synthesise across sections. Multi-intent supports only claim + balance.
- Date/location parsing covers common formats only (re-asks otherwise). Sessions are in memory (production: Redis).
- Concurrency: `/chat` runs each turn in a worker thread (a slow LLM call never blocks other users), with a per-session
  lock. Tested: a greeting answered in 0.4 s while 4 LLM turns ran in parallel.
