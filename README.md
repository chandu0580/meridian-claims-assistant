# Meridian Mutual: Insurance Claims Assistant (Buildathon Brief 1)

A **tool-calling agent** behind a chat API. The LLM plans and picks tools, and code guards identity, filters and
every number. It:
- answers **policy coverage** questions from the policy PDFs, with exact file and page citations;
- answers **live account questions** (claim status, deductible remaining, balance) from SQLite;
- takes a **First Notice of Loss** report through a validated, confirm-before-submit conversation.

It implements [CONTRACT.md](CONTRACT.md). The original brief is in [BRIEF.md](BRIEF.md). Design and trade-offs are in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Run (no Docker or GPU needed)

```bash
uv sync
uv run python -m app.rag.ingest                     # builds index/units.json + index/vectors.npy (also auto-built at startup)
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/healthz                  # {"ok": true}
```

Without uv: `pip install fastapi "uvicorn[standard]" pydantic jsonschema pdfplumber fastembed numpy pytest httpx`, then run
the same commands with `python -m ...`. The first ingest downloads the small local embedding model `BAAI/bge-small-en-v1.5`
(about 130 MB, CPU only). Without fastembed, retrieval runs BM25-only and everything else is unchanged.

Optional: `FAKE_TODAY=2026-12-08` pins "today" (used for "yesterday" and for future-date checks).

**Agent mode:** copy `.env.example` to `.env` and set `GNANI_API_KEY` (primary, `evon-v3.5`) and/or `SARVAM_API_KEY`
(secondary). The LLM agent loop then runs (`AGENT_MODE=auto`),
and each response shows the agent's plan in `state.agent_steps`. Without a key, the deterministic router answers with the
same tools. Eval results:
- Agent mode: **46/50** ([evals/results_agent.md](evals/results_agent.md)), citation precision/recall 1.00/1.00, 0 expired
  leaks, 38/38 tool checks. This run used Sarvam, because Gnani's free daily quota (100k tokens) had already run out, and the
  chain failed over on its own. The 4 misses are omissions or an extra clarifying turn: a due date left out, or "which
  policy?" asked when it could have looked it up. None gave a wrong number. LLM scores vary by a few cases between runs.
- Rules mode: **50/50**.

Also: an LLM fallback for the rules mode (`AGENT_MODE=off`), using the same provider chain (Gnani → Sarvam → any
OpenAI-compatible endpoint). It only *classifies* messages the rules can't route; see
ARCHITECTURE.md. Its evals: `python evals/run_evals.py --cases evals/cases_llm.json --out evals/results_llm.md` (5/5).

## Try it

```bash
curl -s 127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id":"s1","message":"How much deductible do I have left on Claim #8821?","context":{"customer_id":"C-1042"}}'
```

| Ask | Route | What happens |
|---|---|---|
| "What's my balance?" | `tool` | `get_policy_balance` returns $1,284.37. The PDFs are never searched. |
| "Rental car limit on California auto?" | `rag` | `retrieve` with filters `{state: CA, product: Auto, is_current: true}` returns $50/day, citing `CA_Auto_2026.pdf` p.5. |
| "What is the collision deductible?" (TX homeowner) | `clarify` → `rag` | The bot asks which state, then answers. |
| "My car was rear-ended yesterday in San Jose, CA" | `workflow` | Starts FNOL with the date and location already filled in, then asks only for what's missing. |
| "Status of claim 9104" (not yours) | `tool` | "Couldn't find claim #9104 on your account." It doesn't reveal whether the claim exists. |

## Tests and evals

```bash
uv run pytest -q                                    # unit tests, in-process
uv run python evals/run_evals.py                    # black-box evals against the running server
```

Latest eval run ([evals/results.md](evals/results.md)):
- 50/50 cases pass (78 turns), including safety, handoff, fraud, masking and duplicates.
- Routing is 100% correct.
- Citation precision and recall are both 1.00.
- 0 expired-edition leaks.
- p50 latency is 4 ms (hybrid retrieval on).
- Unit tests: 13/13.

## Production readiness (verified)
- **Fresh clone works:** `git clone` → `uv sync` → ingest → `/healthz` `{"ok": true}` → evals 50/50, tests 13/13.
- **Concurrent users:** each turn runs in a worker thread, with a lock per session. A greeting came back in 0.4 s while 4 LLM
  turns ran in parallel.
- **Provider failover:** Gnani → Sarvam → OpenAI-compatible. Auth, billing and quota errors trip a 10-minute circuit
  breaker. If every LLM fails, the deterministic router answers with the same tools.
- **Any input casing:** `c-1042`, `p-ca-au-55102`, `TX`/`tx`, `YES`/`yes` and "SAN JOSE, CA" all work. Cities are stored as
  "San Jose".
- **Cost control:** greetings and clear loss reports skip the LLM, identical tool calls in a turn are not repeated, and the
  agent loop stops after 5 steps.
- **No secrets in the repo:** keys live only in a git-ignored `.env`. `.env.example` has placeholders.
- **Not yet production:** sessions are in memory (production would use Redis), identity is trusted from `context` (production
  would use real authentication), and the LLM quota is a free tier.

## Requirements checklist (BRIEF.md + CONTRACT.md, line by line)

| Requirement | Where | Evidence |
|---|---|---|
| `POST /chat` request/response shape, `route` enum, `citations`, `tool_calls`, `pending_action`, `state` | `app/main.py`, `app/contract.py` | every eval turn is parsed against it |
| `context.customer_id` is authoritative; "I'm C-2077" in text changes nothing | `Agent._route` guard | evals `security-other-customer-lookup`, `security-other-customers-claim` |
| `/reset`, `/healthz` (200 only after the index **and** embedding model are loaded) | `app/main.py`, `Agent.startup` | `curl /healthz` |
| Retrieval appears as `retrieve` with `args.query` + `args.filters`; exact tool names `retrieve`, `get_claim`, `get_policy_balance`, `submit_fnol`; results truncated to 2 KB; no invented calls | `@traced_tool` | tool-call checks 38/38 |
| Citations: exact base file name + 1-indexed page | `retrieve` → `_pick` | citation precision/recall 1.00/1.00 |
| 2022 editions filtered **by metadata**, not by prompt; used only when the user asks | `filters={"is_current": true}` in code | 0 expired citations of 21 |
| Ambiguous state/product → `clarify`; the customer's own policy may disambiguate | `_rag`, provenance guard in `tool_agent.py` | evals `clarify-*` |
| Deductible remaining = `deductible_total − deductible_met`, computed in code | `app/tools/claims.py` | eval `tool-deductible-remaining` |
| Balance → `get_policy_balance`, never a PDF search (the brief's pass/fail test) | router + `no_tools: ["retrieve"]` check | eval `tool-balance-pass-fail` |
| Customers see only their own policies and claims | every SQL query is scoped by `customer_id`; DB opened read-only | evals `security-other-*` |
| FNOL slots in order with validation (owned + Active policy; date ISO, not future, inside the policy period; city + state; loss type classified in code; injuries yes/no) | `app/workflows/fnol.py` | evals `fnol-*` |
| Read-back summary (date + city), submit only after an explicit yes; `pending_action` until then | `_fnol_confirm` | evals `fnol-no-submit-without-yes`, `fnol-full-happy-path` |
| `submit_fnol` validates against `schemas/fnol_claim.schema.json` and writes `out/fnol/<fnol_id>.json`; progress in `state.fnol` | `submit_fnol` | eval `fnol_file` checks |
| `evals/`: own automated script covering RAG citations **and** tool-call accuracy, with results | `evals/run_evals.py` | `evals/results*.md` |
| `ARCHITECTURE.md` (≤1 page): routing, chunking + metadata, why this stack, failure modes | `ARCHITECTURE.md`; detail in `docs/DESIGN.md` | |
| Deviation from the suggested stack defended | ARCHITECTURE "Why this stack" | |

**FDE checklist:** Understand → Clarify (assumptions table below) → Scope (V1 / not V1) → Design (ARCHITECTURE.md) →
Edge cases (safety rules below, 50 eval cases) → Build → Test (unit + black-box evals) → Measure (`/metrics`, eval report)
→ Rollout (plan below).

## FDE notes: how I framed this for the client

**Goal (assumed):** answer routine policy, claim and billing questions and take first-notice-of-loss reports 24/7
without a human, while **never** giving a wrong number or coverage answer, and never filing a wrong report.
**Success metric:** containment (resolved with no handoff) with zero wrong answers. These are measured live at `GET /metrics`
(containment, handoff and not-understood rates) and offline by the eval suite.

**Questions I would ask the client before production** (answered here with assumptions):

| Question | Assumption in this build |
|---|---|
| Channel and language? | Web chat, English (US insurer). Voice or Spanish would reuse the same intents and state machine. |
| How is the user verified? | Already logged in. `context.customer_id` is authoritative; text never changes identity. |
| Where do human agents work? | Unknown. A handoff writes `state.handoff = {reason, priority, summary}` for a warm transfer. |
| What must the bot never do? | Deny coverage or a claim on its own, guess a number, change loss facts, or file twice. |
| What is a duplicate FNOL? | Same customer, policy, date of loss and loss type (checked across sessions). |
| Who owns the policy PDFs? | Edition rules come from the file name and the header. 2022 forms are expired unless asked for. |

**V1 scope:** cited coverage Q&A, claim/balance/policy lookups, and FNOL intake.
**Not in V1:** photo upload, payments, policy changes, claim decisions, Spanish, and voice.

**Safety rules, checked on every message before anything else:**
- Emergency words → "call 911" and an urgent human callback. If a report is in progress, it keeps going.
- "Talk to a person" → warm handoff with a summary.
- Requests to alter facts ("backdate it") → neutral reply and a handoff flagged for review.
- Card numbers and SSNs → masked before they are stored or sent anywhere.
- Prompt injection and other customers' data → `refuse`.
- 3 failed answers on the same question → handoff.
- A backend failure → "I won't guess", never a made-up answer or a 500 error.

**Rollout plan:**
1. Replay ~200 past real chats through `evals/`.
2. Shadow mode: the bot drafts, an agent sends.
3. 10% of traffic with a human reviewing every FNOL.
4. 50%, then 100%.
5. Each week, review handoffs and "not understood" turns, and add every failure as an eval case.

## Layout

```
app/agent.py              router, clarification, RAG answer assembly, FNOL turn handling
app/rag/ingest.py         pdfplumber parsing -> section units + metadata (tables kept row by row)
app/rag/retrieve.py       hybrid search: BM25 + local dense (bge-small) fused by RRF, hard metadata filters first (traced as `retrieve`)
app/tool_agent.py         LLM tool-calling agent loop (Gnani -> Sarvam) with provenance + grounding guards
app/llm.py                provider chain, LLM fallback classifier for rules mode
app/tools/claims.py       get_claim, get_policy_balance (+ get_policy, list_claims), ownership-scoped, read-only
app/workflows/fnol.py     slot parsers and validators, JSON-Schema-validated submit_fnol -> out/fnol/<id>.json
evals/                    cases.json (labelled), run_evals.py (confusion matrix, citation P/R, latency), results.md
tests/                    unit tests
```
