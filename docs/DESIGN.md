# Design details: Meridian claims assistant (one-page summary: ../ARCHITECTURE.md)

**Principle: the LLM plans; code guards.** Live values come only from SQL tools, coverage wording only from the
policy PDFs, and every number in a reply must appear in a tool result.

## It is an agent: an LLM tool-calling loop (`app/tool_agent.py`)
```
code guards ─► LLM agent loop (≤5 steps): think → call tool → code executes → observe → … → final answer
            ─► grounding gate ─► reply        (any failure → the deterministic router answers instead)
```
- **Tools the LLM chooses from:**
  - read: `search_policy`, `get_claim`, `list_claims`, `get_policy_balance`, `get_policy`;
  - hand-off to code: `start_loss_report` (FNOL state machine), `ask_user` (clarify), `handoff_to_human`.
- **Model:** Gnani `evon-v3.5` (primary) with native function calling, then Sarvam `sarvam-105b-conversations`, then any
  OpenAI-compatible endpoint. A circuit breaker skips a provider for 10 minutes after an auth or billing error.
- **Example plan.** "Does my car policy pay for a rental?" → `get_policy` (finds the CA Auto policy) → `search_policy(CA, Auto)` →
  a cited answer. The plan is exposed in `state.agent_steps`.
- **Code guards the LLM can't override:**
  1. `customer_id` is injected by code.
  2. The 2026-only filter is applied in code. 2022 is allowed only if the user wrote it.
  3. **Provenance:** a search whose state or product didn't come from the user's words or their own policies is rejected,
     which forces `ask_user`.
  4. **Grounding:** every number in the answer must appear in a tool result, and a coverage claim needs a citation.
     If either check fails, the answer is blocked and the deterministic router replies.
  5. A clear "report a loss" goes straight to the strict FNOL workflow.
- **Modes:** `AGENT_MODE=auto` (the default) runs the agent when a key is configured. With no key (e.g. a grader without
  secrets), the deterministic router below handles everything with the same tools.

## Guards and the deterministic router (`app/agent.py`)
The deterministic router is also the fallback. Every decision is visible in `route` and `tool_calls`.

1. **Guards first, on every message (also mid-form):**
   - Card numbers and SSNs are masked.
   - Emergency → "call 911" plus an urgent handoff. An in-progress report continues.
   - "Talk to a person", or 3 failed answers to one question → warm handoff (`state.handoff`: reason, priority, summary of the slots).
   - Requests to alter loss facts → handoff flagged for review.
   - Prompt injection, or another customer's data → `refuse`. "I'm C-2077" is ignored because identity comes only from `context.customer_id`.
   - Any backend error → "I won't guess", never a 500.
2. **An active FNOL owns the turn:** cancel, a side question (answered, then the form resumes), or the next slot.
3. **Pending clarification:** a short reply such as "Texas" or "renters" is merged into the original question.
4. **Intent rules:**
   - Deadline question → `rag`.
   - Claim id or claim words → `get_claim` (or `list_claims` → ask which).
   - "report/file a claim" → `workflow`.
   - balance/owe/bill → `get_policy_balance`.
   - "my deductible/status" → `get_policy` (the **elected** deductible is a DB value, never the PDF).
   - Coverage words or a topic ("rideshare", "mold") → `rag`.
   - Incident narrative → `workflow`.
   - Greeting → `smalltalk`.
   - Anything else → `clarify`.
5. **RAG disambiguation:** state and product come from the message, then from the topic ("towing" → Auto),
   then from the customer's own policies (a traced `get_policy` call). If still ambiguous → `clarify`. It never guesses.

## Multi-turn state (25%)
- Sessions are keyed by `session_id` (in memory).
- FNOL is a state machine (`app/workflows/fnol.py`): `policy_number → date_of_loss → location → loss_type_and_description → injuries → confirm`.
- Details volunteered early ("rear-ended yesterday in San Jose, CA") are kept and **validated in slot order**, so the bot never asks twice:
  - the policy must be owned and Active;
  - the date must not be in the future and must fall inside the policy period;
  - the location needs a city and state (if only a city is given, it asks for the state);
  - `loss_type` is classified in code.
- `submit_fnol` runs only after an explicit YES:
  - before that, the record sits in `pending_action`;
  - corrections ("no, the date was 2026-12-05") re-validate and re-confirm;
  - a repeated YES never files twice.
- Progress is exposed in `state.fnol`.

## Chunking and metadata (25%)
- **Parsing.** pdfplumber reads text and **tables** page by page. Every page is one section, because all 24 forms share the 7-page layout.
- **Units.** Each section is stored as units: one sub-heading plus its sentences, or one table row with its label
  ("Collision - Standard Deductible: $500"). A value is never separated from its label.
- **Boilerplate.** Filler sentences that appear on 3 or more different page numbers across the corpus are dropped (e.g. "Payment
  of a claim under one coverage..."). Real provisions, such as the 30- vs 14-day notice, appear on one page only, so they are kept.
- **Metadata.** Each unit carries `source, page, section, state, product, edition_year, is_current, form_id`. It is parsed from the
  document header **and** the file name, and a mismatch is logged (the document wins).
- **Expired editions are blocked by filter, not by prompt.** `retrieve` applies `{"state","product","is_current":true}`
  in code **before** ranking. 2022 is searched only when the user names it (`{"edition_year":2022}`), and the answer then says it is expired.
- **Hybrid ranking (`app/rag/retrieve.py`).** Two retrievers over the *same filtered* units, fused with Reciprocal Rank Fusion
  (k=60, ties go to the exact-term match):
  - **BM25** with a small synonym table ("Uber" → rideshare/transportation network, "sewer backup" → water back-up). It wins on
    exact policy terms, form numbers and table rows ("Collision - Standard Deductible: $500").
  - **Dense:** `BAAI/bge-small-en-v1.5` (384-d), run locally through fastembed (ONNX on CPU). Unit vectors are built at
    ingest (`index/vectors.npy`), queries use the bge search instruction and are cached. It adds recall for paraphrase
    that shares no policy term. Measured on this corpus, most questions do use policy terms, so BM25 usually leads and dense
    mostly re-orders the candidates.
  - **Why this model:** it is already local (no key, no GPU, no data leaves the machine), small (about 130 MB, about 5 ms per
    query), and strong for English retrieval at its size. A hosted model (Jina, OpenAI) would add a key the grader may not have
    and send policy text out, for no gain on 234 units.
  - **Abstention** is calibrated, not prompted. The lead unit must have BM25 ≥ 2.5 **or** cosine ≥ 0.68. Off-topic and
    absent-topic queries ("rideshare" on TX Renters, "flood" on TX Renters, "weather") peak at a cosine of 0.46 to 0.57, while
    true matches start at about 0.72. Below the bar, the bot says it couldn't find the answer and offers an agent.
  - **Degrades safely:** without fastembed or the vectors file, `retrieve` runs BM25-only (`EMBEDDINGS=off` forces it).

## Why this stack (deviation from the suggested one)
| Suggested | Used | Reason |
|---|---|---|
| Docling | pdfplumber (MIT) | These are text PDFs with simple tables. pdfplumber gives page numbers and table cells exactly, with no model download. |
| Qdrant + embeddings | In-process hybrid (BM25 + bge-small dense, RRF) | 234 units fit in memory (a 360 KB vector matrix). Filters are applied before both retrievers, like Qdrant payload filters, so moving to Qdrant (with its native hybrid query) is a change to `retrieve()` only. |
| LLM via Ollama | Hosted LLM (Gnani → Sarvam) as the planner, code as the source of facts | The LLM plans and phrases; every number must come from a tool result (grounding gate). Without a key, the deterministic router answers with extractive quotes (p50 5 ms, no GPU). |

**Optional LLM fallback router (`app/llm.py`): built, and off unless a key is set.**
- **When it runs.** Only when the rules find no intent.
- **What it does.** It *classifies* the message and nothing more. It returns JSON
  (`{"intent","state","product","claim_id"}`), and code validates it: unknown intents are rejected and junk values are nulled.
  The same code paths (retrieve, SQL tools, FNOL) then do the work. The LLM never writes an answer or a number.
- **Provider chain.** Gnani `evon-v3.5`, then **Sarvam** (`sarvam-105b-conversations`, about 0.3 to 1 s), then any OpenAI-compatible endpoint. If every provider fails, the turn falls back to the safe `clarify`.
- **Tracing.** Each call is traced as the `llm_route` tool.
- **Privacy.** Only the message text is sent: no DB rows and no customer ids.
- **Effect on evals.**
  - The core suite scores 50/50 with the LLM on **and** off.
  - The LLM-only set (`evals/cases_llm.json`) scores 5/5. It covers slang ("dinged my ride" → FNOL),
    "any news on 8821" → `get_claim`, plain-language coverage questions → cited RAG, and off-topic → `refuse`.

## Evals
`evals/run_evals.py` is a black-box run through the contract: 50 labelled cases, 78 turns. Latest run (`evals/results.md`):
- 50/50 cases pass, with routing 77/77 and tool checks 38/38.
- Citation precision and recall are both 1.00 (source and page).
- 0 expired-edition citations.
- Latency p50 is 4 ms (rules mode, hybrid retrieval on).

The run also reports a routing confusion matrix and results by tag. Unit tests: `pytest tests/`.

## Known failure modes
- **Keyword router:** unusual phrasing falls back to a generic `clarify` (safe, but an extra turn). The LLM fallback
  covers most of these cases when a key is set. A message that wrongly *matches* a rule never reaches the LLM.
- **Extractive answers:** they can't synthesise across sections ("what is my total exposure?"), and the wording is stiff.
- **Multi-intent:** only claim plus balance in one turn is supported.
- **Dates and locations:** only common formats are parsed (ISO, US mm/dd/yyyy, "Dec 3", "yesterday"). Anything else is re-asked.
- **Sessions:** in-memory and single-process. Production needs Redis or a checkpointer. FNOL de-duplication
  scans `out/fnol/` (fine for a prototype; production would use a unique key in the claims DB).
- **Safety rules:** emergency and fraud detection are keyword lists. They catch the obvious cases; a human queue reviews the rest.
- **Language and channel:** English web chat only. Voice and Spanish are V2 and reuse the same state machine.
- **Scope:** the "not found" threshold is tuned on this corpus. There is no human-handoff integration yet; the bot only gives the claims phone number.
