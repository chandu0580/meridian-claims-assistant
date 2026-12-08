# Meridian Mutual: Insurance Claims Assistant (Buildathon Brief 1)

A chat API that:
- answers **policy coverage** questions from the policy PDFs, with exact file and page citations;
- answers **live account questions** (claim status, deductible remaining, balance) from SQLite;
- takes a **First Notice of Loss** report through a validated, confirm-before-submit conversation.

It implements [CONTRACT.md](CONTRACT.md). The original brief is in [BRIEF.md](BRIEF.md). Design and trade-offs are in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Run (no Docker, GPU or model download needed)

```bash
uv sync
uv run python -m app.rag.ingest                     # builds index/units.json (also auto-built at startup)
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/healthz                  # {"ok": true}
```

Without uv: `pip install fastapi "uvicorn[standard]" pydantic jsonschema pdfplumber pytest httpx`, then run the same
commands with `python -m ...`.

Optional: `FAKE_TODAY=2026-12-08` pins "today" (used for "yesterday" and for future-date checks).

Optional LLM fallback router (off by default): copy `.env.example` to `.env` and set `SARVAM_API_KEY`, and/or an
OpenAI-compatible `OPENAI_BASE_URL`/`OPENAI_API_KEY`. It only *classifies* messages the rules can't route; see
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
- 43/43 cases pass.
- Routing is 100% correct.
- Citation precision and recall are both 1.00.
- 0 expired-edition leaks.
- p50 latency is 15 ms.

## Layout

```
app/agent.py              router, clarification, RAG answer assembly, FNOL turn handling
app/rag/ingest.py         pdfplumber parsing -> section units + metadata (tables kept row by row)
app/rag/retrieve.py       BM25 + hard metadata filters (traced as `retrieve`)
app/tools/claims.py       get_claim, get_policy_balance (+ get_policy, list_claims), ownership-scoped, read-only
app/workflows/fnol.py     slot parsers and validators, JSON-Schema-validated submit_fnol -> out/fnol/<id>.json
evals/                    cases.json (labelled), run_evals.py (confusion matrix, citation P/R, latency), results.md
tests/                    unit tests
```
