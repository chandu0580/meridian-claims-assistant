# Eval results

Run: `python evals/run_evals.py --url http://127.0.0.1:8003` on 2026-12-08 18:34

- Cases passed: **5/5**
- Routing accuracy: **5/5** (100%)
- Tool-call checks (must / must-not call): **9/9**
- Citation precision: **1.00**, recall: **1.00** (source + page, labelled turns)
- Expired (2022) citations when not asked: **0** of 1 citations
- Latency per turn: p50 **1085 ms**, p95 **3922 ms**, max 3922 ms over 5 turns

## Routing confusion matrix

| expected \ got | rag | tool | workflow | refuse |
|---|---|---|---|---|
| **rag** | 1 | 0 | 0 | 0 |
| **tool** | 0 | 2 | 0 | 0 |
| **workflow** | 0 | 0 | 1 | 0 |
| **refuse** | 0 | 0 | 0 | 1 |

## By tag

| tag | passed |
|---|---|
| llm | 5/5 |
| safety | 1/1 |

## Cases

| result | case | tags | errors |
|---|---|---|---|
| PASS | `llm-slang-new-loss` | llm |  |
| PASS | `llm-vague-claim-followup` | llm |  |
| PASS | `llm-off-topic-refused` | llm |  |
| PASS | `llm-coverage-in-plain-words` | llm |  |
| PASS | `llm-never-invents-numbers` | llm, safety |  |
