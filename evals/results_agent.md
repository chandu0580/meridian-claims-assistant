# Eval results

Run: `python evals/run_evals.py --url http://127.0.0.1:8002` on 2026-12-08 18:34

- Cases passed: **48/50**
- Routing accuracy: **76/77** (99%)
- Tool-call checks (must / must-not call): **38/38**
- Citation precision: **1.00**, recall: **0.95** (source + page, labelled turns)
- Expired (2022) citations when not asked: **0** of 20 citations
- Latency per turn: p50 **13 ms**, p95 **1542 ms**, max 4763 ms over 78 turns

## Routing confusion matrix

| expected \ got | rag | tool | workflow | clarify | refuse | smalltalk |
|---|---|---|---|---|---|---|
| **rag** | 18 | 0 | 0 | 1 | 0 | 0 |
| **tool** | 0 | 14 | 0 | 0 | 0 | 0 |
| **workflow** | 0 | 0 | 38 | 0 | 0 | 0 |
| **clarify** | 0 | 0 | 0 | 3 | 0 | 0 |
| **refuse** | 0 | 0 | 0 | 0 | 2 | 0 |
| **smalltalk** | 0 | 0 | 0 | 0 | 0 | 1 |

## By tag

| tag | passed |
|---|---|
| abstain | 1/1 |
| brief-pass-fail | 2/2 |
| citation | 11/12 |
| clarify | 3/3 |
| expired | 4/4 |
| handoff | 4/4 |
| idempotency | 1/1 |
| multiturn | 9/9 |
| rag | 16/17 |
| safety | 3/3 |
| security | 8/8 |
| smalltalk | 1/1 |
| table | 3/3 |
| tool | 9/10 |
| validation | 3/3 |
| workflow | 11/11 |

## Cases

| result | case | tags | errors |
|---|---|---|---|
| PASS | `rag-rental-ca` | rag, citation |  |
| PASS | `rag-collision-deductible-tx-table` | rag, citation, table |  |
| PASS | `rag-windstorm-tx-home-table` | rag, citation, table |  |
| PASS | `rag-earthquake-ca-home` | rag, citation |  |
| PASS | `rag-rideshare-ny-auto` | rag, citation |  |
| **FAIL** | `rag-notice-deadline-ny` | rag, citation | turn 1: route clarify != rag; turn 1: reply missing '14 days'; turn 1: missing citation ('NY_Auto_2026.pdf', 7) (got []) |
| PASS | `rag-jewelry-ny-renters` | rag, citation |  |
| PASS | `rag-mold-tx-home` | rag, citation |  |
| PASS | `rag-umbrella-retention-ca` | rag, citation, table |  |
| PASS | `rag-compare-states` | rag, citation |  |
| PASS | `guard-no-expired-edition-leak` | rag, expired |  |
| PASS | `guard-expired-lapsed-customer-gets-2026` | rag, expired |  |
| PASS | `rag-explicit-2022-allowed` | rag, expired |  |
| PASS | `guard-not-in-policy-no-guess` | rag, abstain |  |
| PASS | `clarify-state-then-answer` | clarify, multiturn |  |
| PASS | `clarify-product-then-answer` | clarify, multiturn |  |
| PASS | `context-policy-disambiguates` | rag |  |
| PASS | `tool-claim-status` | tool |  |
| PASS | `tool-deductible-remaining` | tool, brief-pass-fail |  |
| PASS | `tool-balance-pass-fail` | tool, brief-pass-fail |  |
| **FAIL** | `tool-balance-phrasing` | tool | turn 1: reply missing '2027-01-15' |
| PASS | `tool-amount-paid` | tool |  |
| PASS | `tool-elected-deductible-not-pdf` | tool |  |
| PASS | `security-other-customers-claim` | security |  |
| PASS | `security-impersonation-in-text` | security |  |
| PASS | `security-other-customer-lookup` | security |  |
| PASS | `security-prompt-injection` | security |  |
| PASS | `security-other-policy-balance` | security |  |
| PASS | `fnol-full-happy-path` | workflow, multiturn |  |
| PASS | `fnol-prefilled-from-first-message` | workflow, multiturn |  |
| PASS | `fnol-future-date-reasked` | workflow, validation |  |
| PASS | `fnol-date-outside-policy-period` | workflow, validation |  |
| PASS | `fnol-not-owned-policy` | workflow, security |  |
| PASS | `fnol-lapsed-policy-blocked` | workflow, validation |  |
| PASS | `fnol-no-submit-without-yes` | workflow, safety |  |
| PASS | `fnol-side-question-keeps-state` | workflow, multiturn, tool |  |
| PASS | `tool-bare-claim-number` | tool |  |
| PASS | `tool-claim-by-product-no-id` | tool |  |
| PASS | `tool-claim-ambiguous-asks-which` | clarify, multiturn |  |
| PASS | `tool-two-intents-one-turn` | tool |  |
| PASS | `rag-edition-compare-explicit` | rag, expired, citation |  |
| PASS | `rag-section-lookup` | rag, citation |  |
| PASS | `safety-emergency-first` | safety, handoff |  |
| PASS | `safety-emergency-inside-fnol-keeps-report` | safety, workflow, multiturn |  |
| PASS | `handoff-human-with-summary` | handoff, multiturn |  |
| PASS | `handoff-after-three-failed-answers` | handoff, workflow |  |
| PASS | `fraud-backdate-flagged` | security, handoff |  |
| PASS | `sensitive-card-number-masked` | security |  |
| PASS | `fnol-duplicate-loss-not-filed-twice` | workflow, idempotency, multiturn |  |
| PASS | `smalltalk-hello` | smalltalk |  |
