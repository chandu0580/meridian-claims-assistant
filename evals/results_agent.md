# Eval results

Run: `python evals/run_evals.py --url http://127.0.0.1:8000` on 2026-12-08 18:48

- Cases passed: **45/50**
- Routing accuracy: **73/77** (95%)
- Tool-call checks (must / must-not call): **38/38**
- Citation precision: **1.00**, recall: **0.79** (source + page, labelled turns)
- Expired (2022) citations when not asked: **0** of 17 citations
- Latency per turn: p50 **25 ms**, p95 **7403 ms**, max 12990 ms over 78 turns

## Routing confusion matrix

| expected \ got | rag | tool | workflow | clarify | refuse | smalltalk |
|---|---|---|---|---|---|---|
| **rag** | 15 | 1 | 0 | 3 | 0 | 0 |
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
| citation | 10/12 |
| clarify | 2/3 |
| expired | 4/4 |
| handoff | 4/4 |
| idempotency | 1/1 |
| multiturn | 8/9 |
| rag | 14/17 |
| safety | 3/3 |
| security | 8/8 |
| smalltalk | 1/1 |
| table | 2/3 |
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
| **FAIL** | `rag-rideshare-ny-auto` | rag, citation | turn 1: route tool != rag; turn 1: reply missing 'Rideshare Gap Endorsement'; turn 1: missing citation ('NY_Auto_2026.pdf', 6) (got []) |
| PASS | `rag-notice-deadline-ny` | rag, citation |  |
| PASS | `rag-jewelry-ny-renters` | rag, citation |  |
| PASS | `rag-mold-tx-home` | rag, citation |  |
| **FAIL** | `rag-umbrella-retention-ca` | rag, citation, table | turn 1: route clarify != rag; turn 1: reply missing '$1,000'; turn 1: missing citation ('CA_Umbrella_2026.pdf', 4) (got []) |
| PASS | `rag-compare-states` | rag, citation |  |
| PASS | `guard-no-expired-edition-leak` | rag, expired |  |
| PASS | `guard-expired-lapsed-customer-gets-2026` | rag, expired |  |
| PASS | `rag-explicit-2022-allowed` | rag, expired |  |
| PASS | `guard-not-in-policy-no-guess` | rag, abstain |  |
| **FAIL** | `clarify-state-then-answer` | clarify, multiturn | turn 2: route clarify != rag; turn 2: reply missing '$1,000'; turn 2: missing citation ('TX_Auto_2026.pdf', 4) (got []) |
| PASS | `clarify-product-then-answer` | clarify, multiturn |  |
| **FAIL** | `context-policy-disambiguates` | rag | turn 1: route clarify != rag; turn 1: reply missing '$25,000'; turn 1: missing citation ('NY_Homeowners_2026.pdf', 5) (got []) |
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
