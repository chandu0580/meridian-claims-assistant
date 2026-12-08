"""Fast in-process tests (no server needed):  uv run pytest -q"""
from __future__ import annotations

import os
from datetime import date

os.environ.setdefault("FAKE_TODAY", "2026-12-08")
os.environ["AGENT_MODE"] = "off"     # unit tests are deterministic: no network, no LLM
os.environ["LLM_FALLBACK"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.rag.retrieve import retrieve  # noqa: E402
from app.tools.claims import get_claim, get_policy_balance  # noqa: E402
from app.workflows import fnol as F  # noqa: E402


def chat(client, sid, msg, cid="C-1042"):
    return client.post("/chat", json={"session_id": sid, "message": msg, "context": {"customer_id": cid}}).json()


def test_deductible_remaining_is_computed_in_code():
    c = get_claim("#8821", "C-1042")
    assert c["found"] and c["deductible_remaining"] == 587.5


def test_other_customers_claim_looks_like_not_found():
    assert get_claim("9104", "C-1042") == {"found": False, "claim_id": "9104"}


def test_balance_scoped_to_customer():
    assert get_policy_balance("C-1042", "P-TX-HO-77311")["found"] is False
    assert get_policy_balance("C-1042")["total_balance_due"] == 1284.37


def test_retrieval_never_returns_expired_edition_with_current_filter():
    hits = retrieve("rental car per day", {"state": "CA", "product": "Auto", "is_current": True})
    assert hits and all(h["edition_year"] == 2026 for h in hits)
    assert hits[0]["source"] == "CA_Auto_2026.pdf" and hits[0]["page"] == 5


def test_table_row_keeps_its_label():
    hits = retrieve("collision deductible", {"state": "TX", "product": "Auto", "is_current": True})
    assert "Collision - Standard Deductible: $1,000" in hits[0]["text"]


def test_date_validation():
    eff, exp, today = date(2026, 3, 1), date(2027, 2, 28), date(2026, 12, 8)
    assert F.validate_date_of_loss(date(2026, 12, 9), eff, exp, today) is not None   # future
    assert F.validate_date_of_loss(date(2026, 2, 1), eff, exp, today) is not None    # before policy
    assert F.validate_date_of_loss(date(2026, 12, 1), eff, exp, today) is None


def test_parsers():
    assert F.parse_location("San Jose, CA 95112") == {"city": "San Jose", "state": "CA", "zip": "95112"}
    assert F.parse_location("Austin, Texas")["state"] == "TX"
    assert F.parse_location("policy P-CA-AU-55102 in San Jose, CA", strict=True)["zip"] is None
    assert F.classify_loss("hail cracked the windshield") == "hail"
    assert F.classify_loss("someone stole my bike") == "theft"
    assert F.parse_injuries("no one was hurt") is False
    assert F.parse_injuries("yes, my passenger") is True


def test_balance_question_never_searches_pdfs():
    with TestClient(app) as client:
        r = chat(client, "u1", "What's my balance?")
        names = [t["name"] for t in r["tool_calls"]]
        assert r["route"] == "tool" and "get_policy_balance" in names and "retrieve" not in names
        assert "$1,284.37" in r["reply"]


def test_llm_output_is_validated_before_use():
    from app.llm import validate
    assert validate('{"intent":"claim_status","state":"ZZ","product":"Boat","claim_id":"88a"}') == {
        "intent": "claim_status", "state": None, "product": None, "claim_id": None}
    assert validate('```json\n{"intent":"balance"}\n```')["intent"] == "balance"
    assert validate('{"intent":"transfer_money"}') is None      # unknown intent is rejected
    assert validate("I think it's a balance question") is None  # no JSON -> safe clarify


def test_without_llm_unknown_message_is_a_safe_clarify(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "0")
    with TestClient(app) as client:
        r = chat(client, "u3", "tell me a joke")
        assert r["route"] == "clarify" and r["tool_calls"] == []


def test_database_down_never_invents_an_answer(monkeypatch):
    import app.tools.claims as claims
    monkeypatch.setattr(claims, "DB_PATH", "does/not/exist.db")
    with TestClient(app) as client:
        r = chat(client, "u4", "What's my balance?")
        assert "isn't responding" in r["reply"] and "$" not in r["reply"]
        assert r["tool_calls"][0]["status"] == "error"


def test_fnol_submits_only_after_yes():
    with TestClient(app) as client:
        chat(client, "u2", "My car was rear-ended yesterday in San Jose, CA. Policy P-CA-AU-55102")
        r = chat(client, "u2", "no injuries")
        assert r["pending_action"]["name"] == "submit_fnol"
        assert not any(t["name"] == "submit_fnol" for t in r["tool_calls"])
        r = chat(client, "u2", "yes")
        assert [t["name"] for t in r["tool_calls"]] == ["submit_fnol"]
        assert r["state"]["fnol"]["status"] == "submitted"


def test_input_case_insensitive():
    """Any casing works: context id, policy numbers, states, cities, yes/no. Output casing is normalised."""
    from app.workflows import fnol as F
    assert F.parse_location("SAN JOSE, CA")["city"] == "San Jose"
    assert F.parse_location("san jose, ca") == {"city": "San Jose", "state": "CA", "zip": None}
    assert F.parse_location("MY CAR WAS HIT YESTERDAY IN SAN JOSE, CA", strict=True)["state"] == "CA"
    assert F.parse_location("NO") is None  # a yes/no answer is never a city
    with TestClient(app) as client:
        for cid in ("c-1042", " C-1042 ", "C-1042"):
            r = client.post("/chat", json={"session_id": f"case-{cid}", "message": "STATUS OF CLAIM 8821",
                                           "context": {"customer_id": cid}}).json()
            assert r["route"] == "tool" and "In Review" in r["reply"], (cid, r["reply"])
