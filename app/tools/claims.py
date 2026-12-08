"""Live database tools. Deterministic Python only: arithmetic happens here, never in a model.

Ownership rule: every query is scoped by context.customer_id. A record owned by someone else
is indistinguishable from a record that does not exist ({"found": False}).
"""
from __future__ import annotations

import os
import re
import sqlite3

from app.contract import traced_tool

DB_PATH = os.getenv("CLAIMS_DB", os.path.join(os.path.dirname(__file__), "..", "..", "data", "claims.db"))


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{os.path.abspath(DB_PATH)}?mode=ro", uri=True)  # read-only: tools never write
    con.row_factory = sqlite3.Row
    return con


def normalize_claim_id(raw: str) -> str:
    m = re.search(r"\d+", str(raw))
    return m.group(0) if m else str(raw).strip()


def _money(x) -> float:
    return round(float(x or 0), 2)


@traced_tool("get_claim")
def get_claim(claim_id: str, customer_id: str) -> dict:
    cid = normalize_claim_id(claim_id)
    with _conn() as con:
        row = con.execute("SELECT * FROM claims WHERE claim_id = ? AND customer_id = ?", (cid, customer_id)).fetchone()
    if row is None:
        return {"found": False, "claim_id": cid}
    claim = dict(row)
    claim["deductible_remaining"] = _money(max(_money(claim["deductible_total"]) - _money(claim["deductible_met"]), 0))
    claim["found"] = True
    return claim


@traced_tool("list_claims")
def list_claims(customer_id: str) -> dict:
    with _conn() as con:
        rows = con.execute("SELECT claim_id, policy_number, status, loss_type, date_of_loss FROM claims "
                           "WHERE customer_id = ? ORDER BY date_of_loss DESC", (customer_id,)).fetchall()
    return {"claims": [dict(r) for r in rows]}


@traced_tool("get_policy_balance")
def get_policy_balance(customer_id: str, policy_number: str | None = None) -> dict:
    sql = ("SELECT b.*, p.product, p.state, p.status AS policy_status FROM billing b "
           "JOIN policies p USING (policy_number) WHERE p.customer_id = ?")
    args: list = [customer_id]
    if policy_number:
        sql += " AND b.policy_number = ?"
        args.append(policy_number.upper())
    with _conn() as con:
        rows = [dict(r) for r in con.execute(sql + " ORDER BY b.policy_number", args).fetchall()]
    if not rows:
        return {"found": False, "policy_number": policy_number}
    return {"found": True, "rows": rows, "total_balance_due": _money(sum(_money(r["balance_due"]) for r in rows))}


@traced_tool("get_policy")
def get_policy(customer_id: str, policy_number: str | None = None) -> dict:
    """The customer's policies (status, period, ELECTED deductible). Extra tool, not required by the brief."""
    sql = "SELECT * FROM policies WHERE customer_id = ?"
    args: list = [customer_id]
    if policy_number:
        sql += " AND policy_number = ?"
        args.append(policy_number.upper())
    with _conn() as con:
        rows = [dict(r) for r in con.execute(sql + " ORDER BY policy_number", args).fetchall()]
    return {"found": bool(rows), "policies": rows}
