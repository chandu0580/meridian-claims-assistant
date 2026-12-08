"""LLM tool-calling agent: the LLM plans and picks tools; code owns identity, filters and the truth of numbers.

    user turn ─► code guards (emergency, injection, fraud, other customers, PII)   [app/agent.py]
              ─► AGENT LOOP (max 5 steps):  LLM → tool call → code executes (customer_id injected,
                                            2026-only filter enforced) → observation → LLM → ...
              ─► final answer ─► GROUNDING CHECK: every number must appear in a tool result,
                                 coverage claims must come from search_policy  ─► reply
              ─► if anything fails (no key, provider down, bad JSON, ungrounded answer)
                 → deterministic router answers instead (same tools, no LLM).

Terminal tools hand control to deterministic code: start_loss_report → FNOL state machine,
ask_user → clarify, handoff_to_human → warm handoff.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request

import re as _re

POLICY_NO_RE = _re.compile(r"P-[A-Z]{2}-[A-Z]{2}-\d{5}", _re.I)  # same format as app.agent
from typing import TYPE_CHECKING

from app import llm
from app.contract import ChatResponse, Citation
from app.rag.retrieve import retrieve
from app.tools.claims import get_claim, get_policy, get_policy_balance, list_claims

if TYPE_CHECKING:
    from app.agent import Agent, Entities

MAX_STEPS = 5
STATE_ENUM = ["CA", "TX", "NY"]
PRODUCT_ENUM = ["Auto", "Homeowners", "Renters", "Umbrella"]

SYSTEM = """You are the claims assistant AGENT for Meridian Mutual Insurance. You act by calling tools.
Rules:
1. Coverage wording, limits, exclusions and STANDARD deductibles come ONLY from search_policy. Never answer them from memory.
2. Live account data (balance, bills, claim status, amounts paid, deductible remaining, the customer's ELECTED deductible,
   policy status) comes ONLY from get_claim / list_claims / get_policy_balance / get_policy. Never use search_policy for these.
3. Never calculate or invent a number. Copy numbers exactly from tool results (get_claim already returns deductible_remaining).
4. search_policy needs state and product. If the user did not say them, call get_policy to see the customer's own policies.
   Infer the product from the topic (collision, towing, rental car, rideshare = Auto; stolen belongings at home = Renters
   or Homeowners, whichever the customer holds). If only the state is missing, ask_user for the state only.
   If it is still ambiguous, call ask_user with one short question. Do not guess.
   If the user names a state and product, search that form even if the customer does not hold that policy.
   If a tool returns an error, follow its instruction (usually: call ask_user).
5. Use the 2026 editions. Only pass edition_year=2022 if the user explicitly asks about the 2022/old form.
6. If the user wants to report a NEW accident, theft or damage, call start_loss_report.
7. If the user wants a human, call handoff_to_human.
8. A result with found=false means it does not exist on THIS customer's account: say you couldn't find it.
9. Off-topic requests: politely say you can help with coverage questions, claims, balance and loss reports.
10. Never decide coverage or a claim ("yes, you are covered"). Say what the form says, and that an adjuster decides
    the claim. Never treat a deductible as a limit or a limit as a deductible; use each number exactly as labelled.
11. Do not call the same tool twice with the same arguments, and call only the tools the question needs.
Final answers: short, warm and plain, in your own words; for coverage, quote the policy sentence and name the file and page."""

TOOLS = [
    {"type": "function", "function": {
        "name": "search_policy", "description": "Search the policy PDFs (coverage wording, limits, exclusions, standard deductibles).",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "state": {"type": "string", "enum": STATE_ENUM},
            "product": {"type": "string", "enum": PRODUCT_ENUM},
            "edition_year": {"type": "integer", "enum": [2022, 2026]}},
            "required": ["query", "state", "product"]}}},
    {"type": "function", "function": {
        "name": "get_claim", "description": "Status, amounts, adjuster and deductible_remaining of one of the customer's claims.",
        "parameters": {"type": "object", "properties": {"claim_id": {"type": "string"}}, "required": ["claim_id"]}}},
    {"type": "function", "function": {
        "name": "list_claims", "description": "List the signed-in customer's claims.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_policy_balance", "description": "Balance due, next due date and autopay for the customer's policies.",
        "parameters": {"type": "object", "properties": {"policy_number": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "get_policy", "description": "The customer's policies: product, state, status, dates, elected deductible.",
        "parameters": {"type": "object", "properties": {"policy_number": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "start_loss_report", "description": "Start the guided First Notice of Loss form for a NEW loss.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "ask_user", "description": "Ask the user ONE clarifying question when required details are missing.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
    {"type": "function", "function": {
        "name": "handoff_to_human", "description": "Transfer to a human claims specialist.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]

NUM_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
ALWAYS_OK = {"911", "1", "2", "3", "24"}
COVERAGE_CLAIM = re.compile(r"\b(covered|not covered|excluded|exclusion|per day|per loss|sublimit|limit(ed)? to|"
                            r"standard deductible|endorsement)\b", re.I)
_dead_until: dict[str, float] = {}  # circuit breaker: skip a provider that just failed with an auth/billing error


def _norm(n: str) -> str:
    """Compare numbers by value: "$1,000.00" == "1000.0" == "1000"."""
    s = n.replace("$", "").replace(",", "").rstrip("%").rstrip(".")
    try:
        return format(float(s), "g")
    except ValueError:
        return s


def _chat(messages: list[dict]) -> dict:
    last_err = "no provider configured"
    for p in llm.providers():
        if _dead_until.get(p["name"], 0) > time.time():
            continue
        body = {"model": p["model"], "temperature": 0, "max_tokens": 600, "messages": messages,
                "tools": TOOLS, "tool_choice": "auto"}
        req = urllib.request.Request(p["url"], data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "User-Agent": "claims-assistant/0.1", **p["headers"]})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read())
            msg = data["choices"][0]["message"]
            msg["_provider"] = f"{p['name']}:{p['model']}"
            return msg
        except urllib.error.HTTPError as e:
            last_err = f"{p['name']}: HTTP {e.code}"
            if e.code in (401, 402, 403, 429):  # auth, billing, quota/rate limit: fail over for 10 minutes
                _dead_until[p["name"]] = time.time() + 600
        except Exception as e:  # noqa: BLE001
            last_err = f"{p['name']}: {type(e).__name__}"
    raise RuntimeError(last_err)


class ToolAgent:
    def __init__(self, host: "Agent") -> None:
        self.host = host  # deterministic layer: FNOL machine, handoff, answer helpers
        self._tl = threading.local()  # per-request scratch state: turns run concurrently in worker threads

    def run(self, text: str, ents: "Entities", cid: str | None, sess: dict) -> ChatResponse | None:
        if not cid:
            return None
        history = [{"role": h["role"], "content": h["content"]} for h in sess.get("history", [])[-7:-1]
                   if h["role"] in ("user", "assistant")]
        # what the user said in the last few turns (lets "Texas" answer an earlier clarifying question)
        self._tl.session_text = " ".join(h["content"] for h in history if h["role"] == "user")[-600:]
        self._tl.used_2022 = False
        messages = [{"role": "system", "content": SYSTEM}, *history, {"role": "user", "content": text}]
        observations: list[str] = [text]
        used: list[str] = []
        citations: list[Citation] = []
        steps: list[dict] = []
        seen: dict[str, object] = {}
        try:
            for _ in range(MAX_STEPS):
                msg = _chat(messages)
                calls = msg.get("tool_calls") or []
                if not calls:
                    return self._finish(msg.get("content") or "", used, citations, observations, steps, sess)
                messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
                for tc in calls:
                    name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"].get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    steps.append({"tool": name, "args": args, "provider": msg.get("_provider")})
                    terminal = self._terminal(name, args, text, ents, cid, sess)
                    if terminal is not None:
                        sess["agent_steps"] = steps
                        return terminal
                    key = name + json.dumps(args, sort_keys=True)
                    if key in seen:  # cost control: an identical call in the same turn is not re-run or re-traced
                        result = {"_repeat": "You already called this with the same arguments; use that result and answer."}
                    else:
                        result = seen[key] = self._execute(name, args, text, ents, cid, citations)
                    if not (isinstance(result, dict) and ("error" in result or "_repeat" in result)):
                        used.append(name)  # only successful calls decide the route
                    payload = json.dumps(result, default=str)[:3000]
                    observations.append(payload)
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": payload})
        except Exception as e:  # noqa: BLE001  provider down / bad output -> deterministic router takes over
            self.host.metrics["agent_fallback"] += 1
            sess["agent_steps"] = steps + [{"error": str(e)[:200]}]
            return None
        self.host.metrics["agent_fallback"] += 1  # ran out of steps
        return None

    # ---------------------------------------------------------------- tools
    def _terminal(self, name: str, args: dict, text: str, ents: "Entities", cid: str, sess: dict) -> ChatResponse | None:
        if name == "start_loss_report":
            return self.host._fnol_start(text, ents, cid, sess)
        if name == "ask_user":
            q = str(args.get("question") or "Could you tell me a bit more?")
            if NUM_RE.search(q) and not any(_norm(n) in text for n in NUM_RE.findall(q)):
                q = "Which policy do you mean (state and product)?"  # a question must not smuggle in invented numbers
            return ChatResponse(route="clarify", reply=q)
        if name == "handoff_to_human":
            return self.host._handoff(sess, cid, f"agent: {str(args.get('reason', ''))[:120]}")
        return None

    def _execute(self, name: str, args: dict, text: str, ents: "Entities", cid: str, citations: list) -> dict:
        # customer_id is ALWAYS injected by code; the LLM cannot choose whose data it reads
        if name == "get_claim":
            return get_claim(str(args.get("claim_id", "")), cid)
        if name == "list_claims":
            return list_claims(cid)
        # a policy_number the LLM made up ("current", "auto") is dropped: it would wrongly read as "not found"
        pn = args.get("policy_number")
        pn = pn if isinstance(pn, str) and POLICY_NO_RE.fullmatch(pn.strip()) else None
        if name == "get_policy_balance":
            return get_policy_balance(cid, pn)
        if name == "get_policy":
            return get_policy(cid, pn)
        if name == "search_policy":
            st, pr = args.get("state"), args.get("product")
            if st not in STATE_ENUM or pr not in PRODUCT_ENUM:
                return {"error": "state and product are required (use get_policy or ask_user)"}
            # provenance guard: state/product must come from the user's words or their own policies, never a guess
            if err := self._provenance(st, pr, text, ents, cid, sess_text=self._tl.session_text):
                return {"error": err}
            filters: dict = {"state": st, "product": pr}
            # the 2026-only rule is enforced HERE, not trusted to the model
            if args.get("edition_year") == 2022 and ents.year_2022:
                filters["edition_year"] = 2022
                self._tl.used_2022 = True
            else:
                filters["is_current"] = True
            query = str(args.get("query") or text)
            hits = retrieve(query, filters, top_k=4)
            picked = self.host._pick(query, hits) or self.host._pick(text, hits)
            for h in picked:
                c = Citation(source=h["source"], page=h["page"], section=h["section"], chunk_id=h["chunk_id"])
                if c not in citations:
                    citations.append(c)
            return {"results": [{"text": h["text"], "source": h["source"], "page": h["page"]} for h in picked],
                    "note": None if picked else "nothing relevant found in this policy form; do not guess"}
        return {"error": f"unknown tool {name}"}

    def _provenance(self, st: str, pr: str, text: str, ents: "Entities", cid: str, sess_text: str) -> str | None:
        from app.agent import Entities  # local import: avoids a cycle
        said = Entities(sess_text + " " + text)
        products = list(dict.fromkeys(said.products + said.topic_products))
        pols = None
        if products:
            if pr not in products:
                return f"the user asked about {products}, not {pr}"
        else:
            pols = get_policy(cid)["policies"]
            held = sorted({p["product"] for p in pols})
            if len(held) != 1:
                return f"product is ambiguous (customer holds {held}); call ask_user to ask which policy"
            if pr != held[0]:
                return f"the customer's only policy is {held[0]}"
        if said.states:
            if st not in said.states:
                return f"the user asked about {said.states}, not {st}"
        else:
            pols = pols if pols is not None else get_policy(cid)["policies"]
            held_states = sorted({p["state"] for p in pols if p["product"] == pr})
            if len(held_states) != 1:
                return f"state is ambiguous for {pr}; call ask_user to ask which state (California, Texas or New York)"
            if st != held_states[0]:
                return f"the customer's {pr} policy is in {held_states[0]}"
        return None

    # ---------------------------------------------------------------- grounding gate
    def _finish(self, answer: str, used: list[str], citations: list, observations: list[str], steps: list,
                sess: dict) -> ChatResponse | None:
        sess["agent_steps"] = steps
        answer = answer.strip()
        if not answer:
            return None
        evidence_set = {_norm(n) for o in observations for n in NUM_RE.findall(o)}
        checkable = answer.replace("1-800-555-0142", " ")  # the published claims phone line
        bad = [n for n in NUM_RE.findall(checkable) if _norm(n) not in evidence_set and _norm(n) not in ALWAYS_OK]
        if bad:
            self.host.metrics["agent_blocked_ungrounded"] += 1
            sess["agent_steps"] = steps + [{"blocked": f"numbers not in any tool result: {bad[:5]}"}]
            return None
        if "search_policy" not in used and COVERAGE_CLAIM.search(answer):
            self.host.metrics["agent_blocked_ungrounded"] += 1
            sess["agent_steps"] = steps + [{"blocked": "coverage statement without search_policy"}]
            return None
        if not citations and answer.rstrip().endswith("?") and "get_claim" not in used and "get_policy_balance" not in used:
            route = "clarify"  # the agent is asking the user for a missing detail
        elif "search_policy" in used:
            route = "rag"
        elif used:
            route = "tool"
        else:
            route = "smalltalk"
        if route == "rag" and not citations and COVERAGE_CLAIM.search(answer):
            self.host.metrics["agent_blocked_ungrounded"] += 1  # a coverage claim with no cited evidence
            sess["agent_steps"] = steps + [{"blocked": "coverage statement without a citation"}]
            return None
        if getattr(self._tl, "used_2022", False):
            answer = "Note: the 2022 edition is expired and superseded; shown for reference only.\n" + answer
        # the model may phrase a verdict ("Yes, mold is covered"); code adds that the adjuster decides the claim
        if route == "rag" and "adjuster" not in answer.lower() and re.search(r"^\W*(yes|no)\b|\b(you are|you're|you would be|it is|it's) (not )?covered\b",
                                        answer, re.I):
            answer += ("\n\nThis is what the policy form says; whether a specific loss is paid is decided by an "
                       "adjuster when the claim is reviewed.")
        self.host.metrics["agent_answered"] += 1
        return ChatResponse(route=route, reply=answer, citations=citations if route == "rag" else [])
