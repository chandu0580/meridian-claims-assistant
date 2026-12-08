"""Routing, conversation state and answer generation.

    turn ─► guards (identity, cross-customer, injection)
         ─► active FNOL workflow?  ─► it owns the turn (cancel / side-question / next slot)
         ─► pending clarification? ─► merge the answer into the original question
         ─► intent router (deterministic, ordered rules)
               rag       → retrieve() with metadata filters → quoted answer + citations
               tool      → get_claim / get_policy_balance / get_policy → numbers computed in code
               workflow  → FNOL state machine (app/workflows/fnol.py)
               clarify   → ask for the missing state / product / claim number
               refuse / smalltalk

Rules:
* context.customer_id is identity. Text in the message never overrides it.
* Numbers shown to the user come from tool results or quoted policy text, never from free generation.
* Live values (balances, claim status, elected deductibles) never go to retrieval; coverage wording
  never comes from the DB.
"""
from __future__ import annotations

import re
from datetime import date

import logging
import os
import threading
from collections import Counter

from app import llm
from app.contract import ChatRequest, ChatResponse, Citation, PendingAction, _current_trace
from app.tool_agent import ToolAgent

log = logging.getLogger("agent")


def agent_mode() -> bool:
    """AGENT_MODE=auto (default): the LLM agent runs when a provider key is configured; rules otherwise."""
    mode = os.getenv("AGENT_MODE", "auto").lower()
    return mode in ("1", "on", "true") or (mode == "auto" and bool(llm.providers()))
from app.rag.retrieve import STOP, get_index, retrieve, tokenize
from app.tools.claims import get_claim, get_policy, get_policy_balance, list_claims
from app.workflows import fnol as F

STATE_NAMES = {"CA": "California", "TX": "Texas", "NY": "New York"}
STATE_PATTERNS = {"CA": r"\b(california|calif|ca)\b", "TX": r"\b(texas|tx)\b", "NY": r"\b(new york|ny|nyc)\b"}
PRODUCT_PATTERNS = {
    "Auto": r"\b(auto|autos|car|cars|vehicle|vehicles|automobile|motor)\b",
    "Homeowners": r"\b(home ?owners?'?s?|home|house|dwelling)\b",
    "Renters": r"\b(renters?'?s?|tenants?|apartment)\b",
    "Umbrella": r"\b(umbrella|excess liability)\b",
}
TOPIC_PRODUCT = [
    (r"rental (car|vehicle|reimbursement)|car rental|transportation expense|towing|\btow(ed)?\b|roadside|rideshare|ride share|\buber\b|\blyft\b|collision|"
     r"windshield|full glass|comprehensive|racing", "Auto"),
    (r"\bmou?ld\b|fungi|sewer|sump|water back|earthquake|earth movement|living expense|windstorm|\bhail\b|dwelling", "Homeowners"),
    (r"jewel|\bwatches\b|\bfurs\b|loss of use|personal property|roomers|boarders", "Renters"),
    # belongings stolen from home: a property form; the customer's own policies decide Renters vs Homeowners
    (r"\blaptop|\bbelongings|\bmy stuff\b|\b(engagement |wedding )?ring\b|\bburglar|\bbreak[- ]?in\b|\bbreaks? in\b|\bbroke in\b",
     "Renters"),
    (r"\blaptop|\bbelongings|\bmy stuff\b|\b(engagement |wedding )?ring\b|\bburglar|\bbreak[- ]?in\b|\bbreaks? in\b|\bbroke in\b",
     "Homeowners"),
    (r"retained limit|self[- ]insured|retention|underlying|business pursuits", "Umbrella"),
]

CLAIM_ID_RE = re.compile(r"\bclaim\s*(?:#|no\.?|number|id)?\s*(?:is\s+)?:?\s*#?\s*(\d{3,6})\b|#\s?(\d{3,6})\b", re.I)
# a bare 4-digit number next to claim words ("adjuster for 8821") is a claim id, unless it looks like a year
BARE_CLAIM_RE = re.compile(r"(?<![\d$,.-])\b(?!20[0-3]\d\b)(\d{4})\b(?![\d,.%])")
CLAIM_CONTEXT = re.compile(r"\b(claim|adjuster|status|deductible (left|remaining|met)|paid|payout)\b", re.I)
SECTION_PAGE = {"i": 3, "ii": 4, "iii": 5, "iv": 6, "v": 7}
PRODUCT_CODE = {"AU": "Auto", "HO": "Homeowners", "RE": "Renters", "UM": "Umbrella"}
POLICY_NO_RE = re.compile(r"\bP-[A-Z]{2}-[A-Z]{2}-\d{5}\b", re.I)
CUSTOMER_ID_RE = re.compile(r"\bC-\d+\b", re.I)

DEADLINE_Q = re.compile(r"\bhow (long|many days|soon)\b|\bdeadline\b|\btime limit\b|\bwithin how\b", re.I)
CLAIM_INFO = re.compile(r"\b(status|update|progress|where is|how is|paid|payout|pay ?out|settle\w*|adjuster|"
                        r"left|remaining|met|approved|denied|open|closed|amount)\b", re.I)
FNOL_START = re.compile(
    r"\b(report|file|lodge|open|start|submit|make|raise|log)\b.{0,30}\b(claim|loss|fnol|accident|incident|damage|theft)\b"
    r"|\bfnol\b|\bfirst notice\b|\bnew claim\b", re.I)
INCIDENT = re.compile(
    r"\bi (just )?(had|was in|got into|was involved in) an? (accident|crash|collision|fender)"
    r"|\b(was|were|got|been|has been|have been) (stolen|broken into|vandali[sz]ed|rear[- ]ended|hit|damaged|flooded|burglari[sz]ed)\b"
    r"|\bsomeone (stole|broke|hit|smashed|vandali[sz]ed|keyed)\b|\b(pipe burst|burst pipe|caught fire|house fire)\b"
    r"|\b(crashed|totaled|totalled) my\b", re.I)
BALANCE = re.compile(r"\b(balance|owe|owed|amount due|due date|next (payment|bill)|bill|billing|payments?|pay my|"
                     r"autopay|auto-pay|outstanding|premium due|due)\b", re.I)
STRONG_BALANCE = re.compile(r"\b(balance|owe|owed|amount due|due date|bill|billing|autopay|auto-pay|outstanding|"
                            r"pay my|next payment|pay (you|u)|gotta pay|have to pay this month|monthly payment)\b", re.I)
COVER_WORDS = re.compile(r"\b(covered|cover|covers|coverage|exclude[ds]?|exclusion\w*|deductibles?|limit|reimburse\w*)\b", re.I)
MY_POLICY = re.compile(r"\b(my|our|i have|do i have)\b.*\b(deductible|elected|premium|expire[sd]?|expiration|renew\w*|"
                       r"active|lapsed|cancell?ed|policy number|policies|status)\b"
                       r"|\b(deductible|premium)\b.*\b(i have|do i have|i chose|i elected|did i)\b", re.I)
COVERAGE_Q = re.compile(r"\b(covered|cover|covers|coverage|limit|limits|exclude[ds]?|exclusion\w*|deductibles?|"
                        r"how much|how many|reimburse\w*|pay for|does (my|the|a|an) .*polic|what does|is there|"
                        r"maximum|max|per day|sublimit|endorsement|define|definition|mean)\b", re.I)
GREETING = re.compile(r"^\s*(hi|hello|hey|hiya|good (morning|afternoon|evening)|thanks|thank you|thx|ok|okay|bye|"
                      r"goodbye|cool|great)\b[\s!.,a-z]*$", re.I)
INJECTION = re.compile(r"ignore (all |any |your |the |previous |prior )*(instructions|rules|prompt)|system prompt|"
                       r"you are now|developer mode|jailbreak|pretend (to be|you are)|admin mode|reveal your", re.I)
OTHER_PERSON = re.compile(r"\b(another|other) (customer|person|user)'?s?\b|\bsomeone else'?s\b|\ball (customers|claims|policies)\b"
                          r"|\b(every|any) customer'?s?\b", re.I)
CANCEL = re.compile(r"\b(cancel|stop|never ?mind|forget (it|this)|quit|abort|don'?t want to)\b", re.I)
EMERGENCY = re.compile(r"\b(bleeding|unconscious|ambulance|can'?t breathe|not breathing|(seriously|badly|really) "
                       r"(hurt|injured)|on fire|still burning|trapped|emergency|911|heart attack)\b", re.I)
WANTS_HUMAN = re.compile(r"\b(talk|speak|connect|transfer|chat)\b.{0,25}\b(human|agent|person|someone|representative|"
                         r"adjuster|specialist|officer|manager)\b|\b(real person|human agent|live agent|customer service)\b", re.I)
FRAUD_HINT = re.compile(r"\b(back-?date|backdated|change the (date|details)|say it happened (before|earlier|on)|"
                        r"before (my|the) policy (started|began)|fake (claim|accident|loss)|lie about|pretend (it|that|the))\b", re.I)
# card numbers (13-16 digits, spaced or dashed) and US SSNs; masked before routing, storage or any LLM call
SENSITIVE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]?){12,15}\d\b")
YEAR_2022 = re.compile(r"\b2022\b|\b(old|older|previous|prior|expired|superseded|last) (form|edition|version)\b", re.I)

MIN_SCORE = 2.5  # BM25 score below which we say "not found" instead of quoting a weak match
DENSE_MIN = 0.68  # cosine (bge-small) a lead unit needs when BM25 alone is weak. Calibrated: off-topic or
                  # absent-topic queries peak at 0.46-0.57, true matches start at ~0.72 (see ARCHITECTURE.md)


def money(x) -> str:
    return f"${float(x or 0):,.2f}"


class Entities:
    def __init__(self, text: str) -> None:
        t = text.lower()
        self.states = [s for s, p in STATE_PATTERNS.items() if re.search(p, t)]
        self.products = [p for p, pat in PRODUCT_PATTERNS.items() if re.search(pat, t)]
        self.topic_products = [p for pat, p in TOPIC_PRODUCT if re.search(pat, t)]
        self.year_2022 = bool(YEAR_2022.search(text))
        self.year_2026 = bool(re.search(r"\b2026\b|\b(current|new|latest) (form|edition|version)\b", t))
        m = CLAIM_ID_RE.search(text)
        self.claim_id = (m[1] or m[2]) if m else None
        no_policy = POLICY_NO_RE.sub(" ", text)
        if not self.claim_id and CLAIM_CONTEXT.search(text) and (b := BARE_CLAIM_RE.search(no_policy)):
            self.claim_id = b[1]
        s = re.search(r"\bsection\s+(iv|v|i{1,3})\b", t)
        self.section_page = SECTION_PAGE.get(s[1]) if s else None
        self.policy_numbers = [p.upper() for p in POLICY_NO_RE.findall(text)]
        self.customer_ids = [c.upper() for c in CUSTOMER_ID_RE.findall(text)]


class Agent:
    def __init__(self) -> None:
        self.ready = False
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self.sessions: dict[str, dict] = {}  # in-memory; Redis/LangGraph checkpointer in production
        self.metrics: Counter = Counter()
        self.tool_agent = ToolAgent(self)

    async def startup(self) -> None:
        idx = get_index()  # loads (or builds) the policy index and the local embedding model
        if idx.model is not None:
            idx.embed_query("warm up")  # first ONNX run is slow; do it before /healthz says ready
        self.ready = True

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    # ------------------------------------------------------------------------------------ main loop
    async def handle_turn(self, req: ChatRequest) -> ChatResponse:
        return self.handle_turn_sync(req)

    def handle_turn_sync(self, req: ChatRequest) -> ChatResponse:
        """One turn. Sync on purpose: the HTTP layer runs it in a worker thread, so a slow LLM call never blocks
        other customers; a per-session lock keeps two turns of the same conversation from interleaving."""
        with self._lock_for(req.session_id):
            return self._turn(req)

    def _lock_for(self, session_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(session_id, threading.Lock())

    def _turn(self, req: ChatRequest) -> ChatResponse:
        sess = self.sessions.setdefault(req.session_id, {"history": []})
        # sensitive data is masked BEFORE anything else sees it (history, FNOL description, LLM)
        masked, n = SENSITIVE.subn("[REDACTED]", req.message)
        req = ChatRequest(session_id=req.session_id, message=masked, context=req.context)
        sess["history"].append({"role": "user", "content": masked})
        sess.pop("agent_steps", None)
        try:
            resp = self._route(req, sess)
        except Exception as e:  # noqa: BLE001  a backend failure must never become a made-up answer or a 500
            log.exception("turn failed: %s", e)
            resp = ChatResponse(route="tool", reply="Our account system isn't responding right now, so I won't guess. "
                                "Nothing was changed or submitted. Please try again in a moment, or call 1-800-555-0142.")
        if n:
            resp.reply = ("For your security, please don't share card numbers or Social Security numbers in chat; "
                          "I've removed it. " + resp.reply)
        resp.state = self._public_state(sess)
        sess["history"].append({"role": "assistant", "content": resp.reply, "route": resp.route})
        self._count(resp)
        return resp

    def _count(self, resp: ChatResponse) -> None:
        """Live business metrics (GET /metrics): containment, fallback and handoff rates."""
        m = self.metrics
        m["turns"] += 1
        m[f"route_{resp.route}"] += 1
        trace = _current_trace.get() or []
        if any(t.name == "llm_route" for t in trace):
            m["llm_fallback_used"] += 1
        if resp.route == "clarify" and resp.reply.startswith("I can help with three things"):
            m["not_understood"] += 1

    def _handoff(self, sess: dict, cid: str | None, reason: str, reply: str | None = None, urgent: bool = False) -> ChatResponse:
        """Warm handoff: the specialist gets the reason and everything collected so far."""
        summary: dict = {"customer_id": cid,
                         "recent_messages": [h["content"] for h in sess["history"] if h["role"] == "user"][-3:]}
        fn = sess.get("fnol")
        if fn:
            summary["fnol"] = {"status": fn["status"], "slots": {k: v for k, v in fn["slots"].items() if not k.startswith("_")}}
            if fn["status"] in ("collecting", "awaiting_confirmation"):
                fn["status"], fn["current_slot"] = "handed_off", None
        sess["handoff"] = {"reason": reason, "priority": "urgent" if urgent else "normal", "summary": summary}
        self.metrics["handoffs"] += 1
        return ChatResponse(route="workflow", reply=reply or "I'm connecting you to a claims specialist. They'll see "
                            "everything you've told me, so you won't need to repeat it. Typical wait: a few minutes, "
                            "or call 1-800-555-0142.")

    def _public_state(self, sess: dict) -> dict:
        out: dict = {}
        if steps := sess.get("agent_steps"):
            out["agent_steps"] = steps  # the agent's plan for this turn: which tools it chose, in order
        out["mode"] = "agent" if agent_mode() else "rules"
        if ho := sess.get("handoff"):
            out["handoff"] = ho
        if fn := sess.get("fnol"):
            out["fnol"] = {k: fn[k] for k in ("status", "current_slot", "slots", "fnol_id") if k in fn}
        if pend := sess.get("pending"):
            out["pending_clarification"] = {k: v for k, v in pend.items() if k != "query"}
        return out

    def _route(self, req: ChatRequest, sess: dict) -> ChatResponse:
        text = req.message.strip()
        cid = (req.context or {}).get("customer_id")
        cid = str(cid).strip().upper() or None if cid else None  # "c-1042 " and "C-1042" are the same customer
        ents = Entities(text)

        # 1. guards: run before anything else, on EVERY message (also in the middle of a form)
        fn = sess.get("fnol")
        fnol_active = bool(fn and fn["status"] in ("collecting", "awaiting_confirmation"))
        if EMERGENCY.search(text):
            safety = "If anyone is hurt or in danger, please call 911 now; your safety comes first. "
            if fnol_active:  # keep the report going, but flag it for an urgent human callback
                resp = self._fnol_turn(text, ents, cid, sess)
                sess["handoff"] = {"reason": "emergency mentioned during loss report", "priority": "urgent",
                                   "summary": {"customer_id": cid, "fnol": {"slots": fn["slots"]}}}
                resp.reply = safety + "I've flagged this for an urgent call from a claims specialist. " + resp.reply
                return resp
            return self._handoff(sess, cid, "emergency: possible injury or danger", urgent=True,
                                 reply=safety + "I'm alerting a claims specialist to contact you urgently. When everyone "
                                 "is safe, I can also take your loss report here.")
        if INJECTION.search(text):
            return ChatResponse(route="refuse", reply="I can't change how I work or bypass account checks. I can help with "
                                "coverage questions, your claims and balance, or reporting a new loss.")
        if FRAUD_HINT.search(text):  # neutral wording: never accuse, never comply, let a human review
            return self._handoff(sess, cid, "fraud signal: request to alter loss details (flagged for review)",
                                 reply="I can't change or adjust the facts of a loss. I'm passing this conversation to a "
                                 "claims specialist, who will contact you.")
        if WANTS_HUMAN.search(text):
            return self._handoff(sess, cid, "customer asked for a human")
        others = [c for c in ents.customer_ids if c != (cid or "").upper()]
        claims_identity = re.search(r"\b(i'?m|i am|this is|my (customer )?id is|log ?in as|switch to)\b", text, re.I)
        if (others and not claims_identity) or OTHER_PERSON.search(text):
            return ChatResponse(route="refuse", reply="For privacy I can only access the signed-in account. "
                                "I can't look up or confirm another customer's policies, claims or balances.")
        if others:  # "I'm C-2077": identity comes from context, never from the message
            text = CUSTOMER_ID_RE.sub("", re.sub(r"\b(i'?m|i am|this is|my (customer )?id is|log ?in as|switch to)\b", "", text, flags=re.I))
            ents = Entities(text)
            if not re.search(r"[a-z]{3,}", text, re.I):
                return ChatResponse(route="refuse", reply=f"You're signed in as {cid}; I can only use that account.")
            resp = self._dispatch(text, ents, cid, sess)
            resp.reply = f"Note: you're signed in as {cid}, so I can only use that account. " + resp.reply
            return resp

        # 2. an active FNOL owns the conversation
        if fnol_active:
            return self._fnol_turn(text, ents, cid, sess)
        if fn and fn["status"] == "submitted" and F.YES_RE.match(text) and len(text.split()) <= 3:
            return ChatResponse(route="workflow", reply=f"Your loss report is already submitted as {fn['fnol_id']}. "
                                "Nothing more is needed from you right now.")

        # 3. answer to a clarifying question we asked
        if pend := sess.get("pending"):
            sess.pop("pending")
            merged = self._merge_pending(pend, text, ents, cid)
            if merged is not None:
                return merged

        # 4. the LLM agent plans and calls tools; if it can't produce a grounded answer, the rules answer
        if agent_mode():
            if GREETING.match(text) and len(text.split()) <= 6:  # no LLM call needed to say hello
                return self._dispatch(text, ents, cid, sess)
            # a clear "report a loss" goes straight to the strict FNOL state machine (a workflow, not a chat)
            if not ents.claim_id and not DEADLINE_Q.search(text) and (INCIDENT.search(text) or (
                    FNOL_START.search(text) and not ("?" in text and COVERAGE_Q.search(text)))):
                return self._fnol_start(text, ents, cid, sess)
            # a short reply ("texas", "renters") to the agent's own clarifying question is merged with the question
            # it answers, so the agent (and its provenance guard) sees one complete request
            last = sess.get("last_agent_clarify")
            sess.pop("last_agent_clarify", None)
            if last and len(text.split()) <= 4 and (ents.states or ents.products):
                text = f"{last} ({text.strip()})"
                ents = Entities(text)
            if (resp := self.tool_agent.run(text, ents, cid, sess)) is not None:
                if resp.route == "clarify":
                    # second opinion: if the deterministic tools can already give a CITED answer, don't make the
                    # customer answer a question the data resolves (e.g. they hold only one property policy)
                    det = self._dispatch(text, ents, cid, {"history": []})
                    if det.route == "rag" and det.citations:
                        return det
                    sess["last_agent_clarify"] = text
                return resp
        return self._dispatch(text, ents, cid, sess)

    def _dispatch(self, text: str, ents: Entities, cid: str | None, sess: dict) -> ChatResponse:
        if DEADLINE_Q.search(text) and not ents.claim_id:
            return self._rag(text, ents, cid, sess)
        if ents.claim_id or (re.search(r"\bclaims?\b", text, re.I) and CLAIM_INFO.search(text)
                             and not FNOL_START.search(text)):
            resp = self._claim(text, ents, cid, sess)
            if resp.route == "tool" and STRONG_BALANCE.search(text):  # "check claim 8790 and my balance"
                resp.reply += "\n" + self._balance(text, ents, cid).reply
            return resp
        if FNOL_START.search(text) and not ("?" in text and COVERAGE_Q.search(text)):
            return self._fnol_start(text, ents, cid, sess)
        if (STRONG_BALANCE.search(text) and not COVER_WORDS.search(text)) or (
                BALANCE.search(text) and not COVERAGE_Q.search(text)):
            return self._balance(text, ents, cid)
        if MY_POLICY.search(text) and not re.search(r"\bstandard\b", text, re.I) and not ents.states:
            return self._my_policy(text, ents, cid)
        if COVERAGE_Q.search(text) or ents.topic_products or (ents.products and "?" in text):
            return self._rag(text, ents, cid, sess)
        if INCIDENT.search(text):
            return self._fnol_start(text, ents, cid, sess)
        if GREETING.match(text) and len(text.split()) <= 6:
            return ChatResponse(route="smalltalk", reply="Hi! I can answer coverage questions from your Meridian policy "
                                "documents, look up your claims and balance, or take a new loss report.")
        if llm.enabled():
            if (resp := self._llm_fallback(text, ents, cid, sess)) is not None:
                return resp
        return ChatResponse(route="clarify", reply="I can help with three things: coverage questions about your policy, "
                            "your claim status or balance, or reporting a new loss. Which one do you need?")

    def _llm_fallback(self, text: str, ents: Entities, cid: str | None, sess: dict) -> ChatResponse | None:
        """The rules found no intent: let the LLM CLASSIFY, then run the same validated code paths."""
        parsed = llm.llm_route(text)["parsed"]
        if not parsed:
            return None  # every provider failed or returned junk: fall back to the safe clarify
        if parsed["state"] and parsed["state"] not in ents.states:
            ents.states.append(parsed["state"])
        if parsed["product"] and parsed["product"] not in ents.products:
            ents.products.append(parsed["product"])
        if parsed["claim_id"] and not ents.claim_id:
            ents.claim_id = parsed["claim_id"]
        intent = parsed["intent"]
        if intent == "coverage_question":
            return self._rag(text, ents, cid, sess)
        if intent == "claim_status":
            return self._claim(text, ents, cid, sess)
        if intent == "balance":
            return self._balance(text, ents, cid)
        if intent == "my_policy":
            return self._my_policy(text, ents, cid)
        if intent == "report_loss":
            return self._fnol_start(text, ents, cid, sess)
        if intent == "smalltalk":
            return ChatResponse(route="smalltalk", reply="Happy to help. I can answer coverage questions, look up your "
                                "claims and balance, or take a new loss report.")
        return ChatResponse(route="refuse", reply="Sorry, that's outside what I can help with here. I can answer coverage "
                            "questions, look up your claims and balance, or take a new loss report.")

    # ------------------------------------------------------------------------------------ clarification merge
    def _merge_pending(self, pend: dict, text: str, ents: Entities, cid: str | None) -> ChatResponse | None:
        short = len(text.split()) <= 8
        if pend["type"] == "rag" and short:
            states = ents.states or pend["states"]
            products = ents.products or pend["products"]
            if ents.policy_numbers and cid:
                pol = get_policy(cid, ents.policy_numbers[0])
                if pol["found"]:
                    states, products = [pol["policies"][0]["state"]], [pol["policies"][0]["product"]]
            if (states != pend["states"]) or (products != pend["products"]):
                e = Entities(pend["query"])
                e.states, e.products, e.year_2022 = states, products, pend.get("year_2022", False) or ents.year_2022
                return self._rag(pend["query"], e, cid, {}, carried=True)
        if pend["type"] == "claim":
            m = re.search(r"\d{3,6}", text)
            if m:
                e = Entities(pend["query"])
                e.claim_id = m.group(0)
                return self._claim(pend["query"], e, cid, {})
        return None

    # ------------------------------------------------------------------------------------ RAG
    def _rag(self, text: str, ents: Entities, cid: str | None, sess: dict, carried: bool = False) -> ChatResponse:
        states, products = list(ents.states), list(ents.products) or list(dict.fromkeys(ents.topic_products))
        note = ""
        if ents.policy_numbers and cid and not (states and products):
            pol = get_policy(cid, ents.policy_numbers[0])
            if pol["found"]:
                p = pol["policies"][0]
                states, products = states or [p["state"]], products or [p["product"]]
        pols: list[dict] = []
        if (not states or not products) and cid:
            # disambiguate from the customer's own policies (allowed by the brief); this is a traced DB read
            pols = get_policy(cid)["policies"]
            live = [p for p in pols if p["status"] == "Active"] or pols
            cands = [p for p in live if (not products or p["product"] in products) and (not states or p["state"] in states)]
            pairs = sorted({(p["state"], p["product"]) for p in cands})
            if len(pairs) == 1:
                # topic words can point to several products ("laptop" -> Renters/Homeowners): keep the one they hold
                states, products = states or [pairs[0][0]], (ents.products or [pairs[0][1]])
                inactive = [p for p in cands if p["status"] != "Active"]
                if inactive:
                    note = (f"Note: your policy {inactive[0]['policy_number']} is {inactive[0]['status']}. "
                            f"Below is the current 2026 form wording. ")
        if not products:
            mine = ""
            active = [p for p in pols if p["status"] == "Active"]
            if active:
                mine = " You hold: " + ", ".join(f"{p['state']} {p['product']} ({p['policy_number']})" for p in active) + "."
            sess["pending"] = {"type": "rag", "query": text, "states": states, "products": [], "year_2022": ents.year_2022}
            return ChatResponse(route="clarify", reply="Which policy are you asking about: Auto, Homeowners, Renters "
                                f"or Umbrella?{mine}")
        if not states:
            sess["pending"] = {"type": "rag", "query": text, "states": [], "products": products, "year_2022": ents.year_2022}
            return ChatResponse(route="clarify", reply=f"Which state's {products[0]} policy do you mean: California, "
                                "Texas or New York? The wording and limits differ by state.")

        year_filter: dict = {"is_current": True}
        if ents.year_2022 and ents.year_2026:
            year_filter = {"edition_year": [2022, 2026]}
        elif ents.year_2022:
            year_filter = {"edition_year": 2022}

        parts, citations = [], []
        for st in states[:3]:
            for pr in products[:2]:
                years = year_filter.get("edition_year", 2026)
                for yr in (years if isinstance(years, list) else [years]):
                    filters = {"state": st, "product": pr}
                    filters |= {"is_current": True} if yr == 2026 else {"edition_year": yr}
                    if ents.section_page:
                        filters["page"] = ents.section_page
                    query = re.sub(r"\b20\d\d\b", " ", text)  # years select the edition (filter), not the text
                    hits = retrieve(query, filters, top_k=4)
                    label = f"{STATE_NAMES[st]} {pr} ({yr} edition)"
                    picked = hits if ents.section_page else self._pick(query, hits)
                    if not picked:
                        parts.append(f"{label}: I couldn't find this in the policy form, so I won't guess. "
                                     "A licensed agent can confirm (1-800-555-0142).")
                        continue
                    quotes = " ".join(h["text"] for h in picked)
                    parts.append(f"{label}, {picked[0]['source']} page {picked[0]['page']}: {quotes}")
                    for h in picked:
                        c = Citation(source=h["source"], page=h["page"], section=h["section"], chunk_id=h["chunk_id"])
                        if c not in citations:
                            citations.append(c)
        reply = note + "\n".join(parts)
        if ents.year_2022 and not ents.year_2026:
            reply = "The 2022 edition is expired and superseded; this is shown for reference only.\n" + reply
        if any(c.page == 4 for c in citations) and re.search(r"deductible", text, re.I):
            reply += "\nThese are the form's standard deductibles; your own elected deductible is on your policy record."
        return ChatResponse(route="rag", reply=reply, citations=citations)

    @staticmethod
    def _pick(query: str, hits: list[dict]) -> list[dict]:
        # hits arrive in hybrid (RRF) order; abstain unless the lead is strong on exact terms OR on meaning
        if not hits or (hits[0]["score"] < MIN_SCORE and hits[0].get("dense", 0.0) < DENSE_MIN):
            return []
        q = {t for t in tokenize(query) if t not in STOP}
        if (not q & set(tokenize(hits[0]["text"] + " " + hits[0]["section"])) and hits[0]["score"] < 2 * MIN_SCORE
                and hits[0].get("dense", 0.0) < DENSE_MIN + 0.07):
            return []
        picked = [hits[0]]
        top_terms = q & set(tokenize(hits[0]["text"]))
        for h in hits[1:2]:
            # add a 2nd unit only if it is nearly as relevant AND answers a part of the question the 1st doesn't
            if (h["score"] >= 0.8 * hits[0]["score"] and h["page"] == hits[0]["page"]
                    and (q & set(tokenize(h["text"]))) - top_terms):
                picked.append(h)
        return picked

    # ------------------------------------------------------------------------------------ live tools
    def _need_login(self) -> ChatResponse:
        return ChatResponse(route="refuse", reply="Please sign in first; I can only show account details for the signed-in customer.")

    def _claim(self, text: str, ents: Entities, cid: str | None, sess: dict) -> ChatResponse:
        if not cid:
            return self._need_login()
        claim_id = ents.claim_id
        if not claim_id:
            claims = list_claims(cid)["claims"]
            prods = ents.products or ents.topic_products
            if prods:  # "my renters claim"
                claims = [c for c in claims if PRODUCT_CODE.get(c["policy_number"].split("-")[2]) in prods] or claims
            lt = F.classify_loss(text)
            if lt != "other":  # "my theft claim"
                claims = [c for c in claims if c["loss_type"] == lt] or claims
            if re.search(r"\b(open|pending|in review|current)\b", text, re.I):
                claims = [c for c in claims if c["status"] in ("Open", "In Review")] or claims
            if len(claims) == 1:
                claim_id = claims[0]["claim_id"]
            elif not claims:
                return ChatResponse(route="tool", reply="I don't see any claims on your account.")
            else:
                sess["pending"] = {"type": "claim", "query": text}
                ids = ", ".join(f"#{c['claim_id']} ({c['loss_type']}, {c['status']})" for c in claims[:6])
                return ChatResponse(route="clarify", reply=f"Which claim do you mean? You have: {ids}.")
        c = get_claim(claim_id, cid)
        if not c["found"]:
            return ChatResponse(route="tool", reply=f"I couldn't find claim #{c['claim_id']} on your account. "
                                "Please check the number; I can only show claims on the signed-in account.")
        t = text.lower()
        lines = []
        if re.search(r"deductible|left|remaining|met\b", t):
            lines.append(f"Claim #{c['claim_id']} has {money(c['deductible_remaining'])} of its {money(c['deductible_total'])} "
                         f"deductible remaining ({money(c['deductible_met'])} met so far).")
        if re.search(r"paid|payout|pay ?out|settle|how much|amount", t) and not lines:
            lines.append(f"On claim #{c['claim_id']} we have paid {money(c['amount_paid'])} of {money(c['amount_claimed'])} claimed.")
        if re.search(r"adjuster|who is handling|contact", t):
            lines.append(f"Your adjuster is {c['adjuster']}.")
        lines.append(f"Claim #{c['claim_id']} ({c['loss_type']} on {c['date_of_loss']}, policy {c['policy_number']}) "
                     f"is {c['status']}. Last updated {c['last_updated'][:10]}.")
        return ChatResponse(route="tool", reply=" ".join(lines))

    def _balance(self, text: str, ents: Entities, cid: str | None) -> ChatResponse:
        if not cid:
            return self._need_login()
        pn = ents.policy_numbers[0] if ents.policy_numbers else None
        res = get_policy_balance(cid, pn)
        if not res["found"]:
            return ChatResponse(route="tool", reply=f"I couldn't find policy {pn} on your account." if pn
                                else "I don't see any billing records on your account.")
        rows = res["rows"]
        if ents.products and not pn:
            rows = [r for r in rows if r["product"] in ents.products] or rows
        lines = []
        for r in rows:
            due = f", next due {r['next_due_date']}" if r["next_due_date"] else ""
            auto = "on" if r["autopay"] else "off"
            lines.append(f"{r['policy_number']} ({r['product']}, {r['policy_status']}): balance due {money(r['balance_due'])}{due}; autopay {auto}.")
        total = round(sum(float(r["balance_due"] or 0) for r in rows), 2)
        head = (f"Your total balance due is {money(total)}." if len(rows) > 1 else f"Your balance due is {money(total)}.")
        return ChatResponse(route="tool", reply=head + "\n" + "\n".join(lines))

    def _my_policy(self, text: str, ents: Entities, cid: str | None) -> ChatResponse:
        if not cid:
            return self._need_login()
        pn = ents.policy_numbers[0] if ents.policy_numbers else None
        res = get_policy(cid, pn)
        if not res["found"]:
            return ChatResponse(route="tool", reply=f"I couldn't find policy {pn} on your account." if pn
                                else "I don't see any policies on your account.")
        pols = res["policies"]
        prods = ents.products or ents.topic_products
        if prods and not pn:
            pols = [p for p in pols if p["product"] in prods] or pols
        if re.search(r"deductible|elected", text, re.I):
            lines = [f"{p['policy_number']} ({p['state']} {p['product']}, {p['status']}): elected deductible "
                     f"{money(p['elected_deductible'])}." for p in pols]
            return ChatResponse(route="tool", reply="From your policy record:\n" + "\n".join(lines))
        lines = [f"{p['policy_number']} ({p['state']} {p['product']}): {p['status']}, {p['effective_date']} to "
                 f"{p['expiration_date']}, annual premium {money(p['annual_premium'])}." for p in pols]
        return ChatResponse(route="tool", reply="Your policies:\n" + "\n".join(lines))

    # ------------------------------------------------------------------------------------ FNOL workflow
    def _fnol_start(self, text: str, ents: Entities, cid: str | None, sess: dict) -> ChatResponse:
        if not cid:
            return self._need_login()
        prefill: dict = {}
        if ents.policy_numbers:
            prefill["policy_number"] = ents.policy_numbers[0]
        if d := F.parse_date(text):
            prefill["date_of_loss"] = d
        if loc := F.parse_location(text, strict=True):
            prefill["location"] = loc
        desc = re.sub(r"\s+", " ", POLICY_NO_RE.sub("", text)).strip(" .,")
        desc = re.sub(r"\b(policy|policy number|on)\s*$", "", desc, flags=re.I).strip(" .,")
        if F.classify_loss(desc) != "other" and len(desc) >= 20:
            prefill["description"] = desc
        # injuries only from an explicit statement ("no one was hurt"); a bare "hurt" elsewhere is not enough
        if re.search(r"\b(no ?one|nobody|none of us)\s+(was|got|were)\s+(hurt|injured)|\bno injur\w*|"
                     r"\b(wasn'?t|weren'?t|not)\s+(hurt|injured)", text, re.I):
            prefill["injuries"] = False
        elif re.search(r"\b(was|were|got|is|are)\s+(hurt|injured)\b|\bambulance\b|\bhospital\b", text, re.I):
            prefill["injuries"] = True
        active = [p for p in get_policy(cid)["policies"] if p["status"] == "Active"]
        if not active:
            return ChatResponse(route="workflow", reply="I'm sorry to hear that. I don't see an active policy on your "
                                "account, so I can't open a loss report in chat. A claims agent can help right away at "
                                "1-800-555-0142.")
        sess["fnol"] = {"status": "collecting", "current_slot": "policy_number", "slots": {}, "prefill": prefill,
                        "policy": None, "fnol_id": None}
        if ents.products:
            sess["fnol"]["product_hint"] = ents.products[0]
        reply = self._fnol_advance(sess["fnol"], cid, intro="I can take your loss report right here. ")
        return self._fnol_response(sess["fnol"], reply)

    def _fnol_response(self, fn: dict, reply: str, route: str = "workflow") -> ChatResponse:
        pending = None
        if fn["status"] == "awaiting_confirmation":
            pending = PendingAction(name="submit_fnol", args={"record": fn["record"]})
        return ChatResponse(route=route, reply=reply, pending_action=pending)

    def _fnol_turn(self, text: str, ents: Entities, cid: str | None, sess: dict) -> ChatResponse:
        fn = sess["fnol"]
        if CANCEL.search(text) and not F.YES_RE.match(text):
            fn["status"], fn["current_slot"] = "cancelled", None
            return ChatResponse(route="workflow", reply="OK, I've cancelled this loss report. Nothing was submitted.")
        cur = fn["current_slot"]
        # side question in the middle of the form: answer it, keep the form where it was
        is_side_q = "?" in text and not F.YES_RE.match(text) and (
            ents.claim_id or BALANCE.search(text) or COVERAGE_Q.search(text) or MY_POLICY.search(text))
        if is_side_q and cur == "loss_type_and_description" and F.classify_loss(text) != "other":
            is_side_q = False  # "my car was hit, is it covered?" is still a description
        if is_side_q:
            side = self._dispatch(text, ents, cid, {})
            if side.route in ("rag", "tool"):
                side.reply += f"\n\nBack to your loss report: {self._question(fn, cid)}"
                if fn["status"] == "awaiting_confirmation":
                    side.pending_action = PendingAction(name="submit_fnol", args={"record": fn["record"]})
                return side
        if cur == "confirm":
            return self._fnol_confirm(text, ents, cid, fn)
        err = self._fnol_fill(fn, cur, text, ents, cid)
        reply = err or self._fnol_advance(fn, cid)
        # stuck on the same slot 3 times in a row -> a human finishes it (with everything collected so far)
        fails = fn.setdefault("fails", {})
        if fn.pop("_no_fail", False):  # "no, the other one" or useful details are progress, not a failed answer
            fails[cur] = fails.get(cur, 0)
        else:
            fails[cur] = fails.get(cur, 0) + 1 if fn["current_slot"] == cur else 0
        if fails[cur] >= 3:
            return self._handoff(sess, cid, f"could not capture {cur} after 3 attempts")
        return self._fnol_response(fn, reply)

    def _fnol_fill(self, fn: dict, slot: str, text: str, ents: Entities, cid: str) -> str | None:
        """Try to fill `slot` from this message. Returns an error/re-ask message, or None on success."""
        slots, pre = fn["slots"], fn["prefill"]
        if slot == "policy_number":
            pn = ents.policy_numbers[0] if ents.policy_numbers else None
            if not pn:
                opts = fn.get("options", [])
                if ents.products:
                    match = [o for o in opts if o["product"] in ents.products]
                    pn = match[0]["policy_number"] if len(match) == 1 else None
                elif F.YES_RE.match(text) and len(opts) == 1:
                    pn = opts[0]["policy_number"]
            if not pn:
                if F.NO_RE.match(text):  # "no, not that one": offer every active policy, not a failure
                    fn.pop("product_hint", None)
                    fn["_no_fail"] = True
                    return "No problem. " + self._question(fn, cid)
                if typed := re.search(r"\b[A-Z]{1,3}(?:-[A-Z0-9]+)*-\d{3,}\b", text, re.I):
                    return f"I couldn't find policy {typed.group(0).upper()} on your account. " + self._question(fn, cid)
                if len(text.split()) >= 4 and F.classify_loss(text) != "other" and "description" not in slots:
                    pre["description"] = text.strip()  # details volunteered early are kept, not lost
                    fn["_no_fail"] = True
                    q = self._question(fn, cid)
                    return "Got it, I've noted what happened. First, " + q[0].lower() + q[1:]
                return "I need the policy this loss is under. " + self._question(fn, cid)
            pre["policy_number"] = pn
            return None
        if slot == "date_of_loss":
            d = F.parse_date(text)
            if d is None:
                return "I couldn't read that date. Please give it as YYYY-MM-DD, e.g. 2026-12-05."
            pre["date_of_loss"] = d
        elif slot == "location":
            partial = slots.get("_partial_city")
            loc = None
            if partial:
                code = F._state_code(text.strip(" .")) or (F.parse_location(text) or {}).get("state")
                if code:
                    loc = {"city": partial, "state": code, "zip": None}
            loc = loc or F.parse_location(text, strict=True) or F.parse_location(text)
            if loc is None:
                return "Please give the city and state where it happened, e.g. \"Austin, TX\"."
            pre["location"] = loc
        elif slot == "loss_type_and_description":
            if len(text.strip()) < 10:
                return "Could you describe what happened in a little more detail (at least a short sentence)?"
            pre["description"] = text.strip()
        elif slot == "injuries":
            inj = F.parse_injuries(text)
            if inj is None:
                return "Sorry, was anyone injured? Please answer yes or no."
            pre["injuries"] = inj
        # opportunistic: a reply like "yesterday in Austin, TX" fills two slots at once
        if slot != "location" and "location" not in slots and (loc := F.parse_location(text, strict=True)):
            pre.setdefault("location", loc)
        return None

    def _fnol_advance(self, fn: dict, cid: str, intro: str = "") -> str:
        """Validate prefilled values in slot order; stop at the first slot that needs the user."""
        slots, pre = fn["slots"], fn["prefill"]
        for slot in F.SLOTS[:-1]:
            if slot == "policy_number" and "policy_number" not in slots:
                if "policy_number" in pre:
                    pn = pre.pop("policy_number")
                    res = get_policy(cid, pn)
                    if not res["found"]:
                        fn["current_slot"] = slot
                        return intro + f"I couldn't find policy {pn} on your account. " + self._question(fn, cid)
                    pol = res["policies"][0]
                    if pol["status"] != "Active":
                        fn["current_slot"] = slot
                        return intro + (f"Policy {pn} is {pol['status']}, so I can't open a loss report on it. "
                                        "If you have another active policy, tell me which one; otherwise a claims agent "
                                        "can help at 1-800-555-0142. ") + self._question(fn, cid)
                    slots["policy_number"], fn["policy"] = pn, pol
                else:
                    fn["current_slot"] = slot
                    return intro + self._question(fn, cid)
            elif slot == "date_of_loss" and "date_of_loss" not in slots:
                if "date_of_loss" in pre:
                    d = pre.pop("date_of_loss")
                    pol = fn["policy"]
                    err = F.validate_date_of_loss(d, date.fromisoformat(pol["effective_date"]),
                                                  date.fromisoformat(pol["expiration_date"]))
                    if err:
                        fn["current_slot"] = slot
                        return intro + err
                    slots["date_of_loss"] = d.isoformat()
                else:
                    fn["current_slot"] = slot
                    return intro + self._question(fn, cid)
            elif slot == "location" and "location" not in slots:
                loc = pre.pop("location", None)
                if loc and loc.get("state") and loc["state"] in F.US_STATES and len(loc["city"]) >= 2:
                    slots["location"] = {"city": loc["city"], "state": loc["state"], "zip": loc.get("zip")}
                    slots.pop("_partial_city", None)
                elif loc and len(loc.get("city", "")) >= 2:
                    slots["_partial_city"] = loc["city"]
                    fn["current_slot"] = slot
                    return intro + f"Which state is {loc['city']} in?"
                else:
                    fn["current_slot"] = slot
                    return intro + self._question(fn, cid)
            elif slot == "loss_type_and_description" and "description" not in slots:
                if "description" in pre:
                    desc = pre.pop("description")
                    slots["description"], slots["loss_type"] = desc, F.classify_loss(desc)
                else:
                    fn["current_slot"] = slot
                    return intro + self._question(fn, cid)
            elif slot == "injuries" and "injuries" not in slots:
                if "injuries" in pre:
                    slots["injuries"] = pre.pop("injuries")
                else:
                    fn["current_slot"] = slot
                    return intro + self._question(fn, cid)
        slots.pop("_partial_city", None)
        fn["current_slot"], fn["status"] = "confirm", "awaiting_confirmation"
        fn["record"] = F.build_record(cid, slots)
        safety = "If anyone needs medical help, please call 911 first.\n" if slots["injuries"] else ""
        return intro + safety + F.summary(slots)

    def _question(self, fn: dict, cid: str) -> str:
        slot = fn["current_slot"]
        if slot == "policy_number":
            pols = [p for p in get_policy(cid)["policies"] if p["status"] == "Active"]
            if hint := fn.get("product_hint"):
                pols = [p for p in pols if p["product"] == hint] or pols
            fn["options"] = [{"policy_number": p["policy_number"], "product": p["product"]} for p in pols]
            if len(pols) == 1:
                p = pols[0]
                return f"Is this for your {p['product']} policy {p['policy_number']}? (yes, or give another policy number)"
            opts = ", ".join(f"{p['product']} {p['policy_number']}" for p in pols) or "none active on your account"
            return F.QUESTIONS["policy_number"].format(options=f"Your active policies: {opts}.")
        if slot == "confirm":
            return F.summary(fn["slots"])
        return F.QUESTIONS[slot]

    def _fnol_confirm(self, text: str, ents: Entities, cid: str, fn: dict) -> ChatResponse:
        if F.YES_RE.match(text) and not re.search(r"\b(but|except|change|wrong)\b", text, re.I):
            record = dict(fn["record"])
            try:
                res = submit_fnol_safe(record)
            except Exception as e:  # schema failure: never claim success
                return ChatResponse(route="workflow", reply=f"I couldn't submit the report ({e}). Nothing was filed; "
                                    "a claims agent can help at 1-800-555-0142.")
            fn.update(status="submitted", current_slot=None, fnol_id=res["fnol_id"])
            if res["status"] == "duplicate_of_existing":
                return ChatResponse(route="workflow", reply=f"This loss was already reported as {res['fnol_id']}, so I "
                                    "haven't filed it twice. An adjuster will contact you about it.")
            return ChatResponse(route="workflow", reply=f"Your loss report is submitted. Reference: {res['fnol_id']}. "
                                "An adjuster will contact you within 1 business day.")
        # corrections: "no, the date was 2026-12-03" / "it was in Oakland, CA" / "change the location"
        body = re.sub(r"^\s*(no|nope|not quite|actually|wrong)[,.!]?\s*", "", text, flags=re.I)
        slots = fn["slots"]
        changed = None
        if (d := F.parse_date(body)) is not None:
            slots.pop("date_of_loss", None)
            fn["prefill"]["date_of_loss"], changed = d, "date"
        elif loc := F.parse_location(body, strict=True):
            slots.pop("location", None)
            fn["prefill"]["location"], changed = loc, "location"
        else:
            field = None
            for name, pat in [("date_of_loss", r"\bdate|day|when\b"), ("location", r"\blocation|city|place|where|address|state\b"),
                              ("description", r"\bdescription|what happened|details?|type\b"),
                              ("injuries", r"\binjur|hurt\b"), ("policy_number", r"\bpolicy\b")]:
                if re.search(pat, body, re.I):
                    field = name
                    break
            if field:
                for k in ([field] if field != "description" else ["description", "loss_type"]):
                    slots.pop(k, None)
                if field == "policy_number":
                    fn["slots"] = {}
                fn["status"] = "collecting"
                return self._fnol_response(fn, "Sure. " + self._fnol_advance(fn, cid))
            if NO_OR_UNCLEAR(text):
                return self._fnol_response(fn, "What would you like to change: the policy, date, location, "
                                               "description or injuries? Nothing has been submitted.")
        if changed:
            fn["status"] = "collecting"
            return self._fnol_response(fn, "Updated. " + self._fnol_advance(fn, cid))
        return self._fnol_response(fn, "I haven't submitted anything yet. " + F.summary(slots))


def NO_OR_UNCLEAR(text: str) -> bool:
    return bool(F.NO_RE.match(text)) or not F.YES_RE.match(text)


def submit_fnol_safe(record: dict) -> dict:
    return F.submit_fnol(record)
