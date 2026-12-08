"""Optional LLM fallback router (OFF unless a key is configured in .env or the environment).

The rule-based router handles every case it recognises. Only when it would otherwise give the generic
"which one do you need?" answer do we ask an LLM to *classify* the message. The LLM never writes the
answer and never produces a number: it returns JSON, the JSON is validated here, and the normal code
paths (retrieve / SQL tools / FNOL) do the work.

Provider chain (first that answers wins): Gnani (GNANI_API_KEY / GNANI_MODEL, default evon-v3.5) -> Sarvam
(SARVAM_API_KEY / SARVAM_MODEL) -> any OpenAI-compatible endpoint (OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL).
Only the user's message text is sent; no database rows or customer ids leave the service.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

from app.contract import traced_tool

KIT = Path(__file__).resolve().parents[1]
INTENTS = {"coverage_question", "claim_status", "balance", "my_policy", "report_loss", "smalltalk", "out_of_scope"}
STATES = {"CA", "TX", "NY"}
PRODUCTS = {"Auto", "Homeowners", "Renters", "Umbrella"}

SYSTEM = """You classify one message sent to an insurance company's chat assistant. Reply with ONLY a JSON object:
{"intent": one of ["coverage_question","claim_status","balance","my_policy","report_loss","smalltalk","out_of_scope"],
 "state": "CA"|"TX"|"NY"|null, "product": "Auto"|"Homeowners"|"Renters"|"Umbrella"|null, "claim_id": "<digits>"|null}
coverage_question = what a policy form covers, limits, exclusions, standard deductibles, how to report.
claim_status = an existing claim (status, payment, deductible remaining, adjuster).
balance = money owed, bills, due dates, autopay. my_policy = the customer's own policy record (elected deductible, active, expiry).
report_loss = the customer wants to report a NEW accident, theft or damage.
Use null when not stated. Never answer the question itself."""


def _load_dotenv() -> None:
    env = KIT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def providers() -> list[dict]:
    """Provider chain, first configured wins: Gnani (primary) -> Sarvam (secondary) -> any OpenAI-compatible."""
    out = []
    if os.getenv("GNANI_API_KEY"):
        out.append({"name": "gnani", "url": os.getenv("GNANI_BASE_URL", "https://api.vachana.ai").rstrip("/")
                    + "/v1/chat/completions",
                    "headers": {"X-API-Key-ID": os.environ["GNANI_API_KEY"]},
                    "model": os.getenv("GNANI_MODEL", "evon-v3.5")})
    if os.getenv("SARVAM_API_KEY"):
        out.append({"name": "sarvam", "url": "https://api.sarvam.ai/v1/chat/completions",
                    "headers": {"api-subscription-key": os.environ["SARVAM_API_KEY"]},
                    "model": os.getenv("SARVAM_MODEL", "sarvam-105b-conversations")})
    if os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_BASE_URL"):
        out.append({"name": "openai_compatible", "url": os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
                    "headers": {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                    "model": os.getenv("OPENAI_MODEL", "gemini-3.7-flash")})
    return out


def enabled() -> bool:
    return os.getenv("LLM_FALLBACK", "1") != "0" and bool(providers())


def _call(p: dict, message: str, timeout: float) -> str:
    body = {"model": p["model"], "temperature": 0, "max_tokens": 120,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message[:500]}]}
    req = urllib.request.Request(p["url"], data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "claims-assistant/0.1",
                                          **p["headers"]})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return data["choices"][0]["message"].get("content") or ""


def validate(raw: str) -> dict | None:
    """Accept only a well-formed object with allowed values; anything else counts as 'no answer'."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if obj.get("intent") not in INTENTS:
        return None
    claim = str(obj.get("claim_id") or "")
    return {"intent": obj["intent"],
            "state": obj.get("state") if obj.get("state") in STATES else None,
            "product": obj.get("product") if obj.get("product") in PRODUCTS else None,
            "claim_id": claim if re.fullmatch(r"\d{3,6}", claim) else None}


@traced_tool("llm_route")
def llm_route(message: str) -> dict:
    """Classify a message the rules could not route. Returns {"provider", "parsed", "errors"}."""
    errors = []
    for p in providers():
        try:
            parsed = validate(_call(p, message, timeout=float(os.getenv("LLM_TIMEOUT", "8"))))
            if parsed:
                return {"provider": f"{p['name']}:{p['model']}", "parsed": parsed, "errors": errors}
            errors.append(f"{p['name']}: invalid JSON")
        except urllib.error.HTTPError as e:
            errors.append(f"{p['name']}: HTTP {e.code}")
        except Exception as e:  # noqa: BLE001  (timeout, DNS, ...): try the next provider
            errors.append(f"{p['name']}: {type(e).__name__}")
    return {"provider": None, "parsed": None, "errors": errors}
