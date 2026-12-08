"""FNOL slot-filling workflow: a deterministic state machine.

Slots are filled IN ORDER and each is validated before moving on:
  policy_number -> date_of_loss -> location -> loss_type_and_description -> injuries -> confirm
Details the customer already volunteered (e.g. "my car was rear-ended yesterday in San Jose, CA")
are kept and validated when their turn comes, so we never ask for something twice.
submit_fnol runs ONLY after an explicit "yes" to the read-back summary.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import jsonschema

from app.contract import traced_tool

KIT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((KIT / "schemas" / "fnol_claim.schema.json").read_text())
OUT_DIR = KIT / "out" / "fnol"

SLOTS = ["policy_number", "date_of_loss", "location", "loss_type_and_description", "injuries", "confirm"]

QUESTIONS = {
    "policy_number": "Which policy is this for? {options}",
    "date_of_loss": "What date did the loss happen? (e.g. 2026-12-05)",
    "location": "Where did it happen? Please give the city and state (ZIP optional), e.g. \"San Jose, CA\".",
    "loss_type_and_description": "Please describe what happened in a sentence or two.",
    "injuries": "Was anyone injured? (yes / no)",
}

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}
STATE_BY_NAME = {v.lower(): k for k, v in US_STATES.items()}

# order matters: the most specific cause wins ("hail cracked the windshield" -> hail)
LOSS_TYPES = [
    ("flood", r"\bflood(ed|ing)?\b"),
    ("hail", r"\bhail(storm)?\b"),
    ("fire", r"\b(fire|smoke|burn(ed|t)?|blaze)\b"),
    ("theft", r"\b(stole|stolen|theft|burglar\w*|robbed|robbery|broke into|break-in|missing)\b"),
    ("vandalism", r"\b(vandal\w*|keyed|graffiti|slashed|spray[- ]painted)\b"),
    ("glass", r"\b(windshield|windscreen|glass|window (cracked|chipped|broke))\b"),
    ("water_damage", r"\b(pipe|leak\w*|burst|water damage|sewer|overflow\w*|sump|water)\b"),
    ("collision", r"\b(collision|collided|crash\w*|rear[- ]ended|hit|accident|fender|bumper|t-boned|sideswiped)\b"),
]

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
YES_RE = re.compile(r"^\s*(yes|y|yeah|yep|yup|sure|correct|confirm(ed)?|submit( it)?|that'?s (right|correct)|looks good|go ahead)\b", re.I)
NO_RE = re.compile(r"^\s*(no|n|nope|nah|not quite|wrong|incorrect|change)\b", re.I)


def today() -> date:
    fake = os.getenv("FAKE_TODAY")
    return date.fromisoformat(fake) if fake else date.today()


# ----------------------------------------------------------------------------- parsers
def parse_date(text: str) -> date | None:
    t = text.lower()
    if re.search(r"\btoday\b|\bthis morning\b|\bearlier today\b", t):
        return today()
    if re.search(r"\byesterday\b|\blast night\b", t):
        return today() - timedelta(days=1)
    if m := re.search(r"\b(\d{1,2}|a|one|two|three|four|five|six|seven)\s+days?\s+ago\b", t):
        words = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
        return today() - timedelta(days=int(words.get(m[1], m[1]) if not m[1].isdigit() else m[1]))
    try:
        if m := re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t):
            return date(int(m[1]), int(m[2]), int(m[3]))
        if m := re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", t):  # US style mm/dd[/yyyy]
            y = int(m[3]) if m[3] else today().year
            y = y + 2000 if y < 100 else y
            return date(y, int(m[1]), int(m[2]))
        if m := re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?", t):
            return date(int(m[3]) if m[3] else today().year, MONTHS[m[1]], int(m[2]))
        if m := re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?(?:,?\s+(\d{4}))?", t):
            return date(int(m[3]) if m[3] else today().year, MONTHS[m[2]], int(m[1]))
    except ValueError:
        return None  # e.g. 2026-02-30: not a real date, re-ask
    return None


def _state_code(token: str) -> str | None:
    tok = token.strip(" .").strip()
    if tok.upper() in US_STATES:
        return tok.upper()
    return STATE_BY_NAME.get(tok.lower())


NOT_A_CITY = {"yes", "y", "no", "n", "nope", "yeah", "yep", "ok", "okay", "none", "idk", "not sure", "dont know",
              "don't know", "unknown", "same", "here", "home"}


def _city_case(city: str) -> str:
    """Input may come in any case ("SAN JOSE", "san jose"); the record stores "San Jose". Mixed case is kept as typed."""
    city = city.strip(" .,")
    return city.title() if city.isupper() or city.islower() else city


def parse_location(text: str, strict: bool = False) -> dict | None:
    """'San Jose, CA 95112' / 'in Austin, Texas' / 'Brooklyn NY'. strict=True requires capitalised city
    words (used when scanning a longer opening message rather than a direct answer)."""
    text = re.sub(r"\bP-[A-Z]{2}-[A-Z]{2}-\d{5}\b", " ", text, flags=re.I)  # policy digits are not a ZIP
    zip_m = re.search(r"(?<![-\d])\b(\d{5})\b(?!-)", text)
    zip_code = zip_m[1] if zip_m else None
    names = "|".join(sorted((re.escape(n) for n in STATE_BY_NAME), key=len, reverse=True))
    if strict:
        pat = re.compile(r"\b(?i:in|at|near)\s+([A-Z][a-zA-Z.'-]*(?:\s+[A-Z][a-zA-Z.'-]*){0,3}),?\s+"
                         r"([A-Z]{2}\b|(?i:" + names + r")\b)")
        m = pat.search(text)
        if not m or not _state_code(m[2]):
            return None
        return {"city": _city_case(m[1]), "state": _state_code(m[2]), "zip": zip_code}
    body = re.sub(r"\b\d{5}\b", "", text).strip(" .")
    body = re.sub(r"^(it was |it happened |this was )?(in|at|near)\s+", "", body, flags=re.I)
    if "," in body:
        city, rest = body.split(",", 1)
        code = _state_code(rest)
        if code is None:
            for tok in re.findall(r"[A-Za-z]+(?: [A-Za-z]+)?", rest):
                code = _state_code(tok) or code
        return {"city": _city_case(city), "state": code, "zip": zip_code}
    m = re.match(r"^(.+?)\s+([A-Za-z]{2}|(?i:" + names + r"))$", body)
    if m and _state_code(m[2]):
        city = m[1].strip()
        return {"city": _city_case(city), "state": _state_code(m[2]), "zip": zip_code}
    if body and re.fullmatch(r"[A-Za-z .'-]{2,40}", body) and body.lower() not in NOT_A_CITY:
        return {"city": _city_case(body), "state": None, "zip": zip_code}
    return None


def classify_loss(text: str) -> str:
    t = text.lower()
    for name, pat in LOSS_TYPES:
        if re.search(pat, t):
            return name
    return "other"


def parse_injuries(text: str) -> bool | None:
    t = text.lower().strip()
    if re.search(r"\b(no|nope|nobody|no one|none|not injured|wasn'?t injured|weren'?t injured|unhurt|no injur\w*|everyone('?s| is) (fine|ok|okay))\b", t):
        return False
    if re.search(r"\b(yes|yeah|yep|y|injur\w*|hurt|bleeding|hospital|ambulance|ER)\b", t):
        return True
    return None


# ----------------------------------------------------------------------------- validation
def validate_date_of_loss(value: date, policy_effective: date, policy_expiry: date, today_: date | None = None) -> str | None:
    t = today_ or today()
    if value > t:
        return f"{value.isoformat()} is in the future. What date did the loss actually happen?"
    if value < policy_effective or value > policy_expiry:
        return (f"{value.isoformat()} is outside this policy's period ({policy_effective.isoformat()} to "
                f"{policy_expiry.isoformat()}). Please check the date of loss.")
    return None


def summary(slots: dict) -> str:
    loc = slots["location"]
    where = f"{loc['city']}, {loc['state']}" + (f" {loc['zip']}" if loc.get("zip") else "")
    return (f"Please confirm this loss report:\n"
            f"- Policy: {slots['policy_number']}\n"
            f"- Date of loss: {slots['date_of_loss']}\n"
            f"- Location: {where}\n"
            f"- Type: {slots['loss_type'].replace('_', ' ')}\n"
            f"- What happened: {slots['description']}\n"
            f"- Injuries: {'yes' if slots['injuries'] else 'no'}\n"
            f"Reply YES to submit, or tell me what to change.")


def build_record(customer_id: str, slots: dict) -> dict:
    loc = slots["location"]
    return {
        "customer_id": customer_id,
        "policy_number": slots["policy_number"],
        "date_of_loss": slots["date_of_loss"],
        "location": {"city": loc["city"], "state": loc["state"], "zip": loc.get("zip")},
        "loss_type": slots["loss_type"],
        "description": slots["description"],
        "injuries": bool(slots["injuries"]),
    }


@traced_tool("submit_fnol")
def submit_fnol(record: dict) -> dict:
    """Validate against the JSON Schema and write OUT_DIR/<fnol_id>.json.
    Called only after the user has explicitly confirmed the summary."""
    record = dict(record)
    # idempotency across sessions/retries: the same customer + policy + date + loss type is ONE report
    key = (record["customer_id"], record["policy_number"], record["date_of_loss"], record["loss_type"])
    for existing in OUT_DIR.glob("FNOL-*.json"):
        try:
            old = json.loads(existing.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (old.get("customer_id"), old.get("policy_number"), old.get("date_of_loss"), old.get("loss_type")) == key:
            return {"fnol_id": old["fnol_id"], "status": "duplicate_of_existing", "path": f"out/fnol/{existing.name}"}
    record.setdefault("fnol_id", f"FNOL-{uuid.uuid4().hex[:10].upper()}")
    record.setdefault("reported_at", datetime.now(timezone.utc).isoformat())
    record.setdefault("channel", "chat")
    jsonschema.validate(record, SCHEMA, format_checker=jsonschema.FormatChecker())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{record['fnol_id']}.json").write_text(json.dumps(record, indent=2))
    return {"fnol_id": record["fnol_id"], "status": "submitted", "path": f"out/fnol/{record['fnol_id']}.json"}
