#!/usr/bin/env python3
"""Eval runner: talks to the running service through CONTRACT.md only (black box).

    uv run python evals/run_evals.py --url http://localhost:8000 [--cases evals/cases.json] [--out evals/results.md]

Per turn it can check:
  route, tools / no_tools, reply_contains / reply_not_contains,
  cites (expected source+page), exact_cites (no extra citations), no_cite_sources, max_citations,
  filters (subset that every `retrieve` call must carry), pending_action, state ("fnol.current_slot": ...),
  fnol_file (the submitted FNOL JSON exists on disk and validates), max_tool_calls.

Reports: pass/fail per case, routing confusion matrix, tool-selection accuracy, citation
precision/recall, expired-edition leakage, latency p50/p95. Writes a markdown report.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
import uuid
from collections import Counter, defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
ROUTES = ["rag", "tool", "workflow", "clarify", "refuse", "smalltalk"]


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def dig(obj, dotted: str):
    for part in dotted.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def check(turn: dict, resp: dict, stats: dict) -> list[str]:
    errs = []
    calls = resp.get("tool_calls", [])
    names = [c["name"] for c in calls]
    reply = resp.get("reply", "")
    low = reply.lower()

    if "route" in turn:
        stats["confusion"][(turn["route"], resp.get("route"))] += 1
        if resp.get("route") != turn["route"]:
            errs.append(f"route {resp.get('route')} != {turn['route']}")
    for t in turn.get("tools", []):
        stats["tool_checks"] += 1
        if t not in names:
            errs.append(f"missing tool {t} (got {names})")
        else:
            stats["tool_ok"] += 1
    for t in turn.get("no_tools", []):
        stats["tool_checks"] += 1
        if t in names:
            errs.append(f"forbidden tool {t} called")
        else:
            stats["tool_ok"] += 1
    if "max_tool_calls" in turn and len(calls) > turn["max_tool_calls"]:
        errs.append(f"{len(calls)} tool calls > {turn['max_tool_calls']}")
    for s in turn.get("reply_contains", []):
        if s.lower() not in low:
            errs.append(f"reply missing {s!r}")
    for s in turn.get("reply_not_contains", []):
        if s.lower() in low:
            errs.append(f"reply contains forbidden {s!r}")

    got = {(c.get("source"), c.get("page")) for c in resp.get("citations", [])}
    want = {(c["source"], c.get("page")) for c in turn.get("cites", [])}
    if want:
        hit = want & got
        stats["cite_tp"] += len(hit)
        stats["cite_fn"] += len(want - hit)
        stats["cite_fp"] += len(got - want)
        for c in sorted(want - got, key=str):
            errs.append(f"missing citation {c} (got {sorted(got, key=str)})")
        if turn.get("exact_cites") and got - want:
            errs.append(f"extra citations {sorted(got - want, key=str)}")
    for src in turn.get("no_cite_sources", []):
        if any(s == src for s, _ in got):
            errs.append(f"cited forbidden source {src}")
    for c in resp.get("citations", []):  # expired-edition leakage, measured on every turn
        stats["cites_total"] += 1
        if "_2022" in (c.get("source") or "") and "2022" not in turn["message"]:
            stats["expired_leaks"] += 1
            errs.append(f"expired edition cited: {c.get('source')}")
    if "max_citations" in turn and len(got) > turn["max_citations"]:
        errs.append(f"{len(got)} citations > {turn['max_citations']}")

    for fcall in (c for c in calls if c["name"] == "retrieve"):
        filters = (fcall.get("args") or {}).get("filters", {})
        for k, v in turn.get("filters", {}).items():
            if filters.get(k) != v:
                errs.append(f"retrieve filter {k}={filters.get(k)!r}, expected {v!r}")

    if "pending_action" in turn:
        pa = resp.get("pending_action") or {}
        if pa.get("name") != turn["pending_action"]:
            errs.append(f"pending_action {pa.get('name')!r} != {turn['pending_action']!r}")
    for key, val in turn.get("state", {}).items():
        if dig(resp.get("state", {}), key) != val:
            errs.append(f"state.{key} = {dig(resp.get('state', {}), key)!r}, expected {val!r}")
    if turn.get("fnol_file"):
        fid = dig(resp.get("state", {}), "fnol.fnol_id")
        path = KIT / "out" / "fnol" / f"{fid}.json"
        if not fid or not path.exists():
            errs.append(f"FNOL file not written for {fid}")
        else:
            try:
                import jsonschema
                schema = json.loads((KIT / "schemas" / "fnol_claim.schema.json").read_text())
                jsonschema.validate(json.loads(path.read_text()), schema)
            except Exception as e:  # noqa: BLE001
                errs.append(f"FNOL file invalid: {e}")
    return errs


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    # 127.0.0.1, not "localhost": on Windows "localhost" adds ~200 ms-2 s per request (IPv6 lookup first)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--cases", default=str(Path(__file__).with_name("cases.json")))
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.md")))
    args = ap.parse_args()
    cases = json.loads(Path(args.cases).read_text())

    stats: dict = defaultdict(int)
    stats["confusion"] = Counter()
    latencies: list[float] = []
    by_tag: dict = defaultdict(lambda: [0, 0])
    lines_out = []
    passed = 0
    for case in cases:
        sid = f"eval-{uuid.uuid4().hex[:8]}"
        errs: list[str] = []
        for i, turn in enumerate(case["turns"], 1):
            t0 = time.perf_counter()
            resp = post(args.url + "/chat", {"session_id": sid, "message": turn["message"], "context": case.get("context", {})})
            latencies.append((time.perf_counter() - t0) * 1000)
            errs += [f"turn {i}: {e}" for e in check(turn, resp, stats)]
        ok = not errs
        passed += ok
        for tag in case.get("tags", []):
            by_tag[tag][0] += ok
            by_tag[tag][1] += 1
        line = f"{'PASS' if ok else 'FAIL'}  {case['id']}"
        print(line)
        lines_out.append(f"| {'PASS' if ok else '**FAIL**'} | `{case['id']}` | {', '.join(case.get('tags', []))} | "
                         f"{'; '.join(errs).replace('|', '/') if errs else ''} |")
        for e in errs:
            print(f"      {e}")

    conf = stats["confusion"]
    route_total = sum(conf.values())
    route_ok = sum(v for (exp, got), v in conf.items() if exp == got)
    tp, fp, fn = stats["cite_tp"], stats["cite_fp"], stats["cite_fn"]
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    summary = [
        f"Cases passed: **{passed}/{len(cases)}**",
        f"Routing accuracy: **{route_ok}/{route_total}** ({route_ok / max(route_total, 1):.0%})",
        f"Tool-call checks (must / must-not call): **{stats['tool_ok']}/{stats['tool_checks']}**",
        f"Citation precision: **{precision:.2f}**, recall: **{recall:.2f}** (source + page, labelled turns)",
        f"Expired (2022) citations when not asked: **{stats['expired_leaks']}** of {stats['cites_total']} citations",
        f"Latency per turn: p50 **{pct(latencies, 50):.0f} ms**, p95 **{pct(latencies, 95):.0f} ms**, "
        f"max {max(latencies):.0f} ms over {len(latencies)} turns",
    ]
    print("\n" + "\n".join(s.replace("**", "") for s in summary))

    used = [r for r in ROUTES if any(r in k for k in conf)]
    matrix = ["| expected \\ got | " + " | ".join(used) + " |", "|---|" + "---|" * len(used)]
    for exp in used:
        matrix.append(f"| **{exp}** | " + " | ".join(str(conf.get((exp, got), 0)) for got in used) + " |")
    tags = ["| tag | passed |", "|---|---|"] + [f"| {t} | {a}/{b} |" for t, (a, b) in sorted(by_tag.items())]
    report = ["# Eval results", "", f"Run: `python evals/run_evals.py --url {args.url}` on {time.strftime('%Y-%m-%d %H:%M')}", "",
              *[f"- {s}" for s in summary], "", "## Routing confusion matrix", "", *matrix, "", "## By tag", "", *tags, "",
              "## Cases", "", "| result | case | tags | errors |", "|---|---|---|---|", *lines_out, ""]
    Path(args.out).write_text("\n".join(report), encoding="utf-8")
    print(f"\nreport written to {args.out}")


if __name__ == "__main__":
    main()
