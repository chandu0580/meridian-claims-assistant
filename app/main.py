"""HTTP surface required by CONTRACT.md. You should not need to change this file much.
Run:  uv run uvicorn app.main:app --port 8000 --reload
"""
from __future__ import annotations

from fastapi import FastAPI, Response

from app.agent import Agent
from app.contract import ChatRequest, ChatResponse, start_trace

app = FastAPI(title="Buildathon assistant")
agent = Agent()


@app.on_event("startup")
async def _startup() -> None:
    await agent.startup()  # load models, open DBs, check that indexes exist


@app.get("/healthz")
async def healthz(response: Response):
    if not agent.ready:
        response.status_code = 503
    return {"ok": agent.ready}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # sync handler: FastAPI runs it in its thread pool, so one customer's LLM call (1-3 s) never blocks the others
    trace = start_trace()
    resp = agent.handle_turn_sync(req)
    resp.tool_calls = trace  # the trace is authoritative; tools record themselves via @traced_tool
    return resp


@app.get("/metrics")
async def metrics():
    """Live business metrics since start: containment and fallback/handoff rates."""
    m = dict(agent.metrics)
    turns = max(m.get("turns", 0), 1)
    return {**m, "handoff_rate": round(m.get("handoffs", 0) / turns, 3),
            "not_understood_rate": round(m.get("not_understood", 0) / turns, 3),
            "containment_rate": round(1 - m.get("handoffs", 0) / turns, 3)}


@app.post("/reset")
async def reset(body: dict):
    agent.reset(body.get("session_id", ""))
    return {"ok": True}
