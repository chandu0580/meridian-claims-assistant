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
async def chat(req: ChatRequest) -> ChatResponse:
    trace = start_trace()
    resp = await agent.handle_turn(req)
    resp.tool_calls = trace  # the trace is authoritative; tools record themselves via @traced_tool
    return resp


@app.post("/reset")
async def reset(body: dict):
    agent.reset(body.get("session_id", ""))
    return {"ok": True}
