from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from oslm.serve.runtime import LocalRuntime


class ChatRequest(BaseModel):
    message: str
    max_tokens: int = 256
    confirmed: bool = False
    max_tool_hops: int = 2


class ToolTraceEvent(BaseModel):
    tool_name: str
    arguments: dict
    policy_decision: str
    result: dict
    timestamp: str


class ChatResponse(BaseModel):
    answer: str
    status: str
    safety: str
    tool_trace: list[ToolTraceEvent]


runtime = LocalRuntime()
app = FastAPI(title="OS-LM Local API", version="0.1.0")


@app.get("/v1/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    out = runtime.chat(
        req.message,
        confirmed=req.confirmed,
        max_tool_hops=req.max_tool_hops,
    )
    return ChatResponse(
        answer=out.answer,
        status=out.status,
        safety=out.safety,
        tool_trace=[
            ToolTraceEvent(
                tool_name=event.tool_name,
                arguments=event.arguments,
                policy_decision=event.policy_decision,
                result=event.result,
                timestamp=event.timestamp,
            )
            for event in out.tool_trace
        ],
    )
