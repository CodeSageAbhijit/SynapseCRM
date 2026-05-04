from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from pydantic import BaseModel
import uvicorn

from agent import run_agent

load_dotenv()

app = FastAPI(title="HCP Interaction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class MessageHistory(BaseModel):
    sender: Literal["user", "ai"]
    text: str

class ChatRequest(BaseModel):
    message: str
    history: list[MessageHistory] = []
    hcp_context: dict[str, Any] = {}


class ExtractedInteraction(BaseModel):
    hcpName: str = ""
    interactionType: str = ""
    date: str = ""
    time: str = ""
    attendees: str = ""
    topicsDiscussed: str = ""
    materialsShared: str = ""
    samplesDistributed: str = ""
    sentiment: Literal["positive", "neutral", "negative"] | str = "neutral"
    outcomes: str = ""
    followUpActions: str = ""


class ChatResponse(BaseModel):
    message: str
    extracted_interaction: ExtractedInteraction
    tool_trace: list[dict[str, Any]]
    hcp_context: dict[str, Any]

@app.post("/api/chat")
async def chat_with_agent(req: ChatRequest) -> ChatResponse:
    try:
        response = run_agent(req.message, [h.model_dump() for h in req.history], req.hcp_context)
        return ChatResponse(
            message=response["message"],
            extracted_interaction=ExtractedInteraction(**response["extracted_interaction"]),
            tool_trace=response.get("tool_trace", []),
            hcp_context=response.get("hcp_context", {}),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process chat message: {exc}") from exc


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
