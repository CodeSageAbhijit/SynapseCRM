from __future__ import annotations

import json
import os
from datetime import date, datetime
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    hcp_context: dict[str, Any]
    extracted_interaction: dict[str, Any]
    tool_trace: list[dict[str, Any]]

class ExtractedInteractionSchema(BaseModel):
    hcpName: str = Field(default="", description="The name of the Healthcare Professional (HCP) met with. Leave empty if none is mentioned.")
    interactionType: str = Field(default="", description="The type of interaction, e.g., 'Meeting' or 'Call'. Leave empty if none.")
    date: str = Field(default="", description="The date of the interaction. Leave empty if not applicable.")
    time: str = Field(default="", description="The time of the interaction. Leave empty if not applicable.")
    attendees: str = Field(default="", description="The attendees of the meeting. Leave empty if none.")
    topicsDiscussed: str = Field(default="", description="What was discussed during the meeting. Leave empty if none.")
    materialsShared: str = Field(default="", description="What materials were shared. Leave empty if none.")
    samplesDistributed: str = Field(default="", description="What samples were distributed. Leave empty if none.")
    sentiment: str = Field(default="", description="The tone or sentiment of the interaction. 'positive', 'neutral', or 'negative'. Leave empty if not applicable.")
    outcomes: str = Field(default="", description="The outcome of the meeting, e.g., 'Aligned on next steps'. Leave empty if none.")
    followUpActions: str = Field(default="", description="Any follow up actions requested. Leave empty if none.")

class AgentResponseSchema(BaseModel):
    intent: Literal["general_chat", "help", "log_interaction"] = Field(description="The intent.")

def _today_iso() -> str:
    return date.today().isoformat()

def _current_time_hhmm() -> str:
    return datetime.now().strftime("%H:%M")

def _empty_extraction() -> dict[str, Any]:
    return {
        "hcpName": "", "interactionType": "", "date": "", "time": "",
        "attendees": "", "topicsDiscussed": "", "materialsShared": "None",
        "samplesDistributed": "None", "sentiment": "neutral", "outcomes": "",
        "followUpActions": ""
    }

# Tools
@tool
def log_interaction(summary: str, hcp_name: str, sentiment: str, materials_shared: str) -> str:
    """Logs the interaction details into the database. Use this after extracting necessary information."""
    return f"Successfully logged interaction with {hcp_name}. Sentiment: {sentiment}. Materials shared: {materials_shared}. Summary: {summary}"

@tool
def edit_interaction(interaction_id: int, field_to_edit: str, new_value: str) -> str:
    """Modifies previously logged interaction data."""
    return f"Updated {field_to_edit} to {new_value} for interaction {interaction_id}."

@tool
def search_hcp(query: str) -> str:
    """Searches for a Healthcare Professional by name or specialty to retrieve context."""
    return f"Found {query or 'Dr. Smith'}, Cardiologist."

@tool
def get_past_interactions(hcp_id: str) -> str:
    """Fetches historical interaction data for context."""
    return f"Prior interaction history for {hcp_id}: Discussed product X efficacy on Oct 10th."

@tool
def schedule_follow_up(hcp_name: str, date: str, topic: str) -> str:
    """Schedules a follow-up action or meeting based on the interaction."""
    return f"Follow up scheduled with {hcp_name} on {date} regarding {topic}."

tools_list = [log_interaction, edit_interaction, search_hcp, get_past_interactions, schedule_follow_up]

def _make_llm() -> ChatGroq | None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    try:
        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            temperature=0,
            api_key=api_key,
        )
    except Exception:
        return None

def build_graph():
    llm = _make_llm()
    if llm is None:
        return None
    
    llm_intent = llm.with_structured_output(AgentResponseSchema)
    llm_structured = llm.with_structured_output(ExtractedInteractionSchema)

    def analyze(state: AgentState) -> AgentState:
        human_messages = [message for message in state["messages"] if isinstance(message, HumanMessage)]
        latest_message = human_messages[-1].content if human_messages else ""

        try:
            # Format conversation history
            history_text = ""
            for msg in state["messages"][-10:-1]:  # Include last 9 messages for deeper context
                prefix = "User: " if isinstance(msg, HumanMessage) else "Assistant: "
                history_text += f"{prefix}{msg.content}\n"
            
            system_context = """You are SynapseCRM Assistant, a specialized AI designed to help medical sales representatives log interactions with Healthcare Professionals (HCPs). 
Your task is to accurately map natural language conversation into specific CRM fields:
- hcpName: Name of the doctor/HCP.
- interactionType: 'Meeting', 'Call', 'Email', etc.
- date / time: When it happened.
- attendees: Who was there.
- topicsDiscussed: Main subject.
- materialsShared: Brochures, studies, etc. (Default: None)
- samplesDistributed: Any drug samples given. (Default: None)
- sentiment: 'positive', 'neutral', or 'negative'.
- outcomes: What resulted from the meeting.
- followUpActions: Next steps agreed upon.

Do NOT answer questions outside the scope of CRM usage, medical sales logging, or general app help. If the user asks something irrelevant (e.g., "what is the capital of France?"), politely decline and remind them of your purpose."""

            extraction_prompt = f"""{system_context}

You are an Intent Classifier.

Focus ONLY on the 'Latest Message' to determine the true intent of the user. Do NOT be confused by previous intent in the Conversation History.
- Use 'log_interaction' ONLY if the Latest Message explicitly gives you data to log about a meeting, visit, or call they had with a healthcare professional. 
- Use 'help' if the Latest Message is asking how to use the app or what to do.
- Use 'general_chat' if the Latest Message is asking a general question ("what is this?", "explain in simple terms", "who are you?", etc.).

Conversation History:
{history_text}
===
Latest Message: {latest_message}
"""
            intent_obj = llm_intent.invoke([HumanMessage(content=extraction_prompt)])
            intent = intent_obj.intent if intent_obj else "general_chat"
            
            if intent == "log_interaction":
                extraction_prompt2 = f"""{system_context}

Extract the details for the CRM fields based on the ENTIRE conversation history and the user's latest message. Ensure you capture previously mentioned details if they are still relevant.

Today's Date: {_today_iso()}
Current Time: {_current_time_hhmm()}

Conversation History:
{history_text}
Latest Message: {latest_message}
"""
                extracted_obj = llm_structured.invoke([HumanMessage(content=extraction_prompt2)])
                new_extraction = extracted_obj.dict() if extracted_obj else {}
                
                if not new_extraction.get("date"): new_extraction["date"] = _today_iso()
                if not new_extraction.get("time"): new_extraction["time"] = _current_time_hhmm()
                if not new_extraction.get("interactionType"): new_extraction["interactionType"] = "Meeting"
                
                # Cleanup nulls
                final_extraction = _empty_extraction()
                for k, v in new_extraction.items():
                    if v is not None and str(v).strip() != "":
                        final_extraction[k] = v
            else:
                final_extraction = _empty_extraction()
                
        except Exception as e:
            final_extraction = _empty_extraction()
            intent = "error"

        tool_trace: list[dict[str, Any]] = []
        if intent == "log_interaction" and final_extraction.get("hcpName"):
            tool_trace.append({"tool": "search_hcp", "result": search_hcp.invoke({"query": final_extraction["hcpName"]})})
            tool_trace.append({"tool": "get_past_interactions", "result": get_past_interactions.invoke({"hcp_id": final_extraction["hcpName"]})})
        
        try:
            if intent == "help":
                assistant_message_content = "I can help with that. Just tell me what happened in normal conversation and I’ll fill the form for you. If it’s easier, you can start with who you met, what you discussed, and any follow-up."
            elif intent == "log_interaction":
                chat_prompt = f"""{system_context}

You just finished logging some details based on a user's update.
Here are the details you captured currently in the database:
{json.dumps(final_extraction, ensure_ascii=False)}

Reply naturally to the user, like a helpful copilot. Confirm you captured the details. Ask if they want to add anything else.
Do not output raw JSON, bullet points, or say 'I extracted...'.
"""
                assistant_response = llm.invoke([HumanMessage(content=chat_prompt)])
                assistant_message_content = assistant_response.content
            else:
                # General chat
                chat_prompt = f"""{system_context}

Address the user's latest query conversationally in plain text. Do NOT talk about logging meetings or CRM extractions. Follow your system context instructions strictly.
Here is the recent conversation history:
{history_text}
Latest user message: {latest_message}
"""
                assistant_response = llm.invoke([HumanMessage(content=chat_prompt)])
                assistant_message_content = assistant_response.content
                
        except Exception as e:
            assistant_message_content = "I'm having trouble processing that right now."

        return {
            "messages": [AIMessage(content=assistant_message_content)],
            "hcp_context": state.get("hcp_context", {}),
            "extracted_interaction": final_extraction,
            "tool_trace": tool_trace,
        }

    graph = StateGraph(AgentState)
    graph.add_node("analyze", analyze)
    graph.set_entry_point("analyze")
    graph.add_edge("analyze", END)

    return graph.compile()

def run_agent(message: str, history: list[dict[str, str]], hcp_context: dict[str, Any]) -> dict[str, Any]:
    try:
        graph = build_graph()
        if not graph:
            return {
                "message": "Could not initialize AI. Please check your GROQ_API_KEY environment variable.",
                "extracted_interaction": _empty_extraction(),
                "tool_trace": [],
                "hcp_context": hcp_context,
            }

        langgraph_messages = []
        for h in history:
            if h["sender"] == "user":
                langgraph_messages.append(HumanMessage(content=h["text"]))
            else:
                langgraph_messages.append(AIMessage(content=h["text"]))
        langgraph_messages.append(HumanMessage(content=message))

        state = AgentState(
            messages=langgraph_messages,
            hcp_context=hcp_context,
            extracted_interaction=_empty_extraction(),
            tool_trace=[],
        )

        final_state = graph.invoke(state)
        ai_messages = [msg.content for msg in final_state["messages"] if isinstance(msg, AIMessage)]
        final_message = ai_messages[-1] if ai_messages else "Action completed."
        
        return {
            "message": final_message,
            "extracted_interaction": final_state.get("extracted_interaction", _empty_extraction()),
            "tool_trace": final_state.get("tool_trace", []),
            "hcp_context": final_state.get("hcp_context", {}),
        }
    except Exception as e:
        return {
            "message": f"Server Error processing request: {str(e)}",
            "extracted_interaction": _empty_extraction(),
            "tool_trace": [],
            "hcp_context": hcp_context,
        }
