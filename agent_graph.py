from __future__ import annotations

import json
import re
from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph

from agent_tools import (
    AgentState,
    append_debug,
    call_openrouter,
    fetch_next_trains_for_demo,
)


# This demo uses a simple multi-agent pattern.
# Each agent is represented by a node in the StateGraph:
# - router: decides which specialist agents to invoke
# - accommodation / transport: domain specialists that create focused answers
# - synthesize: combines specialist outputs into a final response
# The graph models an AI agent workflow rather than a single monolithic prompt.


def route_node(state: AgentState) -> AgentState:
    prompt = f"""
You are a routing agent for a Hong Kong trip planner demo.
Decide which specialists are needed for the user request.
Return strict JSON with this schema:
{{"route": "both|accommodation|transport"}}

User request:
{state['user_query']}
""".strip()
    raw = call_openrouter(
        "Return JSON only. No markdown.",
        prompt,
        temperature=0,
    )
    match = re.search(r"\{.*\}", raw, re.S)
    data = json.loads(match.group(0)) if match else {"route": "both"}
    route = data.get("route", "both")
    if route not in {"both", "accommodation", "transport"}:
        route = "both"
    return {
        "route": route,
        "messages": [AIMessage(content=f"Router selected: {route}")],
    }


def accommodation_node(state: AgentState) -> AgentState:
    prompt = f"""
You are the accommodation specialist for a Hong Kong trip planning demo.
Give concise, practical accommodation suggestions.
Cover:
- Recommended areas to stay in Hong Kong based on the request
- Budget/mid-range/luxury examples if the budget is unclear
- Trade-offs like airport access, nightlife, family convenience, and MTR access
- Mention that users should verify live rates on booking platforms
Keep it under 220 words.

User request:
{state['user_query']}
""".strip()
    text = call_openrouter("You are a hotel and neighborhood planning expert.", prompt)
    return {
        "accommodation_notes": text,
        "messages": [AIMessage(content="Accommodation specialist completed.")],
    }


def transport_node(state: AgentState) -> AgentState:
    debug1 = append_debug(
        state,
        "Transport agent: will give general HK transport advice and call MTR Next Train API for TKL/TKO.",
    )
    next_train_summary = fetch_next_trains_for_demo()
    debug2 = debug1 + ["Transport agent: fetched real-time next-train info from MTR API."]

    prompt = f"""
You are the transportation specialist for a Hong Kong trip planning demo.
First, briefly summarise how visitors should generally get around Hong Kong
(MTR, Octopus card, taxi, bus, ferry, airport transfer, etc.).
Then append the following real-time Next Train info as a separate subsection
called 'Live example from Tseung Kwan O (Next Train tool)'.

Real-time tool output:
{next_train_summary}

User request:
{state['user_query']}
""".strip()

    text = call_openrouter("You are a Hong Kong transit planning expert.", prompt)

    return {
        "transport_notes": text,
        "messages": [AIMessage(content="Transport specialist completed (with Next Train tool).")],
        "debug": debug2,
    }


def synthesize_node(state: AgentState) -> AgentState:
    prompt = f"""
You are the lead travel planner in a multi-agent system.
Merge the specialist notes into one helpful answer.
Use markdown with these sections:
1. Trip intent
2. Stay options
3. Getting around
4. Suggested next step
Keep it concise and practical.

Original request:
{state['user_query']}

Accommodation notes:
{state.get('accommodation_notes', '')}

Transport notes:
{state.get('transport_notes', '')}
""".strip()
    text = call_openrouter("You are a concise trip planning coordinator.", prompt)
    return {
        "final_answer": text,
        "messages": [AIMessage(content="Synthesis completed.")],
    }


def route_after_router(state: AgentState) -> Literal["accommodation", "transport", "both_branch"]:
    if state["route"] == "accommodation":
        return "accommodation"
    if state["route"] == "transport":
        return "transport"
    return "both_branch"


def pass_node(_: AgentState) -> AgentState:
    return {}


graph = StateGraph(AgentState)
graph.add_node("router", route_node)
graph.add_node("accommodation", accommodation_node)
graph.add_node("transport", transport_node)
graph.add_node("both_branch", pass_node)
graph.add_node("synthesize", synthesize_node)

graph.set_entry_point("router")
graph.add_conditional_edges(
    "router",
    route_after_router,
    {
        "accommodation": "accommodation",
        "transport": "transport",
        "both_branch": "both_branch",
    },
)
graph.add_edge("accommodation", "synthesize")
graph.add_edge("transport", "synthesize")
graph.add_edge("both_branch", "accommodation")
graph.add_edge("both_branch", "transport")
graph.add_edge("synthesize", END)

app = graph.compile()
