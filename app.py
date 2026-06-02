from __future__ import annotations

import json
import os
import re
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI

from agent_graph import transport_node

load_dotenv()

import requests
from datetime import datetime

MTR_API_URL = "https://rt.data.gov.hk/v1/transport/mtr/getSchedule.php"

# Minimal mapping for the demo: Tseung Kwan O Line (TKL) / Tseung Kwan O (TKO)
MTR_LINE_DEFAULT = "TKL"
MTR_STA_DEFAULT = "TKO"

MTR_DEST_NAMES = {
    # Tseung Kwan O Line destinations in examples
    "POA": "Po Lam",
    "LHP": "LOHAS Park",
    "NOP": "North Point",
    "TIK": "Tiu Keng Leng",
}

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
APP_URL = os.getenv("APP_URL", "http://localhost:8000")
APP_TITLE = os.getenv("APP_TITLE", "HK Trip Planner Multi-Agent Demo")
MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

if not OPENROUTER_API_KEY:
    raise SystemExit("Missing OPENROUTER_API_KEY in environment.")

client = OpenAI(
    base_url=OPENROUTER_BASE_URL,
    api_key=OPENROUTER_API_KEY,
)

# This demo uses a simple multi-agent pattern.
# Each agent is represented by a node in the StateGraph:
# - router: decides which specialist agents to invoke
# - accommodation / transport: domain specialists that create focused answers
# - synthesize: combines specialist outputs into a final response
# The graph models an AI agent workflow rather than a single monolithic prompt.

class AgentState(TypedDict):
    user_query: str
    messages: Annotated[list, add_messages]
    route: str
    accommodation_notes: str
    transport_notes: str
    final_answer: str
    debug: list[str]

def append_debug(state: AgentState, msg: str) -> list[str]:
    """Append a debug message to the current agent state.

    This helps trace the reasoning path when the graph is invoked.
    The state object is not modified in place; a new list is returned.
    """
    existing = state.get("debug", [])
    print(f"[debug] {msg}")  # console thinking trace
    return [*existing, msg]

def call_openrouter(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    """Send a chat completion request to the OpenRouter/OpenAI API.

    This utility isolates model invocation and returns only the generated text.
    """
    response = client.chat.completions.create(
        model=MODEL,
        temperature=temperature,
        extra_headers={
            "HTTP-Referer": APP_URL,
            "X-Title": APP_TITLE,
        },
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or ""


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
    """Generate accommodation guidance from the accommodation specialist."""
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

# The transport_node implementation below includes the real-time MTR Next Train tool.
# This earlier transport_node definition is intentionally removed to avoid duplicate overrides.

def synthesize_node(state: AgentState) -> AgentState:
    """Combine specialist outputs into a single final answer."""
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
    """Choose the next graph node based on the router's decision."""
    if state["route"] == "accommodation":
        return "accommodation"
    if state["route"] == "transport":
        return "transport"
    return "both_branch"


def pass_node(_: AgentState) -> AgentState:
    """A no-op branch used when both specialist nodes should execute."""
    return {}


graph = StateGraph(AgentState)
graph.add_node("router", route_node)
graph.add_node("accommodation", accommodation_node)
graph.add_node("transport", transport_node)
graph.add_node("both_branch", pass_node)
graph.add_node("synthesize", synthesize_node)

graph.set_entry_point("router")
# The router node decides the next branch. If both specialists are needed,
# the graph uses the both_branch node to fan out to accommodation and transport.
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
def fetch_next_trains_for_demo(line: str = MTR_LINE_DEFAULT,
                               sta: str = MTR_STA_DEFAULT,
                               lang: str = "EN") -> str:
    """
    Call the official MTR Next Train API for a single line/station and
    return a short human-readable summary.

    This is deliberately simple and hardcodes TKL/TKO for the demo.
    """
    params = {"line": line, "sta": sta, "lang": lang}
    # Query the MTR open data API for live next-train details.
    print(f"[tool:mtr] Calling Next Train API with params={params}")
    try:
        resp = requests.get(MTR_API_URL, params=params, timeout=5)
    except requests.RequestException as e:
        print(f"[tool:mtr] HTTP request failed: {e}")
        return "Next-train tool: unable to reach MTR API right now."

    print(f"[tool:mtr] HTTP {resp.status_code}")
    if resp.status_code != 200:
        return f"Next-train tool: MTR API returned HTTP {resp.status_code}."

    try:
        data = resp.json()
    except ValueError:
        print("[tool:mtr] Failed to parse JSON")
        return "Next-train tool: received invalid JSON from MTR API."

    status = data.get("status")
    message = data.get("message")
    print(f"[tool:mtr] status={status}, message={message!r}")

    # Special cases: service alert or station suspension
    if status == 0:
        alert = message or "Special train service arrangements are in place."
        url = data.get("url")
        if url:
            return f"Next-train tool: {alert} More info: {url}"
        return f"Next-train tool: {alert}"

    # Normal case
    data_block = data.get("data") or {}
    # Key is like "TKL-TKO"
    key_prefix = f"{line}-{sta}"
    line_obj = data_block.get(key_prefix)
    if not line_obj:
        print(f"[tool:mtr] No line object for key {key_prefix}")
        return "Next-train tool: no train schedule data for this station at the moment."

    up_trains = line_obj.get("UP") or []
    down_trains = line_obj.get("DOWN") or []

    def format_train(t: dict) -> str:
        dest_code = t.get("dest", "")
        dest_name = MTR_DEST_NAMES.get(dest_code, dest_code or "Unknown destination")
        plat = t.get("plat", "?")
        ttnt = t.get("ttnt", "?")  # often minutes-to-train in examples
        time_str = t.get("time")
        when = ""
        if time_str:
            try:
                dt = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
                when = dt.strftime("%H:%M")
            except ValueError:
                when = time_str
        return f"{dest_name} (code {dest_code}), platform {plat}, in {ttnt} min, at {when}"

    def format_list(direction: str, trains: list[dict]) -> str:
        if not trains:
            return f"{direction}: no upcoming trains reported."
        lines = [f"{direction}:"]
        for t in trains[:3]:  # cap to first 3
            lines.append(f"- {format_train(t)}")
        return "\n".join(lines)

    header = "Real-time MTR next-train info for Tseung Kwan O (TKL/TKO):"
    up_text = format_list("Up direction (towards Po Lam / LOHAS Park)", up_trains)
    down_text = format_list("Down direction (towards Tiu Keng Leng / North Point)", down_trains)

    return f"{header}\n{up_text}\n{down_text}"
def transport_node(state: AgentState) -> AgentState:
    """Generate transport advice and enrich it with a real-time transit tool."""
    # High-level thinking log
    debug1 = append_debug(
        state,
        "Transport agent: will give general HK transport advice and call MTR Next Train API for TKL/TKO.",
    )

    # Call real gov.hk / MTR Next Train API as a tool
    next_train_summary = fetch_next_trains_for_demo()
    debug2 = debug1 + ["Transport agent: fetched real-time next-train info from MTR API."]

    # Ask LLM to integrate the real-time snippet into broader transport guidance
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
def run_demo(query: str) -> None:
    """Run a simple demo invocation of the compiled AI agent graph."""
    print("[debug] entered run_demo")
    result = app.invoke(
        {
            "user_query": query,
            "messages": [HumanMessage(content=query)],
            "route": "",
            "accommodation_notes": "",
            "transport_notes": "",
            "final_answer": "",
            "debug": [],
        }
    )
    print("=" * 72)
    print("USER QUERY")
    print(query)
    print("=" * 72)
    print("ROUTE")
    print(result["route"])
    print("=" * 72)
    print("ACCOMMODATION NOTES")
    print(result.get("accommodation_notes", ""))
    print("=" * 72)
    print("TRANSPORT NOTES")
    print(result.get("transport_notes", ""))
    print("=" * 72)
    print("FINAL ANSWER")
    print(result["final_answer"])
    print("=" * 72)
    print("DEBUG (node thinking trace)")
    for line in result.get("debug", []):
        print("-", line)


if __name__ == "__main__":
    sample_query = (
        "Plan a 3 day Hong Kong trip for two people. We want to stay near good food, "
        "use public transport, and keep hotel costs moderate."
    )
    run_demo(sample_query)