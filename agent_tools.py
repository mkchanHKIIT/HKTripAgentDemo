from __future__ import annotations

import os
from datetime import datetime
from typing import Annotated, TypedDict

import requests
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from openai import OpenAI

load_dotenv()

MTR_API_URL = "https://rt.data.gov.hk/v1/transport/mtr/getSchedule.php"
MTR_LINE_DEFAULT = "TKL"
MTR_STA_DEFAULT = "TKO"

MTR_DEST_NAMES = {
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


class AgentState(TypedDict):
    user_query: str
    messages: Annotated[list, add_messages]
    route: str
    accommodation_notes: str
    transport_notes: str
    final_answer: str
    debug: list[str]


def append_debug(state: AgentState, msg: str) -> list[str]:
    """Append a debug message to the current agent state."""
    existing = state.get("debug", [])
    print(f"[debug] {msg}")
    return [*existing, msg]


def call_openrouter(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    """Send a chat completion request to the OpenRouter/OpenAI API."""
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


def fetch_next_trains_for_demo(
    line: str = MTR_LINE_DEFAULT,
    sta: str = MTR_STA_DEFAULT,
    lang: str = "EN",
) -> str:
    """Call the official MTR Next Train API and return a short summary."""
    params = {"line": line, "sta": sta, "lang": lang}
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

    if status == 0:
        alert = message or "Special train service arrangements are in place."
        url = data.get("url")
        if url:
            return f"Next-train tool: {alert} More info: {url}"
        return f"Next-train tool: {alert}"

    data_block = data.get("data") or {}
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
        ttnt = t.get("ttnt", "?")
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
        for t in trains[:3]:
            lines.append(f"- {format_train(t)}")
        return "\n".join(lines)

    header = "Real-time MTR next-train info for Tseung Kwan O (TKL/TKO):"
    up_text = format_list("Up direction (towards Po Lam / LOHAS Park)", up_trains)
    down_text = format_list("Down direction (towards Tiu Keng Leng / North Point)", down_trains)

    return f"{header}\n{up_text}\n{down_text}"
