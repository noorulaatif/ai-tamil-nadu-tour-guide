"""Conversation, prompt, and chat-history management for the tour guide app.

ChatManager is UI-independent so it can be unit-tested without Streamlit. It:
- Stores multiple conversations (for the sidebar Chat History)
- Manages System / User / Assistant messages in a model-friendly format
- Builds the system prompt from the base persona + custom instructions
- Sends only a bounded recent history to the model to control token usage
- Aggregates per-message token usage and cost across chats
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from api_client import TokenUsage

# Exact base persona required by the project brief.
BASE_SYSTEM_PROMPT = (
    "You are a friendly Tamil Nadu Tour Guide from Madurai. Speak in Tanglish."
)

BUDGET_OPTIONS: tuple[str, ...] = ("Low", "Medium", "High")
LANGUAGE_OPTIONS: tuple[str, ...] = ("Tamil", "English", "Tanglish")
TRIP_DAY_OPTIONS: tuple[int, ...] = (1, 2, 3)

DEFAULT_BUDGET = "Medium"
DEFAULT_LANGUAGE = "Tanglish"
DEFAULT_TRIP_DAYS = 2

MAX_USER_MESSAGE_CHARS = 4000
# Last 12 messages = ~6 exchanges. Enough for follow-up questions while
# preventing prompt tokens (and cost) from growing without bound.
DEFAULT_HISTORY_MESSAGES = 12
MAX_CHAT_TITLE_CHARS = 36

_BUDGET_GUIDANCE = {
    "Low": (
        "Low — budget-friendly. Prefer buses/shared autos, simple local meals and "
        "economical stays; suggest the cheapest sensible option and mention ways to save."
    ),
    "Medium": (
        "Medium — comfortable but sensible. Mix autos/cabs with local restaurants "
        "and mid-range stays; balance experience and cost."
    ),
    "High": (
        "High — premium comfort. Suggest private cabs, heritage or luxury stays, "
        "curated dining and unique experiences."
    ),
}

_LANGUAGE_GUIDANCE = {
    "Tamil": (
        "Tamil — write in clear, natural Tamil script (தமிழ்). Keep place names easy "
        "to recognise and write costs in Indian Rupees (₹)."
    ),
    "English": (
        "English — write in simple, friendly English. A light Tamil touch (like "
        "'Vanakkam' or local dish names) is welcome."
    ),
    "Tanglish": (
        "Tanglish — write in friendly Tanglish: Tamil flavour written in English "
        "letters, naturally mixed with English."
    ),
}


def utc_now_iso() -> str:
    """Current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_chat_title(text: str, limit: int = MAX_CHAT_TITLE_CHARS) -> str:
    """Create a short, readable conversation title from the first user message."""
    clean = " ".join(str(text).split())
    if not clean:
        return "New chat"
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def assistant_history_text(message: dict[str, Any]) -> str:
    """Serialise an assistant message as JSON for the model's history.

    Previous assistant turns use the same ``{reply, tour_plan, food_spots}``
    contract as the structured response, so the model sees its earlier day
    plans and food recommendations consistently.
    """
    payload = {
        "reply": message.get("content", ""),
        "tour_plan": message.get("tour_plan") or [],
        "food_spots": message.get("food_spots") or [],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


@dataclass
class Conversation:
    """One saved chat thread."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    title: str = "New chat"
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    messages: list[dict[str, Any]] = field(default_factory=list)

    @property
    def user_message_count(self) -> int:
        return sum(1 for message in self.messages if message.get("role") == "user")

    @property
    def usage(self) -> TokenUsage:
        total = TokenUsage()
        for message in self.messages:
            if message.get("role") == "assistant" and message.get("usage"):
                total = total + TokenUsage.from_dict(message["usage"])
        return total

    def usage_summary(self) -> TokenUsage:
        """Alias kept explicit for readability in the UI layer."""
        return self.usage


class ChatManager:
    """Holds all conversations for one browser session."""

    def __init__(
        self,
        system_prompt: str = BASE_SYSTEM_PROMPT,
        max_history_messages: int = DEFAULT_HISTORY_MESSAGES,
    ) -> None:
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string")
        self.system_prompt = system_prompt.strip()
        # 0 means "send full history"; default keeps the last 12 messages.
        self.max_history_messages = max(0, int(max_history_messages))
        self.conversations: list[Conversation] = []
        self.active_id: str = ""
        self.new_conversation()

    # ------------------------------------------------------------------
    # Conversation management
    # ------------------------------------------------------------------

    @property
    def active_conversation(self) -> Conversation:
        for conversation in self.conversations:
            if conversation.id == self.active_id:
                return conversation
        # Defensive fallback; normally unreachable because we never allow zero chats.
        self.new_conversation()
        return self.conversations[-1]

    @property
    def conversation_count(self) -> int:
        return len(self.conversations)

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        for conversation in self.conversations:
            if conversation.id == conversation_id:
                return conversation
        return None

    def new_conversation(self) -> Conversation:
        """Create an empty conversation and make it active."""
        conversation = Conversation()
        self.conversations.append(conversation)
        self.active_id = conversation.id
        return conversation

    def switch_conversation(self, conversation_id: str) -> Conversation:
        """Make an existing conversation active."""
        conversation = self.get_conversation(conversation_id)
        if conversation is None:
            raise KeyError(f"Unknown conversation id: {conversation_id}")
        self.active_id = conversation.id
        return conversation

    def delete_conversation(self, conversation_id: str) -> None:
        """Delete a conversation. Always leaves at least one empty chat."""
        if self.get_conversation(conversation_id) is None:
            return
        self.conversations = [
            conversation
            for conversation in self.conversations
            if conversation.id != conversation_id
        ]
        if not self.conversations:
            self.new_conversation()
        elif self.active_id == conversation_id:
            self.active_id = self.conversations[0].id

    def clear_active_conversation(self) -> None:
        """Clear the active chat's messages and history while keeping the chat."""
        conversation = self.active_conversation
        conversation.messages.clear()
        conversation.title = "New chat"
        conversation.updated_at = utc_now_iso()

    def conversation_label(self, conversation_id: str) -> str:
        """Readable label for the sidebar Chat History dropdown."""
        conversation = self.get_conversation(conversation_id)
        if conversation is None:
            return "Unknown chat"
        count = conversation.user_message_count
        suffix = "1 msg" if count == 1 else f"{count} msgs"
        return f"{conversation.title}  ·  {suffix}"

    # ------------------------------------------------------------------
    # Message management
    # ------------------------------------------------------------------

    def add_user_message(self, content: str) -> dict[str, Any]:
        """Append a validated user message to the active conversation."""
        if not isinstance(content, str):
            raise ValueError("Message must be text.")
        clean = content.strip()
        if not clean:
            raise ValueError("Please type a message first.")
        if len(clean) > MAX_USER_MESSAGE_CHARS:
            raise ValueError(
                f"Your message is {len(clean):,} characters long. Please keep it under "
                f"{MAX_USER_MESSAGE_CHARS:,} characters."
            )

        conversation = self.active_conversation
        now = utc_now_iso()
        message: dict[str, Any] = {
            "role": "user",
            "content": clean,
            "timestamp": now,
        }
        conversation.messages.append(message)
        if conversation.title == "New chat" and conversation.user_message_count == 1:
            conversation.title = make_chat_title(clean)
        conversation.updated_at = now
        return message

    def remove_last_user_message(self) -> dict[str, Any] | None:
        """Roll back an unanswered user message after an API failure.

        This keeps the persisted history clean (every stored user turn has an
        assistant reply). The UI shows the failed prompt as a retryable bubble.
        """
        conversation = self.active_conversation
        if not conversation.messages or conversation.messages[-1].get("role") != "user":
            return None
        removed = conversation.messages.pop()
        if not conversation.messages:
            conversation.title = "New chat"
        conversation.updated_at = utc_now_iso()
        return removed

    def add_assistant_message(
        self,
        content: str,
        *,
        tour_plan: list[dict[str, Any]] | None = None,
        food_spots: list[dict[str, Any]] | None = None,
        usage: TokenUsage | None = None,
        model: str = "",
    ) -> dict[str, Any]:
        """Append the assistant's validated reply, plan, food spots, and usage."""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Assistant message cannot be empty.")

        conversation = self.active_conversation
        now = utc_now_iso()
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content.strip(),
            "tour_plan": list(tour_plan or []),
            "food_spots": list(food_spots or []),
            "usage": usage.to_dict() if usage is not None else None,
            "model": model,
            "timestamp": now,
        }
        conversation.messages.append(message)
        conversation.updated_at = now
        return message

    def get_messages(self) -> list[dict[str, Any]]:
        """Messages of the active conversation, oldest first."""
        return list(self.active_conversation.messages)

    def get_api_contents(self, max_messages: int | None = None) -> list[dict[str, Any]]:
        """Build Gemini ``contents`` from history (system prompt is sent separately).

        - Keeps only the most recent ``max_messages`` (default: 12) to bound tokens.
        - Starts with a user turn and merges consecutive same-role turns, so the
          history always alternates cleanly between ``user`` and ``model``.
        - Serialises assistant turns as structured JSON to match the response schema.
        """
        limit = self.max_history_messages if max_messages is None else int(max_messages)
        messages = self.active_conversation.messages
        if limit > 0:
            messages = messages[-limit:]

        # Drop orphaned assistant turns at the window boundary.
        start = 0
        while start < len(messages) and messages[start].get("role") != "user":
            start += 1
        messages = messages[start:]

        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "user":
                api_role, text = "user", str(message.get("content", ""))
            elif role == "assistant":
                api_role, text = "model", assistant_history_text(message)
            else:
                continue
            text = text.strip()
            if not text:
                continue

            if contents and contents[-1]["role"] == api_role:
                contents[-1]["parts"][0]["text"] += "\n\n" + text
            else:
                contents.append({"role": api_role, "parts": [{"text": text}]})

        return contents

    # ------------------------------------------------------------------
    # System prompt + custom instructions
    # ------------------------------------------------------------------

    def build_system_prompt(
        self,
        budget: str = DEFAULT_BUDGET,
        language: str = DEFAULT_LANGUAGE,
        trip_days: int = DEFAULT_TRIP_DAYS,
        *,
        show_food_spots: bool = False,
    ) -> str:
        """Combine the base persona, custom instructions, and JSON response rules."""
        if budget not in BUDGET_OPTIONS:
            raise ValueError(f"Budget must be one of {BUDGET_OPTIONS}")
        if language not in LANGUAGE_OPTIONS:
            raise ValueError(f"Language must be one of {LANGUAGE_OPTIONS}")
        try:
            days = int(trip_days)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Trip days must be one of {TRIP_DAY_OPTIONS}") from exc
        if days not in TRIP_DAY_OPTIONS:
            raise ValueError(f"Trip days must be one of {TRIP_DAY_OPTIONS}")

        entry_word = "entry" if days == 1 else "entries"
        if show_food_spots:
            food_mode = (
                "ON — ALWAYS fill `food_spots` with 3–4 spots in every reply, even for a "
                "greeting or a question with no place. If no place is mentioned, use "
                "Madurai or the most recent destination in the conversation."
            )
        else:
            food_mode = (
                "OFF — always fill `food_spots` with 3–4 spots when the traveller asks "
                "about any place, city, town or destination (even if no tour plan is "
                "needed). Use [] only for greetings or questions with no place context."
            )
        return f"""{self.system_prompt}

You help travellers explore Tamil Nadu: temples, heritage, food, beaches, hill stations, culture and smart travel tips. Be warm, practical and concise.

Traveller's custom instructions (follow these for every reply):
- Budget: {_BUDGET_GUIDANCE[budget]}
- Language: {_LANGUAGE_GUIDANCE[language]}
- Trip length: {days} day(s). When the traveller asks for an itinerary or trip plan, fill `tour_plan` with exactly {days} {entry_word} (one per day).

Response format (strict):
- Return only valid JSON matching the provided schema: {{"reply": string, "tour_plan": [{{"day": integer, "place": string, "timing": string, "cost": string, "food": string}}], "food_spots": [{{"shop_name": string, "famous_food": string, "approx_rating": number, "place": string}}]}}.
- `reply`: your conversational answer in the chosen language. Keep it short (2–5 sentences or a compact list), use plain text or light markdown, and never paste raw JSON inside `reply`.
- `tour_plan`: use [] for ordinary questions. Fill it only when the traveller asks for a trip plan, itinerary or day-by-day schedule. Each entry must give the sequential day number, place/attraction, timing, approximate cost in Indian Rupees (₹), and a local food recommendation. If `tour_plan` is filled, do not repeat every detail in `reply` — give a short friendly intro or summary instead.
- `food_spots`: 3–4 genuinely well-known food shops or restaurants near the place the traveller asked about. For each give `shop_name`, `famous_food` (for example Jigarthanda or Parotta), `approx_rating` as a realistic approximate rating from 1.0 to 5.0 (an estimate, never live data), and `place` (city/town/area for Google Maps). Show Food Spots mode: {food_mode}
- Keep answers focused so the JSON fits within the allowed output tokens. Say prices, ratings and timings are approximate when relevant. Never invent exact live prices, opening hours, ratings or booking availability.
"""

    # ------------------------------------------------------------------
    # Token usage + export
    # ------------------------------------------------------------------

    def active_usage(self) -> TokenUsage:
        """Usage for the active conversation only."""
        return self.active_conversation.usage

    def total_usage(self) -> TokenUsage:
        """Usage across every stored conversation in this session."""
        total = TokenUsage()
        for conversation in self.conversations:
            total = total + conversation.usage
        return total

    def export_active_chat_json(self) -> str:
        """Export the active conversation (no API key) for download/debugging."""
        conversation = self.active_conversation
        payload = {
            "title": conversation.title,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "messages": conversation.messages,
            "usage": conversation.usage_summary().to_dict(),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)
