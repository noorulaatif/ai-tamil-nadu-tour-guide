"""Google Gemini API client for the AI Tamil Nadu Tour Guide.

This module handles:
- Secure API-key loading (Streamlit secrets first, then environment variables)
- Calls to the Google Gemini API through the official ``google-genai`` SDK
- A strict structured response contract (``reply`` + ``tour_plan`` + ``food_spots`` JSON)
- Friendly, typed error handling with bounded retries for transient failures
- Per-message token accounting and estimated cost in Indian Rupees (INR)
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator

try:  # Keep the module importable so the UI can show a friendly setup error.
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types
except ImportError as exc:  # pragma: no cover - exercised only without dependencies
    genai = None  # type: ignore[assignment]
    genai_errors = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]
    _GENAI_IMPORT_ERROR: Exception | None = exc
else:
    _GENAI_IMPORT_ERROR = None

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "gemini-3.1-flash-lite"
DEFAULT_TEMPERATURE = 0.5
DEFAULT_MAX_TOKENS = 700
DEFAULT_TIMEOUT_SECONDS = 45
DEFAULT_MAX_RETRIES = 1  # one retry => up to two attempts for transient errors

MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 1.0
MIN_MAX_TOKENS = 1
MAX_MAX_TOKENS = 8192

# Gemini Flash-Lite standard (paid tier) list prices, used only for estimates.
DEFAULT_INPUT_PRICE_PER_1M_USD = 0.30
DEFAULT_OUTPUT_PRICE_PER_1M_USD = 2.50
DEFAULT_USD_TO_INR = 88.0

# Per-model paid-tier list prices (USD per 1M tokens) so fallback replies are
# costed with the model that actually answered.
MODEL_PRICING_USD_PER_MILLION: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (
        DEFAULT_INPUT_PRICE_PER_1M_USD,
        DEFAULT_OUTPUT_PRICE_PER_1M_USD,
    ),
    "gemini-3.1-flash-lite": (0.25, 1.50),
}

# ---------------------------------------------------------------------------
# User-facing error messages
# ---------------------------------------------------------------------------

MISSING_KEY_MESSAGE = (
    "I can't reach Gemini yet because the API key is missing. Add GEMINI_API_KEY "
    "to your .env file (local) or Streamlit secrets (cloud), then try again."
)
AUTH_ERROR_MESSAGE = (
    "I couldn't sign in to Gemini. Please check that your GEMINI_API_KEY is valid "
    "and active, then try again."
)
RATE_LIMIT_MESSAGE = (
    "Gemini's rate limit or quota has been reached. Please wait a minute and press "
    "Retry — your message is saved."
)
NETWORK_ERROR_MESSAGE = (
    "I couldn't connect to Gemini. Please check your internet connection and try again."
)
TIMEOUT_MESSAGE = "Gemini took too long to reply. Please try again in a moment."
SERVICE_MESSAGE = (
    "Gemini is taking a short break right now. Please try again in a moment."
)
MODEL_NOT_FOUND_MESSAGE = (
    "I couldn't find the configured Gemini model. Please check the GEMINI_MODEL "
    "setting and try again."
)
INVALID_REQUEST_MESSAGE = (
    "Gemini couldn't process that request. Try a shorter message or raise the Max "
    "Tokens slider, then try again."
)
BLOCKED_MESSAGE = (
    "I couldn't answer that one safely. Try asking about destinations, food, culture "
    "or travel tips in Tamil Nadu."
)
STRUCTURED_ERROR_MESSAGE = (
    "The reply didn't come back in the expected tour-plan format. Please try again "
    "— for multi-day plans, try a higher Max Tokens setting."
)
MAX_TOKENS_MESSAGE = (
    "The reply hit the Max Tokens limit before it could finish. Increase the Max "
    "Tokens slider in the sidebar (500+ works well for multi-day plans) and try again."
)
GENERIC_ERROR_MESSAGE = (
    "Something went wrong while talking to Gemini. Please try again in a moment."
)

# ---------------------------------------------------------------------------
# Typed, user-safe exceptions
# ---------------------------------------------------------------------------


class TourGuideError(Exception):
    """Base class for errors that carry a friendly, user-safe message."""

    def __init__(self, message: str, *, debug_detail: str = "") -> None:
        super().__init__(message)
        self.debug_detail = debug_detail


class MissingAPIKeyError(TourGuideError):
    """Raised when no Gemini API key can be found."""


class AuthenticationError(TourGuideError):
    """Raised when Gemini rejects the API key or permissions."""


class InvalidRequestError(TourGuideError):
    """Raised for invalid input, unsupported models, or malformed requests."""


class StructuredResponseError(TourGuideError):
    """Raised when Gemini's reply cannot be parsed as the expected tour JSON."""


class ContentBlockedError(TourGuideError):
    """Raised when the prompt or response is blocked by safety filters."""


class TransientTourGuideError(TourGuideError):
    """Base class for temporary failures that are safe to retry."""


class RateLimitError(TransientTourGuideError):
    """Raised on HTTP 429 / quota exhaustion."""


class ServiceUnavailableError(TransientTourGuideError):
    """Raised on HTTP 5xx / temporary Gemini outages."""


class NetworkError(TransientTourGuideError):
    """Raised on connection failures and timeouts."""


# ---------------------------------------------------------------------------
# Structured response schema
# ---------------------------------------------------------------------------


class TourPlanDay(BaseModel):
    """One day of a structured Tamil Nadu tour plan."""

    day: int = Field(description="Day number of the trip, starting at 1.")
    place: str = Field(description="Destination, attraction, or experience for this day.")
    timing: str = Field(
        description="Suggested time slot or best time to visit, for example '6:00 AM - 10:00 AM'."
    )
    cost: str = Field(
        description="Approximate cost in Indian Rupees, for example '₹1,200 including travel and stay'."
    )
    food: str = Field(description="Local Tamil Nadu food or restaurant suggestion for this day.")


class FoodSpot(BaseModel):
    """One recommended food spot near the destination the traveller asked about."""

    shop_name: str = Field(
        description="Name of a real, well-known food shop or restaurant near the place."
    )
    famous_food: str = Field(
        description="The dish or dishes the shop is famous for, for example 'Jigarthanda' or 'Parotta'."
    )
    approx_rating: float = Field(
        ge=1.0,
        le=5.0,
        description=(
            "Approximate Google-style rating from 1.0 to 5.0, for example 4.5. "
            "This is an estimate, not live data."
        ),
    )
    place: str = Field(
        description=(
            "City, town, or area where the shop is located, for example 'Madurai'. "
            "Used to build the Google Maps review search link."
        ),
    )

    @field_validator("approx_rating", mode="before")
    @classmethod
    def _normalise_rating(cls, value: Any) -> Any:
        """Accept ratings like 4.5, '4.5', or '⭐ 4.5' and keep them in 1.0-5.0."""
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            match = re.search(r"\d+(?:\.\d+)?", value)
            if match is None:
                return value
            value = match.group()
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return value
        if not math.isfinite(numeric):
            return value
        return round(max(1.0, min(5.0, numeric)), 1)


class GuideResponse(BaseModel):
    """Strict JSON shape returned by Gemini for every chat turn."""

    reply: str = Field(
        description=(
            "Friendly conversational answer in the traveller's chosen language. "
            "Plain text or light markdown, never raw JSON."
        )
    )
    tour_plan: list[TourPlanDay] = Field(
        description=(
            "Day-by-day itinerary when the traveller asks for a trip plan. "
            "Use an empty list for ordinary questions."
        )
    )
    food_spots: list[FoodSpot] = Field(
        description=(
            "Top 3-4 food spots near the place the traveller asks about. "
            "Always fill this when Show Food Spots mode is ON. "
            "Use an empty list for greetings with no place context."
        )
    )

    @field_validator("food_spots", mode="before")
    @classmethod
    def _none_food_spots_to_empty(cls, value: Any) -> Any:
        return [] if value is None else value


@dataclass
class GuideResult:
    """Validated result returned to the Streamlit app."""

    reply: str
    tour_plan: list[dict[str, Any]]
    usage: "TokenUsage"
    model: str
    food_spots: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pricing and token accounting
# ---------------------------------------------------------------------------


def _env_float(name: str, default: float, *, allow_zero: bool = True) -> float:
    """Read a non-negative float from the environment with a safe fallback."""
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    if value < 0 or (not allow_zero and value == 0):
        return default
    return value


def _default_rates_for_model(model: str | None) -> tuple[float, float]:
    """Return ``(input, output)`` USD-per-1M rates for a Gemini model name."""
    if not model:
        return DEFAULT_INPUT_PRICE_PER_1M_USD, DEFAULT_OUTPUT_PRICE_PER_1M_USD
    name = str(model).strip().lower()
    if name.startswith("models/"):
        name = name[len("models/") :]
    if name in MODEL_PRICING_USD_PER_MILLION:
        return MODEL_PRICING_USD_PER_MILLION[name]
    # Handle dated/preview suffixes such as "gemini-3.1-flash-lite-preview".
    for known_model in sorted(
        MODEL_PRICING_USD_PER_MILLION, key=len, reverse=True
    ):
        if name.startswith(known_model):
            return MODEL_PRICING_USD_PER_MILLION[known_model]
    return DEFAULT_INPUT_PRICE_PER_1M_USD, DEFAULT_OUTPUT_PRICE_PER_1M_USD


@dataclass(frozen=True)
class Pricing:
    """Token prices used for cost estimates (USD per 1M tokens, INR per USD)."""

    input_usd_per_million: float = DEFAULT_INPUT_PRICE_PER_1M_USD
    output_usd_per_million: float = DEFAULT_OUTPUT_PRICE_PER_1M_USD
    usd_to_inr: float = DEFAULT_USD_TO_INR

    @classmethod
    def for_model(cls, model: str | None = None) -> "Pricing":
        """Return list-price defaults for ``model`` with environment overrides.

        Unknown models use the default Gemini 3.5 Flash-Lite rates. Setting
        ``GEMINI_INPUT_PRICE_PER_1M_USD`` / ``GEMINI_OUTPUT_PRICE_PER_1M_USD``
        overrides the per-model defaults for every model.
        """
        load_dotenv()
        default_input, default_output = _default_rates_for_model(model)
        return cls(
            input_usd_per_million=_env_float(
                "GEMINI_INPUT_PRICE_PER_1M_USD", default_input
            ),
            output_usd_per_million=_env_float(
                "GEMINI_OUTPUT_PRICE_PER_1M_USD", default_output
            ),
            usd_to_inr=_env_float("USD_TO_INR", DEFAULT_USD_TO_INR, allow_zero=False),
        )

    @classmethod
    def from_env(cls) -> "Pricing":
        """Backward-compatible alias for the default model's pricing."""
        return cls.for_model()


@dataclass
class TokenUsage:
    """Token counts and estimated cost for one call or a whole session."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    input_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    cost_inr: float = 0.0
    estimated: bool = False

    @property
    def cost_usd(self) -> float:
        return self.input_cost_usd + self.output_cost_usd

    @classmethod
    def from_token_counts(
        cls,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        estimated: bool = False,
        pricing: Pricing | None = None,
    ) -> "TokenUsage":
        """Build a usage record and calculate input/output costs."""
        prompt = max(0, int(prompt_tokens or 0))
        completion = max(0, int(completion_tokens or 0))
        rates = pricing or Pricing.from_env()
        input_cost_usd = prompt / 1_000_000 * rates.input_usd_per_million
        output_cost_usd = completion / 1_000_000 * rates.output_usd_per_million
        cost_usd = input_cost_usd + output_cost_usd
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            input_cost_usd=input_cost_usd,
            output_cost_usd=output_cost_usd,
            cost_inr=cost_usd * rates.usd_to_inr,
            estimated=bool(estimated),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "input_cost_usd": self.input_cost_usd,
            "output_cost_usd": self.output_cost_usd,
            "cost_inr": self.cost_inr,
            "estimated": self.estimated,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "TokenUsage":
        if not data:
            return cls()

        def _int(key: str) -> int:
            try:
                return max(0, int(data.get(key, 0) or 0))
            except (TypeError, ValueError):
                return 0

        def _float(key: str) -> float:
            try:
                value = float(data.get(key, 0.0) or 0.0)
            except (TypeError, ValueError):
                return 0.0
            return value if math.isfinite(value) and value >= 0 else 0.0

        prompt = _int("prompt_tokens")
        completion = _int("completion_tokens")
        total = _int("total_tokens") or (prompt + completion)
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            input_cost_usd=_float("input_cost_usd"),
            output_cost_usd=_float("output_cost_usd"),
            cost_inr=_float("cost_inr"),
            estimated=bool(data.get("estimated", False)),
        )

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            input_cost_usd=self.input_cost_usd + other.input_cost_usd,
            output_cost_usd=self.output_cost_usd + other.output_cost_usd,
            cost_inr=self.cost_inr + other.cost_inr,
            estimated=self.estimated or other.estimated,
        )


def estimate_tokens(text: str) -> int:
    """Rough local token estimate used only when Gemini omits usage metadata.

    English text averages ~4 characters per token. Tamil and other non-ASCII
    scripts usually need more tokens per character, so they use a denser ratio.
    """
    if not text:
        return 0
    ascii_chars = sum(1 for char in text if ord(char) < 128)
    other_chars = len(text) - ascii_chars
    return max(1, math.ceil(ascii_chars / 4 + other_chars / 1.5))


def _as_nonnegative_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


# ---------------------------------------------------------------------------
# API key and model configuration
# ---------------------------------------------------------------------------


def resolve_api_key() -> str | None:
    """Return the Gemini API key, never hard-coded.

    Priority:
    1. ``st.secrets["GEMINI_API_KEY"]`` for Streamlit Community Cloud.
    2. ``GEMINI_API_KEY`` from the environment (loaded from ``.env`` locally).
    """
    load_dotenv()

    try:
        import streamlit as st

        secret_value = st.secrets["GEMINI_API_KEY"]
        if secret_value and str(secret_value).strip():
            return str(secret_value).strip()
    except Exception:
        # No secrets.toml (normal in local/CLI use) or key not present.
        pass

    env_value = os.getenv("GEMINI_API_KEY")
    if env_value and env_value.strip():
        return env_value.strip()
    return None


def resolve_model_name(model: str | None = None) -> str:
    """Return the selected Gemini model, configurable through GEMINI_MODEL."""
    load_dotenv()
    chosen = (model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    return chosen or DEFAULT_MODEL


def resolve_fallback_model(
    primary_model: str | None = None,
    fallback_model: str | None = None,
) -> str | None:
    """Return the model to try when the primary model is overloaded.

    Defaults to ``gemini-3.1-flash-lite``. Configure with
    ``GEMINI_FALLBACK_MODEL``; set it to an empty value or ``none`` to disable
    fallback. Returns ``None`` when no distinct fallback is configured.
    """
    load_dotenv()
    primary = (primary_model or resolve_model_name()).strip()
    if fallback_model is None:
        env_value = os.getenv("GEMINI_FALLBACK_MODEL")
        chosen = DEFAULT_FALLBACK_MODEL if env_value is None else env_value.strip()
    else:
        chosen = str(fallback_model).strip()
    if not chosen or chosen.lower() in ("none", "off", "disabled"):
        return None
    if chosen == primary:
        return None
    return chosen


# ---------------------------------------------------------------------------
# Response parsing and usage extraction
# ---------------------------------------------------------------------------


def _parse_guide_payload(
    raw_text: str | None,
    *,
    max_plan_days: int | None = None,
    max_food_spots: int | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate Gemini's JSON into ``(reply, tour_plan, food_spots)``."""
    if raw_text is None or not str(raw_text).strip():
        raise StructuredResponseError(
            STRUCTURED_ERROR_MESSAGE, debug_detail="Gemini returned an empty response."
        )

    cleaned = str(raw_text).strip()
    # Defensive: strip markdown fences even though response_mime_type is JSON.
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        payload = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError) as exc:
        raise StructuredResponseError(
            STRUCTURED_ERROR_MESSAGE,
            debug_detail=f"JSON decode error: {exc}",
        ) from exc

    if not isinstance(payload, dict):
        raise StructuredResponseError(
            STRUCTURED_ERROR_MESSAGE,
            debug_detail=f"Expected a JSON object, got {type(payload).__name__}.",
        )

    # Backward compatibility: older payloads did not include `food_spots`.
    if "food_spots" not in payload or payload.get("food_spots") is None:
        payload = {**payload, "food_spots": []}

    try:
        parsed = GuideResponse.model_validate(payload)
    except ValidationError as exc:
        raise StructuredResponseError(
            STRUCTURED_ERROR_MESSAGE,
            debug_detail=f"Schema validation failed: {exc}",
        ) from exc

    reply = parsed.reply.strip()
    if not reply:
        raise StructuredResponseError(
            STRUCTURED_ERROR_MESSAGE, debug_detail="The 'reply' field was empty."
        )

    raw_plan: Sequence[TourPlanDay] = parsed.tour_plan
    if max_plan_days is not None:
        raw_plan = raw_plan[: max(0, int(max_plan_days))]

    plan: list[dict[str, Any]] = []
    for index, item in enumerate(raw_plan, start=1):
        plan.append(
            {
                "day": index,
                "place": item.place.strip() or "Tamil Nadu",
                "timing": item.timing.strip() or "Flexible",
                "cost": item.cost.strip() or "Cost not specified",
                "food": item.food.strip() or "Local Tamil Nadu food",
            }
        )

    spot_limit = None if max_food_spots is None else max(0, int(max_food_spots))
    food_spots: list[dict[str, Any]] = []
    for item in parsed.food_spots:
        if spot_limit is not None and len(food_spots) >= spot_limit:
            break
        shop_name = item.shop_name.strip()
        if not shop_name:
            continue
        food_spots.append(
            {
                "shop_name": shop_name,
                "famous_food": item.famous_food.strip() or "Local Tamil Nadu food",
                "approx_rating": round(float(item.approx_rating), 1),
                "place": item.place.strip() or "Tamil Nadu",
            }
        )

    return reply, plan, food_spots


def parse_guide_response(
    raw_text: str | None, *, max_plan_days: int | None = None
) -> tuple[str, list[dict[str, Any]]]:
    """Validate and normalise Gemini's JSON into ``(reply, tour_plan)``.

    Every plan entry always has exactly these keys:
    ``day``, ``place``, ``timing``, ``cost``, ``food``.

    Raises:
        StructuredResponseError: if the payload is missing, invalid, or not
            shaped like :class:`GuideResponse`.
    """
    reply, plan, _ = _parse_guide_payload(raw_text, max_plan_days=max_plan_days)
    return reply, plan


def parse_guide_response_full(
    raw_text: str | None,
    *,
    max_plan_days: int | None = None,
    max_food_spots: int | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate Gemini's JSON and return ``(reply, tour_plan, food_spots)``.

    Each food spot has exactly these keys:
    ``shop_name``, ``famous_food``, ``approx_rating``, ``place``.
    """
    return _parse_guide_payload(
        raw_text,
        max_plan_days=max_plan_days,
        max_food_spots=max_food_spots,
    )


def _finish_reason_text(finish_reason: Any) -> str:
    if finish_reason is None:
        return ""
    name = getattr(finish_reason, "name", None)
    if isinstance(name, str) and name:
        return name.upper()
    return str(finish_reason).upper().rsplit(".", 1)[-1]


def _contents_to_text(contents: Sequence[Mapping[str, Any]]) -> str:
    chunks: list[str] = []
    for message in contents:
        for part in message.get("parts", []):
            if isinstance(part, Mapping) and part.get("text") is not None:
                chunks.append(str(part["text"]))
    return "\n".join(chunks)


def _extract_usage(
    response: Any,
    *,
    contents: Sequence[Mapping[str, Any]],
    system_prompt: str,
    response_text: str,
    pricing: Pricing | None = None,
) -> TokenUsage:
    """Read Gemini's usage metadata, falling back to local estimates if absent."""
    metadata = getattr(response, "usage_metadata", None)
    prompt_tokens = _as_nonnegative_int(getattr(metadata, "prompt_token_count", None))
    candidates_tokens = _as_nonnegative_int(
        getattr(metadata, "candidates_token_count", None)
    )
    thoughts_tokens = (
        _as_nonnegative_int(getattr(metadata, "thoughts_token_count", None)) or 0
    )
    total_tokens = _as_nonnegative_int(getattr(metadata, "total_token_count", None))

    estimated = False
    if prompt_tokens is None:
        prompt_tokens = estimate_tokens(system_prompt + "\n" + _contents_to_text(contents))
        estimated = True
    if candidates_tokens is None:
        if total_tokens is not None and total_tokens >= prompt_tokens + thoughts_tokens:
            candidates_tokens = total_tokens - prompt_tokens - thoughts_tokens
        else:
            candidates_tokens = estimate_tokens(response_text)
            estimated = True

    # Thinking tokens are billed as output tokens when a model uses them.
    completion_tokens = candidates_tokens + thoughts_tokens
    return TokenUsage.from_token_counts(
        prompt_tokens,
        completion_tokens,
        estimated=estimated,
        pricing=pricing,
    )


def _process_response(
    response: Any,
    *,
    model: str,
    max_plan_days: int | None,
    max_food_spots: int | None = None,
    contents: Sequence[Mapping[str, Any]],
    system_prompt: str,
) -> GuideResult:
    prompt_feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(prompt_feedback, "block_reason", None)
    if block_reason:
        raise ContentBlockedError(
            BLOCKED_MESSAGE, debug_detail=f"prompt_feedback.block_reason={block_reason}"
        )

    candidates = getattr(response, "candidates", None) or []
    finish_reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    finish_text = _finish_reason_text(finish_reason)

    if "MAX_TOKENS" in finish_text:
        raise StructuredResponseError(
            MAX_TOKENS_MESSAGE, debug_detail=f"finish_reason={finish_text}"
        )
    if any(
        tag in finish_text
        for tag in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII")
    ):
        raise ContentBlockedError(
            BLOCKED_MESSAGE, debug_detail=f"finish_reason={finish_text}"
        )

    try:
        raw_text = getattr(response, "text", None)
    except Exception as exc:
        raise StructuredResponseError(
            STRUCTURED_ERROR_MESSAGE, debug_detail=f"response.text failed: {exc}"
        ) from exc

    reply, plan, food_spots = parse_guide_response_full(
        raw_text,
        max_plan_days=max_plan_days,
        max_food_spots=max_food_spots,
    )
    usage = _extract_usage(
        response,
        contents=contents,
        system_prompt=system_prompt,
        response_text=str(raw_text or ""),
        pricing=Pricing.for_model(model),
    )
    return GuideResult(
        reply=reply,
        tour_plan=plan,
        food_spots=food_spots,
        usage=usage,
        model=model,
    )


# ---------------------------------------------------------------------------
# Error mapping and request preparation
# ---------------------------------------------------------------------------


def _error_detail(exc: Exception) -> str:
    details = getattr(exc, "details", None)
    detail_text = ""
    if details is not None:
        try:
            detail_text = json.dumps(details, ensure_ascii=False, default=str)
        except Exception:
            detail_text = str(details)
    return f"{type(exc).__name__}: {exc} {detail_text}".strip()


def _map_exception(exc: Exception) -> TourGuideError:
    """Translate SDK/network exceptions into friendly, typed errors."""
    if isinstance(exc, TourGuideError):
        return exc

    debug = _error_detail(exc)
    code = _as_nonnegative_int(getattr(exc, "code", None))
    if code == 0:
        code = None
    status = str(getattr(exc, "status", "") or "").upper()
    haystack = f"{status} {debug}".upper()

    if any(
        marker in haystack
        for marker in ("API_KEY_INVALID", "API KEY NOT VALID", "API_KEY_EXPIRED")
    ):
        return AuthenticationError(AUTH_ERROR_MESSAGE, debug_detail=debug)

    if code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
        return AuthenticationError(AUTH_ERROR_MESSAGE, debug_detail=debug)

    if code == 404 or status == "NOT_FOUND":
        if "MODEL" in haystack or code == 404:
            return InvalidRequestError(MODEL_NOT_FOUND_MESSAGE, debug_detail=debug)

    if (
        code == 429
        or status == "RESOURCE_EXHAUSTED"
        or "RATE LIMIT" in haystack
        or "QUOTA EXCEEDED" in haystack
    ):
        return RateLimitError(RATE_LIMIT_MESSAGE, debug_detail=debug)

    if code == 400 or status in ("INVALID_ARGUMENT", "FAILED_PRECONDITION"):
        return InvalidRequestError(INVALID_REQUEST_MESSAGE, debug_detail=debug)

    if (
        code in (408, 504)
        or status == "DEADLINE_EXCEEDED"
        or "TIMEOUT" in haystack
        or "TIMED OUT" in haystack
    ):
        return NetworkError(TIMEOUT_MESSAGE, debug_detail=debug)

    if code is not None and code >= 500 or status in ("INTERNAL", "UNAVAILABLE", "BAD_GATEWAY"):
        return ServiceUnavailableError(SERVICE_MESSAGE, debug_detail=debug)

    exception_name = type(exc).__name__.lower()
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)) or any(
        token in exception_name
        for token in (
            "timeout",
            "connect",
            "network",
            "ssl",
            "dns",
            "proxy",
            "protocol",
        )
    ):
        if "timeout" in exception_name or isinstance(exc, TimeoutError):
            return NetworkError(TIMEOUT_MESSAGE, debug_detail=debug)
        return NetworkError(NETWORK_ERROR_MESSAGE, debug_detail=debug)

    return TourGuideError(GENERIC_ERROR_MESSAGE, debug_detail=debug)


def _normalise_contents(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Validate/normalise history into Gemini ``contents``.

    Accepts ChatManager's ``{"role": "user"|"model", "parts": [{"text": ...}]}``
    format and merges consecutive same-role turns so the history alternates
    cleanly between ``user`` and ``model``.
    """
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise InvalidRequestError(
            INVALID_REQUEST_MESSAGE, debug_detail="messages must be a sequence."
        )

    normalised: list[dict[str, Any]] = []
    for item in messages:
        if not isinstance(item, Mapping):
            raise InvalidRequestError(
                INVALID_REQUEST_MESSAGE, debug_detail="Each message must be a mapping."
            )
        role = item.get("role")
        if role == "assistant":
            role = "model"
        if role not in ("user", "model"):
            raise InvalidRequestError(
                INVALID_REQUEST_MESSAGE,
                debug_detail=f"Unsupported message role: {role!r}",
            )

        chunks: list[str] = []
        parts = item.get("parts")
        if isinstance(parts, Sequence) and not isinstance(parts, (str, bytes)):
            for part in parts:
                if isinstance(part, Mapping) and part.get("text") is not None:
                    chunks.append(str(part["text"]))
        elif item.get("content") is not None:
            chunks.append(str(item["content"]))
        elif item.get("text") is not None:
            chunks.append(str(item["text"]))

        text = "\n".join(chunks).strip()
        if not text:
            continue
        if normalised and normalised[-1]["role"] == role:
            normalised[-1]["parts"][0]["text"] += "\n\n" + text
        else:
            normalised.append({"role": role, "parts": [{"text": text}]})

    # Drop orphaned model turns at the start so history begins with the user.
    while normalised and normalised[0]["role"] != "user":
        normalised.pop(0)

    if not normalised:
        raise InvalidRequestError(
            INVALID_REQUEST_MESSAGE,
            debug_detail="No usable user message was supplied.",
        )
    return normalised


def _build_config(
    *,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    model: str,
) -> Any:
    if genai_types is None:
        raise InvalidRequestError(
            "The Google Gen AI SDK is not installed. Run: pip install -r requirements.txt",
            debug_detail=str(_GENAI_IMPORT_ERROR),
        )

    options: dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": temperature,
        "max_output_tokens": max_tokens,
        "response_mime_type": "application/json",
        "response_schema": GuideResponse,
    }

    # Gemini models think by default, and thinking tokens count against
    # max_output_tokens. Flash-Lite already defaults to minimal thinking; set it
    # explicitly so the 100-1000 token budget is spent on the JSON answer.
    # Legacy 2.5 Flash uses the older numeric thinking_budget option.
    if "3.5-flash-lite" in model.lower() or "3.6-flash-lite" in model.lower():
        options["thinking_config"] = genai_types.ThinkingConfig(
            thinking_level=genai_types.ThinkingLevel.MINIMAL
        )
    elif "2.5-flash" in model.lower():
        options["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=0)

    return genai_types.GenerateContentConfig(**options)


def _create_sdk_client(api_key: str) -> Any:
    if genai is None or genai_types is None:
        raise InvalidRequestError(
            "The Google Gen AI SDK is not installed. Run: pip install -r requirements.txt",
            debug_detail=str(_GENAI_IMPORT_ERROR),
        )
    # Disable the SDK's hidden retries (default: 5 attempts with long waits) so
    # this module controls retry count, delay, and user-visible error messages.
    http_options = genai_types.HttpOptions(
        timeout=DEFAULT_TIMEOUT_SECONDS * 1000,
        retry_options=genai_types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(api_key=api_key, http_options=http_options)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_tour_guide(
    messages: Sequence[Mapping[str, Any]],
    system_prompt: str,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    *,
    max_plan_days: int | None = None,
    max_food_spots: int | None = None,
    api_key: str | None = None,
    model: str | None = None,
    fallback_model: str | None = None,
    client: Any | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> GuideResult:
    """Ask Gemini for a structured tour-guide reply.

    Args:
        messages: Conversation history from ``ChatManager.get_api_contents()``.
            Must contain at least one user turn and end with a user turn.
        system_prompt: Base persona + custom instructions + JSON rules.
        temperature: Creativity from 0.0 (focused) to 1.0 (creative).
        max_tokens: Maximum output tokens for the JSON response.
        max_plan_days: Trim ``tour_plan`` to this many days (the sidebar's
            Trip Days preference).
        max_food_spots: Optional cap on the number of ``food_spots`` returned.
        api_key: Optional explicit key (mainly for tests).
        model: Optional explicit model name.
        fallback_model: Optional fallback model tried when the primary model
            returns HTTP 503/overloaded. Defaults to ``gemini-3.1-flash-lite``;
            pass an empty string to disable fallback.
        client: Optional pre-built SDK client (dependency injection for tests).
        max_retries: Retries for transient failures (rate limit/5xx/network).
        sleep_fn: Injectable sleep function for tests.

    Returns:
        GuideResult with validated ``reply``, ``tour_plan``, ``usage``, ``model``.

    Raises:
        TourGuideError subclasses with friendly messages. Configuration calls
        with invalid numeric parameters raise ``ValueError``.
    """
    try:
        temp = float(temperature)
    except (TypeError, ValueError) as exc:
        raise ValueError("temperature must be a number between 0.0 and 1.0") from exc
    if not MIN_TEMPERATURE <= temp <= MAX_TEMPERATURE:
        raise ValueError("temperature must be between 0.0 and 1.0")

    try:
        token_limit = int(max_tokens)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_tokens must be an integer") from exc
    if not MIN_MAX_TOKENS <= token_limit <= MAX_MAX_TOKENS:
        raise ValueError(f"max_tokens must be between {MIN_MAX_TOKENS} and {MAX_MAX_TOKENS}")

    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise InvalidRequestError(
            INVALID_REQUEST_MESSAGE, debug_detail="system_prompt is empty."
        )

    contents = _normalise_contents(messages)
    if contents[-1]["role"] != "user":
        raise InvalidRequestError(
            INVALID_REQUEST_MESSAGE,
            debug_detail="Conversation history must end with a user message.",
        )

    active_model = resolve_model_name(model)
    fallback_name = resolve_fallback_model(active_model, fallback_model)
    model_chain = [active_model]
    if fallback_name:
        model_chain.append(fallback_name)

    if client is None:
        key = (api_key if api_key is not None else resolve_api_key()) or ""
        key = key.strip()
        if not key:
            raise MissingAPIKeyError(MISSING_KEY_MESSAGE)
        try:
            sdk_client = _create_sdk_client(key)
        except TourGuideError:
            raise
        except Exception as exc:
            raise TourGuideError(
                GENERIC_ERROR_MESSAGE, debug_detail=_error_detail(exc)
            ) from exc
    else:
        sdk_client = client

    attempts = max(0, int(max_retries)) + 1
    for model_index, candidate_model in enumerate(model_chain):
        is_last_model = model_index == len(model_chain) - 1
        config = _build_config(
            system_prompt=system_prompt,
            temperature=temp,
            max_tokens=token_limit,
            model=candidate_model,
        )
        for attempt in range(attempts):
            try:
                response = sdk_client.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=config,
                )
                return _process_response(
                    response,
                    model=candidate_model,
                    max_plan_days=max_plan_days,
                    max_food_spots=max_food_spots,
                    contents=contents,
                    system_prompt=system_prompt,
                )
            except TourGuideError:
                # Includes structured-output, safety, and max-token errors:
                # these are not fixed by blindly retrying the same request.
                raise
            except Exception as exc:
                mapped = _map_exception(exc)
                logger.warning(
                    "Gemini request failed (model %s, attempt %s/%s): %s",
                    candidate_model,
                    attempt + 1,
                    attempts,
                    mapped.debug_detail or exc,
                )
                if isinstance(mapped, TransientTourGuideError) and attempt < attempts - 1:
                    sleep_fn(1.0 * (2**attempt))
                    continue
                if not is_last_model and isinstance(mapped, ServiceUnavailableError):
                    logger.info(
                        "Gemini model %s unavailable; falling back to %s",
                        candidate_model,
                        model_chain[model_index + 1],
                    )
                    break
                raise mapped from exc

    # Unreachable, kept for type checkers.
    raise TourGuideError(GENERIC_ERROR_MESSAGE)
