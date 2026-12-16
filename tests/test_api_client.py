"""Unit tests for the Gemini API client.

These tests never call the real Gemini API. They use small fake SDK clients so
we can verify request preparation, structured parsing, usage accounting,
retry behaviour, and user-safe error messages offline.
"""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from api_client import (
    AUTH_ERROR_MESSAGE,
    MISSING_KEY_MESSAGE,
    MODEL_NOT_FOUND_MESSAGE,
    RATE_LIMIT_MESSAGE,
    SERVICE_MESSAGE,
    TIMEOUT_MESSAGE,
    AuthenticationError,
    ContentBlockedError,
    GuideResult,
    InvalidRequestError,
    MissingAPIKeyError,
    NetworkError,
    Pricing,
    RateLimitError,
    ServiceUnavailableError,
    StructuredResponseError,
    TokenUsage,
    estimate_tokens,
    generate_tour_guide,
    parse_guide_response,
    parse_guide_response_full,
    resolve_api_key,
    resolve_fallback_model,
    resolve_model_name,
)

VALID_REPLY = {
    "reply": "Vanakkam! Here is a simple Madurai plan.",
    "tour_plan": [
        {
            "day": 1,
            "place": "Meenakshi Amman Temple",
            "timing": "6:00 AM - 10:00 AM",
            "cost": "₹500",
            "food": "Kari dosa and jigarthanda",
        },
        {
            "day": 2,
            "place": "Thirumalai Nayakkar Mahal",
            "timing": "9:00 AM - 12:00 PM",
            "cost": "₹400",
            "food": "Parotta and salna",
        },
    ],
    "food_spots": [
        {
            "shop_name": "Murugan Idli Shop",
            "famous_food": "Idli and Jigarthanda",
            "approx_rating": 4.5,
            "place": "Madurai",
        },
        {
            "shop_name": "Konar Mess",
            "famous_food": "Kari Dosa",
            "approx_rating": 4.3,
            "place": "Madurai",
        },
    ],
}
VALID_JSON = json.dumps(VALID_REPLY)


def make_response(
    text: str | None = VALID_JSON,
    *,
    prompt_tokens: int | None = 800,
    candidates_tokens: int | None = 200,
    thoughts_tokens: int | None = 0,
    total_tokens: int | None = None,
    finish_reason: str | None = None,
    block_reason: str | None = None,
    with_usage: bool = True,
) -> SimpleNamespace:
    """Build an object shaped like a google-genai GenerateContentResponse."""
    metadata = None
    if with_usage:
        metadata = SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=candidates_tokens,
            thoughts_token_count=thoughts_tokens,
            total_token_count=total_tokens,
        )
    candidates = [SimpleNamespace(finish_reason=finish_reason)]
    return SimpleNamespace(
        text=text,
        usage_metadata=metadata,
        candidates=candidates,
        prompt_feedback=SimpleNamespace(block_reason=block_reason),
    )


class FakeModelsAPI:
    def __init__(self, results: list[object]) -> None:
        self.results = list(results)
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class FakeClient:
    def __init__(self, *results: object) -> None:
        self.models = FakeModelsAPI(list(results))


class FakeAPIError(Exception):
    """Mimics google.genai.errors.APIError's useful attributes."""

    def __init__(self, message: str, *, code: int, status: str) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.details = {"message": message}


class ParseGuideResponseTest(unittest.TestCase):
    def test_valid_payload_matches_exact_contract(self) -> None:
        reply, plan = parse_guide_response(VALID_JSON)
        self.assertEqual(reply, VALID_REPLY["reply"])
        self.assertEqual(len(plan), 2)
        for index, item in enumerate(plan, start=1):
            self.assertEqual(list(item.keys()), ["day", "place", "timing", "cost", "food"])
            self.assertEqual(item["day"], index)
        self.assertEqual(plan[0]["place"], "Meenakshi Amman Temple")

    def test_markdown_fences_are_tolerated(self) -> None:
        fenced = f"```json\n{VALID_JSON}\n```"
        reply, plan = parse_guide_response(fenced)
        self.assertEqual(reply, VALID_REPLY["reply"])
        self.assertEqual(len(plan), 2)

    def test_plan_is_trimmed_and_days_renumbered(self) -> None:
        payload = {
            "reply": "Two days only.",
            "tour_plan": [
                {"day": 9, "place": "A", "timing": "", "cost": "", "food": ""},
                {"day": 10, "place": "B", "timing": "Morning", "cost": "₹1", "food": "Idli"},
                {"day": 11, "place": "C", "timing": "Evening", "cost": "₹2", "food": "Dosa"},
            ],
        }
        _, plan = parse_guide_response(json.dumps(payload), max_plan_days=2)
        self.assertEqual(len(plan), 2)
        self.assertEqual([item["day"] for item in plan], [1, 2])
        self.assertEqual(plan[0]["place"], "A")
        self.assertEqual(plan[0]["timing"], "Flexible")
        self.assertEqual(plan[0]["cost"], "Cost not specified")
        self.assertEqual(plan[0]["food"], "Local Tamil Nadu food")

    def test_empty_plan_is_allowed_for_ordinary_questions(self) -> None:
        reply, plan = parse_guide_response('{"reply":"Try jigarthanda!", "tour_plan":[]}')
        self.assertEqual(reply, "Try jigarthanda!")
        self.assertEqual(plan, [])

    def test_invalid_payloads_raise_structured_error(self) -> None:
        bad_payloads = [
            None,
            "",
            "   ",
            "not json",
            "[]",
            "{}",  # missing reply + tour_plan
            json.dumps({"reply": "", "tour_plan": []}),  # empty reply
            json.dumps({"reply": "Hi", "tour_plan": [{"day": "x"}]}),  # bad plan item
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(StructuredResponseError):
                    parse_guide_response(payload)


class FoodSpotParsingTest(unittest.TestCase):
    def test_food_spots_follow_exact_contract(self) -> None:
        reply, plan, spots = parse_guide_response_full(VALID_JSON)
        self.assertEqual(reply, VALID_REPLY["reply"])
        self.assertEqual(len(plan), 2)
        self.assertEqual(len(spots), 2)
        for spot in spots:
            self.assertEqual(
                list(spot.keys()),
                ["shop_name", "famous_food", "approx_rating", "place"],
            )
        self.assertEqual(spots[0]["shop_name"], "Murugan Idli Shop")
        self.assertEqual(spots[0]["famous_food"], "Idli and Jigarthanda")
        self.assertEqual(spots[0]["approx_rating"], 4.5)
        self.assertEqual(spots[0]["place"], "Madurai")

    def test_rating_strings_are_normalised_and_clamped(self) -> None:
        payload = {
            "reply": "Try these spots!",
            "tour_plan": [],
            "food_spots": [
                {
                    "shop_name": "A2B Veg Restaurant",
                    "famous_food": "Filter coffee",
                    "approx_rating": "⭐ 4.56",
                    "place": "Kodaikanal",
                },
                {
                    "shop_name": "Hilltop Cafe",
                    "famous_food": "Sandwich",
                    "approx_rating": 7,
                    "place": "Kodaikanal",
                },
                {
                    "shop_name": "Tiny Tea Stall",
                    "famous_food": "Tea",
                    "approx_rating": 0.2,
                    "place": "",
                },
            ],
        }
        _, _, spots = parse_guide_response_full(json.dumps(payload))
        self.assertEqual([spot["approx_rating"] for spot in spots], [4.6, 5.0, 1.0])
        self.assertEqual(spots[2]["place"], "Tamil Nadu")

    def test_old_payload_without_food_spots_still_works(self) -> None:
        payload = {
            "reply": "Old reply",
            "tour_plan": [],
        }
        reply, plan, spots = parse_guide_response_full(json.dumps(payload))
        self.assertEqual(reply, "Old reply")
        self.assertEqual(plan, [])
        self.assertEqual(spots, [])

        null_payload = {
            "reply": "Null spots",
            "tour_plan": [],
            "food_spots": None,
        }
        _, _, null_spots = parse_guide_response_full(json.dumps(null_payload))
        self.assertEqual(null_spots, [])

    def test_blank_shop_names_are_skipped_and_spots_can_be_trimmed(self) -> None:
        payload = {
            "reply": "Eat well!",
            "tour_plan": [],
            "food_spots": [
                {
                    "shop_name": "  ",
                    "famous_food": "Dosa",
                    "approx_rating": 4.0,
                    "place": "Madurai",
                },
                {
                    "shop_name": "Shop One",
                    "famous_food": "",
                    "approx_rating": 4.2,
                    "place": "Madurai",
                },
                {
                    "shop_name": "Shop Two",
                    "famous_food": "Parotta",
                    "approx_rating": 4.1,
                    "place": "Madurai",
                },
            ],
        }
        _, _, spots = parse_guide_response_full(json.dumps(payload), max_food_spots=1)
        self.assertEqual(len(spots), 1)
        self.assertEqual(spots[0]["shop_name"], "Shop One")
        self.assertEqual(spots[0]["famous_food"], "Local Tamil Nadu food")


class UsageAndPricingTest(unittest.TestCase):
    def test_token_usage_cost_math(self) -> None:
        usage = TokenUsage.from_token_counts(
            1_000_000,
            1_000_000,
            pricing=Pricing(
                input_usd_per_million=0.30,
                output_usd_per_million=2.50,
                usd_to_inr=88.0,
            ),
        )
        self.assertEqual(usage.total_tokens, 2_000_000)
        self.assertAlmostEqual(usage.input_cost_usd, 0.30)
        self.assertAlmostEqual(usage.output_cost_usd, 2.50)
        self.assertAlmostEqual(usage.cost_usd, 2.80)
        self.assertAlmostEqual(usage.cost_inr, 246.40)
        self.assertFalse(usage.estimated)

    def test_usage_dict_round_trip_and_addition(self) -> None:
        first = TokenUsage.from_token_counts(100, 20, pricing=Pricing())
        second = TokenUsage.from_token_counts(50, 10, pricing=Pricing())
        restored = TokenUsage.from_dict(first.to_dict())
        self.assertEqual(restored, first)
        total = first + second
        self.assertEqual(total.total_tokens, 180)
        self.assertAlmostEqual(total.cost_inr, first.cost_inr + second.cost_inr)

    def test_usage_from_bad_dict_is_safe(self) -> None:
        usage = TokenUsage.from_dict(
            {
                "prompt_tokens": "oops",
                "completion_tokens": -5,
                "total_tokens": None,
                "input_cost_usd": "nan",
                "cost_inr": -1,
            }
        )
        self.assertEqual(usage.total_tokens, 0)
        self.assertEqual(usage.cost_inr, 0.0)

    def test_pricing_env_overrides_and_invalid_fallback(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GEMINI_INPUT_PRICE_PER_1M_USD": "1.00",
                "GEMINI_OUTPUT_PRICE_PER_1M_USD": "4.00",
                "USD_TO_INR": "85",
            },
        ):
            pricing = Pricing.from_env()
        self.assertEqual(pricing.input_usd_per_million, 1.0)
        self.assertEqual(pricing.output_usd_per_million, 4.0)
        self.assertEqual(pricing.usd_to_inr, 85.0)

        with patch.dict(
            os.environ,
            {
                "GEMINI_INPUT_PRICE_PER_1M_USD": "not-a-number",
                "GEMINI_OUTPUT_PRICE_PER_1M_USD": "-2",
                "USD_TO_INR": "0",
            },
        ):
            pricing = Pricing.from_env()
        self.assertEqual(pricing.input_usd_per_million, 0.30)
        self.assertEqual(pricing.output_usd_per_million, 2.50)
        self.assertEqual(pricing.usd_to_inr, 88.0)

    def test_token_estimation_handles_empty_ascii_and_tamil(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertGreater(estimate_tokens("மதுரை மீனாட்சி கோவில்"), estimate_tokens("Madurai"))

    def test_model_specific_pricing_and_env_overrides(self) -> None:
        with patch("api_client.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            primary = Pricing.for_model("gemini-3.5-flash-lite")
            fallback = Pricing.for_model("gemini-3.1-flash-lite")
            preview = Pricing.for_model("gemini-3.1-flash-lite-preview")
            unknown = Pricing.for_model("gemini-9-unknown")

        self.assertEqual(primary.input_usd_per_million, 0.30)
        self.assertEqual(primary.output_usd_per_million, 2.50)
        self.assertEqual(fallback.input_usd_per_million, 0.25)
        self.assertEqual(fallback.output_usd_per_million, 1.50)
        self.assertEqual(preview.input_usd_per_million, 0.25)
        self.assertEqual(preview.output_usd_per_million, 1.50)
        self.assertEqual(unknown.input_usd_per_million, 0.30)
        self.assertEqual(unknown.output_usd_per_million, 2.50)

        with patch("api_client.load_dotenv"), patch.dict(
            os.environ,
            {
                "GEMINI_INPUT_PRICE_PER_1M_USD": "1.00",
                "GEMINI_OUTPUT_PRICE_PER_1M_USD": "4.00",
                "USD_TO_INR": "85",
            },
            clear=True,
        ):
            overridden = Pricing.for_model("gemini-3.1-flash-lite")
        self.assertEqual(overridden.input_usd_per_million, 1.0)
        self.assertEqual(overridden.output_usd_per_million, 4.0)
        self.assertEqual(overridden.usd_to_inr, 85.0)


class SecretAndModelResolutionTest(unittest.TestCase):
    def test_secrets_take_priority_over_environment(self) -> None:
        import streamlit

        with patch("api_client.load_dotenv"), patch.object(
            streamlit, "secrets", {"GEMINI_API_KEY": "  from-secrets  "}
        ), patch.dict(os.environ, {"GEMINI_API_KEY": "from-env"}):
            self.assertEqual(resolve_api_key(), "from-secrets")

    def test_environment_fallback(self) -> None:
        import streamlit

        with patch("api_client.load_dotenv"), patch.object(
            streamlit, "secrets", {}
        ), patch.dict(os.environ, {"GEMINI_API_KEY": "  from-env  "}):
            self.assertEqual(resolve_api_key(), "from-env")

    def test_missing_key_returns_none(self) -> None:
        import streamlit

        with patch("api_client.load_dotenv"), patch.object(
            streamlit, "secrets", {}
        ), patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(resolve_api_key())

    def test_model_resolution(self) -> None:
        with patch("api_client.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_model_name(), "gemini-3.5-flash-lite")
            self.assertEqual(resolve_model_name("gemini-2.0-flash"), "gemini-2.0-flash")
        with patch("api_client.load_dotenv"), patch.dict(
            os.environ, {"GEMINI_MODEL": "gemini-3-flash"}
        ):
            self.assertEqual(resolve_model_name(), "gemini-3-flash")

    def test_fallback_model_resolution(self) -> None:
        with patch("api_client.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                resolve_fallback_model("gemini-3.5-flash-lite"),
                "gemini-3.1-flash-lite",
            )
            # No duplicate fallback when the primary is already the fallback.
            self.assertIsNone(
                resolve_fallback_model("gemini-3.1-flash-lite")
            )
            # An explicit override wins; empty string or "none" disables it.
            self.assertEqual(
                resolve_fallback_model("gemini-3.5-flash-lite", "gemini-3.5-flash"),
                "gemini-3.5-flash",
            )
            self.assertIsNone(resolve_fallback_model("gemini-3.5-flash-lite", ""))
            self.assertIsNone(resolve_fallback_model("gemini-3.5-flash-lite", "none"))

        with patch("api_client.load_dotenv"), patch.dict(
            os.environ, {"GEMINI_FALLBACK_MODEL": "gemini-3.5-flash"}
        ):
            self.assertEqual(
                resolve_fallback_model("gemini-3.5-flash-lite"), "gemini-3.5-flash"
            )
        with patch("api_client.load_dotenv"), patch.dict(
            os.environ, {"GEMINI_FALLBACK_MODEL": "none"}
        ):
            self.assertIsNone(resolve_fallback_model("gemini-3.5-flash-lite"))


class GenerateTourGuideSuccessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "messages": [{"role": "user", "parts": [{"text": "Plan 2 days in Madurai"}]}],
            "system_prompt": "You are a friendly Tamil Nadu Tour Guide from Madurai. Speak in Tanglish.",
            "temperature": 0.4,
            "max_tokens": 700,
            "max_plan_days": 2,
            "model": "gemini-3.5-flash-lite",
        }

    def test_successful_call_returns_structured_result(self) -> None:
        client = FakeClient(make_response())
        result = generate_tour_guide(client=client, **self.config)

        self.assertIsInstance(result, GuideResult)
        self.assertEqual(result.reply, VALID_REPLY["reply"])
        self.assertEqual(len(result.tour_plan), 2)
        self.assertEqual(len(result.food_spots), 2)
        self.assertEqual(result.food_spots[0]["shop_name"], "Murugan Idli Shop")
        self.assertEqual(result.model, "gemini-3.5-flash-lite")
        self.assertEqual(result.usage.prompt_tokens, 800)
        self.assertEqual(result.usage.completion_tokens, 200)
        self.assertEqual(result.usage.total_tokens, 1000)
        self.assertGreater(result.usage.cost_inr, 0)

        call = client.models.calls[0]
        self.assertEqual(call["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call["contents"][-1]["role"], "user")
        self.assertNotIn("system_prompt", call["contents"])
        self.assertEqual(call["config"].temperature, 0.4)
        self.assertEqual(call["config"].max_output_tokens, 700)
        self.assertEqual(call["config"].response_mime_type, "application/json")
        schema = call["config"].response_schema
        self.assertIn("food_spots", schema.model_fields)
        self.assertEqual(
            list(schema.model_fields["food_spots"].annotation.__args__[0].model_fields),
            ["shop_name", "famous_food", "approx_rating", "place"],
        )
        self.assertEqual(
            call["config"].thinking_config.thinking_level.name, "MINIMAL"
        )

    def test_legacy_model_disables_thinking_budget(self) -> None:
        client = FakeClient(make_response())
        generate_tour_guide(
            client=client, **{**self.config, "model": "gemini-2.5-flash"}
        )
        config = client.models.calls[0]["config"]
        self.assertEqual(config.thinking_config.thinking_budget, 0)
        self.assertIsNone(config.thinking_config.thinking_level)

    def test_thinking_tokens_are_billed_as_output(self) -> None:
        client = FakeClient(
            make_response(prompt_tokens=100, candidates_tokens=50, thoughts_tokens=25)
        )
        result = generate_tour_guide(client=client, **self.config)
        self.assertEqual(result.usage.completion_tokens, 75)
        self.assertEqual(result.usage.total_tokens, 175)

    def test_usage_falls_back_to_estimates_when_metadata_missing(self) -> None:
        client = FakeClient(make_response(with_usage=False))
        result = generate_tour_guide(client=client, **self.config)
        self.assertTrue(result.usage.estimated)
        self.assertGreater(result.usage.prompt_tokens, 0)
        self.assertGreater(result.usage.completion_tokens, 0)
        self.assertEqual(
            result.usage.total_tokens,
            result.usage.prompt_tokens + result.usage.completion_tokens,
        )

    def test_total_token_count_can_supply_candidates(self) -> None:
        client = FakeClient(
            make_response(
                prompt_tokens=100,
                candidates_tokens=None,
                thoughts_tokens=20,
                total_tokens=300,
            )
        )
        result = generate_tour_guide(client=client, **self.config)
        self.assertEqual(result.usage.prompt_tokens, 100)
        self.assertEqual(result.usage.completion_tokens, 200)
        self.assertFalse(result.usage.estimated)

    def test_explicit_api_key_is_used_when_no_client_is_injected(self) -> None:
        response = make_response()
        created: dict[str, object] = {}

        class BuiltClient:
            def __init__(self) -> None:
                self.models = FakeModelsAPI([response])

        def fake_create(key: str) -> BuiltClient:
            created["key"] = key
            return BuiltClient()

        with patch("api_client._create_sdk_client", side_effect=fake_create):
            result = generate_tour_guide(api_key="  test-key  ", **self.config)
        self.assertEqual(created["key"], "test-key")
        self.assertEqual(result.reply, VALID_REPLY["reply"])


class GenerateTourGuideErrorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.kwargs = {
            "messages": [{"role": "user", "parts": [{"text": "Hello"}]}],
            "system_prompt": "Base persona",
            "client": FakeClient(make_response()),
        }

    def test_missing_api_key_is_friendly(self) -> None:
        with patch("api_client.resolve_api_key", return_value=None):
            with self.assertRaises(MissingAPIKeyError) as ctx:
                generate_tour_guide(
                    messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                    system_prompt="Base persona",
                    client=None,
                )
        self.assertIn("API key is missing", str(ctx.exception))
        self.assertEqual(str(ctx.exception), MISSING_KEY_MESSAGE)

    def test_invalid_parameters_raise_value_error(self) -> None:
        bad = [
            {"temperature": -0.1},
            {"temperature": 1.5},
            {"temperature": "hot"},
            {"max_tokens": 0},
            {"max_tokens": "lots"},
            {"max_tokens": 9000},
        ]
        for override in bad:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    generate_tour_guide(**{**self.kwargs, **override})

    def test_invalid_or_empty_history_is_rejected(self) -> None:
        cases = [
            [],
            [{"role": "assistant", "parts": [{"text": "Hello"}]}],
            [{"role": "user", "parts": [{"text": "   "}]}],
            [{"role": "user", "parts": [{"text": "Hi"}]}, {"role": "model", "parts": [{"text": "Yo"}]}],
        ]
        for messages in cases:
            with self.subTest(messages=messages):
                with self.assertRaises(InvalidRequestError):
                    generate_tour_guide(
                        messages=messages,
                        system_prompt="Base persona",
                        client=FakeClient(make_response()),
                    )

    def test_retries_transient_failure_then_succeeds(self) -> None:
        unavailable = FakeAPIError("backend down", code=503, status="UNAVAILABLE")
        client = FakeClient(unavailable, make_response())
        delays: list[float] = []

        result = generate_tour_guide(
            messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
            system_prompt="Base persona",
            client=client,
            max_retries=1,
            sleep_fn=delays.append,
        )
        self.assertEqual(result.reply, VALID_REPLY["reply"])
        self.assertEqual(len(client.models.calls), 2)
        self.assertEqual(delays, [1.0])

    def test_rate_limit_after_retries_uses_friendly_message(self) -> None:
        limited = FakeAPIError("quota", code=429, status="RESOURCE_EXHAUSTED")
        client = FakeClient(limited, limited)
        with self.assertRaises(RateLimitError) as ctx:
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=client,
                max_retries=1,
                sleep_fn=lambda _: None,
            )
        self.assertEqual(str(ctx.exception), RATE_LIMIT_MESSAGE)
        self.assertEqual(len(client.models.calls), 2)

    def test_authentication_error_is_not_retried(self) -> None:
        invalid_key = FakeAPIError("bad key", code=401, status="UNAUTHENTICATED")
        client = FakeClient(invalid_key)
        with self.assertRaises(AuthenticationError) as ctx:
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=client,
                max_retries=2,
            )
        self.assertEqual(str(ctx.exception), AUTH_ERROR_MESSAGE)
        self.assertEqual(len(client.models.calls), 1)

    def test_service_unavailable_exhausts_retries(self) -> None:
        unavailable = FakeAPIError("down", code=503, status="UNAVAILABLE")
        client = FakeClient(unavailable, unavailable, unavailable)
        with self.assertRaises(ServiceUnavailableError) as ctx:
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=client,
                max_retries=2,
                fallback_model="",
                sleep_fn=lambda _: None,
            )
        self.assertEqual(str(ctx.exception), SERVICE_MESSAGE)
        self.assertEqual(len(client.models.calls), 3)

    def test_unknown_model_is_mapped_nicely(self) -> None:
        not_found = FakeAPIError("model gone", code=404, status="NOT_FOUND")
        with self.assertRaises(InvalidRequestError) as ctx:
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=FakeClient(not_found),
            )
        self.assertEqual(str(ctx.exception), MODEL_NOT_FOUND_MESSAGE)

    def test_connection_errors_map_to_network_error(self) -> None:
        with self.assertRaises(NetworkError) as ctx:
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=FakeClient(ConnectionError("no internet")),
                max_retries=0,
            )
        self.assertIn("internet connection", str(ctx.exception))

    def test_timeout_maps_to_timeout_message(self) -> None:
        with self.assertRaises(NetworkError) as ctx:
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=FakeClient(TimeoutError("slow")),
                max_retries=0,
            )
        self.assertEqual(str(ctx.exception), TIMEOUT_MESSAGE)

    def test_malformed_json_is_not_retried(self) -> None:
        client = FakeClient(make_response("definitely not json"), make_response())
        with self.assertRaises(StructuredResponseError):
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=client,
                max_retries=2,
            )
        self.assertEqual(len(client.models.calls), 1)

    def test_max_tokens_finish_reason_is_friendly(self) -> None:
        response = make_response(finish_reason="MAX_TOKENS")
        with self.assertRaises(StructuredResponseError) as ctx:
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=FakeClient(response),
            )
        self.assertIn("Max Tokens", str(ctx.exception))

    def test_blocked_prompt_and_safety_finish_are_friendly(self) -> None:
        blocked_prompt = make_response(block_reason="SAFETY")
        with self.assertRaises(ContentBlockedError):
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=FakeClient(blocked_prompt),
            )

        blocked_answer = make_response(finish_reason="SAFETY")
        with self.assertRaises(ContentBlockedError):
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=FakeClient(blocked_answer),
            )

    def test_empty_response_text_is_structured_error(self) -> None:
        with self.assertRaises(StructuredResponseError):
            generate_tour_guide(
                messages=[{"role": "user", "parts": [{"text": "Hello"}]}],
                system_prompt="Base persona",
                client=FakeClient(make_response(text=None)),
            )


class GenerateTourGuideFallbackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.kwargs = {
            "messages": [{"role": "user", "parts": [{"text": "Hello"}]}],
            "system_prompt": "Base persona",
            "model": "gemini-3.5-flash-lite",
        }
        self.unavailable = FakeAPIError("high demand", code=503, status="UNAVAILABLE")

    def test_overloaded_primary_falls_back_to_secondary_model(self) -> None:
        client = FakeClient(self.unavailable, make_response())
        delays: list[float] = []
        with patch("api_client.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            result = generate_tour_guide(
                client=client,
                max_retries=0,
                sleep_fn=delays.append,
                **self.kwargs,
            )

        self.assertEqual(result.model, "gemini-3.1-flash-lite")
        self.assertEqual(
            [call["model"] for call in client.models.calls],
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        )
        self.assertEqual(delays, [])
        # 800 input @ $0.25 + 200 output @ $1.50, converted at ₹88.
        self.assertAlmostEqual(result.usage.input_cost_usd, 0.0002)
        self.assertAlmostEqual(result.usage.output_cost_usd, 0.0003)
        self.assertAlmostEqual(result.usage.cost_inr, 0.044)

    def test_primary_retries_before_falling_back(self) -> None:
        client = FakeClient(self.unavailable, self.unavailable, make_response())
        delays: list[float] = []
        with patch("api_client.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            result = generate_tour_guide(
                client=client,
                max_retries=1,
                sleep_fn=delays.append,
                **self.kwargs,
            )

        self.assertEqual(result.model, "gemini-3.1-flash-lite")
        self.assertEqual(
            [call["model"] for call in client.models.calls],
            [
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
            ],
        )
        self.assertEqual(delays, [1.0])

    def test_fallback_exhaustion_is_friendly(self) -> None:
        client = FakeClient(
            self.unavailable, self.unavailable, self.unavailable, self.unavailable
        )
        delays: list[float] = []
        with patch("api_client.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ServiceUnavailableError) as ctx:
                generate_tour_guide(
                    client=client,
                    max_retries=1,
                    sleep_fn=delays.append,
                    **self.kwargs,
                )

        self.assertEqual(str(ctx.exception), SERVICE_MESSAGE)
        self.assertEqual(
            [call["model"] for call in client.models.calls],
            [
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3.1-flash-lite",
            ],
        )
        self.assertEqual(delays, [1.0, 1.0])

    def test_non_503_errors_do_not_trigger_fallback(self) -> None:
        invalid = FakeAPIError("bad request", code=400, status="INVALID_ARGUMENT")
        client = FakeClient(invalid)
        with patch("api_client.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(InvalidRequestError):
                generate_tour_guide(
                    client=client,
                    max_retries=0,
                    **self.kwargs,
                )
        self.assertEqual(len(client.models.calls), 1)
        self.assertEqual(client.models.calls[0]["model"], "gemini-3.5-flash-lite")


if __name__ == "__main__":
    unittest.main()
