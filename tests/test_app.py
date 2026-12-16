"""End-to-end UI tests for app.py using Streamlit's AppTest harness.

The Gemini call and key lookup are patched at the ``api_client`` module
boundary (app.py imports those names fresh on every script run), so these
tests never touch the network or need a real API key.
"""

from __future__ import annotations

import html
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from api_client import (
    GENERIC_ERROR_MESSAGE,
    MISSING_KEY_MESSAGE,
    RATE_LIMIT_MESSAGE,
    GuideResult,
    Pricing,
    RateLimitError,
    TokenUsage,
)
from app import (
    build_google_reviews_url,
    format_approx_rating,
    format_inr,
    format_usage_meta,
)

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

PLAN = [
    {
        "day": 1,
        "place": "Meenakshi Amman Temple",
        "timing": "6:00 AM - 10:00 AM",
        "cost": "₹500 including breakfast",
        "food": "Kari dosa and jigarthanda",
    },
    {
        "day": 2,
        "place": "Thirumalai Nayakkar Mahal",
        "timing": "9:00 AM - 12:00 PM",
        "cost": "₹400 including local travel",
        "food": "Parotta and salna",
    },
]

FOOD_SPOTS = [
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
]

USAGE = TokenUsage.from_token_counts(800, 200, pricing=Pricing())
RESULT = GuideResult(
    reply="Vanakkam! Here is your two-day Madurai plan.",
    tour_plan=PLAN,
    food_spots=FOOD_SPOTS,
    usage=USAGE,
    model="gemini-3.5-flash-lite",
)


def new_app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=30)


class FormattingHelperTest(unittest.TestCase):
    def test_format_inr(self) -> None:
        self.assertEqual(format_inr(0), "₹0.00")
        self.assertEqual(format_inr(-3), "₹0.00")
        self.assertEqual(format_inr(0.06512), "₹0.0651")
        self.assertEqual(format_inr(1234.5), "₹1,234.50")

    def test_format_usage_meta(self) -> None:
        meta = format_usage_meta(USAGE)
        self.assertIn("1,000 tokens", meta)
        self.assertIn("in 800", meta)
        self.assertIn("out 200", meta)
        self.assertIn("₹0.0651", meta)
        self.assertNotIn("estimated", meta)

        estimated = TokenUsage.from_token_counts(10, 20, estimated=True, pricing=Pricing())
        self.assertIn("estimated", format_usage_meta(estimated))

    def test_google_reviews_url_uses_shop_and_place(self) -> None:
        self.assertEqual(
            build_google_reviews_url("Murugan Idli Shop", "Madurai"),
            "https://www.google.com/maps/search/?api=1&query=Murugan+Idli+Shop+Madurai",
        )
        self.assertEqual(
            build_google_reviews_url("  A2B & Co  ", " Kodaikanal "),
            "https://www.google.com/maps/search/?api=1&query=A2B+%26+Co+Kodaikanal",
        )

    def test_format_approx_rating(self) -> None:
        self.assertEqual(format_approx_rating(4.5), "⭐ 4.5")
        self.assertEqual(format_approx_rating("⭐ 4.56"), "⭐ 4.6")
        self.assertEqual(format_approx_rating(9), "⭐ 5.0")
        self.assertEqual(format_approx_rating("not a number"), "⭐ N/A")
        self.assertEqual(format_approx_rating(True), "⭐ N/A")


class EmptyStateTest(unittest.TestCase):
    def test_empty_state_welcome_and_zero_cost(self) -> None:
        with patch("api_client.resolve_api_key", return_value="test-key"):
            at = new_app().run()

        self.assertEqual([e.message for e in at.exception], [])
        self.assertEqual(
            [(metric.label, metric.value) for metric in at.metric],
            [("Total Tokens", "0"), ("Total Cost (₹)", "₹0.00")],
        )
        self.assertEqual(len(at.chat_message), 0)
        self.assertEqual(len(at.chat_input), 1)
        self.assertEqual(at.chat_input[0].placeholder, "Ask your Tamil Nadu trip...")
        self.assertEqual(
            [button.key for button in at.button if button.key.startswith("quick_prompt_")],
            ["quick_prompt_0", "quick_prompt_1", "quick_prompt_2"],
        )
        self.assertTrue(any("Ethula irundhu start pannalam?" in m.value for m in at.markdown))
        self.assertTrue(any("AI Tamil Nadu Tour Guide" in m.value for m in at.markdown))
        self.assertTrue(
            any("🟢 Gemini key detected" in caption.value for caption in at.caption)
        )
        self.assertFalse(any("One quick setup step" in m.value for m in at.markdown))
        self.assertEqual(
            [(box.label, box.value) for box in at.checkbox],
            [("Show Food Spots also?", False)],
        )

    def test_missing_key_shows_setup_help_and_friendly_error(self) -> None:
        with patch("api_client.resolve_api_key", return_value=None):
            at = new_app().run()
            self.assertTrue(
                any("🔴 API key not set" in caption.value for caption in at.caption)
            )
            self.assertTrue(
                any("One quick setup step" in m.value for m in at.markdown)
            )

            at.chat_input[0].set_value("Plan a Madurai trip").run()

        self.assertEqual([e.message for e in at.exception], [])
        self.assertEqual([error.value for error in at.error], [MISSING_KEY_MESSAGE])
        self.assertTrue(any(button.key == "retry_failed_turn" for button in at.button))

        manager = at.session_state["chat_manager"]
        self.assertEqual(manager.get_messages(), [])
        self.assertEqual(manager.active_conversation.title, "New chat")
        failed = at.session_state["failed_turn"]
        self.assertEqual(failed["prompt"], "Plan a Madurai trip")
        self.assertEqual(failed["error_type"], "MissingAPIKeyError")

    def test_retry_after_missing_key_succeeds(self) -> None:
        with patch("api_client.resolve_api_key", return_value=None):
            at = new_app().run()
            at.chat_input[0].set_value("Plan a Madurai trip").run()
        self.assertEqual([error.value for error in at.error], [MISSING_KEY_MESSAGE])

        with patch("api_client.resolve_api_key", return_value="test-key"), patch(
            "api_client.generate_tour_guide", return_value=RESULT
        ) as generate:
            at.button(key="retry_failed_turn").click().run()

        self.assertEqual([e.message for e in at.exception], [])
        self.assertEqual(generate.call_count, 1)
        self.assertEqual([error.value for error in at.error], [])
        self.assertEqual(len(at.chat_message), 2)
        manager = at.session_state["chat_manager"]
        self.assertEqual(
            [message["role"] for message in manager.get_messages()],
            ["user", "assistant"],
        )
        self.assertEqual(at.session_state["failed_turn"], None)
        self.assertTrue(any(metric.value == "1,000" for metric in at.metric))


class SuccessfulChatTest(unittest.TestCase):
    def _successful_app(self) -> tuple[AppTest, object]:
        """Run the app and submit one prompt; return (AppTest, mock)."""
        patcher_key = patch("api_client.resolve_api_key", return_value="test-key")
        patcher_generate = patch(
            "api_client.generate_tour_guide", return_value=RESULT
        )
        patcher_key.start()
        generate = patcher_generate.start()
        self.addCleanup(patcher_key.stop)
        self.addCleanup(patcher_generate.stop)

        at = new_app().run()
        at.chat_input[0].set_value("Plan a 2-day Madurai trip").run()
        return at, generate

    def test_reply_plan_and_cost_are_rendered(self) -> None:
        at, generate = self._successful_app()

        self.assertEqual([e.message for e in at.exception], [])
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(len(at.chat_message), 2)
        self.assertEqual(
            [message.name for message in at.chat_message], ["user", "assistant"]
        )

        manager = at.session_state["chat_manager"]
        messages = manager.get_messages()
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[1]["tour_plan"], PLAN)
        self.assertEqual(messages[1]["food_spots"], FOOD_SPOTS)
        self.assertEqual(messages[1]["usage"]["total_tokens"], 1000)
        self.assertEqual(manager.active_conversation.title, "Plan a 2-day Madurai trip")

        plan_html = at.get("html")[0].value
        self.assertIn("Meenakshi Amman Temple", plan_html)
        self.assertIn("Thirumalai Nayakkar Mahal", plan_html)
        self.assertIn("Kari dosa and jigarthanda", plan_html)
        self.assertIn("Day 1", plan_html)
        self.assertIn("2 Days", plan_html)
        self.assertIn("🔎 View Tour Plan JSON", [e.label for e in at.expander])

        self.assertEqual(
            [(metric.label, metric.value) for metric in at.metric],
            [("Total Tokens", "1,000"), ("Total Cost (₹)", "₹0.0651")],
        )
        self.assertTrue(
            any("Plan a 2-day Madurai trip" in option for option in at.selectbox[0].options)
        )
        self.assertTrue(
            any("1 msg" in option for option in at.selectbox[0].options)
        )

    def test_request_uses_sidebar_instructions_and_bounded_history(self) -> None:
        at, generate = self._successful_app()
        call = generate.call_args.kwargs
        self.assertEqual(call["temperature"], 0.5)
        self.assertEqual(call["max_tokens"], 700)
        self.assertEqual(call["max_plan_days"], 2)
        self.assertTrue(
            call["system_prompt"].startswith(
                "You are a friendly Tamil Nadu Tour Guide from Madurai. Speak in Tanglish."
            )
        )
        self.assertIn("Medium — comfortable but sensible", call["system_prompt"])
        self.assertIn("Tanglish —", call["system_prompt"])
        self.assertIn("exactly 2 entries", call["system_prompt"])
        self.assertIn("Show Food Spots mode: OFF", call["system_prompt"])
        self.assertEqual(call["messages"][-1]["role"], "user")
        self.assertIn("Plan a 2-day Madurai trip", call["messages"][-1]["parts"][0]["text"])

    def test_food_spots_section_and_google_review_links_are_rendered(self) -> None:
        at, _ = self._successful_app()

        html_blocks = [block.value for block in at.get("html")]
        self.assertEqual(len(html_blocks), 2)
        plan_html, food_html = html_blocks

        self.assertNotIn("Top Food Spots", plan_html)
        self.assertIn("🍽️ Top Food Spots Near This Place", food_html)
        self.assertIn("Shop Name", food_html)
        self.assertIn("Famous Food", food_html)
        self.assertIn("Approx. Rating", food_html)
        self.assertIn("Murugan Idli Shop", food_html)
        self.assertIn("Konar Mess", food_html)
        self.assertIn("Idli and Jigarthanda", food_html)
        self.assertIn("⭐ 4.5", food_html)
        self.assertIn("⭐ 4.3", food_html)
        self.assertEqual(food_html.count(">Check Google Reviews</a>"), 2)

        decoded = html.unescape(food_html)
        self.assertIn(
            "https://www.google.com/maps/search/?api=1&query=Murugan+Idli+Shop+Madurai",
            decoded,
        )
        self.assertIn(
            "https://www.google.com/maps/search/?api=1&query=Konar+Mess+Madurai",
            decoded,
        )
        self.assertEqual(food_html.count('target="_blank"'), 2)
        self.assertEqual(food_html.count('rel="noopener noreferrer"'), 2)

    def test_show_food_spots_checkbox_turns_on_always_mode(self) -> None:
        with patch("api_client.resolve_api_key", return_value="test-key"), patch(
            "api_client.generate_tour_guide", return_value=RESULT
        ) as generate:
            at = new_app().run()
            checkbox = at.checkbox(key="show_food_spots")
            self.assertEqual(checkbox.label, "Show Food Spots also?")
            self.assertFalse(checkbox.value)
            at.checkbox(key="show_food_spots").check().run()
            self.assertTrue(at.checkbox(key="show_food_spots").value)
            at.chat_input[0].set_value("Tell me about Kodaikanal").run()

        call = generate.call_args.kwargs
        self.assertIn("Show Food Spots mode: ON", call["system_prompt"])
        self.assertIn("ALWAYS fill `food_spots`", call["system_prompt"])

    def test_no_food_section_when_model_returns_no_spots(self) -> None:
        no_food = GuideResult(
            reply="Vanakkam!",
            tour_plan=PLAN,
            food_spots=[],
            usage=USAGE,
            model="gemini-3.5-flash-lite",
        )
        with patch("api_client.resolve_api_key", return_value="test-key"), patch(
            "api_client.generate_tour_guide", return_value=no_food
        ):
            at = new_app().run()
            at.chat_input[0].set_value("Plan a Madurai trip").run()

        html_blocks = [block.value for block in at.get("html")]
        self.assertEqual(len(html_blocks), 1)
        self.assertNotIn("Top Food Spots", html_blocks[0])
        self.assertEqual(
            at.session_state["chat_manager"].get_messages()[1]["food_spots"], []
        )

    def test_follow_up_includes_previous_model_turn(self) -> None:
        at, _ = self._successful_app()
        with patch("api_client.resolve_api_key", return_value="test-key"), patch(
            "api_client.generate_tour_guide", return_value=RESULT
        ) as second_generate:
            at.chat_input[0].set_value("What is a good food stop?").run()

        second_messages = second_generate.call_args.kwargs["messages"]
        self.assertEqual(
            [message["role"] for message in second_messages],
            ["user", "model", "user"],
        )
        self.assertEqual(
            second_messages[0]["parts"][0]["text"], "Plan a 2-day Madurai trip"
        )
        manager = at.session_state["chat_manager"]
        self.assertEqual(len(manager.get_messages()), 4)
        self.assertEqual(
            [(metric.label, metric.value) for metric in at.metric],
            [("Total Tokens", "2,000"), ("Total Cost (₹)", "₹0.1302")],
        )

    def test_settings_change_request_parameters(self) -> None:
        with patch("api_client.resolve_api_key", return_value="test-key"), patch(
            "api_client.generate_tour_guide", return_value=RESULT
        ) as generate:
            at = new_app().run()
            at.radio(key="budget").set_value("Low").run()
            at.radio(key="language").set_value("English").run()
            at.radio(key="trip_days").set_value(3).run()
            at.slider(key="temperature").set_value(0.9).run()
            at.slider(key="max_tokens").set_value(900).run()
            at.chat_input[0].set_value("Plan a longer trip").run()

        call = generate.call_args.kwargs
        self.assertEqual(call["temperature"], 0.9)
        self.assertEqual(call["max_tokens"], 900)
        self.assertEqual(call["max_plan_days"], 3)
        self.assertIn("Low — budget-friendly", call["system_prompt"])
        self.assertIn("English —", call["system_prompt"])
        self.assertIn("exactly 3 entries", call["system_prompt"])

    def test_clear_chat_resets_the_conversation(self) -> None:
        at, _ = self._successful_app()
        at.button(key="clear_chat").click().run()

        manager = at.session_state["chat_manager"]
        self.assertEqual(manager.get_messages(), [])
        self.assertEqual(manager.active_conversation.title, "New chat")
        self.assertEqual(len(at.chat_message), 0)
        self.assertEqual(
            [(metric.label, metric.value) for metric in at.metric],
            [("Total Tokens", "0"), ("Total Cost (₹)", "₹0.00")],
        )
        self.assertTrue(any("Ethula irundhu start pannalam?" in m.value for m in at.markdown))

    def test_new_chat_keeps_history_and_session_cost(self) -> None:
        at, _ = self._successful_app()
        at.button(key="new_chat").click().run()

        manager = at.session_state["chat_manager"]
        self.assertEqual(manager.conversation_count, 2)
        self.assertEqual(manager.get_messages(), [])
        self.assertEqual(len(at.chat_message), 0)
        self.assertEqual(len(at.selectbox[0].options), 2)
        self.assertTrue(
            any("Plan a 2-day Madurai trip" in option for option in at.selectbox[0].options)
        )
        self.assertEqual(
            [(metric.label, metric.value) for metric in at.metric],
            [("Total Tokens", "1,000"), ("Total Cost (₹)", "₹0.0651")],
        )

        at.button(key="delete_chat").click().run()
        manager = at.session_state["chat_manager"]
        self.assertEqual(manager.conversation_count, 1)
        self.assertEqual(len(manager.get_messages()), 2)


class FriendlyFailureTest(unittest.TestCase):
    def test_rate_limit_error_is_shown_without_crashing(self) -> None:
        with patch("api_client.resolve_api_key", return_value="test-key"), patch(
            "api_client.generate_tour_guide",
            side_effect=RateLimitError(RATE_LIMIT_MESSAGE),
        ):
            at = new_app().run()
            at.chat_input[0].set_value("Plan a trip").run()

        self.assertEqual([e.message for e in at.exception], [])
        self.assertEqual([error.value for error in at.error], [RATE_LIMIT_MESSAGE])
        manager = at.session_state["chat_manager"]
        self.assertEqual(manager.get_messages(), [])
        self.assertTrue(any(button.key == "retry_failed_turn" for button in at.button))

    def test_unexpected_error_is_hidden_behind_generic_message(self) -> None:
        with patch("api_client.resolve_api_key", return_value="test-key"), patch(
            "api_client.generate_tour_guide", side_effect=RuntimeError("boom")
        ):
            at = new_app().run()
            at.chat_input[0].set_value("Plan a trip").run()

        self.assertEqual([e.message for e in at.exception], [])
        self.assertEqual([error.value for error in at.error], [GENERIC_ERROR_MESSAGE])
        self.assertEqual(
            at.session_state["chat_manager"].get_messages(),
            [],
        )
        self.assertEqual(
            at.session_state["failed_turn"]["error_type"], "UnexpectedError"
        )


if __name__ == "__main__":
    unittest.main()
