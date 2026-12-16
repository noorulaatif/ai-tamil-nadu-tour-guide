"""Unit tests for ChatManager: messages, history, prompts, and usage."""

from __future__ import annotations

import json
import unittest

from api_client import Pricing, TokenUsage
from chat_manager import (
    BASE_SYSTEM_PROMPT,
    BUDGET_OPTIONS,
    DEFAULT_HISTORY_MESSAGES,
    LANGUAGE_OPTIONS,
    MAX_USER_MESSAGE_CHARS,
    TRIP_DAY_OPTIONS,
    ChatManager,
    assistant_history_text,
    make_chat_title,
)


def usage(prompt: int, completion: int) -> TokenUsage:
    return TokenUsage.from_token_counts(prompt, completion, pricing=Pricing())


class ChatManagerBasicsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = ChatManager()

    def test_initial_state_has_one_empty_active_chat(self) -> None:
        self.assertEqual(self.manager.conversation_count, 1)
        self.assertEqual(self.manager.get_messages(), [])
        self.assertTrue(self.manager.active_id)
        self.assertEqual(self.manager.active_conversation.title, "New chat")
        self.assertEqual(self.manager.active_usage().total_tokens, 0)

    def test_exact_base_system_prompt(self) -> None:
        expected = (
            "You are a friendly Tamil Nadu Tour Guide from Madurai. Speak in Tanglish."
        )
        self.assertEqual(self.manager.system_prompt, BASE_SYSTEM_PROMPT)
        self.assertEqual(self.manager.system_prompt, expected)

    def test_user_message_validation_and_title(self) -> None:
        message = self.manager.add_user_message("  Plan a Madurai food walk  ")
        self.assertEqual(message["role"], "user")
        self.assertEqual(message["content"], "Plan a Madurai food walk")
        self.assertEqual(self.manager.active_conversation.title, "Plan a Madurai food walk")

        with self.assertRaises(ValueError):
            self.manager.add_user_message("   ")
        with self.assertRaises(ValueError):
            self.manager.add_user_message("x" * (MAX_USER_MESSAGE_CHARS + 1))

    def test_chat_title_truncation(self) -> None:
        title = make_chat_title("a" * 100)
        self.assertLessEqual(len(title), 36)
        self.assertTrue(title.endswith("…"))
        self.assertEqual(make_chat_title("   "), "New chat")

    def test_failed_user_turn_can_be_rolled_back(self) -> None:
        self.manager.add_user_message("This request will fail")
        removed = self.manager.remove_last_user_message()
        self.assertIsNotNone(removed)
        self.assertEqual(removed["content"], "This request will fail")
        self.assertEqual(self.manager.get_messages(), [])
        self.assertEqual(self.manager.active_conversation.title, "New chat")
        self.assertIsNone(self.manager.remove_last_user_message())

    def test_assistant_message_stores_plan_and_usage(self) -> None:
        self.manager.add_user_message("Plan 1 day in Madurai")
        token_usage = usage(800, 220)
        plan = [
            {
                "day": 1,
                "place": "Meenakshi Amman Temple",
                "timing": "Morning",
                "cost": "₹500",
                "food": "Jigarthanda",
            }
        ]
        food_spots = [
            {
                "shop_name": "Murugan Idli Shop",
                "famous_food": "Jigarthanda",
                "approx_rating": 4.5,
                "place": "Madurai",
            }
        ]
        message = self.manager.add_assistant_message(
            "Vanakkam! Here is your plan.",
            tour_plan=plan,
            food_spots=food_spots,
            usage=token_usage,
            model="gemini-3.5-flash-lite",
        )
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(message["tour_plan"], plan)
        self.assertEqual(message["food_spots"], food_spots)
        self.assertEqual(message["usage"]["total_tokens"], 1020)
        self.assertAlmostEqual(self.manager.active_usage().total_tokens, 1020)

    def test_assistant_message_rejects_empty_content(self) -> None:
        with self.assertRaises(ValueError):
            self.manager.add_assistant_message("   ")


class HistoryFormattingTest(unittest.TestCase):
    def test_history_contains_user_and_model_roles(self) -> None:
        manager = ChatManager()
        manager.add_user_message("Plan a 2-day Madurai trip")
        manager.add_assistant_message(
            "Vanakkam! Plan ready.",
            tour_plan=[
                {
                    "day": 1,
                    "place": "Madurai",
                    "timing": "Morning",
                    "cost": "₹500",
                    "food": "Kari dosa",
                }
            ],
            food_spots=[
                {
                    "shop_name": "Konar Mess",
                    "famous_food": "Kari Dosa",
                    "approx_rating": 4.3,
                    "place": "Madurai",
                }
            ],
        )
        manager.add_user_message("What should I eat on day 2?")

        contents = manager.get_api_contents()
        self.assertEqual([item["role"] for item in contents], ["user", "model", "user"])
        model_payload = json.loads(contents[1]["parts"][0]["text"])
        self.assertEqual(model_payload["reply"], "Vanakkam! Plan ready.")
        self.assertEqual(model_payload["tour_plan"][0]["day"], 1)
        self.assertEqual(model_payload["food_spots"][0]["shop_name"], "Konar Mess")

    def test_history_is_trimmed_and_starts_with_user(self) -> None:
        manager = ChatManager()
        for turn in range(10):
            manager.add_user_message(f"Question {turn}")
            manager.add_assistant_message(f"Answer {turn}")

        contents = manager.get_api_contents(max_messages=5)
        self.assertGreaterEqual(len(contents), 1)
        self.assertEqual(contents[0]["role"], "user")
        # A 5-message window starts on an assistant turn, so it is dropped.
        self.assertEqual(len(contents), 4)
        self.assertEqual([c["role"] for c in contents], ["user", "model", "user", "model"])

    def test_default_history_window_is_bounded(self) -> None:
        manager = ChatManager(max_history_messages=4)
        for turn in range(6):
            manager.add_user_message(f"Q{turn}")
            manager.add_assistant_message(f"A{turn}")
        contents = manager.get_api_contents()
        self.assertLessEqual(len(contents), 4)
        self.assertEqual(contents[0]["role"], "user")
        self.assertEqual(DEFAULT_HISTORY_MESSAGES, 12)

    def test_consecutive_same_role_turns_are_merged(self) -> None:
        manager = ChatManager()
        manager.add_user_message("First part of my question")
        manager.add_user_message("Second part, still same turn")
        manager.add_assistant_message("Combined answer")
        contents = manager.get_api_contents()
        self.assertEqual(contents[0]["role"], "user")
        self.assertIn("First part", contents[0]["parts"][0]["text"])
        self.assertIn("Second part", contents[0]["parts"][0]["text"])

    def test_orphan_assistant_turn_is_dropped(self) -> None:
        manager = ChatManager()
        manager.add_assistant_message("Assistant before any user turn")
        manager.add_user_message("Actual question")
        contents = manager.get_api_contents()
        self.assertEqual(len(contents), 1)
        self.assertEqual(contents[0]["role"], "user")

    def test_assistant_history_text_is_valid_json(self) -> None:
        text = assistant_history_text(
            {
                "content": "Namaskaram",
                "tour_plan": [{"day": 1, "place": "Madurai"}],
                "food_spots": [
                    {
                        "shop_name": "Murugan Idli Shop",
                        "famous_food": "Idli",
                        "approx_rating": 4.5,
                        "place": "Madurai",
                    }
                ],
            }
        )
        payload = json.loads(text)
        self.assertEqual(payload["reply"], "Namaskaram")
        self.assertEqual(payload["tour_plan"][0]["place"], "Madurai")
        self.assertEqual(payload["food_spots"][0]["shop_name"], "Murugan Idli Shop")


class CustomInstructionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = ChatManager()

    def test_custom_instructions_are_included(self) -> None:
        prompt = self.manager.build_system_prompt("Low", "Tamil", 3)
        self.assertTrue(prompt.startswith(BASE_SYSTEM_PROMPT))
        self.assertIn("Low — budget-friendly", prompt)
        self.assertIn("Tamil —", prompt)
        self.assertIn("exactly 3 entries", prompt)
        self.assertIn("response format (strict)", prompt.lower())
        self.assertIn('"reply"', prompt)
        self.assertIn('"tour_plan"', prompt)
        self.assertIn('"food_spots"', prompt)
        for key in (
            "day",
            "place",
            "timing",
            "cost",
            "food",
            "shop_name",
            "famous_food",
            "approx_rating",
        ):
            self.assertIn(f'"{key}"', prompt)
        self.assertIn("Show Food Spots mode: OFF", prompt)
        self.assertIn("when the traveller asks about any place", prompt)

    def test_show_food_spots_mode_is_always_on(self) -> None:
        prompt = self.manager.build_system_prompt(
            "Medium", "Tanglish", 2, show_food_spots=True
        )
        self.assertIn("Show Food Spots mode: ON", prompt)
        self.assertIn("ALWAYS fill `food_spots`", prompt)
        self.assertTrue(prompt.startswith(BASE_SYSTEM_PROMPT))

    def test_single_day_grammar_and_json_braces(self) -> None:
        prompt = self.manager.build_system_prompt()
        self.assertIn("exactly 2 entries", prompt)  # default 2 days
        prompt_one = self.manager.build_system_prompt("High", "English", 1)
        self.assertIn("exactly 1 entry", prompt_one)
        # The f-string must output literal JSON braces, not Python format errors.
        self.assertIn('{"reply": string, "tour_plan":', prompt_one)

    def test_invalid_instructions_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.manager.build_system_prompt("Ultra", "Tanglish", 2)
        with self.assertRaises(ValueError):
            self.manager.build_system_prompt("Low", "Japanese", 2)
        with self.assertRaises(ValueError):
            self.manager.build_system_prompt("Low", "English", 4)
        self.assertEqual(BUDGET_OPTIONS, ("Low", "Medium", "High"))
        self.assertEqual(LANGUAGE_OPTIONS, ("Tamil", "English", "Tanglish"))
        self.assertEqual(TRIP_DAY_OPTIONS, (1, 2, 3))


class ConversationAndUsageTest(unittest.TestCase):
    def test_multiple_conversations_and_switching(self) -> None:
        manager = ChatManager()
        first_id = manager.active_id
        manager.add_user_message("First chat")
        manager.new_conversation()
        second_id = manager.active_id
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(manager.conversation_count, 2)
        self.assertEqual(manager.get_messages(), [])

        manager.switch_conversation(first_id)
        self.assertEqual(manager.get_messages()[0]["content"], "First chat")
        self.assertIn("First chat", manager.conversation_label(first_id))

    def test_delete_keeps_at_least_one_chat(self) -> None:
        manager = ChatManager()
        manager.delete_conversation(manager.active_id)
        self.assertEqual(manager.conversation_count, 1)
        self.assertEqual(manager.get_messages(), [])

    def test_clear_active_only_clears_that_chat(self) -> None:
        manager = ChatManager()
        manager.add_user_message("Keep me safe")
        manager.add_assistant_message("Old answer", usage=usage(100, 20))
        first_id = manager.active_id

        manager.new_conversation()
        manager.add_user_message("Second chat")
        manager.add_assistant_message("Second answer", usage=usage(200, 30))

        manager.clear_active_conversation()
        self.assertEqual(manager.get_messages(), [])
        self.assertEqual(manager.total_usage().total_tokens, 120)
        manager.switch_conversation(first_id)
        self.assertEqual(manager.get_messages()[0]["content"], "Keep me safe")

    def test_total_usage_across_chats(self) -> None:
        manager = ChatManager()
        manager.add_user_message("Q1")
        manager.add_assistant_message("A1", usage=usage(100, 50))
        manager.new_conversation()
        manager.add_user_message("Q2")
        manager.add_assistant_message("A2", usage=usage(200, 100))

        self.assertEqual(manager.active_usage().total_tokens, 300)
        totals = manager.total_usage()
        self.assertEqual(totals.prompt_tokens, 300)
        self.assertEqual(totals.completion_tokens, 150)
        self.assertEqual(totals.total_tokens, 450)
        self.assertGreater(totals.cost_inr, 0)

    def test_export_active_chat_has_no_secrets(self) -> None:
        manager = ChatManager()
        manager.add_user_message("Export this chat")
        exported = json.loads(manager.export_active_chat_json())
        self.assertEqual(exported["messages"][0]["content"], "Export this chat")
        self.assertIn("usage", exported)
        self.assertNotIn("api_key", json.dumps(exported).lower())
        self.assertNotIn("gemini_api_key", json.dumps(exported).lower())


if __name__ == "__main__":
    unittest.main()
