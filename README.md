# 🛕 AI Tamil Nadu Tour Guide Chat App
**live demo**: https://ai-tamil-nadu-tour-guide-pza6yuhodvxjjior588e8n.streamlit.app/

A friendly, mobile-first Streamlit chat app powered by **Google Gemini**. It answers Tamil Nadu travel questions in **Tamil, English, or Tanglish**, returns validated **JSON tour plans**, suggests **top food spots with Google review links**, remembers multiple conversations, and tracks token usage and estimated cost in **Indian Rupees (₹)**.

The guide persona is a warm local expert from Madurai:

> You are a friendly Tamil Nadu Tour Guide from Madurai. Speak in Tanglish.

---

## ✨ Features

| Area | What it does |
| --- | --- |
| 💬 Chat UI | User/assistant bubbles, avatars, quick-start prompts, big tap targets, responsive mobile layout |
| 🧭 Gemini integration | Official `google-genai` SDK, `gemini-3.5-flash-lite` primary with automatic `gemini-3.1-flash-lite` fallback on 503, structured JSON output via Pydantic |
| 🔐 Secure auth | Reads `st.secrets["GEMINI_API_KEY"]` first, then `GEMINI_API_KEY` from `.env`/environment — never hardcoded |
| 🗂️ Conversation management | Sidebar Chat History, New Chat, Clear Chat, Delete Chat; several chats per session |
| 🎛️ Custom instructions | Budget **Low/Medium/High**, Language **Tamil/English/Tanglish**, Trip Days **1/2/3**, **Show Food Spots also?** checkbox |
| ⚙️ Model controls | Temperature **0.0–1.0**, Max Tokens **100–1000** |
| 📊 Cost Tracker | Total tokens, input/output split, estimated total cost in ₹, per-message meta |
| 🛡️ Friendly failures | Missing key, auth, quota, network, timeout, 5xx, blocked content, truncated JSON — all handled without a crash |
| 🔁 Safe retry | Failed prompt is rolled back from history, shown with a **Try Again** button |
| 📦 Structured plans | Plan cards rendered from JSON + a raw JSON expander for verification |
| 🍽️ Food Spot Finder | **🍽️ Top Food Spots Near This Place** cards with Shop Name, Famous Food, approximate **⭐ rating**, and a **Check Google Reviews** link to Google Maps (`shop name + place name`). Appears automatically for place questions; ticking **Show Food Spots also?** makes every reply include food spots |

---

## 🧱 Project Architecture

```text
┌──────────────────────────────────────────────────────────────────┐
│                         Browser / Mobile                         │
│  Chat bubbles · Quick prompts · Plan cards · Sidebar controls    │
└───────────────────────────────┬──────────────────────────────────┘
                                │ Streamlit session
┌───────────────────────────────▼──────────────────────────────────┐
│                            app.py                                │
│  • Page layout + CSS (desktop/mobile)                            │
│  • Chat input, quick prompts, Retry flow                         │
│  • Sidebar: Chat History, instructions, sliders, Cost Tracker    │
│  • Renders plan cards, JSON expander, per-message usage          │
└───────────────┬───────────────────────────────┬──────────────────┘
                │                               │
┌───────────────▼────────────────┐  ┌───────────▼──────────────────┐
│        chat_manager.py         │  │        api_client.py         │
│  • Conversation objects        │  │  • API-key resolution        │
│  • Add/clear/delete/switch     │  │  • google-genai SDK client   │
│  • Build system prompt         │  │  • Pydantic JSON schema      │
│  • Bound history to 12 msgs    │  │  • Parse + validate response │
│  • Aggregate token usage       │  │  • Retries + friendly errors │
│  • Session title generation    │  │  • Token/cost accounting     │
└───────────────┬────────────────┘  └───────────┬──────────────────┘
                │                               │
                └───────────────┬───────────────┘
                                │ HTTPS
┌───────────────────────────────▼──────────────────────────────────┐
│                    Google Gemini API                             │
│        Structured JSON reply + usage metadata                    │
└──────────────────────────────────────────────────────────────────┘
```

**Request flow**

1. The user sends a prompt through `st.chat_input` (or a quick-prompt / Retry button).
2. `ChatManager` validates and stores the user message, then builds:
   - the system prompt (base persona + custom instructions + JSON rules), and
   - a bounded conversation history (last 12 messages, starting with a user turn).
3. `generate_tour_guide()` calls Gemini with `response_mime_type="application/json"` and a `GuideResponse` schema.
4. The JSON is validated with Pydantic, day numbers are normalised, the plan is capped at the selected Trip Days, and food spots are normalised (ratings rounded to 1.0–5.0).
5. The assistant reply, plan, food spots, model name, and token usage are stored in the conversation and rendered as plan cards + food spot cards with Google review links.
6. Streamlit renders chat bubbles, plan cards, the raw JSON, and updates the Cost Tracker.

### Why this split?

- `app.py` owns presentation and Streamlit state only.
- `chat_manager.py` is UI-independent and unit-testable.
- `api_client.py` isolates Gemini, auth, retries, schema validation, and cost logic.
- Tests can inject a fake client, so the whole suite runs **without an API key or network access**.

---

## 📁 Project Structure

```text
AI Tamil Nadu Tour Guide Chat App/
├── app.py                          # Streamlit UI and entry point
├── api_client.py                   # Gemini client, schema, retries, errors, cost
├── chat_manager.py                 # Conversations, prompts, history, usage totals
├── requirements.txt                # Pinned dependencies
├── .env.example                    # Local environment template
├── .gitignore                      # Protects secrets and caches
├── .streamlit/
│   ├── config.toml                 # Theme + server config
│   └── secrets.toml.example        # Streamlit Cloud/local secrets template
├── tests/
│   ├── test_api_client.py          # Parsing, cost, retries, error mapping
│   ├── test_chat_manager.py        # Conversations, prompts, history, totals
│   └── test_app.py                 # AppTest UI flows with mocked Gemini
└── README.md
```

---

## 🚀 Quick Start (Local)

### Prerequisites

- Python **3.10+** (tested on Python 3.14.11)
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
- Internet access for live Gemini replies

### 1. Install dependencies

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your API key

Copy the template:

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Alternative for a local Streamlit secrets file:

```bash
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
```

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
```

**Key priority:** `st.secrets["GEMINI_API_KEY"]` → `GEMINI_API_KEY` environment variable (loaded from `.env`) → app shows setup help.

> 🔐 Never commit `.env` or `.streamlit/secrets.toml`. Both are already in `.gitignore`.

### 3. Run

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

### 4. Try it

- Pick **Budget**, **Language**, and **Trip Days** in the sidebar.
- Adjust **Temperature** and **Max Tokens** if you like.
- Ask: *“Plan a 2-day Madurai trip with temples and local food.”*
- Check the assistant’s plan cards, the **View Tour Plan JSON** expander, and the **Cost Tracker** in the sidebar.

---

## ☁️ Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository (without `.env` or real secrets).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **Create app** → choose the repository, branch, and `app.py` as the entry point.
4. Open **Advanced settings → Secrets** and paste:

   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"

   # Optional overrides
   # GEMINI_MODEL = "gemini-3.5-flash-lite"
   # GEMINI_FALLBACK_MODEL = "gemini-3.1-flash-lite"  # set "" or "none" to disable
   # GEMINI_INPUT_PRICE_PER_1M_USD = 0.30
   # GEMINI_OUTPUT_PRICE_PER_1M_USD = 2.50
   # USD_TO_INR = 88.0
   ```

5. Choose a supported Python version (3.12 is a safe choice), then click **Deploy**.
6. If the key is missing or invalid, the app still loads and shows a friendly setup/error message — it will not crash.

**Deployment checklist**

- [ ] `.env` and `.streamlit/secrets.toml` are not committed
- [ ] `GEMINI_API_KEY` is set in Streamlit app secrets
- [ ] `requirements.txt` installs cleanly
- [ ] Entry point is `app.py`
- [ ] App loads on a phone-width screen

---

## 🎯 Objective Mapping Table

| # | Objective | Implementation | Where |
| --- | --- | --- | --- |
| 1 | **Integrate Gemini with secure authentication** | Official `google-genai` SDK; `st.secrets` first, `.env`/env fallback; no key in code; friendly missing-key/auth messages | `api_client.py` → `resolve_api_key()`, `_create_sdk_client()`, `generate_tour_guide()` |
| 2 | **Manage conversations and custom instructions** | Multiple stored conversations, sidebar history, New/Clear/Delete, title auto-naming, last-12-message window; Budget, Language, Trip Days, Show Food Spots also? feed the system prompt | `chat_manager.py`; `app.py` → `render_sidebar()`, `submit_prompt()` |
| 3 | **Structured responses, error handling, cost tracking** | Pydantic `GuideResponse` + JSON MIME schema; normalised plan + food-spot contract; typed errors, bounded retries, automatic 503 fallback, rollback + Retry; usage metadata priced per answering model → ₹ estimate and session totals | `api_client.py`; `chat_manager.py` → `Conversation.usage`, `total_usage()`; `app.py` → Cost Tracker |
| 4 | **Clean chat UI + deployment readiness** | Chat bubbles, avatars, quick prompts, plan cards, food spot cards with Google review links, raw JSON, responsive CSS, large buttons, mobile sidebar auto-collapse; pinned requirements + secrets template + cloud steps | `app.py`, `.streamlit/`, `requirements.txt`, this README |

---

## 🧾 Structured JSON Contract

Gemini must return **only** this shape (enforced with `response_mime_type="application/json"` and a Pydantic schema):

```json
{
  "reply": "Vanakkam! I've planned two easy days in Madurai with temples and local food.",
  "tour_plan": [
    {
      "day": 1,
      "place": "Meenakshi Amman Temple",
      "timing": "6:00 AM - 10:00 AM",
      "cost": "₹500 including breakfast",
      "food": "Kari dosa and jigarthanda"
    },
    {
      "day": 2,
      "place": "Thirumalai Nayakkar Mahal",
      "timing": "9:00 AM - 12:00 PM",
      "cost": "₹400 including local travel",
      "food": "Parotta and salna"
    }
  ],
  "food_spots": [
    {
      "shop_name": "Murugan Idli Shop",
      "famous_food": "Idli and Jigarthanda",
      "approx_rating": 4.5,
      "place": "Madurai"
    },
    {
      "shop_name": "Konar Mess",
      "famous_food": "Kari Dosa",
      "approx_rating": 4.3,
      "place": "Madurai"
    }
  ]
}
```

**Contract rules**

- `reply` — friendly answer in the chosen language; plain text/light markdown, never raw JSON.
- `tour_plan` — `[]` for ordinary questions; populated only for itinerary/trip-plan requests.
- Each plan object always has exactly: `day`, `place`, `timing`, `cost`, `food`.
- `food_spots` — 3–4 real food spots near the place the traveller asks about, each with exactly `shop_name`, `famous_food`, `approx_rating` (1.0–5.0, approximate), and `place`. With **Show Food Spots also?** ticked, Gemini fills it on every reply; otherwise it fills it for place questions and uses `[]` for greetings without place context.
- The app renders `food_spots` under **🍽️ Top Food Spots Near This Place** with a **Check Google Reviews** link to `https://www.google.com/maps/search/?api=1&query=<shop name + place name>` (URL-encoded).
- The server **renumbers days from 1** and trims the plan to the selected **Trip Days** (1–3).
- Blank plan fields receive safe fallbacks (`Tamil Nadu`, `Flexible`, `Cost not specified`, `Local Tamil Nadu food`); blank shop names are skipped and ratings are rounded/clamped to 1.0–5.0.
- Older payloads without `food_spots` still validate and default to an empty list.
- If the reply is malformed/empty, the app shows a friendly structured-response error instead of crashing.
- Assistant turns are stored back into history in this same JSON shape, so follow-up questions stay consistent.

---

## 🛡️ Error Handling

| Failure | User sees | What happens |
| --- | --- | --- |
| No API key | Setup banner + “API key is missing” | Prompt is not sent; user message rolled back; Retry available |
| Invalid/expired key | “Couldn’t sign in to Gemini…” | No pointless retries |
| Rate limit / quota (429) | “Rate limit or quota reached… press Retry” | Retried once with backoff, then friendly error |
| Server error (503 / model overloaded) | Reply usually still succeeds | Primary model retried, then automatic fallback to `gemini-3.1-flash-lite`; friendly “short break” message only if both models stay busy |
| Other server/network error (5xx) | “Gemini is taking a short break…” / “Couldn’t connect…” | Bounded retry, then friendly error |
| Offline / DNS / SSL | “Couldn’t connect… check internet” | Friendly error, Retry available |
| Timeout | “Gemini took too long…” | Friendly error, Retry available |
| Unknown model (404) | “Couldn’t find the configured model…” | Suggests checking `GEMINI_MODEL` |
| Blocked content | Travel-focused guidance message | No retry loop |
| Max-token truncation | “Increase Max Tokens…” | Explains the 500+ recommendation |
| Malformed JSON | “Unexpected tour-plan format…” | No retry loop; asks to try again |
| Unexpected bug | Generic friendly message | Logged server-side, no stack trace in UI |

**Safety design**

- Only **transient** failures (429, 5xx, network/timeout) are retried, with a short exponential delay and a cap of one retry by default.
- If the primary model still returns **503 / UNAVAILABLE** after its retry, the app automatically tries `gemini-3.1-flash-lite` with the same retry policy. Other failures (auth, invalid request, rate limit, malformed JSON) do **not** trigger fallback.
- Structured-output and safety failures are **not** blindly retried.
- The SDK’s hidden retries are disabled so the app controls attempts, delay, and messaging.
- On failure, the unanswered user turn is removed from stored history, keeping every saved user turn paired with an assistant reply.
- The failed prompt is shown in a bubble with **Try Again**, so nothing is lost.

---

## 💰 Cost Tracking

The **Cost Tracker** sidebar shows:

- **Total Tokens** across all chats in the session
- **Total Cost (₹)**
- Input/output token split, chat count, USD→INR rate, and an “estimated” warning when needed

Per assistant message, a small meta line shows:

```text
1,000 tokens (in 800 + out 200) · ₹0.0651
```

### How it is calculated

```text
input_cost_usd  = prompt_tokens     / 1,000,000 × input_price_per_1M
output_cost_usd = completion_tokens / 1,000,000 × output_price_per_1M
cost_inr        = (input_cost_usd + output_cost_usd) × USD_TO_INR
```

Default assumptions (all overridable by environment variables):

| Setting | Default | Notes |
| --- | --- | --- |
| Primary model | `gemini-3.5-flash-lite` | **$0.30** input / **$2.50** output per 1M tokens |
| Fallback model | `gemini-3.1-flash-lite` | Used on 503/overloaded; **$0.25** input / **$1.50** output per 1M tokens |
| USD → INR | **₹88.00** | Configurable with `USD_TO_INR` |

Examples:
- Primary model: 800 input + 200 output tokens → `$0.00074` → **₹0.0651**.
- Fallback model: 800 input + 200 output tokens → `$0.00050` → **₹0.0440**.

**Notes**

- Each reply is priced with the rates of the model that **actually answered** (`result.model`), so fallback replies are not overcharged.
- Token counts come from Gemini’s `usage_metadata` when available.
- Thinking tokens (`thoughts_token_count`) are billed as output tokens. Gemini 3.5 Flash-Lite runs at the **minimal thinking level**, and the app sets this explicitly so the 100–1000 token budget is mostly spent on the JSON answer. The legacy 2.5 Flash path disables thinking with `thinking_budget=0`.
- Explicit `GEMINI_INPUT_PRICE_PER_1M_USD` / `GEMINI_OUTPUT_PRICE_PER_1M_USD` overrides apply to every model.
- If usage metadata is missing, the app makes a **clearly-labelled local estimate** (English ~4 chars/token; Tamil script uses a denser ratio).
- Prices and FX are estimates, not billing statements. Update the environment values if Gemini pricing or exchange rates change.
- “Total” covers every conversation in the current browser session; clearing one chat removes only that chat’s usage.

---

## ⚡ Token & Performance Optimisation

- **Bounded history:** only the last 12 messages (~6 exchanges) are sent, with orphaned model turns dropped.
- **Single system prompt:** persona + custom instructions + JSON rules are sent separately from chat history.
- **Compact assistant history:** stored replies are serialised as minified JSON.
- **Structured output:** prevents prose wrappers and makes plans directly renderable.
- **Minimal thinking** for `gemini-3.5-flash-lite`, so the output budget is mostly spent on the answer.
- **Automatic fallback** to `gemini-3.1-flash-lite` on 503 keeps demos working during Google capacity spikes, with no extra user action.
- **Max Tokens slider (100–1000)** caps each response; default 700, with a warning below 400 for multi-day plans.
- **Plan trimming:** extra generated days are removed and day numbers normalised before display.
- **Short replies:** the prompt asks for 2–5 sentences and no duplicated itinerary details when a plan is present.

---

## 🧪 Testing

Run the full suite:

```bash
python -m unittest discover -s tests -v
```

**84 tests** currently cover:

| Test file | Coverage |
| --- | --- |
| `tests/test_api_client.py` | JSON contract parsing, food-spot parsing/rating normalisation/backward compatibility, fences, day trimming/renumbering, cost math, model-specific pricing, env pricing, secret priority, model/fallback resolution, 503 fallback and its cost, usage fallback, thinking tokens, retries, error mapping, missing key |
| `tests/test_chat_manager.py` | Message validation, titles, rollback, multi-chat switching/deleting/clearing, bounded/alternating history, prompts including Food Spots mode, session totals, export safety |
| `tests/test_app.py` | Empty state, missing-key error + Retry, successful reply + plan cards + metrics, food spot section + Google review URLs, Show Food Spots checkbox wiring, follow-up context, settings wiring, Clear Chat, New Chat, rate-limit/unexpected failures |

No real API key is needed: tests inject a fake SDK client and patch `api_client` at the module boundary. Streamlit UI tests use `streamlit.testing.v1.AppTest`.

---

## 🔧 Configuration Reference

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | ✅ | — | Gemini API key (Streamlit secret or environment) |
| `GEMINI_MODEL` | ❌ | `gemini-3.5-flash-lite` | Primary Gemini model name |
| `GEMINI_FALLBACK_MODEL` | ❌ | `gemini-3.1-flash-lite` | Fallback model tried when the primary returns 503/overloaded; set to `""` or `none` to disable |
| `GEMINI_INPUT_PRICE_PER_1M_USD` | ❌ | `0.30` | Input price estimate |
| `GEMINI_OUTPUT_PRICE_PER_1M_USD` | ❌ | `2.50` | Output price estimate |
| `USD_TO_INR` | ❌ | `88.0` | Currency conversion for the ₹ tracker |

UI defaults:

| Setting | Default | Range |
| --- | --- | --- |
| Budget | Medium | Low / Medium / High |
| Language | Tanglish | Tamil / English / Tanglish |
| Trip Days | 2 | 1 / 2 / 3 |
| Show Food Spots also? | Unchecked (automatic for place questions) | On / Off |
| Temperature | 0.50 | 0.00–1.00, step 0.05 |
| Max Tokens | 700 | 100–1000, step 50 |

---

## 🧠 5 Viva Questions

### 1. How is the Gemini API key stored and loaded securely?

The key is **never hardcoded**. `resolve_api_key()` checks `st.secrets["GEMINI_API_KEY"]` first (best for Streamlit Community Cloud), then falls back to the `GEMINI_API_KEY` environment variable loaded from a local `.env` by `python-dotenv`. `.env` and `.streamlit/secrets.toml` are git-ignored, and the UI only shows whether a key exists, never the key itself. If no key is found, the app shows setup instructions instead of making a request or crashing.

### 2. Why use a structured JSON response instead of plain text?

A fixed contract (`reply` + `tour_plan` + `food_spots`) makes the response reliable and testable. Gemini is called with `response_mime_type="application/json"` and a Pydantic `GuideResponse` schema, so the app can validate every field with Pydantic rather than relying on fragile string/regex parsing. Validated plans render as consistent cards and raw JSON, food spots render as cards with Google review links, and malformed output raises a typed `StructuredResponseError` and shows a friendly message. Day numbers are renumbered and plans are trimmed to the selected trip length.

### 3. How does the app manage conversations without unbounded token growth?

`ChatManager` stores multiple `Conversation` objects in Streamlit session state. Each has its own messages, title, timestamps, and usage. The sidebar lists conversations and supports switching, New Chat, Clear Chat, and Delete Chat (always keeping at least one). When calling Gemini, `get_api_contents()` sends only the **last 12 messages**, starts on a user turn, merges consecutive same-role turns, and serialises assistant turns as compact JSON. The system prompt is sent separately, not repeated inside history. Together with `max_output_tokens` and minimal thinking, this bounds prompt and output cost.

### 4. What happens when the Gemini API fails?

Errors are translated into user-safe, typed exceptions such as `MissingAPIKeyError`, `AuthenticationError`, `RateLimitError`, `NetworkError`, and `StructuredResponseError`. Only transient failures (429, 5xx, network/timeout) are retried with backoff; deterministic failures are not. The app catches `TourGuideError` (and any unexpected exception as a last resort), removes the unanswered user message from stored history, and shows a friendly error with a **Try Again** button. This keeps history valid and the UI stable — no Streamlit stack traces or crashes.

### 5. How are tokens and cost in ₹ calculated?

After each call, `_extract_usage()` reads Gemini’s `usage_metadata` (prompt, candidates, thoughts, total). Completion tokens include thinking tokens because they are billed as output. Cost is:

`(prompt/1M × input_price) + (completion/1M × output_price)`, then multiplied by `USD_TO_INR`.

Defaults are $0.30/1M input, $2.50/1M output, and ₹88/USD, all configurable via environment variables. If metadata is missing, the app uses a clearly-labelled local character-based estimate. Per-message usage is stored on the assistant message, and the Cost Tracker sums usage across every conversation in the session.

---

## 📌 Notes & Limitations

- **Costs are estimates**, based on list prices and a configurable FX rate — not a Google bill.
- Conversations live in **Streamlit session state**; they reset when the browser session ends. A database could be added for persistence.
- The app shows approximate timings/prices and warns users to verify before travelling.
- The live Gemini call requires a valid key and internet access; this repository’s automated tests do not.
- Theme colours live in `.streamlit/config.toml` and the CSS block in `app.py`.

---

## 🛠️ Troubleshooting

| Problem | Fix |
| --- | --- |
| “API key is missing” | Add `GEMINI_API_KEY` to `.env` (local) or Streamlit secrets (cloud), then refresh |
| “Couldn’t sign in to Gemini” | Check the key is active and has Gemini API access |
| “Rate limit or quota reached” | Wait a minute, retry, or check your Gemini plan/quota |
| “Gemini is taking a short break…” | Google’s primary model is overloaded. The app auto-tries `gemini-3.1-flash-lite`; if both stay busy, wait a minute and press **Retry**, and make sure `GEMINI_FALLBACK_MODEL` is not disabled |
| Truncated multi-day plan | Raise **Max Tokens** to 500–900 and retry |
| Mobile sidebar covers content | Tap the collapse arrow; the app starts with it collapsed where supported |
| `ModuleNotFoundError` | Activate the virtual environment and reinstall with `pip install -r requirements.txt` |
| Old conversation title in sidebar | Send another message or start a new chat; the label refreshes with message count |

---

Built with ❤️ for Tamil Nadu travel — **Streamlit + Google Gemini**.
