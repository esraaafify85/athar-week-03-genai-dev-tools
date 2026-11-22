# Week 03: Chat completion with token and cost analysis

`chat_cost.py` sends one question to a chat model and then prints how many tokens it used and what that cost in USD.

How it works:

- The messages are a fixed system instruction plus a user prompt built from a template: `"Explain {topic} to a {audience} in under 150 words."` Both placeholders come from the command line.
- `--stream` prints the reply as it arrives. Usage numbers are requested with `stream_options={"include_usage": True}`. If the provider doesn't send them, the script counts tokens with `tiktoken`, and the table says it's an estimate.
- `--estimate` counts the prompt tokens with `tiktoken` and prints the expected input cost before the call is made.
- Prices are in the `PRICES` dict at the top of the file, in USD per million tokens. I took them from the providers' pricing pages, but they change, so check before relying on them. On Gemini's free tier the real cost is $0.

`tiktoken` is OpenAI's tokenizer, so counts for Gemini or Llama models are only approximate. The usage numbers the API returns are the exact ones.

## Setup

I use Gemini through its OpenAI-compatible endpoint, which works with the official `openai` SDK. You can get a free key at https://aistudio.google.com/apikey.

```
python -m venv .venv
.venv\Scripts\activate        (Windows; source .venv/bin/activate on macOS / Linux)
pip install -r requirements.txt
copy .env.example .env
```

Put your key in `.env`. To use OpenAI instead, clear `LLM_BASE_URL` and set `LLM_MODEL=gpt-4o-mini`.

## Run

```
python chat_cost.py recursion
python chat_cost.py "HTTP caching" --audience "web developer" --stream --estimate
```

## Sample output

This is a streaming run with `gemini-3.5-flash-lite`. Gemini returned the usage numbers in the last chunk, so the table shows exact counts rather than tiktoken estimates.

```
> python chat_cost.py "HTTP caching" --audience "web developer" --stream --estimate
Estimated prompt tokens: 34, estimated input cost: $0.000010

HTTP caching is a way to save and reuse previously fetched web resources, reducing server load and speeding up page loads.

As a developer, you control this mainly through HTTP response headers:

*   **`Cache-Control`**: The most important header. It defines *who* can cache and *how long* (e.g., `max-age=3600` means cache for 1 hour). Directives like `no-cache` or `no-store` tell browsers not to save the file.
*   **Validation Headers (`ETag` and `Last-Modified`)**: When a cache expires, the browser asks the server, "Has this changed?" If not (`304 Not Modified`), the server sends a tiny response instead of the full file.

**Best Practice:** Cache static assets (images, fonts, hashed JS/CSS) aggressively with long expiration dates. Never cache sensitive dynamic data without proper validation.

Token usage and cost for gemini-3.5-flash-lite
Prompt tokens                 30
Completion tokens            196
Total tokens                 226
Input cost             $0.000009
Output cost            $0.000490
Total cost             $0.000499
```

The tiktoken estimate (34 tokens) was close to the real prompt count (30), even though tiktoken isn't Gemini's tokenizer.
