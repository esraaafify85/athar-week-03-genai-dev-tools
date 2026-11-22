import argparse
import os
import sys

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

# USD per 1 million tokens. Prices change often, so check them against the
# provider's pricing page before trusting the numbers (Gemini's free tier costs $0).
PRICES = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
}

SYSTEM_PROMPT = "You are a patient teacher. Answer clearly and keep it short."
TEMPLATE = "Explain {topic} to a {audience} in under 150 words."


def count_tokens(text, model):
    """Count tokens with tiktoken. For non-OpenAI models this is only an estimate."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("o200k_base")
    return len(enc.encode(text))


def count_message_tokens(messages, model):
    # roughly 4 extra tokens per message for the role and separators
    return sum(count_tokens(m["content"], model) + 4 for m in messages)


def get_price(model):
    if model not in PRICES:
        print(f"Warning: no price for '{model}' in PRICES, costs will show as 0.")
    return PRICES.get(model, {"input": 0.0, "output": 0.0})


def print_cost_table(prompt_tokens, completion_tokens, model, estimated=False):
    price = get_price(model)
    input_cost = prompt_tokens * price["input"] / 1_000_000
    output_cost = completion_tokens * price["output"] / 1_000_000
    note = " (estimated with tiktoken)" if estimated else ""
    print(f"\nToken usage and cost for {model}{note}")
    print(f"{'Prompt tokens':<20}{prompt_tokens:>12}")
    print(f"{'Completion tokens':<20}{completion_tokens:>12}")
    print(f"{'Total tokens':<20}{prompt_tokens + completion_tokens:>12}")
    print(f"{'Input cost':<20}{f'${input_cost:.6f}':>12}")
    print(f"{'Output cost':<20}{f'${output_cost:.6f}':>12}")
    print(f"{'Total cost':<20}{f'${input_cost + output_cost:.6f}':>12}")


def run_stream(client, model, messages):
    """Print the reply as it arrives and return (text, usage or None)."""
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
    )
    parts = []
    usage = None
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if chunk.choices and chunk.choices[0].delta.content:
            piece = chunk.choices[0].delta.content
            parts.append(piece)
            print(piece, end="", flush=True)
    print()
    return "".join(parts), usage


def main():
    parser = argparse.ArgumentParser(description="Call a chat model and report token use and cost.")
    parser.add_argument("topic", help="what to explain, e.g. 'recursion'")
    parser.add_argument("--audience", default="beginner programmer")
    parser.add_argument("--stream", action="store_true", help="print tokens as they arrive")
    parser.add_argument("--estimate", action="store_true", help="show estimated input cost before the call")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("LLM_API_KEY")
    model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    if not api_key:
        sys.exit("Error: LLM_API_KEY is not set. Copy .env.example to .env and add your key.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TEMPLATE.format(topic=args.topic, audience=args.audience)},
    ]

    if args.estimate:
        tokens = count_message_tokens(messages, model)
        cost = tokens * get_price(model)["input"] / 1_000_000
        print(f"Estimated prompt tokens: {tokens}, estimated input cost: ${cost:.6f}\n")

    client = OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL") or None)
    try:
        if args.stream:
            text, usage = run_stream(client, model, messages)
        else:
            resp = client.chat.completions.create(model=model, messages=messages)
            text, usage = resp.choices[0].message.content, resp.usage
            print(text)
    except OpenAIError as e:
        sys.exit(f"Error: API call failed ({e})")

    if usage:
        print_cost_table(usage.prompt_tokens, usage.completion_tokens, model)
    else:
        print_cost_table(count_message_tokens(messages, model), count_tokens(text, model), model, estimated=True)


if __name__ == "__main__":
    main()
