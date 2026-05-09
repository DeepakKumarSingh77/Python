# day1_evening.py
# Run: pip install anthropic openai

import anthropic
import openai
import time

ANTHROPIC_KEY = "sk-ant-..."   # your key
OPENAI_KEY    = "sk-..."       # your key

# ─────────────────────────────────────────────
# PART 1: Non-streaming — side by side
# ─────────────────────────────────────────────

def call_anthropic(prompt: str) -> dict:
    client = anthropic.Anthropic(api_key=ANTHROPIC_KEY)
    t0 = time.time()

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",   # fastest + cheapest Claude
        max_tokens=300,
        system="You are a concise AI teacher. Explain clearly in 2-3 sentences.",
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "provider":    "Anthropic (Claude Haiku)",
        "text":        response.content[0].text,
        "input_tok":   response.usage.input_tokens,
        "output_tok":  response.usage.output_tokens,
        "cost_usd":    response.usage.input_tokens  * 0.00000025 +
                       response.usage.output_tokens * 0.00000125,
        "latency_s":   round(time.time() - t0, 2),
    }


def call_openai(prompt: str) -> dict:
    client = openai.OpenAI(api_key=OPENAI_KEY)
    t0 = time.time()

    response = client.chat.completions.create(
        model="gpt-4o-mini",                 # fastest + cheapest GPT
        max_tokens=300,
        messages=[
            {"role": "system",  "content": "You are a concise AI teacher. Explain clearly in 2-3 sentences."},
            {"role": "user",    "content": prompt}
        ]
    )

    return {
        "provider":    "OpenAI (GPT-4o-mini)",
        "text":        response.choices[0].message.content,
        "input_tok":   response.usage.prompt_tokens,
        "output_tok":  response.usage.completion_tokens,
        "cost_usd":    response.usage.prompt_tokens     * 0.00000015 +
                       response.usage.completion_tokens * 0.00000060,
        "latency_s":   round(time.time() - t0, 2),
    }


def print_result(r: dict):
    print(f"\n{'─'*50}")
    print(f"Provider : {r['provider']}")
    print(f"Latency  : {r['latency_s']}s")
    print(f"Tokens   : {r['input_tok']} in / {r['output_tok']} out")
    print(f"Cost     : ${r['cost_usd']:.6f}")
    print(f"Response :\n{r['text']}")


# ─────────────────────────────────────────────
# PART 2: Streaming — both providers
# ─────────────────────────────────────────────

def stream_anthropic(prompt: str):
    client = anthropic.Anthropic(api_key=ANTHROPIC_KEY)
    print("\n── Anthropic stream ──")
    t0 = time.time()
    total_out = 0

    with client.messages.stream(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        system="You are a concise AI teacher.",
        messages=[{"role": "user", "content": prompt}]
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)   # tokens appear as they arrive
            total_out += 1

    print(f"\n[Stream done: {round(time.time()-t0,2)}s, ~{total_out} chunks]")


def stream_openai(prompt: str):
    client = openai.OpenAI(api_key=OPENAI_KEY)
    print("\n── OpenAI stream ──")
    t0 = time.time()
    total_out = 0

    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=300,
        stream=True,                          # ← the only difference
        messages=[
            {"role": "system",  "content": "You are a concise AI teacher."},
            {"role": "user",    "content": prompt}
        ]
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
            total_out += 1

    print(f"\n[Stream done: {round(time.time()-t0,2)}s, ~{total_out} chunks]")


# ─────────────────────────────────────────────
# PART 3: Token counting BEFORE sending
# ─────────────────────────────────────────────

def count_tokens_before_sending():
    """
    Critical for production — check if you'll overflow the context
    window BEFORE making the expensive API call.
    """
    client = anthropic.Anthropic(api_key=ANTHROPIC_KEY)

    big_document = "word " * 5000       # simulate a large RAG document

    # Anthropic's token counting endpoint (free, no generation)
    response = client.messages.count_tokens(
        model="claude-haiku-4-5-20251001",
        system="You are a helpful assistant.",
        messages=[{"role": "user", "content": big_document}]
    )
    print(f"\nToken count (before sending): {response.input_tokens}")
    print(f"Context limit (Haiku):        200,000")
    print(f"Fits:                         {response.input_tokens < 200_000}")


# ─────────────────────────────────────────────
# PART 4: Prompting techniques demo
# ─────────────────────────────────────────────

def prompting_demo():
    client = anthropic.Anthropic(api_key=ANTHROPIC_KEY)

    def ask(label: str, system: str, user: str):
        r = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            system=system,
            messages=[{"role": "user", "content": user}]
        )
        print(f"\n── {label} ──")
        print(f"Tokens: {r.usage.input_tokens} in / {r.usage.output_tokens} out")
        print(r.content[0].text)

    question = "Is 17 a prime number?"

    # Zero-shot — no examples, no reasoning
    ask("Zero-shot",
        "Answer the user's math question.",
        question)

    # Chain-of-thought — force reasoning
    ask("Chain-of-thought",
        "Answer the user's math question. Think step by step before giving your final answer.",
        question)

    # Few-shot — examples before the question
    few_shot_prompt = """
Is 4 a prime number?
Step 1: Check divisors of 4: 1, 2, 4. 
Step 2: 4 is divisible by 2, which is not 1 or 4 itself.
Answer: No, 4 is not prime.

Is 7 a prime number?
Step 1: Check divisors of 7: 1, 7. 
Step 2: No divisors other than 1 and itself.
Answer: Yes, 7 is prime.

""" + question
    ask("Few-shot CoT", "Answer math questions following the exact format of the examples.", few_shot_prompt)


# ─────────────────────────────────────────────
# RUN EVERYTHING
# ─────────────────────────────────────────────

if __name__ == "__main__":
    prompt = "What is the attention mechanism in transformers and why does it matter?"

    print("=" * 50)
    print("PART 1: Non-streaming comparison")
    print("=" * 50)
    r1 = call_anthropic(prompt)
    r2 = call_openai(prompt)
    print_result(r1)
    print_result(r2)

    # Compare side by side
    print("\n── COMPARISON ──")
    faster = r1 if r1["latency_s"] < r2["latency_s"] else r2
    cheaper = r1 if r1["cost_usd"] < r2["cost_usd"] else r2
    print(f"Faster : {faster['provider']} ({faster['latency_s']}s)")
    print(f"Cheaper: {cheaper['provider']} (${cheaper['cost_usd']:.6f})")

    print("\n" + "=" * 50)
    print("PART 2: Streaming comparison")
    print("=" * 50)
    stream_anthropic("Explain embeddings in 3 sentences.")
    stream_openai("Explain embeddings in 3 sentences.")

    print("\n" + "=" * 50)
    print("PART 3: Count tokens before sending")
    print("=" * 50)
    count_tokens_before_sending()

    print("\n" + "=" * 50)
    print("PART 4: Prompting techniques")
    print("=" * 50)
    prompting_demo()