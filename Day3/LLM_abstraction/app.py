# app.py

from llm_client import LLMClient

llm = LLMClient()

# --- Normal response ---

response = llm.chat(
    messages=[{"role": "user", "content": "Explain RAG in 2 sentences."}],
    system="You are an AI teacher."
)

print(response.text)
print(f"Provider: {response.provider}")
print(f"Tokens: {response.input_tokens} in / {response.output_tokens} out")


# --- Streaming response ---

print("\nStreaming:\n")

for token in llm.stream(
    messages=[{"role": "user", "content": "Explain attention in simple terms."}],
    system="You are an AI teacher."
):
    print(token, end="", flush=True)