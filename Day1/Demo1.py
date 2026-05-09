# 1. Call the Anthropic API and print token usage
import anthropic
client = anthropic.Anthropic(api_key="your-key")

response = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=200,
    system="You are a helpful assistant.",
    messages=[{"role": "user", "content": "Explain attention in one sentence."}]
)
print(response.content[0].text)
print("Input tokens:", response.usage.input_tokens)
print("Output tokens:", response.usage.output_tokens)

# 2. Try embeddings with sentence-transformers
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')
words = ["king", "queen", "cat", "dog", "Python", "pizza"]
embeddings = model.encode(words)

# cosine similarity between king and queen
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("king↔queen:", round(cosine_sim(embeddings[0], embeddings[1]), 3))
print("king↔cat:  ", round(cosine_sim(embeddings[0], embeddings[2]), 3))
print("king↔Python:", round(cosine_sim(embeddings[0], embeddings[4]), 3))