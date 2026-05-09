# pip install chromadb sentence-transformers anthropic

import chromadb
from sentence_transformers import SentenceTransformer
from datetime import datetime
from anthropic import Anthropic

# --- Setup ---

# Embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Chroma persistent DB
chroma = chromadb.PersistentClient(path="./memory_db")
collection = chroma.get_or_create_collection("conversation_memory")

# LLM client
ai_client = Anthropic(api_key="your-api-key")


# --- Save to vector memory ---

def save_to_vector_memory(session_id: str, text: str):
    """Embed and store a message in vector DB."""

    vector = embed_model.encode(text).tolist()

    collection.add(
        embeddings=[vector],
        documents=[text],
        metadatas=[{
            "session_id": session_id,
            "timestamp": datetime.now().isoformat()
        }],
        ids=[f"{session_id}_{datetime.now().timestamp()}"]
    )


# --- Retrieve relevant memory ---

def retrieve_relevant_memory(query: str, session_id: str, top_k: int = 3) -> str:
    """Find most relevant past messages."""

    query_vector = embed_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where={"session_id": session_id}
    )

    memories = results["documents"][0] if results["documents"] else []

    if not memories:
        return ""

    return "Relevant past context:\n" + "\n".join(f"- {m}" for m in memories)


# --- Chat with vector memory ---

def chat_with_vector_memory(session_id: str, user_msg: str) -> str:
    """Full chat turn with semantic memory."""

    # 1. Retrieve relevant past memories
    memory_context = retrieve_relevant_memory(user_msg, session_id)

    # 2. Build system prompt
    system = "You are an AI interview coach."

    if memory_context:
        system += f"\n\n{memory_context}"

    # 3. Call LLM
    response = ai_client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=500,
        system=system,
        messages=[{"role": "user", "content": user_msg}]
    )

    reply = response.content[0].text

    # 4. Store both messages for future retrieval
    save_to_vector_memory(session_id, f"User: {user_msg}")
    save_to_vector_memory(session_id, f"Assistant: {reply}")

    return reply


# --- Example usage ---

session_id = "deepak"

# Past sessions (long-term memory)
chat_with_vector_memory(session_id, "I struggle with system design questions")
chat_with_vector_memory(session_id, "I prefer visual explanations with diagrams")
chat_with_vector_memory(session_id, "I have 2 years of Python experience")

# New session (fresh, but still remembers semantically)
response = chat_with_vector_memory(
    session_id,
    "Explain distributed systems to me"
)

print(response)