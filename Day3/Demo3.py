# ✅ Correct MongoDB Memory Implementation

# pip install pymongo anthropic

from pymongo import MongoClient
from datetime import datetime
from anthropic import Anthropic

# --- Setup clients ---

client = Anthropic(api_key="your-api-key")

mongo = MongoClient("mongodb://localhost:27017/")
db = mongo["interview_app"]
messages_col = db["messages"]

# --- Save message ---

def save_message(session_id: str, role: str, content: str):
    """Save message to MongoDB."""

    messages_col.insert_one({
        "session_id": session_id,
        "role": role,
        "content": content,
        "timestamp": datetime.utcnow()
    })


# --- Get history ---

def get_history(session_id: str, last_n: int = 10) -> list:
    """Fetch last N messages for a session."""

    cursor = (
        messages_col
        .find(
            {"session_id": session_id},
            {"_id": 0, "role": 1, "content": 1, "timestamp": 1}
        )
        .sort("timestamp", -1)   # newest first
        .limit(last_n)
    )

    messages = list(cursor)
    messages.reverse()  # oldest → newest (LLM expects this)

    # Strip timestamp before sending to LLM
    return [{"role": m["role"], "content": m["content"]} for m in messages]


# --- Chat function ---

def chat_with_mongo_memory(session_id: str, user_msg: str) -> str:
    """Full chat turn with MongoDB memory."""

    # 1. Save user input
    save_message(session_id, "user", user_msg)

    # 2. Fetch history
    history = get_history(session_id, last_n=10)

    # 3. Call LLM
    response = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=500,
        system="You are an AI interview coach.",
        messages=history
    )

    reply = response.content[0].text

    # 4. Save assistant reply
    save_message(session_id, "assistant", reply)

    return reply


# --- Example usage ---

session_id = "deepak_001"

chat_with_mongo_memory(session_id, "Hi, my name is Deepak")
chat_with_mongo_memory(session_id, "I am preparing for Cognizant Ace")

result = chat_with_mongo_memory(session_id, "What was my name?")
print(result)  # ✅ "Your name is Deepak"


# --- Bonus: Query across sessions ---

rag_questions = messages_col.count_documents({
    "session_id": "deepak_001",
    "role": "user",
    "content": {
        "$regex": "RAG",
        "$options": "i"  # case-insensitive
    }
})

print("RAG questions asked:", rag_questions)