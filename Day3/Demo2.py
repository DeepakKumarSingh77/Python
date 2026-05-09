# Correct Redis Memory Implementation

# pip install redis anthropic

import redis
import json
from datetime import datetime
from anthropic import Anthropic

# --- Setup clients ---

client = Anthropic(api_key="your-api-key")

r = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True
)

# --- Save message to Redis ---

def save_message(session_id: str, role: str, content: str):
    """Save one message to Redis list."""
    
    message = json.dumps({
        "role": role,
        "content": content,
        "timestamp": datetime.now().isoformat()
    })

    key = f"chat:{session_id}"

    r.rpush(key, message)           # append message
    r.expire(key, 86400 * 7)        # expire after 7 days


# --- Fetch chat history ---

def get_history(session_id: str, last_n: int = 10) -> list:
    """Fetch last N messages for this session."""

    key = f"chat:{session_id}"

    raw_messages = r.lrange(key, -last_n, -1)

    messages = []
    for item in raw_messages:
        msg = json.loads(item)
        messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    return messages


# --- Main chat function ---

def chat_with_redis_memory(session_id: str, user_msg: str) -> str:
    """Full chat turn with Redis memory."""

    # 1. Save user input
    save_message(session_id, "user", user_msg)

    # 2. Load recent history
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

chat_with_redis_memory(session_id, "Hi, my name is Deepak")
chat_with_redis_memory(session_id, "I am preparing for Cognizant Ace")

result = chat_with_redis_memory(session_id, "What was my name?")
print(result)  # ✅ "Your name is Deepak"