# memory.py

from pymongo import MongoClient
from datetime import datetime
from config import MONGO_URI

mongo = MongoClient(MONGO_URI)
col = mongo["interview_app"]["messages"]

# Index for performance
col.create_index([("session_id", 1), ("timestamp", 1)])


def save(session_id: str, role: str, content: str):
    col.insert_one({
        "session_id": session_id,
        "role": role,
        "content": content,
        "timestamp": datetime.utcnow()
    })


def load(session_id: str, n: int = 10):
    docs = list(
        col.find(
            {"session_id": session_id},
            {"_id": 0, "role": 1, "content": 1}
        )
        .sort("timestamp", -1)
        .limit(n)
    )

    docs.reverse()
    return docs