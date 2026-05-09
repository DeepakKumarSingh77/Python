# server.py

import socketio
from memory import save, load
from llm_client import LLMClient

sio = socketio.Server(cors_allowed_origins="*")
app = socketio.WSGIApp(sio)

llm = LLMClient()

SYSTEM = (
    "You are an expert technical interviewer for Cognizant Ace. "
    "Ask tough questions about RAG, agents, and LLM architecture."
)


@sio.event
def connect(sid, environ):
    print("Client connected:", sid)


@sio.on("user_message")
def handle_message(sid, data):
    session_id = data["session_id"]
    user_msg = data["message"]

    # 1. Save user message
    save(session_id, "user", user_msg)

    # 2. Load history
    history = load(session_id, n=10)

    full_reply = ""

    # 3. Stream response
    for token in llm.stream(history, system=SYSTEM):
        sio.emit("token", {"text": token, "session_id": session_id}, to=sid)
        full_reply += token

    # 4. Save assistant reply
    save(session_id, "assistant", full_reply)

    sio.emit("stream_done", {"session_id": session_id}, to=sid)