import atexit
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

PROJECT_ROOT = Path(__file__).resolve().parent

# ── Model config ─────────────────────────────────────────────────────────────
# KEY INSIGHT: Mem0 runs its OWN internal LLM calls (~4-6k tokens each) to
# extract memories. We must use a model with a HIGH TPM limit for that work.
#
# Current Groq free-tier TPM limits (verified May 2026):
#   llama-3.1-8b-instant    → 250K TPM  ← chat replies (short turns)
#   llama-3.3-70b-versatile → 300K TPM  ← Mem0 extraction (large prompts)
#
# Using 70B for Mem0 extraction means its ~6k token prompts are a tiny
# fraction of the 300K budget — rate limit errors disappear entirely.
MEM0_EXTRACT_MODEL = "llama-3.3-70b-versatile"  # high TPM — Mem0 internals
CHAT_MODEL         = "llama-3.1-8b-instant"      # fast — actual chat replies

os.environ.setdefault("MEM0_DIR", str(PROJECT_ROOT / ".mem0"))
os.environ.setdefault("MEM0_TELEMETRY", "False")
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from mem0 import Memory  # noqa: E402

# ── Mem0 config ───────────────────────────────────────────────────────────────
MEM0_CONFIG = {
    "llm": {
        "provider": "groq",
        "config": {
            "model": MEM0_EXTRACT_MODEL,
            "temperature": 0.1,
            "max_tokens": 500,  # cap Mem0 extraction output; reduces token usage
        },
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "mem0_interview_prep",
            "embedding_model_dims": 768,
            "path": str(PROJECT_ROOT / "qdrant_data"),
        },
    },
    "embedder": {
        "provider": "gemini",
        "config": {
            "model": "models/gemini-embedding-001",
            "embedding_dims": 768,
        },
    },
}

# ── System prompt (kept short to minimise chat-model token usage) ─────────────
SYSTEM_PROMPT = """\
You are an AI interview prep coach. Use the candidate memories below to \
personalise your questions, skip already-covered topics, and focus on weak areas.

Candidate memories:
{memories}

Either (a) ask the next tailored interview question, or \
(b) evaluate the candidate's latest answer with concise, actionable feedback."""

# ── LangChain chain ───────────────────────────────────────────────────────────
CHAIN = (
    ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    | ChatGroq(model=CHAT_MODEL, temperature=0.3, max_tokens=600)
    | StrOutputParser()
)

# ── Initialise Mem0 ───────────────────────────────────────────────────────────
try:
    MEMORY = Memory.from_config(MEM0_CONFIG)
    MEMORY_INIT_ERROR = None
except Exception as exc:
    MEMORY = None
    MEMORY_INIT_ERROR = exc


# ── Helpers ───────────────────────────────────────────────────────────────────
def _format_memories(search_results) -> str:
    items = (
        search_results.get("results", [])
        if isinstance(search_results, dict)
        else search_results
    )
    lines = [
        f"- {item['memory']}"
        for item in items
        if isinstance(item, dict) and item.get("memory")
    ]
    return "\n".join(lines) if lines else "(no prior memories yet)"


def _close_memory() -> None:
    if MEMORY is None:
        return
    for close_fn in [
        lambda: MEMORY.vector_store.client.close(),
        lambda: MEMORY.close(),
    ]:
        try:
            close_fn()
        except Exception:
            pass


atexit.register(_close_memory)


# ── Public API ────────────────────────────────────────────────────────────────
def chat(user_id: str, user_message: str) -> str:
    """Retrieve memories → generate reply → persist the exchange."""
    if MEMORY is None:
        return f"⚠️ Setup error — could not initialise Mem0:\n\n`{MEMORY_INIT_ERROR}`"

    # 1. Retrieve relevant memories (non-fatal if search fails)
    try:
        search_results = MEMORY.search(
            query=user_message,
            filters={"user_id": user_id},
            limit=5,
        )
    except Exception as exc:
        print(f"[mem0] search failed (non-fatal): {exc}")
        search_results = {"results": []}

    # 2. Generate reply via LangChain
    try:
        reply = CHAIN.invoke(
            {
                "memories": _format_memories(search_results),
                "question": user_message,
            }
        )
    except Exception as exc:
        return f"⚠️ LLM error generating reply: {exc}"

    # 3. Persist the exchange so memories accumulate (non-fatal if fails)
    try:
        MEMORY.add(
            [
                {"role": "user",      "content": user_message},
                {"role": "assistant", "content": reply},
            ],
            user_id=user_id,
        )
    except Exception as exc:
        print(f"[mem0] add failed — memory NOT saved this turn: {exc}")

    return reply


def get_all_memories(user_id: str):
    if MEMORY is None:
        return {"error": str(MEMORY_INIT_ERROR), "results": []}
    try:
        return MEMORY.get_all(filters={"user_id": user_id})
    except Exception as exc:
        return {"error": str(exc), "results": []}

