# LANGCHAIN AGENT STATE PATTERN — COMPLETE CODE
# State-aware agent with TypedDict state

from typing import TypedDict, List, Optional
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage


# 1. Define your state schema — everything the agent knows
class AgentState(TypedDict):

    user_name: str
    user_level: str        # "beginner" | "intermediate" | "advanced"
    current_topic: str

    messages: List[dict]

    retrieved_docs: List[str]

    available_tools: List[str]

    task_step: str         # "explaining" | "testing" | "reviewing"

    past_errors: List[str]


# 2. Context builder — translates state to prompt
def build_context(state: AgentState) -> str:

    parts = [
        "You are an expert AI interview coach for Cognizant Ace."
    ]

    # User identity
    if state["user_name"]:

        parts.append(
            f"User: {state['user_name']}"
        )

    # Level-based instruction
    level_instructions = {

        "beginner":
        "Explain from scratch. Use analogies. Avoid jargon.",

        "intermediate":
        "Assume basic knowledge. Use code examples.",

        "advanced":
        "Skip basics. Go deep. Discuss tradeoffs and internals."
    }

    parts.append(
        level_instructions.get(
            state["user_level"],
            ""
        )
    )

    # Topic focus
    if state["current_topic"]:

        parts.append(
            f"Focus topic: {state['current_topic']}. "
            "Keep examples relevant."
        )

    # Task mode
    task_instructions = {

        "explaining":
        "Give a clear, structured explanation with a code example.",

        "testing":
        "Ask 3 hard technical questions. Do NOT reveal answers.",

        "reviewing":
        "Evaluate the user's answer. Be specific about gaps."
    }

    parts.append(
        task_instructions.get(
            state["task_step"],
            ""
        )
    )

    # RAG-retrieved knowledge
    if state["retrieved_docs"]:

        parts.append(
            "Reference material:\n"
            + "\n".join(
                f"- {d}"
                for d in state["retrieved_docs"]
            )
        )

    # Past errors — personalization
    if state["past_errors"]:

        parts.append(
            "Previous confusion to address: "
            + ", ".join(state["past_errors"])
        )

    # Available tools
    if state["available_tools"]:

        parts.append(
            "Available tools: "
            + ", ".join(state["available_tools"])
        )

    return "\n\n".join(parts)


# 3. Use it — prompt rebuilds every call
llm = ChatAnthropic(
    model="claude-3-haiku-20240307"
)


def run_agent(
    state: AgentState,
    user_message: str
) -> str:

    system_prompt = build_context(state)

    messages = state["messages"] + [
        {
            "role": "user",
            "content": user_message
        }
    ]

    response = llm.invoke(

        [SystemMessage(content=system_prompt)]

        + [

            HumanMessage(content=m["content"])

            for m in messages
        ]
    )

    return response.content


# Example — same question,
# two different states -> two different responses

state_beginner = AgentState(

    user_name="Deepak",

    user_level="beginner",

    current_topic="RAG",

    task_step="explaining",

    messages=[],

    retrieved_docs=[],

    available_tools=[],

    past_errors=[]
)

state_advanced = AgentState(

    user_name="Deepak",

    user_level="advanced",

    current_topic="RAG",

    task_step="testing",

    messages=[],

    retrieved_docs=[],

    available_tools=[],

    past_errors=[]
)

# Same question — completely different responses
# because state differs

r1 = run_agent(
    state_beginner,
    "Explain RAG to me"
)

r2 = run_agent(
    state_advanced,
    "Explain RAG to me"
)

print(r1)

print("\n" + "=" * 50 + "\n")

print(r2)