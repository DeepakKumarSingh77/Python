# =========================================
# SIMPLE WORKING EXAMPLE OF DYNAMIC PROMPT
# =========================================

# Fake LLM function (simulating ChatGPT/API)
def fake_llm_chat(system, messages):
    print("=========== SYSTEM PROMPT ===========")
    print(system)

    print("\n=========== USER MESSAGE ===========")
    for msg in messages:
        print(f"{msg['role']}: {msg['content']}")

    print("\n=========== AI RESPONSE ===========")

    # Simulated response
    if "beginner" in system.lower():
        return "Sure! I will explain everything in a simple beginner-friendly way."

    elif "advanced" in system.lower():
        return "Let's dive deep into internals and optimization techniques."

    else:
        return "How can I help you?"


# =========================================
# FUNCTION TO BUILD DYNAMIC SYSTEM PROMPT
# =========================================

def build_system_prompt(user_state):

    parts = []

    # 1. Base identity
    parts.append(
        "You are an expert AI interview coach."
    )

    # 2. User name
    if user_state.get("name"):
        parts.append(
            f"User name: {user_state['name']}"
        )

    # 3. User level
    level = user_state.get("level")

    if level == "beginner":
        parts.append(
            "User is beginner. Explain concepts simply."
        )

    elif level == "advanced":
        parts.append(
            "User is advanced. Skip basics and explain deeply."
        )

    # 4. Current topic
    if user_state.get("current_topic"):
        parts.append(
            f"Current topic: {user_state['current_topic']}"
        )

    # 5. Previous conversation memory
    if user_state.get("past_context"):
        parts.append(
            f"Previous discussion: {user_state['past_context']}"
        )

    # Combine all parts into one big system prompt
    final_prompt = "\n".join(parts)

    return final_prompt


# =========================================
# USER STATE (LIVE DATA)
# =========================================

user_state = {
    "name": "Deepak",
    "level": "beginner",
    "current_topic": "Transformers and Attention",
    "past_context": "User already studied Neural Networks."
}


# =========================================
# BUILD SYSTEM PROMPT DYNAMICALLY
# =========================================

system_prompt = build_system_prompt(user_state)


# =========================================
# USER MESSAGE
# =========================================

messages = [
    {
        "role": "user",
        "content": "Explain self-attention"
    }
]


# =========================================
# SEND TO LLM
# =========================================

response = fake_llm_chat(
    system=system_prompt,
    messages=messages
)


# =========================================
# PRINT FINAL RESPONSE
# =========================================

print(response)