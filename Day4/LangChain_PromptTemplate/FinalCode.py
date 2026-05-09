# =========================================
# STATE-AWARE PROMPTING EXAMPLE
# =========================================

# Install:
# pip install langchain langchain-core
# pip install langchain-anthropic anthropic

# =========================================
# 1. IMPORTS
# =========================================

from langchain_core.prompts import (
    ChatPromptTemplate,
    PromptTemplate
)

from langchain_core.output_parsers import (
    StrOutputParser
)

from langchain_anthropic import ChatAnthropic

from anthropic import Anthropic


# =========================================
# 2. CREATE LLM + PARSER
# =========================================

# Add your real API key here
API_KEY = "your_api_key_here"

llm = ChatAnthropic(

    model="claude-3-haiku-20240307",

    api_key=API_KEY
)

# Converts output into normal text
parser = StrOutputParser()


# =========================================
# 3. TEST 1 - BASIC PROMPT TEMPLATE
# =========================================

t1 = PromptTemplate(

    input_variables=["topic", "level"],

    template="""
Explain {topic} to a {level} developer
in 3 bullet points.
"""
)


# =========================================
# 4. CREATE CHAIN
# =========================================

chain1 = t1 | llm | parser


# =========================================
# 5. BEGINNER OUTPUT
# =========================================

print("===== BEGINNER OUTPUT =====\n")

result1 = chain1.invoke({

    "topic": "RAG",

    "level": "beginner"
})

print(result1)


# =========================================
# 6. SENIOR OUTPUT
# =========================================

print("\n===== SENIOR OUTPUT =====\n")

result2 = chain1.invoke({

    "topic": "RAG",

    "level": "senior"
})

print(result2)


# =========================================
# 7. STATE-AWARE SYSTEM PROMPT
# =========================================

def build_context(state):

    parts = [

        "You are an AI interview coach for Cognizant Ace."
    ]

    # Beginner instructions
    if state.get("level") == "beginner":

        parts.append(
            "Use simple language. No jargon."
        )

    # Advanced instructions
    else:

        parts.append(
            "Go deep on internals. Use technical terms."
        )

    # Add topic
    if state.get("topic"):

        parts.append(
            f"Focus on: {state['topic']}"
        )

    return "\n\n".join(parts)


# =========================================
# 8. CREATE STATES
# =========================================

state1 = {

    "level": "beginner",

    "topic": "RAG"
}

state2 = {

    "level": "advanced",

    "topic": "RAG"
}


# =========================================
# 9. CREATE ANTHROPIC CLIENT
# =========================================

client = Anthropic(
    api_key=API_KEY
)


# =========================================
# 10. RUN BOTH STATES
# =========================================

for state in [state1, state2]:

    # Build dynamic system prompt
    system_prompt = build_context(state)

    # Send request
    response = client.messages.create(

        model="claude-3-haiku-20240307",

        max_tokens=200,

        system=system_prompt,

        messages=[

            {
                "role": "user",

                "content": "Explain RAG in 2 sentences."
            }
        ]
    )

    # Print output
    print(f"\n===== {state['level'].upper()} OUTPUT =====\n")

    print(response.content[0].text)