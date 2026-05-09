# =========================================
# LCEL PIPELINE PATTERN - LANGCHAIN
# =========================================

# Install:
# pip install langchain langchain-core langchain-anthropic

# =========================================
# 1. IMPORTS
# =========================================

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import RunnableLambda

from langchain_anthropic import ChatAnthropic


# =========================================
# 2. CREATE LLM
# =========================================

llm = ChatAnthropic(
    model="claude-3-haiku-20240307"
)


# =========================================
# 3. OUTPUT PARSER
# =========================================

# Converts AIMessage → normal string
parser = StrOutputParser()


# =========================================
# 4. SIMPLE CHAT TEMPLATE
# =========================================

template = ChatPromptTemplate.from_messages([

    (
        "system",
        "You are an AI teacher. Level: {level}"
    ),

    (
        "human",
        "{question}"
    )
])


# =========================================
# 5. CREATE SIMPLE CHAIN
# =========================================

chain = template | llm | parser


# =========================================
# 6. RUN SIMPLE CHAIN
# =========================================

result = chain.invoke({

    "level": "beginner",

    "question": "What is RAG?"
})


# =========================================
# 7. PRINT RESULT
# =========================================

print("===== SIMPLE CHAIN OUTPUT =====\n")

print(result)


# =========================================
# 8. CREATE CUSTOM FUNCTION
# =========================================

def build_input(state: dict) -> dict:
    """
    Transform raw state into template variables
    """

    return {

        "level": state["user_level"],

        "topic": state["current_topic"],

        "memory": "\n".join(
            state.get("retrieved_memory", [])
        ),

        "question": state["user_message"]
    }


# =========================================
# 9. STATE-AWARE TEMPLATE
# =========================================

state_aware_template = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are an expert AI interview coach.

Level: {level}

Topic: {topic}

Past Context:
{memory}
"""
    ),

    (
        "human",
        "{question}"
    )
])


# =========================================
# 10. FULL LCEL PIPELINE
# =========================================

full_chain = (

    RunnableLambda(build_input)

    | state_aware_template

    | llm

    | parser
)


# =========================================
# 11. RUN FULL PIPELINE
# =========================================

result = full_chain.invoke({

    "user_level": "Intermediate",

    "current_topic": "RAG",

    "retrieved_memory": [
        "User studied embeddings yesterday"
    ],

    "user_message": "Explain chunking"
})


# =========================================
# 12. PRINT FINAL RESULT
# =========================================

print("\n===== FULL CHAIN OUTPUT =====\n")

print(result)