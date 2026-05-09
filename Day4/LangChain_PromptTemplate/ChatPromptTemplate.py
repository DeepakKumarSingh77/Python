# =========================================
# CHAT PROMPT TEMPLATE EXAMPLE - LANGCHAIN
# =========================================

# Install:
# pip install langchain langchain-core langchain-anthropic

# =========================================
# 1. IMPORTS
# =========================================

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_anthropic import ChatAnthropic


# =========================================
# 2. CREATE CHAT PROMPT TEMPLATE
# =========================================

chat_template = ChatPromptTemplate.from_messages([

    # System Message
    (
        "system",
        """
You are an expert AI interview coach for Cognizant Ace.

User: {user_name}
Level: {user_level}
Topic: {topic}

Extra Instructions:
{extra_instructions}
"""
    ),

    # Human Message
    (
        "human",
        "{user_message}"
    )
])


# =========================================
# 3. FORMAT MESSAGES
# =========================================

messages = chat_template.format_messages(

    user_name="Deepak",
    user_level="Intermediate",
    topic="RAG & Retrieval",

    extra_instructions="""
Use beginner-friendly explanations
and include simple code examples.
""",

    user_message="Explain chunking strategies"
)


# =========================================
# 4. PRINT FORMATTED MESSAGES
# =========================================

print("===== FORMATTED MESSAGES =====\n")

for msg in messages:
    print(msg)
    print()


# =========================================
# 5. CREATE LLM MODEL
# =========================================

# Add your Anthropic API key first:
# set ANTHROPIC_API_KEY=your_key   (Windows)
# export ANTHROPIC_API_KEY=your_key (Mac/Linux)

llm = ChatAnthropic(
    model="claude-3-haiku-20240307"
)


# =========================================
# 6. CREATE CHAIN
# =========================================

chain = chat_template | llm


# =========================================
# 7. RUN CHAIN
# =========================================

result = chain.invoke({

    "user_name": "Deepak",

    "user_level": "Intermediate",

    "topic": "RAG",

    "extra_instructions": "Include a simple code snippet.",

    "user_message": "What are chunking strategies?"
})


# =========================================
# 8. PRINT AI RESPONSE
# =========================================

print("\n===== AI RESPONSE =====\n")

print(result.content)


# =========================================
# 9. CHAT HISTORY EXAMPLE
# =========================================

chat_with_history = ChatPromptTemplate.from_messages([

    (
        "system",
        "You are an AI interview coach. User: {name}"
    ),

    # Chat History Placeholder
    MessagesPlaceholder(variable_name="history"),

    (
        "human",
        "{input}"
    )
])


# Example History
history = [

    ("human", "Hello"),

    ("ai", "Hi! How can I help you?"),

    ("human", "Explain RAG")
]


# Format Messages with History
history_messages = chat_with_history.format_messages(

    name="Deepak",

    history=history,

    input="Now explain vector databases"
)


# =========================================
# 10. PRINT HISTORY MESSAGES
# =========================================

print("\n===== CHAT HISTORY =====\n")

for msg in history_messages:
    print(msg)
    print()