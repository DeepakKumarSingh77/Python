# Memory Type 1 — In-Context Memory

################################################
###############################################
###############################################


# WAY 1: Manual memory (full history)

from anthropic import Anthropic

client = Anthropic(api_key="your-api-key")

history = []  # memory store


def chat(user_message: str) -> str:
    global history

    history.append({"role": "user", "content": user_message})

    response = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=500,
        system="You are an AI interview coach.",
        messages=history
    )

    reply = response.content[0].text

    history.append({"role": "assistant", "content": reply})

    return reply


# Usage
print(chat("Hi, my name is Deepak"))
print(chat("What is RAG?"))
print(chat("What was my name?"))  # ✅ remembers

######################################################
#####################################################
######################################################


# WAY 2: Windowed memory (last N messages)

from collections import deque
from anthropic import Anthropic

client = Anthropic(api_key="your-api-key")

history = deque(maxlen=20)  # keeps last 20 messages


def chat_windowed(user_message: str) -> str:
    history.append({"role": "user", "content": user_message})

    response = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=500,
        system="You are an AI interview coach.",
        messages=list(history)
    )

    reply = response.content[0].text

    history.append({"role": "assistant", "content": reply})

    return reply


# Usage
print(chat_windowed("Hi, my name is Deepak"))
print(chat_windowed("What is RAG?"))
print(chat_windowed("What was my name?"))  # ✅ works (within window)

######################################################
#####################################################
######################################################

# WAY 3: LangChain memory (clean abstraction)

from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationChain
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(
    model="claude-3-haiku-20240307",
    api_key="your-api-key"
)

memory = ConversationBufferWindowMemory(k=10)  # last 10 turns

chain = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

# Usage
print(chain.predict(input="Hi, my name is Deepak"))
print(chain.predict(input="What is RAG?"))
print(chain.predict(input="What was my name?"))  # ✅ remembers
