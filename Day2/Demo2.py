# COMPLETE: Tools + LLM + ReAct Agent

from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
import math

# -----------------------------
# STEP 1: DEFINE TOOLS
# -----------------------------

@tool
def search_web(query: str) -> str:
    """
    Search the internet for current information.

    Use this for:
    - recent facts, news, prices, statistics
    - anything that may have changed recently

    Do NOT use for:
    - math calculations
    - logical reasoning
    """
    # Mock data (replace with real API later)
    fake_data = {
        "capital of Australia": "Canberra",
        "population of Canberra": "467000",
        "India GDP 2024": "3.9 trillion USD",
    }

    for key, val in fake_data.items():
        if key.lower() in query.lower():
            return val

    return f"Search result for: {query}"


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression.

    Use this for:
    - arithmetic calculations
    - numeric problem solving

    Input must be a valid Python expression like:
    '23 * 47 + 10'
    """
    try:
        result = eval(expression, {"__builtins__": {}}, vars(math))
        return str(round(result, 4))
    except Exception as e:
        return f"Error: {e}"


tools = [search_web, calculator]

# -----------------------------
# STEP 2: WHAT THE LLM SEES
# -----------------------------
# (You don't write JSON manually — LangChain converts tools into this internally)
#
# Example of what gets generated:
#
# {
#   "name": "search_web",
#   "description": "Search the internet for current information...",
#   "parameters": {
#       "query": {"type": "string"}
#   }
# }
#
# Same happens for calculator tool automatically.


# -----------------------------
# STEP 3: CREATE LLM + AGENT
# -----------------------------

llm = ChatAnthropic(
    model="claude-3-haiku-20240307",
    # api_key="your-api-key"
)

react_prompt = PromptTemplate.from_template("""
Answer the question using these tools:

{tools}

Tool names: {tool_names}

Format EXACTLY like this:

Thought: [your reasoning]
Action: [tool name]
Action Input: [tool input]
Observation: [result]

... (repeat as needed)

Thought: I now know the final answer
Final Answer: [your answer]

Question: {input}
{agent_scratchpad}
""")

agent = create_react_agent(llm, tools, react_prompt)

executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=8
)

# -----------------------------
# STEP 4: RUN
# -----------------------------

result = executor.invoke({
    "input": "What is the population of the capital of Australia divided by 47?"
})

print(result["output"])


# What This Gives You (Big Picture)

# This single script now does everything:

# ✅ Step 1 (Tools)
# You define capabilities using @tool
# Docstrings guide the LLM
# ✅ Step 2 (Schema)
# LangChain auto-converts tools → JSON schema
# That’s what the LLM actually reads
# ✅ Step 3 (Agent Brain)
# ReAct prompt teaches reasoning + tool usage
# ✅ Step 4 (Execution Loop)
# Agent thinks → calls tools → observes → repeats