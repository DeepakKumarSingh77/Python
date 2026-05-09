# Complete ReAct Agent Example

from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
import math

# --- 1. Define tools ---

@tool
def search_web(query: str) -> str:
    """Search for current facts, news, or data."""
    fake_data = {
        "capital of Australia": "Canberra",
        "population of Canberra": "467000",
        "India GDP 2024": "3.9 trillion USD",
    }

    for key, val in fake_data.items():
        if key.lower() in query.lower():
            return val

    return "No results found. Try a different query."


@tool
def calculator(expression: str) -> str:
    """Evaluate math expressions safely."""
    try:
        result = eval(expression, {"__builtins__": {}}, vars(math))
        return str(round(result, 2))
    except Exception as e:
        return f"Math error: {e}"


tools = [search_web, calculator]

# --- 2. Create LLM + Agent ---

llm = ChatAnthropic(
    model="claude-3-haiku-20240307",  # updated valid model name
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

# --- 3. Run it ---

result = executor.invoke({
    "input": "What is the population of the capital of Australia divided by 47?"
})

print(result["output"])