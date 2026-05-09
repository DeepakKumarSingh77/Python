from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_groq import ChatGroq

from dotenv import load_dotenv
load_dotenv()

import asyncio

import asyncio

async def main():
    client=MultiServerMCPClient(
        {
            "math":{
                "command":"python",
                "args":["mathserver.py"], ## Ensure correct absolute path
                "transport":"stdio",
            
            },
            "weather": {
                "url": "http://localhost:8000/mcp",  # Ensure server is running here
                "transport": "streamable_http",
            }

        }
    )

    import os
    os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")

    tools=await client.get_tools()
    model = ChatGroq(model="llama-3.3-70b-versatile")
    agent = create_agent(
    model,
    tools,
    system_prompt=(
        "You are an AI agent with access to tools.\n\n"
        "RULES:\n"
        "1. For multi-step math like '(3 + 5) x 12' → use the calculate(expression='(3+5)*12') tool.\n"
        "2. NEVER nest one tool call inside another.\n"
        "3. ALWAYS call one tool at a time and wait for its result.\n"
        "4. For weather → call get_weather(location=...).\n"
        "5. NEVER answer from memory when a tool exists.\n"
    )
)

    math_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "what's (3 + 5) x 12?"}]}
    )

    print("Math response:", math_response['messages'][-1].content)

    weather_tool = [t for t in tools if t.name == "get_weather"][0]

    weather_response = await weather_tool.ainvoke(
        {"location": "California"}
     )

    if isinstance(weather_response, list):
        print("Weather response:", weather_response[0]['text'])
    else:
        print("Weather response:", weather_response)

asyncio.run(main())