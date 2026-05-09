import os
from langchain_core.prompts import PromptTemplate
from langchain_anthropic import ChatAnthropic

# 1. Setup the Template
template = PromptTemplate(
    input_variables=["topic", "level", "format"],
    template="""Explain {topic} to someone who is {level}. 
Use a {format} format. 
Be concise and include one practical example."""
)

# 2. Manual Formatting (String Output)
prompt_string = template.format(
    topic="RAG pipelines",
    level="intermediate",
    format="step-by-step"
)
print("--- Formatted String ---")
print(prompt_string)
print("\n")

# 3. Chaining with an LLM
# Note: Ensure your ANTHROPIC_API_KEY is set in your environment variables
os.environ["ANTHROPIC_API_KEY"] = "your-api-key-here"

llm = ChatAnthropic(model="claude-3-haiku-20240307")

# Create the chain using the pipe operator (|)
chain = template | llm

# Run the chain
result = chain.invoke({
    "topic": "embeddings",
    "level": "beginner",
    "format": "analogy"
})

print("--- AI Response ---")
print(result.content)