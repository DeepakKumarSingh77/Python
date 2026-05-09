# config.py

# Switch provider here
LLM_PROVIDER = "anthropic"  # or "openai"

LLM_MODEL = {
    "anthropic": "claude-3-haiku-20240307",
    "openai": "gpt-4o-mini"
}

ANTHROPIC_API_KEY = "your-anthropic-key"
OPENAI_API_KEY = "your-openai-key"

# MongoDB
MONGO_URI = "your_mongodb_uri"