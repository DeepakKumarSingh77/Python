# config.py

# Change ONLY this to switch providers
LLM_PROVIDER = "anthropic"   # "openai"

# Models
LLM_MODEL = {
    "anthropic": "claude-3-haiku-20240307",
    "openai": "gpt-4o-mini"
}

# API keys
ANTHROPIC_API_KEY = "your-anthropic-key"
OPENAI_API_KEY = "your-openai-key"