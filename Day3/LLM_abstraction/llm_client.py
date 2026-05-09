# llm_client.py

from dataclasses import dataclass
from typing import Iterator, List, Dict

import anthropic
from openai import OpenAI

from config import LLM_PROVIDER, LLM_MODEL, ANTHROPIC_API_KEY, OPENAI_API_KEY


# --- Unified response object ---

@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    provider: str


# --- Client abstraction ---

class LLMClient:
    """One client that works with multiple providers."""

    def __init__(self):
        self.provider = LLM_PROVIDER
        self.model = LLM_MODEL[self.provider]

        if self.provider == "anthropic":
            self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        elif self.provider == "openai":
            self.client = OpenAI(api_key=OPENAI_API_KEY)

        else:
            raise ValueError(f"Unknown provider: {self.provider}")


    # --- Standard chat ---

    def chat(self, messages: List[Dict], system: str = "", max_tokens: int = 500) -> LLMResponse:
        if self.provider == "anthropic":
            return self._call_anthropic(messages, system, max_tokens)

        elif self.provider == "openai":
            return self._call_openai(messages, system, max_tokens)


    def _call_anthropic(self, messages, system, max_tokens):
        r = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages
        )

        return LLMResponse(
            text=r.content[0].text,
            input_tokens=r.usage.input_tokens,
            output_tokens=r.usage.output_tokens,
            provider="anthropic"
        )


    def _call_openai(self, messages, system, max_tokens):
        all_messages = [{"role": "system", "content": system}] + messages

        r = self.client.chat.completions.create(
            model=self.model,
            messages=all_messages,
            max_tokens=max_tokens
        )

        return LLMResponse(
            text=r.choices[0].message.content,
            input_tokens=r.usage.prompt_tokens,
            output_tokens=r.usage.completion_tokens,
            provider="openai"
        )


    # --- Streaming (token-by-token) ---

    def stream(self, messages: List[Dict], system: str = "") -> Iterator[str]:
        if self.provider == "anthropic":
            with self.client.messages.stream(
                model=self.model,
                max_tokens=500,
                system=system,
                messages=messages
            ) as stream:
                for text in stream.text_stream:
                    yield text

        elif self.provider == "openai":
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}] + messages,
                stream=True
            )

            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta