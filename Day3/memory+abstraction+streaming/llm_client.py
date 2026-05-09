# llm_client.py

import anthropic
from openai import OpenAI
from typing import Iterator

from config import LLM_PROVIDER, LLM_MODEL, ANTHROPIC_API_KEY, OPENAI_API_KEY


class LLMClient:
    def __init__(self):
        self.provider = LLM_PROVIDER
        self.model = LLM_MODEL[self.provider]

        if self.provider == "anthropic":
            self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        else:
            self.client = OpenAI(api_key=OPENAI_API_KEY)


    def chat(self, messages, system=""):
        if self.provider == "anthropic":
            r = self.client.messages.create(
                model=self.model,
                max_tokens=600,
                system=system,
                messages=messages
            )
            return r.content[0].text

        else:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}] + messages,
                max_tokens=600
            )
            return r.choices[0].message.content


    def stream(self, messages, system="") -> Iterator[str]:
        if self.provider == "anthropic":
            with self.client.messages.stream(
                model=self.model,
                max_tokens=600,
                system=system,
                messages=messages
            ) as stream:
                for text in stream.text_stream:
                    yield text

        else:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}] + messages,
                stream=True
            )

            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta