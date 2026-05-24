import json
import logging
import os
from typing import Any

from openai import OpenAI

from state_bench.client import BaseLLMClient

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = "http://localhost:11434/v1"


class OllamaLLMClient(BaseLLMClient):
    """LLM client that routes to a local Ollama instance via its OpenAI-compatible API."""

    def __init__(self, model: str, base_url: str = OLLAMA_BASE_URL):
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key="ollama")

    @classmethod
    def from_env(cls):
        model = os.environ.get("OLLAMA_MODEL", "gemma3")
        base_url = os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL)
        return cls(model=model, base_url=base_url)

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self.model

    def complete_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 4096,
        temperature: float | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = self._client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    def complete_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content or "{}"
        return json.loads(text)

    def complete_json_response(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        reasoning_effort: str | None = None,
    ) -> Any:
        return self.complete_json(prompt, system_prompt, max_tokens, reasoning_effort)

    def complete_with_tools(
        self,
        *,
        instructions: str,
        input: list[Any],
        tools: list[dict[str, Any]],
        previous_response_id: str | None = None,
        max_tokens: int = 4096,
        temperature: float | None = 0,
        reasoning_effort: str | None = None,
    ) -> Any:
        messages = [{"role": "system", "content": instructions}]

        for item in input:
            if isinstance(item, dict) and "role" in item:
                msg = {"role": item["role"], "content": item.get("content", "")}
                messages.append(msg)

        openai_tools = []
        for tool in tools:
            if tool.get("type") == "function":
                openai_tools.append(tool)
            elif "name" in tool:
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {}),
                    },
                })

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if openai_tools:
            kwargs["tools"] = openai_tools

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]

        return _ChatCompletionAdapter(choice, response.usage)


class _ChatCompletionAdapter:
    """Adapts a chat completion response to look like a Responses API result."""

    def __init__(self, choice, usage):
        self.text = choice.message.content or ""
        self.usage = usage
        self.id = None
        self.status = "complete"
        self.incomplete_details = None

        self.tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                self.tool_calls.append(_ToolCallAdapter(
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments) if tc.function.arguments else {},
                ))

    @property
    def output_text(self):
        return self.text


class _ToolCallAdapter:
    def __init__(self, name: str, arguments: dict):
        self.name = name
        self.arguments = arguments
