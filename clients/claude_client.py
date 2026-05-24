import json
import logging
import os
from typing import Any

import anthropic

from state_bench.client import BaseLLMClient

logger = logging.getLogger(__name__)


class ClaudeLLMClient(BaseLLMClient):
    """LLM client that routes to the Anthropic API."""

    def __init__(self, model: str, api_key: str):
        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key)

    @classmethod
    def from_env(cls):
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        return cls(model=model, api_key=api_key)

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def model_name(self) -> str:
        return self.model

    def complete_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 4096,
        temperature: float | None = None,
    ) -> str:
        system_prompt = None
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            else:
                chat_messages.append({"role": msg["role"], "content": msg["content"]})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": chat_messages,
            "max_tokens": max_tokens,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if temperature is not None:
            kwargs["temperature"] = temperature

        response = self._client.messages.create(**kwargs)
        return response.content[0].text if response.content else ""

    def complete_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        messages = [{"role": "user", "content": prompt + "\n\nRespond with valid JSON only."}]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = self._client.messages.create(**kwargs)
        text = response.content[0].text if response.content else "{}"
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text
            if text.endswith("```"):
                text = text[:-3].strip()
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
        messages = []
        for item in input:
            if isinstance(item, dict) and "role" in item:
                messages.append({"role": item["role"], "content": item.get("content", "")})

        anthropic_tools = []
        for tool in tools:
            if tool.get("type") == "function":
                func = tool["function"]
                anthropic_tools.append({
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {}),
                })
            elif "name" in tool:
                anthropic_tools.append({
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("parameters", {}),
                })

        kwargs: dict[str, Any] = {
            "model": self.model,
            "system": instructions,
            "messages": messages,
            "max_tokens": max_tokens,
            "tools": anthropic_tools,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature

        response = self._client.messages.create(**kwargs)
        return _MessageAdapter(response)


class _MessageAdapter:
    """Adapts an Anthropic message response to look like a Responses API result."""

    def __init__(self, response):
        self.id = response.id
        self.status = "complete" if response.stop_reason == "end_turn" else "incomplete"
        self.incomplete_details = None
        self.usage = response.usage

        self.text = ""
        self.tool_calls = []
        for block in response.content:
            if block.type == "text":
                self.text = block.text
            elif block.type == "tool_use":
                self.tool_calls.append(_ToolCallAdapter(
                    name=block.name,
                    arguments=block.input if isinstance(block.input, dict) else {},
                ))

    @property
    def output_text(self):
        return self.text


class _ToolCallAdapter:
    def __init__(self, name: str, arguments: dict):
        self.name = name
        self.arguments = arguments
