import json
from typing import Any

from state_bench.agents.base import AgentToolCallRequest, AgentTurnResponse, BaseAgent


class ClaudeAgent(BaseAgent):
    def __init__(self, client, system_prompt, tools, tool_handlers, runtime_context=None, **kwargs):
        super().__init__(runtime_context=runtime_context)
        self.client = client
        self.system_prompt = system_prompt

    def convert_tools_for_provider(self, tools):
        converted = []
        for tool in tools:
            if "name" in tool:
                converted.append({
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("parameters", {}),
                })
        return converted

    def _build_messages(self, conversation):
        messages = []
        tc_counter = 0
        for msg in conversation:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls")

            if role == "assistant" and tool_calls:
                blocks = []
                if content:
                    blocks.append({"type": "text", "text": content})
                tc_ids = []
                for tc in tool_calls:
                    tc_id = f"toolu_{tc_counter:04d}"
                    tc_counter += 1
                    tc_ids.append(tc_id)
                    blocks.append({
                        "type": "tool_use",
                        "id": tc_id,
                        "name": tc["name"],
                        "input": tc.get("arguments", {}),
                    })
                messages.append({"role": "assistant", "content": blocks})

                result_blocks = []
                for i, tc in enumerate(tool_calls):
                    result_blocks.append({
                        "type": "tool_result",
                        "tool_use_id": tc_ids[i],
                        "content": json.dumps(tc.get("result", ""))[:2000],
                    })
                messages.append({"role": "user", "content": result_blocks})
                continue

            if role == "tool":
                continue

            if role == "system":
                continue

            messages.append({"role": role, "content": content or ""})
        return messages

    def generate_next_turn(self, *, system_prompt, conversation, tools):
        messages = self._build_messages(conversation)
        converted_tools = self.convert_tools_for_provider(tools)

        kwargs: dict[str, Any] = {
            "model": self.client.model,
            "system": system_prompt,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": 0,
        }
        if converted_tools:
            kwargs["tools"] = converted_tools

        response = self.client._client.messages.create(**kwargs)

        usage = response.usage
        if usage:
            self.add_token_usage(
                input_tokens=getattr(usage, "input_tokens", None),
                output_tokens=getattr(usage, "output_tokens", None),
            )

        text = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text = block.text
            elif block.type == "tool_use":
                args = block.input if isinstance(block.input, dict) else {}
                tool_calls.append(AgentToolCallRequest(name=block.name, arguments=args))

        return AgentTurnResponse(text=text, tool_calls=tool_calls)
