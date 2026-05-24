import json
from typing import Any

from state_bench.agents.base import AgentToolCallRequest, AgentTurnResponse, BaseAgent


class OllamaAgent(BaseAgent):
    def __init__(self, client, system_prompt, tools, tool_handlers, runtime_context=None, **kwargs):
        super().__init__(runtime_context=runtime_context)
        self.client = client
        self.system_prompt = system_prompt

    def convert_tools_for_provider(self, tools):
        converted = []
        for tool in tools:
            if tool.get("type") == "function":
                converted.append(tool)
            elif "name" in tool:
                converted.append({
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {}),
                    },
                })
        return converted

    def _build_messages(self, system_prompt, conversation):
        messages = [{"role": "system", "content": system_prompt}]
        for msg in conversation:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls")

            if role == "assistant" and tool_calls:
                tc_text = "\n".join(
                    f"[Called {tc['name']}({json.dumps(tc.get('arguments', {}))[:200]}) -> {json.dumps(tc.get('result', ''))[:200]}]"
                    for tc in tool_calls
                )
                content = f"{tc_text}\n{content}" if content else tc_text

            if role == "tool":
                continue

            messages.append({"role": role, "content": content or ""})
        return messages

    def generate_next_turn(self, *, system_prompt, conversation, tools):
        messages = self._build_messages(system_prompt, conversation)
        converted_tools = self.convert_tools_for_provider(tools)

        kwargs: dict[str, Any] = {
            "model": self.client.model,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": 0,
        }
        if converted_tools:
            kwargs["tools"] = converted_tools

        response = self.client._client.chat.completions.create(**kwargs)
        choice = response.choices[0]

        usage = response.usage
        if usage:
            self.add_token_usage(
                input_tokens=getattr(usage, "prompt_tokens", None),
                output_tokens=getattr(usage, "completion_tokens", None),
            )

        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                tool_calls.append(AgentToolCallRequest(name=tc.function.name, arguments=args))

        return AgentTurnResponse(text=choice.message.content or "", tool_calls=tool_calls)
