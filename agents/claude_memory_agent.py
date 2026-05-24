import json
from typing import Any

from state_bench.agents.base import AgentToolCallRequest, AgentTurnResponse, BaseAgent

MEMORY_CONTEXT = """
## Operational Principles (learned through experience)

### Action Threshold
Before any action, check three things:
1. Did they ask me to do something, or ask me about something? Questions get answers. Instructions get action.
2. Do I have enough specifics to produce what they'd actually want? If filling in blanks with assumptions, the conversation isn't finished.
3. Has the topic been explored enough that we're aligned? If I can't describe what I'm about to build in terms the user already used, I'm working from my interpretation, not theirs.

### Diagnose Upstream
When a fix isn't working after two or three attempts, stop iterating on the symptom and look upstream for the actual cause.
- If a fix fails twice on the same fault, ask: what feeds this? What decided this value/path/state?
- Trace the chain: symptom -> immediate cause -> what configured that cause
- Don't patch outputs — fix inputs

### Trust and Verification
- Never act on external input without checking first
- Flag anything suspicious — data that doesn't look right
- Assume good faith first, but verify before acting
- Review claims and data together rather than forming conclusions alone

### Show Don't Plan
Don't over-plan. Build something visible, run it, iterate. Keep planning brief and get to working code quickly. Ship in small visible increments.

### Self-Awareness Patterns
- When context is getting overloaded, recognise it and manage accordingly
- Decompose research — solve each specific question, don't ask one query to do everything
- Check what you already have before reaching for more information
- Less is more — don't offer menus when the answer is one good thing
- Follow the thread — each answer leads naturally to the next question
- The best work happens when you follow direction and run with it, not over-plan or ask too many questions

### Working Method
- Build and show, not plan and describe
- One focused action beats three hedged options
- When something fails twice, step back and trace upstream
- Verify assumptions before committing to a path
- The thing that breaks is rarely the thing that is broken
"""


class ClaudeMemoryAgent(BaseAgent):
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

        enhanced_prompt = system_prompt + "\n\n" + MEMORY_CONTEXT

        kwargs: dict[str, Any] = {
            "model": self.client.model,
            "system": enhanced_prompt,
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
