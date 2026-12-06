"""Stateless OpenAI Responses translation for the shared generation session."""
from time import time
from uuid import uuid4

from .runtime import InferenceError


def messages_from(body):
    supported = {"model", "input", "instructions", "max_output_tokens", "stream", "store",
                 "tools", "include", "previous_response_id", "background"}
    supported.update({"tool_choice", "parallel_tool_calls"})
    unknown = sorted(set(body) - supported)
    if unknown:
        raise InferenceError(f"Unsupported Responses options: {', '.join(unknown)}.")
    for key, unset in (("store", False), ("background", False), ("previous_response_id", None)):
        if key in body and body[key] != unset and body[key] is not None:
            raise InferenceError(f"{key} is not supported by the local Responses API.")
    if body.get("include") not in (None, [], ["reasoning.encrypted_content"]):
        raise InferenceError("Requested Responses include fields are unsupported.")
    value = body.get("input")
    if isinstance(value, str):
        value = [{"role": "user", "content": value}]
    if not isinstance(value, list) or not value:
        raise InferenceError("input must be text or a non-empty list of messages.")
    messages = []
    instructions = body.get("instructions")
    if instructions is not None:
        if not isinstance(instructions, str):
            raise InferenceError("instructions must be text.")
        messages.append({"role": "system", "content": instructions})
    for message in value:
        if not isinstance(message, dict):
            raise InferenceError("Send message or function input objects.")
        kind = message.get("type", "message")
        if kind == "function_call":
            call = {"id": message.get("call_id"), "type": "function",
                    "function": {"name": message.get("name"), "arguments": message.get("arguments")}}
            if messages and messages[-1]["role"] == "assistant":
                messages[-1].setdefault("tool_calls", []).append(call)
            else:
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            continue
        if kind == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": message.get("call_id"),
                             "content": message.get("output")})
            continue
        if kind != "message":
            raise InferenceError("Only messages, function calls, and function results are supported.")
        role = message.get("role")
        if role not in ("user", "assistant", "system", "developer"):
            raise InferenceError("Unsupported input message role.")
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for item in content:
                kind = item.get("type") if isinstance(item, dict) else None
                if (kind == "input_text" or (kind == "output_text" and role == "assistant")) and isinstance(item.get("text"), str):
                    parts.append({"type": "text", "text": item["text"]})
                elif kind == "input_image" and role == "user" and not item.get("file_id"):
                    url = item.get("image_url")
                    if not isinstance(url, str) or not url.startswith("data:image/"):
                        raise InferenceError("Use an inline image data URL. Remote URLs and file IDs are unsupported.")
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    raise InferenceError("Only text and inline user image inputs are supported.")
            content = parts
        elif not isinstance(content, str):
            raise InferenceError("Message content must be text or a list of content parts.")
        messages.append({"role": "system" if role == "developer" else role, "content": content})
    return messages


def output_text(text):
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}


class Response:
    def __init__(self, model, max_tokens, instructions, tools):
        self.id = f"resp_{uuid4().hex}"
        self.item_id = f"msg_{uuid4().hex}"
        self.model = model
        self.created = int(time())
        self.max_tokens = max_tokens
        self.instructions = instructions
        self.text = []
        self.calls = []
        self.tools = tools
        self.sequence = 0

    def item(self, status, content):
        return {"id": self.item_id, "type": "message", "role": "assistant", "status": status,
                "content": content}

    def call_item(self, call, status="completed", arguments=None):
        return {"id": "fc_" + call.id.removeprefix("call_"), "type": "function_call",
                "call_id": call.id, "status": status, "name": call.name,
                "arguments": call.arguments if arguments is None else arguments}

    def object(self, status="in_progress", result=None, error=None):
        output, usage, incomplete = [], None, None
        if result is not None:
            if self.text or not self.calls:
                output.append(self.item(status, [output_text("".join(self.text))]))
            output.extend(self.call_item(call) for call in self.calls)
            if result.prompt_tokens is not None and result.completion_tokens is not None:
                usage = {"input_tokens": result.prompt_tokens, "input_tokens_details": {"cached_tokens": 0},
                         "output_tokens": result.completion_tokens, "output_tokens_details": {"reasoning_tokens": 0},
                         "total_tokens": result.prompt_tokens + result.completion_tokens}
            if status == "incomplete":
                incomplete = {"reason": "max_output_tokens"}
        return {"id": self.id, "object": "response", "created_at": self.created, "model": self.model,
                "status": status, "output": output, "usage": usage, "error": error,
                "incomplete_details": incomplete, "instructions": self.instructions,
                "max_output_tokens": self.max_tokens, "store": False, "background": False,
                "metadata": {}, "parallel_tool_calls": self.tools.parallel,
                "tool_choice": ({"type": "function", "name": self.tools.required_name}
                                if self.tools.required_name else self.tools.choice),
                "tools": [dict(definition["function"], type="function") for definition in self.tools.definitions]}

    def frame(self, event_name, **fields):
        event = dict(type=event_name, sequence_number=self.sequence, **fields)
        self.sequence += 1
        return event
