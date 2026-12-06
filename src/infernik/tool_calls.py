"""Shared client-executed function protocol and Qwen tool output decoder."""
from dataclasses import dataclass
import json
import re
from uuid import uuid4


class ToolError(RuntimeError):
    pass


NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
OPEN, CLOSE = "<tool_call>", "</tool_call>"
DECODER = json.JSONDecoder()


def load_object(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def invalid_number(value):
        raise ValueError(value)

    try:
        if not isinstance(text, str) or len(text.encode()) > 65536:
            raise ValueError("invalid argument length")
        value = json.loads(text, object_pairs_hook=unique, parse_constant=invalid_number)
        if not isinstance(value, dict):
            raise ValueError("expected object")
        # Also reject overflowing JSON numbers such as 1e999.
        json.dumps(value, allow_nan=False)
        return value
    except (ValueError, RecursionError) as exc:
        raise ToolError("Tool arguments must be a valid JSON object without duplicate keys.") from exc


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    def chat(self):
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}}


@dataclass(frozen=True)
class ToolRequest:
    definitions: tuple = ()
    choice: str = "none"
    required_name: str | None = None
    parallel: bool = True

    @property
    def enabled(self):
        return bool(self.definitions) and self.choice != "none"

    @property
    def allowed(self):
        return {self.required_name} if self.required_name else {tool["function"]["name"] for tool in self.definitions}

    @property
    def template_tools(self):
        return [tool for tool in self.definitions if tool["function"]["name"] in self.allowed] if self.enabled else None


def request_tools(body, *, responses=False):
    tools = body.get("tools")
    if tools is None:
        tools = []
    if not isinstance(tools, list) or len(tools) > 128:
        raise ToolError("tools must be a list of at most 128 function definitions.")
    definitions, seen = [], set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ToolError("Only client-executed function tools are supported.")
        function = tool if responses else tool.get("function")
        if not isinstance(function, dict):
            raise ToolError("Missing tool function definition.")
        name, desc, params = function.get("name"), function.get("description"), function.get("parameters")
        if not isinstance(name, str) or not NAME.fullmatch(name) or name in seen:
            raise ToolError("Tool names must be unique and contain 1–64 letters, digits, underscores, or dashes.")
        if desc is not None and not isinstance(desc, str):
            raise ToolError("A tool description must be text.")
        if params is not None and not isinstance(params, dict):
            raise ToolError("Tool parameters must be a JSON Schema object.")
        strict = function.get("strict")
        if strict is not None and type(strict) is not bool:
            raise ToolError("Tool strict must be a boolean.")
        seen.add(name)
        definition = {"name": name, "parameters": params if params is not None else {"type": "object", "properties": {}}}
        if strict:
            definition["strict"] = True
            strict_validator(definition)
        if desc is not None:
            definition["description"] = desc
        definitions.append({"type": "function", "function": definition})
    choice = body.get("tool_choice")
    if choice is None:
        choice = "auto" if tools else "none"
    required_name = None
    if isinstance(choice, dict):
        function = choice if responses else choice.get("function")
        required_name = function.get("name") if isinstance(function, dict) else None
        if choice.get("type") != "function" or not isinstance(required_name, str) or required_name not in seen:
            raise ToolError("Named tool_choice must select a supplied function.")
        choice = "required"
    if choice not in ("none", "auto", "required") or (choice == "required" and not tools):
        raise ToolError("Use tool_choice none, auto, required, or a supplied function.")
    parallel = body.get("parallel_tool_calls", True)
    if type(parallel) is not bool:
        raise ToolError("parallel_tool_calls must be a boolean.")
    return ToolRequest(tuple(definitions), choice, required_name, parallel)


def strict_validator(definition):
    try:
        from jsonschema import Draft202012Validator, SchemaError
        from referencing import Registry
    except ImportError as exc:
        raise ToolError("Strict tool validation requires infernik[runtime] with jsonschema installed.") from exc
    schema = definition["parameters"]
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ToolError(f"Invalid JSON Schema for function {definition['name']}.") from exc
    # Explicit empty registry does not fetch network references.
    return Draft202012Validator(schema, registry=Registry())


def validate_history(messages):
    """Validate call identity and consume every result once; do not execute it."""
    pending, used = set(), set()
    has_calls = False
    if not isinstance(messages, list):
        return False
    for message in messages:
        if not isinstance(message, dict):
            continue
        calls = message.get("tool_calls")
        if message.get("role") == "tool":
            ident = message.get("tool_call_id")
            if not isinstance(ident, str) or ident not in pending or not isinstance(message.get("content"), str):
                raise ToolError("A tool result must have text content and a matching pending tool_call_id.")
            pending.remove(ident)
        else:
            if pending:
                raise ToolError("Provide one result for each pending tool call before the next message.")
            if not calls:
                continue
            if message.get("role") != "assistant" or not isinstance(calls, list):
                raise ToolError("Only assistant messages can contain a list of tool calls.")
            has_calls = True
            for call in calls:
                function = call.get("function") if isinstance(call, dict) and call.get("type") == "function" else None
                if not isinstance(function, dict):
                    raise ToolError("Malformed historical function call.")
                ident, name = call.get("id"), function.get("name")
                if (not isinstance(ident, str) or not 1 <= len(ident) <= 200 or ident in used
                        or not isinstance(name, str) or not NAME.fullmatch(name)):
                    raise ToolError("Malformed or repeated historical tool call ID or name.")
                load_object(function.get("arguments"))
                used.add(ident)
                pending.add(ident)
    if pending:
        raise ToolError("Missing tool result for a pending call.")
    return has_calls


class ToolOutput:
    """Buffer Qwen tool envelopes, not ordinary text; emit only validated calls."""
    def __init__(self, request):
        self.request = request
        self.buffer = ""
        self.inside = False
        self.calls = []

    def feed(self, text):
        self.buffer += text
        while self.buffer:
            if self.inside:
                candidate = self.buffer.lstrip()
                try:
                    _, end = DECODER.raw_decode(candidate)
                except (ValueError, RecursionError):
                    if len(candidate) > 65536:
                        raise ToolError("Generated tool call exceeds the size limit.")
                    return
                tail = candidate[end:].lstrip()
                if not tail.startswith(CLOSE):
                    if CLOSE.startswith(tail) and len(self.buffer) <= 65600:
                        return
                    raise ToolError("Expected a closing marker after the generated tool call.")
                self.buffer, self.inside = tail[len(CLOSE):], False
                obj = load_object(candidate[:end])
                name, args = obj.get("name"), obj.get("arguments")
                if not isinstance(name, str) or name not in self.request.allowed or not self.request.enabled:
                    raise ToolError("Model generated a function that was not enabled.")
                if not isinstance(args, dict):
                    raise ToolError("Generated function arguments must be an object.")
                definition = next(d["function"] for d in self.request.definitions if d["function"]["name"] == name)
                if definition.get("strict"):
                    try:
                        valid = strict_validator(definition).is_valid(args)
                    except Exception as exc:
                        raise ToolError(f"Could not validate the argument schema for function {name}.") from exc
                    if not valid:
                        raise ToolError(f"Generated arguments do not match the schema for function {name}.")
                limit = 16 if self.request.parallel else 1
                if len(self.calls) >= limit:
                    raise ToolError("Model generated more tool calls than this request allows.")
                self.calls.append(ToolCall("call_" + uuid4().hex, name,
                                           json.dumps(args, ensure_ascii=False, separators=(",", ":"))))
            else:
                before, marker, rest = self.buffer.partition(OPEN)
                if marker:
                    self.buffer, self.inside = rest, True
                    if before:
                        yield before
                else:
                    keep = next((n for n in range(len(OPEN)-1, 0, -1)
                                 if OPEN.startswith(self.buffer[-n:]) and len(self.buffer) >= n), 0)
                    ready = self.buffer[:-keep] if keep else self.buffer
                    self.buffer = self.buffer[-keep:] if keep else ""
                    if ready:
                        yield ready
                    return

    def finish(self, *, complete=True):
        if not complete:
            return
        if self.inside:
            raise ToolError("Model returned an incomplete tool call; no function was requested.")
        if self.request.choice == "required" and not self.calls:
            raise ToolError("Model did not produce the required tool call.")
        if self.buffer:
            yield self.buffer
        yield from self.calls
