import unittest

from infernik.tool_calls import ToolCall, ToolError, ToolOutput, request_tools, validate_history


FUNCTION = {"name": "lookup_color", "description": "Look up a color",
            "parameters": {"type": "object", "properties": {}}}
CHAT_TOOL = {"type": "function", "function": FUNCTION}
RESPONSE_TOOL = {"type": "function", **FUNCTION}


class ToolsTest(unittest.TestCase):
    def test_both_wire_protocols_normalize(self):
        chat = request_tools({"tools": [CHAT_TOOL]})
        responses = request_tools({"tools": [RESPONSE_TOOL]}, responses=True)
        self.assertEqual(chat, responses)
        self.assertEqual(chat.template_tools, [CHAT_TOOL])

    def test_text_streamed_call_not_emitted_until_validated(self):
        stream = ToolOutput(request_tools({"tools": [CHAT_TOOL]}))
        self.assertEqual(list(stream.feed("I'll check. <tool")), ["I'll check. "])
        self.assertEqual(list(stream.feed('_call>{"name":"lookup_color","arguments":')), [])
        self.assertEqual(list(stream.feed('{"key":"sky"}}</tool_call>')), [])
        call, = stream.finish()
        self.assertIsInstance(call, ToolCall)
        self.assertEqual(call.arguments, '{"key":"sky"}')

    def test_bad_calls_never_emitted(self):
        for raw in ('{"name":"other","arguments":{}}',
                    '{"name":"lookup_color","arguments":[]}',
                    '{"name":"lookup_color","arguments":{"x":1,"x":2}}'):
            with self.subTest(raw=raw), self.assertRaises(ToolError):
                list(ToolOutput(request_tools({"tools": [CHAT_TOOL]})).feed(f"<tool_call>{raw}</tool_call>"))
        stream = ToolOutput(request_tools({"tools": [CHAT_TOOL]}))
        list(stream.feed("<tool_call>{"))
        with self.assertRaisesRegex(ToolError, "incomplete"):
            list(stream.finish())

    def test_result_identity_and_duplicate_rejected(self):
        assistant = {"role": "assistant", "tool_calls": [ToolCall("call-1", "lookup_color", "{}").chat()]}
        result = {"role": "tool", "tool_call_id": "call-1", "content": "green"}
        self.assertTrue(validate_history([assistant, result]))
        for history in ([assistant], [assistant, dict(result, tool_call_id="wrong")], [assistant, result, result]):
            with self.subTest(history=history), self.assertRaises(ToolError):
                validate_history(history)
