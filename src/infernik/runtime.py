"""Single-model Transformers worker. Heavy dependencies load on demand."""
import base64
import binascii
from dataclasses import dataclass
from io import BytesIO
from queue import Empty, Queue
import re
from threading import Event, Thread
from time import perf_counter

from .tool_calls import CLOSE, OPEN, load_object


class InferenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class Result:
    prompt_tokens: int | None
    completion_tokens: int | None
    first_token_ms: float | None
    generation_ms: float
    finish_reason: str


IMAGE = re.compile(r"data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)")


def parse_messages(messages, vision, tool_history=False):
    if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
        raise InferenceError("Send between 1 and 128 messages.")
    result, images = [], []
    for message in messages:
        if tool_history and isinstance(message, dict) and message.get("role") == "tool":
            result.append({"role": "tool", "content": message["content"], "tool_call_id": message["tool_call_id"]})
            continue
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
            raise InferenceError("Messages must have a system, user, or assistant role.")
        content = message.get("content")
        if tool_history and message.get("tool_calls") and content is None:
            content = ""
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list) or not 1 <= len(content) <= 32:
            raise InferenceError("Message content must be text or a list of text and image parts.")
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append({"type": "text", "text": part["text"]})
            elif isinstance(part, dict) and part.get("type") == "image_url":
                if not vision or message["role"] != "user":
                    raise InferenceError("Images require a vision model and a user message.")
                value = part.get("image_url")
                value = value.get("url") if isinstance(value, dict) else None
                match = IMAGE.fullmatch(value) if isinstance(value, str) else None
                if not match or len(match[2]) > 8_400_000 or len(images) >= 4:
                    raise InferenceError("Use up to four PNG, JPEG, or WebP attachments of up to 6 MiB each.")
                try:
                    data = base64.b64decode(match[2], validate=True)
                except binascii.Error as exc:
                    raise InferenceError("Invalid base64 image attachment.") from exc
                images.append((match[1], data))
                parts.append({"type": "image"})
            else:
                raise InferenceError("Unsupported message content.")
        rendered = {"role": message["role"], "content": parts if vision else "".join(p["text"] for p in parts)}
        if tool_history and message.get("tool_calls"):
            rendered["tool_calls"] = [
                {"id": call["id"], "type": "function", "function": {
                    "name": call["function"]["name"], "arguments": load_object(call["function"]["arguments"])
                }} for call in message["tool_calls"]
            ]
        result.append(rendered)
    return result, images


class TransformersWorker:
    def __init__(self, installation, device="auto", *, threads=None, gpu_count=None):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
        except ImportError as exc:
            raise InferenceError("Install infernik[runtime] with a supported version of Python and PyTorch.") from exc
        self.torch = torch
        if threads is not None:
            torch.set_num_threads(threads)
        self.vision = installation.spec.task == "vision"
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if (device == "cuda" and not torch.cuda.is_available()) or (device == "mps" and not torch.backends.mps.is_available()):
            raise InferenceError(f"The selected PyTorch build or machine does not provide {device}.")
        if gpu_count is not None and torch.cuda.device_count() != gpu_count:
            raise InferenceError("Not all selected CUDA devices are available.")
        self.device = device
        path = str(installation.path)
        offline = {"local_files_only": True, "trust_remote_code": False}
        loader = AutoModelForImageTextToText if self.vision else AutoModelForCausalLM
        load = dict(use_safetensors=True, dtype="auto", use_kernels=installation.spec.use_hub_kernels, **offline)
        self.cuda_devices = list(range(gpu_count or 1)) if device == "cuda" else []
        if gpu_count and gpu_count > 1:
            self.model = loader.from_pretrained(path, device_map="balanced", **load).eval()
            assigned = {str(target).removeprefix("cuda:") for target in self.model.hf_device_map.values()}
            if assigned != {str(index) for index in self.cuda_devices}:
                raise InferenceError("Runtime could not shard the model across exactly the selected GPUs.")
        else:
            self.model = loader.from_pretrained(path, **load).to(device).eval()
        self.processor = (AutoProcessor if self.vision else AutoTokenizer).from_pretrained(path, **offline)
        self._decision_adapter = None
        if installation.spec.decision_profile:
            from .decision_profiles import decode_profile
            from .torch_decisions import TorchDecisions
            self._decision_adapter = TorchDecisions(self, decode_profile(installation.spec.decision_profile))
        self.tool_capable = False
        if not self.vision and self.model.config.model_type in {"qwen2", "qwen3"}:
            try:
                template = self.processor.get_chat_template(tools=[{"type": "function", "function": {"name": "probe"}}])
                self.tool_capable = all(marker in template for marker in (OPEN, CLOSE, "<tool_response>"))
            except (TypeError, ValueError):
                pass

    @property
    def system_one_capable(self):
        return self._decision_adapter is not None

    def decide(self, body):
        from .systemone import DecisionUnavailable
        if self._decision_adapter is None:
            raise DecisionUnavailable("No decision profile is configured for this model.")
        return self._decision_adapter.decide(body)

    def resources(self):
        import psutil
        process = psutil.Process()
        cpu = process.cpu_times()
        values = {"rss_bytes": process.memory_info().rss, "cpu_seconds": cpu.user + cpu.system}
        if self.device == "cuda":
            devices = [{"index": index, "allocated_bytes": self.torch.cuda.memory_allocated(index),
                        "reserved_bytes": self.torch.cuda.memory_reserved(index),
                        "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(index)}
                       for index in self.cuda_devices]
            values.update(cuda_devices=devices, cuda_allocated_bytes=sum(d["allocated_bytes"] for d in devices),
                          cuda_reserved_bytes=sum(d["reserved_bytes"] for d in devices))
        elif self.device == "mps":
            values.update(mps_allocated_bytes=self.torch.mps.current_allocated_memory())
        return values

    def _prepare(self, messages, tools=None):
        from PIL import Image
        conversation, attachments = parse_messages(messages, self.vision, tools is not None)
        if self.vision:
            images = []
            for kind, data in attachments:
                try:
                    with Image.open(BytesIO(data), formats=[kind.upper()]) as image:
                        if image.width * image.height > 16_000_000:
                            raise InferenceError("Images may contain up to 16 megapixels.")
                        images.append(image.convert("RGB"))
                except (OSError, Image.DecompressionBombError) as exc:
                    raise InferenceError("An image could not be decoded.") from exc
            prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            return self.processor(text=prompt, images=images or None, return_tensors="pt").to(self.device)
        kwargs = {}
        if tools is not None:
            kwargs["tools"] = tools.template_tools
            if tools.choice == "required":
                instruction = "Call the " + tools.required_name + " function now." if tools.required_name else "Call an available function now."
                if conversation[0]["role"] == "system":
                    conversation[0]["content"] += "\n" + instruction
                else:
                    conversation.insert(0, {"role": "system", "content": instruction})
        return self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", **kwargs
        ).to(self.device)

    def stream(self, messages, max_tokens, cancel, *, tools=None):
        from transformers import StoppingCriteria, TextStreamer

        queue = Queue()
        stats = {"first": None, "prompt": 0, "completion": 0}
        tokenizer = self.processor.tokenizer if self.vision else self.processor
        started = perf_counter()

        class Streamer(TextStreamer):
            def put(self, value):
                if not self.next_tokens_are_prompt:
                    if stats["first"] is None:
                        stats["first"] = (perf_counter() - started) * 1000
                    stats["completion"] += value.numel()
                super().put(value)

            def on_finalized_text(self, text, stream_end=False):
                if text:
                    queue.put(text)

        class Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return cancel.is_set()

        def generate():
            try:
                with self.torch.inference_mode():
                    inputs = self._prepare(messages, tools)
                    stats["prompt"] = inputs.input_ids.shape[-1]
                    if cancel.is_set():
                        queue.put(Result(stats["prompt"], 0, None, 0, "cancelled"))
                    else:
                        self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                            streamer=Streamer(tokenizer, skip_prompt=True, skip_special_tokens=True),
                                            stopping_criteria=[Cancel()])
                        reason = "cancelled" if cancel.is_set() else "length" if stats["completion"] >= max_tokens else "stop"
                        queue.put(Result(stats["prompt"], stats["completion"], stats["first"],
                                         (perf_counter() - started) * 1000, reason))
            except Exception as exc:
                queue.put(exc)

        thread = Thread(target=generate, name="infernik-generation")
        thread.start()
        try:
            while True:
                try:
                    event = queue.get(timeout=0.5)
                except Empty:
                    yield None
                    continue
                if isinstance(event, Exception):
                    raise event
                yield event
                if isinstance(event, Result):
                    break
        finally:
            cancel.set()
            thread.join()
