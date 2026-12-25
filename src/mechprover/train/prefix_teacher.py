import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "qwen/qwen4-35b-a3b"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM = (
    "Give one concise sentence (under 45 words) about ONLY the current elementary step within the action. "
    "Explain the purpose of these changes in terms of electron donation or release. Follow bond_changes "
    "exactly, naming all involved atoms with compact labels like N1. Use plain English. Strengthening "
    "a bond increases its order, do not call this a new bond. Omit numbers other than atom IDs, "
    "tool commands, functional group names, "
    "unsupported classifications, named reactions, "
    "mechanism labels, exclusivity claims and speculations. "
    "PAIR(a,b) increases bond order by one from a lone pair on a. SPLIT(a,b->t) transfers a bonding pair to t, "
    "decreasing bond order by one. SHIFT(a,b,c) moves a bonding pair from a-b to b-c. "
    "Use only the listed changes. Stop after this action. Omit tool syntax, alternative proposals, "
    "claims about unseen feedback and references to instructions or the oracle."
)
UNSAFE = re.compile(r"<\||</?(?:think|tool_call|tool_response|function|parameter|assistant|system|user)\b"
                    r"|(?:^|\n)\s*Action\s*:|\bumr_(?:macro|step|batch)\b|\boracle\b|sk-or-", re.I)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def action_prefix(fn):
    return "Action: " + compact(fn) + "\nRationale:"


def teacher_messages(task, state, fn, step, offset, width, changes):
    # The teacher also sees this step's bond-order changes; the student sees the executor observation only after the call.
    transitions = {(0, 1): "form a new single bond", (1, 2): "strengthen the existing bond to a double bond",
                   (2, 1): "weaken the double bond to a single bond", (1, 0): "break the single bond"}
    descriptions = {bond: transitions.get(tuple(pair), f"change bond order from {pair[0]} to {pair[1]}")
                    for bond, pair in changes.items()}
    facts = {"target": task["product_smiles"], "current_state": state,
             "conditions": task["source"].get("conditions", ""), "elementary_step": step,
             "position_in_action": offset + 1, "steps_in_action": width, "bond_changes": descriptions}
    user = compact(facts)
    prefix = action_prefix(fn)
    if "<|" in user + prefix or re.search(r"</?think>", user + prefix, re.I):
        raise ValueError("Unexpected control marker in teacher input")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
            {"role": "assistant", "content": prefix}]


def request_body(messages, backend, model, max_tokens):
    common = {"model": model, "max_tokens": max_tokens, "temperature": 0.2}
    if backend == "openrouter":
        # The hosted API uses a visible assistant continuation and does not request the provider's private reasoning.
        return {**common, "messages": messages, "reasoning": {"effort": "none"},
                "provider": {"data_collection": "deny", "max_price": {"prompt": 0.2, "completion": 1.2}}}
    if backend != "vllm":
        raise ValueError(f"Unknown backend {backend}")
    # Qwen4 text-only template, pinned to tokenizer-compat/chat_template.jinja at c93e56b8.
    prompt = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
    for msg in messages[:-1]:
        prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n<think>" + messages[-1]["content"]
    return {**common, "prompt": prompt, "stop": ["</think>", "<|im_end|>"], "add_special_tokens": False}


def check_note(text):
    if not isinstance(text, str) or not text.strip() or UNSAFE.search(text):
        raise ValueError("Empty or invalid explanation, refusing to emit supervision")
    return text.strip()


def extract(response, payload):
    if response["model"].casefold() != payload["model"].casefold():
        raise ValueError("Unexpected teacher model")
    choice, = response["choices"]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"Unfinished explanation ({choice['finish_reason']})")
    if "messages" in payload:
        msg = choice["message"]
        if msg.get("tool_calls") or msg.get("refusal"):
            raise ValueError("Expected only a text continuation")
        text = (msg.get("content") or "").removeprefix(payload["messages"][-1]["content"])
    else:
        text = choice["text"]
    usage = response.get("usage") or {}
    return {"explanation": check_note(text), "model": response["model"], "provider": response.get("provider"),
            "id": response.get("id"), "usage": {k: usage.get(k) for k in
                                                ("prompt_tokens", "completion_tokens", "cost")}}


class Teacher:
    def __init__(self, backend: str, cache: Path, max_tokens: int, request_limit: int, revisions=None):
        self.backend = backend
        self.max_tokens = max_tokens
        self.remaining = request_limit
        self.cache_hits = 0
        self.new_cost = 0.0
        self.revisions = revisions or {}
        self.revised = set()
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        if backend == "openrouter":
            self.url = OPENROUTER
            self.model = MODEL
            self.key = os.environ.get("OPENROUTER_API_KEY")
        elif backend == "vllm":
            self.url = os.environ.get("QWEN4_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/") + "/completions"
            self.model = os.environ.get("QWEN4_MODEL", "qwen4-35b-a3b")
            self.key = os.environ.get("QWEN4_API_KEY")
        else:
            raise ValueError(backend)

    def generate(self, messages):
        return self._generate(messages, allow_revision=True)

    def _generate(self, messages, allow_revision):
        payload = request_body(messages, self.backend, self.model, self.max_tokens)
        body = compact(payload).encode()
        signature = hashlib.sha256(self.url.encode() + b"\0" + body).hexdigest()
        if allow_revision and signature in self.revisions:
            # Review guidance changes only the teacher's explanation prompt, never the atom bindings or the action.
            correction = check_note(self.revisions[signature])
            first = {**messages[0], "content": SYSTEM + "\nReview guidance: " + correction}
            updated = self._generate([first, *messages[1:]], allow_revision=False)
            self.revised.add(signature)
            return {**updated, "revised_from": signature, "review_guidance": correction}
        path = self.cache / (signature + ".json")
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["request_sha256"] != signature or saved["model"].casefold() != self.model.casefold():
                raise ValueError("Teacher cache mismatch")
            check_note(saved["explanation"])
            self.cache_hits += 1
            return saved
        if self.backend == "openrouter" and not self.key:
            raise RuntimeError("Provide OPENROUTER_API_KEY to generate missing explanations")
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        for attempt in range(3):
            if self.remaining <= 0:
                raise RuntimeError("Teacher request limit reached. Resume with the same cache.")
            self.remaining -= 1
            try:
                with urlopen(Request(self.url, data=body, headers=headers), timeout=120) as stream:
                    response = json.load(stream)
                break
            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise RuntimeError(f"Teacher HTTP {exc.code}, request {signature[:12]}") from exc
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
            time.sleep(2 ** attempt)
        result = {**extract(response, payload), "request_sha256": signature}
        self.new_cost += result["usage"]["cost"] or 0
        tmp = path.with_suffix(".part")
        tmp.write_text(compact(result) + "\n")
        tmp.replace(path)
        return result
