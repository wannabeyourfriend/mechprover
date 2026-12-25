import re

ASSISTANT = re.compile(r"<\|im_start\|>assistant\n")
END = "<|im_end|>"


def tokenize(record: dict, tokenizer) -> dict:
    text = tokenizer.apply_chat_template(record["messages"], tools=record["tools"], tokenize=False)
    spans = [(m.end(), text.index(END, m.end()) + len(END)) for m in ASSISTANT.finditer(text)]
    encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    labels, span = [], 0
    # Keep assistant output and its end token; mask the system prompt, user input and tool observations.
    for token, (start, _) in zip(encoded["input_ids"], encoded["offset_mapping"], strict=True):
        while span < len(spans) and start >= spans[span][1]:
            span += 1
        labels.append(token if span < len(spans) and start >= spans[span][0] else -100)
    return {"input_ids": encoded["input_ids"], "labels": labels, "task_id": record["task_id"]}
