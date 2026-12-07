# Full-parameter SFT of the student on accepted teacher rollouts (TRL, FSDP on the A800's 4 GPUs).
# Each record is rendered with the student's own chat template; the loss covers every assistant turn (reasoning,
# text and tool calls through <|im_end|>) and nothing the harness wrote. Rollouts longer than --max-length are
# dropped rather than cut, since a cut rollout would end before the mechanism is complete.
#   torchrun --nproc_per_node 4 -m mechprover.train.sft --data <sft>.jsonl.gz --model <base> --out <dir> --run-name <name>
import argparse
import gzip
import json
import os
import re
import shutil
from pathlib import Path

import torch
from datasets import Dataset
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ASSISTANT = re.compile(r"<\|im_start\|>assistant\n")
END = "<|im_end|>"


def tokenize(record: dict, tokenizer) -> dict:
    text = tokenizer.apply_chat_template(record["messages"], tools=record["tools"], tokenize=False)
    spans = [(m.end(), text.index(END, m.end()) + len(END)) for m in ASSISTANT.finditer(text)]
    encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    mask, span = [], 0
    for start, _ in encoded["offset_mapping"]:
        while span < len(spans) and start >= spans[span][1]:
            span += 1
        mask.append(int(span < len(spans) and start >= spans[span][0]))
    # TRL uses a pre-tokenized `labels` column as is; -100 leaves a token out of the loss.
    labels = [t if m else -100 for t, m in zip(encoded["input_ids"], mask)]
    return {"input_ids": encoded["input_ids"], "labels": labels, "task_id": record["task_id"]}


def load(path: Path, tokenizer, max_length: int, limit: int | None) -> tuple[Dataset, dict]:
    with gzip.open(path, "rt") as f:
        rows = [tokenize(json.loads(line), tokenizer) for _, line in zip(range(limit or 10**9), f)]
    kept = [r for r in rows if len(r["input_ids"]) <= max_length]
    stats = {"records": len(rows), "kept": len(kept), "dropped_over_max_length": len(rows) - len(kept),
             "tokens": sum(len(r["input_ids"]) for r in kept),
             "assistant_tokens": sum(sum(t != -100 for t in r["labels"]) for r in kept)}
    return Dataset.from_list(kept).remove_columns("task_id"), stats


def carry_over(base: Path, export: Path) -> list[str]:
    """Copy the base weights the training model does not hold (Qwen3.5's MTP head) into the export.

    vLLM's speculative decoding loads the MTP head as its drafter; drafts are accepted by rejection sampling, so the
    served distribution stays the trained model's."""
    weight_map = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(export / "model.safetensors", "pt") as f:
        have = set(f.keys())
    missing = sorted(set(weight_map) - have)
    tensors = {}
    for name in missing:
        with safe_open(base / weight_map[name], "pt") as f:
            tensors[name] = f.get_tensor(name)
    save_file(tensors, export / "model-base-carryover.safetensors", metadata={"format": "pt"})
    index = {"metadata": {}, "weight_map": {**{k: "model.safetensors" for k in sorted(have)},
                                           **{k: "model-base-carryover.safetensors" for k in missing}}}
    (export / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT of the student on accepted teacher rollouts.")
    parser.add_argument("--data", type=Path, required=True, help="JSONL(.gz) from mechprover.train.sft_data")
    parser.add_argument("--model", required=True, help="Base checkpoint directory")
    parser.add_argument("--out", type=Path, required=True, help="Trainer output: fp32 weights (put it on /dev/shm)")
    parser.add_argument("--export", type=Path, required=True, help="bf16 checkpoint for serving and the next stage")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=32, help="Sequences per optimizer step, over all GPUs")
    parser.add_argument("--limit", type=int, help="Use only the first N records (smoke tests)")
    parser.add_argument("--max-steps", type=int, default=-1, help="Stop after N optimizer steps (smoke tests)")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dataset, stats = load(args.data, tokenizer, args.max_length, args.limit)
    world = int(os.environ.get("WORLD_SIZE", 1))
    config = SFTConfig(
        # On the A800 W&B is unreachable: run with WANDB_MODE=offline and `wandb sync` the run directory elsewhere.
        output_dir=str(args.out), run_name=args.run_name, report_to="wandb",
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.05,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.batch_size // world,
        bf16=True, gradient_checkpointing=True, max_length=args.max_length,
        use_liger_kernel=True, logging_steps=1, save_strategy="no", seed=0,
        fsdp="full_shard auto_wrap", fsdp_config={"transformer_layer_cls_to_wrap": ["Qwen3_5DecoderLayer"]},
    )
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset, processing_class=tokenizer)
    if trainer.is_world_process_zero():
        print(json.dumps({"data": stats, "world_size": world}), flush=True)
    trainer.train()
    trainer.save_model(str(args.out))
    if trainer.is_world_process_zero():
        # FSDP saves the fp32 master weights; the next stage and vLLM take bf16, at half the disk.
        export = AutoModelForImageTextToText.from_pretrained(args.out, dtype=torch.bfloat16)
        export.save_pretrained(args.export)
        carry_over(Path(args.model), args.export)
        tokenizer.save_pretrained(args.export)
        for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
            if (Path(args.model) / name).exists():
                shutil.copy(Path(args.model) / name, args.export / name)
        (args.export / "sft_data_stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
