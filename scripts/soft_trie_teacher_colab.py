#!/usr/bin/env python3
"""Sample Luau completions from a Qwen teacher model on a Colab T4.

The soft context trie distils a teacher by *sampling* rather than logits,
because Qwen's tokenizer and the Luau BPE tokenizer differ. This script writes
one JSONL row per sample; ``experiments/soft_trie/build_trie.py --samples``
then canonicalizes and counts them.

Typical Colab CLI flow (T4 is required):

    colab new -s soft-trie --gpu T4
    colab install -s soft-trie transformers accelerate bitsandbytes
    colab upload scripts/soft_trie_teacher_colab.py /content/soft_trie_teacher_colab.py -s soft-trie
    colab upload data/luau-tasks/train.jsonl /content/luau-train.jsonl -s soft-trie
    colab exec -s soft-trie -f /content/soft_trie_teacher_colab.py \
      --env MODEL=Qwen/Qwen2.5-Coder-1.5B-Instruct \
      --env SAMPLES=4 --env SHARD=0/4 --env OUT=/content/soft-trie/samples-0.jsonl \
      --timeout 5400
    colab download /content/soft-trie/samples-0.jsonl \
      experiments/soft_trie/artifacts/samples-0.jsonl -s soft-trie
    colab stop -s soft-trie
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

# The CLI passes arguments through environment variables because ``colab exec``
# does not forward argv to the uploaded file.
ENV_DEFAULTS = {
    "MODEL": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "TASKS": "/content/luau-train.jsonl",
    "OUT": "/content/soft-trie/samples.jsonl",
    "SAMPLES": "4",
    "TEMPERATURE": "0.8",
    "TOP_P": "0.95",
    "MAX_NEW": "256",
    "BATCH": "8",
    "SHARD": "0/1",
    "LIMIT": "0",
    "SEED": "1337",
    "MAX_MINUTES": "0",
    "LOAD_IN_4BIT": "0",
    "ALLOW_OTHER_GPU": "0",
    "FRESH": "0",
    "SMOKE": "0",
    "FAMILIES": "",
}

SYSTEM_PROMPT = (
    "You are a Luau programming tutor. Return only valid Luau code that solves "
    "the task. Do not use Markdown fences, do not explain, and do not add prose."
)

FENCE_RE = re.compile(r"^```[A-Za-z0-9_+-]*\s*\n(.*?)\n?```$", re.DOTALL)


def env_str(name: str) -> str:
    return os.environ.get(name, ENV_DEFAULTS.get(name, ""))


def env_int(name: str) -> int:
    return int(env_str(name))


def env_float(name: str) -> float:
    return float(env_str(name))


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def strip_fence(text: str) -> str:
    value = text.strip()
    match = FENCE_RE.match(value)
    if match:
        value = match.group(1).strip()
    # Some models prefix a short sentence; keep the first fenced block if any.
    if "```" in value:
        blocks = re.findall(r"```[A-Za-z0-9_+-]*\s*\n(.*?)```", value, re.DOTALL)
        if blocks:
            value = blocks[0].strip()
    return value


def looks_like_code(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    starters = (
        "local", "for", "while", "repeat", "if", "function", "return",
        "print", "table", "type", "export",
    )
    return stripped.startswith(starters) or "=" in stripped or "(" in stripped


def shard_bounds(shard: str, total: int) -> Tuple[int, int]:
    try:
        index_text, count_text = shard.split("/", 1)
        index, count = int(index_text), int(count_text)
    except Exception as error:
        raise SystemExit(f"bad --shard {shard!r}; expected i/n") from error
    if count < 1 or not (0 <= index < count):
        raise SystemExit(f"bad --shard {shard!r}; expected 0 <= i < n")
    start = total * index // count
    end = total * (index + 1) // count
    return start, end


def existing_samples(path: Path) -> set[Tuple[str, int]]:
    if not path.exists():
        return set()
    done: set[Tuple[str, int]] = set()
    for row in iter_jsonl(path):
        done.add((str(row.get("id", "")), int(row.get("sample_index", 0))))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    # Command-line flags are convenient locally; environment variables are the
    # Colab path. Flags win when both are present.
    parser.add_argument("--model", default=env_str("MODEL"))
    parser.add_argument("--tasks", type=Path, default=Path(env_str("TASKS")))
    parser.add_argument("--out", type=Path, default=Path(env_str("OUT")))
    parser.add_argument("--samples", type=int, default=env_int("SAMPLES"))
    parser.add_argument("--temperature", type=float, default=env_float("TEMPERATURE"))
    parser.add_argument("--top-p", type=float, default=env_float("TOP_P"))
    parser.add_argument("--max-new", type=int, default=env_int("MAX_NEW"))
    parser.add_argument("--batch", type=int, default=env_int("BATCH"))
    parser.add_argument("--shard", default=env_str("SHARD"))
    parser.add_argument("--limit", type=int, default=env_int("LIMIT"))
    parser.add_argument("--seed", type=int, default=env_int("SEED"))
    parser.add_argument("--max-minutes", type=float, default=env_float("MAX_MINUTES"))
    parser.add_argument("--load-in-4bit", action="store_true",
                        default=env_int("LOAD_IN_4BIT") == 1)
    parser.add_argument("--allow-other-gpu", action="store_true",
                        default=env_int("ALLOW_OTHER_GPU") == 1)
    parser.add_argument("--fresh", action="store_true",
                        default=env_int("FRESH") == 1)
    parser.add_argument("--smoke", action="store_true",
                        default=env_int("SMOKE") == 1)
    parser.add_argument("--families", default=env_str("FAMILIES"),
                        help="comma-separated family filter")
    # ``colab exec`` runs inside a Jupyter kernel whose own ``sys.argv`` carries
    # the kernel connection file (``-f kernel.json``); ignore those extra args.
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"ignoring kernel arguments: {unknown}", flush=True)

    import torch  # imported after the T4 check setup so --help works without it
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. Create a GPU session first:\n"
            "  colab new -s soft-trie --gpu T4"
        )
    device_name = torch.cuda.get_device_name(0)
    print(f"gpu: {device_name}", flush=True)
    if "T4" not in device_name and not args.allow_other_gpu:
        raise SystemExit(
            f"this pipeline is tuned for a Colab T4, got {device_name!r}. "
            "Use `colab new -s soft-trie --gpu T4` or pass --allow-other-gpu."
        )

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if args.smoke:
        args.limit = min(args.limit or 3, 3)
        args.samples = 1
        args.max_new = min(args.max_new, 96)
        print("smoke mode: 3 rows, 1 sample, short generations", flush=True)

    rows = list(iter_jsonl(args.tasks))
    if args.families:
        wanted = {item.strip() for item in args.families.split(",") if item.strip()}
        rows = [row for row in rows if str(row.get("family")) in wanted]
    start, end = shard_bounds(args.shard, len(rows))
    rows = rows[start:end]
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no rows selected")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh and args.out.exists():
        args.out.unlink()
    done = existing_samples(args.out)
    if done:
        print(f"resume: {len(done):,} (id, sample) pairs already written", flush=True)

    print(
        f"loading {args.model} on {device_name} "
        f"(4bit={args.load_in_4bit}, samples={args.samples}, "
        f"rows={len(rows):,}, shard={args.shard})",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: Dict[str, object] = {
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        model_kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.eval()
    print(f"model loaded: {sum(p.numel() for p in model.parameters()):,} params", flush=True)

    def build_prompt(instruction: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Task: " + instruction},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\nTask: {instruction}\n<|assistant|>\n"

    started = time.time()
    written = 0
    skipped = 0
    with args.out.open("a", encoding="utf-8") as handle:
        batch_rows: List[Dict] = []

        def flush_batch(rows_batch: Sequence[Dict]) -> int:
            nonlocal written, skipped
            if not rows_batch:
                return 0
            prompts = [build_prompt(str(row.get("instruction", ""))) for row in rows_batch]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(model.device)
            generate_kwargs: Dict[str, object] = {
                "max_new_tokens": args.max_new,
                "num_return_sequences": args.samples,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if args.temperature > 0:
                generate_kwargs.update(
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
            else:
                generate_kwargs.update(do_sample=False)
            with torch.no_grad():
                outputs = model.generate(**encoded, **generate_kwargs)
            input_length = encoded["input_ids"].shape[1]
            generated = outputs[:, input_length:]
            texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
            # ``num_return_sequences`` groups samples per prompt.
            for row_index, row in enumerate(rows_batch):
                row_id = str(row.get("id", ""))
                for sample_index in range(args.samples):
                    text = strip_fence(texts[row_index * args.samples + sample_index])
                    if not text or not looks_like_code(text):
                        skipped += 1
                        continue
                    record = {
                        "id": row_id,
                        "family": row.get("family"),
                        "instruction": row.get("instruction"),
                        "sample_index": sample_index,
                        "text": text,
                        "model": args.model,
                        "temperature": args.temperature,
                        "seed": args.seed,
                        "gpu": device_name,
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
            handle.flush()
            return len(rows_batch)

        for row in rows:
            row_id = str(row.get("id", ""))
            if all((row_id, index) in done for index in range(args.samples)):
                continue
            batch_rows.append(row)
            if len(batch_rows) >= args.batch:
                flush_batch(batch_rows)
                batch_rows = []
                elapsed = time.time() - started
                print(
                    f"written={written:,} skipped={skipped:,} "
                    f"elapsed={elapsed/60:.1f}m",
                    flush=True,
                )
                if args.max_minutes > 0 and elapsed >= args.max_minutes * 60:
                    print("max-minutes reached; stopping cleanly", flush=True)
                    break
        flush_batch(batch_rows)

    print(
        f"done: wrote {written:,} samples to {args.out} "
        f"(skipped {skipped:,}); wall={(time.time()-started)/60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
