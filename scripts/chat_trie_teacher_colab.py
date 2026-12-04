#!/usr/bin/env python3
"""Distil Qwen2.5 answers and paraphrases for the chat-trie corpus on a T4.

For every prompt the teacher writes:

* a concise answer, and
* one or more self-contained paraphrases of the request (no answer, same
  intent).

The paraphrases are the important half: they widen prompt coverage so lexical +
Word2Bits retrieval can match a user prompt against several surface forms. A
smaller teacher (Qwen2.5-3B/1.5B GPTQ) can generate these in bulk; set
``MODEL`` and ``PARAPHRASES`` accordingly.

Typical Colab CLI flow (T4 is required):

    colab new -s chat-teacher --gpu T4
    colab install -s chat-teacher vllm
    colab install -s chat-teacher nvidia-cutlass
    colab upload experiments/chat_trie/data/teacher-prompts.jsonl /content/teacher-prompts.jsonl -s chat-teacher
    # ``colab exec -f`` reads the local file path and runs it in the kernel.
    # vLLM V1 must stay in-process; the Jupyter kernel cannot use spawn.
    colab exec -s chat-teacher -f scripts/chat_trie_teacher_colab.py \
      --env SMOKE=1 --env VLLM_ENABLE_V1_MULTIPROCESSING=0 \
      --env OUT=/content/chat-teacher/smoke.jsonl --timeout 1800
    colab exec -s chat-teacher -f scripts/chat_trie_teacher_colab.py \
      --env SHARD=0/2 --env PARAPHRASES=3 \
      --env VLLM_ENABLE_V1_MULTIPROCESSING=0 \
      --env OUT=/content/chat-teacher/pairs-0.jsonl --timeout 7200
    colab download /content/chat-teacher/pairs-0.jsonl \
      experiments/chat_trie/data/teacher-pairs-0.jsonl -s chat-teacher

Restart the kernel between shards to release the ~5 GB vLLM allocation:
``colab restart-kernel -s chat-teacher``.

The script is resumable: re-running appends only prompts that do not already
have an answer. ``BACKEND=auto`` tries vLLM first and falls back to
Transformers + bitsandbytes 4-bit.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

ENV_DEFAULTS = {
    "MODEL": "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
    "FALLBACK_MODEL": "Qwen/Qwen2.5-7B-Instruct",
    "PROMPTS": "/content/teacher-prompts.jsonl",
    "OUT": "/content/chat-teacher/teacher-pairs.jsonl",
    "BACKEND": "auto",
    "SHARD": "0/1",
    "LIMIT": "0",
    "MAX_NEW": "256",
    "PARAPHRASE_MAX_NEW": "160",
    "PARAPHRASES": "1",
    "BATCH": "8",
    "TEMPERATURE": "0.7",
    "TOP_P": "0.9",
    "SEED": "1337",
    "MAX_MINUTES": "0",
    "MAX_MODEL_LEN": "2048",
    "GPU_UTIL": "0.9",
    "ALLOW_OTHER_GPU": "0",
    "FRESH": "0",
    "SMOKE": "0",
}

ANSWER_SYSTEM = (
    "You are a concise, accurate assistant. Answer the user's request directly "
    "in at most 120 words. For code, give only the minimal working code plus a "
    "one-line explanation. Never restate the question."
)

PARAPHRASE_SYSTEM = (
    "Rewrite the user's message as ONE self-contained request with the same "
    "intent. Keep every name, number, code snippet, and constraint. Use "
    "different wording and sentence structure from the original. The rewrite "
    "must be a request, never an answer or a chosen option. Do not answer it, "
    "do not explain, and do not add commentary. Return only the rewritten "
    "request."
)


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


def shard_bounds(shard: str, total: int) -> Tuple[int, int]:
    try:
        index_text, count_text = shard.split("/", 1)
        index, count = int(index_text), int(count_text)
    except Exception as error:
        raise SystemExit(f"bad --shard {shard!r}; expected i/n") from error
    if count < 1 or not (0 <= index < count):
        raise SystemExit(f"bad --shard {shard!r}; expected 0 <= i < n")
    return total * index // count, total * (index + 1) // count


def completed_ids(path: Path) -> set:
    """Ids that already have a usable answer.

    A paraphrase is optional: if the teacher echoed the prompt, the answer is
    still worth keeping and the row counts as done.
    """
    if not path.exists():
        return set()
    done = set()
    for row in iter_jsonl(path):
        if str(row.get("answer", "")).strip():
            done.add(str(row.get("id", "")))
    return done


def clean_generation(text: str) -> str:
    value = text.strip()
    # A few chat templates emit the closing token as text.
    for marker in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        value = value.replace(marker, "")
    return value.strip()


def build_messages(prompt: str, task: str) -> List[Dict[str, str]]:
    system = ANSWER_SYSTEM if task == "answer" else PARAPHRASE_SYSTEM
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]


def render_prompts(tokenizer, prompts: Sequence[str], task: str) -> List[str]:
    rendered = []
    for prompt in prompts:
        messages = build_messages(prompt, task)
        if hasattr(tokenizer, "apply_chat_template"):
            rendered.append(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        else:
            system = ANSWER_SYSTEM if task == "answer" else PARAPHRASE_SYSTEM
            rendered.append(
                f"<|system|>\n{system}\n<|user|>\n{prompt}\n<|assistant|>\n"
            )
    return rendered


WORD_RE = re.compile(r"[a-z0-9]+")


def word_set(text: str) -> set:
    return set(WORD_RE.findall(text.lower()))


def looks_bad_paraphrase(paraphrase: str, prompt: str) -> bool:
    value = paraphrase.strip()
    if len(value) < 8:
        return True
    lowered = value.lower()
    if lowered.startswith(("here is", "here's", "sure,", "certainly")):
        return True
    original = word_set(prompt)
    rewritten = word_set(value)
    if original and rewritten:
        jaccard = len(original & rewritten) / len(original | rewritten)
        if jaccard > 0.85:
            # A near-verbatim echo adds no retrieval coverage.
            return True
    return value == prompt.strip()


def check_gpu(allow_other: bool) -> str:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. Create a GPU session first:\n"
            "  colab new -s chat-teacher --gpu T4"
        )
    name = torch.cuda.get_device_name(0)
    print(f"gpu: {name}", flush=True)
    if "T4" not in name and not allow_other:
        raise SystemExit(
            f"this pipeline is tuned for a Colab T4, got {name!r}. "
            "Use `colab new -s chat-teacher --gpu T4` or pass ALLOW_OTHER_GPU=1."
        )
    return name


def register_cutlass_dsl() -> None:
    """Expose the CUTLASS DSL package installed by ``nvidia-cutlass``.

    vLLM 0.34 imports an optional MiniMax warmup module at engine startup that
    imports ``cutlass``. The package lives under ``nvidia_cutlass_dsl`` and its
    path is added by a ``.pth`` file, which a long-running Jupyter kernel only
    reads at startup. Register it manually when a fresh install is present.
    """
    try:
        import nvidia_cutlass_dsl

        path = str(Path(nvidia_cutlass_dsl.__path__[0]) / "dsl_packages")
        if path not in sys.path:
            sys.path.insert(0, path)
    except Exception:
        pass


def run_vllm(
    args: argparse.Namespace,
    rows: Sequence[Dict],
    done: set,
    out_handle,
    device_name: str,
) -> int:
    register_cutlass_dsl()
    from vllm import LLM, SamplingParams

    name = args.model.lower()
    quantization = None
    if "gptq" in name:
        quantization = "gptq"
    elif "awq" in name:
        quantization = "awq"

    print(
        f"vllm: loading {args.model} (quantization={quantization}, "
        f"max_model_len={args.max_model_len})",
        flush=True,
    )
    llm = LLM(
        model=args.model,
        quantization=quantization,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_util,
        trust_remote_code=True,
        dtype="float16",
    )
    answer_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new,
    )
    paraphrase_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.paraphrase_max_new,
        n=max(1, args.paraphrases),
    )
    tokenizer = llm.get_tokenizer()
    pending = [row for row in rows if str(row.get("id", "")) not in done]
    print(f"vllm: {len(pending):,} prompts pending", flush=True)

    started = time.time()
    written = 0
    skipped_answer = 0
    skipped_paraphrase = 0
    tokens = 0
    for start in range(0, len(pending), args.batch):
        batch = pending[start:start + args.batch]
        prompts = [str(row.get("prompt_text", "")).strip() for row in batch]
        answer_prompts = render_prompts(tokenizer, prompts, "answer")
        paraphrase_prompts = render_prompts(tokenizer, prompts, "paraphrase")
        # Separate passes so each task gets its own token budget.
        answers = llm.generate(answer_prompts, answer_params)
        paraphrase_outputs = llm.generate(paraphrase_prompts, paraphrase_params)

        for row, answer_out, paraphrase_out in zip(batch, answers, paraphrase_outputs):
            answer = clean_generation(answer_out.outputs[0].text)
            tokens += len(answer_out.outputs[0].token_ids)
            if not answer:
                skipped_answer += 1
                continue
            prompt = str(row.get("prompt_text", ""))
            paraphrases = []
            seen_paraphrases = set()
            for candidate in paraphrase_out.outputs:
                tokens += len(candidate.token_ids)
                value = clean_generation(candidate.text)
                if looks_bad_paraphrase(value, prompt):
                    skipped_paraphrase += 1
                    continue
                key = " ".join(sorted(word_set(value)))
                if key in seen_paraphrases:
                    skipped_paraphrase += 1
                    continue
                seen_paraphrases.add(key)
                paraphrases.append(value)
            record = {
                "id": row.get("id"),
                "group": row.get("group"),
                "source": row.get("source"),
                "prompt_text": row.get("prompt_text"),
                "answer": answer,
                "paraphrase": paraphrases[0] if paraphrases else "",
                "paraphrases": paraphrases,
                "model": args.model,
                "backend": "vllm",
                "temperature": args.temperature,
                "seed": args.seed,
                "gpu": device_name,
            }
            out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
        out_handle.flush()
        elapsed = time.time() - started
        rate = tokens / max(elapsed, 1e-6)
        print(
            f"written={written:,} skipped_answer={skipped_answer:,} "
            f"skipped_paraphrase={skipped_paraphrase:,} "
            f"elapsed={elapsed/60:.1f}m tok/s={rate:.1f}",
            flush=True,
        )
        if args.max_minutes > 0 and elapsed >= args.max_minutes * 60:
            print("max-minutes reached; stopping cleanly", flush=True)
            break
    return written


def run_transformers(
    args: argparse.Namespace,
    rows: Sequence[Dict],
    done: set,
    out_handle,
    device_name: str,
) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_name = args.model
    lowered = model_name.lower()
    if any(tag in lowered for tag in ("gptq", "awq", "-4bit", "-int4", "-int8")):
        # A pre-quantized checkpoint cannot also take a BitsAndBytesConfig.
        model_name = args.fallback_model
        print(
            f"transformers: {args.model} is pre-quantized; using "
            f"{model_name} with bitsandbytes 4-bit",
            flush=True,
        )
    print(f"transformers: loading {model_name} in 4-bit", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
    )
    model.eval()
    print(f"transformers: {sum(p.numel() for p in model.parameters()):,} params", flush=True)

    pending = [row for row in rows if str(row.get("id", "")) not in done]
    print(f"transformers: {len(pending):,} prompts pending", flush=True)
    started = time.time()
    written = 0
    skipped_answer = 0
    skipped_paraphrase = 0

    def generate(
        prompts: Sequence[str], max_new: int, num_return_sequences: int = 1
    ) -> List[str]:
        encoded = tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_model_len - max_new,
        ).to(model.device)
        kwargs: Dict[str, object] = {
            "max_new_tokens": max_new,
            "num_return_sequences": num_return_sequences,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if args.temperature > 0:
            kwargs.update(
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        else:
            kwargs.update(do_sample=False)
        with torch.no_grad():
            outputs = model.generate(**encoded, **kwargs)
        generated = outputs[:, encoded["input_ids"].shape[1]:]
        return [
            clean_generation(text)
            for text in tokenizer.batch_decode(generated, skip_special_tokens=True)
        ]

    for start in range(0, len(pending), args.batch):
        batch = pending[start:start + args.batch]
        prompts = [str(row.get("prompt_text", "")).strip() for row in batch]
        answers = generate(
            render_prompts(tokenizer, prompts, "answer"), args.max_new
        )
        flat_paraphrases = generate(
            render_prompts(tokenizer, prompts, "paraphrase"),
            args.paraphrase_max_new,
            num_return_sequences=max(1, args.paraphrases),
        )
        for row_index, (row, answer) in enumerate(zip(batch, answers)):
            answer = clean_generation(answer)
            if not answer:
                skipped_answer += 1
                continue
            prompt = str(row.get("prompt_text", ""))
            candidates = flat_paraphrases[
                row_index * args.paraphrases:(row_index + 1) * args.paraphrases
            ]
            paraphrases = []
            seen_paraphrases = set()
            for candidate in candidates:
                value = clean_generation(candidate)
                if looks_bad_paraphrase(value, prompt):
                    skipped_paraphrase += 1
                    continue
                key = " ".join(sorted(word_set(value)))
                if key in seen_paraphrases:
                    skipped_paraphrase += 1
                    continue
                seen_paraphrases.add(key)
                paraphrases.append(value)
            record = {
                "id": row.get("id"),
                "group": row.get("group"),
                "source": row.get("source"),
                "prompt_text": row.get("prompt_text"),
                "answer": answer,
                "paraphrase": paraphrases[0] if paraphrases else "",
                "paraphrases": paraphrases,
                "model": args.model,
                "backend": "transformers",
                "loaded_model": model_name,
                "temperature": args.temperature,
                "seed": args.seed,
                "gpu": device_name,
            }
            out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
        out_handle.flush()
        elapsed = time.time() - started
        print(
            f"written={written:,} skipped_answer={skipped_answer:,} "
            f"skipped_paraphrase={skipped_paraphrase:,} "
            f"elapsed={elapsed/60:.1f}m",
            flush=True,
        )
        if args.max_minutes > 0 and elapsed >= args.max_minutes * 60:
            print("max-minutes reached; stopping cleanly", flush=True)
            break
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=env_str("MODEL"))
    parser.add_argument("--fallback-model", default=env_str("FALLBACK_MODEL"))
    parser.add_argument("--prompts", type=Path, default=Path(env_str("PROMPTS")))
    parser.add_argument("--out", type=Path, default=Path(env_str("OUT")))
    parser.add_argument("--backend", default=env_str("BACKEND"),
                        choices=["auto", "vllm", "transformers"])
    parser.add_argument("--shard", default=env_str("SHARD"))
    parser.add_argument("--limit", type=int, default=env_int("LIMIT"))
    parser.add_argument("--max-new", type=int, default=env_int("MAX_NEW"))
    parser.add_argument("--paraphrase-max-new", type=int,
                        default=env_int("PARAPHRASE_MAX_NEW"))
    parser.add_argument("--paraphrases", type=int,
                        default=env_int("PARAPHRASES"))
    parser.add_argument("--batch", type=int, default=env_int("BATCH"))
    parser.add_argument("--temperature", type=float, default=env_float("TEMPERATURE"))
    parser.add_argument("--top-p", type=float, default=env_float("TOP_P"))
    parser.add_argument("--seed", type=int, default=env_int("SEED"))
    parser.add_argument("--max-minutes", type=float, default=env_float("MAX_MINUTES"))
    parser.add_argument("--max-model-len", type=int, default=env_int("MAX_MODEL_LEN"))
    parser.add_argument("--gpu-util", type=float, default=env_float("GPU_UTIL"))
    parser.add_argument("--allow-other-gpu", action="store_true",
                        default=env_int("ALLOW_OTHER_GPU") == 1)
    parser.add_argument("--fresh", action="store_true",
                        default=env_int("FRESH") == 1)
    parser.add_argument("--smoke", action="store_true",
                        default=env_int("SMOKE") == 1)
    # ``colab exec`` injects the kernel's own argv (``-f kernel.json``).
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"ignoring kernel arguments: {unknown}", flush=True)
    args.paraphrases = max(1, args.paraphrases)

    device_name = check_gpu(args.allow_other_gpu)
    random.seed(args.seed)

    if args.smoke:
        args.limit = min(args.limit or 5, 5)
        args.max_new = min(args.max_new, 128)
        args.paraphrase_max_new = min(args.paraphrase_max_new, 96)
        print("smoke mode: 5 prompts, short generations", flush=True)

    rows = list(iter_jsonl(args.prompts))
    start, end = shard_bounds(args.shard, len(rows))
    rows = rows[start:end]
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no prompts selected")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh and args.out.exists():
        args.out.unlink()
    done = completed_ids(args.out)
    if done:
        print(f"resume: {len(done):,} prompts already complete", flush=True)

    with args.out.open("a", encoding="utf-8") as handle:
        written = 0
        if args.backend in ("auto", "vllm"):
            try:
                written = run_vllm(args, rows, done, handle, device_name)
            except Exception as error:
                if args.backend == "vllm":
                    raise
                print(f"vllm failed ({type(error).__name__}: {error}); "
                      "falling back to transformers", flush=True)
                written = run_transformers(args, rows, done, handle, device_name)
        else:
            written = run_transformers(args, rows, done, handle, device_name)

    print(f"done: wrote {written:,} prompt pairs to {args.out}", flush=True)


if __name__ == "__main__":
    main()
