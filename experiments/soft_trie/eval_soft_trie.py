#!/usr/bin/env python3
"""Evaluate a soft context trie on the Luau task splits.

This mirrors ``scripts/eval_luau_tasks.py`` but uses the trie decoder and the
canonical slot pipeline. It can run without a Luau binary (``--no-exec``) to
inspect generations, and it uses the real execution harness when one is
available.

Examples
--------

Greedy pass@1 on the held-out canonical split::

    python3 experiments/soft_trie/eval_soft_trie.py \
      --trie experiments/soft_trie/artifacts/trie.bin \
      --tokenizer experiments/soft_trie/artifacts/tokenizer.json \
      --tasks data/luau-tasks/test-seen.jsonl --luau-bin luau

Look-ahead ablation without execution::

    python3 experiments/soft_trie/eval_soft_trie.py \
      --tasks data/luau-tasks/test-question.jsonl --no-exec --limit 20 \
      --lookahead 4 --beam 8 --branch 8
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from bpe_tokenizer import BpeTokenizer, load_tokenizer  # noqa: E402
from luau_exec import execute_luau, strip_code_fence  # noqa: E402

import router as router_mod  # noqa: E402
import slots  # noqa: E402
from soft_trie import ContextTrie, TrieBundle, load_trie_or_bundle  # noqa: E402

DEFAULT_TRIE = SCRIPT_DIR / "artifacts" / "trie.bin"
DEFAULT_TOKENIZER = SCRIPT_DIR / "artifacts" / "tokenizer.json"
DEFAULT_TASKS = REPO_ROOT / "data" / "luau-tasks" / "test-seen.jsonl"


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def control_banned(tokenizer: BpeTokenizer) -> set[int]:
    """Ban prompt/control tokens except <|end|>."""
    end_id = tokenizer.id_for("<|end|>")
    banned: set[int] = set()
    for token_id, token in enumerate(tokenizer.vocab):
        if token.startswith("<|") and token.endswith("|>") and token_id != end_id:
            banned.add(token_id)
    return banned


def prompt_token_ids(
    tokenizer: BpeTokenizer,
    instruction: str,
    bindings: slots.Bindings,
    intent: str | None = None,
) -> List[int]:
    canonical = slots.canonicalize(instruction, bindings)
    intent = intent or slots.classify_intent(instruction)
    signature = slots.intent_token(intent) + slots.count_signature(bindings)
    prefix = f"<|user|>Task: {canonical}<|assistant|>{signature}"
    return tokenizer.encode(prefix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trie", type=Path, default=DEFAULT_TRIE)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--tasks", type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--families", default="",
                        help="comma-separated family filter")
    parser.add_argument("--max-new", type=int, default=200)
    parser.add_argument("--samples", type=int, default=1,
                        help="number of generations per prompt; >1 gives pass@k")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 = greedy; >0 is accepted for parity but the trie "
                             "samples from counts")
    parser.add_argument("--lookahead", type=int, default=0)
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--branch", type=int, default=4)
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--router", type=Path, default=None,
                        help="default: router.bin next to the trie")
    parser.add_argument("--luau-bin", default="luau")
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--no-exec", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--show-failures", type=int, default=5)
    parser.add_argument("--show-samples", type=int, default=0)
    args = parser.parse_args()

    if args.samples < 1:
        raise SystemExit("--samples must be >= 1")
    task_paths = args.tasks or [DEFAULT_TASKS]
    rows: List[Dict] = []
    for path in task_paths:
        if not path.exists():
            raise SystemExit(f"task file not found: {path}")
        rows.extend(iter_jsonl(path))
    if args.families:
        wanted = {item.strip() for item in args.families.split(",") if item.strip()}
        rows = [row for row in rows if str(row.get("family")) in wanted]
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no tasks to evaluate")

    execute = not args.no_exec
    if execute and shutil.which(args.luau_bin) is None:
        print(f"warning: luau binary {args.luau_bin!r} not found; using --no-exec",
              flush=True)
        execute = False

    model = load_trie_or_bundle(args.trie)
    tokenizer = load_tokenizer(args.tokenizer)

    router = None
    router_path = args.router or (args.trie.parent / "router.bin")
    if router_path.exists():
        router = router_mod.NaiveBayesRouter.load(router_path)
        print(
            f"router: {router_path} ({len(router.intents)} intents, "
            f"{router.vocab_size} words)",
            flush=True,
        )
    else:
        print("router: hand-written rules (no router.bin found)", flush=True)
    classify = router.predict if router is not None else slots.classify_intent
    end_id = tokenizer.id_for("<|end|>")
    if end_id is None:
        raise SystemExit("tokenizer is missing <|end|>")
    base_banned = control_banned(tokenizer)

    print(
        f"trie: {args.trie} ({model.stats()})\n"
        f"tasks: {len(rows):,}; samples={args.samples}; "
        f"lookahead={args.lookahead}; beam={args.beam}; branch={args.branch}; "
        f"attention={args.attention}; execute={execute}",
        flush=True,
    )

    started = time.time()
    records: List[Dict] = []
    failures: List[Dict] = []
    per_family: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"n": 0, "pass1": 0, "passk": 0, "syntax": 0, "tokens": 0}
    )

    for index, row in enumerate(rows, 1):
        family = str(row.get("family", "unknown"))
        instruction = str(row.get("instruction", ""))
        bindings = slots.extract_bindings(instruction)
        intent = classify(instruction)
        ids = prompt_token_ids(tokenizer, instruction, bindings, intent=intent)
        trie = model.get(intent) if isinstance(model, TrieBundle) else model
        node = trie.find_node(ids)
        banned = base_banned | {
            token_id
            for token_id in (
                tokenizer.id_for(token) for token in slots.unbound_slot_tokens(bindings)
            )
            if token_id is not None
        }

        samples: List[Dict] = []
        for sample_index in range(args.samples):
            generated, _ = trie.generate(
                node,
                args.max_new,
                rng=random.Random(args.seed + index * 1009 + sample_index),
                attention=args.attention,
                lookahead=args.lookahead,
                beam=args.beam,
                branch=args.branch,
                banned=banned,
                stop=end_id,
                greedy=args.temperature <= 0 and args.samples == 1,
            )
            code = strip_code_fence(
                slots.decode_with_slots(tokenizer, generated, bindings)
            )
            stopped = bool(generated) and generated[-1] == end_id
            execution = {"ok": None, "reason": "not-executed", "stdout": "", "stderr": ""}
            if execute:
                result = execute_luau(
                    code,
                    row.get("harness", {}),
                    args.luau_bin,
                    timeout=args.timeout,
                )
                execution = {
                    "ok": result.ok,
                    "reason": result.reason,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "syntax_error": result.syntax_error,
                }
            samples.append(
                {
                    "sample": sample_index,
                    "code": code,
                    "stopped": stopped,
                    "token_count": len(generated),
                    "execution": execution,
                }
            )

        first_ok = bool(samples[0]["execution"]["ok"]) if execute else None
        any_ok = any(bool(s["execution"]["ok"]) for s in samples) if execute else None
        any_syntax = any(
            not bool(s["execution"].get("syntax_error", False)) for s in samples
        ) if execute else None
        record = {
            "id": row.get("id"),
            "family": family,
            "instruction": instruction,
            "bindings": bindings.to_json(),
            "canonical": slots.canonicalize(instruction, bindings),
            "samples": samples,
            "pass1": first_ok,
            "passk": any_ok,
        }
        records.append(record)
        if execute:
            stats = per_family[family]
            stats["n"] += 1
            stats["pass1"] += int(bool(first_ok))
            stats["passk"] += int(bool(any_ok))
            stats["syntax"] += int(bool(any_syntax))
            stats["tokens"] += sum(s["token_count"] for s in samples)
        else:
            stats = per_family[family]
            stats["n"] += 1
            stats["tokens"] += sum(s["token_count"] for s in samples)

        if execute and not first_ok and len(failures) < args.show_failures:
            failures.append(
                {
                    "id": row.get("id"),
                    "family": family,
                    "instruction": instruction,
                    "code": samples[0]["code"],
                    "reason": samples[0]["execution"]["reason"],
                    "stderr": samples[0]["execution"]["stderr"][:300],
                }
            )
        if args.show_samples and index <= args.show_samples:
            print(f"\n[{index}] {row.get('id')} ({family})")
            print(f"instruction: {instruction}")
            print(f"canonical:   {record['canonical']}")
            print(f"code:\n{samples[0]['code']}")

        if index % 50 == 0:
            print(f"... {index}/{len(rows)} ({time.time()-started:.1f}s)", flush=True)

    elapsed = time.time() - started
    print("\nper-family:")
    total_n = total_pass1 = total_passk = total_syntax = total_tokens = 0
    for family in sorted(per_family):
        item = per_family[family]
        total_n += item["n"]
        total_pass1 += item["pass1"]
        total_passk += item["passk"]
        total_syntax += item["syntax"]
        total_tokens += item["tokens"]
        if execute:
            print(
                f"  {family:32s} n={item['n']:3d} "
                f"pass@1={item['pass1']/max(item['n'],1):6.2%} "
                f"pass@{args.samples}={item['passk']/max(item['n'],1):6.2%} "
                f"syntax={item['syntax']/max(item['n'],1):6.2%}"
            )
        else:
            print(f"  {family:32s} n={item['n']:3d} tokens={item['tokens']}")

    if execute:
        print(
            f"\noverall: n={total_n} "
            f"pass@1={total_pass1/max(total_n,1):.2%} "
            f"pass@{args.samples}={total_passk/max(total_n,1):.2%} "
            f"syntax={total_syntax/max(total_n,1):.2%} "
            f"tokens/sample={total_tokens/max(total_n*args.samples,1):.1f} "
            f"wall={elapsed:.1f}s"
        )
    else:
        print(
            f"\noverall: n={total_n} generated (not executed); "
            f"tokens/sample={total_tokens/max(total_n*args.samples,1):.1f} "
            f"wall={elapsed:.1f}s"
        )

    for failure in failures:
        print(f"\nFAIL {failure['id']} ({failure['reason']})")
        print(f"  instruction: {failure['instruction']}")
        print(f"  code:\n{failure['code']}")
        if failure["stderr"]:
            print(f"  stderr: {failure['stderr']}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
