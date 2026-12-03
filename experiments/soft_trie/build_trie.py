#!/usr/bin/env python3
"""Build a soft context trie from the Luau task corpus.

Examples
--------

Smoke build (2,000 rows, depth 6)::

    python3 experiments/soft_trie/build_trie.py \
      --tasks data/luau-tasks/train.jsonl --limit 2000 --max-depth 32

Build and immediately try a held-out value::

    python3 experiments/soft_trie/build_trie.py \
      --tasks data/luau-tasks/train.jsonl --limit 2000 --max-depth 32 \
      --demo --prompt "Write a for loop in Luau that runs from 1 to 50 and prints every number."

The output directory contains ``trie.bin`` and ``manifest.json``; the extended
tokenizer (with ``<num:k>``/``<id:k>``/``<str:k>`` special tokens) is written
next to them so decoding does not depend on the BPE training run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from bpe_tokenizer import BpeTokenizer, load_tokenizer  # noqa: E402

import router as router_mod  # noqa: E402
import slots  # noqa: E402
from soft_trie import ContextTrie, TrieBundle  # noqa: E402

DEFAULT_TASKS = REPO_ROOT / "data" / "luau-tasks" / "train.jsonl"
DEFAULT_TOKENIZER = (
    REPO_ROOT
    / "apps"
    / "only-gates-ai"
    / "public"
    / "models"
    / "tiny-gpt-luau"
    / "tokenizer.json"
)
DEFAULT_OUT = SCRIPT_DIR / "artifacts" / "trie.bin"
DEFAULT_MANIFEST = SCRIPT_DIR / "artifacts" / "manifest.json"
DEFAULT_TOKENIZER_OUT = SCRIPT_DIR / "artifacts" / "tokenizer.json"

CHAT_SPECIALS = ("<|pad|>", "<|user|>", "<|assistant|>", "<|end|>", "<|facts|>")


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extend_tokenizer(base: BpeTokenizer, extra_specials: Sequence[str]) -> BpeTokenizer:
    data = base.to_json()
    vocab: List[str] = list(data["vocab"])
    specials: List[str] = list(data.get("specialTokens", []))
    seen = set(vocab)
    for token in list(CHAT_SPECIALS) + list(extra_specials):
        if token in seen:
            continue
        vocab.append(token)
        specials.append(token)
        seen.add(token)
    # Preserve order, drop duplicates.
    specials = list(dict.fromkeys(specials))
    return BpeTokenizer({"version": 1, "specialTokens": specials, "vocab": vocab,
                         "merges": data["merges"]})


def token_sequence(
    tokenizer: BpeTokenizer,
    instruction: str,
    answer: str,
    bindings: slots.Bindings,
    use_slots: bool,
    code_vars: slots.CodeVars | None = None,
    intent: str | None = None,
) -> List[int]:
    if use_slots:
        intent_token = slots.intent_token(intent or slots.classify_intent(instruction))
    else:
        intent_token = ""
    if use_slots:
        instruction = slots.canonicalize(instruction, bindings)
        code_vars = code_vars or slots.extract_code_vars(answer, bindings)
        answer = slots.canonicalize_code(answer, bindings, code_vars)
        signature = slots.count_signature(bindings)
    else:
        signature = ""
    prompt = f"<|user|>Task: {instruction}<|assistant|>"
    # The control tokens start the answer so they stay in the finite context
    # through the template-selection steps. Decoding forces the same prefix.
    text = prompt + intent_token + signature + answer + "<|end|>"
    return tokenizer.encode(text)


def build_trie(
    rows: Sequence[Mapping[str, object]],
    tokenizer: BpeTokenizer,
    max_depth: int,
    use_slots: bool,
    sample_rows: Sequence[Mapping[str, object]] = (),
    per_intent: bool = False,
    classify=slots.classify_intent,
) -> ContextTrie | TrieBundle:
    if per_intent:
        bundle = TrieBundle(max_depth=max_depth)
        for row in rows:
            instruction = str(row.get("instruction", ""))
            answer = str(row.get("code", ""))
            bindings = slots.extract_bindings(instruction)
            code_vars = slots.extract_code_vars(answer, bindings)
            intent = classify(instruction)
            token_ids = token_sequence(
                tokenizer, instruction, answer, bindings, use_slots, code_vars,
                intent=intent,
            )
            bundle.add(intent, token_ids)
        for row in sample_rows:
            instruction = str(row.get("instruction", ""))
            text = str(row.get("text", row.get("completion", "")))
            if not text:
                continue
            bindings = slots.extract_bindings(instruction)
            code_vars = slots.extract_code_vars(text, bindings)
            intent = classify(instruction)
            token_ids = token_sequence(
                tokenizer, instruction, text, bindings, use_slots, code_vars,
                intent=intent,
            )
            bundle.add(intent, token_ids)
        bundle.freeze()
        return bundle

    trie = ContextTrie(max_depth=max_depth)
    for row in rows:
        instruction = str(row.get("instruction", ""))
        answer = str(row.get("code", ""))
        bindings = slots.extract_bindings(instruction)
        code_vars = slots.extract_code_vars(answer, bindings)
        intent = classify(instruction)
        token_ids = token_sequence(
            tokenizer, instruction, answer, bindings, use_slots, code_vars,
            intent=intent,
        )
        trie.add_sequence(token_ids)

    # Teacher-generated continuations: same prompt, canonicalized with the
    # instruction's own bindings, then counted.
    for row in sample_rows:
        instruction = str(row.get("instruction", ""))
        text = str(row.get("text", row.get("completion", "")))
        if not text:
            continue
        bindings = slots.extract_bindings(instruction)
        code_vars = slots.extract_code_vars(text, bindings)
        intent = classify(instruction)
        token_ids = token_sequence(
            tokenizer, instruction, text, bindings, use_slots, code_vars,
            intent=intent,
        )
        trie.add_sequence(token_ids)

    trie.freeze()
    return trie


def banned_slot_ids(
    tokenizer: BpeTokenizer, bindings: slots.Bindings
) -> set[int]:
    banned: set[int] = set()
    for token in slots.unbound_slot_tokens(bindings):
        token_id = tokenizer.id_for(token)
        if token_id is not None:
            banned.add(token_id)
    return banned


def demo(
    model: ContextTrie | TrieBundle,
    tokenizer: BpeTokenizer,
    prompt: str,
    max_new: int,
    lookahead: int,
    beam: int,
    branch: int,
    attention: bool,
    greedy: bool,
    seed: int,
    router: router_mod.NaiveBayesRouter | None = None,
) -> None:
    bindings = slots.extract_bindings(prompt)
    canonical = slots.canonicalize(prompt, bindings)
    intent = router.predict(prompt) if router is not None else slots.classify_intent(prompt)
    signature = slots.intent_token(intent) + slots.count_signature(bindings)
    prefix = f"<|user|>Task: {canonical}<|assistant|>{signature}"
    token_ids = tokenizer.encode(prefix)
    trie = model.get(intent) if isinstance(model, TrieBundle) else model
    node = trie.find_node(token_ids)
    banned = banned_slot_ids(tokenizer, bindings)
    end_id = tokenizer.id_for("<|end|>")

    print(f"intent: {intent}")
    print("bindings:")
    for key, value in bindings.slot_values().items():
        print(f"  {key} = {value!r}")
    print("canonical prompt:")
    print(f"  {canonical}")
    print("generated token ids:", end=" ")
    generated, _ = trie.generate(
        node,
        max_new,
        rng=random.Random(seed),
        attention=attention,
        lookahead=lookahead,
        beam=beam,
        branch=branch,
        banned=banned,
        stop=end_id,
        greedy=greedy,
    )
    print(generated)
    pieces = [
        tokenizer.vocab[token_id]
        for token_id in generated
        if 0 <= token_id < len(tokenizer.vocab)
    ]
    print("generated tokens:", pieces)
    print("decoded:")
    print(slots.decode_with_slots(tokenizer, generated, bindings))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--samples", type=Path, action="append", default=[])
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--tokenizer-out", type=Path, default=DEFAULT_TOKENIZER_OUT)
    parser.add_argument("--router-out", type=Path,
                        default=SCRIPT_DIR / "artifacts" / "router.bin")
    parser.add_argument("--no-router", action="store_true",
                        help="use the hand-written intent rules instead")
    parser.add_argument("--max-depth", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--max-nodes", type=int, default=0,
                        help="0 disables the node budget")
    parser.add_argument("--gain-delta", type=float, default=0.0)
    parser.add_argument("--per-intent", action="store_true",
                        help="build one expert trie per routed intent")
    parser.add_argument("--no-slots", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new", type=int, default=160)
    parser.add_argument("--lookahead", type=int, default=0)
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--branch", type=int, default=4)
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()

    started = time.time()
    all_rows = list(iter_jsonl(args.tasks))
    rows = list(all_rows)
    if args.limit and args.limit < len(rows):
        rng = random.Random(args.seed)
        rng.shuffle(rows)
        rows = rows[: args.limit]
    sample_rows: List[Dict] = []
    for path in args.samples:
        sample_rows.extend(iter_jsonl(path))

    router = None
    router_val_accuracy = None
    if not args.no_router:
        router = router_mod.NaiveBayesRouter().fit(all_rows)
        val_path = args.tasks.parent / "val.jsonl"
        if val_path.exists():
            correct, total, _ = router.accuracy(iter_jsonl(val_path))
            if total:
                router_val_accuracy = correct / total
        print(
            f"router: intents={len(router.intents)} vocab={router.vocab_size} "
            f"val_acc={router_val_accuracy if router_val_accuracy is None else f'{router_val_accuracy:.2%}'}",
            flush=True,
        )
        args.router_out.parent.mkdir(parents=True, exist_ok=True)
        router.save(args.router_out)
    classify = router.predict if router is not None else slots.classify_intent

    base_tokenizer = load_tokenizer(args.tokenizer)
    tokenizer = extend_tokenizer(
        base_tokenizer,
        slots.slot_tokens()
        + slots.slot_count_tokens()
        + slots.var_slot_tokens()
        + slots.intent_tokens(),
    )
    use_slots = not args.no_slots

    print(
        f"building: rows={len(rows):,} samples={len(sample_rows):,} "
        f"depth={args.max_depth} slots={use_slots} tokenizer={len(tokenizer.vocab):,}",
        flush=True,
    )
    trie = build_trie(
        rows, tokenizer, args.max_depth, use_slots, sample_rows,
        per_intent=args.per_intent, classify=classify,
    )
    before = trie.stats()
    print(f"built: {before}", flush=True)

    if args.min_count > 1 or args.max_nodes or args.gain_delta > 0:
        trie = trie.prune(
            min_count=args.min_count,
            max_nodes=args.max_nodes or None,
            gain_delta=args.gain_delta,
        )
        print(f"pruned: {trie.stats()}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    trie.save(args.out)
    args.tokenizer_out.parent.mkdir(parents=True, exist_ok=True)
    args.tokenizer_out.write_text(
        json.dumps(tokenizer.to_json(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "format": "only-gates-soft-context-trie",
        "version": 1,
        "created_unix": int(time.time()),
        "args": {
            "tasks": str(args.tasks),
            "samples": [str(path) for path in args.samples],
            "max_depth": args.max_depth,
            "limit": args.limit,
            "seed": args.seed,
            "min_count": args.min_count,
            "max_nodes": args.max_nodes,
            "gain_delta": args.gain_delta,
            "slots": use_slots,
            "per_intent": args.per_intent,
        },
        "data": {
            "tasks_sha256": sha256_file(args.tasks),
            "samples_sha256": [sha256_file(path) for path in args.samples],
        },
        "tokenizer": {
            "source": str(args.tokenizer),
            "source_sha256": sha256_file(args.tokenizer),
            "vocab": len(tokenizer.vocab),
            "special_tokens": len(tokenizer.special_tokens),
        },
        "slot_kinds": {
            "num": slots.MAX_NUM_SLOTS,
            "id": slots.MAX_ID_SLOTS,
            "str": slots.MAX_STR_SLOTS,
        },
        "var_defaults": slots.DEFAULT_VAR_NAMES,
        "intents": list(slots.INTENT_TOKENS),
        "router": None if router is None else {
            "path": str(args.router_out),
            "format": router_mod.FORMAT,
            "intents": list(router.intents),
            "vocab_size": router.vocab_size,
            "val_accuracy": router_val_accuracy,
        },
        "stats": trie.stats(),
        "wall_seconds": round(time.time() - started, 2),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {args.manifest}", flush=True)

    if args.demo:
        prompt = args.prompt or (
            "Write a for loop in Luau that runs from 1 to 50 and prints every number."
        )
        demo(
            trie,
            tokenizer,
            prompt,
            max_new=args.max_new,
            lookahead=args.lookahead,
            beam=args.beam,
            branch=args.branch,
            attention=args.attention,
            greedy=args.greedy,
            seed=args.seed,
            router=router,
        )


if __name__ == "__main__":
    main()
