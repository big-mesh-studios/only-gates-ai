#!/usr/bin/env python3
"""Export the trained soft context trie as a packed web model.

The Python prototype stores a pickle; the browser cannot use it. This script
writes a deterministic little-endian binary plus a manifest and the extended
tokenizer. The C/WASM reader in ``src/soft_trie.c`` is the authoritative
consumer; keep the two layouts in sync.

Layout (all integers little-endian):
  header: magic "OGST", version, max_depth, intent_count, default_intent,
          word_count, synonym_count, string_count, string_blob_size, reserved
  strings: u32 offsets[string_count], u16 lengths[string_count], pad4, blob
  router:  i32 log_prior[intent_count], i32 unseen[intent_count],
           i32 log_prob[word_count * intent_count] (word-major)
  tries:   for each intent:
             u32 node_count, next_count, child_count,
             i32 parent[node_count], u32 mass[node_count],
             u32 next_off[node_count], u32 next_len[node_count],
             u32 child_off[node_count], u32 child_len[node_count],
             u16 next_token[next_count], pad4, u32 next_count_val[next_count],
             u16 child_token[child_count], pad4, u32 child_node[child_count]

String indices 0..intent_count-1 are intent names; the rest are router words,
sorted by UTF-8 bytes so the C router can binary-search them.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from array import array
from pathlib import Path
from typing import Dict, List, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import router as router_mod  # noqa: E402
import slots  # noqa: E402
from soft_trie import TrieBundle, load_trie_or_bundle  # noqa: E402

DEFAULT_TRIE = SCRIPT_DIR / "artifacts" / "trie-bundle.bin"
DEFAULT_ROUTER = SCRIPT_DIR / "artifacts" / "router.bin"
DEFAULT_TOKENIZER = SCRIPT_DIR / "artifacts" / "tokenizer.json"
DEFAULT_OUT = (
    REPO_ROOT / "apps" / "only-gates-ai" / "public" / "models" / "soft-trie-luau"
)

MAGIC = b"OGST"
VERSION = 1


def _pack_array(typecode: str, values: Sequence[int]) -> bytes:
    data = array(typecode, values)
    if sys.byteorder != "little":
        data.byteswap()
    return data.tobytes()


def pack_u32(values: Sequence[int]) -> bytes:
    return _pack_array("I", values)


def pack_i32(values: Sequence[int]) -> bytes:
    return _pack_array("i", values)


def pack_u16(values: Sequence[int]) -> bytes:
    return _pack_array("H", values)


def write_trie(buf: bytearray, trie) -> None:
    parent: List[int] = []
    mass: List[int] = []
    next_off: List[int] = []
    next_len: List[int] = []
    child_off: List[int] = []
    child_len: List[int] = []
    next_tokens: List[int] = []
    next_counts: List[int] = []
    child_tokens: List[int] = []
    child_nodes: List[int] = []

    for node in trie.nodes:
        parent.append(node.parent)
        mass.append(node.count)
        next_pairs = sorted(node.next_counts.items())
        next_off.append(len(next_tokens))
        next_len.append(len(next_pairs))
        for token, count in next_pairs:
            next_tokens.append(int(token))
            next_counts.append(int(count))
        child_pairs = sorted(node.children.items())
        child_off.append(len(child_tokens))
        child_len.append(len(child_pairs))
        for token, child in child_pairs:
            child_tokens.append(int(token))
            child_nodes.append(int(child))

    buf += pack_u32([len(parent), len(next_tokens), len(child_tokens)])
    buf += pack_i32(parent)
    buf += pack_u32(mass)
    buf += pack_u32(next_off)
    buf += pack_u32(next_len)
    buf += pack_u32(child_off)
    buf += pack_u32(child_len)
    buf += pack_u16(next_tokens)
    while len(buf) % 4:
        buf.append(0)
    buf += pack_u32(next_counts)
    buf += pack_u16(child_tokens)
    while len(buf) % 4:
        buf.append(0)
    buf += pack_u32(child_nodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trie", type=Path, default=DEFAULT_TRIE)
    parser.add_argument("--router", type=Path, default=DEFAULT_ROUTER)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model-name", default="soft-trie-luau")
    args = parser.parse_args()

    bundle = load_trie_or_bundle(args.trie)
    if not isinstance(bundle, TrieBundle):
        raise SystemExit("export_web expects a per-intent bundle, not a single trie")
    router = router_mod.NaiveBayesRouter.load(args.router)

    intents = list(router.intents)
    missing = [intent for intent in intents if intent not in bundle.tries]
    if missing:
        raise SystemExit(f"router intents missing from the bundle: {missing}")
    default_intent = intents.index("loop") if "loop" in intents else 0

    words = sorted(
        {word for intent in intents for word in router.log_prob[intent]},
        key=lambda word: word.encode("utf-8"),
    )
    strings = list(intents) + words
    blob = bytearray()
    offsets: List[int] = []
    lengths: List[int] = []
    for value in strings:
        encoded = value.encode("utf-8")
        if len(encoded) > 0xFFFF:
            raise SystemExit(f"string too long: {value[:40]!r}")
        offsets.append(len(blob))
        lengths.append(len(encoded))
        blob += encoded

    buf = bytearray()
    buf += MAGIC
    buf += pack_u32([
        VERSION,
        int(bundle.max_depth),
        len(intents),
        default_intent,
        len(words),
        0,  # synonym_count; the host normalises router words
        len(strings),
        len(blob),
        0,  # reserved
    ])
    buf += pack_u32(offsets)
    buf += pack_u16(lengths)
    while len(buf) % 4:
        buf.append(0)
    buf += blob
    while len(buf) % 4:
        buf.append(0)

    buf += pack_i32([router.log_prior[intent] for intent in intents])
    buf += pack_i32([router.unseen[intent] for intent in intents])
    log_prob: List[int] = []
    for word in words:
        for intent in intents:
            log_prob.append(int(router.log_prob[intent].get(word, router.unseen[intent])))
    buf += pack_i32(log_prob)

    for intent in intents:
        write_trie(buf, bundle.tries[intent])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "trie.bin").write_bytes(buf)
    (args.out_dir / "tokenizer.json").write_bytes(args.tokenizer.read_bytes())

    bundle_manifest: Dict = {}
    bundle_manifest_path = args.trie.parent / "manifest-bundle.json"
    if bundle_manifest_path.exists():
        bundle_manifest = json.loads(bundle_manifest_path.read_text())

    stats = bundle.stats()
    manifest = {
        "format": "only-gates-soft-trie-web",
        "version": 1,
        "model": args.model_name,
        "created_unix": int(time.time()),
        "trie": "trie.bin",
        "tokenizer": "tokenizer.json",
        "maxDepth": int(bundle.max_depth),
        "intents": intents,
        "defaultIntent": intents[default_intent],
        "varDefaults": slots.DEFAULT_VAR_NAMES,
        "synonyms": dict(router_mod.SYNONYMS),
        "slotKinds": {
            "num": slots.MAX_NUM_SLOTS,
            "id": slots.MAX_ID_SLOTS,
            "str": slots.MAX_STR_SLOTS,
        },
        "stats": {
            "intents": stats["intents"],
            "nodes": stats["nodes"],
            "packedBytes": len(buf),
            "tokenizerBytes": (args.out_dir / "tokenizer.json").stat().st_size,
        },
        "router": {
            "words": len(words),
            "valAccuracy": (bundle_manifest.get("router") or {}).get("val_accuracy"),
        },
        "source": {
            "trie": str(args.trie),
            "router": str(args.router),
            "tokenizer": str(args.tokenizer),
        },
        "license": "Generated task data and model weights are produced by this repository. Luau documentation and the FAQ retain their own MIT licenses.",
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "README.md").write_text(
        "# Soft-trie Luau model\n\n"
        "This folder is generated by\n"
        "`python3 experiments/soft_trie/export_web.py` from the trained\n"
        "soft context trie bundle, integer Q16 router, and extended BPE\n"
        "tokenizer. The **Soft trie** tab runs the trie lookup, backoff,\n"
        "routing, and sampling in the C/WASM module (`src/soft_trie.c`); the\n"
        "host only canonicalises slots and tokenizes text. Its **Run** button\n"
        "executes the generated snippet in a vendored Luau 0.747 WASM VM with\n"
        "an editable prelude.\n\n"
        f"- nodes: {stats['nodes']:,}\n"
        f"- intents: {stats['intents']}\n"
        f"- packed size: {len(buf):,} bytes\n"
        "- tokenizer: 1,988 BPE tokens (including value/control slots)\n",
        encoding="utf-8",
    )

    print(
        f"wrote {args.out_dir} ({len(buf):,} bytes trie.bin, "
        f"{stats['nodes']:,} nodes, {stats['intents']} intents)"
    )


if __name__ == "__main__":
    main()
