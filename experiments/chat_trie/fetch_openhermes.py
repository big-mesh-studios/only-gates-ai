#!/usr/bin/env python3
"""Fetch a spread sample of OpenHermes 2.5 without downloading the full archive.

Uses the Hugging Face datasets-server rows API. Each batch is 100 rows; offsets
are spread across the split so the sample is not one contiguous topic block.

Output rows are normalized to:
  {"id", "source", "system", "messages": [{"role", "text"}, ...]}

    python3 experiments/chat_trie/fetch_openhermes.py --rows 8000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import requests

DATASET = "teknium/OpenHermes-2.5"
SIZE_URL = f"https://datasets-server.huggingface.co/size?dataset={DATASET.replace('/', '%2F')}"
ROWS_URL = "https://datasets-server.huggingface.co/rows"


def conversation_text(row: Dict) -> str:
    parts: List[str] = []
    system = row.get("system_prompt") or ""
    if system:
        parts.append(f"system:{system}")
    for turn in row.get("conversations") or []:
        role = str(turn.get("from", "")).lower()
        role = {"human": "user", "gpt": "assistant", "system": "system"}.get(role, role)
        parts.append(f"{role}:{turn.get('value', '')}")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=8000)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "openhermes-sample.jsonl")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--append", action="store_true",
                        help="append to an existing output and skip seen rows")
    args = parser.parse_args()

    session = requests.Session()
    total = 1_000_000
    try:
        size = session.get(SIZE_URL, timeout=30).json()
        for item in size.get("size", {}).get("splits", []):
            if item.get("split") == "train":
                total = int(item.get("num_rows", total))
                break
    except Exception as error:
        print(f"size lookup failed ({error}); assuming {total:,} rows")

    rng = random.Random(args.seed)
    seen = set()
    rows: List[Dict] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.append and args.out.exists():
        for line in args.out.open("r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            digest = hashlib.sha256(
                json.dumps(row.get("messages", []), sort_keys=True,
                           ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            rows.append(row)
        print(f"resume: {len(rows):,} rows already present", flush=True)
    out_handle = args.out.open("a" if args.append else "w", encoding="utf-8")
    batch = 100

    def fetch_batch(offset: int) -> Optional[Dict]:
        for attempt in range(4):
            try:
                response = requests.get(
                    ROWS_URL,
                    params={
                        "dataset": DATASET,
                        "config": "default",
                        "split": "train",
                        "offset": offset,
                        "length": batch,
                    },
                    timeout=60,
                )
                if response.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                response.raise_for_status()
                time.sleep(0.03)
                return response.json()
            except Exception as error:
                if attempt == 3:
                    print(f"batch at {offset} failed: {error}", flush=True)
                    return None
                time.sleep(0.5 * (attempt + 1))
        return None

    target_batches = math.ceil(args.rows / batch) + 20
    offsets = [rng.randrange(0, max(1, total - batch)) for _ in range(target_batches)]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(fetch_batch, offset): offset for offset in offsets}
        for future in as_completed(futures):
            offset = futures[future]
            payload = future.result()
            if payload is None:
                continue
            added = 0
            for item in payload.get("rows", []):
                row = item.get("row") or {}
                text = conversation_text(row)
                if not text:
                    continue
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                messages = []
                if row.get("system_prompt"):
                    messages.append({"role": "system", "text": row["system_prompt"]})
                for turn in row.get("conversations") or []:
                    role = str(turn.get("from", "")).lower()
                    role = {"human": "user", "gpt": "assistant", "system": "system"}.get(
                        role, role
                    )
                    text_value = str(turn.get("value", ""))
                    if text_value:
                        messages.append({"role": role, "text": text_value})
                if not any(message["role"] == "user" for message in messages):
                    continue
                record = {
                    "id": row.get("id") or digest[:16],
                    "source": row.get("source") or row.get("category") or "unknown",
                    "system": row.get("system_prompt") or "",
                    "messages": messages,
                }
                rows.append(record)
                out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_handle.flush()
                added += 1
            print(
                f"{len(rows):,}/{args.rows:,} rows (offset {offset}, +{added})",
                flush=True,
            )
            if len(rows) >= args.rows:
                for pending in futures:
                    if not pending.done():
                        pending.cancel()
                break

    out_handle.close()
    rows = rows[: args.rows]
    rng.shuffle(rows)

    chars = sum(len(message["text"]) for row in rows for message in row["messages"])
    turns = sum(len(row["messages"]) for row in rows)
    print(f"wrote {len(rows):,} rows, {chars:,} chars, {turns:,} turns -> {args.out}")


if __name__ == "__main__":
    main()
