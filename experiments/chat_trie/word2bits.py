#!/usr/bin/env python3
"""Build compact Word2Bits assets for matmul-free semantic retrieval.

The source archive is the 1-bit 800-dimensional, 400K-vocabulary file from
Word2Bits (Apache-2.0). We keep the first N frequency-sorted words and sample
`bits` evenly spaced dimensions, packing the signs LSB-first.

    python3 experiments/chat_trie/word2bits.py \
      --archive experiments/chat_trie/data/word2bits/w2b.tar.gz \
      --out experiments/chat_trie/data/word2bits/50k-256 \
      --words 50000 --bits 256
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def build(archive: Path, out_dir: Path, words: int, bits: int) -> None:
    if bits % 8 != 0:
        raise SystemExit("bits must be a multiple of 8")
    out_dir.mkdir(parents=True, exist_ok=True)
    width = bits // 8
    selected: List[int] = []
    vocab: List[str] = []
    packed = bytearray()
    seen = set()

    with tarfile.open(archive, "r:gz") as tar:
        member = next(
            (item for item in tar.getmembers() if item.isfile()), None
        )
        if member is None:
            raise SystemExit("archive has no file")
        handle = tar.extractfile(member)
        if handle is None:
            raise SystemExit("cannot read archive member")
        header = handle.readline().decode("utf-8").split()
        if len(header) < 2:
            raise SystemExit("unexpected Word2Bits header")
        dimensions = int(header[1])
        selected = [int(index * dimensions / bits) for index in range(bits)]
        for line in handle:
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            parts = text.split()
            if len(parts) < dimensions + 1:
                continue
            word = parts[0]
            if word in seen:
                continue
            seen.add(word)
            value = 0
            for bit, dimension in enumerate(selected):
                # 1-bit Word2Bits values are ±0.3333; the sign is the bit.
                if parts[dimension + 1][:1] != "-":
                    value |= 1 << bit
            vocab.append(word)
            packed += value.to_bytes(width, "little")
            if len(vocab) >= words:
                break

    (out_dir / "words.json").write_text(
        json.dumps(vocab, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "vectors.bin").write_bytes(bytes(packed))
    (out_dir / "manifest.json").write_text(
        json.dumps({
            "format": "word2bits-compact",
            "version": 1,
            "words": len(vocab),
            "bits": bits,
            "source_dimensions": dimensions,
            "selected_dimensions": selected,
            "bytes": len(packed),
            "license": "Apache-2.0; derived from Word2Bits 1-bit 800d",
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {out_dir}: {len(vocab):,} words, {bits} bits, "
        f"{len(packed):,} bytes"
    )


def load_asset(directory: Path) -> Tuple[List[str], Dict[str, int], int]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    bits = int(manifest["bits"])
    width = bits // 8
    words = json.loads((directory / "words.json").read_text(encoding="utf-8"))
    data = (directory / "vectors.bin").read_bytes()
    if len(data) != len(words) * width:
        raise ValueError("word2bits asset size mismatch")
    vectors = {
        word: int.from_bytes(data[index * width:(index + 1) * width], "little")
        for index, word in enumerate(words)
    }
    return words, vectors, bits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--words", type=int, default=50000)
    parser.add_argument("--bits", type=int, default=256)
    args = parser.parse_args()
    build(args.archive, args.out, args.words, args.bits)


if __name__ == "__main__":
    main()
