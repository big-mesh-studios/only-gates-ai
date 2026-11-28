#!/usr/bin/env python3
"""Render the ASCII sample blocks from a generate_colab.py log as a PNG grid.

ASCII at 28 columns is a poor way to judge image quality: human vision finds
digits in noise. This turns the ``--- generated N ---`` blocks into an image so
the samples can be assessed at a glance, and labels each cell.

    python3 render_samples.py colab-output.txt samples.png
"""

import argparse
import pathlib
import re
import struct
import zlib

FONT = {
    0: ("111", "101", "101", "101", "111"),
    1: ("010", "110", "010", "010", "111"),
    2: ("111", "001", "111", "100", "111"),
    3: ("111", "001", "111", "001", "111"),
    4: ("101", "101", "111", "001", "001"),
    5: ("111", "100", "111", "001", "111"),
    6: ("111", "100", "111", "101", "111"),
    7: ("111", "001", "001", "001", "001"),
    8: ("111", "101", "111", "101", "111"),
    9: ("111", "101", "111", "001", "111"),
}


def parse(text):
    """Collect (label, rows) sample blocks from the log."""
    blocks = []
    rows = None
    for line in text.splitlines():
        header = re.match(r"--- generated (\d+) ---", line)
        if header:
            rows = []
            blocks.append((int(header.group(1)), rows))
            continue
        if rows is None:
            continue
        content = line.strip()
        if content and set(content) <= {".", "#"}:
            rows.append([1 if character == "#" else 0 for character in content])
        elif rows and len(rows) >= 2:
            rows = None
    return [
        (label, rows)
        for label, rows in blocks
        if len(rows) >= 2 and all(len(row) == len(rows[0]) for row in rows)
    ]


def write_png(path, width, height, pixels):
    raw = b"".join(
        b"\x00" + b"".join(bytes(pixel) for pixel in row) for row in pixels
    )

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    pathlib.Path(path).write_bytes(png)
    return len(png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("out", nargs="?", default="samples.png")
    parser.add_argument("--scale", type=int, default=7)
    parser.add_argument("--columns", type=int, default=5)
    args = parser.parse_args()

    blocks = parse(pathlib.Path(args.log).read_text(errors="replace"))
    if not blocks:
        raise SystemExit("no sample blocks found")
    size = len(blocks[0][1][0])
    scale, pad, label_height = args.scale, 10, 30
    cell = size * scale
    columns = min(args.columns, len(blocks))
    rows = (len(blocks) + columns - 1) // columns
    width = columns * (cell + pad) + pad
    height = rows * (cell + label_height + pad) + pad
    pixels = [[(24, 24, 28)] * width for _ in range(height)]

    for index, (label, grid) in enumerate(blocks):
        left = pad + (index % columns) * (cell + pad)
        top = pad + (index // columns) * (cell + label_height + pad)
        for y in range(size):
            for x in range(size):
                colour = (235, 235, 240) if grid[y][x] else (48, 48, 56)
                for dy in range(scale):
                    for dx in range(scale):
                        pixels[top + y * scale + dy][left + x * scale + dx] = colour
        glyph = FONT.get(label)
        if glyph is None:
            continue
        for gy, line in enumerate(glyph):
            for gx, bit in enumerate(line):
                if bit != "1":
                    continue
                for dy in range(4):
                    for dx in range(4):
                        pixels[top + cell + 10 + gy * 4 + dy][
                            left + 4 + gx * 14 + dx
                        ] = (255, 210, 90)

    written = write_png(args.out, width, height, pixels)
    print(f"{len(blocks)} samples {size}x{size} -> {args.out} ({written} bytes)")


if __name__ == "__main__":
    main()
