#!/usr/bin/env python3
"""Frames for the q4_gemv kernels: gen_corpus.py OUT_DIR. Finite scales and signed Q8 inputs."""
import pathlib
import random
import struct
import sys

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(20)


def scale(base):
    return struct.pack("<H", base | rng.randrange(0x400) | (rng.randrange(2) << 15))


def frame(bpr, groups, inputs, digits):
    x = b"".join(
        scale(0x3000) + bytes(rng.choice(digits) & 0xFF for _ in range(32)) for _ in range(bpr * inputs)
    )
    w = b"".join(b"".join(scale(0x2C00) for _ in range(8)) + rng.randbytes(128) for _ in range(bpr * groups))
    return b"Q4X8" + struct.pack("<4H", bpr, groups, inputs, 0) + x + w


every = list(range(-127, 128))
shapes = {
    "edge_one": (1, 1, 1, every),
    "edge_five_inputs": (3, 2, 5, every),
    "edge_extremes": (28, 2, 6, [-127, 127]),
    # One layer of a 0.5B model: 896 columns and 448 rows, then 4864 columns and 128 rows.
    "speed_wide": (28, 56, 512, every),
    "speed_long": (152, 16, 256, every),
}
for name, (bpr, groups, inputs, digits) in shapes.items():
    (out / f"{name}.bin").write_bytes(frame(bpr, groups, inputs, digits))

# Eight rows of -8 with unit scales, including the asymmetric Q8 endpoint.
unit = struct.pack("<H", 0x3C00)
for magnitude in (127, 128):
    header = b"Q4X8" + struct.pack("<4H", 1, 1, 1, 0)
    data = unit + bytes([256 - magnitude]) * 32 + unit * 8 + b"\x88" * 128
    (out / f"edge_neg_{magnitude}.bin").write_bytes(header + data)
