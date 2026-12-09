"""ABR stability calibration trading switch-score accuracy against payload size (initial implementation)."""

from __future__ import annotations

import struct

_MAGIC = b"ABRS"
_BUCKETS = 8


def _clamp(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _bucket(value):
    index = int(float(value) * _BUCKETS)
    if index < 0:
        return 0
    if index >= _BUCKETS:
        return _BUCKETS - 1
    return index


def _byte(value):
    return int(round(_clamp(value) * 255.0))


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    capacity = 1 + max(int(item["c"]) for item in samples)
    totals = [[0.0] * _BUCKETS for _ in range(capacity)]
    counts = [[0] * _BUCKETS for _ in range(capacity)]
    grand_total = 0.0
    for item in samples:
        cls = int(item["c"])
        bucket = _bucket(item["v"])
        value = float(item["y"])
        grand_total += value
        if 0 <= cls < capacity:
            totals[cls][bucket] += value
            counts[cls][bucket] += 1
    fallback = _byte(grand_total / len(samples))
    table = []
    for cls in range(capacity):
        row = []
        for bucket in range(_BUCKETS):
            count = counts[cls][bucket]
            row.append(_byte(totals[cls][bucket] / count) if count else fallback)
        table.append(row)
    return {"table": table, "fallback": fallback}


def score(model, queries):
    table = model["table"]
    fallback = model["fallback"] / 255.0
    out = []
    for query in queries:
        cls = int(query["c"])
        bucket = _bucket(query["v"])
        if 0 <= cls < len(table):
            out.append(table[cls][bucket] / 255.0)
        else:
            out.append(fallback)
    return out


def serialize(model):
    body = bytes(value for row in model["table"] for value in row)
    return _MAGIC + struct.pack("<B", model["fallback"]) + body


def deserialize(data):
    if len(data) < 5 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    rows, remainder = divmod(len(data) - 5, _BUCKETS)
    if remainder or rows < 1:
        raise ValueError("bad payload length")
    fallback = data[4]
    table = []
    offset = 5
    for _ in range(rows):
        table.append(list(data[offset:offset + _BUCKETS]))
        offset += _BUCKETS
    return {"table": table, "fallback": fallback}
