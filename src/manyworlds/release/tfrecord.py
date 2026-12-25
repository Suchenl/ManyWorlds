"""Dependency-free TFRecord + ``tf.train.Example`` reader (enough for Open X-Embodiment RLDS shards).

TensorFlow only exists in the ``openx`` env; the release exporter runs elsewhere, so the record
framing (u64 length, u32 crc, payload, u32 crc) and the three Example feature lists are decoded by
hand. CRCs are not verified.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def iter_records(path: str | Path):
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (n,) = struct.unpack("<Q", head[:8])
            data = f.read(n)
            f.read(4)
            yield data


def read_record(path: str | Path, k: int) -> bytes:
    """k-th record of a shard; earlier payloads are skipped by seeking."""
    with open(path, "rb") as f:
        for i in range(k + 1):
            head = f.read(12)
            if len(head) < 12:
                raise IndexError(f"{path}: only {i} records")
            (n,) = struct.unpack("<Q", head[:8])
            if i == k:
                return f.read(n)
            f.seek(n + 4, 1)
    raise IndexError(k)


def _varint(b: bytes, i: int) -> tuple[int, int]:
    out = shift = 0
    while True:
        c = b[i]
        i += 1
        out |= (c & 0x7F) << shift
        if c < 0x80:
            return out, i
        shift += 7


def _fields(b: bytes):
    """(field number, wire type, value) over one protobuf message; length-delimited values are bytes."""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v, i = b[i:i + 8], i + 8
        elif wt == 2:
            ln, i = _varint(b, i)
            v, i = b[i:i + ln], i + ln
        elif wt == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
        yield num, wt, v


def _int64s(payload: bytes) -> list[int]:
    out, i = [], 0
    while i < len(payload):
        v, i = _varint(payload, i)
        out.append(v - (1 << 64) if v >= 1 << 63 else v)
    return out


def _feature(b: bytes):
    """Feature -> list[bytes] | np.float32 array | np.int64 array."""
    for num, _, v in _fields(b):
        if num == 1:      # BytesList
            return [x for n2, _, x in _fields(v) if n2 == 1]
        if num == 2:      # FloatList (packed or not)
            vals = []
            for n2, _, x in _fields(v):
                if n2 == 1:          # packed (wire 2) or a single fixed32 (wire 5): both are raw <f4 bytes
                    vals.append(np.frombuffer(x, "<f4"))
            return np.concatenate(vals).astype(np.float32) if vals else np.zeros(0, np.float32)
        if num == 3:      # Int64List
            vals = []
            for n2, wt, x in _fields(v):
                if n2 == 1:
                    vals += _int64s(x) if wt == 2 else [x - (1 << 64) if x >= 1 << 63 else x]
            return np.asarray(vals, np.int64)
    return []


def parse_example(record: bytes) -> dict:
    """{feature key: list[bytes] | float32 array | int64 array}."""
    out = {}
    for num, _, features in _fields(record):
        if num != 1:
            continue
        for n2, _, entry in _fields(features):
            if n2 != 1:
                continue
            key, val = None, None
            for n3, _, x in _fields(entry):
                if n3 == 1:
                    key = x.decode()
                elif n3 == 2:
                    val = _feature(x)
            if key is not None:
                out[key] = val if val is not None else []
    return out
