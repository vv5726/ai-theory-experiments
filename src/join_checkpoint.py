"""Reassemble results/baseline_gpt.pt from its sharded parts.

The checkpoint is stored as results/baseline_gpt.pt.partNN files so it can be
kept in the repo over a slow/limited connection. Run this if
results/baseline_gpt.pt is missing; exp_d.py also calls it automatically.
"""
import hashlib
import json
import os

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
TARGET = os.path.join(RESULTS, "baseline_gpt.pt")
MANIFEST = os.path.join(RESULTS, "baseline_gpt.pt.manifest.json")


def join_checkpoint():
    if os.path.exists(TARGET):
        return TARGET
    with open(MANIFEST, encoding="utf-8") as f:
        man = json.load(f)
    data = b""
    for name in man["parts"]:
        with open(os.path.join(RESULTS, name), "rb") as fh:
            data += fh.read()
    assert hashlib.sha256(data).hexdigest() == man["sha256"], "checkpoint checksum mismatch"
    tmp = TARGET + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, TARGET)
    return TARGET


if __name__ == "__main__":
    path = join_checkpoint()
    print("checkpoint ready:", path, os.path.getsize(path), "bytes")
