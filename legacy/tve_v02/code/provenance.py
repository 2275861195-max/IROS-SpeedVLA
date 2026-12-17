"""Stable identifiers used by paired evaluator runs."""

import hashlib
import json


def derive_policy_seed(suite, task_id, init_id, key_id=0):
    payload = json.dumps(
        ["pi05-retiming-scout-v3", suite, int(task_id), int(init_id), int(key_id)],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def sha256_json(value):
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
