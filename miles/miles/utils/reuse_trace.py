"""Optional, per-experiment timing on one host. All workers share CLOCK_MONOTONIC."""

import hashlib
import json
import os
import time


def trace(kind, start, **data):
    end = time.monotonic()
    if path := os.environ.get("MILES_REUSE_TRACE"):
        row = dict(kind=kind, start=start, end=end, **data)
        with open(path, "a", encoding="utf8") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def prompts(rollout_id, groups):
    if os.environ.get("MILES_REUSE_TRACE"):
        hashes = [hashlib.sha256(str(g[0].prompt).encode()).hexdigest() for g in groups]
        trace("prompts", time.monotonic(), rollout=rollout_id, hashes=hashes, samples=sum(map(len, groups)))
