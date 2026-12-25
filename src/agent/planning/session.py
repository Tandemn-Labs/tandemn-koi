"""Identities, timing and journal shared by the S4 search and S5 repair."""

import hashlib
import json
import time
from base64 import b64encode
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from enum import Enum

from google.protobuf.message import Message


def _canonical(value):
    if isinstance(value, Message):
        return hashlib.sha256(value.SerializeToString(deterministic=True)).hexdigest()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, set | frozenset):
        return sorted(value)
    if is_dataclass(value):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"unsupported planner identity field {type(value).__name__}")


def fingerprint(value) -> str:
    """Hash values, including protobuf observations and planning metadata, never object IDs."""
    raw = json.dumps(
        value, default=_canonical, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def recording(value):
    """Store data, including the exact protobufs needed to reproduce RM packing."""

    def encode(field):
        if isinstance(field, Message):
            return b64encode(field.SerializeToString(deterministic=True)).decode("ascii")
        return _canonical(field)

    return json.loads(json.dumps(value, default=encode, allow_nan=False))


def predictor_identity(surrogate) -> dict:
    # Composer.version changes on each call to reflect the particular matched profile.
    # The stable identity is its configured stack. Per-call versions live on the rank.
    primary = getattr(surrogate, "primary", surrogate)
    return {
        "primary": getattr(primary, "version", type(primary).__qualname__),
        "benchmark_csv": getattr(getattr(surrogate, "perfdb_backend", None), "version", None),
        "benchmark_mode": getattr(surrogate, "perfdb_mode", None),
        "peers": getattr(surrogate, "peer_mode", None),
        "quantile": getattr(surrogate, "lower_quantile", None),
    }


@dataclass(frozen=True)
class Deadlines:
    search: float
    challenge: float
    finish: float

    @classmethod
    def start(cls, seconds, tick_deadline=None):
        now = time.monotonic()
        end = min(now + seconds, tick_deadline if tick_deadline is not None else now + seconds)
        remaining = max(0.0, end - now)
        return cls(now + remaining * 195 / 240, now + remaining * 225 / 240, end)


class AgentTrace:
    """Only the coordinator writes events; a late model reply never edits the ledger."""

    def __init__(self):
        self.events: list[dict] = []

    def add(self, kind: str, **payload):
        self.events.append({"kind": kind, "seq": len(self.events), "ts": time.time(), **payload})
