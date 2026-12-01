"""Stable identifiers for preprocessing parameters."""
from dataclasses import asdict, is_dataclass
import hashlib
import json
def stable_hash(value):
    if is_dataclass(value):
        value = asdict(value)
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')).hexdigest()
