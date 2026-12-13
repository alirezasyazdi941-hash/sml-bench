"""Reproducibility subsystem: canonical JSON SHA-256 hashing & runtime environment capture."""
from __future__ import annotations
import hashlib
import json
import platform
import sys
from typing import Any, Dict

from ..schemas.models import SOFTWARE_VERSION

def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def compute_sha256(obj: Any) -> str:
    raw = obj if isinstance(obj, str) else canonical_json(obj)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

def get_environment_metadata() -> Dict[str, Any]:
    return {
        "runtime": "python_local",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "software_version": SOFTWARE_VERSION,
        "nondeterminism_sources": [
            "Optional GPU kernels if PyTorch/CUDA is enabled externally.",
            "Core CPU statistical and scoring routines use seeded deterministic PRNGs.",
        ],
    }
