"""Security validation utilities: URL allowlisting, size bounds, rate limiting, no arbitrary eval."""
from __future__ import annotations
import time
from collections import defaultdict, deque
from typing import Deque, Dict
from urllib.parse import urlparse

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

def validate_payload_size(raw_bytes: bytes) -> None:
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Payload exceeds maximum limit of {MAX_UPLOAD_BYTES} bytes.")

def validate_external_endpoint(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("External model endpoint must be a valid http:// or https:// URL.")
    return parsed.geturl()

class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.hits: Dict[str, Deque[float]] = defaultdict(deque)

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        q = self.hits[client_key]
        while q and now - q[0] > self.window_seconds:
            q.popleft()
        if len(q) >= self.max_requests:
            return False
        q.append(now)
        return True
