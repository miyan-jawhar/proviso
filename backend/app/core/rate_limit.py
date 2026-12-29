"""Shared API rate limiter configuration."""

import os

from slowapi import Limiter
from slowapi.util import get_remote_address

# Defaults to in-memory counters for single-worker local runs; set
# RATE_LIMIT_STORAGE_URI (for example, redis://redis:6379/0) when scaling
# across multiple Uvicorn workers behind a trusted proxy.
limiter = Limiter(
    key_func=get_remote_address,
    storage_uri=os.getenv("RATE_LIMIT_STORAGE_URI", "memory://"),
)
