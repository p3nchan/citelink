"""Polite, snapshot-aware adapters for external citation services."""

from .base import (
    AdapterResult,
    BaseAdapter,
    ConfigError,
    RateLimiter,
    Record,
    SnapshotStore,
    Status,
)
from .doiorg import DoiOrgAdapter, normalize_doi
from .ncl import NclAdapter
from .openalex import OpenAlexAdapter

__all__ = [
    "AdapterResult",
    "BaseAdapter",
    "ConfigError",
    "DoiOrgAdapter",
    "NclAdapter",
    "OpenAlexAdapter",
    "RateLimiter",
    "Record",
    "SnapshotStore",
    "Status",
    "normalize_doi",
]
