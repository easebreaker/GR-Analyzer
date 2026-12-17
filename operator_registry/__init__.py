"""Offline registry. No network access or mutation during lookup."""

from .registry import Registry, registry, lookup

__all__ = ["Registry", "registry", "lookup"]
