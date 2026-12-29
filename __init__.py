"""ctx-reduce context engine plugin (spike).

Exports a ContextEngine subclass (CtxReduceEngine) for discovery via
``context.engine: ctx-reduce``.
"""

from .engine import CtxReduceEngine

__all__ = ["CtxReduceEngine"]
