"""better-context context engine plugin (spike).

Exports a ContextEngine subclass (BetterContextEngine) for discovery via
``context.engine: better-context``.
"""

from .engine import BetterContextEngine

__all__ = ["BetterContextEngine"]
