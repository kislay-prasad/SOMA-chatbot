"""SOMA-1 local Knowledge Engine (RAG).

Public entry point: :class:`knowledge.engine.KnowledgeEngine`.
The engine never touches the network at question time; only
``knowledge.updater`` (run separately) does.
"""
from .engine import KnowledgeEngine  # noqa: F401
